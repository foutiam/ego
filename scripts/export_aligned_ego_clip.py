"""Lossless clip extraction with explicit receipt-time associations.

Raw camera packets retain their encoded native resolution. Browser MP4s are
separately labelled display previews. No sample or physical timing is invented.
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import argparse
import bisect
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import struct
import zipfile

ROOT = Path(__file__).resolve().parents[1]
VIEW = ROOT / 'outputs/toporetarget-human-pilot-20261026'
PRESSURE_WIDTH = 460
GLOVE_WIDTH = 548
MAX_ARCHIVE_BYTES = 1024 ** 3


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')


def jsonl(rows):
    return b''.join(json_bytes(row) + b'\n' for row in rows)


def csv_bytes(rows):
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode('utf-8')


def validate_glove(frame):
    if len(frame) != GLOVE_WIDTH or frame[:2] != b'\xa5\x5a':
        raise ValueError('Original glove frame boundary mismatch')
    if frame[2] != 1 or struct.unpack_from('<H', frame, 3)[0] != 546 or frame[5] != 0x71:
        raise ValueError('Original glove frame contract mismatch')
    if sum(frame[:546]) & 0xffff != struct.unpack_from('<H', frame, 546)[0]:
        raise ValueError('Original glove frame checksum mismatch')


def previous(rows, times, t):
    i = bisect.bisect_right(times, t) - 1
    return None if i < 0 else rows[i]


def nearest(rows, times, t):
    i = bisect.bisect_left(times, t)
    choices = [n for n in (i-1, i) if 0 <= n < len(rows)]
    return min((rows[n] for n in choices), key=lambda row: abs(row['time_s']-t)) if choices else None


def result_record(view, archive, sidecar, manifest, reused):
    return dict(path=str(archive), manifest_path=str(sidecar),
                downloadUrl=_data_root.rel(archive, view).as_posix(),
                manifestUrl=_data_root.rel(sidecar, view).as_posix(),
                filename=archive.name, manifest=manifest, reused=reused)


def build(clip_id, *, project=ROOT, view=None, include_previews=True):
    """Return the verified archive and sidecar manifest paths for a catalog clip."""
    project = Path(project).resolve()
    view = Path(view or project / 'outputs/toporetarget-human-pilot-20261026').resolve()
    if not _data_root.within(view, project):
        raise ValueError('Viewer directory must remain inside the project')
    if not isinstance(clip_id, str) or not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,95}', clip_id):
        raise ValueError('Invalid clip identifier')
    from workflow_segments import Segments
    binding = Segments(view / 'viewer', project)
    entries = binding.items()
    matches = [item for item in entries if item.key == clip_id]
    if len(matches) != 1:
        raise ValueError('Only current recorded catalog clips may be exported')
    segment = matches[0]
    clip = segment.row
    sid = segment.recording_id
    if not segment.legacy:
        from workflow_capture_inputs import pack_capture
        bundle, manifest_path, manifest = pack_capture(segment, _data_root.data_dir(view) / 'viewer/ego-downloads', project=project)
        return result_record(view, bundle, manifest_path, manifest, False)
    start, end = float(clip['start_s']), float(clip['end_s'])
    if not 0 <= start < end or end-start > 120:
        raise ValueError('The bounded export accepts at most 120 source seconds')
    session = segment.session
    source = _data_root.data_dir(project) / 'data/ego/derived' / sid / 'source-index'
    fast = _data_root.data_dir(project) / 'data/ego/derived' / sid / 'receipt-windows'
    report = read(fast / 'report.json')
    window_root = fast / report['source_revision'][:16] / 'windows-v1'
    index = read(window_root / 'index.json')
    if index['session'] != sid or index['source_revision'] != report['source_revision']:
        raise ValueError('Window publication does not match its source')
    for name in ('camera.bin', 'glove.bin', 'openxr_skeleton.jsonl', 'metadata.json', 'calibration.json', 'channels.json'):
        if not (session / name).is_file():
            raise ValueError('Required original recording file is missing: ' + name)

    metadata = read(session / 'metadata.json')
    skeleton, glove = {}, {}
    for window in index['windows']:
        if float(window['start_s']) >= end or float(window['end_s']) <= start:
            continue
        with gzip.open(window_root / window['url'], 'rt', encoding='utf-8') as stream:
            data = json.load(stream)
        for key, target, time_key in [('raw_glove', glove, 't_s')]:
            for original, row in data[key]:
                if start <= float(row[time_key]) < end:
                    target[original] = row
    original_sdk = []
    preceding_sdk = None
    from ego_capture.glove_clock import session_hand_shape_clock, hand_shape_time_s
    shape_clock = session_hand_shape_clock(session)     # SDK hand shape on the glove receipt clock
    with (session/'openxr_skeleton.jsonl').open(encoding='utf-8') as stream:
        for original, line in enumerate(stream):
            row = json.loads(line)
            t = hand_shape_time_s(row, metadata['start_mono_ns'], shape_clock)
            if t is None:
                continue
            if t < start:
                preceding_sdk = dict(original_record_index=original, source_t_s=t, requested_interval=False, record=row)
            if start <= t < end:
                original_sdk.append(dict(original_record_index=original, source_t_s=t, requested_interval=True, record=row))
                skeleton[original] = dict(row, source_t_s=t)
    if not skeleton or not glove:
        raise ValueError('The complete selected SDK or glove stream is unavailable')
    skeleton_rows = sorted(skeleton.items())
    glove_rows = sorted(glove.items())
    if any(b != a+1 for a, b in zip(glove, list(glove)[1:])):
        raise ValueError('Selected original glove records have an interior index gap')
    if any(row.get('hand_side') != 'left' for _, row in skeleton_rows):
        raise ValueError('Source SDK handedness is inconsistent with the left-hand recording')

    packets = []
    with (source / 'camera-packets.jsonl').open(encoding='utf-8') as stream:
        for original, line in enumerate(stream):
            row = json.loads(line)
            if start-2.5 <= float(row['time_s']) < end:
                packets.append(dict(row, original_packet_index=original, selected=start <= float(row['time_s']) < end))
    camera_counts = [sum(row['camera'] == eye and row['selected'] for row in packets) for eye in (0, 1)]
    expected = clip.get('counts', {})
    checks = {'camera_packets_cam0_cam1': camera_counts, 'sdk_records': len(skeleton_rows), 'pressure_packets': len(glove_rows)}
    for key, count in checks.items():
        if expected.get(key) is not None and expected[key] != count:
            raise ValueError(f'Catalog/source count mismatch for {key}: {count} != {expected[key]}')
    if not all(camera_counts):
        raise ValueError('Both original camera streams are required')
    first_anchor = min(float(row['time_s']) for row in packets if row['selected'] and row['camera']==0)
    sdk_context = []
    if original_sdk[0]['source_t_s'] > first_anchor and preceding_sdk:
        sdk_context = [preceding_sdk]

    source_stats = {name: {'bytes': (session/name).stat().st_size, 'mtime_ns': (session/name).stat().st_mtime_ns}
                    for name in ('camera.bin', 'glove.bin', 'openxr_skeleton.jsonl', 'metadata.json', 'calibration.json', 'channels.json')}
    exporter_sha256 = sha_file(__file__)
    identity = sha_bytes(json_bytes(dict(clip=clip_id, start=start, end=end, source=source_stats, revision=report['source_revision'], schema=1, exporter_sha256=exporter_sha256)))[:20]
    output = _data_root.data_dir(view) / 'viewer/ego-downloads' / clip_id / identity
    archive = output / (clip_id + '-aligned-ego.zip')
    sidecar = output / 'manifest.json'
    if archive.is_file() and sidecar.is_file():
        manifest = read(sidecar)
        if manifest.get('archive_sha256') != sha_file(archive):
            raise ValueError('Existing download archive integrity check failed')
        return result_record(view, archive, sidecar, manifest, True)
    if shutil.disk_usage(project).free < 10 * 1024**3 + MAX_ARCHIVE_BYTES:
        raise ValueError('Insufficient free disk for the bounded raw export')
    output.mkdir(parents=True, exist_ok=True)
    temporary = archive.with_suffix('.zip.partial')
    members = []
    def add(z, name, blob, stored=False):
        if sum(row['bytes'] for row in members) + len(blob) > MAX_ARCHIVE_BYTES:
            raise ValueError('Raw clip export exceeds its finite 1 GiB cap')
        z.writestr(name, blob, compress_type=zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED)
        members.append(dict(path=name, bytes=len(blob), sha256=sha_bytes(blob)))

    try:
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
            for name in ('metadata.json', 'calibration.json', 'channels.json'):
                add(z, 'recording/' + name, (session/name).read_bytes())
            add(z, 'recording/protocol.py', (project/'code/visuotactile/protocol.py').read_bytes())
            # Preserve native encoded packets, including bounded decode pre-roll.
            raw_camera, packet_index = bytearray(), []
            with (session/'camera.bin').open('rb') as stream:
                for row in packets:
                    a, b = int(row['raw_begin']), int(row['raw_end'])
                    if not 0 <= a < b <= source_stats['camera.bin']['bytes']:
                        raise ValueError('Invalid original camera byte range')
                    stream.seek(a); blob = stream.read(b-a)
                    if len(blob) != b-a:
                        raise ValueError('Incomplete original camera packet')
                    packet_index.append(dict(row, archive_begin=len(raw_camera), archive_end=len(raw_camera)+len(blob), sha256=sha_bytes(blob)))
                    raw_camera.extend(blob)
            add(z, 'raw/camera-packets.bin', raw_camera, stored=True)
            add(z, 'raw/camera-packets.jsonl', jsonl(packet_index))
            del raw_camera
            first_end, last_end = int(glove_rows[0][1]['byte_end']), int(glove_rows[-1][1]['byte_end'])
            raw_begin = first_end-GLOVE_WIDTH
            if raw_begin < 0 or last_end > source_stats['glove.bin']['bytes']:
                raise ValueError('Invalid original glove byte range')
            with (session/'glove.bin').open('rb') as stream:
                stream.seek(raw_begin); raw_glove = stream.read(last_end-raw_begin)
            pressure = bytearray(); exported_glove = []
            for original, row in glove_rows:
                local_end = int(row['byte_end'])-raw_begin
                frame = raw_glove[local_end-GLOVE_WIDTH:local_end]
                validate_glove(frame)
                pressure.extend(frame[6:466])
                exported_glove.append(dict(original_record_index=original, archive_byte_end=local_end, pressure_row=len(exported_glove), **row))
            add(z, 'raw/glove.bin', raw_glove, stored=True)
            add(z, 'sensors/glove-emf.jsonl', jsonl(exported_glove))
            add(z, 'sensors/pressure-uint8-23x20.bin', pressure)
            del raw_glove, pressure
            add(z, 'sensors/sdk-original.jsonl', jsonl(sdk_context + original_sdk))
            sdk_match = sorted([dict(original_record_index=row['original_record_index'], time_s=row['source_t_s']) for row in sdk_context + original_sdk], key=lambda r:(r['time_s'],r['original_record_index']))
            glove_match = sorted([dict(original_record_index=row['original_record_index'], pressure_row=row['pressure_row'], time_s=float(row['t_s'])) for row in exported_glove],key=lambda r:(r['time_s'],r['original_record_index']))
            right = sorted([dict(original_packet_index=row['original_packet_index'], device_ns=str(row['device_ns']), time_s=float(row['time_s'])) for row in packets if row['camera']==1 and row['selected']], key=lambda r:r['time_s'])
            st, gt, rt = [r['time_s'] for r in sdk_match], [r['time_s'] for r in glove_match], [r['time_s'] for r in right]
            associations = []
            for left in (row for row in packets if row['camera']==0 and row['selected']):
                t=float(left['time_s']); sr=previous(sdk_match,st,t); gr=previous(glove_match,gt,t); rr=nearest(right,rt,t)
                sd=None if sr is None else t-sr['time_s'];gd=None if gr is None else t-gr['time_s'];rd=None if rr is None else rr['time_s']-t
                associations.append(dict(cam0_packet_index=left['original_packet_index'],cam0_device_ns=str(left['device_ns']),receipt_time_s=t,
                    cam1_packet_index=None if rr is None else rr['original_packet_index'],cam1_receipt_delta_s=rd,stereo_receipt_pair_valid=rr is not None and abs(rd)<=.05,
                    sdk_record_index=None if sr is None else sr['original_record_index'],sdk_age_s=sd,sdk_pair_valid=sr is not None and sd<=.05,
                    glove_record_index=None if gr is None else gr['original_record_index'],pressure_row=None if gr is None else gr['pressure_row'],glove_age_s=gd,glove_pair_valid=gr is not None and gd<=.025))
            add(z, 'alignment/cam0-anchors.csv', csv_bytes(associations))
            preview=[]
            receipt_path=view/'viewer/source-video'/clip_id/'receipt.json'
            if include_previews and receipt_path.is_file():
                receipt=read(receipt_path)
                for eye, item in enumerate(receipt['eyes']):
                    path=(view/item['url']).resolve()
                    if not _data_root.within(path, view) or sha_file(path)!=item['sha256']:
                        raise ValueError('Preview video source identity mismatch')
                    add(z, f'preview/cam{eye}.mp4', path.read_bytes(), stored=True)
                    preview.append(dict(eye=eye,frames=len(item['map']),width=item['width'],height=item['height'],nativeSize=item.get('nativeSize'),raw_native_media=False))
                add(z, 'preview/frame-timestamps.json', json_bytes(receipt))
            manifest=dict(schema='aligned-ego-raw-clip-v1',**segment.identity(),session=sid,source_handedness='left',target_handedness=None,
                interval={'start_s':start,'end_s':end,'bounds':'start-inclusive,end-exclusive'},time_basis='Original session host monotonic receipt seconds; original device and host nanoseconds retained',
                physical_sync_verified=False,exposure_tactile_latency_calibrated=False,interpolation=False,new_model_calls=0,new_physics_steps=0,
                source_revision=report['source_revision'],exporter_sha256=exporter_sha256,source_files=source_stats,counts=checks,all_recorded_samples_in_interval_included=True,
                boundary_context={'sdk_records':len(sdk_context),'camera_preroll_packets':sum(not row['selected'] for row in packets),'requested_interval_flags_retained':True},
                raw_camera_native_resolution_preserved=True,raw_camera_format='Original framed compressed camera messages plus channels.json, per-packet offsets and protocol.py; not a re-encoded video',
                pressure={'dtype':'uint8','shape':[len(glove_rows),23,20],'unit':'uncalibrated raw counts','record_bytes':460,'raw_glove_frame_bytes':548,'original_raw_begin':raw_begin,'original_raw_end':last_end},
                association={'anchor':'all selected CAM0 source packets','sdk_glove':'latest preceding receipt only; no interpolation or future sample','cam1':'nearest receipt, ties deterministic','max_sdk_age_s':.05,'max_glove_age_s':.025,'max_stereo_receipt_delta_s':.05,
                    'invalid_pair_counts':{key:sum(not row[key] for row in associations) for key in ('stereo_receipt_pair_valid','sdk_pair_valid','glove_pair_valid')}},
                preview=preview,files=members,training_qualified=False)
            add(z,'manifest.json',json_bytes(manifest))
            add(z,'README.txt',b'Raw aligned ego clip. Read manifest.json before use.\nRaw camera packets preserve native compressed frames; preview MP4s are 960x540 display copies.\nAll recorded SDK/glove/camera samples inside the half-open clip interval are included; decode pre-roll is labelled separately.\nAlignment uses original receipt clocks. Physical camera exposure versus tactile latency is NOT calibrated.\nUnmatched/old associations are explicitly masked in alignment/cam0-anchors.csv.\nSDK positions are wrist-local metres; EMF positions are millimetres; pressure is uint8 raw counts, not newtons.\nSource handedness is left. No target robot action or simulated tactile is included.\n')
        for name, stat in source_stats.items():
            actual=(session/name).stat()
            if actual.st_size!=stat['bytes'] or actual.st_mtime_ns!=stat['mtime_ns']:
                raise ValueError('Original recording changed during export')
        os.replace(temporary, archive)
        manifest.update(archive_sha256=sha_file(archive),archive_bytes=archive.stat().st_size,archive_url=_data_root.rel(archive, view).as_posix())
        sidecar.write_bytes(json_bytes(manifest))
        return result_record(view, archive, sidecar, manifest, False)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('clip')
    args=parser.parse_args()
    result=build(args.clip)
    print(json.dumps({key:result[key] for key in ('path','manifest_path','reused')},ensure_ascii=False))
