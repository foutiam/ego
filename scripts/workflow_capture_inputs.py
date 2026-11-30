"""Prepare and package the actual QC evidence for a registered capture interval."""
from __future__ import annotations

from bisect import bisect_right
from base64 import b64encode
from functools import lru_cache
import csv
import hashlib
import io
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, ZIP_DEFLATED
import os
import sys

from workflow_segments import ROOT, fingerprint, read

if str(ROOT / 'code') not in sys.path:
    sys.path.insert(0, str(ROOT / 'code'))

from ego_capture.contact_calibration import (
    map_touch_time, move_between_camera_axes, raw_touch_time, review_camera_axes, visual_time,
)
# 2026-12-01: the glove <-> video time comes from the one per-recording time model (capture-time review, post-hoc
# review or station default, ego_capture.time_model) -- 01 used to bind contact-calibration-review.json even when the
# post-hoc review applied, and then refused with 「视触复核记录正在更新」.
from ego_capture.time_model import effective as time_model_now, timing_for_recording


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def rows(path):
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)



# Maximum age of a host-received frame for display and indexing, not a sync tolerance.
TACTILE_MAX_AGE_S = .1
TACTILE_KEYS = ('time_s', 'raw_values', 'score', 'byte_offsets', 'channel_labels', 'channel_map_source')


def tactile_window(path, start, end, *, include_arrays=False, timing=None):
    import numpy as np

    with np.load(path, allow_pickle=False) as source:
        clocks = np.asarray(source['time_s'], dtype=float)
        if (clocks.ndim != 1 or not np.isfinite(clocks).all() or (np.diff(clocks) < 0).any()
                or source['score'].shape != clocks.shape or len(source['raw_values']) != len(clocks)):
            raise ValueError('Invalid recorded glove clock or sample count')
        active = (timing or {}).get('status') == 'applied'
        corrected = map_touch_time(clocks, timing) if active else clocks
        first, stop = (int(np.searchsorted(corrected, t, side='left')) for t in (start, end))
        if active:
            lo, hi = map(int, np.searchsorted(clocks, timing['taskRangeS'], side='left'))
            first = min(hi, max(lo, first))
            stop = min(hi, max(first, stop))
        if not include_arrays:
            return first, corrected[first:stop]
        arrays = {key: source[key] for key in TACTILE_KEYS if key in source}
        for key in ('raw_values', 'score'):
            arrays[key] = arrays[key][first:stop]
        arrays['time_s'] = corrected[first:stop]
        if active:
            arrays['raw_time_s'] = clocks[first:stop]
        return first, arrays


@lru_cache(maxsize=2)
def _preview_counts(path, size, mtime_ns):
    import numpy as np

    with np.load(path, allow_pickle=False) as source:
        times, counts = source['time_s'], source['raw_values']
        offsets = source['byte_offsets']
        labels = source['channel_labels'] if 'channel_labels' in source else ()
    if (times.ndim != 1 or not np.isfinite(times).all() or (np.diff(times) < 0).any()
            or counts.ndim != 2 or counts.dtype != np.uint8 or counts.shape != (len(times), len(offsets))
            or not len(offsets)):
        raise ValueError('原始触觉数据的时间或通道不一致')
    channels = [{'offset': int(offset), 'label': str(labels[index]) if index < len(labels) else ''}
                for index, offset in enumerate(offsets)]
    return times, counts, channels


def tactile_preview(segment, view='legacy'):
    """Raw channel counts or normalized hand responses on the 01 playback clock."""
    import numpy as np
    from ego_capture.recorded_tactile import recorded_touch_matrix, review_touch_curves

    folder = segment.session
    meta = read(folder / 'metadata.json')
    start, end = (float(segment.row[key]) for key in ('start_s', 'end_s'))
    output = dict(**segment.identity(), startS=start, endS=end, unit='counts')
    timing, camera, _ = timing_for_recording(folder, meta)
    if view == 'aggregate':
        axes = review_camera_axes(folder, meta, camera) if timing['status'] == 'applied' else None
        curves = review_touch_curves(folder, meta, timing, axes, bounds=(start, end), include_raw=True)
        return dict(output, status='ready' if curves else 'missing', unit='percent', curves=curves)
    if view in ('left', 'right'):
        matrix = recorded_touch_matrix(folder, meta['start_mono_ns'], view)
        if matrix is None:
            return dict(output, status='missing', hand=view)
        times, counts, channels = matrix
        output['hand'] = view
    elif view == 'legacy':
        path = folder / 'derived/glove_signals.npz'
        if not path.is_file():
            return dict(output, status='missing')
        stat = path.stat()
        times, counts, channels = _preview_counts(path, stat.st_size, stat.st_mtime_ns)
    else:
        raise ValueError('无效的触觉视图')
    active = view != 'right' and timing['status'] == 'applied'
    low, high = start, end
    if active:
        host_axis, camera_axis = review_camera_axes(folder, meta, camera)
        aligned_edges = move_between_camera_axes(np.asarray([start, end]), host_axis, camera_axis)
        source_edges = raw_touch_time(aligned_edges, timing)
        task_lo, task_hi = timing['taskRangeS']
        low, high = max(task_lo, min(start, source_edges[0])), min(task_hi, max(end, source_edges[1]))
    lo, hi = (int(i) for i in np.searchsorted(times, [low, high], side='left'))
    selected = times[lo:hi]
    aligned = None
    if active:
        aligned = move_between_camera_axes(map_touch_time(selected, timing), camera_axis, host_axis).tolist()
    return dict(output, status='ready' if len(selected) else 'missing', channels=channels,
                rawTimeS=selected.tolist(), alignedTimeS=aligned,
                rawCounts=b64encode(counts[lo:hi].tobytes()).decode('ascii'),
                source='derived/glove_signals.npz:raw_values' if view == 'legacy' else 'recorded_pressure_channels')


def exo_world_poses(session, world, bindings):
    import numpy as np
    report = session / 'derived/exo-session.json'
    reference_path = session/'derived/world-reference.json'
    if reference_path.is_file():
        from workflow_spatial_reference import rigid
        ref = read(reference_path)
        if (ref.get('recordingId') != world['inputs']['recordingId']
                or ref.get('nativeWorldId') != world.get('worldId')
                or ref.get('calibrationSha256') != world['inputs']['calibrationSha256']):
            return {}
        result = {}
        for role, info in (ref.get('registration') or {}).get('cameras', {}).items():
            bindings['derived/world-reference.json'] = digest(reference_path)
            camera = np.linalg.inv(rigid(info['T_W_EXO'])) @ rigid(ref['T_W_R'])
            result[role] = dict(status='available', clockStatus='unknown', cameraFromWorld=dict(
                rotation=camera[:3,:3].tolist(), translationM=camera[:3,3].tolist(),
                source='registered_fixed_board'), calibrationSha256=info['calibrationSha256'])
        if result and report.is_file():
            data = read(report)
            if data.get('session_id') == world['inputs']['recordingId']:
                for item in data.get('cameras', []):
                    role = item['role']
                    if role in result and result[role]['calibrationSha256'] == item.get('calibration_sha256'):
                        bindings['derived/exo-session.json'] = digest(report)
                        result[role]['clockStatus'] = item.get('clock_status', 'unknown')
        return result
    if not report.is_file():
        return {}
    data = read(report)
    if data.get('session_id') != world['inputs']['recordingId']:
        raise ValueError('EXO 报告与世界坐标的录制来源不一致')
    bindings['derived/exo-session.json'] = digest(report)
    cameras = {}
    for camera in data.get('cameras', []):
        role = camera['role']
        result = dict(status='unknown', cameraFromWorld=None,
                      clockStatus=camera.get('clock_status', 'unknown'))
        cameras[role] = result
        if world['inputs']['mode'] != 'board' or not camera.get('calibration'):
            continue
        path = (session / camera['calibration']).resolve()
        if not path.is_relative_to(session.resolve()) or not path.is_file():
            continue
        checksum = digest(path)
        if checksum != camera.get('calibration_sha256'):
            continue
        profile = read(path)
        if (profile.get('validation', {}).get('status') != 'passed'
                or profile.get('board', {}).get('measured_square_mm') != world['inputs']['squareMm']):
            continue
        extrinsics = profile['extrinsics']
        rotation = extrinsics['R_camera_from_table']
        if world['inputs'].get('tableAxes'):
            from workflow_spatial_reference import D_FROM_BOARD
            rotation = (np.asarray(rotation) @ D_FROM_BOARD[:3, :3]).tolist()
        result.update(status='available', cameraFromWorld=dict(
            rotation=rotation, translationM=extrinsics['t_camera_from_table_m'],
            source='exo_fixed_board_calibration'))
        bindings[path.relative_to(session.resolve()).as_posix()] = checksum
    return cameras


def attach_world(segment, frames, bindings):
    # The segment's own aligned slice when it has one; otherwise the recording's merged world frame.
    from workflow_alignment import RECORDING_WORLD, slice_path
    path=slice_path(segment)
    if not path.is_file():
        path=segment.session/'derived'/RECORDING_WORLD
        if path.is_file():
            from workflow_alignment import NOT_ALIGNED, segment_world
            _, _, problem = segment_world(segment)
            if problem:
                return dict(status='pending' if problem == NOT_ALIGNED else 'stale', reason=problem)
    if not path.is_file():
        path=segment.session/'derived/world-frame.json'
    if not path.is_file():
        return dict(status='pending')
    world=read(path)
    identity=world['inputs']
    if (identity['recordingId']!=segment.recording_id or identity['pairsSha256']!=bindings.get('derived/paired_frames.jsonl')
            or identity['calibrationSha256']!=bindings.get('calibration.json')):
        return dict(status='stale')
    lookup={row['leftDeviceNs']:row for row in world['frames']}
    for frame in frames:
        row=lookup.get(frame['leftDeviceNs'],{})
        frame['cameraFromWorld']=row.get('cameraFromWorld')
        frame['wrists']=row.get('wrists',{})
        frame['sdkWorldPointsM']={}
        for side,sdk in frame.get('sdkByHand',{}).items():
            wrist=frame['wrists'].get(side, {})
            if sdk.get('coordinate_frame')=='wrist_local' and sdk.get('position_unit')=='m':
                import numpy as np
                pts=np.asarray(sdk.get('positions_local'),dtype=float)
                if pts.ndim==2 and pts.shape[1]==3 and np.isfinite(pts).all():
                    for field, target in [('worldFromWrist','sdkWorldPointsM'), ('cameraFromWrist','sdkCam0PointsM')]:
                        transform = wrist.get(field)
                        if transform:
                            frame.setdefault(target,{})[side] = (pts @ np.asarray(transform['rotation']).T
                                                                 + transform['translationM']).tolist()
    bindings[path.relative_to(segment.session).as_posix()]=digest(path)
    return dict(worldId=world['worldId'],mode=identity['mode'],units=world['units'],
                exo=exo_world_poses(segment.session,world,bindings),
                convention=world['convention'],status='camera_only' if identity['mode']=='camera' else
                'available' if any(f['cameraFromWorld'] for f in frames) else 'unknown')


def legacy_world_interval(segment, viewer):
    """Expose the archived static-map geometry with its original wrist calibration."""
    from ego_capture.world_frame import pose, world_from_wrist
    folder=viewer/'computed'/segment.key
    index=read(folder/'manifest-30hz.json')
    base=(viewer.parent/index['sharedBaseManifestUrl']).resolve(strict=True)
    if (not base.is_relative_to(folder.resolve()) or index['clip']!=segment.key or
            digest(base)!=index['sharedBaseManifestSha256']):
        raise ValueError('历史场景参考与当前片段不一致')
    source=read(base)
    inputs={Path(e['path']).resolve():e['sha256'] for e in source['source_bindings']}
    def bound(path):
        path=Path(path).resolve()
        if inputs.get(path)!=digest(path):
            raise ValueError('历史坐标来源不匹配：'+path.name)
        return path
    bound(segment.session/'metadata.json')
    prep=source['rawPreparation']
    geometry=read(bound(prep['geometry']))['frames']
    hands=read(bound(prep['hand']))['clips'][segment.key]
    by_device={str(h['device_ns']):h for h in hands}
    reference=next(Path(n) for n in prep['sources'] if Path(n).name=='reference-stereo.npz')
    side=str(read(segment.session/'metadata.json').get('hand','')).lower()
    frames=[]
    for row in geometry:
        ns=Path(row['source_paths'][0]).stem
        if not segment.row['start_s']<=row['time_s']<segment.row['end_s']:
            continue
        c=row['camera']
        cam=pose(c['R_cam_from_reference'],c['t_cam_from_reference_m'],'archived_static_map') if c.get('valid') else None
        h=by_device.get(ns,{})
        wrist=None
        if (h.get('global_pose_available') and h['time_s']==row['time_s'] and side in ('left','right')):
            wrist=pose(h['rotation_cam_from_wrist'],h['translation_cam_from_wrist_m'],'archived_marker_mount')
        frames.append(dict(leftDeviceNs=ns,time_s=row['time_s'],cameraFromWorld=cam,
                           wrists={side:dict(cameraFromWrist=wrist,worldFromWrist=world_from_wrist(cam,wrist),
                                             status=h.get('quality','unknown'))} if side in ('left','right') else {}))
    return dict(schema='ego-legacy-recorded-interval-v1',**segment.identity(), startS=segment.row['start_s'],
                endS=segment.row['end_s'],frames=frames,worldFrame=dict(mode='stereo',units='m',
                worldId=segment.recording_id+':static-map:'+digest(reference),sourceManifestSha256=digest(base),
                convention='p_cam0 = rotation @ p_world + translationM',status='available' if any(f['cameraFromWorld'] for f in frames) else 'unknown'))


def archive_world_evidence(session):
    """Reuse archived poses only for the original recording and its registered static map."""
    from workflow_segments import Segments, VIEWER
    registry=Segments()
    catalog=registry.catalog()
    if catalog.get('primary_session')!=session.name:
        return None
    archive=ROOT/'data/ego/raw/sessions'/session.name
    meta=read(session/'metadata.json')
    original=read(archive/'metadata.json')
    if any(meta.get(k) is None or meta[k]!=original.get(k) for k in ('session_id','start_host_ns','start_mono_ns','raw_bytes')):
        return None
    if digest(session/'calibration.json')!=digest(archive/'calibration.json'):
        return None
    world_id=None
    frames={}
    hashes={}
    for row in catalog['clips']:
        if row.get('session_id')!=session.name or row.get('deleted') or row.get('recorded_status')!='recorded':
            continue
        segment=registry.row(session.name,row,legacy=True)
        if not (VIEWER/'computed'/segment.key/'manifest-30hz.json').is_file():
            continue
        data=legacy_world_interval(segment,VIEWER)
        reference=data['worldFrame']['worldId']
        if world_id and reference!=world_id:
            raise ValueError('历史片段使用了不同的静态场景地图')
        world_id=reference
        hashes[segment.key]=data['worldFrame']['sourceManifestSha256']
        for f in data['frames']:
            ns=f['leftDeviceNs']
            if ns not in frames or (not frames[ns]['cameraFromWorld'] and f['cameraFromWorld']):
                frames[ns]=f
    return dict(worldId=world_id,frames=frames,sourceHashes=hashes) if world_id else None


def prepared_interval(segment):
    if segment.legacy:
        from workflow_segments import VIEWER
        config=read(ROOT/'code/ego_capture/capture_config.json')
        station=ROOT/config['output_root']/'sessions'/segment.recording_id
        for path in (station/'derived/world-frame.json',ROOT/'data/ego/derived'/segment.recording_id/'world-frame.json'):
            if path.is_file():
                world=read(path)
                identity=world['inputs']
                if (identity['recordingId']!=segment.recording_id or
                    identity['calibrationSha256']!=digest(segment.session/'calibration.json') or
                    identity['pairsSha256']!=digest(segment.session/'derived/paired_frames.jsonl')):
                    continue
                frames=[f for f in world['frames'] if segment.row['start_s']<=f['time_s']<segment.row['end_s']]
                return dict(schema='ego-legacy-recorded-interval-v1',**segment.identity(),startS=segment.row['start_s'],
                            endS=segment.row['end_s'],frames=frames,worldFrame=dict(worldId=world['worldId'],mode=identity['mode'],
                            manifestSha256=digest(path),units='m',convention=world['convention'],
                            status='available' if any(f['cameraFromWorld'] for f in frames) else 'unknown'))
        if (VIEWER/'computed'/segment.key/'manifest-30hz.json').is_file():
            return legacy_world_interval(segment, VIEWER)
        catalog=read(VIEWER/'clip-catalog.json')
        peers=[r for r in catalog['clips'] if r.get('session_id')==segment.recording_id]
        for peer in peers:
            pointer=VIEWER/'computed'/peer['id']/'manifest-30hz.json'
            if not pointer.is_file():
                continue
            peer_index=read(pointer)
            source=(VIEWER.parent/peer_index['sharedBaseManifestUrl']).resolve(strict=True)
            if not source.is_relative_to(pointer.parent.resolve()) or digest(source)!=peer_index['sharedBaseManifestSha256']:
                raise ValueError('同一录制的世界参考来源不一致')
            reference=next((Path(v) for v in read(source)['rawPreparation']['sources'] if Path(v).name=='reference-stereo.npz'),None)
            if reference is not None:
                return dict(schema='ego-legacy-recorded-interval-v1',**segment.identity(),startS=segment.row['start_s'],
                            endS=segment.row['end_s'],frames=[],worldFrame=dict(status='unknown',
                            reason='缺少该片段在录制静态地图中的配准',units='m',mode='stereo',
                            worldId=segment.recording_id+':static-map:'+digest(reference)))
        # Older recordings without archived scene estimates get one recording-wide stereo anchor.
        from ego_capture.world_frame import build
        path=ROOT/'data/ego/derived'/segment.recording_id/'world-frame.json'
        world=build(segment.session,destination=path)
        frames=[r for r in world['frames'] if segment.row['start_s']<=r['time_s']<segment.row['end_s']]
        return dict(schema='ego-legacy-recorded-interval-v1',**segment.identity(),startS=segment.row['start_s'],
                    endS=segment.row['end_s'],frames=frames,worldFrame=dict(worldId=world['worldId'],mode=world['inputs']['mode'],
                    units='m',convention=world['convention'],status='available' if any(r['cameraFromWorld'] for r in frames) else 'unknown'))
    # No whole-recording backfill: a segment without alignment reports a pending world frame.
    payload = capture_inputs(segment)
    if payload.get('worldFrame', {}).get('status') == 'stale':
        raise ValueError('此录制的标定或帧索引已更新，请在采集页重新整理世界坐标。')
    return payload


def grid_rows(grid):
    """Rows shaped like paired_frames for a 01 delivery sampling grid (association only, no images).

    grid: the delivery's sampling.frames ({time_s, left_device_ns, right_device_ns}). No image is read:
    computation decodes camera.bin itself, and the 01 preview cache is never an input.
    """
    return [dict(t_s=float(f['time_s']), device_ns=int(f['left_device_ns']), right_device_ns=int(f['right_device_ns']),
                 stereo_delta_ms=(int(f['right_device_ns']) - int(f['left_device_ns'])) / 1e6,
                 stereo_receipt_delta_ms=None) for f in grid]


def capture_inputs(segment, *, project=ROOT, full_rate=None):
    """Use the recorded host clock for association and retain the device clock.

    full_rate=<delivery sampling grid> associates the 01 delivery's 30 Hz exposures instead of the ~5 Hz QC
    preview pairs; those rows carry no camera images (cameras=[]), associations are unchanged."""
    session = segment.session
    meta = read(session / 'metadata.json')
    if meta.get('recording_format') == 'touchscale_rgbd':
        from workflow_touchscale import capture
        return capture(segment)
    origin = int(meta['start_mono_ns'])
    start, end = (segment.row[field] for field in ('start_s', 'end_s'))
    paired = session / 'derived/paired_frames.jsonl'
    sdk = session / 'openxr_skeleton.jsonl'
    quality = session / 'derived/quality.json'
    qc = read(quality)
    if qc.get('session_id') != segment.recording_id:
        raise ValueError('QC belongs to another recording')
    tactile = session / 'derived/glove_signals.npz'
    timing, left_clock, clock_path = timing_for_recording(session, meta)
    model_revision = timing.get('timeModelSha256')
    applied = timing['status'] == 'applied'
    tactile_start, tactile_end = start, end
    if applied and left_clock:
        host_axis, camera_axis = review_camera_axes(session, meta, left_clock)
        tactile_start, tactile_end = (float(move_between_camera_axes(t, host_axis, camera_axis)) for t in (start, end))
    tactile_first, tactile_times = tactile_window(tactile, tactile_start, tactile_end, timing=timing)
    session_exo = bool(clock_path and clock_path.name == 'exo-session.json')
    observed = {'left': [], 'right': []}
    from ego_capture.glove_clock import session_hand_shape_clock, hand_shape_time_s
    shape_clock = session_hand_shape_clock(session)     # SDK hand shape on the glove receipt clock (glove_clock)
    for record in rows(sdk) if sdk.is_file() else ():
        if record.get('session_id') != segment.recording_id or record.get('hand_side') not in observed:
            raise ValueError('SDK packet belongs to another recording or source hand')
        elapsed = hand_shape_time_s(record, origin, shape_clock)
        if elapsed is None:
            continue
        observed[record['hand_side']].append((elapsed, record))
    for samples in observed.values():
        samples.sort(key=lambda value: value[0])
    clocks = {side:[entry[0] for entry in samples] for side,samples in observed.items()}
    frames = []
    preview_root = (session / 'derived').resolve()
    fallback_root=None
    fallback_checked=False
    full = grid_rows(full_rate) if full_rate else None
    source_rows = full if full else rows(paired)
    for pair in source_rows:
        elapsed = float(pair['t_s'])
        if not start <= elapsed < end:
            continue
        cameras = []
        for name in (() if full else ('image', 'image1')):
            parent=preview_root
            path=(parent/pair[name]).resolve()
            if path.is_relative_to(parent) and not path.is_file():
                if not fallback_checked:
                    from ego_capture.world_frame import preview_archive
                    fallback_root=preview_archive(session,dict(calibrationSha256=digest(session/'calibration.json'),
                                                               pairsSha256=digest(paired)))
                    fallback_checked=True
                if fallback_root:
                    parent=fallback_root.resolve()
                    path=(parent/pair[name]).resolve(strict=True)
            if not path.is_relative_to(parent) or not path.is_file():
                raise ValueError('Stereo preview belongs to another recording')
            cameras.append(path.relative_to(project).as_posix())
        aligned = visual_time(pair, origin, left_clock)
        sdk_by_hand={}
        for side, times in clocks.items():
            i=bisect_right(times,aligned)-1
            if i>=0 and 0<=aligned-times[i]<=.1:
                sdk_by_hand[side]=observed[side][i][1]
        pose=sdk_by_hand.get('left')
        touch_index = int(tactile_times.searchsorted(aligned, side='right')) - 1
        touch = None
        if touch_index >= 0 and 0 <= aligned - float(tactile_times[touch_index]) <= TACTILE_MAX_AGE_S:
            stamp = float(tactile_times[touch_index])
            touch = dict(windowIndex=touch_index, timeS=stamp, receiptAgeMs=(aligned - stamp) * 1000.)
            if applied:
                raw_stamp = raw_touch_time(stamp, timing)
                touch.update(rawTimeS=raw_stamp, associationAgeMs=touch['receiptAgeMs'],
                             receiptAgeMs=(aligned - raw_stamp) * 1000.)
        frames.append(dict(time_s=elapsed, alignedSessionTimeS=aligned, cameras=cameras, leftDeviceNs=str(pair['device_ns']),
                           stereoDeviceDeltaMs=pair['stereo_delta_ms'],
                           stereoReceiptDeltaMs=pair.get('stereo_receipt_delta_ms'), sdk=pose, sdkByHand=sdk_by_hand, tactile=touch))
    if not frames:
        raise ValueError('No prepared stereo observations in the selected interval')
    dependencies = [session / 'metadata.json', session / 'calibration.json', quality, paired, tactile]
    if sdk.is_file():
        dependencies.append(sdk)
    if clock_path:
        dependencies.append(clock_path)
    bindings = {p.relative_to(session).as_posix(): digest(p) for p in dependencies}
    if model_revision:
        model = time_model_now(session, meta)
        if model['sha256'] != model_revision:
            raise ValueError('视触时间模型在读取期间发生变化，请重新读取片段')
        # bind the time model's per-recording input files (the review actually used, the post-hoc review, the 01 choice)
        for name, row in model['inputs'].items():
            path = None if name == 'station' else session / row['file']       # the station file is outside the session
            if path is not None and path.is_file() and row.get('sha256'):
                bindings[path.relative_to(session).as_posix()] = row['sha256']
    return dict(schema='ego-capture-interval-inputs-v1', **segment.identity(),
                startS=start, endS=end, frameSource='full_rate_packets' if full else 'preview_pairs',
                recordingMetadata=dict(objectId=meta.get('object_id'),
                    sceneId=meta.get('scene_id'), split=meta.get('split')), associationClock='recording_host_monotonic',
                physicalExposureSyncQualified=False,
                alignment=dict(stereoPairingClock='camera_device_ns', cameraAnchor='cam0_qr_clock' if left_clock else 'cam0_host_receipt',
                               tactileAssociation='latest_in_interval_not_after_cam0', tactileMaxAgeMs=TACTILE_MAX_AGE_S*1000,
                               tactileFile=tactile.relative_to(session).as_posix(),
                               tactileClock=timing, tactileWindowS=[tactile_start, tactile_end],
                               tactileWindowFirstSourceIndex=tactile_first, tactileSamples=len(tactile_times),
                               tactileMatchedCameraFrames=sum(frame['tactile'] is not None for frame in frames),
                               sdkMatchedCameraFrames=sum(frame['sdk'] is not None for frame in frames)),
                files=bindings,
                exoSession='derived/exo-session.json' if session_exo else None,
                worldFrame=attach_world(segment,frames,bindings), frames=frames)


def pack_capture(segment, destination, *, project=ROOT):
    """Archive original transport and exact interval indexes without claiming frame completeness."""
    data = capture_inputs(segment, project=project)
    session = segment.session
    start, end = data['startS'], data['endS']
    if end - start > 120:
        raise ValueError('The bounded export accepts at most 120 source seconds')
    destination = Path(destination)
    source_names = ('metadata.json', 'calibration.json', 'channels.json', 'camera.bin',
                    'camera-reads.csv', 'glove.bin', 'glove-reads.csv')
    from ego_capture.timing_profiles import FILE as timing_file

    source_documents = ('metadata.json', 'calibration.json', 'channels.json')
    if (session / timing_file).is_file():
        source_names += (timing_file,)
        source_documents += (timing_file,)
    originals = {name: digest(session / name) for name in source_names}
    key = fingerprint(dict(identity=segment.identity(), files=data['files'], original=originals,
                           exporter=digest(Path(__file__))))[:24]
    folder = destination / segment.key / key
    folder.mkdir(parents=True, exist_ok=True)
    archive, sidecar = folder / (segment.segment_id + '-aligned-ego.zip'), folder / 'manifest.json'
    if archive.is_file() and sidecar.is_file():
        value = read(sidecar)
        if value.get('archive_sha256') == digest(archive):
            return archive, sidecar, value
    manifest = dict(schema='ego-registered-capture-export-v1', **segment.identity(),
                    session=segment.recording_id, interval=dict(start_s=start, end_s=end),
                    clock=data['associationClock'], tactile_timing=data['alignment']['tactileClock'],
                    physical_sync_verified=False,
                    camera_frame_coverage='sampled QC previews plus original transport reads',
                    camera_slice_standalone_decodable=False,
                    source_sha256=originals, files=[])
    with NamedTemporaryFile(dir=folder, suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with ZipFile(temporary, 'w', compression=ZIP_DEFLATED) as package:
            def add(name, payload):
                package.writestr(name, payload)
                manifest['files'].append(dict(archive_path=name, bytes=len(payload),
                                              sha256=hashlib.sha256(payload).hexdigest()))
            add('interval.json', json.dumps(data, ensure_ascii=False).encode())
            import numpy as np
            alignment = data['alignment']
            _, sensor = tactile_window(session / alignment['tactileFile'], *alignment['tactileWindowS'],
                                       timing=alignment['tactileClock'], include_arrays=True)
            buffer = io.BytesIO()
            np.savez_compressed(buffer, **sensor)
            add('aligned/glove-signals.npz', buffer.getvalue())
            for name in source_documents:
                add('source/' + name, (session / name).read_bytes())
            for kind in ('camera', 'glove'):
                index = []
                offset = 0
                checksum = hashlib.sha256()
                with (session / (kind + '.bin')).open('rb') as raw, (
                        session / (kind + '-reads.csv')).open(encoding='utf-8-sig') as log, (
                        package.open('source/' + kind + '.bin', 'w', force_zip64=True)) as target:
                    for row in csv.DictReader(log):
                        if not start <= float(row['elapsed_s']) < end:
                            continue
                        size = int(row['length'])
                        position = int(row['offset'])
                        if not 0 <= size <= 8_000_000 or position < 0:
                            raise ValueError('Invalid capture read interval')
                        raw.seek(position)
                        content = raw.read(size)
                        if len(content) != size:
                            raise ValueError('Capture data is truncated')
                        target.write(content)
                        checksum.update(content)
                        index.append(dict(row, source_offset=position, offset=offset))
                        offset += size
                if not index:
                    raise ValueError('No ' + kind + ' reads inside selected interval')
                manifest['files'].append(dict(archive_path='source/' + kind + '.bin', bytes=offset,
                                              sha256=checksum.hexdigest()))
                add('source/' + kind + '-reads.json', json.dumps(index).encode())
            sdk = session / 'openxr_skeleton.jsonl'
            start_ns = int(read(session / 'metadata.json')['start_mono_ns'])
            if sdk.is_file():
                from ego_capture.glove_clock import session_hand_shape_clock, hand_shape_time_s
                shape_clock = session_hand_shape_clock(session)
                samples = [row for row in rows(sdk)
                           if start <= (hand_shape_time_s(row, start_ns, shape_clock) or float('-inf')) < end]
                add('source/openxr_skeleton.jsonl', ''.join(json.dumps(row) + '\n' for row in samples).encode())
            for frame in data['frames']:
                for name in frame['cameras']:
                    member = 'previews/' + '/'.join(Path(name).parts[-2:])
                    if member not in package.NameToInfo:
                        add(member, (project / name).read_bytes())
            package.writestr('manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2))
        manifest.update(archive_sha256=digest(temporary), archive_bytes=temporary.stat().st_size)
        os.replace(temporary, archive)
        publish_json(sidecar, manifest)
    finally:
        temporary.unlink(missing_ok=True)
    return archive, sidecar, manifest


def configuration_receipt(segment, selection, method):
    """Freeze configuration without passing it off as a simulator result."""
    metadata = read(segment.session / 'metadata.json')
    fields = dict(schema='ego-workflow-configuration-v1', **segment.identity(),
                  actualExecuted=False, method=method)
    if method == 'pipeline_object_config':
        from ego_object_priors import resolve
        selected = selection.get('object', 'recorded')
        object_id = metadata.get('object_id') if selected == 'recorded' else selected
        if not object_id:
            raise ValueError('录制物体缺少身份声明')
        fields['profile'] = resolve(object_id)
        fields['recordedObject'] = metadata.get('object_id')
        low, high = selection.get('sizeMin', 1), selection.get('sizeMax', 1)
        if any(type(value) not in (int, float) for value in (low, high)) or not 0 < low <= high:
            raise ValueError('物体尺寸范围无效')
        fields['sizeRange'] = [low, high]
    else:
        scene = selection.get('sceneSet', 'deployment')
        if scene not in {'deployment', 'source_scene', 'native_local', 'random100'}:
            raise ValueError('未知的环境配置')
        if scene == 'native_local':
            seed = selection.get('seed')
            if (selection.get('scene') not in {'baseline', 'near-left', 'near-tilt'} or
                    type(seed) is not int or not 0 <= seed <= 2**31 - 1):
                raise ValueError('请选择有效本地场景和随机种子')
        fields['targetScene'] = {k: selection.get(k) for k in ('robot','sceneSet','scene','seed','environment','engine')}
    fields['configurationSha256'] = fingerprint(fields)
    return fields


def publish_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False, mode='w', encoding='utf-8') as stream:
        temp = Path(stream.name)
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)

