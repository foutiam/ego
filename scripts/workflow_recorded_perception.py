"""Bind the existing perception solvers to a reviewed recording interval."""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
from bisect import bisect_right
from pathlib import Path
import sys
import time

from workflow_segments import ROOT, VIEWER, read, fingerprint
from workflow_capture_inputs import prepared_interval, digest
from workflow_perception_contract import (DEFAULT_LIMIT_S, PerceptionTimeout, finite_json, method_limit_s, publish_json)

if str(ROOT / 'code') not in sys.path:
    sys.path.insert(0, str(ROOT / 'code'))


def _source(folder, relative):
    path = (folder / relative).resolve(strict=True)
    if not _data_root.within(path, folder.resolve()) or not path.is_file():
        raise ValueError('Perception input is outside its recording')
    return path


def local_input_dir(segment, registry):
    return (registry / segment.recording_id).resolve()


def raw_glove(segment, interval, check, *, compensate_touch=True):
    from ego_capture.contact_calibration import map_touch_time
    from visuotactile.pipeline import raw_reads
    from visuotactile.protocol import GloveDecoder, decode_emf, decode_pressure
    origin = int(read(segment.session / 'metadata.json')['start_mono_ns'])
    timing = interval.get('alignment', {}).get('tactileClock', {}) if compensate_touch else {}
    applied = timing.get('status') == 'applied'
    start, end = interval['startS'], interval['endS']
    clock_field = 'time_s'
    if applied:
        start, end = interval['alignment']['tactileWindowS']
        raw_start, raw_end = timing['taskRangeS']
        clock_field = 'alignedSessionTimeS'
    decoder = GloveDecoder()
    packets = []
    for data, _, stamp in raw_reads(segment.session, 'glove'):
        check()
        raw = (stamp - origin) / 1e9
        elapsed = map_touch_time(raw, timing)
        in_window = start <= elapsed < end and raw_start <= raw < raw_end if applied else elapsed >= start - .1
        for frame, offset in decoder.feed(data):
            if in_window:
                packets.append((elapsed, offset, decode_emf(frame), decode_pressure(frame)))
        if elapsed >= end or (applied and raw >= raw_end):
            break
    stamps = [packet[0] for packet in packets]
    for frame in interval['frames']:
        query = frame[clock_field]
        i = bisect_right(stamps, query) - 1
        yield packets[i] if i >= 0 and query - stamps[i] <= .1 else None


def calibration_input(segment, folder):
    path = folder / 'workflow-calibration.json'
    if not path.is_file():
        return {}
    path = _source(folder, path.name)
    value = read(path)
    if (value.get('schema') != 'ego-workflow-recording-calibration-v1'
            or value.get('recordingId') != segment.recording_id
            or value.get('recordingCalibrationSha256') != digest(segment.session / 'calibration.json')):
        raise ValueError('Workflow calibration belongs to a different recording or calibration revision')
    return value


def transform(spec):
    import numpy as np
    r, t = (np.asarray(spec[k], dtype=float) for k in ('rotation', 'translationM'))
    if (r.shape != (3, 3) or t.shape != (3,) or not np.isfinite(r).all() or not np.isfinite(t).all()
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(r), 1., atol=1e-5)):
        raise ValueError('Expected a finite, proper rigid transform')
    return r, t


def aligned_hand(frame, packet, calibration):
    """Return EMF/FABRIK in the same wrist frame; camera pose is independently optional."""
    import numpy as np
    from workflow_hand_ik import CHAINS, fabrik
    from visuotactile.skeleton_stream import NODE_NAMES
    sdk = frame['sdk']
    if not packet:
        return dict(reason='no_causal_glove_packet')
    elapsed, offset, emf, _ = packet
    report = dict(gloveByteEnd=offset, gloveReceiptS=elapsed, gloveFrameSequence=emf['frame_sequence'],
                  validMask=emf['valid_mask'], sourceEmf=emf, wristLocalPoints=None)
    if (not sdk or sdk.get('names') != list(NODE_NAMES)
            or sdk.get('coordinate_frame') != 'wrist_local' or sdk.get('position_unit') != 'm'):
        return dict(report, reason='no_matching_wrist_local_sdk')
    mount = calibration.get('wristFromEmf')
    if not mount or mount.get('validated') is not True:
        return dict(report, reason='missing_validated_emf_mount')
    if type(mount.get('handSideCode')) is not int or emf['hand_side'] != mount['handSideCode']:
        return dict(report, reason='emf_hand_side_mismatch')
    r, t = transform(mount)
    points = np.asarray(sdk['positions_local'], dtype=float)
    if points.shape != (25, 3) or not np.isfinite(points).all():
        return dict(report, reason='invalid_sdk')
    derived = points.copy()
    evidence = []
    for chain, sensor in zip(CHAINS, emf['fingers']):
        if not sensor['valid']:
            evidence.append(dict(status='unobserved_sdk_prior'))
            continue
        raw = np.asarray([sensor['position_mm'][i] for i in 'xyz']) * .001
        endpoint = r @ raw + t
        offsets = mount.get('tipOffsetsM')
        if offsets is not None:
            delta = np.asarray(offsets[len(evidence)], dtype=float)
            if delta.shape != (3,) or not np.isfinite(delta).all():
                raise ValueError('Invalid calibrated sensor-to-tip offset')
            endpoint += delta
        derived[chain], quality = fabrik(points[chain], endpoint)
        evidence.append(dict(status='derived_from_emf', rawSensorInWristM=(r @ raw + t).tolist(),
                             tipOffsetCalibrated=offsets is not None, **quality))
    if not any(item['status'] == 'derived_from_emf' for item in evidence):
        return dict(report, reason='no_valid_emf_finger')
    side=sdk.get('hand_side')
    wrist=frame.get('wrists',{}).get(side,{})
    world=wrist.get('worldFromWrist')
    positions=None
    if world is not None:
        rw,tw=transform(world)
        positions=(derived@rw.T+tw).tolist()
    return dict(report, wristLocalPoints=derived.tolist(), evidence=evidence, worldPointsM=positions,
                worldFromWrist=world, wristRegistration=wrist.get('status','unknown'))


TRACKING_NOT_HERE = '02 物体追踪经 pipeline_segment_02（run_segment）计算，不走录制感知入口'


def published_current(segment, stage, method):
    if stage != 'skeleton':
        return False
    from workflow_03_delivery_job import published_current as current
    return current(segment, method)


def run(segment, registry, stage, method, destination, *, check=lambda: None):
    started = time.monotonic()
    limit_s = method_limit_s(stage, method)
    warnings = []
    def limit():
        check()
        if time.monotonic() - started > limit_s:
            raise PerceptionTimeout(f'Perception interval exceeds the {limit_s:.0f} s limit of {method}')
    interval = prepared_interval(segment)
    folder = local_input_dir(segment, registry)
    status, reason = 'complete', None
    mask_bindings = []
    result = []
    extra = {}
    hand03 = False
    try:
        if interval.get('recordingFormat') == 'touchscale_rgbd':
            from workflow_touchscale import run as imported_perception
            result = imported_perception(segment, stage, method, interval, limit)
            if not any(row.get('valid') for row in result):
                status, reason = 'needs_input', '该录制当前方法未产生通过检查的结果。'
        elif stage != 'skeleton':
            # 02 object tracking on a registered segment runs through pipeline_segment_02 (workflow_02_seg
            # run_segment); the recording perception entry has no tracking path (retired 2026-11-30).
            raise ValueError(TRACKING_NOT_HERE)
        else:
            calibration = calibration_input(segment, folder)
            from workflow_03_seg import SEG_METHODS as HAND_SEG_METHODS
            hand03 = stage == 'skeleton' and method in HAND_SEG_METHODS
            # 03 segment methods read only the 01 delivery (touch / handSamples fields), never glove.bin.
            packets = [] if hand03 else list(raw_glove(segment, interval, limit, compensate_touch=stage != 'skeleton'))
            if stage == 'skeleton':
                from workflow_03_seg import run as run_03
                if hand03:
                    result, extra = run_03(segment, interval, method, calibration, limit)
                else:
                    result = [dict(time_s=frame['time_s'], **aligned_hand(frame, packet, calibration))
                              for frame, packet in zip(interval['frames'], packets)]
                    if not any(r.get('wristLocalPoints') for r in result):
                        raise ValueError('没有该录制的有效 EMF/FABRIK 配准帧；腕局部 SDK 和原始 EMF 仍可追溯。')
    except PerceptionTimeout as error:
        # The 03 runner publishes its own pointer; when that result is complete and current the run did its work,
        # only slower than its registered limit.
        if hand03 and published_current(segment, stage, method):
            warnings.append(dict(code='slow', message=str(error)))
            result = result or []
        else:
            status, reason = 'needs_input', str(error)
    except (OSError, ValueError, KeyError) as error:
        status, reason = 'needs_input', str(error)
    files = {str(segment.session / path): sha for path, sha in interval['files'].items()}
    glove_files = () if hand03 else (segment.session / 'glove.bin', segment.session / 'glove-reads.csv')
    for path in (*glove_files, folder / 'workflow-calibration.json'):
        if path.is_file():
            files[str(path)] = digest(path)
    files.update({entry['path']: entry['sha256'] for entry in mask_bindings})
    payload = dict(schema='ego-workflow-perception-v1', **segment.identity(), stage=stage, method=method,
                   status=status, reason=reason, files=files, frames=result, worldFrame=interval.get('worldFrame'),
                   sampleAssociation=interval['associationClock'] if interval.get('recordingFormat') else 'causal_recording_host_clock',
                   tactileTiming=interval.get('alignment', {}).get('tactileClock') if stage == 'tracking' else None,
                   physicalExposureSyncQualified=False, **extra)
    check()
    elapsed = time.monotonic() - started
    if elapsed > limit_s and not warnings:
        # The work is done: keep it and say it was slow instead of discarding it at the last step.
        warnings.append(dict(code='slow', message=f'took {elapsed:.0f} s, over the {limit_s:.0f} s limit of {method}'))
    payload.update(elapsedSeconds=round(elapsed, 1), limitSeconds=limit_s, warnings=warnings)
    publish_json(destination, finite_json(payload))
    return payload


def publish_current(segment, registry, payload):
    from workflow_segments import identifier
    method = identifier(payload['method'])
    path = local_input_dir(segment, registry) / 'perception' / segment.key / (method + '.json')
    publish_json(path, finite_json(payload))


def preview_results(segment, registry, interval):
    directory = local_input_dir(segment, registry) / 'perception' / segment.key
    for path in directory.glob('*.json'):
        try:
            result = read(path)
        except (OSError, ValueError):
            continue
        if (result.get('status') != 'complete' or path.stem != result.get('method')
                or any(result.get(k) != v for k, v in segment.identity().items())):
            continue
        bindings = result.get('files', {})
        if any(bindings.get(str(segment.session / key)) != sha for key, sha in interval['files'].items()):
            continue
        # Revalidate the recording and calibration inputs before exposing an old preview.
        roots = (segment.session.resolve(), local_input_dir(segment, registry))
        if any(not _data_root.within(Path(name).resolve(), roots[0]) and not _data_root.within(Path(name).resolve(), roots[1])
               or not Path(name).is_file() or digest(Path(name)) != sha for name, sha in bindings.items()):
            continue
        if [row['time_s'] for row in result['frames']] != [row['time_s'] for row in interval['frames']]:
            continue
        yield result['method'], result['frames']
