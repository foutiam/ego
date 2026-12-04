"""Source-bound 01 provenance and EXO playback, shared by both workbenches."""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
from bisect import bisect_left
from functools import lru_cache
import math
from pathlib import Path

from workflow_segments import ROOT, VIEWER, read


@lru_cache(maxsize=8)
def _read_json(path, size, modified):
    return read(path)


def _artifact(path, identity=None):
    try:
        stat = path.stat()
        value = _read_json(path, stat.st_size, stat.st_mtime_ns)
    except (OSError, ValueError):
        return {}
    if not isinstance(value, dict) or (identity and any(value.get(k) != v for k, v in identity.items())):
        return {}
    return value


def _fields(value, *keys):
    return {key: value[key] for key in keys if key in value} if isinstance(value, dict) else {}


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


@lru_cache(maxsize=4)
def _camera_receipts(path, size, modified):
    from workflow_capture_inputs import rows

    return {int(row['device_ns']): float(row['time_s']) for row in rows(path) if row.get('camera') == 0}


def _head_frames(segment, sampling, display):
    """Join the recorded CAM0 exposure identity to each of the 01 playback sources."""
    from workflow_capture_inputs import rows
    from ego_capture.hevc_frames import packet_index

    start, end = segment.row['start_s'], segment.row['end_s']
    receipts = {int(row[0]): row[2] for row in (display or {}).get('frames', [])}
    pairs = segment.session / 'derived/paired_frames.jsonl'
    if pairs.is_file():
        for row in rows(pairs):
            receipts.setdefault(int(row['device_ns']), row['t_s'])
    exposures = {ns: receipt for ns, receipt in receipts.items() if start <= receipt < end}
    grid = {int(row['left_device_ns']): row['time_s'] for row in sampling.get('frames', [])
            if row.get('left_device_ns') is not None}
    if grid.keys() - receipts.keys():
        index = packet_index(segment.session, project=ROOT)
        if index is not None:
            stat = index.stat()
            packets = _camera_receipts(index, stat.st_size, stat.st_mtime_ns)
            receipts.update({ns: packets[ns] for ns in grid.keys() - receipts.keys() if ns in packets})
    exposures.update({ns: receipts.get(ns) for ns in grid})
    return exposures, grid


def _bound_video(camera, track):
    relative = (camera.get('video') or {}).get('path')
    return (camera.get('present') is True and camera.get('role') == track.id and track.path is not None
            and isinstance(relative, str) and (_data_root.join(ROOT, relative)).resolve() == track.path)


def _bound_matches(camera, pts, grid, tolerance):
    """Use the already bound EXO exposure index for the exact 01 delivery grid."""
    times = (camera.get('frames') or {}).get('timeS') or []
    if len(times) != len(pts):
        return None
    indexed = sorted((time, index) for index, time in enumerate(times) if _finite(time))
    if not indexed:
        return {}
    axis = [time for time, _ in indexed]
    result = {}
    for head, target in grid.items():
        if not axis[0] <= target <= axis[-1]:
            continue
        i = bisect_left(axis, target)
        selected = min(range(max(0, i - 1), min(len(axis), i + 1)), key=lambda j: abs(axis[j] - target))
        if abs(axis[selected] - target) <= tolerance:
            result[head] = indexed[selected][1]
    return result


def _exo_sources(segment, app, metadata, manifest, sampling, display):
    tracks = app.exo_review_views(segment.session, metadata)
    camera = manifest.get('exoCamera') or {}
    declared = sorted(set(((metadata.get('capture_sources') or {}).get('exo') or {}))
                      | set(metadata.get('exo_live') or {}) | set(camera.get('declaredCameras') or []))
    if not tracks:
        return dict(declared=declared, cameras=[])
    exposures, grid = _head_frames(segment, sampling, display)
    cameras = []
    for track in tracks:
        view = track.describe(media=False)
        bound = _bound_video(camera, track)
        view['deliveryBound'] = bound
        if track.source == 'live' and not bound:
            profile = ((((metadata.get('recording_world') or {}).get('mono_exo_profiles') or {})
                        .get(track.id) or {}).get('profile_id'))
            if profile:
                view['recordedProfile'] = profile
        if bound:
            view['clock'] = _fields(camera.get('clock'), 'model', 'gridBasis', 'exoShiftMs', 'sigmaMs',
                                    'medianAbsResidualMs')
            view['intrinsics'] = _fields(camera.get('intrinsics'), 'model', 'holdoutRmsPx', 'fitSource')
            view['extrinsics'] = _fields(camera.get('extrinsics'), 'status', 'boardRmsPx', 'offlineBoardCheck')
        if view.get('frame_url'):
            pts = track.index[1]
            matches = {}
            fixed = _bound_matches(camera, pts, grid, track.match_tolerance) if bound else None
            for ns, receipt in exposures.items():
                if fixed is not None and ns in grid:
                    index = fixed.get(ns)
                    mode = (camera.get('clock') or {}).get('model')
                else:
                    index = track.frame_index(track.head_time(ns, receipt, metadata))
                    mode = track.sync
                if index is not None:
                    matches[str(ns)] = (index, pts[index], mode)
            view['matches'] = matches
            view['frameTotal'] = len(grid) or len(exposures)
            view['matchedFrames'] = sum(str(ns) in matches for ns in (grid or exposures))
            view['seekable'] = track.dimensions[3]
        cameras.append(view)
    return dict(declared=sorted(set(declared) | {track.id for track in tracks}), cameras=cameras)


def input_details(segment, app):
    from ego_capture.time_model import timing_for_recording        # 2026-12-01: the one per-recording time model
    from ego_capture.stereo_display import load_stereo_display

    folder, ref = segment.session, segment.identity()
    metadata = read(folder / 'metadata.json')
    if metadata.get('session_id') != segment.recording_id:
        raise ValueError('录制资料与当前片段不一致')
    manifest = _artifact(_data_root.viewer_data() / 'computed' / segment.key / 'manifest-01-delivery.json', ref)
    qc = _artifact(folder / 'derived/quality.json', {'session_id':segment.recording_id})
    calibration = _artifact(folder / 'calibration.json')
    sampling = manifest.get('sampling') or {}
    ports = manifest.get('ports') or {}
    world = manifest.get('worldFrame') or {}
    touch, shape = (ports.get(key) or {} for key in ('touch', 'handShape'))
    display = load_stereo_display(folder)
    timing, head_clock, _ = timing_for_recording(folder, metadata)
    preparation = _artifact(folder / 'derived/world-preparation.json')
    origin = preparation.get('origin') or {}
    if not world and preparation.get('status') == 'ready' and origin:
        world = dict(worldId=origin.get('worldId'), status='available',
                     **_fields(preparation, 'validFrames', 'totalFrames'))
    if world.get('worldId') and origin.get('worldId') != world['worldId']:
        origin = {}
    eye_map = ((calibration.get('eye_assignment') or {}).get('streams') or {})
    stereo_source = ((metadata.get('capture_sources') or {}).get('stereo') or {})
    wrist_layouts = metadata.get('wristMarkerLayouts') or {}
    wrists = {side: [item['idx'] for item in (layout.get('markers') or []) if 'idx' in item]
              for side, layout in wrist_layouts.items() if side in ('left', 'right') and isinstance(layout, dict)}
    stereo = _fields(manifest.get('headStereoCalibration'), 'source', 'serial', 'baselineMm', 'profileSource')
    stereo['profile'] = _fields((manifest.get('headStereoCalibration') or {}).get('profile'), 'version', 'sha256')
    stereo['eyeAssignment'] = {str(i): eye_map.get(f'/ego/camera/{i}/intrinsics') for i in (0, 1)}
    stereo['serial'] = stereo.get('serial') or stereo_source.get('camera_serial')
    stereo['recordedCalibration'] = bool(calibration.get('reported'))
    try:
        exo = _exo_sources(segment, app, metadata, manifest, sampling, display)
    except (OSError, ValueError, KeyError, TypeError):
        exo = dict(declared=[], cameras=[], unavailable=True)
    return dict(
        **ref, schema='ego-01-input-details-v1', startS=segment.row['start_s'], endS=segment.row['end_s'],
        recording=dict(name=metadata.get('name') or metadata.get('display_name'), createdAt=metadata.get('created_at'),
                       durationS=metadata.get('duration_s'), objectId=metadata.get('object_id'),
                       sceneId=metadata.get('scene_id'), format=manifest.get('recordingFormat') or
                       metadata.get('recording_format') or 'capture'),
        stereo=stereo, glove=dict(sides=metadata.get('glove_sides'), protocol=metadata.get('glove_wire_protocol'),
                                 wristTags=wrists, shapeSamples=shape.get('samplesByHand'),
                                 pressureChannels=((touch.get('cells') or {}).get('channels') or touch.get('channels')),
                                 channelMap=touch.get('channelMapSource'),
                                 baseline=_fields(touch.get('restBaseline'), 'source', 'provenance'),
                                 calibration=_fields(touch.get('clockAlignment'), 'status', 'offsetMs', 'sigmaMs', 'validated'),
                                 shapeClock=_fields(shape.get('clockAlignment'), 'status', 'offsetMs', 'sigmaMs', 'validated')),
        timing=dict(head=_fields(head_clock, 'mode', 'observations', 'median_abs_residual_ms'),
                    tactile=_fields(timing, 'status', 'source', 'scale', 'anchors', 'offsetMs', 'taskRangeS', 'timeModelSource', 'timeModelState', 'timeModelSha256'),
                    gridClock=_fields((sampling.get('contract') or {}).get('frameClock'), 'kind', 'mode'),
                    physicalExposureVerified=bool((sampling.get('contract') or {}).get('physical_exposure_sync_qualified'))),
        qc=dict(ready=bool(qc), pairs=qc.get('stereo_pairs_paired'),
                pairDelta=_fields(qc.get('stereo_pair_device_delta_ms'), 'median', 'max'),
                cache=_fields(display, 'fps')),
        world=dict(**_fields(world, 'worldId', 'status', 'validFrames', 'totalFrames'),
                   origin=_fields(origin, 'source', 'status', 'tableAxes', 'squareMm'),
                   boardAboveTableM=_fields(manifest.get('boardAboveTableM'), 'valueM', 'source')),
        delivery=dict(status=manifest.get('status'), frameCount=sampling.get('frameCount'),
                      hz=(sampling.get('contract') or {}).get('outputHz'),
                      inputs={key: port.get('status') for key, port in ports.items()
                              if key in ('images', 'handShape', 'touch', 'cameraWrists', 'camera')}),
        exo=exo)
