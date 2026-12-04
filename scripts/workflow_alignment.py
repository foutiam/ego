"""Recording-wide spatial delivery and compatibility with historical segment alignment."""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import functools
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from workflow_segments import ROOT, VIEWER, Segments, read

if str(ROOT / 'code') not in sys.path:
    sys.path.insert(0, str(ROOT / 'code'))

NOT_ALIGNED = '录制空间坐标尚未就绪'
SLICE_SCHEMA = 'ego-segment-world-v1'
IDENTITY_KEYS = ('recordingId', 'mode', 'calibrationSha256', 'pairsSha256', 'implementationSha256', 'frameSource',
                 'packetsSha256', 'decoderSha256', 'wristLayouts', 'wristTagProfile', 'wristTagPixels', 'anchorDeviceNs',
                 'archivedGeometry', 'tableAxes', 'squareMm', 'originEvidence', 'headStereoProfile')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


RECORDING_WORLD = 'world-recording.json'


TABLE_AXES = 'x_right_y_up_z_out_of_board'
CAM0_AXES = 'cam0_optical_x_right_y_down_z_forward'


def recorded_origin(session, config):
    """Read the live anchor as a candidate, bound to the recorded calibration."""
    import numpy as np
    from ego_capture.ego_head_world import device_profile
    from ego_capture.exo_calibration import validate_board_square
    from workflow_spatial_reference import unpack

    path = session / 'recording-world-anchor.json'
    if not path.is_file():
        return None
    saved = read(path)
    if not isinstance(saved, dict) or saved.get('recording_id', session.name) != session.name:
        raise ValueError('实时锚点与录制身份不一致')
    settings = saved.get('config')
    origin = saved.get('kind')
    if (not isinstance(settings, dict) or origin not in ('cam0', 'table') or settings.get('origin') != origin
            or config and (config.get('origin') != origin or config.get('mode') != settings.get('mode')
                           or origin == 'table' and config.get('square_mm') != settings.get('square_mm'))):
        raise ValueError('实时锚点与录制时选择的原点不一致')
    source, stamp = saved.get('source'), saved.get('device_ns')
    if origin == 'table' and source == 'fixed_exo_table':
        if saved.get('axes') != TABLE_AXES or not saved.get('exo_anchor_id'):
            raise ValueError('固定 EXO 桌面原点记录不完整')
        return dict(mode='board', table_axes=TABLE_AXES, square_mm=validate_board_square(settings['square_mm']))
    if (type(stamp) not in (str, int) or not str(stamp).isdigit()
            or source != ('stereo_reference_exposure' if origin == 'cam0' else 'ego_stereo_charuco')
            or saved.get('axes') != (CAM0_AXES if origin == 'cam0' else TABLE_AXES)):
        raise ValueError('实时锚点的曝光、来源或坐标轴不完整')
    cal = read(session / 'calibration.json')
    device = session / 'device.json'
    identity = cal.get('camera_identity') or (read(device) if device.is_file() else {})
    observed = device_profile(cal['reported'], cal['reported_transforms'], identity)
    if saved.get('camera_calibration_id') != observed['calibration_id']:
        raise ValueError('实时锚点与录制双目标定不匹配')
    matrix = unpack(saved['cameraFromWorld'])
    if origin == 'cam0':
        if not np.allclose(matrix, np.eye(4), atol=1e-6):
            raise ValueError('CAM0 原点曝光必须在零点')
        return dict(mode='stereo', anchor_ns=str(stamp))
    return dict(mode='board', table_axes=TABLE_AXES, square_mm=validate_board_square(settings['square_mm']),
                anchor_ns=str(stamp), recorded_pose=saved['cameraFromWorld'])


def recorded_anchor_status(session, candidate):
    """'anchor_before_first_keyframe' when a live table anchor precedes the first keyframe of camera.bin
    (world_frame then checks the first decodable board exposure instead), else 'recorded_anchor_verified'."""
    from ego_capture.hevc_frames import packet_index
    from ego_capture.world_frame import ANCHOR_BEFORE_KEYFRAME, anchor_before_first_keyframe

    if candidate.get('table_axes') and candidate.get('anchor_ns') is not None:
        if anchor_before_first_keyframe(session, candidate['anchor_ns'], packet_index(session)) is not None:
            return ANCHOR_BEFORE_KEYFRAME
    return 'recorded_anchor_verified'


def build_recording_reference(session, destination, progress, *, decoded_frames=None):
    from ego_capture.exo_calibration import validate_board_square
    from ego_capture.world_frame import AnchorVerificationError, build

    frozen = world_anchor(session, include_recording=False) or {}
    if frozen.get('worldId'):
        board = frozen['worldId'].endswith(':table-charuco') or frozen.get('tableAxes')
        world = build(session, destination=destination, mode='board' if board else 'stereo',
                      square_mm=frozen.get('squareMm'), table_axes=frozen.get('tableAxes'),
                      anchor_ns=frozen.get('anchorDeviceNs'), progress=progress, recording_wide=True,
                      expected_world_id=frozen['worldId'], origin_evidence=frozen.get('originEvidence'),
                      decoded_frames=decoded_frames)
        return world, (world['inputs'].get('originEvidence') or dict(status='existing_reference'))

    config = read(session/'metadata.json').get('recording_world')
    if not isinstance(config, dict):
        config = {}
    path = session / 'recording-world-anchor.json'
    evidence = dict(anchorFileSha256=digest(path) if path.is_file() else None)

    def compute(status, **options):
        receipt = dict(evidence, status=status)
        world = build(session, destination=destination, progress=progress, recording_wide=True,
                      origin_evidence=receipt, decoded_frames=decoded_frames, **options)
        if world.get('tableAnchorVerification'):
            # Which decodable exposure stood in for a pre-keyframe live anchor, and how well it agreed.
            receipt = dict(receipt, tableAnchorVerification=world['tableAnchorVerification'])
        return world, receipt

    requested = config.get('origin')
    if requested == 'camera':
        # An imported, calibrated fixed camera can add a scene to a local recording.
        from workflow_spatial_reference import exo_sources
        for source in exo_sources(session):
            try:
                square, _, boards, _ = source(session)
                if not boards:
                    continue
                return compute('table_rebuilt', mode='board', table_axes=TABLE_AXES,
                               square_mm=validate_board_square(square))
            except (OSError, KeyError, TypeError, ValueError) as error:
                evidence['tableRejection'] = str(error)
        return compute('camera_observations', mode='camera')
    try:
        candidate = recorded_origin(session, config)
        if candidate:
            return compute(recorded_anchor_status(session, candidate), **candidate)
    except (AnchorVerificationError, KeyError, TypeError, ValueError) as error:
        evidence['anchorRejection'] = str(error)
        progress('录制原点未通过核验，改从原片重建')
    if config.get('origin') == 'table':
        try:
            return compute('table_rebuilt', mode='board', table_axes=TABLE_AXES,
                           square_mm=validate_board_square(config['square_mm']))
        except (AnchorVerificationError, KeyError, TypeError, ValueError) as error:
            evidence['tableRejection'] = str(error)
            return compute('camera_observations', mode='camera')
    try:
        return compute('cam0_rebuilt', mode='stereo')
    except AnchorVerificationError as error:
        evidence['anchorRejection'] = str(error)
        return compute('camera_observations', mode='camera')


def prepare_recording_world(session, progress, *, segments=None, decoded_frames=None, summary_key=None,
                            before_deliveries=lambda: None):
    """Publish camera observations and select one fixed reference when the evidence supports it."""
    from workflow_spatial_reference import RECORD, publish, select_reference

    session = Path(session)
    if summary_key is not None:
        # QC can refresh acceptance evidence from one published delivery without rebuilding geometry.
        return refresh_qc_summaries(session, segments=segments, keys=(summary_key,))
    folder = session/'derived'
    path = folder/RECORDING_WORLD
    if not (folder/'paired_frames.jsonl').is_file() or not (session/'calibration.json').is_file():
        raise ValueError('录制缺少双目帧索引或相机标定')
    progress('正在整理整段录制的空间坐标')
    from ego_capture import world_frame
    timing, started = {}, time.perf_counter()
    world_frame.LAST_TIMING.clear()
    world, origin = build_recording_reference(session, path, progress, decoded_frames=decoded_frames)
    timing.update(worldBuildS=round(time.perf_counter() - started, 2), measurement=dict(world_frame.LAST_TIMING))
    native_id = world['worldId']
    if native_id:
        origin = dict(origin, **world_anchor_from(world))
    origin['liveTrajectoryPreserved'] = (session/'recording-world.jsonl').is_file()
    ref = select_reference(session,native_id,world['inputs']['calibrationSha256'],'auto')
    publish(folder/RECORD,ref)
    registry = segments or Segments()
    timing['referenceS'] = round(time.perf_counter() - started - timing['worldBuildS'], 2)
    result = dict(status='ready', workingWorldId=ref['workingWorldId'], kind=ref['kind'],
                  referenceVersion=ref['referenceVersion'], origin=origin,
                  validFrames=world['validFrames'], totalFrames=world['totalFrames'], timing=timing)
    if registry.standalone:
        return result

    from workflow_delivery import write_delivery

    delivered = time.perf_counter()
    exo = before_deliveries()
    written, retimed, stale, whole = [], [], [], None
    registered = registry.registry / session.name / 'segments.json'
    for segment in (registry.items() if registered.is_file() else []):
        if segment.session != session or segment.legacy:
            continue
        dest = registry.viewer/'computed'/segment.key
        native = dest/'manifest-01-delivery.json'
        if native.is_file():
            # 2026-11-30: a delivery whose world inputs no longer match the rebuilt recording world (head-stereo
            # profile, square, calibration, world id, or the slice's poses) is re-aligned and rewritten below;
            # an unchanged one keeps its native geometry byte for byte.
            whole = whole or read(path)   # the published recording world, as align_segments slices it
            m = read(native)
            if delivery_stale(segment, whole, m, include_time=False):
                if whole.get('inputs', {}).get('mode') == 'camera':
                    write_delivery(segment.key,viewer=registry.viewer,segments=registry,project=registry.project)
                    written.append(segment.key)
                else:
                    stale.append(segment.key)
                continue
            if exo in ('built', 'remapped') or _time_model_stale(segment, m):
                write_delivery(segment.key, viewer=registry.viewer, segments=registry, project=registry.project)
                retimed.append(segment.key)
                continue
            from workflow_spatial_delivery import write_spatial
            w = m.get('worldFrame') or {}
            if w.get('worldId') == native_id and w.get('calibrationSha256') == ref['calibrationSha256']:
                write_spatial(m,dest,session)
            continue
        write_delivery(segment.key,viewer=registry.viewer,segments=registry,project=registry.project)
        written.append(segment.key)
    if written:
        # 01 display cache (30 fps preview videos + overlay) on each new delivery grid, as align_segments builds it;
        # without it the page falls back to the ~5 Hz QC preview frames.
        from workflow_frame_cache import ensure_cache
        progress(f'生成 {len(written)} 段的显示缓存')
        ensure_cache(written, registry)
    if stale:
        progress(f'{len(stale)} 段交付的世界系输入已变化，重写交付与显示缓存')
        align_segments(session.name, stale, segments=registry, progress=progress, viewer=registry.viewer,
                       stereo_quality=True)
    timing.update(deliveriesS=round(time.perf_counter() - delivered, 2), newSegments=written,
                  rewrittenSegments=stale, retimedSegments=retimed)
    if exo:
        result['exoObservations'] = exo
    return result


def refresh_qc_summaries(session, *, segments=None, keys=None):
    """Attach acceptance metadata without changing a published 01 input."""
    from workflow_delivery import FILENAME, delivery_sha256
    from workflow_qc_summary import write_summary
    from workflow_spatial_reference import publish

    registry = segments or Segments()
    if registry.standalone:
        return {}
    session = Path(session).resolve()
    chosen = [registry.resolve(key) for key in keys] if keys is not None else [
        item for item in registry.items() if not item.legacy and item.recording_id == session.name]
    result = {}
    for item in chosen:
        if item.legacy or item.session.resolve() != session:
            raise ValueError('验收汇总所选片段不属于该录制')
        folder = Path(registry.viewer) / 'computed' / item.key
        path = folder / FILENAME
        if not path.is_file():
            continue
        manifest = read(path)
        if any(manifest.get(k) != v for k, v in item.identity().items()):
            raise ValueError('已发布的 01 交付与当前片段不一致')
        digest = delivery_sha256(manifest)
        if digest != manifest['deliverySha256']:
            raise ValueError('已发布的 01 交付指纹不匹配')
        entry = write_summary(manifest, item, folder, registry.project)
        current = read(path)
        if current['deliverySha256'] != digest:
            raise ValueError('01 交付已更新，请用新交付生成验收汇总')
        if current.get('qcSummary') != entry:
            publish(path, dict(current, qcSummary=entry))
        result[item.key] = entry
    return result


def delivery_stale(segment, world, manifest, *, include_time=True):
    """True when a published segment delivery no longer matches the recording world just rebuilt: the world id,
    the slice's world inputs (IDENTITY_KEYS: calibration, head-stereo profile, square, anchor, ...), its poses, the
    delivery's pointer to the slice file, or the board height above the table (boardAboveTableM)."""
    path = slice_path(segment)
    recorded = segment.session / 'derived' / RECORDING_WORLD
    w = manifest.get('worldFrame') or {}
    from workflow_delivery import board_above_table
    board = board_above_table(segment.session)
    board_changed = (manifest['boardAboveTableM'] != board if 'boardAboveTableM' in manifest
                     else board.get('source') != 'default')
    if not path.is_file():
        world_sha = w.get('sha256')
        return ((bool(world.get('worldId')) or bool(world_sha))
                and (not world_sha or Path(w.get('path') or '').name != RECORDING_WORLD or world_sha != digest(recorded))
                or board_changed or (include_time and _time_model_stale(segment, manifest)))
    old = read(path)
    identity = {k: world['inputs'][k] for k in IDENTITY_KEYS if k in world['inputs']}
    start, end = segment.row['start_s'], segment.row['end_s']
    frames = [f for f in world['frames'] if start <= float(f['time_s']) < end]
    canon = lambda value: hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    referenced = recorded if Path(w.get('path') or '').name == RECORDING_WORLD else path
    return (old.get('worldId') != world['worldId'] or old.get('inputs') != identity
            or canon(old.get('frames')) != canon(frames)
            or bool(w.get('sha256') and w['sha256'] != digest(referenced))
            or board_changed or (include_time and _time_model_stale(segment, manifest)))


def _time_model_stale(segment, manifest):
    """The delivery's timeModel differs from the model now (a delivery from before the block: only when a review now
    applies, so untouched recordings keep their deliveries byte for byte)."""
    from workflow_delivery import time_model_block
    now = time_model_block(segment.session)
    if 'timeModel' in manifest:
        return manifest['timeModel'] != now
    return now.get('state') == 'confirmed'


def world_path(segment):
    return segment.session / 'derived/world-frame.json'


def slice_path(segment):
    return segment.session / 'derived/world-segments' / f'{segment.key}.json'


def settings_path(session):
    return Path(session) / 'derived/world-settings.json'


@functools.lru_cache(maxsize=64)
def _read_cached(path, size, modified):
    return read(Path(path))


def _read(path):
    stat = Path(path).stat()
    return _read_cached(str(path), stat.st_size, stat.st_mtime_ns)


@functools.lru_cache(maxsize=64)
def _file_sha_cached(path, size, modified):
    return digest(path)


def _file_sha(path):
    stat = Path(path).stat()
    return _file_sha_cached(str(path), stat.st_size, stat.st_mtime_ns)


def _same(a, b):
    return abs(float(a) - float(b)) < 1e-6


def _current(segment, identity):
    session = segment.session
    return (identity.get('recordingId') == segment.recording_id
            and identity.get('calibrationSha256') == _file_sha(session / 'calibration.json')
            and identity.get('pairsSha256') == _file_sha(session / 'derived/paired_frames.jsonl')
            and _head_stereo_sha(identity) == _bound_head_stereo(segment.recording_id))


def _head_stereo_sha(identity):
    return (identity.get('headStereoProfile') or {}).get('sha256')


def _bound_head_stereo(recording_id):
    """sha256 of the head-stereo profile the recording is bound to (None without a binding): a world built before
    the binding (or under another profile) is stale; worlds of recordings without a binding are unaffected."""
    from ego_capture.head_stereo_profiles import bound_sha256
    return bound_sha256(recording_id)


def segment_world(segment):
    """(world-like dict, path, problem) for this segment: its slice, or the legacy merged world frame."""
    path = slice_path(segment)
    if path.is_file():
        world = _read(path)
        if (world.get('segment') != segment.key or not _same(world.get('start_s'), segment.row['start_s'])
                or not _same(world.get('end_s'), segment.row['end_s'])):
            return world, path, NOT_ALIGNED
        if not _current(segment, world.get('inputs', {})):
            return world, path, '世界系与当前标定或帧索引不一致（stale），需重新对齐'
        return world, path, None
    path = segment.session / 'derived' / RECORDING_WORLD
    if path.is_file():
        world = _read(path)
        identity = world.get('inputs', {})
        full_index = segment.session / 'derived/recording-paired-frames.jsonl'
        paired_hash = identity.get('recordingPairsSha256')
        if (not _current(segment, identity) or identity.get('windows')
                or (paired_hash and (not full_index.is_file() or _file_sha(full_index) != paired_hash))):
            return world,path,'整段录制的空间定位与当前帧索引或标定不一致'
        ref_path = segment.session / 'derived/world-reference.json'
        local = identity.get('mode') == 'camera' and not world.get('worldId') and world.get('readableFrames', 0) > 0
        if not (world.get('validFrames') or local) or not ref_path.is_file():
            return world, path, NOT_ALIGNED
        ref = _read(ref_path)
        if ((local and (ref.get('kind') != 'camera' or ref.get('workingWorldId') is not None))
                or ref.get('nativeWorldId') != world.get('worldId') or ref.get('recordingId') != segment.recording_id
                or ref.get('calibrationSha256') != identity.get('calibrationSha256')):
            return world, path, '录制的工作坐标与双目定位版本不一致'
        return world, path, None
    path = world_path(segment)
    if not path.is_file():
        return None, None, NOT_ALIGNED
    world = _read(path)
    inputs = world.get('inputs', {})
    if not _current(segment, inputs):
        return world, path, '世界系与当前标定或帧索引不一致（stale），需重新对齐'
    entries = list(inputs.get('windowSegments') or []) + [w for w in inputs.get('windows') or [] if isinstance(w, dict)]
    if any(e.get('segment') in (segment.key, segment.segment_id) and _same(e.get('start_s'), segment.row['start_s'])
           and _same(e.get('end_s'), segment.row['end_s']) for e in entries):
        return world, path, None
    return world, path, NOT_ALIGNED


def alignment_state(segment):
    """{'aligned': True|False|None, 'reason': ...}; None means alignment does not apply (TouchScale)."""
    if segment.row.get('recording_format') == 'touchscale_rgbd':
        return dict(aligned=None, reason='TouchScale 录制没有双目世界系对齐')
    world, path, problem = segment_world(segment)
    if problem:
        return dict(aligned=False, reason=problem)
    if world['inputs'].get('mode') == 'camera':
        return dict(aligned=None, reason='逐帧 CAM0 观测已整理', source='camera_observations', worldId=None)
    return dict(aligned=True, reason=None, worldId=world.get('worldId'),
                source='segment_slice' if path==slice_path(segment) else 'recording_world_frame')


def delivery_status(segment, viewer=VIEWER):
    path = _data_root.data_dir(Path(viewer)) / 'computed' / segment.key / 'manifest-01-delivery.json'
    if not path.is_file():
        return None
    try:
        return read(path).get('status')
    except (OSError, ValueError):
        return None


def world_anchor(session, *, include_recording=True):
    """Resolve frozen spatial references before considering an unverified live anchor."""
    path = settings_path(session)
    settings = read(path) if path.is_file() else {}
    if settings.get('worldAnchor'):
        return settings['worldAnchor']
    existing = Path(session) / 'derived/world-frame.json'
    if existing.is_file():
        return world_anchor_from(read(existing))
    whole = Path(session) / 'derived' / RECORDING_WORLD
    if include_recording and whole.is_file():
        value = read(whole)
        if value.get('validFrames'):
            return world_anchor_from(value)
    return None


def _publish(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')), encoding='utf8')
    os.replace(tmp, path)


def refresh_working_reference(recording_id, *, segments=None, mode='auto', viewer=VIEWER):
    """Re-register an already aligned recording using only its native 01 files."""
    from workflow_spatial_delivery import write_spatial
    from workflow_spatial_reference import RECORD, publish, select_reference
    own = [s for s in (segments or Segments()).items() if s.recording_id == recording_id and not s.legacy]
    if not own:
        raise ValueError('该录制没有已登记片段')
    session = own[0].session
    calibration = _file_sha(session/'calibration.json')
    anchor = world_anchor(session) or {}
    inputs = []
    for s in own:
        folder = _data_root.data_dir(Path(viewer))/'computed'/s.key
        path = folder/'manifest-01-delivery.json'
        if not path.is_file():
            continue
        native = read(path)
        world = native.get('worldFrame') or {}
        if (native.get('recordingId') == recording_id and world.get('status')=='available'
                and world.get('calibrationSha256')==calibration
                and (not anchor.get('worldId') or world['worldId']==anchor['worldId'])):
            inputs.append((folder,native))
    native_ids = {m['worldFrame']['worldId'] for _,m in inputs}
    if len(native_ids)!=1:
        raise ValueError('需要一份已对齐且原生世界系一致的 01 交付')
    ref = select_reference(session, native_ids.pop(), calibration, mode)
    publish(session/'derived'/RECORD, ref)
    for folder, native in inputs:
        write_spatial(native, folder, session)
    return dict(recordingId=recording_id, worldReference=ref, reusedNativeSegments=len(inputs), segments={})


def align_segments(recording_id, keys=None, *, segments=None, progress=lambda _: None, write_deliveries=True,
                   viewer=VIEWER, frame_cache=True, stereo_quality=False):
    """Align the selected segments (default: every not-yet-aligned segment of the recording).

    A selected segment that is already aligned is re-aligned (explicit choice). Every other
    aligned segment keeps its slice and delivery byte for byte.
    """
    from ego_capture.world_frame import build
    segments = segments or Segments()
    own = [s for s in segments.items() if s.recording_id == recording_id and not s.legacy]
    if not own:
        raise ValueError('该录制还没有已登记片段')
    if any(s.row.get('recording_format') == 'touchscale_rgbd' for s in own):
        raise ValueError('TouchScale 录制没有双目世界系对齐')
    if keys:
        wanted = set(keys)
        chosen = [s for s in own if s.key in wanted]
        if len(chosen) != len(wanted):
            raise ValueError('所选片段不属于该录制或尚未登记')
    else:
        chosen = [s for s in own if not alignment_state(s)['aligned']]
    if not chosen:
        return dict(recordingId=recording_id, segments={}, message='所选片段都已对齐，未重新计算')
    chosen.sort(key=lambda s: (s.row['start_s'], s.key))
    session = chosen[0].session
    whole_path = session/'derived'/RECORDING_WORLD
    if whole_path.is_file() and _read(whole_path).get('inputs', {}).get('mode') == 'camera':
        return dict(recordingId=recording_id, segments={}, message='已按录制交付逐帧 CAM0 观测')
    anchor = world_anchor(session)
    progress(f'正在对齐 {len(chosen)} 个片段（已对齐片段保持不变）')
    staging = session / 'derived/world-segments' / f'.build-{time.strftime("%Y%m%d-%H%M%S")}.json'
    staging.parent.mkdir(parents=True, exist_ok=True)
    try:
        # Preserve historical board-native recordings. New recordings always keep stereo R.
        basis = anchor or {}
        board = basis.get('worldId', '').endswith(':table-charuco') or basis.get('tableAxes')
        # For a recording-wide build the existing table reference is already verified.
        # A segment may never see the board again, so slice the verified poses.
        merged = session / 'derived' / RECORDING_WORLD
        if merged.is_file() and basis.get('tableAxes'):
            whole = read(merged)
            if whole.get('worldId') != basis['worldId'] or not _current(chosen[0], whole['inputs']):
                raise ValueError('整段录制的桌面原点或标定已变化，请先重新整理')
            out = whole
        else:
            out = build(session, destination=staging, progress=progress, mode='board' if board else 'stereo',
                        windows=[(s.row['start_s'], s.row['end_s']) for s in chosen],
                        square_mm=basis.get('squareMm'), anchor_ns=basis.get('anchorDeviceNs'),
                        origin_evidence=basis.get('originEvidence'))
    finally:
        staging.unlink(missing_ok=True)
    if anchor and anchor.get('worldId') and out['worldId'] != anchor['worldId']:
        raise ValueError(f"新片段的世界系 {out['worldId']} 与本录制固定的世界系 {anchor['worldId']} 不一致，未写入")
    anchor = anchor or world_anchor_from(out)
    path = settings_path(session)
    settings = read(path) if path.is_file() else {}
    if settings.get('worldAnchor') != anchor:
        # Fix the recording's world once; later segments re-establish this anchor.
        _publish(path, dict(settings, worldAnchor=anchor))
    identity = {k: out['inputs'][k] for k in IDENTITY_KEYS if k in out['inputs']}
    report = {}
    for s in chosen:
        start, end = s.row['start_s'], s.row['end_s']
        frames = [f for f in out['frames'] if start <= float(f['time_s']) < end]
        _publish(slice_path(s), dict(
            schema=SLICE_SCHEMA, recordingId=recording_id, segment=s.key, segmentId=s.segment_id,
            start_s=start, end_s=end, worldId=out['worldId'], worldAnchor=anchor, convention=out['convention'],
            units=out['units'], inputs=identity, validFrames=sum(f['cameraFromWorld'] is not None for f in frames),
            totalFrames=len(frames), frames=frames))
        wrists = [w for f in frames for w in (f.get('wrists') or {}).values()]
        tags = {}
        for w in wrists:
            for idx in w.get('markerIds', []):
                tags[str(idx)] = tags.get(str(idx), 0) + 1
        report[s.key] = dict(segmentId=s.segment_id, frames=len(frames),
                             camera=sum(f.get('cameraFromWorld') is not None for f in frames),
                             wrist=sum(bool(w.get('worldFromWrist')) for w in wrists), tags=tags)
    from workflow_spatial_reference import RECORD, select_reference, publish
    ref = select_reference(session, out['worldId'], identity['calibrationSha256'], settings.get('mode','auto'))
    ref_path = session/'derived'/RECORD
    previous = read(ref_path) if ref_path.is_file() else {}
    publish(ref_path, ref)
    if write_deliveries:
        from workflow_delivery import write_delivery
        for s in chosen:
            progress(f'写出交付清单 · {s.segment_id}')
            # stereo_quality: re-measure the annotation (the calibration behind it may have changed)
            write_delivery(s.key, viewer=viewer, segments=segments, stereo_quality=stereo_quality)
        if frame_cache:
            # 01 segment display cache on each delivery grid (segments in parallel), then the
            # delivery is written again so its imageFrames port points at the cache.
            from workflow_frame_cache import build_many
            progress(f'生成 {len(chosen)} 段的显示缓存')
            for row in build_many([s.key for s in chosen]):
                report[row['seg']]['frameCache'] = row
        for s in chosen:
            _, manifest = write_delivery(s.key, viewer=viewer, segments=segments)
            report[s.key].update(deliveryStatus=manifest['status'], deliverySha256=manifest['deliverySha256'])
        # Other segments keep native manifests/caches; refresh just their W descriptors.
        from workflow_spatial_delivery import write_spatial
        for other in own:
            if other in chosen or (previous.get('referenceVersion') == ref['referenceVersion']
                                   and (_data_root.data_dir(Path(viewer))/'computed'/other.key/'manifest-01-spatial.json').is_file()):
                continue
            folder = _data_root.data_dir(Path(viewer))/'computed'/other.key
            native_path = folder/'manifest-01-delivery.json'
            if native_path.exists():
                native = read(native_path)
                w = native.get('worldFrame') or {}
                if w.get('worldId') == out['worldId'] and w.get('calibrationSha256') == identity['calibrationSha256']:
                    write_spatial(native, folder, session)
    return dict(recordingId=recording_id, worldId=out['worldId'], worldReference=ref, segments=report)


def world_anchor_from(world):
    world_id = str(world.get('worldId') or '')
    inputs = world.get('inputs', {})
    evidence = {'originEvidence': inputs['originEvidence']} if inputs.get('originEvidence') else {}
    if inputs.get('tableAxes'):
        return dict(worldId=world_id, source='recorded_stereo_charuco', tableAxes=inputs['tableAxes'],
                    squareMm=inputs['squareMm'], anchorDeviceNs=world.get('tableAnchorDeviceNs'), **evidence)
    if inputs.get('archivedGeometry'):
        return dict(worldId=world_id, source='archived_static_map', **evidence)
    tail = world_id.rsplit(':cam0-', 1)
    if len(tail) == 2 and tail[1].isdigit():
        return dict(worldId=world_id, anchorDeviceNs=tail[1], source='stereo_reference_exposure', **evidence)
    return dict(worldId=world_id, source=inputs.get('mode') or 'unknown', **evidence)


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Align registered segments of one recording.')
    parser.add_argument('recording')
    parser.add_argument('keys', nargs='*', help='seg- keys; default: every segment not yet aligned')
    parser.add_argument('--qc-summary', metavar='SEG', help='仅更新当前录制一个已交付片段的验收汇总')
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    if args.qc_summary:
        registry = Segments()
        segment = registry.resolve(args.qc_summary)
        if segment.recording_id != args.recording:
            parser.error('片段不属于指定录制')
        result = prepare_recording_world(segment.session, print, segments=registry, summary_key=segment.key)
        if not result:
            parser.error('该片段没有可核对的 01 交付')
        print(json.dumps(result, ensure_ascii=False, indent=1))
        return
    print(json.dumps(align_segments(args.recording, args.keys or None, progress=print), ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
