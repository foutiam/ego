"""Build the 01 delivery manifest for a registered workflow segment (seg-...).

The manifest lists, per 01 output port, the recorded file that supplies it, its hash and
whether it is usable. It never creates or repairs inputs: a missing world frame, wrist pose,
object prior or camera pose is reported in `missing`, and the delivery stays `needs_input`.

    python scripts/workflow_delivery.py <seg_id> [--write]

The manifest is written to viewer/computed/<seg>/manifest-01-delivery.json.
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import argparse
import functools
import hashlib
import json
import os
from pathlib import Path
import sys

from workflow_segments import ROOT, VIEWER, Segments, read
from workflow_delivery_contract import ANNOTATIONS, canonical_sha256, delivery_sha256, field_sha256

SCHEMA = 'ego-01-delivery-v1'
# contractVersion (in deliverySha256; readers check `schema`, which stays v1). v1.1 (2026-11-30): headStereoCalibration
# = which head-stereo intrinsics / extrinsics the world, wrists and wristSigma of this recording use - the profile bound
# at capture start (head_stereo_profiles, {serial, version, sha256}) or the device-reported values (warning
# head_stereo_factory_reported); boardAboveTableM (board carrier); handShape port ego-01-hand-shape-v2 (glove receipt
# clock, sdkHandShape offset). Takes effect only when a delivery is written again; published ones keep v1.
CONTRACT_VERSION = 'ego-01-delivery-v1.1'
SIDED_CONTRACT_VERSION = 'ego-01-delivery-v1.2'
HEAD_STEREO_SCHEMA = 'ego-01-head-stereo-calibration-v1'
FILENAME = 'manifest-01-delivery.json'
OUTPUT_HZ = 30
PORTS = ('recording', 'images', 'handSamples', 'touch', 'model', 'support', 'camera')
# One glove port per kind, with per-field fingerprints (fieldSha256) so a reader declaring 'touch.legacyChannels' (02)
# is not invalidated by the full cells, and one declaring 'handSamples.wrists' not by the EMF. Without
# derived/glove_cells.npz both ports stay byte-identical to v1.
TOUCH_PORT_VERSION = 'ego-01-touch-v2'
HAND_PORT_VERSION = 'ego-01-hand-samples-v2'
# handShape v2 (2026-11-30, contract v1.1): samples on the glove receipt clock (clockAlignment, station sdkHandShape
# offset -44 ms) instead of host_mono_ns; readers use ego_capture.glove_clock.hand_shape_time_s.
HAND_SHAPE_PORT_VERSION = 'ego-01-hand-shape-v2'
CELLS30_FILE = 'touch-cells30.npz'
RIGHT_CELLS30_FILE = 'touch-right-cells30.npz'
# Support is a prior; its absence does not block 01. The 01 preview cache is not a delivery port.
# model is optional since 2026-11-29: the object model is chosen in 02 (02-object-model.json, recording level);
# 01 still delivers the recorded 07 prior when the recording names one, as a fallback.
OPTIONAL_PORTS = frozenset({'support', 'model'})
COMPUTE = VIEWER / 'compute'
NOT_ALIGNED = '录制空间坐标尚未就绪'


def sha256_file(path):
    stat = Path(path).stat()
    return _sha256_cached(str(Path(path).resolve()), stat.st_size, stat.st_mtime_ns)


@functools.lru_cache(maxsize=256)
def _sha256_cached(path, size, modified):
    # Keyed by size and modification time, so a changed file is hashed again.
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


# Optional top-level delivery annotations that no node consumes as input: excluded from deliverySha256 (and they are
# not ports, so not in portSha256), so adding or refreshing one never makes a 02/03 result stale.
#   imageQuality (ego-01-image-quality-v1, ego_capture.image_quality): per eye ('left' / 'right') the grid frames that
#   are missing or lie between a packet loss and the next keyframe of that camera,
#   unusableFrames.<eye> = [{index, time_s, reason: 'packet_loss_until_keyframe' | 'missing_exposure', lossTimeS}].
#   wristSigma (ego-01-wrist-sigma-v1, ego_capture.wrist_sigma): per hand side, per grid frame the 1-sigma error of the
#   wrist point (sigmaMm, sigmaDeg) from the wrist tags, with its components {tagId, tagSizeMm, view, reprojPx,
#   stereoMm, disagree, imageUnusable}; null + reason where there is no tag / no usable image / no wrist. Each side's
#   block carries its own sha256; a method reads it by declaring the input 'handSamples.wristSigma' (workflow_freshness
#   resolves and checks it even when the delivery fingerprint is unchanged). It depends on imageQuality.
#   exoObservations (ego-01-exo-observations-v1, ego_capture.exo_wrists): the fixed EXO camera of the recording - video,
#   timestamps (host clock), intrinsics and the board-registered T_world_from_camera with its checks, and the
#   per-frame wrist-tag observations file. Input name 'exoObservations'.
#   exoCamera (ego-01-exo-camera-v1, ego_capture.exo_camera): the optional fixed EXO camera as a camera input - video
#   (path, frames, size, fps), every EXO frame's time on the 01 grid clock (clock model, gridBasis, exoShiftMs),
#   intrinsics and T_world_from_camera; no wrist observations. Always present on a delivery: present=false + reason
#   when the recording has no usable EXO camera. Own sha256; input name 'exoCamera'.
#   fusedWrists (ego-01-fused-wrists-v1, ego_capture.fused_wrists): per hand side, per grid frame the final 01 wrist
#   in the world from the head stereo (wrists + wristSigma) and the EXO camera (nearest EXO frame within +-33 ms,
#   host clock): {wrist{origin, axes}, sigmaMm, sigmaDeg, method stereo_only | exo_only | fused_ivw | none, conflict,
#   disagreeMm, sources{stereo, exo}}. Input name 'handSamples.fusedWrists'. wristSigma stays the stereo-only value.
#   warnings: delivery warnings that change no input (e.g. exo_not_integrated: the recording has an EXO camera but
#   the delivery carries no EXO observations).
#   stereoQuality (ego-01-stereo-quality-v1, ego_capture.stereo_quality): head-stereo consistency on the table board
#   over sampled exposures of the segment - per-eye board PnP reprojection (cam0 / cam1), the delivered two-eye joint
#   reprojection, epipolar RMS and the triangulated square vs the declared one; own sha256. No method input reads it
#   (not in workflow_freshness.ANNOTATION_INPUTS). Produced only for a new delivery or on explicit request
#   (write_delivery / annotate_delivery stereo_quality=True); an existing delivery keeps what it has.
def rows(path):
    with Path(path).open(encoding='utf-8-sig') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def describe_sampling(pairs, operation, hz):
    """Reuse the project sampling identity (viewer/compute/prepare_raw.py)."""
    if str(COMPUTE) not in sys.path:
        sys.path.insert(0, str(COMPUTE))
    from prepare_raw import describe_sampling as describe
    return describe(pairs, operation, hz)


def select_pairs(packet, operation, hz):
    if str(COMPUTE) not in sys.path:
        sys.path.insert(0, str(COMPUTE))
    from prepare_raw import select_pairs as select
    return select(packet, operation, hz)


class Delivery:
    def __init__(self, segment, project):
        self.segment = segment
        self.project = Path(project).resolve()
        self.ports = {}
        self.missing = []

    def where(self, path):
        path = Path(path).resolve()
        return _data_root.rel(path, self.project).as_posix() if _data_root.within(path, self.project) else path.as_posix()

    def ready(self, port, path, schema, *, sha256=None, **extra):
        self.ports[port] = dict(status='ready', path=self.where(path), sha256=sha256 or sha256_file(path),
                                schema=schema, **extra)

    def absent(self, port, reason, *, path=None, schema=None, sha256=None, **extra):
        if path is not None and sha256 is None and Path(path).is_file():
            sha256 = sha256_file(path)
        self.ports[port] = dict(status='missing', path=self.where(path) if path is not None else None,
                                sha256=sha256, schema=schema, reason=reason, **extra)
        self.missing.append(dict(port=port, reason=reason, optional=port in OPTIONAL_PORTS))


def coverage(count, total):
    """Recorded share of grid frames; reported only, no threshold."""
    return round(count / total, 6) if total else 0.0


def packet_index(segment, project):
    """Full-rate stereo exposure index (HEVC packets in camera.bin), when the recording has one."""
    from ego_capture.hevc_frames import packet_index as find_index
    return find_index(segment.session, project)


def capture_packet(segment, project):
    """Prefer every recorded exposure from the full-rate packet index; else the preview pair index."""
    session = segment.session
    index = packet_index(segment, project)
    if index is not None:
        packet = [[], []]
        transport = (session / 'camera.bin').stat().st_size
        for r in rows(index):
            if not 0 <= int(r['raw_begin']) < int(r['raw_end']) <= transport:
                raise ValueError('camera-packets.jsonl 指向 camera.bin 以外的字节范围')
            packet[int(r['camera'])].append(dict(time_s=float(r['time_s']), device_ns=int(r['device_ns'])))
        return [sorted(p, key=lambda r: r['device_ns']) for p in packet], 'full_rate_packets'
    return preview_packet(session), 'preview_pairs'


def preview_packet(session):
    """Left exposures come from the stereo pair index; right exposures from the cam1 frame index."""
    paired = [r for r in rows(session / 'derived/paired_frames.jsonl') if r.get('image1')]
    left = [dict(time_s=float(r['t_s']), device_ns=int(r['device_ns'])) for r in paired]
    index = session / 'derived/frames.jsonl'
    right = ([dict(time_s=float(r['t_s']), device_ns=int(r['device_ns']))
              for r in rows(index) if r.get('cam') == 1] if index.is_file() else [])
    if not right:
        # Without a cam1 index, take the paired cam1 exposure named by the image file.
        right = [dict(time_s=float(r['t_s']), device_ns=int(Path(r['image1']).stem)) for r in paired]
    return [sorted(left, key=lambda r: r['device_ns']), sorted(right, key=lambda r: r['device_ns'])]


def up_direction(world, identity):
    """Report the world up vector only when the world frame is defined against gravity."""
    mode = identity.get('mode')
    if mode == 'stereo':
        return dict(gUpWorld=None, gUpSource=dict(
            kind='not_gravity_aligned',
            basis='stereo world = cam0 of the anchor exposure (worldId ' + str(world.get('worldId')) + ')'
                  '; archived static-map frames use the legacy reference-stereo map; the recorded IMU (/ego/imu/0) '
                  'is not used by ego_capture.world_frame.build'))
    if mode == 'board':
        check = board_up_check(world)
        if check['passed']:
            return dict(gUpWorld=[0., 0., 1.], gUpSource=dict(
                kind='board_normal_camera_check',
                basis='world = ChArUco table frame (z out of the board face); +z taken as up because the recorded '
                      'cameras are above the board and look down at it (sign check below); not an IMU gravity '
                      'measurement, a tilted board tilts this up direction', check=check))
        return dict(gUpWorld=None, gUpSource=dict(
            kind='table_plane_unverified', basis='world = ChArUco table frame; its normal sign could not be checked '
                                                 'against the recorded cameras', check=check))
    return dict(gUpWorld=None, gUpSource=dict(kind='unknown', basis=f'world mode {mode!r}'))


BOARD_UP_MIN_HEIGHT_M = 0.05      # cameras at least this far above the board plane (median)
BOARD_UP_MAX_VIEW_DOT = -0.3       # median cos(angle) between the optical axis and +z: looking down by > ~17 deg


def board_up_check(world):
    """Sign check for a board world's +z as 'up': the camera centres are on the +z side of the board and the optical
    axes point down at it (a head-mounted ego camera over a table board). A board on a wall fails (horizontal view)."""
    import numpy as np
    heights, views = [], []
    for frame in world.get('frames') or []:
        pose = frame.get('cameraFromWorld')
        if not pose:
            continue
        rotation = np.asarray(pose['rotation'], float)
        translation = np.asarray(pose['translationM'], float)
        heights.append(float((-rotation.T @ translation)[2]))
        views.append(float((rotation.T @ np.array([0., 0., 1.]))[2]))
    if not heights:
        return dict(passed=False, frames=0, reason='no camera poses in the board world')
    height, view = float(np.median(heights)), float(np.median(views))
    return dict(passed=bool(height > BOARD_UP_MIN_HEIGHT_M and view < BOARD_UP_MAX_VIEW_DOT), frames=len(heights),
                medianCameraHeightM=round(height, 4), medianOpticalAxisDotUp=round(view, 4),
                rule=f'median camera height > {BOARD_UP_MIN_HEIGHT_M} m and median optical-axis . (+z) < {BOARD_UP_MAX_VIEW_DOT}')


def emf_mount(delivery):
    """The glove EMF→wrist mount from the recording's workflow calibration (03 needs it validated)."""
    path = _data_root.data_dir(delivery.project) / 'data/ego/derived' / delivery.segment.recording_id / 'workflow-calibration.json'
    if not path.is_file():
        candidate = path.with_name('emf-mount-fixed-candidate.json')
        if candidate.is_file() and read(candidate).get('decision'):
            # A fixed mount was considered and declined; 03 fits the hand per frame instead.
            return dict(emfMount=None, emfMountMissing='未采用固定安装标定，由 03 逐帧拟合',
                        emfMountCandidate=dict(path=delivery.where(candidate), sha256=sha256_file(candidate)))
        return dict(emfMount=None, emfMountMissing='本录制没有 workflow-calibration.json，缺少手套 EMF→手腕安装标定')
    value = read(path)
    mount = value.get('wristFromEmf')
    if not isinstance(mount, dict):
        return dict(emfMount=None, emfMountMissing='workflow-calibration.json 没有 wristFromEmf')
    return dict(emfMount=dict(path=delivery.where(path), sha256=sha256_file(path), schema=value.get('schema'),
                              validated=mount.get('validated') is True, validationNote=mount.get('validationNote'),
                              handSideCode=mount.get('handSideCode'), rotation=mount.get('rotation'),
                              translationM=mount.get('translationM')))


def activity_threshold(delivery):
    """A touch activity threshold exists only in the recording's workflow calibration."""
    path = _data_root.data_dir(delivery.project) / 'data/ego/derived' / delivery.segment.recording_id / 'workflow-calibration.json'
    value = read(path) if path.is_file() else {}
    threshold = value.get('activityThreshold') or value.get('tactileActivityThreshold')
    if threshold is None:
        return dict(activityThreshold=None, activityThresholdMissing=(
            '本录制没有 workflow-calibration.json，未记录触觉活动阈值' if not path.is_file()
            else 'workflow-calibration.json 未记录触觉活动阈值'))
    return dict(activityThreshold=threshold, activityThresholdSource=dict(path=delivery.where(path), sha256=sha256_file(path)))


def external_browser_capture(meta):
    """Browser glove streams joined to an independently recorded Seeker camera."""
    return meta.get('recording_origin') == 'browser_matrixhand_plus_seeker'


def recording_metadata(session):
    path = Path(session) / 'metadata.json'
    return read(path) if path.is_file() else {}


def camera_observation_ports(delivery, meta, grid, world_path):
    """Per-exposure camera and wrist-local observations survive loss of a scene pose."""
    import numpy as np
    session = delivery.segment.session
    images = delivery.ports['images']
    calibration = session/'calibration.json'
    stereo = getattr(delivery, 'head_stereo', None) or {}
    if images['status'] == 'ready' and stereo.get('source') in ('bound_profile', 'factory_reported'):
        # A bound head-stereo profile replaces calibration.json's device intrinsics / extrinsics for this recording.
        bound = (getattr(delivery, 'head_stereo', None) or {}).get('profile')
        delivery.ready('cameraObservations', calibration, 'ego-stereo-observations-v1',
                       frame='cam0_at_exposure', imagesPort='images', grid='sampling.frames',
                       clock='left_device_ns', units='m', **({'headStereoProfile': bound} if bound else {}))
    else:
        delivery.absent('cameraObservations', stereo.get('reason') or '缺少配对图像或可解析的录制双目标定', path=calibration)
    counts = {side: sum((row.get('wrists', {}).get(side) or {}).get('cameraFromWrist') is not None
                        for row in grid) for side in ('left', 'right')}
    attrs = dict(frame='cam0_at_exposure', units='m', grid='sampling.frames', join='leftDeviceNs',
                 field='frames[].wrists[side].cameraFromWrist', validFramesByHand=counts, gridFrames=len(grid))
    if any(counts.values()):
        delivery.ready('cameraWrists', world_path, 'ego-recording-world-v1', **attrs)
    else:
        delivery.absent('cameraWrists', '片段内没有可定位的腕标签', path=world_path, **attrs)
    hand_shape_port(delivery, meta)


def hand_shape_port(delivery, meta):
    """handShape: the recorded SDK wrist-local hand shape, for every capture recording (independent of the world /
    camera-observation ports and of GRID_V2_FROM_RECORDING). clockAlignment (ego_capture.glove_clock
    hand_shape_alignment) puts the samples on the glove receipt clock: bridge_timestamp_sec + station sdkHandShape
    offset; without it the port keeps host_mono_ns (bridge stdout arrival). Consumers use glove_clock.hand_shape_time_s.
    Port version HAND_SHAPE_PORT_VERSION (contract v1.1 bundle)."""
    import numpy as np
    if 'handShape' in delivery.ports:
        return
    session = delivery.segment.session
    shape = session/'openxr_skeleton.jsonl'
    start_ns = meta.get('start_mono_ns')
    sides = dict(left=0, right=0)
    segment = delivery.segment
    if str(ROOT / 'code') not in sys.path:
        sys.path.insert(0, str(ROOT / 'code'))
    from ego_capture.glove_clock import hand_shape_alignment, hand_shape_time_s
    try:
        options = {'station_path': session / 'glove-clock-station.json'} if external_browser_capture(meta) else {}
        shape_clock = hand_shape_alignment(session, **options)
    except (OSError, ValueError, KeyError):
        shape_clock = None
    if shape.is_file() and start_ns is not None:
        for row in rows(shape):
            side = row.get('hand_side')
            if (row.get('session_id') != segment.recording_id or side not in sides
                    or row.get('coordinate_frame') != 'wrist_local' or row.get('position_unit') != 'm'):
                continue
            elapsed = hand_shape_time_s(row, start_ns, shape_clock)
            if elapsed is None:
                continue
            if segment.row['start_s'] <= elapsed < segment.row['end_s']:
                points = np.asarray(row.get('positions_local', []), dtype=float)
                if points.ndim == 2 and points.shape[1] == 3 and len(points) and np.isfinite(points).all():
                    sides[side] += 1
    attrs = dict(frame='wrist_local', units='m', field='positions_local', portVersion=HAND_SHAPE_PORT_VERSION,
                 clock='bridge_timestamp_sec' if shape_clock else 'host_mono_ns',
                 recordingStartMonoNs=start_ns, samplesByHand=sides,
                 **({'clockAlignment': shape_clock} if shape_clock else {}),
                 # 2026-11-30: per-field fingerprints like touch / handSamples, so a reader declaring
                 # 'handShape.clockAlignment' does not depend on workflow_freshness's inline-object rule
                 fieldSha256=({'clockAlignment': shape_clock['sha256']} if shape_clock else {}))
    if any(sides.values()):
        delivery.ready('handShape', shape, 'ego-wrist-local-skeleton-jsonl', **attrs)
    else:
        delivery.absent('handShape', '当前片段没有可绑定的腕部局域手形样本', path=shape, **attrs)


def capture_delivery(delivery, meta, records, grid_source):
    segment = delivery.segment
    session = segment.session
    start, end = segment.row['start_s'], segment.row['end_s']
    side = str(meta.get('hand', '')).lower()

    glove_sides = meta.get('glove_sides')
    if not isinstance(glove_sides, list):
        glove_sides = ['left']
    raw = [session / name for name in ('metadata.json', 'calibration.json', 'camera.bin')]
    if 'left' in glove_sides:
        raw.append(session / 'glove.bin')
        if external_browser_capture(meta):
            raw.append(session / 'glove-reads.csv')
    if 'right' in glove_sides:
        raw.extend(session / name for name in ('glove_right.bin', 'glove_right-reads.csv'))
    lost = [p.name for p in raw if not p.is_file()]
    if lost:
        delivery.absent('recording', '缺少原始录制文件：' + '、'.join(lost), path=session / 'metadata.json')
    else:
        delivery.ready('recording', session / 'metadata.json', meta.get('schema', 'ego-capture-recording'),
                       files={p.name: sha256_file(p) for p in raw})

    paired = session / 'derived/paired_frames.jsonl'
    index = packet_index(segment, delivery.project)
    if grid_source == 'full_rate_packets' and not (session / 'channels.json').is_file():
        delivery.absent('images', '缺少 channels.json，无法解码 camera.bin 的 HEVC 包', path=index,
                        schema='ego-camera-packets-hevc-jsonl')
        images = None
    elif grid_source == 'full_rate_packets' and not (session / 'camera-reads.csv').is_file():
        delivery.absent('images', 'camera.bin 旁缺少 camera-reads.csv', path=index, schema='ego-camera-packets-hevc-jsonl')
        images = None
    elif grid_source == 'full_rate_packets':
        transport = session / 'camera.bin'
        delivery.ready('images', index, 'ego-camera-packets-hevc-jsonl', gridFrames=len(records),
                       coverage=coverage(len(records), len(records)),
                       transport=dict(path=delivery.where(transport), sha256=sha256_file(transport), codec='hevc',
                                      channels=delivery.where(session / 'channels.json'),
                                      channelsSha256=sha256_file(session / 'channels.json'),
                                      readsPath=delivery.where(session / 'camera-reads.csv'),
                                      readsSha256=sha256_file(session / 'camera-reads.csv')),
                       previewIndex=dict(path=delivery.where(paired), sha256=sha256_file(paired),
                                         schema='ego-paired-frames-jsonl'))
        images = None
    else:
        images = [r for r in rows(paired) if start <= float(r['t_s']) < end]
    root = session / 'derived'
    if images and not all((root / r[eye]).is_file() for r in images for eye in ('image', 'image1')):  # preview pairs only
        # Migrated station sessions keep previews only in the verified raw archive
        # (same fallback as workflow_capture_inputs.capture_inputs).
        if str(ROOT / 'code') not in sys.path:
            sys.path.insert(0, str(ROOT / 'code'))
        from ego_capture.world_frame import preview_archive
        archive = preview_archive(session, dict(calibrationSha256=sha256_file(session / 'calibration.json'),
                                                pairsSha256=sha256_file(paired)))
        root = archive if archive is not None else root
    unreadable = [r[eye] for r in (images or []) for eye in ('image', 'image1') if not (root / r[eye]).is_file()]
    if images is None:
        pass
    elif not images:
        delivery.absent('images', '片段区间内没有双目配对帧', path=paired)
    elif unreadable:
        delivery.absent('images', f'{len(unreadable)} 个双目图像文件缺失', path=paired)
    else:
        delivery.ready('images', paired, 'ego-paired-frames-jsonl', pairedFrames=len(images),
                       previewRoot=delivery.where(root))

    # The segment's own aligned world (its slice, or a legacy merged world frame that lists it);
    # never another interval of the recording.
    from workflow_alignment import RECORDING_WORLD, segment_world
    world, world_path, problem = segment_world(segment)
    status = None if world_path is None else 'not_aligned' if problem == NOT_ALIGNED else 'stale' if problem else 'available'
    by_ns = {str(r['leftDeviceNs']): r for r in (world or {}).get('frames', [])} if not problem else {}
    grid = [by_ns.get(str(r['left_device_ns']), {}) for r in records]
    world_block = None
    if world_path is not None:
        identity = world.get('inputs', {})
        world_block = dict(schema=world.get('schema'), path=delivery.where(world_path), sha256=sha256_file(world_path),
                           calibrationSha256=identity.get('calibrationSha256'), pairsSha256=identity.get('pairsSha256'),
                           implementationSha256=identity.get('implementationSha256'),
                           validFrames=world.get('validFrames'), totalFrames=world.get('totalFrames'),
                           worldId=world.get('worldId'), convention=world.get('convention'), units=world.get('units'),
                           status=status, **up_direction(world, identity))
        if identity.get('headStereoProfile'):
            world_block['headStereoProfile'] = identity['headStereoProfile']   # the profile the world was built with

    cameras = sum(bool(row.get('cameraFromWorld')) for row in grid)
    if world_path is not None and world_path.name == RECORDING_WORLD:
        world_block.update(validFrames=cameras,totalFrames=len(grid))
        if not problem:
            camera_observation_ports(delivery, meta, grid, world_path)
            if not world.get('worldId'):
                world_block['status'] = 'camera_only'
    if external_browser_capture(meta) and 'cameraObservations' not in delivery.ports:
        camera_observation_ports(delivery, meta, grid, world_path)
    hand_shape_port(delivery, meta)     # every capture recording (no-op when camera_observation_ports bound it)
    if problem:
        delivery.absent('camera', problem, path=world_path, schema=(world or {}).get('schema'))
    elif not cameras:
        delivery.absent('camera', f'30 Hz 帧网格的 {len(grid)} 帧都没有 cameraFromWorld', path=world_path,
                        schema=world.get('schema'), validGridFrames=0, gridFrames=len(grid), coverage=0.0)
    else:
        delivery.ready('camera', world_path, world.get('schema'), field='frames[].cameraFromWorld',
                       validGridFrames=cameras, gridFrames=len(grid), coverage=coverage(cameras, len(grid)))

    glove = session / 'glove.bin'
    if 'right' in glove_sides:
        right_glove_ports(delivery, grid, records, world_path, start, end)
    if 'left' not in glove_sides:
        return world_block

    wrists, sides = wrist_samples(records, grid, side)
    valid = sum(w['worldFromWrist'] is not None for w in wrists)
    hand = dict(side=side, wristSource=delivery.where(world_path) if world_path else None,
                validWristFrames=valid, gridFrames=len(wrists), coverage=coverage(valid, len(wrists)),
                sides=sides, wrists=wrists, wristsSha256=canonical_sha256(wrists), **emf_mount(delivery))
    profile = ((world or {}).get('inputs') or {}).get('wristTagProfile') if not problem else None
    if profile:
        # The wrist tag calibration archive profile the wrists were solved with (01 owns the archive).
        hand['calibrationProfile'] = {k: profile[k] for k in ('id', 'version', 'sha256', 'path', 'status', 'binding')}
    if side not in ('left', 'right'):
        delivery.absent('handSamples', f'录制元数据的手别无效：{meta.get("hand")!r}', path=glove, **hand)
    elif not glove.is_file():
        delivery.absent('handSamples', '缺少手套原始数据 glove.bin', path=glove, **hand)
    elif problem:
        delivery.absent('handSamples', '腕位姿不可用：' + problem, path=glove, schema='ego-glove-raw', **hand)
    elif not valid:
        delivery.absent('handSamples', f'{side} 腕在 30 Hz 帧网格的 {len(wrists)} 帧中有效 worldFromWrist 为 0',
                        path=glove, schema='ego-glove-raw', **hand)
    else:
        delivery.ready('handSamples', glove, 'ego-glove-raw', **hand)

    tactile = session / 'derived/glove_signals.npz'
    if not tactile.is_file():
        delivery.absent('touch', '缺少 derived/glove_signals.npz', path=tactile)
    else:
        import numpy as np
        with np.load(tactile, allow_pickle=False) as data:
            clock = np.asarray(data['time_s'], dtype=float)
            channels = int(np.asarray(data['raw_values']).shape[-1])
            labels = [str(x) for x in data['channel_labels']] if 'channel_labels' in data else None
            map_source = str(data['channel_map_source']) if 'channel_map_source' in data else None
        inside = int(((clock >= start) & (clock < end)).sum())
        mapping = dict(channelMap=labels, channelMapSource=dict(path=delivery.where(tactile), field='channel_labels',
                                                                 sha256=sha256_file(tactile), declared=map_source)
                       if labels else None,
                       channelMapMissing=None if labels else 'glove_signals.npz 没有 channel_labels',
                       **activity_threshold(delivery))
        if not inside:
            delivery.absent('touch', '片段区间内没有触觉采样（按录制原始时钟）', path=tactile)
        else:
            delivery.ready('touch', tactile, 'ego-glove-signals-npz', samplesInInterval=inside, channels=channels,
                           clock='recording_raw_time_s', **mapping)
            glove_frames_ports(delivery, session / 'derived/glove_cells.npz', clock, start, end, records)
    return world_block


def wrist_samples(records, grid, side):
    wrists = []
    for record, row in zip(records, grid, strict=True):
        wrist = (row.get('wrists') or {}).get(side) or {}
        entry = dict(leftDeviceNs=str(record['left_device_ns']), time_s=record['time_s'],
                     worldFromWrist=wrist.get('worldFromWrist'), status=wrist.get('status', 'absent'))
        if 'markers' in wrist:
            # Measured tag poses (aligned with a calibration-archive build): 03 checks the profile against them.
            entry['markers'] = [dict(idx=m['idx'], stereo=m.get('stereo'), worldFromMarker=m.get('worldFromMarker'))
                                for m in wrist['markers']]
        wrists.append(entry)
    sides = {}
    for name in ('left', 'right'):
        count = sum(bool(((row.get('wrists') or {}).get(name) or {}).get('worldFromWrist')) for row in grid)
        sides[name] = dict(validWristFrames=count, gridFrames=len(grid), coverage=coverage(count, len(grid)))
    return wrists, sides


def glove_frames_ports(delivery, cells, signals_clock, start, end, records):
    """touch v2 (+ cells, cells30, legacyChannels) and handSamples v2 (+ emf) from derived/glove_cells.npz.

    touch keeps every v1 field at the top level (readers of glove_signals.npz are unchanged); legacyChannels is a copy
    of that v1 block, so fieldSha256.legacyChannels == the v1 portSha256['touch'] (same 54 channels, same column order,
    byte_offsets and channel labels: the same file). Without the file nothing changes."""
    if not cells.is_file() or delivery.ports.get('touch', {}).get('status') != 'ready':
        return
    full, emf, why = cells_entries(delivery, cells, signals_clock, start, end, records)
    v1 = dict(delivery.ports['touch'])
    if full is None:
        delivery.ports['touch'] = dict(v1, portVersion=TOUCH_PORT_VERSION, legacyChannels=v1, cellsMissing=why,
                                       fieldSha256=dict(legacyChannels=canonical_sha256(v1)))
        return
    c30 = full.pop('cells30')
    fields = dict(legacyChannels=canonical_sha256(v1), cells=field_sha256(full))
    if c30:
        fields['cells30'] = field_sha256(c30)
    rest = rest_baseline_entry(delivery)
    if rest:
        fields['restBaseline'] = field_sha256(rest)
    delivery.ports['touch'] = dict(v1, portVersion=TOUCH_PORT_VERSION, legacyChannels=v1, cells=full, cells30=c30,
                                   fieldSha256=fields, **({'restBaseline': rest} if rest else {}),
                                   **({} if c30 else {'cells30Missing': f'{CELLS30_FILE} 未生成或与当前 glove_cells / 帧网格不一致'}))
    hand = delivery.ports.get('handSamples') or {}
    if emf and hand:
        base = dict(hand)
        delivery.ports['handSamples'] = dict(base, portVersion=HAND_PORT_VERSION, emf=emf,
                                             fieldSha256=dict(base=canonical_sha256(base), emf=field_sha256(emf),
                                                              wrists=base.get('wristsSha256')))
    clock = glove_clock_entry(delivery)
    if clock:
        # Glove raw time -> camera time mapping (consumers apply it; 01 does not shift glove data).
        for port in ('touch', 'handSamples'):
            entry = delivery.ports.get(port) or {}
            if entry.get('fieldSha256'):
                entry['clockAlignment'] = clock
                entry['fieldSha256']['clockAlignment'] = clock['sha256']


REST_BASELINE_FILE = 'derived/touch-baseline-inferred.json'


def recording_calibration_path(segment, project=ROOT):
    """The recording calibration 03 reads (data/ego/raw/sessions/<recording>/calibration.json, else the session's)."""
    primary = Path(project) / 'data/ego/raw/sessions' / segment.recording_id / 'calibration.json'
    local = Path(segment.session) / 'calibration.json'
    return primary if primary.is_file() else (local if local.is_file() else None)


def rest_baseline_entry(delivery):
    """touch.restBaseline: a resting baseline delivered by 01 only when the recording calibration has none (its
    touch_pressure_baseline 23x20 grid is missing) and the recording carries a derived one, e.g. inferred from a quiet
    window (provenance 'inferred'). Recordings whose calibration has the baseline get no field (unchanged)."""
    import numpy as np
    segment = delivery.segment
    if not getattr(segment, 'recording_id', None) or not getattr(segment, 'session', None):
        return None
    path = recording_calibration_path(segment, delivery.project)
    if path is not None:
        grid = ((read(path).get('touch_pressure_baseline') or {}).get('grid'))
        if grid is not None and np.asarray(grid).shape == (23, 20):
            return None
    derived = Path(delivery.segment.session) / REST_BASELINE_FILE
    if not derived.is_file():
        return None
    value = read(derived)
    pressure = value.get('touch_pressure_baseline') or {}
    if np.asarray(pressure.get('grid')).shape != (23, 20):
        return None
    return dict(path=delivery.where(derived), sha256=sha256_file(derived), schema=value.get('schema'),
                source=value.get('source'), provenance=value.get('provenance'), window=value.get('window'),
                contentSha256=canonical_sha256(dict(grid=pressure['grid'], legacy=value.get('touch_baseline'))),
                legacyChannels=value.get('touch_baseline_channels'), replaces='calibration.touch_pressure_baseline')


def glove_clock_entry(delivery):
    """touch/handSamples.clockAlignment (ego_capture.glove_clock): recordings from GRID_V2_FROM_RECORDING on, or any
    recording with a confirmed contact calibration (recording-time or post-hoc). Older recordings without one get no
    field, so their deliveries stay unchanged."""
    segment = delivery.segment
    session = getattr(segment, 'session', None)
    if not session or not getattr(segment, 'recording_id', None):
        return None
    if str(ROOT / 'code') not in sys.path:
        sys.path.insert(0, str(ROOT / 'code'))
    try:
        from ego_capture.glove_clock import clock_alignment
        meta = recording_metadata(session)
        # Only a clock calibration supplied with this external capture can shift its browser receipt timestamps.
        options = {'station_path': Path(session) / 'glove-clock-station.json'} if external_browser_capture(meta) else {}
        clock = clock_alignment(session, metadata=meta, **options)
    except (OSError, ValueError, KeyError, ImportError):
        return None
    if clock['status'] in ('applied', 'post_hoc') or str(segment.recording_id) >= GRID_V2_FROM_RECORDING:
        return clock
    return None


def cells30_path(delivery, side='left'):
    filename = RIGHT_CELLS30_FILE if side == 'right' else CELLS30_FILE
    return _data_root.data_dir(Path(delivery.viewer)) / 'computed' / delivery.segment.key / filename


def cells_entries(delivery, cells, signals_clock, start, end, records, *, side='left'):
    """(cells entry with its cells30 sub-entry or None, emf entry or None, None) or (None, None, reason).

    cells: recording-level full-rate 23x20 frames (time_s, valid, cells) on the glove_signals clock; samplesInInterval
    counts the receipts in the segment interval. emf: the same frames' EMF for handSamples. cells30: the segment's
    30 Hz file when it was built from this cells file on this delivery grid."""
    import numpy as np
    with np.load(cells, allow_pickle=False) as data:
        if str(data['schema']) != 'ego-glove-cells-v2' or np.asarray(data['cells']).shape[1:] != (23, 20):
            return None, None, 'derived/glove_cells.npz 格式不对（需要 ego-glove-cells-v2）'
        clock = np.asarray(data['time_s'], dtype=float)
        summary = json.loads(str(data['summary']))
        has_emf = 'emf' in data.files
    if signals_clock is not None and not np.array_equal(clock, signals_clock):
        return None, None, 'derived/glove_cells.npz 与 glove_signals.npz 不逐帧一致'
    if side == 'right':
        session = delivery.segment.session
        raw, reads = session / 'glove_right.bin', session / 'glove_right-reads.csv'
        if (summary.get('side') != 'right' or not raw.is_file() or not reads.is_file()
                or summary.get('sourceSha256') != sha256_file(raw)
                or summary.get('sourceReadsSha256') != sha256_file(reads)):
            return None, None, '右手压力缓存与原始录制或接收索引不一致'
    digest = sha256_file(cells)
    inside = int(((clock >= start) & (clock < end)).sum())
    entry = dict(path=delivery.where(cells), sha256=digest, schema='ego-glove-cells-v2', field='cells', timeField='time_s',
                 validField='valid', shape=[23, 20], dtype='uint8', byteOfCell='6 + 20*r + c', clock='recording_raw_time_s',
                 contentSha256=summary['cellsContentSha256'], samplesInInterval=inside, intervalS=[start, end])
    emf = None
    if has_emf and summary.get('emfContentSha256'):
        emf = dict(path=delivery.where(cells), sha256=digest, schema='ego-glove-cells-v2', field='emf', unit='mm',
                   timeField='time_s', validField='emf_valid', quaternionField='emf_quaternion', handSideField='emf_hand_side',
                   sequenceFields=['emf_stream_sequence', 'emf_frame_sequence'], shape=[5, 3], dtype='float64',
                   decoder='visuotactile.protocol.decode_emf', clock='recording_raw_time_s',
                   contentSha256=summary['emfContentSha256'], samplesInInterval=inside, intervalS=[start, end])
    c30 = cells30_path(delivery, side)
    current = None
    if c30.is_file():
        with np.load(c30, allow_pickle=False) as data:
            s30 = json.loads(str(data['summary']))
            grid = np.asarray(data['gridTimeS'], float)
        if s30.get('sourceCellsSha256') == digest and np.array_equal(grid, [float(r['time_s']) for r in records]):
            current = dict(path=delivery.where(c30), sha256=sha256_file(c30), schema=s30['schema'], field='cells30',
                           validField='valid30', receiptField='receiptTimeS', gridField='gridTimeS', maxAgeS=s30['maxAgeS'],
                           frames=s30['frames'], validFrames=s30['validFrames'], contentSha256=s30['cells30ContentSha256'])
    entry['cells30'] = current
    return entry, emf, None



def right_glove_ports(delivery, grid, records, world_path, start, end):
    """Deliver the independently recorded right glove and the wrist samples from its own track."""
    session = delivery.segment.session
    raw = session / 'glove_right.bin'
    cells = session / 'derived/glove_right_cells.npz'
    if not cells.is_file():
        delivery.absent('touchRight', '右手压力尚未整理', path=cells, side='right', portVersion=TOUCH_PORT_VERSION)
        return
    full, emf, reason = cells_entries(delivery, cells, None, start, end, records, side='right')
    if full is None or not full['samplesInInterval']:
        delivery.absent('touchRight', reason or '片段内没有右手触觉采样', path=cells,
                        side='right', portVersion=TOUCH_PORT_VERSION)
        return

    # Capture's tactile review measures the left stream. The right stream retains its own receipt clock.
    alignment = dict(side='right', status='none', method=None, scale=None, offsetMs=None, validated=False,
                     source='host_receipt', recordingCalibration='not_measured_for_right')
    alignment['sha256'] = canonical_sha256(alignment)
    c30 = full.pop('cells30')
    fields = dict(cells=field_sha256(full), clockAlignment=alignment['sha256'])
    if c30 is not None:
        fields['cells30'] = field_sha256(c30)
    delivery.ready('touchRight', cells, full['schema'],
                   side='right', portVersion=TOUCH_PORT_VERSION, samplesInInterval=full['samplesInInterval'],
                   channels=23 * 20, clock=full['clock'], legacyChannels=None, restBaseline=None,
                   cells=full, cells30=c30, clockAlignment=alignment, fieldSha256=fields)

    wrists, sides = wrist_samples(records, grid, 'right')
    if emf is None and not sides['right']['validWristFrames']:
        return
    wrist_hash = canonical_sha256(wrists)
    base = dict(side='right', wristSource=delivery.where(world_path) if world_path else None,
                **sides['right'], sides=sides, wrists=wrists, wristsSha256=wrist_hash, emfMount=None,
                emfMountMissing='未核验右手的 EMF 到腕部安装标定')
    if not sides['right']['validWristFrames'] and external_browser_capture(recording_metadata(session)):
        delivery.absent('handSamplesRight', '片段内没有右腕 worldFromWrist', path=raw, schema='ego-glove-raw', **base)
    else:
        delivery.ready('handSamplesRight', raw, 'ego-glove-raw', **base)
    entry = delivery.ports['handSamplesRight']
    hand_fields = dict(base=canonical_sha256(entry), wrists=wrist_hash, clockAlignment=alignment['sha256'])
    if emf is not None:
        hand_fields['emf'] = field_sha256(emf)
    entry.update(portVersion=HAND_PORT_VERSION, emf=emf, clockAlignment=alignment, fieldSha256=hand_fields)


def write_cells30(delivery_manifest, *, viewer=VIEWER, project=ROOT, side='left'):
    """Publish a single glove stream's cells on the segment's 30 Hz grid."""
    if str(Path(project) / 'code') not in sys.path:
        sys.path.insert(0, str(Path(project) / 'code'))
    from ego_capture.glove_cells import build_segment_cells30
    port, filename = ('touchRight', RIGHT_CELLS30_FILE) if side == 'right' else ('touch', CELLS30_FILE)
    cells = (delivery_manifest['ports'].get(port) or {}).get('cells')
    if not cells:
        return None
    grid = [float(r['time_s']) for r in delivery_manifest['sampling']['frames']]
    return build_segment_cells30(_data_root.join(Path(project), cells['path']), grid,
                                 _data_root.data_dir(Path(viewer)) / 'computed' / delivery_manifest['clip'] / filename)


def touchscale_delivery(delivery, meta, records):
    from workflow_touchscale import source_paths
    session = delivery.segment.session
    paths = source_paths(session, meta)
    episode = paths['episode']
    if not episode.is_file():
        delivery.absent('recording', '缺少 TouchScale episode.h5', path=episode)
    else:
        delivery.ready('recording', session / 'metadata.json', meta.get('schema'),
                       files={'metadata.json': sha256_file(session / 'metadata.json'), episode.name: sha256_file(episode)})
    video = paths['rgb_head']
    if video.is_file():
        delivery.ready('images', video, 'touchscale-rgb-head-mp4', gridFrames=len(records))
    else:
        delivery.absent('images', '缺少头部 RGB 视频', path=video)
    hand = str(meta.get('primary_hand', '')).lower()
    wrists = [dict(leftDeviceNs=str(r['left_device_ns']), time_s=r['time_s'], worldFromWrist=None, status='absent')
              for r in records]
    delivery.absent('handSamples', 'TouchScale 录制没有世界系腕位姿（worldFromWrist），有效腕位姿为 0',
                    path=paths.get('tactile_' + hand, episode), schema='touchscale-hand-npz',
                    side=hand, validWristFrames=0, gridFrames=len(records), wrists=wrists)
    tactile = paths.get('tactile_' + hand)
    if tactile is not None and tactile.is_file():
        delivery.ready('touch', tactile, 'touchscale-hand-npz', side=hand)
    else:
        delivery.absent('touch', '缺少主手触觉数据', path=tactile)
    delivery.absent('camera', 'TouchScale 录制没有世界系相机位姿（cameraFromWorld）', path=paths['calibration'],
                    schema='touchscale-head-param')
    return None


def interval_records(segment, meta, project):
    start, end = segment.row['start_s'], segment.row['end_s']
    if meta.get('recording_format') == 'touchscale_rgbd':
        from workflow_touchscale import capture
        frames = capture(segment)['frames']
        # One head RGB exposure per frame; there is no second camera exposure to pair.
        left = [dict(time_s=f['time_s'], device_ns=int(f['deviceNs'])) for f in frames]
        packet = [left, left]
        source = 'touchscale_head_rgb'
    else:
        packet, source = capture_packet(segment, project)
    operation = dict(start_s=start, end_s=end)
    clock = None
    if (external_browser_capture(meta) and source == 'full_rate_packets'
            and meta.get('clock_alignment') == 'browser_and_seeker_qr_optical_fit'):
        # The importer already transformed each packet's device time with the recording's QR fit.
        # A second receipt fit would erase its provenance and mislabel the synthetic host receipts.
        provenance = meta.get('import_time_provenance') or {}
        clock = dict(version=2, kind='seeker_to_browser_optical_qr', physicalExposureSyncQualified=False,
                     sourceField='camera-packets.jsonl:time_s', report=provenance.get('headFit'),
                     validationP95Ms=provenance.get('headToBrowserP95MsInterleaved'))
    elif meta.get('recording_format') != 'touchscale_rgbd' and device_clock_grid(segment):
        packet, clock = device_clock_packet(packet, qr_camera_model(segment, meta))
    pairs = select_pairs(packet, operation, OUTPUT_HZ)
    sampling = describe_sampling(pairs, operation, OUTPUT_HZ)
    if external_browser_capture(meta) and source == 'full_rate_packets':
        native_pairs = select_pairs(packet, operation, 'native')
        matched = {r['device_ns'] for l, r in native_pairs if abs(l['device_ns'] - r['device_ns']) <= 5_000_000
                   and start <= r['time_s'] < end}
        sampling['recordedExposures'] = dict(
            byCamera={eye: sum(start <= row['time_s'] < end for row in stream)
                      for eye, stream in zip(('cam0', 'cam1'), packet)},
            uniqueRightWithin5ms=len(matched))
    if clock is not None:
        # Grid v2: the frame clock is part of the sampling identity.
        sampling['samplingContract'] = dict(sampling['samplingContract'], frameClock=clock)
        identity = dict(contract=sampling['samplingContract'], operation=sampling['operation'],
                        frames=sampling['source_exposures'])
        sampling['samplingIdentitySha256'] = hashlib.sha256(json.dumps(
            identity, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    return sampling, source


# Grid v2 (2026-11-29): recordings from this one on, without a validated QR camera clock, keep every exposure. Their
# host receipt stamps are coarse (~15.6 ms ticks), so two exposures can share one; v1 kept only the first of them.
# v2 orders frames by the camera's own device_ns and maps it to the recording host clock with a whole-recording
# linear fit per camera. Earlier recordings keep grid v1 unchanged.
GRID_V2_FROM_RECORDING = '20261129-223121'
GRID_V2 = 'device_ns_linear_fit_to_host_receipt'


def device_clock_grid(segment):
    """Grid v2 (every exposure, device_ns order) for recordings imported from GRID_V2_FROM_RECORDING on."""
    return str(segment.recording_id) >= GRID_V2_FROM_RECORDING


def qr_camera_model(segment, meta):
    """The ego QR camera model (offset_and_drift or offset_only_qr) mapping device time to the host clock, or None."""
    try:
        if str(ROOT / 'code') not in sys.path:
            sys.path.insert(0, str(ROOT / 'code'))
        from ego_capture.contact_calibration import capture_camera_clock
        camera, path = capture_camera_clock(Path(segment.session))
    except (OSError, ValueError, KeyError):
        return None
    if camera is None:
        return None
    return dict(camera, report=Path(path).name, startMonoS=meta['start_mono_ns'] / 1e9)


def device_clock_packet(packet, qr=None):
    """(packet with time_s = host-clock time from device_ns, clock report). With a QR camera model (both eyes share
    the device clock): its mapping. Otherwise per camera, least squares host_receipt_s = a + b * device_s over the
    whole recording. The receipt stamp itself is kept as receipt_time_s."""
    import numpy as np
    if qr is not None:
        out, cameras = [], []
        for eye, rows_ in enumerate(packet):
            device = np.asarray([int(r['device_ns']) for r in rows_], np.int64)
            if len(device) > 1 and np.any(np.diff(device) <= 0):
                raise ValueError('相机设备时间不是严格递增')
            mapped = (qr['host_mono_at_origin_s'] - qr['startMonoS']
                      + qr['scale'] * (device / 1e9 - qr['source_origin_s']))
            receipt = np.asarray([float(r['time_s']) for r in rows_])
            resid = (receipt - mapped) * 1000
            out.append([dict(r, time_s=float(t), receipt_time_s=float(r['time_s'])) for r, t in zip(rows_, mapped)])
            cameras.append(dict(camera=eye, frames=len(rows_), receiptMinusQrMs=dict(
                median=round(float(np.median(resid)), 3), p95=round(float(np.percentile(np.abs(resid), 95)), 3))))
        return out, dict(version=2, kind='device_ns_qr_' + qr['mode'], physicalExposureSyncQualified=False,
                         qrReport=qr['report'], mode=qr['mode'], codes=qr.get('codes'),
                         estimatedPrecisionMs=qr.get('estimated_precision_ms'), cameras=cameras,
                         note='camera device_ns mapped to the host clock by the QR camera model'
                              + (' (offset from QR codes, drift from the receipt fit)' if qr['mode'] == 'offset_only_qr' else ''))
    out, cameras = [], []
    for eye, rows_ in enumerate(packet):
        if len(rows_) < 10:
            raise ValueError('设备时钟拟合需要至少 10 帧')
        device = np.asarray([int(r['device_ns']) for r in rows_], np.int64)
        if np.any(np.diff(device) <= 0):
            raise ValueError('相机设备时间不是严格递增')
        x = (device - device[0]) / 1e9
        y = np.asarray([float(r['time_s']) for r in rows_])
        slope, intercept = np.polyfit(x, y, 1)
        fit = intercept + slope * x
        resid = (y - fit) * 1000.
        out.append([dict(r, time_s=float(t), receipt_time_s=float(r['time_s'])) for r, t in zip(rows_, fit)])
        cameras.append(dict(camera=eye, frames=len(rows_), deviceOriginNs=str(int(device[0])), interceptS=float(intercept),
                            scale=float(slope), residualMs=dict(rms=round(float(np.sqrt(np.mean(resid ** 2))), 3),
                                                                p95=round(float(np.percentile(np.abs(resid), 95)), 3),
                                                                max=round(float(np.abs(resid).max()), 3)),
                            equalReceiptStamps=int(len(y) - len(np.unique(y)))))
    return out, dict(version=2, kind=GRID_V2, physicalExposureSyncQualified=False, cameras=cameras,
                     note='camera device_ns mapped to the recording host clock (receipt stamps, ~15.6 ms ticks) by a '
                          'whole-recording linear fit; no exposure dropped for an equal receipt stamp; not a QR clock')


def model_port(delivery, meta, priors):
    object_id = meta.get('object_id')
    if meta.get('recording_format') == 'touchscale_rgbd':
        from workflow_touchscale import source_paths
        mesh = source_paths(delivery.segment.session, meta)['obj']
        if mesh.is_file():
            delivery.ready('model', mesh, 'wavefront-obj', objectId=object_id)
        else:
            delivery.absent('model', f'缺少物体网格 {mesh.name}', path=mesh)
        return
    try:
        profile = priors(object_id)
    except (ValueError, KeyError, TypeError, OSError) as error:
        delivery.absent('model', f'物体 {object_id!r} 没有 07 物体先验：{error}')
        return
    from ego_object_priors import CATALOG
    assignment = meta.get('objectAssignment')
    # Capture-time object choices carry no objectAssignment and stay as before; a later hint is recorded as such.
    delivery.ready('model', CATALOG, 'ego-07-object-prior', sha256=profile['sha256'], objectId=object_id,
                   **({'objectAssignment': assignment, 'provenance': assignment.get('source')}
                      if isinstance(assignment, dict) else {}))


def support_port(delivery, project):
    """01 only carries a recorded support prior when workflow calibration declares one."""
    folder = Path(project) / 'data/ego/derived' / delivery.segment.recording_id
    path = folder / 'workflow-calibration.json'
    value = read(path) if path.is_file() else {}
    support = value.get('support') or value.get('supportPlane')
    if support:
        delivery.ready('support', path, value.get('schema'), field='support')
    else:
        # NOTE (2026-11-30): S3 (scene_support_s3_measured) is retired; segments use the S4 result's own support,
        # else the 02 layer-2 support (workflow_method_registry.segment_support_choice). This reason text is part of
        # the support port / deliverySha256, so it is corrected only with the next delivery contract version.
        delivery.absent('support', '01 未记录支撑面先验；下游默认使用 02 的 scene_support_s3_measured')


def build_delivery(seg_id, *, segments=None, project=ROOT, priors=None, viewer=VIEWER):
    """Return the ego-01-delivery-v1 manifest for one registered seg- segment."""
    segments = segments or Segments()
    segment = segments.resolve(seg_id)
    if segment.legacy or not segment.key.startswith('seg-'):
        raise ValueError('01 交付清单只适用于已注册的 seg- 片段')
    if priors is None:
        from ego_object_priors import resolve as priors
    meta = read(segment.session / 'metadata.json')
    fmt = meta.get('recording_format') or segment.row.get('recording_format', 'capture')
    delivery = Delivery(segment, project)
    delivery.viewer = viewer
    delivery.head_stereo = head_stereo_calibration(segment) if fmt != 'touchscale_rgbd' else None
    sampling, grid_source = interval_records(segment, meta, project)
    records = sampling['source_exposures']
    if fmt == 'touchscale_rgbd':
        world = touchscale_delivery(delivery, meta, records)
    else:
        world = capture_delivery(delivery, meta, records, grid_source)
        if 'recordedExposures' in sampling:
            delivery.ports['images']['recordedExposures'] = sampling['recordedExposures']
    model_port(delivery, meta, priors)
    support_port(delivery, project)
    if world is None:
        delivery.missing.append(dict(port='worldFrame', reason=NOT_ALIGNED, optional=False))
    local_ready = delivery.ports.get('cameraObservations', {}).get('status') == 'ready'
    for item in delivery.missing:
        if item['port'] in ('cameraWrists', 'handShape'):
            item['optional'] = True
    blocking = [m for m in delivery.missing if not m['optional']]
    manifest = dict(
        schema=SCHEMA, contractVersion=CONTRACT_VERSION, clip=segment.key, recordingId=segment.recording_id, segmentId=segment.segment_id,
        segmentRevision=segment.revision, startS=segment.row['start_s'], endS=segment.row['end_s'],
        category=segment.row.get('category'), recordingFormat=fmt,
        status=('observations_ready' if blocking and local_ready else 'needs_input' if blocking else 'complete'),
        missing=delivery.missing,
        sampling=dict(contract=dict(sampling['samplingContract'], outputHz=OUTPUT_HZ), operation=sampling['operation'],
                      frames=records, frameGrid=[r['time_s'] for r in records], frameCount=len(records),
                      gridSource=grid_source),
        samplingIdentitySha256=sampling['samplingIdentitySha256'],
        worldFrame=world, ports=delivery.ports,
        # Per-port fingerprints let downstream rebind when only other ports changed.
        portSha256={port: canonical_sha256(value) for port, value in delivery.ports.items()},
        generator=dict(script='scripts/workflow_delivery.py', sha256=sha256_file(Path(__file__))))
    if delivery.head_stereo is not None:
        manifest['headStereoCalibration'] = delivery.head_stereo
        check_head_stereo_consistency(manifest)
    if isinstance(meta.get('glove_sides'), list):
        manifest['contractVersion'] = SIDED_CONTRACT_VERSION
        manifest['gloveSides'] = list(meta['glove_sides'])
    manifest['boardAboveTableM'] = board_above_table(segment.session)
    manifest['timeModel'] = time_model_block(segment.session)
    quality = delivery_image_quality(manifest, segment.session)
    if quality is not None:
        manifest['imageQuality'] = quality
    sigma = delivery_wrist_sigma(manifest, segment.session, project)
    if sigma is not None:
        manifest['wristSigma'] = sigma
    add_exo_and_fusion(manifest, segment.session, project, build=not external_browser_capture(meta))
    manifest['deliverySha256'] = delivery_sha256(manifest)
    return manifest


# Board carrier (2026-11-30, contract v1.1): the world z = 0 plane is the board face; the table is boardAboveTableM.valueM
# below it (iPad showing the board ~5.9 mm; a printed board lying flat 0). In the delivery fingerprint; 02 reads it for
# the table plane. Every delivery written from now on carries it (readers treat a missing field as 0 / 'default').
# Order: the recording's own value set on the QC card (world-settings.json worldAnchor.boardAboveTableMm, source
# user_declared), metadata.board_above_table_m, the station value recorded at capture start (board-carrier.json),
# else 0 / 'default'.
BOARD_ABOVE_TABLE_DEFAULT = dict(valueM=0.0, sigmaM=0.0, source='default')


def _board_value(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value < 0.1


def board_above_table(session):
    """The boardAboveTableM block, with the table plane in the world it implies (2026-12-01, owner: QC hands 02 the
    table plane together with the board data): world z = 0 is the board face, the table is valueM below it."""
    value = _board_above_table(session)
    if value['source'] == 'default' and external_browser_capture(recording_metadata(session)):
        return dict(valueM=None, sigmaM=None, source='unmeasured', tablePlaneWorld=None)
    v = float(value['valueM'])
    value['tablePlaneWorld'] = dict(normal=[0.0, 0.0, 1.0], pointM=[0.0, 0.0, round(-v, 6)], offsetM=round(v, 6),
                                    convention='normal·x + offsetM = 0', source='board_minus_declared_height')
    return value


def _board_above_table(session):
    session = Path(session)
    settings = session / 'derived/world-settings.json'
    saved = read(settings) if settings.is_file() else {}
    # worldAnchor.boardAboveTableMm; a recording without a fixed world anchor yet keeps it in boardAboveTable
    anchor = saved.get('worldAnchor') if 'boardAboveTableMm' in (saved.get('worldAnchor') or {}) else (saved.get('boardAboveTable') or {})
    mm = anchor.get('boardAboveTableMm')
    if _board_value(mm / 1000 if isinstance(mm, (int, float)) and not isinstance(mm, bool) else None):
        out = dict(valueM=round(float(mm) / 1000, 6), sigmaM=0.0005 if mm else 0.0,
                   source=anchor.get('boardAboveTableSource') or 'user_declared')
        if anchor.get('boardAboveTableNote'):
            out['note'] = anchor['boardAboveTableNote']
        return out
    meta_path = session / 'metadata.json'
    meta = read(meta_path) if meta_path.is_file() else {}
    if _board_value(meta.get('board_above_table_m')):
        return dict(valueM=float(meta['board_above_table_m']), sigmaM=0.0005, source='recording_metadata')
    carrier = session / 'board-carrier.json'
    if carrier.is_file():
        row = read(carrier)
        if _board_value(row.get('valueM')):
            return dict(valueM=float(row['valueM']), sigmaM=float(row.get('sigmaM') or 0.0005) if row['valueM'] else 0.0,
                        source='station_setting_at_capture', recordedAt=row.get('recordedAt'))
    return dict(BOARD_ABOVE_TABLE_DEFAULT)


def time_model_block(session):
    """The glove <-> video time model this delivery was written with (ego_capture.time_model, 2026-12-01): in the
    delivery fingerprint, so a changed / accepted / rejected review makes the delivery (and downstream) stale."""
    if str(ROOT / 'code') not in sys.path:
        sys.path.insert(0, str(ROOT / 'code'))
    from ego_capture import time_model
    meta = recording_metadata(session)
    options = {'station_path': Path(session) / 'glove-clock-station.json'} if external_browser_capture(meta) else {}
    m = time_model.effective(session, meta, **options)
    return dict(sha256=m['sha256'], source=m['source'], state=m['state'], acceptPostHoc=m['acceptPostHoc'])


def check_head_stereo_consistency(manifest):
    """The delivery's headStereoCalibration (from the recording's binding) must name the same profile the delivered
    world was built with (worldFrame.headStereoProfile); an available world built under another profile refuses the
    delivery (world_frame.build again first). A stale / missing world is already reported as such."""
    world = manifest.get('worldFrame') or {}
    if world.get('status') not in ('available', 'camera_only'):
        return
    bound = (manifest.get('headStereoCalibration') or {}).get('profile')
    built = world.get('headStereoProfile')
    if (bound or {}).get('sha256') != (built or {}).get('sha256'):
        raise ValueError('01 交付的头戴双目标定档与世界系不一致：绑定 ' + str(bound) + '，世界系 ' + str(built)
                         + '；请先按绑定重建世界系')


def head_stereo_calibration(segment):
    """headStereoCalibration of a capture recording: the head-stereo profile bound to it (head_stereo_profiles.resolve,
    verified sha256) or the device-reported calibration.json values. The world / wrists / wristSigma are built from the
    same choice (world_frame.build, wrist_sigma via head_stereo_profiles.effective_calibration); a world built under
    another choice is stale (workflow_alignment._current), so this block names what the delivered geometry used."""
    if str(ROOT / 'code') not in sys.path:
        sys.path.insert(0, str(ROOT / 'code'))
    from ego_capture import head_stereo_profiles as hs
    path = Path(segment.session) / 'calibration.json'
    calibration = read(path) if path.is_file() else {}
    effective, info = hs.effective_calibration(calibration, segment.recording_id)
    from ego_capture.ego_head_world import device_profile
    try:
        device_profile(effective.get('reported') or {}, effective.get('reported_transforms') or {}, {})
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        return dict(schema=HEAD_STEREO_SCHEMA, source='unavailable', serial=info.get('serial'), profile=None,
                    calibrationSha256=sha256_file(path) if path.is_file() else None,
                    reason=f'录制缺少可用的双目内外参：{error}')
    block = dict(schema=HEAD_STEREO_SCHEMA, source=info['source'], serial=info.get('serial'),
                 profile=hs.identity(info))
    if info['source'] == 'bound_profile':
        block.update(profileSource=info.get('profileSource'), baselineMm=info.get('baselineMm'),
                     binding=info.get('binding'))
    else:
        block['calibrationSha256'] = sha256_file(path) if path.is_file() else None
    return block


def head_stereo_warnings(manifest):
    """[{code: head_stereo_factory_reported}] when the delivery says it used the device-reported head-stereo values.
    Deliveries without headStereoCalibration (written before contract v1.1) get none, so refreshing their annotations
    changes nothing."""
    block = manifest.get('headStereoCalibration') or {}
    if block.get('source') != 'factory_reported':
        return []
    return [dict(code='head_stereo_factory_reported', serial=block.get('serial'),
                 message='头戴双目用设备出厂自报的内外参：本录制没有绑定头戴双目标定档（01 设备与标定 → 头戴双目标定，'
                         '录制开始时绑定）；世界系、手腕与 wristSigma 的双目几何未经站点标定')]


def delivery_image_quality(manifest, session):
    try:
        if str(ROOT / 'code') not in sys.path:
            sys.path.insert(0, str(ROOT / 'code'))
        from ego_capture.image_quality import image_quality
        return image_quality(manifest, session)
    except (OSError, ValueError, KeyError):
        return None


def delivery_wrist_sigma(manifest, session, project=ROOT):
    try:
        if str(ROOT / 'code') not in sys.path:
            sys.path.insert(0, str(ROOT / 'code'))
        from ego_capture.wrist_sigma import delivery_wrist_sigma as build
        return build(manifest, session, project=project)
    except (OSError, ValueError, KeyError, ImportError) as error:
        print(f'wristSigma skipped: {error}', file=sys.stderr)
        return None


def delivery_stereo_quality(manifest, session):
    try:
        if str(ROOT / 'code') not in sys.path:
            sys.path.insert(0, str(ROOT / 'code'))
        from ego_capture.stereo_quality import delivery_stereo_quality as build
        return build(manifest, session)
    except (OSError, ValueError, KeyError, ImportError) as error:
        print(f'stereoQuality skipped: {error}', file=sys.stderr)
        return None


def delivery_exo(manifest, session, project=ROOT, *, build=False):
    try:
        if str(ROOT / 'code') not in sys.path:
            sys.path.insert(0, str(ROOT / 'code'))
        from ego_capture import exo_wrists
        if build:
            exo_wrists.ensure_exo_wrists(session)        # once per recording; 'present' afterwards
        return exo_wrists.delivery_exo(manifest, session, project=project)
    except (OSError, ValueError, KeyError, ImportError) as error:
        print(f'exoObservations skipped: {error}', file=sys.stderr)
        return None, None


def delivery_exo_camera(manifest, session, project=ROOT):
    try:
        if str(ROOT / 'code') not in sys.path:
            sys.path.insert(0, str(ROOT / 'code'))
        from ego_capture.exo_camera import delivery_exo_camera as build
        return build(manifest, session, project=project)
    except (OSError, ValueError, KeyError, ImportError) as error:
        print(f'exoCamera skipped: {error}', file=sys.stderr)
        return None


def imported_exo_time_only(session, project):
    """Expose the same clip-review video, optical clock and index after the native reader accepts all three."""
    from ego_capture.exo_review import views
    session = Path(session).resolve()
    report_path = session / 'derived/exo-session.json'
    if not report_path.is_file():
        return None
    report = read(report_path)
    cameras = {row['role']: row for row in report.get('cameras') or [] if isinstance(row, dict)
               and isinstance(row.get('role'), str) and (row.get('validation') or {}).get('status') == 'time_only'}
    if report.get('session_id') != session.name or not cameras:
        return None

    def ref(path):
        return dict(path=_data_root.rel(path, Path(project)).as_posix() if _data_root.within(path, Path(project))
                    else path.as_posix(), sha256=sha256_file(path))

    available = []
    for track in views(session, recording_metadata(session), report, {}):
        camera = cameras.get(track.id)
        if not camera or track.source != 'imported' or not track.path or not track.index[1]:
            continue
        # views checks the video and frame index belong to this session, and verifies times against its optical model.
        index = session / camera['frames']
        available.append(dict(role=track.id, video=ref(track.path), frames=ref(index), indexedFrames=len(track.index[1]),
                              clock=camera['clock'], reviewSync=track.sync, geometry='unavailable',
                              physicalExposureSyncQualified=False))
    if available:
        return dict(schema='ego-01-exo-time-only-v1', recordingId=session.name,
                    sessionReport=ref(report_path), cameras=available)
    return None


def add_exo_and_fusion(manifest, session, project=ROOT, *, build=False):
    """exoObservations, fusedWrists and the EXO warning (all annotations) on a manifest, in place."""
    exo, exo_rows = delivery_exo(manifest, session, project, build=build)
    for key in ('exoObservations', 'exoCamera', 'exoTimeOnly', 'fusedWrists', 'warnings'):
        manifest.pop(key, None)
    if external_browser_capture(recording_metadata(session)):
        time_only = imported_exo_time_only(session, project)
        if time_only:
            manifest['exoTimeOnly'] = time_only
    if exo is not None:
        manifest['exoObservations'] = exo
    camera = delivery_exo_camera(manifest, session, project)
    if camera is not None:
        if not camera.get('present') and 'exoTimeOnly' in manifest:
            from ego_capture.exo_camera import absent
            camera = absent('exo_geometry_missing', [row['role'] for row in manifest['exoTimeOnly']['cameras']])
        manifest['exoCamera'] = camera
    try:
        if str(ROOT / 'code') not in sys.path:
            sys.path.insert(0, str(ROOT / 'code'))
        from ego_capture.fused_wrists import fused_wrists
        fused = fused_wrists(manifest, {side: block['frames'] for side, block in (exo_rows or {}).items()})
    except (OSError, ValueError, KeyError, ImportError) as error:
        print(f'fusedWrists skipped: {error}', file=sys.stderr)
        fused = None
    if fused is not None:
        manifest['fusedWrists'] = fused
    warnings = exo_warnings(manifest, session) + head_stereo_warnings(manifest)
    if warnings:
        manifest['warnings'] = warnings


def exo_warnings(manifest, session):
    """[{code, message}] when the recording declares an EXO camera that this delivery does not carry."""
    try:
        meta = read(Path(session) / 'metadata.json')
    except (OSError, ValueError):
        return []
    declared = sorted(set(((meta.get('capture_sources') or {}).get('exo') or {}))
                      | set(((meta.get('recording_world') or {}).get('mono_exo_profiles') or {})))
    if not declared:
        return []
    clock = (((manifest.get('exoObservations') or {}).get('timestamps') or {}).get('clock') or {})
    if manifest.get('exoObservations'):
        if clock.get('qr'):
            return []
        if clock.get('mode') == 'station_default':
            return [dict(code='exo_clock_station_default', cameras=declared, latencyMs=clock.get('latencyMs'),
                         sigmaMs=clock.get('sigmaMs'), measuredOn=clock.get('measuredOn'),
                         message=f"EXO 时钟用站点默认延迟：录制没有 EXO 的 QR 时钟模型，已按站点实测延迟 {clock.get('latencyMs')} ms"
                                 f"（{clock.get('measuredOn')} 用 QR 测得）校正；剩余时间不确定度 ±{clock.get('sigmaMs')} ms "
                                 '已按手腕速度计入 fusedWrists 的 EXO sigma')]
        return [dict(code='exo_clock_uncorrected', cameras=declared,
                     message='EXO 时钟未校准：没有 EXO 的 QR 时钟模型，也没有站点默认延迟，EXO 帧用主机接收时间；'
                             'fusedWrists 已按 ±200 ms 的时间不确定度放大 EXO sigma')]
    reasons = []
    if not (Path(session) / 'derived/exo-wrist-observations.json').is_file():
        reasons.append('没有 derived/exo-wrist-observations.json（EXO 视频未重检，或缺内参 / 世界 / 腕标签布局）')
    return [dict(code='exo_not_integrated', cameras=declared,
                 message='EXO 未接入：录制声明了 EXO 相机（' + '、'.join(declared) + '），但交付没有 EXO 观测'
                         + ('：' + '；'.join(reasons) if reasons else ''))]


def annotate_delivery(path, session, project=ROOT, *, stereo_quality=False):
    """Refresh the annotations of a published delivery in place; the deliverySha256 must not change (asserted).
    stereoQuality is kept as it is unless stereo_quality=True. Returns {annotation: block or None}."""
    manifest = read(path)
    before = manifest['deliverySha256']
    fresh = dict(manifest)
    if stereo_quality:
        stereo = delivery_stereo_quality(fresh, session)
        if stereo is not None:
            fresh['stereoQuality'] = stereo
    quality = delivery_image_quality(fresh, session)
    if quality is not None:
        fresh['imageQuality'] = quality
    sigma = delivery_wrist_sigma(fresh, session, project)          # reads imageQuality
    if sigma is not None:
        fresh['wristSigma'] = sigma
    fresh.pop('exoWrists', None)                                   # superseded by fusedWrists (2026-11-30)
    add_exo_and_fusion(fresh, session, project)
    result = {k: fresh.get(k) for k in ANNOTATIONS}
    if all(manifest.get(k) == fresh.get(k) for k in ANNOTATIONS):
        return result
    manifest = fresh
    if delivery_sha256(manifest) != before:
        raise RuntimeError('imageQuality changed the deliverySha256')
    from workflow_spatial_reference import publish
    publish(path, manifest)
    return result


def ensure_glove_cells(session, side='left'):
    """Reuse or build a QC pressure and EMF cache for the recorded glove."""
    session = Path(session)
    stream = 'glove_right' if side == 'right' else 'glove'
    raw, signals = session / f'{stream}.bin', session / f'derived/{stream}_signals.npz'
    out = session / f'derived/{stream}_cells.npz'
    if out.is_file() and side == 'left':
        return 'present'
    if not raw.is_file() or not signals.is_file():
        return 'no_glove'
    try:
        if str(ROOT / 'code') not in sys.path:
            sys.path.insert(0, str(ROOT / 'code'))
        from ego_capture.glove_cells import build, read_summary
        if out.is_file():
            summary, _ = read_summary(out)
            if (summary.get('side') == side and summary.get('sourceSha256') == sha256_file(raw)
                    and summary.get('sourceReadsSha256') == sha256_file(session / f'{stream}-reads.csv')):
                return 'present'
        build(session, side=side)
        return 'built'
    except (OSError, ValueError, KeyError) as error:
        return f'failed: {error}'


def ensure_touch_map_binding(session):
    """The recording's glove touch map binding, written at post-processing when capture did not write one (an
    imported recording): the latest version of the station 档案 then. An existing binding is never changed."""
    try:
        if str(ROOT / 'code') not in sys.path:
            sys.path.insert(0, str(ROOT / 'code'))
        from ego_capture import glove_touch_maps as gtm
        rid = Path(session).name
        if Path(session).resolve().parent != (gtm.STATION / 'sessions').resolve():
            return 'not_a_station_session'          # tests and imported folders elsewhere bind nothing here
        if external_browser_capture(recording_metadata(session)):
            # Explicit recording bindings stay in effect. Post-processing may never select the host station's map.
            return 'recording_binding_only'
        if gtm.bindings()['recordings'].get(rid):
            return 'present'
        row = gtm.capture_binding(rid, source='post_processing')
        return 'bound ' + row['mapId'] if row else 'no_station_profile'
    except (OSError, ValueError, KeyError, ImportError) as error:
        return f'failed: {error}'


def ensure_head_stereo_binding(session):
    """The recording's head-stereo profile binding, written at post-processing when capture did not write one (an
    imported recording), like the glove touch map: the version in effect when it was recorded
    (head_stereo_profiles.post_processing_binding). Recordings older than every version stay unbound (factory values);
    EGO_HEAD_STEREO_BACKFILL=1 binds the latest instead (off by default: re-scans never re-bind earlier recordings).
    An existing binding is never changed; metadata.json is not edited (segment identities)."""
    try:
        if str(ROOT / 'code') not in sys.path:
            sys.path.insert(0, str(ROOT / 'code'))
        from ego_capture import head_stereo_profiles as hs
        session = Path(session)
        if session.resolve().parent != (hs.STATION / 'sessions').resolve():
            return 'not_a_station_session'
        calibration = read(session / 'calibration.json') if (session / 'calibration.json').is_file() else {}
        serial = (calibration.get('camera_identity') or {}).get('serial')
        if not serial:
            return 'no_headset_serial'
        row = hs.post_processing_binding(session.name, serial, backfill=os.environ.get('EGO_HEAD_STEREO_BACKFILL') == '1')
        return f"bound {row['serial']} v{row['version']}" if row.get('version') else row.get('reason', 'unknown')
    except (OSError, ValueError, KeyError, ImportError) as error:
        return f'failed: {error}'


def ensure_exo_observations(session, *, prepared=None, progress=lambda _: None):
    """derived/exo-wrist-observations.json when the recording has a saved EXO camera and its world (else a status)."""
    try:
        if str(ROOT / 'code') not in sys.path:
            sys.path.insert(0, str(ROOT / 'code'))
        from ego_capture.exo_wrists import ensure_exo_wrists
        return ensure_exo_wrists(session, prepared=prepared, progress=progress)
    except (OSError, ValueError, KeyError, ImportError) as error:
        return f'failed: {error}'


def ensure_camera_keyframes(session):
    """derived/camera-keyframes.json (keyframes + packet losses per camera, for the imageQuality annotation)."""
    session = Path(session)
    if str(ROOT / 'code') not in sys.path:
        sys.path.insert(0, str(ROOT / 'code'))
    from ego_capture.image_quality import FILE, write_sidecar
    if (session / FILE).is_file():
        return 'present'
    if not all((session / n).is_file() for n in ('camera.bin', 'camera-reads.csv', 'channels.json')):
        return 'no_camera_packets'
    try:
        write_sidecar(session)
        return 'built'
    except (OSError, ValueError, KeyError, ImportError, TypeError) as error:
        return f'failed: {error}'


def session_calibration_path(session, recording_id, project=ROOT):
    primary = Path(project) / 'data/ego/raw/sessions' / str(recording_id) / 'calibration.json'
    local = Path(session) / 'calibration.json'
    return primary if primary.is_file() else (local if local.is_file() else None)


def ensure_recording_derived(session, *, project=ROOT, segment_rows=(), include_exo=True):
    """Post-recording derived glove files, recording level: glove_cells.npz, then (calibration without a 23x20
    rest baseline) the inferred rest baseline. A derived baseline from another method/schema is regenerated (the old
    file is kept under tmp/inferred-baseline-replaced/). Returns {gloveCells, restBaseline} short statuses."""
    session = Path(session)
    meta = recording_metadata(session)
    sides = meta.get('glove_sides')
    if not isinstance(sides, list):
        sides = ['left']
    left = 'left' in sides
    status = dict(gloveCells=ensure_glove_cells(session) if left else 'no_glove',
                  cameraKeyframes=ensure_camera_keyframes(session),
                  touchMapBinding=ensure_touch_map_binding(session) if left else 'no_left_glove',
                  headStereoBinding=ensure_head_stereo_binding(session))
    if include_exo and not external_browser_capture(meta):
        status['exoWrists'] = ensure_exo_observations(session)
    if 'right' in sides:
        status['gloveCellsRight'] = ensure_glove_cells(session, 'right')
    if not left:
        status['restBaseline'] = 'no_left_glove'
        return status
    path = session_calibration_path(session, session.name, project)
    if path is None:
        status['restBaseline'] = 'no_calibration'
        return status
    if str(ROOT / 'code') not in sys.path:
        sys.path.insert(0, str(ROOT / 'code'))
    from ego_capture.touch_baseline_infer import METHOD, SCHEMA, calibration_has_baseline, infer
    if calibration_has_baseline(read(path)):
        status['restBaseline'] = 'calibration_baseline'
        return status
    derived = session / REST_BASELINE_FILE
    if derived.is_file():
        try:
            current = read(derived)
        except (OSError, ValueError):
            current = {}
        if current.get('schema') == SCHEMA and current.get('method') == METHOD:
            status['restBaseline'] = 'present'
            return status
        import datetime
        keep = Path(project) / 'tmp/inferred-baseline-replaced'
        keep.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
        derived.replace(keep / f'{session.name}-{stamp}-{current.get("method") or current.get("source") or "old"}.json')
    if external_browser_capture(meta):
        status['restBaseline'] = 'no_recorded_rest_baseline'
        return status
    try:
        status['restBaseline'] = infer(session, list(segment_rows))['status']
    except (OSError, ValueError, KeyError) as error:
        status['restBaseline'] = f'failed: {error}'
    return status


def ensure_inferred_baseline(segment, segments, project=ROOT):
    """Delivery-time fallback of ensure_recording_derived's baseline step for one segment's recording."""
    rows = [s.row for s in segments.items() if s.recording_id == segment.recording_id and not s.legacy]
    return ensure_recording_derived(segment.session, project=project, segment_rows=rows)['restBaseline']


def write_delivery(seg_id, *, viewer=VIEWER, stereo_quality=False, defer_stereo=False, on_stage=None, **options):
    """Write the delivery. The capture publisher can defer the display-only stereo diagnostic."""
    stage = on_stage or (lambda _: None)
    registry = options.get('segments') or Segments()
    segment = registry.resolve(seg_id)
    stage('recording_inputs')
    if not segment.legacy:
        ensure_inferred_baseline(segment, registry, options.get('project', ROOT))   # glove cells, then the baseline
    stage('assemble')
    manifest = build_delivery(seg_id, viewer=viewer, **options)
    generated_cells = False
    stage('touch')
    for side, name in (('left', 'touch'), ('right', 'touchRight')):
        touch = manifest['ports'].get(name) or {}
        if touch.get('cells') and not touch.get('cells30'):
            write_cells30(manifest, viewer=viewer, project=options.get('project', ROOT), side=side)
            generated_cells = True
    if generated_cells:
        stage('bind_touch')
        manifest = build_delivery(seg_id, viewer=viewer, **options)
    stage('write_delivery')
    folder = _data_root.data_dir(Path(viewer)) / 'computed' / manifest['clip']
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / FILENAME
    from workflow_spatial_reference import FILE, publish
    previous = read(path) if path.is_file() else None
    stereo = None
    if not defer_stereo and (stereo_quality or previous is None):
        stereo = delivery_stereo_quality(manifest, segment.session)
    elif previous and previous.get('stereoQuality') is not None:
        stereo = previous['stereoQuality']
    if stereo is not None:
        manifest['stereoQuality'] = stereo
    from workflow_qc_summary import write_summary
    manifest['qcSummary'] = write_summary(manifest, segment, folder, options.get('project', ROOT))
    if (previous and previous.get('deliverySha256') == manifest['deliverySha256']
            and delivery_sha256(previous) == manifest['deliverySha256']
            and all(previous.get(k) == manifest.get(k) for k in ANNOTATIONS)):
        manifest = previous
    else:
        publish(path, manifest)
    if (manifest.get('worldFrame') or {}).get('worldId') or (folder/FILE).is_file():
        stage('spatial')
        from workflow_spatial_delivery import write_spatial
        segment = (options.get('segments') or Segments()).resolve(seg_id)
        write_spatial(manifest, folder, segment.session)
    return path, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('seg_id')
    parser.add_argument('--write', action='store_true', help='write viewer/computed/<seg>/manifest-01-delivery.json')
    args = parser.parse_args()
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    if args.write:
        path, manifest = write_delivery(args.seg_id)
        print(path)
        # The display cache is not part of the delivery (display only, test_preview_cache_isolation). The workflow
        # callers build it after writing deliveries (workflow_alignment, workflow_segments); after a manual
        # rebuild here, build it with the 01 display-cache CLI (see workflow_alignment).
    else:
        manifest = build_delivery(args.seg_id)
    summary = dict(clip=manifest['clip'], status=manifest['status'], missing=manifest['missing'],
                   ports={k: v['status'] for k, v in manifest['ports'].items()},
                   samplingIdentitySha256=manifest['samplingIdentitySha256'], deliverySha256=manifest['deliverySha256'])
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
