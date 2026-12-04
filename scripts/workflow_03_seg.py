"""03 hand methods for registered recording segments (seg-...), on the 01 delivery.

Thin input layer: `delivery()` reads the 01 delivery (manifest-01-delivery.json, draft contract
ego-01-delivery-v1; before it exists, the 01 interval from prepared_interval). With a delivery, `run()` builds one input row per delivered 30 Hz exposure (sampling.frames) with 01's delivered worldFromWrist; the interval frames only supply the camera-anchor clock offset. The EMF/FABRIK rows
use a per-frame bounded wrist-EMF mount fit (fit_hand_rows), so no workflow-calibration.json is
needed. Only this module knows
the 01 field names for 03, so it can follow the final 01 contract.

Tactile: with a delivery, scripts/hand03_touch.py (03-owned; 04 ABC Part A rules moved to 03) reads every
glove packet of the window with the recording calibration's touch_sites and rest baseline and gives
counts, per-finger contact, near saturation and the grasp phase on the 03 frames (an operator touch map,
viewer/hand03-touch-map/<recordingId>.json, replaces the calibration site cells; its sha256 is bound into
the pointer and receipt as touchMapSha256, and hand03-touch-trace.json is written for the editor). Only when that
calibration is unavailable does delivered_touch (01 channelMap prefix grouping) supply counts.

03 inputs (workflow-methods/skeleton.json): handSamples (glove + per-exposure 01 wrist
worldFromWrist and status), touch (tactile channels and clock), optional camera.

Executor (03-owned):
  human_emf_clean_v2 - EMF/FABRIK rows (fit_hand_rows, per-frame mount fit as in the old human_emf) cleaned by
                       compute/hand03_clean_v2: EMF bad-frame repair with fixed bones, wrist gaps
                       filled from 01 poses (interpolated / held, with confidence), tactile contact.
                       With a complete 01 delivery the result is resampled to the delivery 30 Hz grid
                       and published with the contract pointer fields (status, clip, methodId,
                       outputHz, samplingIdentitySha256, deliverySha256, arrays url/sha256).
  human_emf          - the same EMF/FABRIK rows uncleaned ("EMF＋有界腕＋固定骨长FABRIK手型"): per-frame bounded
                       wrist-EMF mount fit, fixed-bone-length FABRIK and 01's worldFromWrist on the delivery grid;
                       missing wrists/hands stay missing. The 03 tactile channel is attached raw. Published by
                       scripts/hand03_emf_publish.py (pointer manifest-03-human_emf-30hz.json).
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import hashlib
import json
import secrets
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VIEWER = ROOT / 'outputs/toporetarget-human-pilot-20261026/viewer'
COMPUTE = VIEWER / 'compute'
if str(ROOT / 'code') not in sys.path:
    sys.path.insert(0, str(ROOT / 'code'))
SEG_METHODS = ('human_emf_clean_v2', 'human_emf_clean_v3', 'human_emf_tip_ik', 'human_emf', 'human_sdk_raw30', 'hand03_touch_fast', 'hand03_touch_atlas',
               'human_mano_pose')
# human_mano_pose reads the published 03 tip_ik result (scripts/hand03_mano_pose.py): one MANO hand for 02 and 04.
DERIVED_METHODS = ('human_mano_pose',)
# hand03_touch_fast reads only the 01 touch port, the 01 grid and the 03 touch map (scripts/hand03_touch_fast.py).
TOUCH_ONLY_METHODS = ('hand03_touch_fast', 'hand03_touch_atlas')
# hand03_touch_atlas: static glove-cell -> hand mapping of the recording (scripts/hand03_touch_atlas.py).
REQUIRED_PORTS = ('handSamples',)
OPTIONAL_PORTS = ('touch', 'camera')


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def _compute():
    if str(COMPUTE) not in sys.path:
        sys.path.append(str(COMPUTE))


def delivery(segment):
    """The 01 delivery seen by 03, or None before manifest-01-delivery.json exists for this segment."""
    path = _data_root.viewer_data() / 'computed' / segment.key / 'manifest-01-delivery.json'
    if not path.is_file():
        return None
    m = _read(path)
    if m.get('schema') != 'ego-01-delivery-v1' or m.get('clip') != segment.key:
        raise ValueError('01 delivery manifest belongs to another segment or schema')
    from workflow_delivery_contract import delivery_sha256
    if m.get('deliverySha256') != delivery_sha256(m):
        raise ValueError('01 delivery manifest content does not match its deliverySha256')
    ports = m.get('ports') or {}
    missing = [p for p in REQUIRED_PORTS if (ports.get(p) or {}).get('status') != 'ready']
    sampling = m.get('sampling') or {}
    grid = sampling.get('frameGrid') or [g['time_s'] for g in sampling.get('frames') or []]
    wrists = (ports.get('handSamples') or {}).get('wrists') or []
    return dict(manifest=m, path=path, missing=missing, grid=np.asarray(grid, float), wrists=wrists,
                portsReady=[p for p in REQUIRED_PORTS + OPTIONAL_PORTS if (ports.get(p) or {}).get('status') == 'ready'])


def tactile_counts(packets, calibration):
    """Per-exposure five-finger delta counts from the recording's tactile sites, or None if uncalibrated."""
    sites = np.asarray(calibration.get('tactileSites') or [])
    if not (sites.shape == (5, 2) and sites.dtype.kind in 'iu' and not (sites < 0).any()
            and not (sites[:, 0] >= 460).any() and not (sites[:, 1] > 255).any()):
        return None
    counts = np.full((len(packets), 5), np.nan)
    for index, packet in enumerate(packets):
        if packet:
            counts[index] = np.maximum(packet[3].reshape(-1)[sites[:, 0]].astype(float) - sites[:, 1], 0)
    return counts


def sdk_samples(segment, check, clock=None):
    """Left-hand wrist-local SDK packets of the recording on the session host clock, sorted. clock: 01's
    handShape.clockAlignment (glove receipt clock via ego_capture.glove_clock.hand_shape_time_s); None = host_mono_ns."""
    session = segment.session
    origin = int(_read(session / 'metadata.json')['start_mono_ns'])
    path = session / 'openxr_skeleton.jsonl'
    import sys
    if str(ROOT / 'code') not in sys.path:
        sys.path.insert(0, str(ROOT / 'code'))
    from ego_hand.clock import hand_shape_time_s
    out = []
    if path.is_file():
        with path.open(encoding='utf8') as handle:
            for line in handle:
                if not line.strip():
                    continue
                check()
                record = json.loads(line)
                if record.get('session_id') != segment.recording_id:
                    raise ValueError('SDK packet belongs to another recording')
                if record.get('hand_side') == 'left':
                    t = hand_shape_time_s(record, origin, clock)
                    if t is not None:
                        out.append((t, record))
    out.sort(key=lambda item: item[0])
    return out


def grid_frames(segment, interval, d, check):
    """One 03 input row per 01 delivery exposure (sampling.frames, 30 Hz).

    alignedSessionTimeS follows the interval's camera-anchor offset (interpolated over its frames), the
    SDK row is the latest left packet at most 0.1 s old (as in workflow_capture_inputs), and the wrist
    is 01's delivered worldFromWrist and status for that exposure."""
    from bisect import bisect_right
    grid = d['manifest']['sampling']['frames']
    ref = [f for f in interval.get('frames') or [] if f.get('alignedSessionTimeS') is not None]
    if ref:
        ref.sort(key=lambda f: f['time_s'])
        ts = np.array([float(f['time_s']) for f in ref])
        offset = np.array([float(f['alignedSessionTimeS']) - float(f['time_s']) for f in ref])
    sdk = sdk_samples(segment, check, clock=((d['manifest'].get('ports') or {}).get('handShape') or {}).get('clockAlignment'))
    sdk_t = [item[0] for item in sdk]
    hand = (d['manifest']['ports'].get('handSamples') or {})
    side = hand.get('side') or 'left'
    by_ns = {str(w.get('leftDeviceNs')): w for w in d['wrists']}
    frames = []
    for g in grid:
        t = float(g['time_s'])
        aligned = t + (float(np.interp(t, ts, offset)) if ref else 0.)
        i = bisect_right(sdk_t, aligned) - 1
        pose = sdk[i][1] if i >= 0 and 0 <= aligned - sdk_t[i] <= .1 else None
        ns = str(g.get('left_device_ns'))
        w = by_ns.get(ns) or {}
        frames.append(dict(time_s=t, alignedSessionTimeS=aligned, leftDeviceNs=ns, sdk=pose,
                           wrists={side: dict(worldFromWrist=w.get('worldFromWrist'),
                                              status=w.get('status', 'not_in_01_delivery'))}))
    return frames


MOUNT_FIT = 'per_frame_bounded_emf_mount_fit'


def _sdk_local(sdk):
    from visuotactile.skeleton_stream import NODE_NAMES
    if (not sdk or sdk.get('names') != list(NODE_NAMES) or sdk.get('coordinate_frame') != 'wrist_local'
            or sdk.get('position_unit') != 'm'):
        return None
    points = np.asarray(sdk['positions_local'], dtype=float)
    return points if points.shape == (25, 3) and np.isfinite(points).all() else None


def _emf_sensors(emf):
    raw = np.full((5, 3), np.nan)
    for i, sensor in enumerate(emf['fingers'][:5]):
        if sensor.get('valid'):
            raw[i] = np.asarray([sensor['position_mm'][a] for a in 'xyz'], float) * .001
    return raw


def _kabsch(source, target):
    u, singular, vt = np.linalg.svd((source - source.mean(0)).T @ (target - target.mean(0)))
    r = vt.T @ np.diag([1, 1, np.linalg.det(vt.T @ u.T)]) @ u.T
    return r, target.mean(0) - source.mean(0) @ r.T, bool(singular[1] >= max(singular[0] * .02, 1e-10))


def fit_hand_rows(frames, glove):
    """EMF/FABRIK hand rows without a fixed wrist-EMF mount (old human_emf scheme, per frame).

    Per frame, the SDK fingertips (wrist local) are Kabsch-fitted to the raw EMF sensor origins, which
    gives an emfFromWrist estimate. The segment prior is the chordal mean rotation and median
    translation of the non-degenerate fits; each frame is then refitted with the same bounds as
    whitecup_emf_hand.bounded_wrist (35 deg, 80 mm around the prior). EMF targets mapped back into
    the wrist frame drive fixed-length FABRIK per finger. 01's delivered worldFromWrist places the
    wrist-local result in the recording world; no wrist-EMF calibration file is read."""
    from ego_hand.kinematics import CHAINS, TIPS, fabrik
    local = [_sdk_local(f.get('sdk')) for f in frames]
    sensors = [_emf_sensors(p[2]) if p else None for p in glove]
    fits = []
    for points, raw in zip(local, sensors):
        if points is None or raw is None:
            continue
        ok = np.isfinite(raw).all(1)
        if ok.sum() >= 3:
            r, t, good = _kabsch(points[TIPS][ok], raw[ok])
            if good:
                fits.append((r, t))
    if not fits:
        return [dict(reason='no_frame_with_sdk_and_three_emf_sensors')] * len(frames), dict(method=MOUNT_FIT, framesFitted=0)
    u, _, vt = np.linalg.svd(sum(r for r, _ in fits))
    r0 = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    t0 = np.median([t for _, t in fits], axis=0)
    rows = []
    for frame, packet, points, raw in zip(frames, glove, local, sensors):
        if not packet:
            rows.append(dict(reason='no_causal_glove_packet'))
            continue
        elapsed, offset, emf, _ = packet
        report = dict(gloveByteEnd=offset, gloveReceiptS=elapsed, gloveFrameSequence=emf['frame_sequence'],
                      validMask=emf['valid_mask'], sourceEmf=emf, emfHandSide=emf.get('hand_side'), wristLocalPoints=None)
        if points is None:
            rows.append(dict(report, reason='no_matching_wrist_local_sdk'))
            continue
        ok = np.isfinite(raw).all(1)
        if ok.sum() < 3:
            rows.append(dict(report, reason='fewer_than_three_emf_sensors'))
            continue
        r, t, check = _bounded(points[TIPS][ok], raw[ok], r0, t0)
        derived = points.copy()
        evidence = []
        for i, chain in enumerate(CHAINS):
            if not ok[i]:
                evidence.append(dict(status='unobserved_sdk_prior'))
                continue
            target = (raw[i] - t) @ r
            derived[chain], quality = fabrik(points[chain], target)
            evidence.append(dict(status='derived_from_emf', rawSensorInWristM=target.tolist(),
                                 tipOffsetCalibrated=False, **quality))
        side = (frame.get('sdk') or {}).get('hand_side')
        wrist = frame.get('wrists', {}).get(side, {})
        world = wrist.get('worldFromWrist')
        positions = None
        if world is not None:
            rw, tw = np.asarray(world['rotation'], float), np.asarray(world['translationM'], float)
            positions = (derived @ rw.T + tw).tolist()
        rows.append(dict(report, wristLocalPoints=derived.tolist(), evidence=evidence, worldPointsM=positions,
                         worldFromWrist=world, wristRegistration=wrist.get('status', 'unknown'),
                         emfMountFit=dict(rotationEmfFromWrist=r.tolist(), translationEmfFromWristM=t.tolist(), **check)))
    summary = dict(method=MOUNT_FIT, framesFitted=len(fits), priorRotationEmfFromWrist=r0.tolist(),
                   priorTranslationEmfFromWristM=t0.tolist(), rotationBoundDeg=35., translationBoundM=.08,
                   sensorToTipOffsetKnown=False)
    return rows, summary


def _bounded(source, measured, r0, t0):
    """whitecup_emf_hand.bounded_wrist on given point pairs: measured ~ r @ source + t, with r within
    35 deg of r0 and t within 80 mm of t0 (prior kept when the points are nearly collinear)."""
    from scipy.spatial.transform import Rotation
    r, _, good = _kabsch(source, measured)
    delta = Rotation.from_matrix(r0.T @ r).as_rotvec()
    angle = float(np.linalg.norm(delta))
    cap = np.deg2rad(35.)
    if angle > cap:
        delta *= cap / angle
    if not good:
        delta *= 0.
    rotation = r0 @ Rotation.from_rotvec(delta).as_matrix()
    shift = np.mean(measured - source @ rotation.T, axis=0) - t0
    distance = float(np.linalg.norm(shift))
    if distance > .08:
        shift *= .08 / distance
    return rotation, t0 + shift, dict(rotationDeltaDeg=float(np.rad2deg(np.linalg.norm(delta))),
                                      translationDeltaM=float(np.linalg.norm(shift)), rotationBoundActive=bool(angle > cap),
                                      translationBoundActive=bool(distance > .08), rotationGeometryDegenerate=not good)


FINGER_PREFIX = ('thumb', 'index', 'middle', 'ring', 'pinky')


def delivered_touch(d, interval, frames):
    """Per-exposure five-finger tactile counts from the 01 touch port (glove_signals.npz + channelMap).

    Channels are grouped by the channelMap finger prefix (index_bend is a bend channel and is left out);
    each channel is referenced to its 10th percentile in the window and a finger's count is the largest
    of its channels. A frame takes the latest sample at most TACTILE_MAX_AGE_S before its
    alignedSessionTimeS. Returns (counts, info) or (None, info)."""
    from ego_hand.clock import TACTILE_MAX_AGE_S, tactile_window
    port = (d['manifest']['ports'].get('touch') or {}) if d else {}
    if port.get('status') != 'ready':
        return None, dict(status='touch_port_not_ready')
    path = _data_root.join(ROOT, port['path'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != port.get('sha256'):
        raise ValueError('01 touch 端口文件与交付指纹不一致')
    labels = [str(v) for v in port.get('channelMap') or []]
    groups = [[i for i, v in enumerate(labels) if v.split('_')[0] == f and v != 'index_bend'] for f in FINGER_PREFIX]
    if not all(groups):
        return None, dict(status='channel_map_incomplete', channelMap=labels)
    alignment = interval.get('alignment') or {}
    start, end = alignment.get('tactileWindowS') or (interval['startS'], interval['endS'])
    from hand03_glove_inputs import glove_clock
    clock = glove_clock(d['manifest'], fallback=alignment.get('tactileClock'), window=(start, end))
    off = clock['offsetS']
    timing = (clock['timing'] if clock['mode'] != 'offset' else {} if off == 0 else
              dict(status='applied', scale=1., rawOriginS=0., visualOriginS=off, taskRangeS=[start - 5. - off, end + 5. - off]))
    _, arrays = tactile_window(path, start, end, include_arrays=True, timing=timing)
    values = np.asarray(arrays['raw_values'], float).reshape(len(arrays['time_s']), -1)
    times = np.asarray(arrays['time_s'], float)
    if values.shape[1] != len(labels) or not len(times):
        return None, dict(status='touch_samples_unavailable', samples=int(len(times)))
    delta = np.maximum(values - np.nanpercentile(values, 10, axis=0), 0)
    per_finger = np.stack([np.nanmax(delta[:, g], axis=1) for g in groups], axis=1)
    counts = np.full((len(frames), 5), np.nan)
    for k, f in enumerate(frames):
        q = float(f.get('alignedSessionTimeS', f['time_s']))
        i = int(np.searchsorted(times, q, side='right')) - 1
        if i >= 0 and q - times[i] <= TACTILE_MAX_AGE_S:
            counts[k] = per_finger[i]
    info = dict(status='ready', source='01_touch_port', path=port['path'], sha256=port['sha256'],
                channelMapDeclared=(port.get('channelMapSource') or {}).get('declared'),
                channels={f: [labels[i] for i in g] for f, g in zip(FINGER_PREFIX, groups)},
                aggregation='max over finger channels of (raw - channel p10 in window)',
                thresholds='adaptive per finger (hand03 v1 clean_tactile)', samples=int(len(times)),
                matchedFrames=int(np.isfinite(counts).all(1).sum()))
    return counts, info


def run(segment, interval, method, calibration, check):
    """03 skeleton entry for seg- recordings. Returns (rows, extra payload fields).

    With a 01 delivery the rows are built on its 30 Hz exposure grid (one row per delivered frame);
    without one, on the 01 interval frames."""
    if method not in SEG_METHODS:
        raise ValueError('Unknown 03 segment method: ' + str(method))
    d = delivery(segment)
    if not d:
        raise ValueError('03 只读 01 交付（touch.cells / touch.legacyChannels / handSamples.emf），这个片段还没有 01 交付')
    if method in TOUCH_ONLY_METHODS:
        return touch_fast_result(segment, d, check, method)
    if method in DERIVED_METHODS:
        return mano_pose_result(segment, d, check)
    if d and d['missing']:
        raise ValueError('01 交付缺少 03 所需端口：' + '、'.join(d['missing']))
    frames = grid_frames(segment, interval, d, check) if d else interval['frames']
    source = dict(interval, frames=frames)
    if method == 'human_sdk_raw30':
        if not d:
            raise ValueError('原始 SDK 手形（30 Hz）需要 01 交付的 30 Hz 网格和腕位姿')
        rows, mount = sdk_rows(frames), dict(method='none', note='recorded SDK wrist-local joints; no EMF mount fit')
    else:
        # EMF of 01 handSamples.emf (never glove.bin): the latest receipt at most 0.1 s before each frame time
        from hand03_glove_inputs import emf_packets
        glove = emf_packets(d['manifest'], [float(f['time_s']) for f in frames])
        fitted, mount = fit_hand_rows(frames, glove)
        rows = [dict(time_s=f['time_s'], **row) for f, row in zip(frames, fitted)]
    if not any(r.get('wristLocalPoints') for r in rows):
        reasons = sorted({str(r.get('reason')) for r in rows})
        raise ValueError('没有该录制的有效 EMF/FABRIK 配准帧（' + '、'.join(reasons) + '）；腕局部 SDK 和原始 EMF 仍可追溯。')
    counts, touch_override = None, None
    if d:
        # 03-owned glove tactile (04 ABC Part A rules moved to 03); channelMap grouping only without calibration.
        from hand03_touch import segment_touch
        touch_override, touch_info = segment_touch(segment, interval, frames, check, manifest=d['manifest'])
        if touch_override is None and touch_info.get('status') == 'glove_map_unavailable':
            raise ValueError(touch_info['reason'])     # no silent fallback: the recording has no glove map
        if touch_override is None:
            skipped = touch_info
            counts, touch_info = delivered_touch(d, interval, frames)
            touch_info = dict(touch_info, hand03TouchSkipped=skipped)
    else:
        touch_info = dict(status='no_01_delivery')
    if method in ('human_emf', 'human_sdk_raw30'):
        rows, extra = emf_result(segment, rows, frames, d, touch_info, touch_override, method=method)
    else:
        rows, extra = clean(segment, interval, method, rows, calibration, counts, d=d, touch=touch_info,
                            touch_override=touch_override, source_frames=frames)
    extra['hand03Frames'] = dict(source='01_delivery_grid' if d else '01_interval', count=len(rows))
    extra['hand03MountFit'] = mount
    return rows, extra


# Inputs each 03 method reads: 01 handSamples (grid, SDK packets and the wrist sub-key), 01 touch (glove
# tactile) and the operator touch map (viewer/hand03-touch-map/<recordingId>.json; null without a map).
# 01 field keys (touch v2 / handSamples v2) each 03 hand method reads; workflow_freshness.port_hash resolves them.
# touch.restBaseline: 01 rest baseline, delivered only when the recording calibration has none (null otherwise).
INPUT_PORTS = {'human_emf_clean_v2': ('handSamples.base', 'handSamples.wrists', 'handSamples.emf', 'touch.legacyChannels', 'touch.cells', 'touch.restBaseline', 'touch.clockAlignment', 'handShape.clockAlignment'),
               'human_emf_clean_v3': ('handSamples.base', 'handSamples.wrists', 'handSamples.emf', 'touch.legacyChannels', 'touch.cells', 'touch.restBaseline', 'touch.clockAlignment', 'handShape.clockAlignment'),
               'human_emf_tip_ik': ('handSamples.base', 'handSamples.wrists', 'handSamples.emf', 'touch.legacyChannels', 'touch.cells', 'touch.restBaseline', 'touch.clockAlignment', 'handShape.clockAlignment',
                                    'handSamples.wristSigma',    # 01 per-frame wrist-tag sigma -> tip_ik wrist confidence
                                    'handSamples.fusedWrists'),  # 01 final wrist (head stereo + EXO) -> tip_ik wrist anchors
               'human_emf': ('handSamples.base', 'handSamples.wrists', 'handSamples.emf', 'touch.legacyChannels', 'touch.cells', 'touch.restBaseline', 'touch.clockAlignment', 'handShape.clockAlignment'),
               'human_sdk_raw30': ('handSamples.base', 'handSamples.wrists', 'touch.legacyChannels', 'touch.cells', 'touch.restBaseline', 'touch.clockAlignment', 'handShape.clockAlignment'),
               'hand03_touch_fast': ('touch',),
               'human_mano_pose': (),
               'hand03_touch_atlas': ()}


def mano_pose_result(segment, d, check):
    """human_mano_pose: per-frame MANO hand from the published tip_ik result (hand03_mano_pose)."""
    from hand03_mano_pose import run_segment
    if not d or d['manifest'].get('status') != 'complete':
        raise ValueError('MANO 手需要完整的 01 交付（30 Hz 网格）')
    pointer, summary = run_segment(segment, d, check)
    rows = [dict(time_s=float(g['time_s']), valid=True) for g in d['manifest']['sampling']['frames']]
    return rows, dict(hand03Pointer=pointer, hand03ManoPose=summary, hand03Frames=dict(source='tip_ik', count=len(rows)))


def touch_fast_result(segment, d, check, method='hand03_touch_fast'):
    """hand03_touch_fast: contact from the 01 touch port and the 03 touch map only (no hand rows).
    hand03_touch_atlas: the static touch atlas of the recording, bound to the segment's 01 delivery."""
    if method == 'hand03_touch_atlas':
        from hand03_touch_atlas import run_segment as run_atlas
        if not d or d['manifest'].get('status') != 'complete':
            raise ValueError('touchAtlas 需要完整的 01 交付')
        pointer, summary = run_atlas(segment, d, check)
        return [dict(time_s=float(g['time_s']), valid=True) for g in d['manifest']['sampling']['frames']], dict(
            hand03Pointer=pointer, hand03TouchAtlas=summary, hand03Frames=dict(source='static', count=0))
    from hand03_touch_fast import run_segment
    if not d or d['manifest'].get('status') != 'complete':
        raise ValueError('触觉快速方法需要完整的 01 交付（30 Hz 网格和 touch 端口）')
    pointer, summary = run_segment(segment, d, check)
    rows = [dict(time_s=float(t), valid=True) for t in (g['time_s'] for g in d['manifest']['sampling']['frames'])]
    return rows, dict(hand03Pointer=pointer, hand03TouchFast=summary,
                      hand03Frames=dict(source='01_delivery_grid', count=len(rows)))


_MAP_CACHE = {}
MAP_CACHE_S = 3.0     # a segment-results request judges every 03 method within this time: one map parse per request


def _map_files_signature(body, info):
    """(path, mtime_ns) of every file the resolved map depends on: 01's map bindings and station pointer, the bound map
    file, its W cache file and the MANO hand mesh W was computed on (missing file -> None)."""
    import sys
    if str(ROOT / 'code') not in sys.path:
        sys.path.insert(0, str(ROOT / 'code'))
    from ego_hand import glove_touch_maps as gtm
    from ego_hand.glove_surface_weights import MANO_SURFACE
    store = gtm.store()
    files = [store / 'bindings.json', store / 'station.json', Path(MANO_SURFACE)]
    if info.get('path'):
        path = _data_root.resolve(info['path'])
        files.append(path if path.is_absolute() else _data_root.join(ROOT, path))
    if body.get('mapId'):
        files.append(store / 'weights' / f"{body['mapId']}.json")

    def stamp(f):
        try:
            return f.stat().st_mtime_ns
        except OSError:
            return None
    return tuple((str(f), stamp(f)) for f in files)


def glove_map_cached(segment):
    """hand03_glove_map.for_segment(segment), cached by recording: reused only while the map / binding / W / MANO mesh
    files keep their mtimes (_map_files_signature) and for at most MAP_CACHE_S, so the freshness of all 03 methods of one
    request reads the bound map / W once and an edited map is never served stale. Returns copies (callers pop
    '_weights' from the body)."""
    import time
    from hand03_glove_map_read import for_segment
    key = segment.recording_id
    hit = _MAP_CACHE.get(key)
    if hit is not None and time.monotonic() - hit[0] <= MAP_CACHE_S and _map_files_signature(*hit[1]) == hit[2]:
        body, info = hit[1]
        return dict(body), dict(info)
    got = for_segment(segment)
    _MAP_CACHE[key] = (time.monotonic(), got, _map_files_signature(*got))
    body, info = got
    return dict(body), dict(info)


def current_touch_inputs(segment):
    """(map sha256, W weightsSha256, calibration sha256) a run would use now: the 01 glove touch map
    (glove_touch_maps.resolve, station_latest or pinned; null = the legacy map of the calibration touch sites), its
    glove-cell -> MANO surface weights W, and the recording calibration (touch sites, rest baseline)."""
    from hand03_touch import calibration_path
    info = glove_map_cached(segment)[1]
    path = calibration_path(segment)
    return info['sha256'], info['weightsSha256'], hashlib.sha256(path.read_bytes()).hexdigest() if path else None


def current_touch_map_sha256(segment):
    return current_touch_inputs(segment)[0]


def current_extra_inputs(segment, method, manifest):
    """03 inputs that are not 01 delivery ports (touchMap, calibrationProfile), by the same input_ports_sha256
    rule a run records, so workflow_freshness.judge can tell rebindable from stale."""
    if method not in INPUT_PORTS:
        return {}
    if method in DERIVED_METHODS:
        from hand03_mano_pose import current_inputs
        return current_inputs(segment, glove=glove_map_cached(segment))
    touch_map, touch_weights, calibration = current_touch_inputs(segment)
    if method in TOUCH_ONLY_METHODS:
        out = dict(touchMap=touch_map, touchWeights=touch_weights, touchSitesCalibration=calibration)
        from hand03_glove_inputs import clock_shift
        if clock_shift(manifest):
            out['gloveClock'] = clock_shift(manifest)
        if method == 'hand03_touch_atlas':
            from hand03_touch_atlas import MANO_SURFACE
            out['manoSurface'] = hashlib.sha256(MANO_SURFACE.read_bytes()).hexdigest()
        return out
    now = input_ports_sha256(manifest, method, touch_map, touch_weights, calibration)
    ports = manifest.get('ports') or {}
    # delivery ports and their field keys are judged by workflow_freshness; handShape.clockAlignment is checked in
    # result_state (a delivery without the handShape port must not make every older result 'unrecorded')
    return {k: v for k, v in now.items() if k.split('.', 1)[0] not in ports and k not in (HAND_SHAPE_CLOCK, HAND_SHAPE_FILE)}


HAND_SHAPE_CLOCK = 'handShape.clockAlignment'
HAND_SHAPE_FILE = 'handShapeFileSha256'    # sha256 of the recording's openxr_skeleton.jsonl (the SDK skeleton 03 reads)
import data_root   # noqa: E402  (03 caches live under the data root: data_root.layer('cache')/03)
SKELETON_SHA_CACHE = data_root.layer('cache') / '03' / '03-skeleton-sha.json'   # {file: {sizeBytes, mtimeNs, sha256}}
_SKELETON_SHA = {}


def _skeleton_path(manifest):
    rec = (((manifest or {}).get('ports') or {}).get('recording') or {})
    return _data_root.join(ROOT, _data_root.resolve(rec['path']).parent) / 'openxr_skeleton.jsonl' if rec.get('path') else None


def hand_shape_file_sha(manifest, compute=False):
    """sha256 of the recording's openxr_skeleton.jsonl FILE (never a delivery port sha). The value is taken from the
    cache (memory, then SKELETON_SHA_CACHE on disk) while the file keeps its size and mtime. compute=True (a result being
    computed or rebound) hashes the file when the cache has no matching entry and writes the cache; compute=False (page
    requests / freshness) never hashes and returns None when the cache has no matching entry. None without the file."""
    import json as _json
    path = _skeleton_path(manifest)
    if path is None:
        return None
    try:
        st = path.stat()
    except OSError:
        return None
    key = str(path)
    hit = _SKELETON_SHA.get(key)
    if not hit or (hit['sizeBytes'], hit['mtimeNs']) != (st.st_size, st.st_mtime_ns):
        try:
            disk = _json.loads(SKELETON_SHA_CACHE.read_text(encoding='utf8'))
        except (OSError, ValueError):
            disk = {}
        hit = disk.get(key)
        if hit and (hit.get('sizeBytes'), hit.get('mtimeNs')) == (st.st_size, st.st_mtime_ns):
            _SKELETON_SHA[key] = hit
        elif not compute:
            return None
        else:
            h = hashlib.sha256()
            with path.open('rb') as f:
                for chunk in iter(lambda: f.read(1 << 22), b''):
                    h.update(chunk)
            hit = dict(sizeBytes=st.st_size, mtimeNs=st.st_mtime_ns, sha256=h.hexdigest())
            _SKELETON_SHA[key] = hit
            _write_skeleton_cache(key, hit)
    return hit['sha256']


def _write_skeleton_cache(key, hit):
    """Add one entry to SKELETON_SHA_CACHE, safe against concurrent writers (several 8796 workers / threads): a
    temporary file named by pid and thread id, os.replace retried twice on a sharing violation, and the newest disk
    content merged right before writing. A failed write is only logged: the computation keeps its sha either way."""
    import json as _json
    import logging
    import os
    import threading
    import time
    tmp = SKELETON_SHA_CACHE.with_name(f'{SKELETON_SHA_CACHE.name}.{os.getpid()}.{threading.get_ident()}.tmp')
    lock = SKELETON_SHA_CACHE.with_name(SKELETON_SHA_CACHE.name + '.lock')
    locked = False
    try:
        SKELETON_SHA_CACHE.parent.mkdir(parents=True, exist_ok=True)
        # a short exclusive lock (lock file created with O_EXCL) so concurrent writers do not drop each other's entries;
        # a lock older than 10 s is left over from a crash and removed; after ~2 s the write goes ahead unlocked
        for _ in range(40):
            try:
                os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)); locked = True
                break
            except FileExistsError:
                try:
                    if time.time() - lock.stat().st_mtime > 10:
                        lock.unlink()
                        continue
                except OSError:
                    pass
                time.sleep(0.05)
        for attempt in range(3):
            try:
                disk = _json.loads(SKELETON_SHA_CACHE.read_text(encoding='utf8'))
            except (OSError, ValueError):
                disk = {}
            disk[key] = hit
            tmp.write_text(_json.dumps(disk, indent=1), encoding='utf8')
            try:
                os.replace(tmp, SKELETON_SHA_CACHE)
                return
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(0.05 * (attempt + 1))
    except OSError as err:
        logging.getLogger(__name__).warning('03 skeleton sha cache not written (%s): %s', SKELETON_SHA_CACHE, err)
    finally:
        for f in ([tmp, lock] if locked else [tmp]):
            try:
                f.unlink()
            except OSError:
                pass


def result_state(segment, method, pointer_row, manifest):
    """workflow_freshness.judge for one 03 result, with 03's own inputs hashed as a run would now. The SDK skeleton
    clock (01 handShape.clockAlignment, compatible when absent): a result made without it equals 'absent'; once 01
    delivers it (or changes it) the hand methods that read it are stale."""
    from workflow_delivery_freshness import judge, port_hash
    verdict = judge(pointer_row, manifest, clip=segment.key, extra=current_extra_inputs(segment, method, manifest))
    if verdict.get('state') in ('current', 'rebindable') and HAND_SHAPE_CLOCK in INPUT_PORTS.get(method, ()):
        now = port_hash(manifest, HAND_SHAPE_CLOCK)
        was = ((pointer_row or {}).get('inputPortsSha256') or {}).get(HAND_SHAPE_CLOCK)
        if now != was:
            return dict(state='stale', reason='01 手型（SDK 骨架）时钟 handShape.clockAlignment 已变化，需要重算', changed=[HAND_SHAPE_CLOCK])
        recorded = (pointer_row or {}).get('inputPortsSha256') or {}
        now_file = hand_shape_file_sha(manifest) if HAND_SHAPE_FILE in recorded else None   # cache only
        if now_file is not None and recorded[HAND_SHAPE_FILE] != now_file:
            return dict(state='stale', reason='手套 SDK 骨架文件 openxr_skeleton.jsonl 已变化，需要重算', changed=[HAND_SHAPE_FILE])
    return verdict


def rebind(segment, method, *, write=True):
    """Rebind one 03 result to the segment's current 01 delivery without recomputing, as 02 does: only when the
    verdict is 'rebindable' (nothing the method read changed) and 01's glove clock does not move glove times (no
    touch.clockAlignment, or a zero offset). Rewrites the pointer with the current delivery, the current input hashes
    (new delivery fields such as touch.clockAlignment included), consumes and clockAlignmentSha256. Returns the state."""
    import datetime
    from workflow_delivery_freshness import port_hash, replace_pointer
    from workflow_method_registry import segment_pointer
    from hand03_glove_inputs import clock_shift
    d = delivery(segment)
    if not d:
        return 'no_delivery'
    manifest = d['manifest']
    path = _data_root.viewer_data() / 'computed' / segment.key / segment_pointer('skeleton', method)
    if not path.is_file():
        return 'missing'
    row = _read(path)
    state = result_state(segment, method, row, manifest)['state']
    if state != 'rebindable' or method in DERIVED_METHODS:
        return state
    if clock_shift(manifest):
        return 'stale'
    if not write:
        return 'rebindable'
    recorded = dict(row.get('inputPortsSha256') or {})
    if method in TOUCH_ONLY_METHODS:
        fields = [k for k in recorded if k.startswith('touch.')] + [k for k in ('touch.restBaseline', 'touch.clockAlignment')
                                                                     if k not in recorded]
        keys = list(dict.fromkeys(fields))
        new_consumes = list(dict.fromkeys(list(row.get('consumes') or []) + ['touch.restBaseline', 'touch.clockAlignment']))
    else:
        keys = [k for k in INPUT_PORTS[method]]
        new_consumes = consumes(method)
    ports = dict(recorded, **{k: port_hash(manifest, k) for k in keys})
    if HAND_SHAPE_CLOCK in INPUT_PORTS.get(method, ()):
        ports[HAND_SHAPE_FILE] = hand_shape_file_sha(manifest, compute=True)
    entry = ((manifest.get('ports') or {}).get('touch') or {}).get('clockAlignment') or {}
    row.update(rebindFrom=row.get('deliverySha256'), deliverySha256=manifest['deliverySha256'],
               previousPointerSha256=(row.get('previousPointerSha256') or []) + [hashlib.sha256(path.read_bytes()).hexdigest()],
               inputPortsSha256=ports, consumes=new_consumes, clockAlignmentSha256=entry.get('sha256'),
               reboundAt=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))
    replace_pointer(path, row, manifest, clip=segment.key, static=bool(row.get('static')), root=VIEWER.parent)
    return 'rebound'


def consumes(method):
    """01 field keys and extra inputs a 03 hand method reads (recorded in its pointer and receipt)."""
    extra = ['vendorHandCalibration'] if method == 'human_emf_tip_ik' else []
    skeleton = [HAND_SHAPE_FILE] if HAND_SHAPE_CLOCK in INPUT_PORTS.get(method, ()) else []
    return list(INPUT_PORTS[method]) + ['sampling.frames', 'touchMap', 'touchWeights', 'touchSitesCalibration', 'calibrationProfile', HEAD_STEREO_KEY] + skeleton + extra


def input_ports_sha256(manifest, method, touch_map_sha256=None, touch_weights_sha256=None, calibration_sha256=None,
                       compute_skeleton=False):
    """{input name: sha256} with the rule of workflow_02_seg.input_ports_sha256 (delivery portSha256, else the
    canonical hash of the port; 'handSamples.wrists' = wristsSha256), plus 'touchMap' (operator map sha or null)."""
    from workflow_delivery_freshness import port_hash
    ports = manifest.get('ports') or {}
    out = {name: port_hash(manifest, name) for name in INPUT_PORTS[method]}
    out['touchMap'] = touch_map_sha256        # 01 glove touch map (glove_touch_maps.resolve) sha256; null = legacy unbound
    out['touchWeights'] = touch_weights_sha256  # its glove cell -> MANO surface weights W (weightsSha256)
    out['touchSitesCalibration'] = calibration_sha256   # recording calibration (touch sites, rest baseline)
    # 01 hand calibration profile the delivered wrists were computed with ({id, version, sha256}; null before 01 sends it).
    prof = (ports.get('handSamples') or {}).get('calibrationProfile')
    out['calibrationProfile'] = {k: prof.get(k) for k in ('id', 'version', 'sha256')} if prof else None
    from hand03_glove_inputs import clock_shift
    if clock_shift(manifest):
        out['gloveClock'] = clock_shift(manifest)   # 01 clock that moves glove times (see current_extra_inputs)
    if head_stereo_sha(manifest):
        out[HEAD_STEREO_KEY] = head_stereo_sha(manifest)   # 01 head-stereo calibration (only when delivered, v1.1)
    if HAND_SHAPE_CLOCK in INPUT_PORTS.get(method, ()):
        out[HAND_SHAPE_FILE] = hand_shape_file_sha(manifest, compute=compute_skeleton)   # the SDK skeleton file it reads
    if method == 'human_emf_tip_ik':
        # vendor QNBot hand calibration (sensor-to-tip offsets) the testing IK method reads
        _compute()
        from hand03_emf_tip_ik import VENDOR_CALIBRATION
        out['vendorHandCalibration'] = hashlib.sha256(VENDOR_CALIBRATION.read_bytes()).hexdigest() if VENDOR_CALIBRATION.is_file() else None
    return out


def _rigid(spec):
    """4x4 from {rotation 3x3, translationM} or a 4x4 list; None when absent."""
    if spec is None:
        return None
    if isinstance(spec, dict):
        m = np.eye(4); m[:3, :3] = np.asarray(spec['rotation'], float); m[:3, 3] = np.asarray(spec['translationM'], float)
    else:
        m = np.asarray(spec, float).reshape(4, 4)
    return m if np.isfinite(m).all() else None


def recording_profile(segment):
    """The recording's wrist tag calibration archive profile (01 archive: explicit binding, else by recording
    time) as {activeProfileId, version, sha256, path, binding, profile}, or None when the archive has none."""
    if str(ROOT / 'code') not in sys.path:
        sys.path.insert(0, str(ROOT / 'code'))
    from ego_hand.wrist_profiles import resolve
    return resolve(segment.session)


def declared_install(segment, idx=1, side='left'):
    """wrist_from_marker of one tag for this recording: its calibration archive profile, else the layout the
    recording declares (metadata, else derived/world-settings.json)."""
    profile = recording_profile(segment)
    if profile is not None:
        row = next((m for m in profile['profile']['markers'] if m['idx'] == idx), None)
        if row is None:
            return None
        m = np.eye(4)
        m[:3, :3] = np.asarray(row['wrist_from_marker']['rotation'], float)
        m[:3, 3] = np.asarray(row['wrist_from_marker']['translationM'], float)
        return m
    meta = _read(Path(segment.session) / 'metadata.json')
    layouts = meta.get('wristMarkerLayouts')
    settings = Path(segment.session) / 'derived/world-settings.json'
    if not layouts and settings.is_file():
        layouts = _read(settings).get('wristMarkerLayouts')
    row = next((m for m in ((layouts or {}).get(side) or {}).get('markers') or [] if m.get('idx') == idx), None)
    if row is None:
        return None
    m = np.eye(4)
    m[:3, :3] = np.asarray(row['rotation'], float).reshape(3, 3) if row.get('rotation') is not None else \
        __import__('scipy.spatial.transform', fromlist=['Rotation']).Rotation.from_quat(row['quaternion_xyzw']).as_matrix()
    m[:3, 3] = np.asarray(row['position_m'], float)
    return m


def profile_install(hand, idx=1):
    """(wrist_from_marker 4x4 of tag idx, source) from the delivered 01 calibration profile, or (None, reason).

    handSamples.calibrationProfile = {id, version, sha256} plus either the profile body (markers) or a path to it;
    a path is only trusted when its canonical sha256 matches."""
    prof = hand.get('calibrationProfile')
    if not prof:
        return None, 'delivery_has_no_calibrationProfile'
    body = prof.get('profile') if isinstance(prof.get('profile'), dict) else (prof if prof.get('markers') else None)
    if body is None and prof.get('path'):
        path = _data_root.join(ROOT, prof['path'])
        if not path.is_file():
            return None, 'profile_file_missing'
        body = _read(path)
        from workflow_delivery_contract import canonical_sha256
        if prof.get('sha256') not in (canonical_sha256(body), hashlib.sha256(path.read_bytes()).hexdigest()):
            return None, 'profile_sha256_mismatch'
    if body is None:
        return None, 'profile_body_not_delivered'
    row = next((m for m in body.get('markers') or [] if m.get('idx') == idx), None)
    w = (row or {}).get('wrist_from_marker')
    if not w:
        return None, f'profile_has_no_marker_{idx}'
    m = np.eye(4); m[:3, :3] = np.asarray(w['rotation'], float); m[:3, 3] = np.asarray(w['translationM'], float)
    return m, 'delivery_calibrationProfile'


def profile_consistency(hand, install, idx=1, tol_deg=0.1, tol_mm=0.5):
    """Does the delivered worldFromWrist equal worldFromMarker(idx) @ inv(profile install) on every frame with both?"""
    if install is None:
        return dict(status='not_checkable', reason='no profile install')
    inv = np.linalg.inv(install); deg, mm = [], []
    for w in hand.get('wrists') or []:
        marker = next((x for x in w.get('markers') or [] if x.get('idx') == idx), None)
        wm, ww = (_rigid(marker.get('worldFromMarker')) if marker else None), _rigid(w.get('worldFromWrist'))
        if wm is None or ww is None:
            continue
        expect = wm @ inv
        c = np.clip((np.trace(expect[:3, :3].T @ ww[:3, :3]) - 1) / 2, -1, 1)
        deg.append(float(np.degrees(np.arccos(c)))); mm.append(float(np.linalg.norm(expect[:3, 3] - ww[:3, 3]) * 1e3))
    if not deg:
        return dict(status='not_checkable', reason='delivery has no markers[].worldFromMarker with worldFromWrist')
    ok = max(deg) <= tol_deg and max(mm) <= tol_mm
    return dict(status='consistent' if ok else 'inconsistent', frames=len(deg), maxRotationDeg=round(max(deg), 4),
                maxTranslationMm=round(max(mm), 3), toleranceDeg=tol_deg, toleranceMm=tol_mm)


HEAD_STEREO_KEY = 'headStereoCalibration'   # 01 delivery contract v1.1: the head-stereo calibration the delivery used


def head_stereo_sha(manifest):
    """Canonical sha256 of 01's delivered headStereoCalibration block, None when the delivery has none (older
    deliveries: nothing is recorded, so their results keep their input hashes)."""
    block = (manifest or {}).get(HEAD_STEREO_KEY)
    if not block:
        return None
    from workflow_delivery_freshness import canonical_sha256
    return canonical_sha256(block)


def stereo_calibration(segment, manifest):
    """(calibration, info): the head-stereo calibration 01's delivery declares in headStereoCalibration.
    bound_profile -> the recording calibration.json with that profile's cam0 / cam1 intrinsics and cam0 <- cam1
    (ego_hand.head_stereo_profiles.effective_calibration, whose identity must equal the delivered profile);
    factory_reported, or no block (delivery before contract v1.1) -> calibration.json as recorded."""
    calib = _read(Path(segment.session) / 'calibration.json')
    block = (manifest or {}).get(HEAD_STEREO_KEY) or {}
    sha = head_stereo_sha(manifest)
    if block.get('source') != 'bound_profile':
        return calib, dict(source=block.get('source') or 'recording_calibration_json', sha256=sha)
    import sys
    if str(ROOT / 'code') not in sys.path:
        sys.path.insert(0, str(ROOT / 'code'))
    from ego_hand import head_stereo_profiles as hs
    effective, info = hs.effective_calibration(calib, segment.recording_id)
    if hs.identity(info) != block.get('profile'):
        raise ValueError('01 交付的头戴双目标定档与该录制当前绑定的不一致，请等 01 更新交付后再算')
    return effective, dict(source='bound_profile', profile=block.get('profile'), sha256=sha)


def calibration_trace(segment, d, idx=1):
    """Per-grid-frame tag pose, camera pose and the cam0 model for the 03 calibration editor preview.

    worldFromMarker comes from the 01 delivery (handSamples.wrists[].markers[idx].worldFromMarker) when 01 sends
    it; until then it is derived as worldFromWrist @ wrist_from_marker of the declaration the delivery used."""
    m = d['manifest']; ports = m.get('ports') or {}
    hand = ports.get('handSamples') or {}
    camera_port = ports.get('camera') or {}
    grid = m['sampling']['frames']
    world = {}
    if camera_port.get('path'):
        path = _data_root.join(ROOT, camera_port['path'])
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == camera_port.get('sha256'):
            world = {str(f['leftDeviceNs']): f for f in _read(path).get('frames') or []}
    wrists = {str(w.get('leftDeviceNs')): w for w in hand.get('wrists') or []}
    install, install_source = profile_install(hand, idx)
    if install is None:
        install = declared_install(segment, idx, hand.get('side') or 'left'); install_source = 'recording_declared_layout'
    check = profile_consistency(hand, install if install_source == 'delivery_calibrationProfile' else None, idx)
    marker_rows, camera_rows, sources = [], [], set()
    for g in grid:
        ns = str(g['left_device_ns']); w = wrists.get(ns) or {}
        marker = next((x for x in w.get('markers') or [] if x.get('idx') == idx), None)
        wm = _rigid(marker.get('worldFromMarker')) if marker else None
        if wm is not None:
            sources.add('delivery_markers')
        else:
            ww = _rigid(w.get('worldFromWrist'))
            if ww is not None and install is not None:
                wm = ww @ install; sources.add('derived_worldFromWrist_x_' + ('profile_install' if install_source == 'delivery_calibrationProfile' else 'declared_install'))
        cw = _rigid((world.get(ns) or {}).get('cameraFromWorld'))
        marker_rows.append(None if wm is None else np.round(wm[:3, :4], 7).ravel().tolist())
        camera_rows.append(None if cw is None else np.round(cw[:3, :4], 7).ravel().tolist())
    calib, stereo = stereo_calibration(segment, m)      # 01 headStereoCalibration (bound profile or device values)

    def model(eye):
        lens = (calib.get('reported') or {}).get(f'/ego/camera/{eye}/intrinsics') or {}
        K, s = lens.get('K') or [0] * 9, 960. / float(lens.get('width') or 960)
        return dict(model=lens.get('distortion_model'), width=960, height=540, fx=K[0] * s, fy=K[4] * s,
                    cx=K[2] * s, cy=K[5] * s, D=lens.get('D'))
    ext = (calib.get('reported_transforms') or {}).get('/ego/camera/1/extrinsics') or {}
    cam1_from_cam0 = None
    if ext.get('parent_frame_id') == 'cam0' and len(ext.get('rotation') or []) == 4:
        from scipy.spatial.transform import Rotation
        r01 = Rotation.from_quat(ext['rotation']).as_matrix(); t01 = np.asarray(ext['translation'], float)   # cam0 <- cam1
        inv = np.eye(4); inv[:3, :3] = r01.T; inv[:3, 3] = -r01.T @ t01
        cam1_from_cam0 = np.round(inv[:3, :4], 9).ravel().tolist()
    return dict(markerIdx=idx, side=hand.get('side') or 'left',
                markerSource=sorted(sources) or ['none'],
                deliveryProfile=({k: v for k, v in hand['calibrationProfile'].items() if k in ('id', 'version', 'sha256', 'path')}
                                 if hand.get('calibrationProfile') else None),
                installSource=install_source, profileConsistency=check,
                declaredWristFromMarker=None if install is None else np.round(install, 9).tolist(),
                cam0=model(0), cam1=model(1), cam1FromCam0=cam1_from_cam0, headStereo=stereo,
                frameUrl=f'/frame-cache/{segment.recording_id}/{segment.key}/frames/cam{{eye}}/{{index:06d}}.jpg',
                convention='3x4 row-major [R|t]; worldFromMarker maps marker to world, cameraFromWorld maps world to cam0',
                reference=legacy_reference(segment, grid),
                frames=dict(worldFromMarker=marker_rows, cameraFromWorld=camera_rows))


def legacy_reference(segment, grid):
    """Legacy human_emf 2D overlay of the same named clip as cam0 rays per grid frame (display reference only).

    The old pipeline's hand is not ground truth; it is the visual reference the operator already reviewed."""
    path = VIEWER / f'frames-{segment.segment_id}.js'
    if not path.is_file():
        return None
    text = path.read_text(encoding='utf8')
    data, _ = json.JSONDecoder().raw_decode(text[text.index('={') + 1:])
    kinv = np.linalg.inv(np.asarray(data['virtualCamera']['K'], float))
    rays = {}
    for f in data.get('frames') or []:
        o = (f.get('overlays') or {}).get('human_emf') or {}
        if o.get('valid') and o.get('handPoints2d'):
            uv = np.asarray(o['handPoints2d'], float); r = np.c_[uv, np.ones(len(uv))] @ kinv.T
            rays[int(f['cameras'][0]['deviceNs'])] = r / np.linalg.norm(r, axis=1, keepdims=True)
    if not rays:
        return None
    keys = np.array(sorted(rays)); rows = []
    for g in grid:
        ns = int(g['left_device_ns']); k = int(np.argmin(np.abs(keys - ns)))
        rows.append(np.round(rays[int(keys[k])], 6).tolist() if abs(keys[k] - ns) <= 20e6 else None)
    return dict(kind='legacy_human_emf_rays_cam0', source=_data_root.rel(path, VIEWER.parent).as_posix(),
                jointIndices=[0, 1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24],
                note='old pipeline hand (visually reviewed), not ground truth', rays=rows)


MANO_METHODS = ()   # the per-frame MANO hand is its own method now (human_mano_pose); tip_ik publishes no MANO file


CAPSULE_SURFACE = False   # owner 2026-11-30: the capsule hand surface is retired; 02 / 04 read human_mano_pose


def surface_files(segment, d, method, job, touch, times, joints, valid, confidence=None, joint_sigma=None):
    """hand-surface-30hz.npz (capsule, scripts/hand03_surface.py) and its pointer/receipt fields. Retired 2026-11-30
    (CAPSULE_SURFACE False): no file, no surfaceUrl / topologySha256, no touch_site_anchor_* / surface_sensor_site; the
    per-frame MANO hand is the 03 method human_mano_pose."""
    if not CAPSULE_SURFACE:
        side = str(((d['manifest'].get('ports') or {}).get('handSamples') or {}).get('side') or 'left').upper()
        return {}, dict(handSide=side), dict(surface=dict(status='retired', note='capsule hand surface retired '
                                                          '2026-11-30; read the 03 method human_mano_pose'))
    from hand03_surface import surface_npz
    data, block, _ = surface_npz(times, joints, valid, blocks=(touch or {}).get('siteBlocks'), confidence=confidence,
                                 joint_sigma=joint_sigma)
    if method in ('human_emf', 'human_sdk_raw30'):
        block['missingFields'] = dict(block['missingFields'],
                                      note=f'{method} is uncleaned: no per-frame confidence or joint sigma exists for it')
    name = 'hand-surface-30hz.npz'
    side = str(((d['manifest'].get('ports') or {}).get('handSamples') or {}).get('side') or 'left').upper()
    pointer = dict(surfaceUrl=f'viewer/computed/{segment.key}/versions/{job}-03-{method}/{name}',
                   surfaceSha256=hashlib.sha256(data).hexdigest(), topologySha256=block['topologySha256'], handSide=side)
    files, receipt = {name: data}, dict(surface=block)
    if method in MANO_METHODS:
        # one MANO hand for 02 and 04 (hand03_mano_fit): per-frame MANO pose / vertices fitted to the 03 joints, the
        # model of the touch map's hand, touch blocks on their calibrated MANO faces (01 W)
        from hand03_mano_fit import mano_npz
        hand = str(((touch or {}).get('touchMap') or {}).get('hand') or side).lower()
        mdata, mblock = mano_npz(times, joints, valid, hand, blocks=(touch or {}).get('siteBlocks'))
        mname = 'hand-mano-30hz.npz'
        files[mname] = mdata; receipt['mano'] = mblock
        pointer.update(manoUrl=f'viewer/computed/{segment.key}/versions/{job}-03-{method}/{mname}',
                       manoSha256=hashlib.sha256(mdata).hexdigest(), manoHand=hand)
    return files, pointer, receipt


def contact_state(site_contact, tactile_valid):
    from hand03_surface import contact_state as state
    return state(site_contact, tactile_valid)


def profile_check(d, idx=1, segment=None):
    """Receipt block: which 01 calibration profile the delivered wrists use, whether they are consistent with it,
    and whether it is the profile the recording's calibration archive names now."""
    if not d:
        return dict(status='no_01_delivery')
    hand = (d['manifest'].get('ports') or {}).get('handSamples') or {}
    install, source = profile_install(hand, idx)
    prof = hand.get('calibrationProfile')
    out = dict(profile=({k: v for k, v in prof.items() if k in ('id', 'version', 'sha256', 'path')} if prof else None),
               installSource=source, consistency=profile_consistency(hand, install, idx))
    if segment is not None:
        current = recording_profile(segment)
        out['recordingProfile'] = (None if current is None else
                                   dict(id=current['activeProfileId'], version=current['version'],
                                        sha256=current['sha256'], binding=current['binding']['kind']))
        out['deliveryMatchesRecording'] = bool(prof and current and prof.get('sha256') == current['sha256'])
    return out


def sdk_rows(frames):
    """human_sdk_raw30 rows: the recorded SDK wrist-local joints of each 30 Hz frame, unchanged, with 01's wrist.

    No EMF, no FABRIK, no cleaning; a frame without a matching SDK packet or without a delivered wrist stays missing."""
    rows = []
    for f in frames:
        points = _sdk_local(f.get('sdk'))
        side = (f.get('sdk') or {}).get('hand_side') or 'left'
        wrist = (f.get('wrists') or {}).get(side) or {}
        row = dict(time_s=f['time_s'], wristLocalPoints=None if points is None else points.tolist(),
                   worldFromWrist=wrist.get('worldFromWrist'), wristRegistration=wrist.get('status', 'unknown'),
                   evidence=[dict(status='sdk_recorded')] * 5)
        if points is None:
            row['reason'] = 'no_matching_wrist_local_sdk'
        sdk = f.get('sdk') or {}
        if sdk.get('host_mono_ns') is not None:
            row['sdkHostMonoNs'] = int(sdk['host_mono_ns'])
        rows.append(row)
    return rows


FINGER_TIPS = (4, 9, 14, 19, 24)
OBSERVED_JOINT_SIGMA_M = float(np.hypot(.004, .003))   # hand03_clean_v2: wristSigmaReference 4 mm (+) localSigmaObservedM 3 mm


def wrist_tag_sigma(manifest, side, n):
    """01 handSamples.wristSigma for the hand side on the delivery grid as {sigmaMm, sigmaDeg, positionM (delivered
    wrist translation), sha256, version}, or None when 01 did not deliver it (or its frames are not the grid)."""
    block = (manifest.get('wristSigma') or {}).get(side)
    wrists = ((manifest.get('ports') or {}).get('handSamples') or {}).get('wrists') or []
    if not block or len(block.get('frames') or []) != n:
        return None
    nan = float('nan')
    pos, rot = [], []
    for i in range(n):
        w = (wrists[i] if i < len(wrists) else None) or {}
        pose = w.get('worldFromWrist') or {}
        tr, r = pose.get('translationM'), pose.get('rotation')
        ok = bool(tr) and bool(r)
        pos.append([float(v) for v in tr] if ok else [nan] * 3)
        rot.append(np.asarray(r, float).reshape(3, 3).tolist() if ok else [[nan] * 3] * 3)
    return dict(sigmaMm=[nan if f.get('sigmaMm') is None else float(f['sigmaMm']) for f in block['frames']],
                sigmaDeg=[nan if f.get('sigmaDeg') is None else float(f['sigmaDeg']) for f in block['frames']],
                positionM=pos, rotation=rot, sha256=block.get('sha256'), version=block.get('version'))


FUSED_METHODS = ('none', 'stereo_only', 'exo_only', 'fused_ivw')   # = hand03_emf_tip_ik.ANCHOR_SOURCES


def fused_wrists(manifest, side, n):
    """01 handSamples.fusedWrists (01's final wrist: head stereo + EXO) for the hand side on the delivery grid as
    {positionM, rotation (world from wrist; 01's wrist.axes rows are the wrist axes, so rotation = axes^T), sigmaMm,
    sigmaDeg, method (FUSED_METHODS index), sha256, version, conflicts}; NaN where 01 has no wrist. None when 01 did not
    deliver it or its frames are not the grid."""
    block = (manifest.get('fusedWrists') or {}).get(side)
    if not block or len(block.get('frames') or []) != n:
        return None
    nan = float('nan')
    pos, rot, s, sd, method = [], [], [], [], []
    for f in block['frames']:
        w = f.get('wrist') or {}
        ok = w.get('origin') is not None and w.get('axes') is not None
        pos.append([float(v) for v in w['origin']] if ok else [nan] * 3)
        rot.append(np.asarray(w['axes'], float).reshape(3, 3).T.tolist() if ok else [[nan] * 3] * 3)
        s.append(float(f['sigmaMm']) if ok and f.get('sigmaMm') is not None else nan)
        sd.append(float(f['sigmaDeg']) if ok and f.get('sigmaDeg') is not None else nan)
        m = f.get('method') or 'none'
        method.append(FUSED_METHODS.index(m) if ok and m in FUSED_METHODS else 0)
    return dict(positionM=pos, rotation=rot, sigmaMm=s, sigmaDeg=sd, method=method, sha256=block.get('sha256'),
                version=block.get('version'), conflicts=(block.get('summary') or {}).get('conflicts'))


def position_error_baseline(d):
    """(cm, source) recording baseline of the 03 hand position error from the image calibration of the wrist tag
    profile 01 delivered (provenance.errorOnNewDelivery, else crossValidation: jointToRayMmMedian = median distance of
    the 03 joints to the reviewed 2-D image rays). None when 01 sends no profile or the profile has no image check."""
    prof = ((d or {}).get('manifest', {}).get('ports', {}).get('handSamples') or {}).get('calibrationProfile') or {}
    path = _data_root.join(ROOT, prof['path']) if prof.get('path') else None
    if path is None or not path.is_file():
        return None, None
    prov = (_read(path).get('provenance') or {})
    for key, row in (('errorOnNewDelivery', prov.get('errorOnNewDelivery')),
                     ('crossValidation.fitEven_scoreOdd', (prov.get('crossValidation') or {}).get('fitEven_scoreOdd'))):
        mm = (row or {}).get('jointToRayMmMedian')
        if mm is not None:
            return float(mm) / 10., dict(profile=prof.get('id'), version=prof.get('version'), field=f'provenance.{key}.jointToRayMmMedian',
                                       reference=(row or {}).get('reference'), frames=(row or {}).get('frames'))
    return None, None


def finger_position_error(arrays, d, cleaned):
    """(T, 5) float32 cm: per frame, per finger position error = recording baseline (image calibration) x per-frame
    factor. Cleaned (clean v2): factor = fingertip joint sigma / the sigma of an observed frame (wrist 4 mm (+) finger
    3 mm), at least 1, so filled / held frames grow. Uncleaned (human_emf, sdk_raw30): factor 1 on frames with a hand
    in the world, else NaN. Returns (errors, meta)."""
    base, source = position_error_baseline(d)
    n = len(arrays['source_times_s'])
    meta = dict(baselineCm=base, baselineSource=source,
                factor=('fingertip joint_sigma_m / %.4f m (observed frame), >= 1' % OBSERVED_JOINT_SIGMA_M) if cleaned
                else '1 where the hand is in the world, else NaN',
                note='recording baseline x per-frame factor; the baseline is the image-calibration residual of the wrist tag '
                     'profile (03 joints vs reviewed 2-D rays), not an independent ground truth')
    if base is None:
        return np.full((n, 5), np.nan, np.float32), meta
    if cleaned:
        sig = np.asarray(arrays['joint_sigma_m'], float)[:, list(FINGER_TIPS)]
        ok = np.asarray(arrays['source_hand_valid'], bool)[:, None] & np.isfinite(sig)
        factor = np.where(ok, np.maximum(sig / OBSERVED_JOINT_SIGMA_M, 1.), np.nan)
    else:
        ok = np.asarray(arrays['world_valid'], bool) & np.asarray(arrays['hand_valid'], bool)
        factor = np.where(ok[:, None], 1., np.nan) * np.ones((1, 5))
    return (base * factor).astype(np.float32), meta


def emf_result(segment, rows, frames, d, touch, touch_override, method='human_emf'):
    """human_emf: the raw EMF/FABRIK rows (no repair, no wrist filling) plus the raw 03 tactile channel.

    With a complete 01 delivery the arrays (on its 30 Hz grid) are published with the contract pointer."""
    from hand03_emf_publish import emf_arrays, publish, summary
    times = np.array([float(f['time_s']) for f in frames])
    arrays = emf_arrays(rows, times, touch_override)
    arrays['finger_position_error_cm'], error_meta = finger_position_error(arrays, d, cleaned=False)
    report = dict(summary(arrays), tactileSource=touch, calibrationProfileCheck=profile_check(d, segment=segment),
                  fingerPositionError=error_meta)
    out = []
    for i, row in enumerate(rows):
        tactile = None
        if touch_override is not None and arrays['tactile_valid'][i]:
            k = int(arrays['hand_aperture_phase'][i]); names = arrays['hand_aperture_phase_names']
            tactile = dict(counts=arrays['tactile_counts'][i].tolist(), contactActive=arrays['contact_active'][i].tolist(),
                           handAperturePhase=str(names[k]) if k < len(names) else k)
        out.append(dict(row, hand03Touch=tactile))
    extra = dict(hand03Report=report)
    if d and d['manifest'].get('status') == 'complete' and len(d['grid']) >= 2:
        inputs = [dict(role='delivery01', url=_data_root.rel(d['path'], VIEWER.parent).as_posix(),
                       sha256=hashlib.sha256(d['path'].read_bytes()).hexdigest(),
                       deliverySha256=d['manifest']['deliverySha256'], portsUsed=d['portsReady'])]
        code = [Path(__file__).resolve(), ROOT / 'scripts/hand03_emf_publish.py', ROOT / 'scripts/hand03_touch.py',
                ROOT / 'scripts/hand03_surface.py']
        job = secrets.token_hex(8)
        files, pointer_fields, receipt_fields = surface_files(segment, d, method, job, touch, arrays['source_times_s'],
                                                              arrays['world_points_m'], arrays['world_valid'])
        if 'touch_site_contact' in arrays and 'touch_site_contact_state' not in arrays:
            arrays['touch_site_contact_state'] = contact_state(arrays['touch_site_contact'], arrays['tactile_valid'])
        extra.update(hand03Pointer=publish(VIEWER.parent, segment.key, job, arrays, d['manifest'], d['grid'],
                                           inputs, report, code, touch_map_sha256=(touch or {}).get('touchMapSha256'),
                                           files=files, pointer_fields=dict(pointer_fields, consumes=consumes(method),
                                                                 baselineProvenance=(touch or {}).get('baselineProvenance'),
                                                                 clockAlignmentSha256=(touch or {}).get('clockAlignmentSha256')), receipt_fields=receipt_fields,
                                           input_ports_sha256=input_ports_sha256(d['manifest'], method,
                                                                                 (touch or {}).get('touchMapSha256'),
                                                                                 (touch or {}).get('touchWeightsSha256'),
                                                                                 (touch or {}).get('calibrationSha256'), compute_skeleton=True),
                                           touch_regions=(touch or {}).get('touchRegions'), method_id=method))
    return out, extra


def clean(segment, interval, method, frames, calibration, counts, d=None, touch=None, touch_override=None, source_frames=None):
    """Run a 03 segment method on the EMF/FABRIK rows. Returns (rows, extra payload fields).

    touch_override: hand03_touch result on the same frames (replaces the counts-based contact)."""
    if method not in SEG_METHODS:
        raise ValueError('Unknown 03 segment method: ' + str(method))
    _compute()
    from hand03_clean_v2 import clean_recorded, clean_recorded_arrays, to_grid, publish_delivered
    rows, report = clean_recorded(frames, counts, touch_override=touch_override)
    report = dict(report, tactileSource=touch, calibrationProfileCheck=profile_check(d, segment=segment))
    extra = dict(hand03Report=report)
    if d and d['manifest'].get('status') == 'complete' and len(d['grid']) >= 2:
        arrays, _ = clean_recorded_arrays(frames, counts, touch_override=touch_override)
        t = np.array([float(f['time_s']) for f in frames])
        inputs = [dict(role='delivery01', url=_data_root.rel(d['path'], VIEWER.parent).as_posix(),
                       sha256=hashlib.sha256(d['path'].read_bytes()).hexdigest(),
                       deliverySha256=d['manifest']['deliverySha256'], portsUsed=d['portsReady'])]
        grid_arrays = to_grid(arrays, t, d['grid'])
        if method == 'human_emf_clean_v3':
            # testing: clean_v2 projected onto the joint-angle hand model (compute/hand03_clean_v3.py)
            import hand03_clean_v3 as v3
            side = str(((d['manifest'].get('ports') or {}).get('handSamples') or {}).get('side') or 'left').lower()
            grid_arrays, joint_report = v3.project_arrays(grid_arrays, hand_side=side)
            report = dict(report, jointModel=joint_report)
            publish_delivered = v3.publish
        if method == 'human_emf_tip_ik':
            # testing: EMF position + quaternion + vendor tip offset, joint-limited IK (compute/hand03_emf_tip_ik.py)
            import hand03_emf_tip_ik as tip_ik
            from hand03_glove_inputs import emf_packets
            if source_frames is None or len(source_frames) != len(grid_arrays['source_times_s']) or not np.allclose(
                    [float(f['time_s']) for f in source_frames], grid_arrays['source_times_s']):
                raise ValueError('EMF 指尖 IK 需要 01 交付网格上的 SDK 帧')
            sdk = []
            for f in source_frames:
                pts = _sdk_local(f.get('sdk'))
                sdk.append(pts if pts is not None else np.full((25, 3), np.nan))
            packets = [p[2] if p else None for p in emf_packets(d['manifest'], [float(f['time_s']) for f in source_frames])]
            side = str(((d['manifest'].get('ports') or {}).get('handSamples') or {}).get('side') or 'left').lower()
            base_cm, base_src = position_error_baseline(d)   # 01 wrist-tag profile: measured joint-to-ray error
            grid_arrays, ik_report = tip_ik.ik_arrays(grid_arrays, np.array(sdk), packets, hand_side=side,
                                                      wrist_sigma_m=base_cm / 100. if base_cm else None,
                                                      wrist_sigma_source=(base_src or {}).get('field'),
                                                      wrist_tag_sigma=wrist_tag_sigma(d['manifest'], side, len(sdk)),
                                                      fused_wrists=fused_wrists(d['manifest'], side, len(sdk)))
            report = dict(report, tipIk={k: v for k, v in ik_report.items() if k != 'jointModel'},
                          jointModel=ik_report['jointModel'])
            publish_delivered = tip_ik.publish
        sidecars = None
        if touch_override is not None and touch_override.get('stream') is not None:
            # Read-only processing record for the 03 touch-map editor (viewer/hand03-touch-map.js).
            from hand03_touch import trace_document
            doc = trace_document(segment.key, segment.recording_id, touch, touch_override['stream'],
                                 frames=dict(time_s=grid_arrays['source_times_s'],
                                             local=grid_arrays['selected_hand_xyz_local_m'],
                                             valid=grid_arrays['selected_hand_local_point_valid'][:, 0]))
            doc['handCameraCalibration'] = calibration_trace(segment, d)   # 03 calibration check (display only)
            sidecars = {'hand03-touch-trace.json': json.dumps(doc, ensure_ascii=False, allow_nan=False,
                                                              separators=(',', ':')).encode('utf-8')}
        job = secrets.token_hex(8)
        if 'touch_site_contact' in grid_arrays and 'touch_site_contact_state' not in grid_arrays:
            grid_arrays['touch_site_contact_state'] = contact_state(grid_arrays['touch_site_contact'], grid_arrays['tactile_valid'])
        grid_arrays['finger_position_error_cm'], error_meta = finger_position_error(grid_arrays, d, cleaned=True)
        report = dict(report, fingerPositionError=error_meta)
        files, surface_pointer, surface_receipt = surface_files(
            segment, d, method, job, touch, grid_arrays['source_times_s'], grid_arrays['source_joints_reference_m'],
            grid_arrays['source_hand_valid'], confidence=grid_arrays['frame_confidence'], joint_sigma=grid_arrays['joint_sigma_m'])
        sidecars = dict(sidecars or {}, **files)
        # touchMapSha256 binds the result to the operator touch map it used (null: recording calibration).
        pointer = publish_delivered(segment.key, job, grid_arrays, report,
                                    d['manifest'], d['grid'], inputs, view=VIEWER.parent, sidecars=sidecars,
                                    bindings=dict(touchMapSha256=(touch or {}).get('touchMapSha256'), consumes=consumes(method),
                                                  baselineProvenance=(touch or {}).get('baselineProvenance'),
                                                  clockAlignmentSha256=(touch or {}).get('clockAlignmentSha256'),
                                                  inputPortsSha256=input_ports_sha256(d['manifest'], method,
                                                                                      (touch or {}).get('touchMapSha256'),
                                                                                      (touch or {}).get('touchWeightsSha256'),
                                                                                      (touch or {}).get('calibrationSha256'), compute_skeleton=True),
                                                  **surface_pointer),
                                    receipt_fields=dict(touchRegions=(touch or {}).get('touchRegions'), **surface_receipt))
        extra.update(hand03Pointer=pointer)
    return rows, extra
