"""01 spatial contract. R is immutable. All SE(3) matrices map column vectors from right to left."""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

# D is the printed board's upper-left corner, x right, y up, z out of the print.
# OpenCV ChArUco B has y down and z into the print, as in ego_capture.world_space.
D_FROM_BOARD = np.diag([1., -1., -1., 1.])
FILE = 'manifest-01-spatial.json'
RECORD = 'world-reference.json'


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def sha256_file(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def publish(path, value):
    """Publish one complete document, also when more than one segment is being delivered."""
    path = Path(path)
    if path.is_file() and fingerprint(load(path)) == fingerprint(value):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False, encoding='utf8') as out:
        tmp = Path(out.name)
        try:
            json.dump(value, out, ensure_ascii=False, allow_nan=False, indent=2)
        except BaseException:
            out.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def rigid(value):
    mat = np.asarray(value, dtype=float)
    if (mat.shape != (4, 4) or not np.isfinite(mat).all() or not np.allclose(mat[3], [0, 0, 0, 1])
            or not np.allclose(mat[:3,:3].T @ mat[:3,:3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(mat[:3,:3]), 1., atol=1e-5)):
        raise ValueError('Expected a finite metric rigid transform')
    return mat


def pose(rotation, translation):
    mat = np.eye(4)
    if np.shape(rotation) != (3, 3) or np.shape(translation) != (3,):
        raise ValueError('Expected a 3x3 rotation and length-three translation')
    mat[:3,:3] = rotation
    mat[:3,3] = translation
    return rigid(mat)


def unpack(row):
    return pose(row['rotation'], row['translationM'])


def apply(transform, value, kind):
    """Convert source-frame geometric quantities; plane convention n·p + d = 0."""
    if value is None:
        return None
    m = rigid(transform)
    a = np.asarray(value, dtype=float)
    if kind == 'pose':
        return m @ rigid(a)
    if kind == 'cameraFromWorld':
        return rigid(a) @ np.linalg.inv(m)
    if kind == 'plane' and a.shape == (4,):
        n = m[:3,:3] @ a[:3]
        return np.r_[n, a[3] - n @ m[:3,3]]
    if kind in ('points', 'vectors') and a.shape[-1:] == (3,):
        moved = a @ m[:3,:3].T
        return moved + m[:3,3] if kind == 'points' else moved
    raise ValueError(f'Unsupported spatial quantity or shape: {kind}, {a.shape}')


def reference(recording, native_id, calibration, registration=None, reason=None):
    if not native_id:
        raise ValueError('Missing native worldId')
    exo = registration is not None
    mat = rigid(registration['T_D_R']) if exo else np.eye(4)
    core = dict(schema='ego-world-reference-v1', recordingId=recording, nativeWorldId=native_id,
                workingWorldId=recording + ':exo-table' if exo else native_id, kind='D' if exo else 'R',
                units='m', calibrationSha256=calibration, T_W_R=mat.tolist(),
                registration=registration, gravity_W=None)
    core['referenceVersion'] = fingerprint(core)
    return dict(core, selectionReason=reason)


def estimate(pairs, *, translation_tol_m=.015, angle_tol_deg=2.):
    """One vote per exposure. Fit on two folds, validate on the remaining exposures."""
    if len(pairs) < 9:
        raise ValueError('fewer than nine common board exposures')
    stamps = sorted(pairs, key=int)
    samples = np.asarray([D_FROM_BOARD @ np.linalg.inv(rigid(pairs[t][1])) @ rigid(pairs[t][0]) for t in stamps])
    held = np.arange(len(samples)) % 3 == 2
    train = samples[~held]
    rotations = Rotation.from_matrix(train[:,:3,:3])
    trans = np.median(train[:,:3,3], axis=0)
    # A robust pilot orientation around a representative unit quaternion.
    quat = rotations.as_quat()
    quat = np.where((quat @ quat[0])[:,None] < 0, -quat, quat)
    pilot = Rotation.from_quat(np.median(quat, axis=0))
    mask = ((np.linalg.norm(train[:,:3,3]-trans, axis=1) <= translation_tol_m)
            & (np.degrees((pilot.inv()*rotations).magnitude()) <= angle_tol_deg))
    if mask.sum() < max(4, .75*len(train)):
        raise ValueError('inconsistent registration on fitting exposures')
    fit = pose(rotations[mask].mean().as_matrix(), np.mean(train[mask,:3,3], axis=0))
    dt = np.linalg.norm(samples[held,:3,3]-fit[:3,3], axis=1)
    da = np.degrees(Rotation.from_matrix(fit[:3,:3].T @ samples[held,:3,:3]).magnitude())
    if dt.max() > translation_tol_m or da.max() > angle_tol_deg:
        raise ValueError('held-out board poses disagree with registration')
    return dict(T_D_R=fit.tolist(), fitInliers=int(mask.sum()), holdoutCount=int(held.sum()),
                maxHoldoutTranslationM=float(dt.max()), maxHoldoutRotationDeg=float(da.max()),
                translationToleranceM=translation_tol_m, rotationToleranceDeg=angle_tol_deg,
                observationsSha256=fingerprint([[t, pairs[t][0].tolist(), pairs[t][1].tolist()] for t in stamps]))


def safe_asset(session, name):
    if not name:
        raise ValueError('EXO asset is missing')
    p = (session / name).resolve()
    if not _data_root.within(p, session.resolve()):
        raise ValueError('EXO asset lies outside the recording')
    return p


def exo_evidence(session):
    """Read a verified fixed EXO board pose. No temporal association to a moving glove."""
    from ego_capture.exo_calibration import BOARD, MAX_RMS_PX, PROFILE
    report = load(session/'derived/exo-session.json')
    if report.get('session_id') != session.name or report.get('board') != BOARD:
        raise ValueError('EXO recording or board pattern mismatch')
    cameras = {}
    for cam in report.get('cameras', []):
        if not cam.get('calibration'):
            continue
        path = safe_asset(session, cam['calibration'])
        if sha256_file(path) != cam['calibration_sha256']:
            raise ValueError('EXO calibration changed')
        data = load(path)
        board, validation = data['board'], data['validation']
        if (data.get('schema') != PROFILE or any(board.get(k) != v for k,v in BOARD.items())
                or board.get('measured_square_mm') != report['measured_square_mm']
                or validation.get('status') != 'passed' or not validation.get('holdout_views')
                or not 0 <= float(validation['holdout_rms_px']) <= MAX_RMS_PX):
            raise ValueError('EXO fixed board calibration was not validated')
        e = data['extrinsics']
        camera = pose(e['R_camera_from_table'], e['t_camera_from_table_m'])
        cameras[cam['role']] = dict(T_W_EXO=(D_FROM_BOARD @ np.linalg.inv(camera)).tolist(),
                                    calibrationSha256=cam['calibration_sha256'], intrinsics=data['intrinsics'])
    if not cameras:
        raise ValueError('No validated EXO camera')
    return report, cameras


def fit_native(session, native_id, calibration, boards):
    pairs = {}
    paths = sorted((session/'derived/world-segments').glob('seg-*.json'))
    for name in ('world-frame.json','world-recording.json'):
        merged = session/'derived'/name
        if merged.is_file():
            paths.append(merged)
    for path in paths:
        s = load(path)
        if (s.get('worldId') != native_id or s.get('recordingId', s.get('inputs', {}).get('recordingId')) != session.name or
                s.get('inputs', {}).get('calibrationSha256') != calibration):
            continue
        for f in s['frames']:
            key = str(f['leftDeviceNs'])
            if key in boards and f.get('cameraFromWorld'):
                sample = unpack(f['cameraFromWorld'])
                if key in pairs and not np.allclose(sample, pairs[key][0]):
                    raise ValueError('Overlapping segments disagree on camera pose')
                pairs[key] = (sample, boards[key])
    if native_id.endswith(':recorded-table'):
        if not pairs:
            raise ValueError('缺少可核验桌面原点的共同曝光')
        # The board already defines both frames. Verify the known identity directly.
        differences = [D_FROM_BOARD @ np.linalg.inv(rigid(board)) @ rigid(native)
                       for native, board in pairs.values()]
        translation = max(np.linalg.norm(delta[:3, 3]) for delta in differences)
        angle = max(np.degrees(Rotation.from_matrix(delta[:3, :3]).magnitude()) for delta in differences)
        if translation > .015 or angle > 2.:
            raise ValueError('EXO 桌面位姿与同曝光的已核验原点不一致')
        return dict(T_D_R=np.eye(4).tolist(), verifiedExposures=len(differences),
                    maxTranslationM=float(translation), maxRotationDeg=float(angle),
                    translationToleranceM=.015, rotationToleranceDeg=2.,
                    observationsSha256=fingerprint([[t, a.tolist(), b.tolist()] for t, (a, b) in sorted(pairs.items())]))
    return estimate(pairs)


def captured_exo_evidence(session):
    evidence = session/'ego_world_pose.jsonl'
    meta = load(session/'ego-world-calibration.json')
    anchor = meta.get('fixedExo')
    if not anchor or not anchor.get('intrinsics') or not anchor.get('calibrationSha256'):
        raise ValueError('Live recording lacks a frozen fixed EXO camera calibration')
    ego = meta['device_profile']['calibration_id']
    boards = {}
    with evidence.open(encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if not row.get('available') or row.get('schema') != 'ego-head-world-pose-v1':
                continue
            if row.get('table_anchor_id') != anchor['anchorId'] or row.get('calibration_id') != ego:
                raise ValueError('Fixed EXO anchor or ego calibration changed during recording')
            stamp = str(row['device_timestamp_ns'][0])
            boards[stamp] = np.linalg.inv(rigid(row['T_world_from_cam0'])) @ D_FROM_BOARD
    if not boards:
        raise ValueError('No usable live common-board exposure')
    rigid(anchor['T_W_EXO'])
    return meta['table_square_mm'], {anchor['role']: anchor}, boards, evidence


def imported_exo_evidence(session):
    from ego_capture.exo_calibration import MAX_RMS_PX
    report, cameras = exo_evidence(session)
    timeline = safe_asset(session, report['ego']['frames'])
    boards = {}
    with timeline.open(encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            p = row.get('table_pose') or {}
            if (row['camera'] == 0 and row.get('table_pose_status') == 'board_supported'
                    and 0 <= float(p.get('holdout_rms_px', np.inf)) <= MAX_RMS_PX):
                boards[str(row['device_ns'])] = pose(p['R_camera_from_table'], p['t_camera_from_table_m'])
    return report['measured_square_mm'], cameras, boards, timeline


def exo_sources(session):
    if (session/'derived/exo-session.json').is_file():
        yield imported_exo_evidence
    if (session/'ego_world_pose.jsonl').is_file() and (session/'ego-world-calibration.json').is_file():
        yield captured_exo_evidence


def select_reference(session, native_id, calibration, mode='auto'):
    """Called after all native slices have been written. Other segments can supply board evidence."""
    session = Path(session)
    if native_id is None:
        core = dict(schema='ego-world-reference-v1', recordingId=session.name, nativeWorldId=None,
                    workingWorldId=None, kind='camera', cameraFrame='cam0_at_exposure', units='m',
                    calibrationSha256=calibration, T_W_R=None, registration=None, gravity_W=None)
        return dict(core, referenceVersion=fingerprint(core), selectionReason='逐曝光相机系观测')
    reason = native_reason(session, native_id, mode)
    if mode != 'stereo' and not native_id.endswith(':table-charuco'):
        for source in exo_sources(session):
            try:
                square, cameras, boards, evidence = source(session)
                fit = fit_native(session, native_id, calibration, boards)
                if native_id.endswith(':recorded-table'):
                    world = load(session/'derived/world-recording.json')
                    if world.get('worldId') != native_id or world['inputs']['squareMm'] != square:
                        raise ValueError('EXO 标定与 01 核验的桌面板不一致')
                fit.update(cameras=cameras, egoBoardEvidenceSha256=sha256_file(evidence),
                           boardSquareMm=square, tablePlane_W=[0., 0., 1., 0.],
                           planeSource='fixed board plane; local supports may differ')
                if source is captured_exo_evidence:
                    camera = next(iter(cameras.values()))
                    fit.update(anchorId=camera['anchorId'],
                               egoCalibrationId=load(session/'ego-world-calibration.json')['device_profile']['calibration_id'])
                return reference(session.name, native_id, calibration, fit, 'validated common fixed board')
            except (ValueError, OSError, KeyError, TypeError) as exc:
                reason = f'{reason}；固定 EXO 会话配准不可用：{exc}'
    return reference(session.name, native_id, calibration, reason=reason)


def native_reason(session, native_id, mode='auto'):
    """What the native reference uses and what it does not (no silent 'no EXO')."""
    if native_id.endswith(':recorded-table'):
        used = '世界系 = 录制时头戴双目配准的桌面 ChArUco 板（recorded-table）'
    elif native_id.endswith(':table-charuco'):
        used = '世界系 = 头戴双目看到的桌面 ChArUco 板（table-charuco）'
    else:
        used = f'世界系 = 头戴双目原生世界（{native_id}）'
    if mode == 'stereo':
        used += '；按设置只用双目'
    try:
        meta = load(Path(session) / 'metadata.json')
    except (OSError, ValueError):
        meta = {}
    mono = sorted(((meta.get('recording_world') or {}).get('mono_exo_profiles') or {})
                  or ((meta.get('capture_sources') or {}).get('exo') or {}))
    if mono:
        used += ('；单目 EXO（' + '、'.join(mono) + '）已在录制中配准到同一块桌面板，不参与世界原点选择，'
                 '它的腕标签观测作为 01 交付的 exoObservations / fusedWrists 提供')
    elif not (Path(session) / 'derived/exo-session.json').is_file():
        used += '；录制没有 EXO 相机'
    return used
