"""Head-stereo calibration from a short ChArUco board capture (01 设备与标定, 2026-11-30).

Input: synchronized cam0 / cam1 exposures of the station ChArUco board (exo_calibration.BOARD, 8 x 5, the measured
square), either live from the head stereo (application: POST /api/calibration/head-stereo/capture) or from a
recording + time window (read only). Output: a profile body that passes head_stereo_profiles.validate:

  cameras.cam0 / cam1   Kannala-Brandt (OpenCV fisheye) intrinsics per eye, refined on the board (cv2.fisheye.calibrate,
                        device-reported values as the initial guess) or kept as reported (keep_device_intrinsics);
  T_cam1_from_cam0      p_cam1 = R p_cam0 + t (m). Initialisation: per exposure and eye a board PnP, the rig
                        T1 T0^-1 per exposure, robust median over exposures. Refinement with the intrinsics fixed:
                        a joint fit of the rig and every board pose over all corners of both eyes (KB projection,
                        soft-L1) and cv2.fisheye.stereoCalibrate (CALIB_FIX_INTRINSIC); the lower joint RMS wins.
  quality               monoReprojPx {cam0, cam1} (per-eye board PnP), jointReprojPx (+ per eye), epipolarPx (both
                        directions, undistorted pinhole grid of each eye's own K), squareRelError (triangulated common
                        corners vs the declared square, median of per-exposure similarity scale - 1), frames.

Nothing here writes a file; head_stereo_profiles.save stores a result as a new version.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

METHOD = 'charuco_fisheye_stereo_v1'
MIN_CORNERS = 8          # per eye and common, per exposure
MIN_FRAMES = 6           # exposures that pass in both eyes
# Capture guidance (2026-11-30): a table-board-only capture cannot separate baseline from vergence; a usable station
# calibration has the board at 0.3-0.8 m, tilted, over the whole image, 30-60 exposures.
GUIDE_FRAMES = (30, 60)
GUIDE_DEPTH_M = (0.3, 0.8)
GUIDE_TILT_DEG = 20.          # largest board tilt seen should reach at least this
GUIDE_COVERAGE = 0.6          # fraction of a 4 x 3 image grid touched by board corners, per eye
GRID = (4, 3)
MAX_FRAMES = 60
OUTLIER_FACTOR = 3.      # exposure joint RMS > max(factor * median, OUTLIER_FLOOR_PX) is dropped once
OUTLIER_FLOOR_PX = 1.5
EYES = ('cam0', 'cam1')


# ---------------------------------------------------------------------------------------------- board + model

def board_spec(square_mm):
    from .exo_calibration import BOARD, validate_board_square
    square = validate_board_square(float(square_mm))
    return dict(type='charuco', id=BOARD['id'], squaresX=BOARD['width'], squaresY=BOARD['height'], squareMm=square,
                markerMm=round(square * BOARD['marker_m'] / BOARD['square_m'], 4), dictionary='DICT_4X4_50')


def object_points(square_mm):
    """(N, 3) board corners in metres, row = ChArUco corner id."""
    from .exo_calibration import _board
    return np.asarray(_board(float(square_mm)).getChessboardCorners(), float).reshape(-1, 3)


def detect(image, square_mm, detector=None):
    """{corner id: [u, v]} of the ChArUco corners in one native (fisheye) exposure, gray / BGR / RGB."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if detector is None:
        detector = make_detector(square_mm)
    corners, ids, _, _ = detector.detectBoard(gray)
    if ids is None or corners is None:
        return {}
    return {int(i): [float(p[0]), float(p[1])] for i, p in zip(ids.ravel(), corners.reshape(-1, 2))}


def make_detector(square_mm):
    from .exo_calibration import _board
    parameters = cv2.aruco.CharucoParameters()
    parameters.tryRefineMarkers = True
    markers = cv2.aruco.DetectorParameters()
    markers.minMarkerPerimeterRate = .01
    markers.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.CharucoDetector(_board(float(square_mm)), parameters, markers)


def kb_project(points, K, D):
    """Kannala-Brandt projection (cv2.fisheye model, no skew) of (N, 3) camera-frame points; behind -> nan."""
    points = np.asarray(points, float)
    K = np.asarray(K, float).reshape(3, 3)
    k1, k2, k3, k4 = np.asarray(D, float).ravel()[:4]
    z = points[:, 2]
    safe = np.where(z > 1e-9, z, np.nan)
    a, b = points[:, 0] / safe, points[:, 1] / safe
    r = np.hypot(a, b)
    theta = np.arctan(r)
    t2 = theta * theta
    theta_d = theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
    scale = np.where(r > 1e-12, theta_d / np.where(r > 1e-12, r, 1.), 1.)
    return np.c_[K[0, 0] * a * scale + K[0, 1] * b * scale + K[0, 2], K[1, 1] * b * scale + K[1, 2]]


def _rt(rvec, tvec):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, float).reshape(3, 1))[0]
    T[:3, 3] = np.asarray(tvec, float).ravel()
    return T


def _vec(T):
    return np.r_[cv2.Rodrigues(np.asarray(T, float)[:3, :3])[0].ravel(), np.asarray(T, float)[:3, 3]]


def _rms(residuals):
    residuals = np.asarray(residuals, float).reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum(residuals ** 2, axis=1)))) if len(residuals) else None


def _normalized(pixels, K, D):
    return cv2.fisheye.undistortPoints(np.asarray(pixels, float).reshape(-1, 1, 2), np.asarray(K, float),
                                       np.asarray(D, float)).reshape(-1, 2)


def board_pose(obj, pixels, K, D):
    """T_cam_from_board of a planar board seen by a fisheye eye (PnP in normalized coordinates, IPPE + iterative)."""
    norm = _normalized(pixels, K, D)
    obj = np.asarray(obj, float)
    # IPPE gives both planar solutions; keep those in front of the camera, best reprojection first (2026-11-30: taking
    # IPPE's first solution alone put an oblique board behind the camera and failed the whole card capture).
    candidates = []
    for flag in (cv2.SOLVEPNP_IPPE, cv2.SOLVEPNP_SQPNP):
        try:
            n, rvecs, tvecs, errors = cv2.solvePnPGeneric(obj, norm, np.eye(3), None, flags=flag)
        except cv2.error:
            continue
        for rvec, tvec in zip(rvecs[:n], tvecs[:n]):
            R = cv2.Rodrigues(rvec)[0]
            if float(tvec.ravel()[2]) > 0 and (obj @ R.T + tvec.reshape(1, 3))[:, 2].min() > 0:
                candidates.append((rvec, tvec))
        if candidates:
            break
    if not candidates:
        raise ValueError('标定板位于相机背面')
    best = None
    for rvec, tvec in candidates:
        ok, rvec, tvec = cv2.solvePnP(obj, norm, np.eye(3), None, rvec.copy(), tvec.copy(), useExtrinsicGuess=True,
                                      flags=cv2.SOLVEPNP_ITERATIVE)
        T = _rt(rvec, tvec)
        cam = obj @ T[:3, :3].T + T[:3, 3]
        if not ok or cam[:, 2].min() <= 0:
            continue
        err = float(np.mean(np.sum((cam[:, :2] / cam[:, 2:3] - norm) ** 2, axis=1)))
        if best is None or err < best[0]:
            best = (err, T)
    if best is None:
        raise ValueError('标定板位于相机背面')
    return best[1]


# ---------------------------------------------------------------------------------------------- frames

def usable_frames(observations, square_mm, min_corners=MIN_CORNERS):
    """Exposures whose board is seen by both eyes: [{ids0, px0, ids1, px1, common, meta}]."""
    obj = object_points(square_mm)
    frames = []
    for row in observations:
        eyes = [{int(k): v for k, v in (row.get(e) or {}).items() if 0 <= int(k) < len(obj)} for e in EYES]
        if min(len(e) for e in eyes) < min_corners:
            continue
        common = sorted(set(eyes[0]) & set(eyes[1]))
        if len(common) < min_corners:
            continue
        frame = dict(meta={k: v for k, v in row.items() if k not in EYES}, common=common)
        for i, eye in enumerate(eyes):
            ids = sorted(eye)
            frame[f'ids{i}'] = np.asarray(ids, int)
            frame[f'px{i}'] = np.asarray([eye[k] for k in ids], float)
        frames.append(frame)
    return frames


def _spread(frames, obj):
    """Frames sorted so that a cap keeps a spread over time (evenly spaced subsample)."""
    if len(frames) <= MAX_FRAMES:
        return frames
    keep = np.linspace(0, len(frames) - 1, MAX_FRAMES).round().astype(int)
    return [frames[i] for i in keep]


# ---------------------------------------------------------------------------------------------- intrinsics

# Distortion during the card's intrinsic refinement (2026-11-30): 'factory_fixed' (default) keeps the device D and
# refines fx, fy, cx, cy only - a free k3 / k4 extrapolated by hundreds of px outside the board region of a partial
# capture (132946Z: 7.4 px epipolar on 009). 'k12' frees k1 / k2 only (backend option, not on the card); 'free' all four.
DISTORTION_MODES = ('factory_fixed', 'k12', 'free')
FACTORY_D_MAX_RADIUS_PX = 850.     # corners beyond this radius are not used with factory D (see calibrate)


def fisheye_intrinsics(frames, obj, eye, size, guess=None, distortion='free'):
    """(K, D, rms) of one eye from the board frames (cv2.fisheye.calibrate; guess = device K/D as the start).
    distortion: DISTORTION_MODES; 'factory_fixed' / 'k12' need the guess."""
    index = EYES.index(eye)
    objects = [obj[f[f'ids{index}']].reshape(-1, 1, 3).astype(np.float64) for f in frames]
    images = [f[f'px{index}'].reshape(-1, 1, 2).astype(np.float64) for f in frames]
    flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
    if guess is not None:
        K0, D0 = np.asarray(guess['K'], float).reshape(3, 3).copy(), np.asarray(guess['D'], float).reshape(4, 1).copy()
        flags |= cv2.fisheye.CALIB_USE_INTRINSIC_GUESS
    else:
        w, h = size
        K0, D0 = np.array([[w / 2.5, 0, w / 2], [0, w / 2.5, h / 2], [0, 0, 1.]]), np.zeros((4, 1))
        flags |= cv2.fisheye.CALIB_USE_INTRINSIC_GUESS
    if distortion not in DISTORTION_MODES:
        raise ValueError(f'distortion 只能是 {DISTORTION_MODES}')
    if distortion != 'free':
        if guess is None:
            raise ValueError('固定畸变需要设备自报的内参')
        if distortion == 'factory_fixed':
            # cv2.fisheye.calibrate with all of K1..K4 fixed returns D = 0 and fits K for an undistorted lens
            # (OpenCV 4.11, checked 2026-11-30), so the fixed-D refinement is our own least squares.
            return fixed_distortion_intrinsics(frames, obj, eye, K0, D0.ravel())
        flags |= cv2.fisheye.CALIB_FIX_K3 | cv2.fisheye.CALIB_FIX_K4
    criteria = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-10)
    rms, K, D, _, _ = cv2.fisheye.calibrate(objects, images, tuple(int(v) for v in size), K0, D0, flags=flags,
                                            criteria=criteria)
    if not (np.isfinite(K).all() and np.isfinite(D).all() and K[0, 0] > 0 and K[1, 1] > 0):
        raise ValueError(f'{eye} 内参求解失败')
    return K, D.ravel(), float(rms)


def fixed_distortion_intrinsics(frames, obj, eye, K, D):
    """(K, D, rms): fx, fy, cx, cy of one eye refined with D held at the given (factory) values; per-frame board
    poses free (Kannala-Brandt, kb_project), robust soft-L1 like joint_refine."""
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix
    index = EYES.index(eye)
    K = np.asarray(K, float).reshape(3, 3)
    D = np.asarray(D, float).ravel()[:4]
    views, poses = [], []
    for f in frames:
        o, px = obj[f[f'ids{index}']], np.asarray(f[f'px{index}'], float).reshape(-1, 2)
        try:
            pose = board_pose(o, px, K, D)
        except (ValueError, cv2.error):
            continue                     # an exposure whose single-eye PnP fails only drops out of this eye's fit
        views.append((o, px))
        poses.append(_vec(pose))
    if len(views) < MIN_FRAMES:
        raise ValueError(f'{eye} 可用于内参的帧只有 {len(views)} 个')
    x0 = np.r_[K[0, 0], K[1, 1], K[0, 2], K[1, 2], np.concatenate(poses)]
    sizes = [len(px) for _, px in views]

    def fun(x):
        Kx = np.array([[x[0], 0, x[2]], [0, x[1], x[3]], [0, 0, 1.]])
        out = []
        for i, (o, px) in enumerate(views):
            T = _rt(x[4 + 6 * i:7 + 6 * i], x[7 + 6 * i:10 + 6 * i])
            out.append((kb_project(o @ T[:3, :3].T + T[:3, 3], Kx, D) - px).ravel())
        return np.nan_to_num(np.concatenate(out), nan=1e3)

    rows = 2 * sum(sizes)
    sparsity = lil_matrix((rows, len(x0)), dtype=int)
    sparsity[:, :4] = 1
    start = 0
    for i, n in enumerate(sizes):
        sparsity[start:start + 2 * n, 4 + 6 * i:10 + 6 * i] = 1
        start += 2 * n
    fit = least_squares(fun, x0, jac_sparsity=sparsity, method='trf', loss='soft_l1', f_scale=1.0, x_scale='jac',
                        max_nfev=200)
    x = fit.x
    K_out = np.array([[x[0], 0, x[2]], [0, x[1], x[3]], [0, 0, 1.]])
    if not (np.isfinite(K_out).all() and K_out[0, 0] > 0 and K_out[1, 1] > 0):
        raise ValueError(f'{eye} 内参求解失败')
    return K_out, D.copy(), _rms(fun(x))


# ---------------------------------------------------------------------------------------------- extrinsics

def _rotation_mean(rotations):
    """Chordal L2 mean of rotation matrices."""
    u, _, vt = np.linalg.svd(np.sum(rotations, axis=0))
    R = u @ vt
    if np.linalg.det(R) < 0:
        u[:, -1] *= -1
        R = u @ vt
    return R


def rig_initialisation(frames, obj, cams):
    """Robust median of per-exposure T1 T0^-1 (each eye's own board PnP). Returns (T_cam1_from_cam0, poses0, kept)."""
    rigs, poses = [], []
    for f in frames:
        try:
            T0 = board_pose(obj[f['ids0']], f['px0'], cams['cam0']['K'], cams['cam0']['D'])
            T1 = board_pose(obj[f['ids1']], f['px1'], cams['cam1']['K'], cams['cam1']['D'])
        except (ValueError, cv2.error):
            rigs.append(None)
            poses.append(None)
            continue
        rigs.append(T1 @ np.linalg.inv(T0))
        poses.append(T0)
    valid = [r for r in rigs if r is not None]
    if len(valid) < 2:
        raise ValueError('两目同时看见标定板的有效帧太少')
    t = np.median([r[:3, 3] for r in valid], axis=0)
    R = _rotation_mean(np.asarray([r[:3, :3] for r in valid]))
    angles = [np.degrees(np.arccos(np.clip((np.trace(R.T @ r[:3, :3]) - 1) / 2, -1, 1))) for r in valid]
    offsets = [np.linalg.norm(r[:3, 3] - t) for r in valid]
    angle_cut = max(3 * float(np.median(angles)), .5)
    offset_cut = max(3 * float(np.median(offsets)), .003)
    inliers = [r for r, a, o in zip(valid, angles, offsets) if a <= angle_cut and o <= offset_cut] or valid
    init = np.eye(4)
    init[:3, :3] = _rotation_mean(np.asarray([r[:3, :3] for r in inliers]))
    init[:3, 3] = np.median([r[:3, 3] for r in inliers], axis=0)
    return init, poses, len(inliers)


def _residuals(frames, obj, cams, rig, poses):
    """Per frame (res0 (n0, 2), res1 (n1, 2)) of the joint model: board pose in cam0, cam1 = rig @ cam0."""
    out = []
    for f, T0 in zip(frames, poses):
        p0 = obj[f['ids0']] @ T0[:3, :3].T + T0[:3, 3]
        T1 = rig @ T0
        p1 = obj[f['ids1']] @ T1[:3, :3].T + T1[:3, 3]
        out.append((kb_project(p0, cams['cam0']['K'], cams['cam0']['D']) - f['px0'],
                    kb_project(p1, cams['cam1']['K'], cams['cam1']['D']) - f['px1']))
    return out


def joint_refine(frames, obj, cams, rig, poses):
    """Least squares over the rig and every cam0 board pose (intrinsics fixed), all corners of both eyes."""
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix
    n = len(frames)
    x0 = np.r_[_vec(rig), np.concatenate([_vec(T) for T in poses])]
    sizes = [2 * (len(f['ids0']) + len(f['ids1'])) for f in frames]

    def unpack(x):
        return _rt(x[:3], x[3:6]), [_rt(x[6 + 6 * i:9 + 6 * i], x[9 + 6 * i:12 + 6 * i]) for i in range(n)]

    def fun(x):
        rig_, poses_ = unpack(x)
        res = np.concatenate([np.r_[a.ravel(), b.ravel()] for a, b in _residuals(frames, obj, cams, rig_, poses_)])
        return np.nan_to_num(res, nan=1e3)

    sparsity = lil_matrix((sum(sizes), 6 + 6 * n), dtype=int)
    row = 0
    for i, size in enumerate(sizes):
        n0 = 2 * len(frames[i]['ids0'])
        sparsity[row + n0:row + size, :6] = 1          # cam1 residuals depend on the rig
        sparsity[row:row + size, 6 + 6 * i:12 + 6 * i] = 1
        row += size
    fit = least_squares(fun, x0, jac_sparsity=sparsity, method='trf', loss='soft_l1', f_scale=1.0, x_scale='jac',
                        max_nfev=200)
    return unpack(fit.x)


def opencv_stereo(frames, obj, cams, size):
    """cv2.fisheye.stereoCalibrate with fixed intrinsics on the common corners. Returns (rig, cam0 poses).
    OpenCV 4.11 needs the same corner count in every exposure: each exposure contributes an evenly spaced subset of
    its common corners of the smallest common count."""
    count = min(len(f['common']) for f in frames)
    objects, left, right = [], [], []
    for f in frames:
        pick = [f['common'][i] for i in np.linspace(0, len(f['common']) - 1, count).round().astype(int)]
        lookup = [dict(zip(f[f'ids{i}'].tolist(), f[f'px{i}'])) for i in (0, 1)]
        objects.append(obj[pick].reshape(-1, 1, 3).astype(np.float64))
        left.append(np.asarray([lookup[0][k] for k in pick], float).reshape(-1, 1, 2))
        right.append(np.asarray([lookup[1][k] for k in pick], float).reshape(-1, 1, 2))
    K0, D0 = np.asarray(cams['cam0']['K'], float), np.asarray(cams['cam0']['D'], float).reshape(4, 1)
    K1, D1 = np.asarray(cams['cam1']['K'], float), np.asarray(cams['cam1']['D'], float).reshape(4, 1)
    criteria = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-10)
    out = cv2.fisheye.stereoCalibrate(objects, left, right, K0, D0, K1, D1, tuple(int(v) for v in size),
                                      flags=cv2.fisheye.CALIB_FIX_INTRINSIC, criteria=criteria)
    R, T, rvecs, tvecs = out[5], out[6], out[7], out[8]
    rig = np.eye(4)
    rig[:3, :3], rig[:3, 3] = np.asarray(R, float), np.asarray(T, float).ravel()
    return rig, [_rt(r, t) for r, t in zip(rvecs, tvecs)]


# ---------------------------------------------------------------------------------------------- quality

def _common(f):
    lookup = [dict(zip(f[f'ids{i}'].tolist(), f[f'px{i}'])) for i in (0, 1)]
    return (np.asarray([lookup[0][k] for k in f['common']], float),
            np.asarray([lookup[1][k] for k in f['common']], float))


def coverage(frames, poses, sizes):
    """How well the capture spans the image, depth and tilt (shown on the card; guidance only, never a gate)."""
    out = dict(grid=f'{GRID[0]}x{GRID[1]}', imageCells={}, guidance=[])
    for i, eye in enumerate(EYES):
        w, h = sizes[eye]
        cells = set()
        for f in frames:
            for u, v in np.asarray(f[f'px{i}'], float).reshape(-1, 2):
                if 0 <= u < w and 0 <= v < h:
                    cells.add((int(u * GRID[0] / w), int(v * GRID[1] / h)))
        out['imageCells'][eye] = round(len(cells) / (GRID[0] * GRID[1]), 3)
    depth, tilt = [], []
    for p in poses:
        if p is None:
            continue
        T = np.asarray(p, float)
        if T.shape != (4, 4):
            continue
        depth.append(float(np.linalg.norm(T[:3, 3])))
        normal = T[:3, 2]
        tilt.append(float(np.degrees(np.arccos(min(1., abs(float(normal[2])) / max(np.linalg.norm(normal), 1e-12))))))
    if depth:
        out['depthM'] = dict(min=round(min(depth), 3), max=round(max(depth), 3))
    if tilt:
        out['tiltDeg'] = dict(median=round(float(np.median(tilt)), 1), max=round(max(tilt), 1))
    g = out['guidance']
    n = len(frames)
    if n < GUIDE_FRAMES[0]:
        g.append(f'只用了 {n} 帧，建议 {GUIDE_FRAMES[0]}–{GUIDE_FRAMES[1]} 帧')
    low = min(out['imageCells'].values()) if out['imageCells'] else 0
    if low < GUIDE_COVERAGE:
        g.append(f'画面覆盖 {round(100 * low)}%（{out["grid"]} 网格），请把标定板移到画面四角和边缘')
    if depth and (min(depth) > GUIDE_DEPTH_M[0] + .1 or max(depth) < GUIDE_DEPTH_M[1] - .2):
        g.append(f'板距 {min(depth):.2f}–{max(depth):.2f} m，建议覆盖 {GUIDE_DEPTH_M[0]}–{GUIDE_DEPTH_M[1]} m')
    if tilt and max(tilt) < GUIDE_TILT_DEG:
        g.append(f'最大倾斜只有 {max(tilt):.0f}°，请多角度倾斜标定板（±40°）')
    return out


def quality(frames, obj, cams, rig, poses, square_mm):
    from .stereo_quality import epipolar_rms
    from .hand_openxr_tracking import fit_rigid_transform
    mono = {e: [] for e in EYES}
    for f in frames:
        for i, eye in enumerate(EYES):
            try:
                T = board_pose(obj[f[f'ids{i}']], f[f'px{i}'], cams[eye]['K'], cams[eye]['D'])
            except (ValueError, cv2.error):
                continue
            p = obj[f[f'ids{i}']] @ T[:3, :3].T + T[:3, 3]
            mono[eye].append(kb_project(p, cams[eye]['K'], cams[eye]['D']) - f[f'px{i}'])
    joint = _residuals(frames, obj, cams, rig, poses)
    profile = dict(T_b_from_a=rig, eye_a=dict(K=cams['cam0']['K']), eye_b=dict(K=cams['cam1']['K']))
    a_all, b_all, scales = [], [], []
    P0 = np.c_[np.eye(3), np.zeros(3)]
    P1 = rig[:3]
    for f in frames:
        a, b = _common(f)
        na, nb = _normalized(a, cams['cam0']['K'], cams['cam0']['D']), _normalized(b, cams['cam1']['K'], cams['cam1']['D'])
        a_all.append(na @ np.asarray(cams['cam0']['K'])[:2, :2].T + np.asarray(cams['cam0']['K'])[:2, 2])
        b_all.append(nb @ np.asarray(cams['cam1']['K'])[:2, :2].T + np.asarray(cams['cam1']['K'])[:2, 2])
        X = cv2.triangulatePoints(P0, P1, na.T.astype(float), nb.T.astype(float))
        xyz = (X[:3] / X[3]).T
        if np.isfinite(xyz).all() and len(xyz) >= 4:
            scales.append(fit_rigid_transform(obj[f['common']], xyz, with_scale=True)[2] - 1)
    epipolar = epipolar_rms(np.concatenate(a_all), np.concatenate(b_all), profile)
    per_frame = [_rms(np.r_[r0, r1]) for r0, r1 in joint]
    r = lambda v: None if v is None else round(float(v), 4)
    return dict(
        monoReprojPx={e: r(_rms(np.concatenate(mono[e]))) if mono[e] else None for e in EYES},
        jointReprojPx=r(_rms(np.concatenate([np.r_[r0, r1] for r0, r1 in joint]))),
        jointPerEyePx={'cam0': r(_rms(np.concatenate([r0 for r0, _ in joint]))),
                       'cam1': r(_rms(np.concatenate([r1 for _, r1 in joint])))},
        epipolarPx=r(epipolar),
        squareRelError=r(float(np.median(scales))) if scales else None,
        squareRelErrorP90Abs=r(float(np.percentile(np.abs(scales), 90))) if scales else None,
        triangulatedSquareMm=r(square_mm * (1 + float(np.median(scales)))) if scales else None,
        frames=len(frames),
        frameJointPx=dict(median=r(np.median(per_frame)), max=r(np.max(per_frame))),
        corners=dict(cam0=int(sum(len(f['ids0']) for f in frames)), cam1=int(sum(len(f['ids1']) for f in frames)),
                     common=int(sum(len(f['common']) for f in frames))))


# ---------------------------------------------------------------------------------------------- calibration

def _device_cams(device, sizes):
    """Device-reported intrinsics {cam0/cam1: {K 3x3, D 4}} scaled to the observed image sizes."""
    out = {}
    for eye in EYES:
        d = device[eye]
        K = np.asarray(d['K'], float).reshape(3, 3)
        w, h = d.get('width') or sizes[eye][0], d.get('height') or sizes[eye][1]
        W, H = sizes[eye]
        if abs(W / w - H / h) > .002:
            raise ValueError('图像分辨率与设备内参的宽高比不一致')
        out[eye] = dict(K=np.diag([W / w, H / h, 1.]) @ K, D=np.asarray(d['D'], float).ravel()[:4])
    return out


def device_intrinsics(calibration):
    """{cam0/cam1: {K, D, width, height}} from a recording / live calibration record ('reported' by frame_id)."""
    reported = calibration.get('reported') or calibration
    out = {}
    for eye in EYES:
        rows = [c for c in reported.values() if isinstance(c, dict) and c.get('frame_id') == eye]
        if len(rows) != 1 or len(rows[0].get('K') or []) != 9 or len(rows[0].get('D') or []) != 4:
            raise ValueError(f'设备没有 {eye} 的 Kannala-Brandt 内参')
        out[eye] = dict(K=list(rows[0]['K']), D=list(rows[0]['D']), width=rows[0].get('width'),
                        height=rows[0].get('height'))
    return out


def calibrate(observations, *, square_mm, image_size, serial, source, source_detail='', device=None,
              keep_device_intrinsics=False, min_frames=MIN_FRAMES, now=None, distortion='factory_fixed'):
    """Profile body (head_stereo_profiles.validate) from board observations.

    observations: [{'cam0': {id: [u, v]}, 'cam1': {id: [u, v]}, ...meta}] in native pixels of each eye.
    image_size: (w, h) or {'cam0': (w, h), 'cam1': (w, h)}. device: device-reported intrinsics (device_intrinsics);
    required when keep_device_intrinsics, else the initial guess of the refinement."""
    from . import head_stereo_profiles as hs
    started = time.perf_counter()
    sizes = image_size if isinstance(image_size, dict) else {e: tuple(image_size) for e in EYES}
    sizes = {e: (int(sizes[e][0]), int(sizes[e][1])) for e in EYES}
    obj = object_points(square_mm)
    detected = len(observations)
    edge_dropped = 0
    if device is not None and (keep_device_intrinsics or distortion == 'factory_fixed'):
        # The factory Kannala-Brandt model folds back near the image edge (its radius peaks at ~911 / 943 px): corners
        # farther than FACTORY_D_MAX_RADIUS_PX from the principal point cannot be represented with factory D and pulled
        # fx / cx by ~20 / ~50 px on capture 20261130T140146Z. They are left out of a factory-D solve (2026-11-30).
        centres = {e: (float(device[e]['K'][2]), float(device[e]['K'][5])) for e in EYES}
        trimmed = []
        for row in observations:
            row = dict(row)
            for e in EYES:
                cx, cy = centres[e]
                kept = {i: uv for i, uv in (row.get(e) or {}).items()
                        if (uv[0] - cx) ** 2 + (uv[1] - cy) ** 2 <= FACTORY_D_MAX_RADIUS_PX ** 2}
                edge_dropped += len(row.get(e) or {}) - len(kept)
                row[e] = kept
            trimmed.append(row)
        observations = trimmed
    frames = _spread(usable_frames(observations, square_mm), obj)
    if len(frames) < min_frames:
        raise ValueError(f'两目同时看见标定板的帧只有 {len(frames)} 个，至少需要 {min_frames} 个；请移动标定板覆盖不同位置和角度')
    if keep_device_intrinsics and device is None:
        raise ValueError('保留设备内参时需要设备自报的内参')
    guess = _device_cams(device, sizes) if device is not None else None
    cams, intrinsics = {}, {}
    for eye in EYES:
        if keep_device_intrinsics:
            cams[eye] = guess[eye]
            intrinsics[eye] = dict(source='device_reported')
            continue
        mode = distortion if guess else 'free'
        K, D, rms = fisheye_intrinsics(frames, obj, eye, sizes[eye], guess[eye] if guess else None, distortion=mode)
        cams[eye] = dict(K=K, D=D)
        intrinsics[eye] = dict(source='refined_charuco', calibrateRmsPx=round(rms, 4), distortion=mode)
    rig0, poses, inliers = rig_initialisation(frames, obj, cams)
    keep = [i for i, p in enumerate(poses) if p is not None]
    frames, poses = [frames[i] for i in keep], [poses[i] for i in keep]
    initial_baseline_mm = round(1000 * float(np.linalg.norm(rig0[:3, 3])), 3)
    rejected = 0
    for attempt in range(2):
        candidates = {}
        rig, fitted = joint_refine(frames, obj, cams, rig0, poses)
        candidates['joint_least_squares'] = (rig, fitted)
        try:
            candidates['opencv_fisheye_stereoCalibrate'] = opencv_stereo(frames, obj, cams, sizes['cam0'])
            opencv_status = 'ok'
        except (cv2.error, ValueError, IndexError) as error:
            # OpenCV 4.11 refuses exposures with different corner counts here (rvecs/tvecs output size).
            opencv_status = 'failed: ' + str(error).strip().splitlines()[-1][:160]
        scored = {}
        for name, (r, p) in candidates.items():
            res = _residuals(frames, obj, cams, r, p)
            scored[name] = (_rms(np.concatenate([np.r_[a, b] for a, b in res])), res)
        method = min((name for name in scored if np.isfinite(scored[name][0])), key=lambda name: scored[name][0])
        rig, poses_fit = candidates[method]
        per_frame = np.asarray([_rms(np.r_[a, b]) for a, b in scored[method][1]])
        cut = max(OUTLIER_FACTOR * float(np.median(per_frame)), OUTLIER_FLOOR_PX)
        bad = per_frame > cut
        if attempt or not bad.any() or len(frames) - bad.sum() < min_frames:
            break
        rejected += int(bad.sum())
        frames = [f for f, b in zip(frames, bad) if not b]
        poses = [p for p, b in zip(poses_fit, bad) if not b]
        rig0 = rig
    report = quality(frames, obj, cams, rig, poses_fit, float(square_mm))
    report['coverage'] = coverage(frames, poses_fit, sizes)
    report['edgeCornersDropped'] = edge_dropped
    report['distortion'] = 'device_kept' if keep_device_intrinsics else (distortion if guess else 'free')
    report.update(framesDetected=detected, framesRejected=rejected, rigInitInliers=inliers,
                  initialBaselineMm=initial_baseline_mm, extrinsicsMethod=method, opencvStereoCalibrate=opencv_status,
                  seconds=round(time.perf_counter() - started, 2))
    body = dict(
        serial=str(serial), source=source, sourceDetail=str(source_detail), method=METHOD,
        board=board_spec(square_mm),
        cameras={e: dict(model='kannala_brandt', width=sizes[e][0], height=sizes[e][1],
                         K=[float(v) for v in np.asarray(cams[e]['K'], float).ravel()],
                         D=[float(v) for v in np.asarray(cams[e]['D'], float).ravel()], **intrinsics[e]) for e in EYES},
        T_cam1_from_cam0=dict(rotation=[[float(v) for v in row] for row in rig[:3, :3]],
                              translationM=[float(v) for v in rig[:3, 3]],
                              convention='p_cam1 = rotation @ p_cam0 + translationM'),
        quality=report,
        note='intrinsics ' + ('kept as device-reported' if keep_device_intrinsics else
                              'refined on the board (cv2.fisheye.calibrate, device values as the start)')
             + f'; extrinsics {method} with fixed intrinsics, initialised by the median of per-exposure board PnP.')
    return hs.validate(body)


def write_capture(folder, observations, *, size, square_mm, serial, device, keep_device_intrinsics, source_detail):
    """corners.json of one capture (2026-11-30, for offline review in tmp): per exposure both eyes' ChArUco corners
    {id: [u, v]} (native pixels), device time and eye time difference, image sizes, square length and the initial
    intrinsics. No images."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    doc = dict(schema='ego-01-head-stereo-capture-corners-v1', serial=serial, squareMm=float(square_mm),
               imageSize={e: list(map(int, size[e])) for e in EYES}, board=board_spec(square_mm),
               initialIntrinsics=dict(source='device_reported', keptFixed=bool(keep_device_intrinsics),
                                      values=device),
               sourceDetail=source_detail, frames=observations)
    (folder / 'corners.json').write_text(json.dumps(doc, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    return folder


def calibrate_images(pairs, *, square_mm, serial, source, source_detail='', device=None,
                     keep_device_intrinsics=False, min_frames=MIN_FRAMES, capture_dir=None):
    """pairs: iterable of (cam0 image, cam1 image, meta dict) native exposures -> calibrate(). capture_dir: also write
    the detected corners there (write_capture) and the result / error as result.json."""
    detector = make_detector(square_mm)
    observations, size = [], None
    for left, right, meta in pairs:
        if left is None or right is None:
            continue
        size = size or {'cam0': left.shape[1::-1], 'cam1': right.shape[1::-1]}
        observations.append(dict(meta or {}, cam0=detect(left, square_mm, detector),
                                 cam1=detect(right, square_mm, detector)))
    if size is None:
        raise ValueError('没有可用的双目图像')
    if capture_dir is None:
        return calibrate(observations, square_mm=square_mm, image_size=size, serial=serial, source=source,
                         source_detail=source_detail, device=device, keep_device_intrinsics=keep_device_intrinsics,
                         min_frames=min_frames)
    folder = write_capture(capture_dir, observations, size=size, square_mm=square_mm, serial=serial, device=device,
                           keep_device_intrinsics=keep_device_intrinsics, source_detail=source_detail)
    try:
        body = calibrate(observations, square_mm=square_mm, image_size=size, serial=serial, source=source,
                         source_detail=source_detail, device=device, keep_device_intrinsics=keep_device_intrinsics,
                         min_frames=min_frames)
    except (ValueError, cv2.error) as error:
        (folder / 'result.json').write_text(json.dumps(dict(status='failed', error=str(error)), ensure_ascii=False),
                                            encoding='utf-8')
        raise
    (folder / 'result.json').write_text(json.dumps(dict(status='computed', distortion=(body.get('quality') or {}).get('distortion'),
                                                        summary=summary(body), profileBody=body),
                                                   ensure_ascii=False, allow_nan=False), encoding='utf-8')
    return body


# ---------------------------------------------------------------------------------------------- sources

def from_session(session, *, window=None, square_mm=None, max_frames=MAX_FRAMES, keep_device_intrinsics=False,
                 frames=None):
    """Offline: board exposures of a recording (+ optional (start_s, end_s) window), read only.
    Source 'derived_from_recordings'; the serial comes from calibration.json camera_identity.serial."""
    from .stereo_quality import declared_square_mm, sample_pairs
    session = Path(session)
    calibration = json.loads((session / 'calibration.json').read_text(encoding='utf-8-sig'))
    serial = (calibration.get('camera_identity') or {}).get('serial')
    if not serial:
        raise ValueError('录制的 calibration.json 没有头戴序列号')
    square_mm = square_mm or declared_square_mm(session)
    if not square_mm:
        raise ValueError('录制没有声明标定板格长，请填写格长')
    if frames is None:
        from .hevc_frames import decode_pairs
        pairs, packets, _ = sample_pairs(session, window, max_frames)
        if not pairs:
            raise ValueError('录制没有可解码的双目曝光')
        frames = decode_pairs(session, pairs, packets, native=True)
    detail = f'recording {session.name}' + (f' window {window[0]:.2f}-{window[1]:.2f} s' if window else '')
    return calibrate_images(((left, right, dict(deviceNs=str(pair['device_ns']), time_s=round(float(pair['t_s']), 4)))
                             for pair, left, right in frames),
                            square_mm=float(square_mm), serial=serial, source='derived_from_recordings',
                            source_detail=detail, device=device_intrinsics(calibration),
                            keep_device_intrinsics=keep_device_intrinsics)


def collect_live(devices, seconds, *, interval_s=.25, clock=time.monotonic, sleep=time.sleep, progress=None, stop=None,
                 max_pairs=MAX_FRAMES):
    """Live: synchronized native exposures of the head stereo for `seconds` (one pair per interval, <= 5 ms apart).
    Returns (pairs [(gray0, gray1, meta)], calibration snapshot {reported, reported_transforms, camera_identity}).
    progress(gray0, gray1, meta, remaining_s): called for each new pair; returning False drops that pair (no new
    coverage). stop(): ends the capture early (coverage goals met / the user ended it); `seconds` is then the safety
    limit. max_pairs: kept pairs at most."""
    from copy import deepcopy
    from .ego_head_world import select_pair
    pairs, seen = [], set()
    end = clock() + float(seconds)
    calibration = None
    while clock() < end and len(pairs) < max_pairs and not (stop and stop()):
        with devices.lock:
            if getattr(devices, 'session', None):
                raise ValueError('录制进行中，不能采集双目标定')
            generation = devices.serial_generation['camera']
            histories = [list(rows) for rows in devices.world_camera_history]
            if calibration is None:
                calibration = dict(reported=deepcopy(devices.calibration), reported_transforms=deepcopy(devices.transforms),
                                   camera_identity=deepcopy(devices.identity))
        try:
            a, b = select_pair(histories, generation, time.monotonic_ns())
        except ValueError:
            sleep(interval_s)
            continue
        token = (generation, a['device_ns'], b['device_ns'])
        if token not in seen:
            seen.add(token)
            gray = [cv2.cvtColor(p['rgb'], cv2.COLOR_RGB2GRAY) if p['rgb'].ndim == 3 else p['rgb'].copy() for p in (a, b)]
            pairs.append((gray[0], gray[1], dict(deviceNs=str(a['device_ns']), pairDeltaMs=abs(a['device_ns'] - b['device_ns']) / 1e6)))
            if progress is not None and progress(gray[0], gray[1], pairs[-1][2], max(0., end - clock())) is False:
                pairs.pop()
        sleep(interval_s)
    if calibration is None:
        raise ValueError('等待头戴双目连接')
    return pairs, calibration


def from_live(devices, *, seconds=8., square_mm, keep_device_intrinsics=False, collect=collect_live, capture_root=None,
              now=None):
    """Live board capture of the connected headset -> profile body (source 'station_calibration'). capture_root: the
    corners and result of this capture are kept in <capture_root>/<UTC time>-<serial>/ (write_capture; path in
    from_live.last_capture_dir)."""
    pairs, calibration = collect(devices, seconds)
    serial = (calibration.get('camera_identity') or {}).get('serial')
    if not serial:
        raise ValueError('头戴没有报告序列号')
    if not pairs:
        raise ValueError('没有采到两目配对的图像，请确认头戴双目两路画面都在')
    folder = None
    if capture_root is not None:
        stamp = (now or datetime.now(timezone.utc)).strftime('%Y%m%dT%H%M%SZ')
        folder = Path(capture_root) / f'{stamp}-{serial}'
    from_live.last_capture_dir = folder
    return calibrate_images(pairs, square_mm=float(square_mm), serial=serial, source='station_calibration',
                            source_detail=f'live board capture {float(seconds):.0f} s, {len(pairs)} stereo exposures',
                            device=device_intrinsics(calibration), keep_device_intrinsics=keep_device_intrinsics,
                            capture_dir=folder)


def summary(body):
    """The numbers the capture page shows for a computed or stored profile."""
    if not body:
        return None
    q = body.get('quality') or {}
    t = (body.get('T_cam1_from_cam0') or {}).get('translationM')
    return dict(serial=body.get('serial'), version=body.get('version'), createdAt=body.get('createdAt'),
                sha256=body.get('sha256'), source=body.get('source'), sourceDetail=body.get('sourceDetail'),
                baselineMm=body.get('baselineMm'), translationM=t,
                intrinsics={e: ((body.get('cameras') or {}).get(e) or {}).get('source') for e in EYES},
                monoReprojPx=q.get('monoReprojPx'), jointReprojPx=q.get('jointReprojPx'), epipolarPx=q.get('epipolarPx'),
                squareRelError=q.get('squareRelError'), frames=q.get('frames'), framesDetected=q.get('framesDetected'),
                squareMm=(body.get('board') or {}).get('squareMm'), coverage=q.get('coverage'), distortion=q.get('distortion'),
                holdout=q.get('holdout'))
