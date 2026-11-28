"""Fixed EXO stereo geometry. All metric values come from a measured calibration.

Eye A/B identify packed image regions, not unverified physical left/right labels.
The observed DECXIN stream has a 160-column prefix and two 1920x1200 images.
"""
from copy import deepcopy
import json

import cv2
import numpy as np
from scipy.optimize import least_squares

from . import exo_calibration
from .hand_openxr_tracking import fit_rigid_transform

SCHEMA = 'ego-exo-stereo-v1'
DEFAULT_LAYOUT = dict(frame_size=[4000, 1200], eye_a_roi=[160, 0, 1920, 1200],
                      eye_b_roi=[2080, 0, 1920, 1200])


def validate_layout(value):
    if not isinstance(value, dict) or set(value) != set(DEFAULT_LAYOUT):
        raise ValueError('双目分幅需声明 frame_size、eye_a_roi、eye_b_roi')
    size = value['frame_size']
    if not isinstance(size, list) or len(size) != 2 or any(type(x) is not int or x < 1 for x in size):
        raise ValueError('合帧分辨率须为正整数 [width, height]')
    rects = []
    for key in ('eye_a_roi', 'eye_b_roi'):
        roi = value[key]
        if not isinstance(roi, list) or len(roi) != 4 or any(type(x) is not int for x in roi):
            raise ValueError('分目区域须为整数 [x, y, width, height]')
        x, y, w, h = roi
        if min(x, y) < 0 or min(w, h) < 32 or x+w > size[0] or y+h > size[1]:
            raise ValueError('分目区域超出合帧范围')
        rects.append(roi)
    a, b = rects
    if a[2:] != b[2:]:
        raise ValueError('当前双目标定要求两目分辨率一致')
    if min(a[0]+a[2], b[0]+b[2]) > max(a[0], b[0]) and min(a[1]+a[3], b[1]+b[3]) > max(a[1], b[1]):
        raise ValueError('双目区域不得重叠')
    return deepcopy(value)


def split_frame(gray, layout):
    layout = validate_layout(layout)
    if list(gray.shape[::-1]) != layout['frame_size']:
        raise ValueError('EXO 合帧分辨率改变，请重新确认双目分幅和标定')
    return tuple(np.ascontiguousarray(gray[y:y+h, x:x+w])
                 for x, y, w, h in (layout['eye_a_roi'], layout['eye_b_roi']))


def validate_profile(value):
    from .world_space import rigid
    if not isinstance(value, dict) or value.get('schema') != SCHEMA:
        raise ValueError('需要 EXO 双目标定档案，单目内参或头戴参数不能代替')
    out = deepcopy(value)
    out['layout'] = validate_layout(out.get('layout'))
    if not isinstance(out.get('source_id'), str) or not out['source_id']:
        raise ValueError('双目档案需绑定 EXO 设备 source_id')
    for eye in ('eye_a', 'eye_b'):
        exo_calibration.load_intrinsics(out.get(eye, {}), out['layout'][eye+'_roi'][2:])
    T = np.asarray(out.get('T_b_from_a'), dtype=float)
    if T.shape != (4, 4) or not np.allclose(T[3], [0, 0, 0, 1]):
        raise ValueError('需提供米制 T_b_from_a（将 A 目点变换到 B 目）')
    out['T_b_from_a'] = rigid(T[:3, :3], T[:3, 3]).tolist()
    if not .001 < np.linalg.norm(T[:3, 3]) < 2:
        raise ValueError('双目基线不合法，请确认米制单位及外参方向')
    return out


def read_profile(path):
    if path.stat().st_size > 128*1024:
        raise ValueError('双目标定档案须小于 128 KiB')
    return validate_profile(json.loads(path.read_text(encoding='utf-8-sig')))


def observe(gray, square_mm, dictionary, intrinsics=None, detect_board=True, detect_tags=True):
    corners, ids = None, None
    if detect_board:
        board = exo_calibration._board(square_mm)
        charuco = cv2.aruco.CharucoParameters()
        charuco.tryRefineMarkers = True
        if intrinsics and intrinsics['model'] == 'pinhole':
            charuco.cameraMatrix = np.asarray(intrinsics['K'], dtype=float)
            charuco.distCoeffs = np.asarray(intrinsics['D'], dtype=float)
        board_parameters = cv2.aruco.DetectorParameters()
        board_parameters.minMarkerPerimeterRate = .01
        corners, ids, _, _ = cv2.aruco.CharucoDetector(board, charuco, board_parameters).detectBoard(gray)
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    tag_corners, tag_ids = [], None
    if detect_tags:
        tag_corners, tag_ids, _ = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(dictionary), parameters).detectMarkers(gray)
    return dict(board_checked=detect_board,
                board={} if ids is None else {int(i): p.tolist() for i, p in zip(ids.ravel(), corners.reshape(-1, 2))},
                tags={} if tag_ids is None else {int(i): p.reshape(4, 2).tolist() for i, p in zip(tag_ids.ravel(), tag_corners)})


class TagRegion:
    """Decode tags in a padded native-resolution region; never propagate old corners."""
    def __init__(self, dictionary, allowed_ids):
        self.allowed = set(allowed_ids)
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(dictionary), parameters)
        self.bounds = None

    def observe(self, gray):
        h, w = gray.shape
        bounds = self.bounds or (0, 0, w, h)
        mode = 'roi' if self.bounds else 'full'
        def detect(box):
            x, y, right, bottom = box
            corners, ids, _ = self.detector.detectMarkers(np.ascontiguousarray(gray[y:bottom, x:right]))
            return {} if ids is None else {int(i): (p.reshape(4, 2)+[x, y]).tolist()
                for i, p in zip(ids.ravel(), corners) if int(i) in self.allowed}
        tags = detect(bounds)
        if not tags and self.bounds:
            tags = detect((0, 0, w, h))
            mode = 'reacquire'
        if tags:
            points = np.concatenate(list(tags.values()))
            low, high = points.min(axis=0), points.max(axis=0)
            # Room for movement and newly exposed faces, retaining every pixel.
            pad = max(80., float(np.max(high-low))*.8)
            self.bounds = (max(0, int(low[0]-pad)), max(0, int(low[1]-pad)),
                           min(w, int(high[0]+pad+1)), min(h, int(high[1]+pad+1)))
        else:
            self.bounds = None
        return dict(board={}, board_checked=False, tags=tags, search_mode=mode,
                    search_roi=list(bounds))


def project(points, intrinsics):
    K, D, model = exo_calibration.load_intrinsics(intrinsics, intrinsics['image_size'])
    func = cv2.fisheye.projectPoints if model == 'fisheye' else cv2.projectPoints
    return func(np.asarray(points, dtype=float).reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)


def triangulate_points(a, b, lenses, T):
    normalized = []
    for points, (K, D, model) in zip((a, b), lenses):
        func = cv2.fisheye.undistortPoints if model == 'fisheye' else cv2.undistortPoints
        normalized.append(func(np.asarray(points, dtype=float).reshape(-1, 1, 2), K, D).reshape(-1, 2))
    homogeneous = cv2.triangulatePoints(np.eye(3, 4), T[:3], normalized[0].T, normalized[1].T).T
    if np.any(np.abs(homogeneous[:, 3]) < 1e-10):
        raise ValueError('双目视差不足，三角化退化')
    xyz = homogeneous[:, :3]/homogeneous[:, 3:]
    other = xyz @ T[:3, :3].T + T[:3, 3]
    if not np.isfinite(xyz).all() or min(xyz[:, 2].min(), other[:, 2].min()) <= 0:
        raise ValueError('双目点落在镜头后方，请检查外参方向及分幅')
    return xyz


def triangulate(a, b, profile):
    lenses = [exo_calibration.load_intrinsics(profile[eye], profile[eye]['image_size'])
              for eye in ('eye_a', 'eye_b')]
    T = np.asarray(profile['T_b_from_a'])
    xyz = triangulate_points(a, b, lenses, T)
    other = xyz @ T[:3, :3].T + T[:3, 3]
    error = np.concatenate([np.linalg.norm(project(xyz, profile['eye_a'])-a, axis=1),
                            np.linalg.norm(project(other, profile['eye_b'])-b, axis=1)])
    return xyz, float(np.sqrt(np.mean(error**2)))


def triangulation_noise_rms(a, b, profile, points, pixel_sigma=.5):
    """Propagate an explicit subpixel corner-noise assumption into metric depth.

    Finite differences account for the calibrated lens models and baseline,
    including non-horizontal pairs. This is a noise model, not measured accuracy.
    """
    lenses = [exo_calibration.load_intrinsics(profile[eye], profile[eye]['image_size'])
              for eye in ('eye_a', 'eye_b')]
    batches = []
    step = .25
    for eye in range(2):
        for axis in range(2):
            perturbed = [np.array(a, copy=True), np.array(b, copy=True)]
            perturbed[eye][:, axis] += step
            batches.append(perturbed)
    shifted = triangulate_points(np.concatenate([p[0] for p in batches]),
                                 np.concatenate([p[1] for p in batches]), lenses,
                                 np.asarray(profile['T_b_from_a'])).reshape(4, len(points), 3)
    variance = np.sum(((shifted-points)*(pixel_sigma/step))**2, axis=(0, 2))
    return float(np.sqrt(np.mean(variance)))


def stereo_pose(objects, a, b, profile, max_px=3., max_metric_m=.008, adaptive_metric=False):
    from .world_space import rigid
    objects = np.asarray(objects, dtype=float).reshape(-1, 3)
    a, b = np.asarray(a, dtype=float).reshape(-1, 2), np.asarray(b, dtype=float).reshape(-1, 2)
    if len(objects) < 4 or len(objects) != len(a) or len(a) != len(b) or np.linalg.matrix_rank(objects-objects.mean(axis=0)) < 2:
        raise ValueError('双目共同对应点不足或共线')
    points, epipolar_rms = triangulate(a, b, profile)
    if epipolar_rms > max_px:
        raise ValueError('双目对应点重投影误差过大')
    R, t, _ = fit_rigid_transform(objects, points, with_scale=False)
    rigid_rms = float(np.sqrt(np.mean(np.sum((objects@R.T+t-points)**2, axis=1))))
    noise_rms = triangulation_noise_rms(a, b, profile, points) if adaptive_metric else 0.
    metric_limit = max(max_metric_m, min(.030, 2*noise_rms))
    if rigid_rms > metric_limit:
        raise ValueError(f'三角化点与已知刚体几何不一致：{rigid_rms*1000:.1f} mm')
    T = np.asarray(profile['T_b_from_a'])
    # Validate once, outside the optimizer's many residual evaluations.
    lenses = [exo_calibration.load_intrinsics(profile[eye], profile[eye]['image_size'])
              for eye in ('eye_a', 'eye_b')]
    def fast_project(points, lens):
        K, D, model = lens
        func = cv2.fisheye.projectPoints if model == 'fisheye' else cv2.projectPoints
        return func(points.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
    # Stereo depth noise is anisotropic. A 3-D-only SVD fit overweights noisy
    # depth and can tilt a distant planar board; refine all six DOF against
    # BOTH original images, retaining the triangulated metric initialization.
    cache = {}
    def evaluate(parameters):
        if 'x' in cache and np.array_equal(cache['x'], parameters):
            return cache['residual'], cache['jacobian']
        rotation, derivative = cv2.Rodrigues(parameters[:3])
        predicted = objects @ rotation.T + parameters[3:]
        dp = np.empty((len(objects), 3, 6))
        for j in range(3):
            dp[:, :, j] = objects @ derivative[j].reshape(3, 3).T
        dp[:, :, 3:] = np.eye(3)
        residuals, jacobians = [], []
        for i, (xyz, observed, lens) in enumerate(zip(
                (predicted, predicted@T[:3, :3].T+T[:3, 3]), (a, b), lenses)):
            K, D, model = lens
            func = cv2.fisheye.projectPoints if model == 'fisheye' else cv2.projectPoints
            uv, jac = func(xyz.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D)
            xyz_jac = jac[:, 11:14] if model == 'fisheye' else jac[:, 3:6]
            local_dp = dp if i == 0 else np.einsum('ij,njk->nik', T[:3, :3], dp)
            jacobians.append(np.einsum('nij,njk->nik', xyz_jac.reshape(-1, 2, 3), local_dp).reshape(-1, 6))
            residuals.append((uv.reshape(-1, 2)-observed).ravel())
        cache.update(x=parameters.copy(), residual=np.concatenate(residuals), jacobian=np.concatenate(jacobians))
        return cache['residual'], cache['jacobian']
    def residual(parameters):
        return evaluate(parameters)[0].copy()
    def jacobian(parameters):
        # scipy's robust loss scales its Jacobian in-place.
        return evaluate(parameters)[1].copy()
    seed = np.concatenate([cv2.Rodrigues(R)[0].ravel(), t])
    optimized = least_squares(residual, seed, jac=jacobian, loss='soft_l1', f_scale=1., x_scale='jac', max_nfev=35)
    if not optimized.success or not np.isfinite(optimized.x).all():
        raise ValueError('双目联合位姿优化未收敛')
    R, t = cv2.Rodrigues(optimized.x[:3])[0], optimized.x[3:]
    fitted = objects @ R.T + t
    other = fitted @ T[:3, :3].T+T[:3, 3]
    if min(fitted[:, 2].min(), other[:, 2].min()) <= 0:
        raise ValueError('优化后的位姿不在两目镜头前方')
    metric_rms = float(np.sqrt(np.mean(np.sum((fitted-points)**2, axis=1))))
    residual = np.concatenate([np.linalg.norm(project(fitted, profile['eye_a'])-a, axis=1),
                               np.linalg.norm(project(fitted @ T[:3, :3].T+T[:3, 3], profile['eye_b'])-b, axis=1)])
    rms = float(np.sqrt(np.mean(residual**2)))
    if rms > max_px:
        raise ValueError(f'双目联合重投影误差过大：{rms:.2f} px')
    return rigid(R, t), dict(reprojection_rms_px=rms, rigid_fit_rms_mm=rigid_rms*1000,
                            rigid_fit_limit_mm=metric_limit*1000,
                            triangulation_noise_model_rms_mm=noise_rms*1000 if adaptive_metric else None,
                            assumed_corner_noise_px=.5 if adaptive_metric else None,
                            optimized_to_triangulated_rms_mm=metric_rms*1000,
                            triangulation_rms_px=epipolar_rms, points=len(objects), method='stereo_joint_reprojection')


def board_points(observations, square_mm):
    common = sorted(set(observations[0]['board']) & set(observations[1]['board']))
    if len(common) < 8:
        raise ValueError('两目共同桌面角点不足 8 个，请让整块桌面板清晰入镜')
    board = exo_calibration._board(square_mm)
    obj = board.getChessboardCorners()[common]
    return obj, *[np.asarray([eye['board'][i] for i in common]) for eye in observations]


def marker_points(observations, rows):
    from .fiducial_registration import marker_object_points
    from .hand_openxr_tracking import quaternion_xyzw_to_matrix
    common = sorted(set(observations[0]['tags']) & set(observations[1]['tags']) & {r['idx'] for r in rows})
    if not common:
        raise ValueError('两目尚未共同看到同一个已配置的手背标签')
    by_id = {r['idx']: r for r in rows}
    obj = []
    for i in common:
        row = by_id[i]
        obj.extend(marker_object_points(row['side_m']) @ quaternion_xyzw_to_matrix(row['quaternion_xyzw']).T + row['position_m'])
    pixels = [np.concatenate([eye['tags'][i] for i in common]) for eye in observations]
    return np.asarray(obj), *pixels, common


def calibrate(samples, layout, source_id, square_mm):
    """Separate lens fits, fixed-intrinsic stereo fit, then independent held-out views."""
    if len(samples) < 16:
        raise ValueError('至少需要 16 组不同位置、倾角的有效双目板样本；建议采集 25–35 组')
    train = [s for i, s in enumerate(samples) if i % 4 != 3]
    held = [s for i, s in enumerate(samples) if i % 4 == 3]
    size = tuple(layout['eye_a_roi'][2:])
    fitted = []
    for eye in ('a', 'b'):
        obj = [np.float32(s['obj']) for s in train]
        img = [np.float32(s[eye]) for s in train]
        rms, K, D, rotations, _ = cv2.calibrateCamera(obj, img, size, None, None)
        normals = np.array([cv2.Rodrigues(r)[0][:, 2] for r in rotations])
        centers = np.array([p.mean(axis=0) for p in img])/size
        if np.max(np.ptp(normals[:, :2], axis=0)) < .18 or np.max(np.ptp(centers, axis=0)) < .15:
            raise ValueError('样本缺少板的倾斜或画面位置变化，请移动、倾斜标定板后补采')
        if not np.isfinite(rms) or rms > 3:
            raise ValueError('单目拟合误差过大，请检查板图案、分幅、清晰度及镜头模型')
        fitted.append(dict(model='pinhole', image_size=list(size), K=K.tolist(), D=D.ravel().tolist(), fit_rms_px=float(rms)))
    A, B = fitted
    rms, _, _, _, _, R, t, _, _ = cv2.stereoCalibrate(
        [np.float32(s['obj']) for s in train], [np.float32(s['a']) for s in train], [np.float32(s['b']) for s in train],
        np.asarray(A['K']), np.asarray(A['D']), np.asarray(B['K']), np.asarray(B['D']), size, flags=cv2.CALIB_FIX_INTRINSIC,
        criteria=(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_COUNT, 100, 1e-7))
    from .world_space import rigid
    profile = validate_profile(dict(schema=SCHEMA, source_id=source_id, layout=layout, eye_a=A, eye_b=B,
                                    T_b_from_a=rigid(R, t.ravel()).tolist()))
    qualities = [stereo_pose(s['obj'], s['a'], s['b'], profile)[1] for s in held]
    profile['quality'] = dict(fit_rms_px=float(rms), samples=len(samples), held_out_samples=len(held),
                              held_out_max_rms_px=max(q['reprojection_rms_px'] for q in qualities),
                              held_out_max_rigid_rms_mm=max(q['rigid_fit_rms_mm'] for q in qualities),
                              square_mm=square_mm, baseline_m=float(np.linalg.norm(t)),
                              source='measured_charuco_views', exposure_sync='not_independently_verified')
    if not np.isfinite(rms) or rms > 3:
        raise ValueError('双目拟合误差过大，标定未保存')
    return profile
