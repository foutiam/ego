"""Moving EGO stereo rig in the shared table frame, independent of EXO hand tracking.

Uses device-reported Kannala–Brandt calibration and Foxglove parent<-child
extrinsics. Visible-board checks are not independent calibration certification.
Optional IMU orientation continuation keeps position explicitly held; no VIO.
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import threading
import time

import cv2
import numpy as np

from . import exo_calibration, exo_stereo_world as stereo
from .hand_openxr_tracking import quaternion_xyzw_to_matrix
from .ego_imu_fusion import OrientationAssist, IMU_MAX_AGE_MS, HOLD_MAX_MS, verified_direction

MAX_AGE_MS = 500.
MAX_PAIR_NS = 5_000_000
VIEW_WIDTH = 1920


def device_profile(calibration, transforms, identity):
    from .world_space import rigid, inverse
    eyes = []
    for frame in ('cam0', 'cam1'):
        matches = [c for c in calibration.values() if c.get('frame_id') == frame]
        if len(matches) != 1:
            raise ValueError('等待 EGO ' + frame + ' 的唯一设备内参')
        c = matches[0]
        if c.get('distortion_model') != 'kannala_brandt':
            raise ValueError('当前 EGO 适配需要设备自报 Kannala–Brandt 鱼眼内参')
        eye = dict(model='fisheye', image_size=[c['width'], c['height']],
                   K=np.asarray(c['K'], dtype=float).reshape(3, 3).tolist(), D=list(c['D']))
        exo_calibration.load_intrinsics(eye, eye['image_size'])
        if len(eye['D']) != 4:
            raise ValueError('EGO 鱼眼模型需要 4 个畸变系数')
        eyes.append(eye)
    matches = [t for t in transforms.values() if
               {t.get('parent_frame_id'), t.get('child_frame_id')} == {'cam0', 'cam1'}]
    if len(matches) != 1:
        raise ValueError('等待 EGO cam0 / cam1 双目外参；不使用 IMU 外参代替')
    t = matches[0]
    q = np.asarray(t['rotation'], dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1) > .001:
        raise ValueError('EGO 双目旋转四元数不合法')
    parent_from_child = rigid(quaternion_xyzw_to_matrix(q), t['translation'])
    cam0_from_cam1 = parent_from_child if t['parent_frame_id'] == 'cam0' else inverse(parent_from_child)
    if not .001 < np.linalg.norm(cam0_from_cam1[:3, 3]) < .5:
        raise ValueError('EGO 自报双目基线不合法')
    profile = dict(eye_a=eyes[0], eye_b=eyes[1], T_b_from_a=inverse(cam0_from_cam1).tolist(),
                   T_cam0_from_cam1=cam0_from_cam1.tolist(), identity=deepcopy(identity),
                   calibration_source='device_reported', independently_verified=False,
                   translation_unit_assumption='m', transform_convention='foxglove_parent_from_child')
    profile['calibration_id'] = hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()[:16]
    return profile


def select_pair(histories, generation, now_ns):
    fresh = [[f for f in rows if f['generation'] == generation and
              0 <= (now_ns-f['host_mono_ns'])/1e6 <= MAX_AGE_MS] for rows in histories]
    if any(not rows for rows in fresh):
        raise ValueError('等待 EGO 两目新鲜图像')
    pairs = [(a, b) for a in fresh[0] for b in fresh[1]
             if abs(a['device_ns']-b['device_ns']) <= MAX_PAIR_NS]
    if not pairs:
        raise ValueError('EGO 两目设备时间差超过 5 ms，等待匹配图像')
    return max(pairs, key=lambda p: (min(p[0]['device_ns'], p[1]['device_ns']),
                                    -abs(p[0]['device_ns']-p[1]['device_ns'])))


def rectified_view(intrinsics):
    """Identity rectification keeps the original optical coordinate frame."""
    w, h = intrinsics['image_size']
    width = min(w, VIEW_WIDTH)
    size = (width, round(h*width/w))
    K, D = np.asarray(intrinsics['K']), np.asarray(intrinsics['D'])
    virtual_K = np.diag([size[0]/w, size[1]/h, 1.]) @ K
    maps = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), virtual_K, size, cv2.CV_16SC2)
    eye = dict(model='pinhole', image_size=list(size), K=virtual_K.tolist(), D=[0.]*5)
    return maps, eye


def observe_board(rgb, maps, eye, square_mm, region=None, preview_due=True, *, native_lens=None):
    gray = rgb if rgb.ndim == 2 else cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = maps[0].shape[:2]
    bounds = region.get('bounds') if region is not None else None
    model = exo_calibration._board(square_mm)
    def detect(bounds):
        x, y, right, bottom = bounds or (0, 0, w, h)
        rectified = cv2.remap(gray, maps[0][y:bottom, x:right], maps[1][y:bottom, x:right], interpolation=cv2.INTER_LINEAR)
        parameters = cv2.aruco.CharucoParameters()
        parameters.tryRefineMarkers = True
        K = np.asarray(eye['K']).copy(); K[0, 2] -= x; K[1, 2] -= y
        parameters.cameraMatrix = K
        parameters.distCoeffs = np.zeros(5)
        detector = cv2.aruco.DetectorParameters()
        detector.minMarkerPerimeterRate = .01
        corners, ids, _, _ = cv2.aruco.CharucoDetector(
            model, parameters, detector).detectBoard(rectified)
        if corners is not None: corners += np.float32([x, y])
        return corners, ids
    corners, ids = detect(bounds)
    if bounds and (ids is None or len(ids)<8):
        corners, ids = detect(None)
    if region is not None:
        region['bounds'] = None
        if ids is not None and len(ids)>=8:
            pts=corners.reshape(-1,2); low,high=pts.min(axis=0),pts.max(axis=0)
            pad=max(80.,float(np.max(high-low))*.5)
            region['bounds']=(max(0,int(low[0]-pad)),max(0,int(low[1]-pad)),
                              min(w,int(high[0]+pad+1)),min(h,int(high[1]+pad+1)))
    original_corners = None
    if native_lens is not None and (ids is None or len(ids) < 8):
        # A pinhole preview crops parts of the fisheye field of view. Try the native
        # exposure and map measured corners to the same calibrated rays for the stereo fit.
        parameters = cv2.aruco.CharucoParameters()
        parameters.tryRefineMarkers = True
        detector = cv2.aruco.DetectorParameters()
        detector.minMarkerPerimeterRate = .01
        native_corners, native_ids, _, _ = cv2.aruco.CharucoDetector(model, parameters, detector).detectBoard(gray)
        if native_ids is not None and (ids is None or len(native_ids) > len(ids)):
            pixels = cv2.fisheye.undistortPoints(native_corners, np.asarray(native_lens['K']),
                                                 np.asarray(native_lens['D']), P=np.asarray(eye['K']))
            finite = np.isfinite(pixels.reshape(-1, 2)).all(axis=1) & (np.abs(pixels.reshape(-1, 2)) < 1e5).all(axis=1)
            if finite.sum() > (len(ids) if ids is not None else 0):
                corners, ids, original_corners = pixels[finite], native_ids[finite], native_corners[finite]
    board = {} if ids is None else {int(i): p.tolist() for i, p in zip(ids.ravel(), corners.reshape(-1, 2))}
    if not preview_due: return dict(board=board, tags={}), None
    image = gray if original_corners is not None else cv2.remap(gray, *maps, interpolation=cv2.INTER_LINEAR)
    preview = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if ids is not None:
        cv2.aruco.drawDetectedCornersCharuco(preview, corners if original_corners is None else original_corners, ids)
    preview = cv2.resize(preview, (640, round(preview.shape[0]*640/preview.shape[1])))
    ok, encoded = cv2.imencode('.jpg', preview, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return dict(board=board, tags={}), encoded.tobytes() if ok else None


def estimate(observations, profile, square_mm, max_px=3., solve=stereo.stereo_pose, *, reject_outliers=False):
    from .world_space import inverse, BOARD_FROM_WORLD
    obj, a, b = stereo.board_points(observations, square_mm)
    total = len(obj)
    try:
        camera_from_board, quality = solve(obj, a, b, profile, max_px, adaptive_metric=True)
    except ValueError:
        if not reject_outliers or total <= 8:
            raise
        keep = np.ones(total, dtype=bool)
        for eye, points in zip(('eye_a', 'eye_b'), (a, b)):
            K = np.asarray(profile[eye]['K'])
            matched, _, _, inliers = cv2.solvePnPRansac(
                obj, points, K, None, iterationsCount=80, reprojectionError=max_px, flags=cv2.SOLVEPNP_EPNP)
            if not matched or inliers is None:
                raise
            keep &= np.isin(np.arange(total), inliers.ravel())
        if keep.sum() < max(8, .6 * total) or keep.all() or np.any(np.ptp(obj[keep, :2], axis=0) < 1.9 * square_mm / 1000):
            raise
        obj, a, b = obj[keep], a[keep], b[keep]
        camera_from_board, quality = solve(obj, a, b, profile, max_px, adaptive_metric=True)
        quality = dict(quality, rejected_board_corners=total - len(obj))
    world_from_cam0 = inverse(camera_from_board @ BOARD_FROM_WORLD)
    if world_from_cam0[2, 3] <= 0:
        raise ValueError('EGO 位姿位于桌面板背面，请检查板方向和相机外参')
    return dict(pose_geometry(world_from_cam0, profile), quality=quality, common_board_corners=len(obj))


def pose_geometry(world_from_cam0, profile):
    world_from_cam1 = world_from_cam0 @ np.asarray(profile['T_cam0_from_cam1'])
    frusta = []
    for T, eye in zip((world_from_cam0, world_from_cam1), (profile['eye_a'], profile['eye_b'])):
        K = np.asarray(eye['K']); w, h = eye['image_size']; z = .12
        local = np.array([[0., 0., 0.]] + [[(u-K[0, 2])*z/K[0, 0], (v-K[1, 2])*z/K[1, 1], z]
                                         for u, v in ((0, 0), (w, 0), (w, h), (0, h))])
        frusta.append((local @ T[:3, :3].T + T[:3, 3]).tolist())
    return dict(T_world_from_cam0=world_from_cam0.tolist(), T_world_from_cam1=world_from_cam1.tolist(),
                camera_centers_world_m=[T[:3, 3].tolist() for T in (world_from_cam0, world_from_cam1)],
                frusta_world_m=frusta,
                reference_frame='cam0_optical', position_unit='m', frustum_note='rectified_tracking_view')


class LiveEgoHead:
    def __init__(self, world):
        self.world = world
        self.lock = threading.RLock()
        self.result = dict(available=False, reason='等待 EGO 定位')
        self.previews = {}
        self.last_pair = None
        self.cache_id = None
        self.fusion = OrientationAssist()
        self.assisted = None
        self.imu_status = {}
        self.direction_path = world.path.parent/'ego-imu-direction.json'
        try:
            self.direction_record = json.loads(self.direction_path.read_text())
        except (OSError, ValueError):
            self.direction_record = None
        self.direction_reuse_attempted = False
        self.direction_saved = False
        self.board_regions = [{}, {}]
        self.region_context = None
        self.preview_at = 0.
        from .pose_worker import PoseWorker
        self.pose_worker = PoseWorker()
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='ego-board-eye')
        self.thread = threading.Thread(target=self.run, name='ego-head-world', daemon=True)
        self.thread.start()
        self.imu_thread = threading.Thread(target=self.run_imu, name='ego-imu-orientation', daemon=True)
        self.imu_thread.start()

    def snapshot(self, config, anchor, live=False):
        clone = (lambda value: dict(value) if value is not None else None) if live else deepcopy
        with self.lock:
            out = clone(self.result)
            assisted = clone(getattr(self, 'assisted', None))
            imu_status = clone(getattr(self, 'imu_status', {}))
        if imu_status.get('latest_quaternion'):
            imu_status['age_ms'] = (time.monotonic_ns()-imu_status['latest_quaternion']['host_mono_ns'])/1e6
            imu_status['connected'] = 0 <= imu_status['age_ms'] <= IMU_MAX_AGE_MS
        if not config['ego_enabled']:
            return dict(available=False, reason='EGO 世界系定位已关闭', enabled=False)
        now = time.monotonic_ns()
        imu_enabled = config.get('ego_imu_enabled', False)
        assisted_live = bool(imu_enabled and assisted and anchor and
                             assisted['table_anchor_id'] == anchor['locked_host_ns'] and
                             0 <= (now-assisted['pose_mono_ns'])/1e6 <= IMU_MAX_AGE_MS and
                             0 <= (now-assisted['camera_mono_ns'])/1e6 <= HOLD_MAX_MS)
        if assisted_live:
            observation = out
            out = assisted
            out['visual_observation_reason'] = observation.get('reason')
            out['board_corners_by_eye'] = observation.get('board_corners_by_eye')
            out['pose_age_ms'] = (now-out['pose_mono_ns'])/1e6
            out['visual_age_ms'] = (now-out['camera_mono_ns'])/1e6
            out['position_valid'] = out['visual_age_ms'] <= MAX_AGE_MS
            out['available'] = out['position_valid']
            out['tracking_state'] = 'visual_imu' if out['position_valid'] else 'imu_orientation_only'
            out['position_source'] = 'stereo_visual' if out['position_valid'] else 'held_last_visual'
            out['reason'] = 'EGO 视觉定位 + IMU 朝向辅助' if out['position_valid'] else 'EGO IMU 朝向辅助 · 位置保持，等待桌面板'
        age = (now-out.get('camera_mono_ns', 0))/1e6
        out.update(enabled=True, frame_age_ms=age if out.get('camera_mono_ns') else None,
                   max_frame_age_ms=MAX_AGE_MS, tracking_method='visible_charuco_stereo', vio_enabled=False,
                   imu_enabled=imu_enabled, imu_status=imu_status)
        if not assisted_live:
            out.update(orientation_available=bool(out.get('available')), position_valid=bool(out.get('available')),
                       orientation_source='stereo_visual', position_source='stereo_visual', tracking_state='visual_only')
        if (not anchor or out.get('table_anchor_id') != anchor['locked_host_ns'] or age > MAX_AGE_MS) and not assisted_live:
            out['available'] = False
            out['orientation_available'] = out['position_valid'] = False
            if not anchor or out.get('table_anchor_id') != anchor['locked_host_ns']:
                out['reason'] = '等待共享桌面坐标锁定'
            elif out.get('camera_mono_ns') and age > MAX_AGE_MS:
                out['reason'] = 'EGO 定位已过期，等待新鲜标定板图像'
            for key in ('T_world_from_cam0', 'T_world_from_cam1', 'camera_centers_world_m', 'frusta_world_m'):
                out.pop(key, None)
        return out

    def run_imu(self):
        devices=self.world.app.devices
        last_record=0
        while not devices.stop.wait(.004):
            with self.world.lock:
                config=deepcopy(self.world.config);anchor=deepcopy(self.world.anchor)
                active=time.monotonic()-self.world.last_poll<=3 or devices.session is not None
            if not config['ego_enabled'] or not config.get('ego_imu_enabled') or not anchor or not active:
                with self.lock:self.assisted=None
                continue
            with devices.lock:
                generation=devices.serial_generation['camera'];epoch=devices.ego_imu_epoch
                history=[q for q in list(devices.ego_imu_history)[-1600:] if q['generation']==generation and q['epoch']==epoch]
                raw=[r for r in list(devices.ego_imu_raw_history)[-1600:] if r['generation']==generation]
                transforms=deepcopy(devices.transforms);calibration=deepcopy(devices.ego_imu_calibration)
                counts=deepcopy(devices.ego_imu_counts)
                identity=deepcopy(devices.identity)
            now=time.monotonic_ns();assisted=None
            age=(now-history[-1]['host_mono_ns'])/1e6 if history else None
            rate=((len(history)-1)*1e9/(history[-1]['device_ns']-history[0]['device_ns'])
                  if len(history)>1 and history[-1]['device_ns']>history[0]['device_ns'] else None)
            status=dict(connected=age is not None and 0<=age<=IMU_MAX_AGE_MS,age_ms=age,rate_hz=rate,
                        counts=counts,device_calibration=calibration,
                        latest_quaternion=deepcopy(history[-1]) if history else None,
                        latest_raw=deepcopy(raw[-1]) if raw else None)
            try:
                with self.lock:
                    self.fusion.configure((generation,epoch,anchor['locked_host_ns'],self.cache_id),transforms,calibration)
                    if not self.direction_reuse_attempted and self.cache_id and history:
                        self.direction_reuse_attempted = True
                        if generation == 0 and epoch == 0:
                            check = verified_direction(self.direction_record, identity, self.cache_id, history[-1]['device_ns'])
                            if check:
                                self.fusion.check = check
                    visual=self.result
                    if (visual.get('available') and visual.get('camera_generation')==generation and
                            visual.get('table_anchor_id')==anchor['locked_host_ns'] and
                            visual.get('calibration_id')==self.cache_id and
                            (self.fusion.visual is None or self.fusion.visual['camera_mono_ns']!=visual['camera_mono_ns'])):
                        self.fusion.observe_visual(visual,self.profile,history)
                    assisted=self.fusion.sample(history,raw,now)
                    status['direction_check']=deepcopy(self.fusion.check)
                if status['direction_check'].get('ready') and history and not self.direction_saved:
                    record=dict(camera_identity=identity,calibration_id=self.cache_id,
                                device_ns=history[-1]['device_ns'],direction_check=status['direction_check'])
                    temp=self.direction_path.with_suffix('.tmp')
                    temp.write_text(json.dumps(record,ensure_ascii=False,indent=2));temp.replace(self.direction_path)
                    self.direction_saved=True
            except (OSError,ValueError,KeyError,TypeError) as exc:
                status['reason']=str(exc)
            with self.world.lock:
                current=self.world.anchor
                if not current or current['locked_host_ns']!=anchor['locked_host_ns'] or config!=self.world.config:continue
            with self.lock:
                self.assisted=assisted;self.imu_status=status
            if assisted and now-last_record>=50_000_000:
                with devices.lock:
                    if devices.session and generation==devices.serial_generation['camera']:
                        try:
                            folder=devices.session.path
                            with (folder/'ego_world_orientation.jsonl').open('a') as f:
                                f.write(json.dumps(dict(assisted,schema='ego-imu-aided-orientation-v1'),allow_nan=False)+'\n')
                            path=folder/'ego-imu-calibration.json'
                            if not path.exists():
                                path.write_text(json.dumps(dict(reported=calibration,transforms=transforms,
                                                               direction_check=status.get('direction_check'),
                                                               position_integration=False),indent=2))
                        except (OSError,ValueError) as exc:
                            with self.lock:self.imu_status['recording_error']=str(exc)
                last_record=now

    def preview(self, eye):
        with self.lock:
            item = self.previews.get(eye)
        return item[1] if item and time.monotonic_ns()-item[0] < 1_000_000_000 else None

    def run(self):
        devices = self.world.app.devices
        while not devices.stop.wait(.002):
            with self.world.lock:
                config = deepcopy(self.world.config)
                anchor = deepcopy(self.world.anchor)
                active = time.monotonic()-self.world.last_poll <= 3 or devices.session is not None
            if not config['ego_enabled'] or not active or not anchor:
                continue
            started = time.monotonic()
            result = dict(available=False, table_anchor_id=anchor['locked_host_ns'])
            try:
                with devices.lock:
                    generation = devices.serial_generation['camera']
                    histories = [list(rows) for rows in devices.world_camera_history]
                    calibration, transforms = deepcopy(devices.calibration), deepcopy(devices.transforms)
                    identity = deepcopy(devices.identity)
                pair = select_pair(histories, generation, time.monotonic_ns())
                token = (generation, pair[0]['device_ns'], pair[1]['device_ns'])
                if token == self.last_pair:
                    continue
                self.last_pair = token
                result.update(camera_mono_ns=min(p['host_mono_ns'] for p in pair),
                              camera_host_ns=[p['host_ns'] for p in pair],
                              device_timestamp_ns=[p['device_ns'] for p in pair], camera_generation=generation,
                              pair_delta_ms=abs(pair[0]['device_ns']-pair[1]['device_ns'])/1e6,
                              temporal_alignment='device_timestamp_pairing_not_independently_verified')
                raw_profile = device_profile(calibration, transforms, identity)
                if raw_profile['calibration_id'] != self.cache_id:
                    self.maps, eyes = zip(*(rectified_view(raw_profile[e]) for e in ('eye_a', 'eye_b')))
                    self.profile = dict(raw_profile, eye_a=eyes[0], eye_b=eyes[1])
                    self.cache_id = raw_profile['calibration_id']
                region_context = (generation, self.cache_id, config['table_square_mm'])
                if region_context != self.region_context:
                    self.board_regions = [{}, {}]
                    self.region_context = region_context
                for entry, eye in zip(pair, ('eye_a', 'eye_b')):
                    if list(entry['rgb'].shape[1::-1]) != raw_profile[eye]['image_size']:
                        raise ValueError('EGO 图像分辨率与设备内参不一致')
                preview_due = time.monotonic()-self.preview_at >= .2
                if preview_due: self.preview_at = time.monotonic()
                pending = [self.pool.submit(observe_board, p['rgb'], maps, self.profile[eye],
                           config['table_square_mm'], region, preview_due)
                           for p, maps, eye, region in zip(pair, self.maps, ('eye_a', 'eye_b'), self.board_regions)]
                views = [f.result() for f in pending]
                observations = [view[0] for view in views]
                with self.lock:
                    for i, (_, jpeg) in enumerate(views):
                        if jpeg:
                            self.previews[i] = (result['camera_mono_ns'], jpeg)
                result.update(board_corners_by_eye=[len(o['board']) for o in observations],
                              calibration_id=self.cache_id, calibration_source='device_reported',
                              independently_verified=False, camera_identity=identity)
                result.update(estimate(observations, self.profile, config['table_square_mm'], config['max_reprojection_px'],
                                       solve=self.pose_worker.solve))
                result.update(available=True, reason='EGO 双目已定位到桌面世界系')
                if (time.monotonic_ns()-result['camera_mono_ns'])/1e6 > MAX_AGE_MS:
                    result.update(available=False, reason='EGO 处理超时，等待新帧')
            except Exception as exc:
                result.update(available=False, reason=str(exc))
            result['processing_ms'] = (time.monotonic()-started)*1000
            with self.world.lock:
                current = self.world.anchor
                if config != self.world.config or not current or current['locked_host_ns'] != anchor['locked_host_ns']:
                    continue
            with devices.lock:
                if result.get('camera_generation', generation) != devices.serial_generation['camera']:
                    continue
                if result.get('available') and devices.session:
                    try:
                        folder = devices.session.path
                        with (folder/'ego_world_pose.jsonl').open('a') as f:
                            f.write(json.dumps(dict(result, schema='ego-head-world-pose-v1'), allow_nan=False)+'\n')
                        target = folder/'ego-world-calibration.json'
                        if not target.exists():
                            fixed = dict(anchorId=anchor['locked_host_ns'], role=config['camera'],
                                         T_W_EXO=anchor['T_world_from_camera'], sourceId=anchor['source_id'],
                                         calibrationSha256=anchor.get('stereoProfileSha256'), intrinsics=anchor.get('calibratedEyes'))
                            target.write_text(json.dumps(dict(device_profile=raw_profile, fixedExo=fixed, table_square_mm=config['table_square_mm'],
                                                              frame='table_world'), indent=2))
                    except (OSError, ValueError) as exc:
                        result['recording_error'] = str(exc)
            with self.lock:
                self.result = result
            # Reacquire an absent board at 5 Hz; visible boards track every pair.
            # This avoids wasting full-frame searches when the user looks away.
            if not result.get('available'):
                devices.stop.wait(max(0., .2-(time.monotonic()-started)))
        self.pool.shutdown(wait=False)
        self.pose_worker.close()
