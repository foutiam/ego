"""Live wrist-local -> table-world registration, with explicit missing-data gates.

The fixed EXO stereo pair anchors the table once and tracks the hand thereafter.
World X is printed-board right, Y printed-board up, Z out of the printed face.
No IMU integration or stale camera extrinsics. Approximate mounting is opt-in
and explicitly distinguished from confirmed installation parameters.
"""
from __future__ import annotations

from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import threading
import time

import cv2
import numpy as np

from . import exo_calibration, marker_layout, exo_stereo_world as stereo
from .fiducial_registration import marker_object_points
from .hand_openxr_tracking import quaternion_xyzw_to_matrix, matrix_to_quaternion_xyzw
from visuotactile.skeleton_stream import validate_nodes

DICTIONARIES = {'APRILTAG_36h11': cv2.aruco.DICT_APRILTAG_36h11,
                'ARUCO_4X4_50': cv2.aruco.DICT_4X4_50}
BOARD_FROM_WORLD = np.diag([1., -1., -1., 1.])
FRAME_NOTE = '桌面板左上外角为原点；X 向印刷右侧，Y 向印刷上侧，Z 离开板面；单位米'


def native_gray(frame):
    """Copy the 8-bit luma plane without a full 4.8 MP swscale conversion.

    Tags use contrast, so NV12's native luma range needs no RGB/range expansion.
    Respect row stride; other pixel formats keep the established converter.
    Call under the feed lock because the fallback shares PyAV's reformatter.
    """
    if frame.format.name in ('nv12', 'yuv420p', 'yuvj420p', 'gray'):
        plane = frame.planes[0]
        return np.frombuffer(plane, dtype=np.uint8).reshape(plane.height, plane.line_size)[:frame.height, :frame.width].copy()
    return frame.to_ndarray(format='gray')


def default_config():
    return dict(schema='ego-world-space-v1', camera='exo1', exo_profile='',
                exo_layout=deepcopy(stereo.DEFAULT_LAYOUT),
                table_square_mm=25., table_confirmed=False,
                marker_dictionary='APRILTAG_36h11', markers=[], marker_frame='block_local',
                T_wrist_from_block=None,
                mount_confirmed=False, mount_preview=False, mount_note='', hand_side='left',
                glove_time_offset_ms=0., max_pair_delta_ms=50.,
                max_reprojection_px=3., max_frame_age_ms=500., ego_enabled=False, ego_imu_enabled=False)


def validate_config(value):
    if not isinstance(value, dict):
        raise ValueError('世界系配置必须是 JSON 对象')
    unknown = set(value) - set(default_config())
    if unknown:
        raise ValueError('未知配置字段：' + ', '.join(sorted(unknown)))
    config = dict(default_config(), **value)
    if config['schema'] != 'ego-world-space-v1' or config['camera'] not in ('exo1', 'exo2', 'exo3'):
        raise ValueError('世界系定位只使用固定 EXO 双目，不使用头戴相机')
    config['exo_layout'] = stereo.validate_layout(config['exo_layout'])
    if config['marker_dictionary'] not in DICTIONARIES or config['hand_side'] not in ('left', 'right'):
        raise ValueError('标签字典或左右手不合法')
    if config['marker_frame'] not in ('block_local', 'wrist_local'):
        raise ValueError('标签坐标系须为 block_local 或 wrist_local')
    if config['T_wrist_from_block'] is not None:
        T = np.asarray(config['T_wrist_from_block'], dtype=float)
        if T.shape != (4, 4) or not np.allclose(T[3], [0, 0, 0, 1]):
            raise ValueError('安装变换须为 4×4 齐次矩阵')
        config['T_wrist_from_block'] = rigid(T[:3, :3], T[:3, 3]).tolist()
    for name in ('table_confirmed', 'mount_confirmed', 'mount_preview', 'ego_enabled', 'ego_imu_enabled'):
        if type(config[name]) is not bool:
            raise ValueError(name + ' 必须为 true/false')
    if config['mount_confirmed'] and config['mount_preview']:
        raise ValueError('安装已核实与粗量预览不能同时启用')
    if not isinstance(config['mount_note'], str) or len(config['mount_note']) > 1000:
        raise ValueError('安装参数说明须为不超过 1000 字的文字')
    if config['mount_preview'] and not config['mount_note'].strip():
        raise ValueError('粗量预览需要注明实测初值和未验证的假设')
    for name, low, high in [('table_square_mm', *exo_calibration.BOARD_SQUARE_RANGE_MM), ('glove_time_offset_ms', -1000, 1000),
                            ('max_pair_delta_ms', 1, 100), ('max_reprojection_px', .1, 5),
                            ('max_frame_age_ms', 50, 1000)]:
        v = config[name]
        if type(v) not in (int, float) or not np.isfinite(v) or not low <= v <= high:
            raise ValueError(f'{name} 须在 {low}–{high} 范围内')
    if not isinstance(config['exo_profile'], str) or len(config['exo_profile']) > 250:
        raise ValueError('EXO 内参档案 ID 不合法')
    rows = config['markers']
    if not isinstance(rows, list) or len(rows) > 12:
        raise ValueError('标定块需要 1–12 个标签安装参数，未标定时可留空')
    if rows:
        for row in rows:
            if not isinstance(row, dict) or not {'idx', 'side_m', 'position_m', 'quaternion_xyzw'} <= row.keys():
                raise ValueError('每个标签需要 idx、side_m、position_m、quaternion_xyzw；不能默认尺寸或安装关系')
        rows = marker_layout.validate_layout({'frame': 'wrist_local', 'markers': rows})['markers']
        limit = 587 if config['marker_dictionary'] == 'APRILTAG_36h11' else 50
        if any(row['idx'] >= limit for row in rows):
            raise ValueError('标签 ID 超出所选字典范围')
        config['markers'] = [{k: row[k] for k in ('idx', 'side_m', 'position_m', 'quaternion_xyzw')} for row in rows]
    if mount_enabled(config) and not rows:
        raise ValueError('尚无标签安装关系，不能确认安装标定')
    if mount_enabled(config) and config['marker_frame'] == 'block_local' and config['T_wrist_from_block'] is None:
        raise ValueError('还需标定块到 SDK wrist_local 的安装变换；腕横纹尺量只能作为初值')
    return config


def mount_enabled(config):
    return config['mount_confirmed'] or config['mount_preview']


def mount_status(config):
    return dict(mount_quality=('confirmed' if config['mount_confirmed'] else
                               'rough_preview' if config['mount_preview'] else 'unconfigured'),
                mount_calibration_confirmed=config['mount_confirmed'],
                mount_note=config['mount_note'])


def rigid(rotation, translation):
    rotation = np.asarray(rotation, dtype=float)
    translation = np.asarray(translation, dtype=float)
    if (rotation.shape != (3, 3) or translation.shape != (3,) or
            not np.isfinite(rotation).all() or not np.isfinite(translation).all() or
            not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or
            not np.isclose(np.linalg.det(rotation), 1, atol=1e-5)):
        raise ValueError('刚体变换必须为有限的正交旋转和平移')
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = rotation, translation
    return out


def inverse(transform):
    transform = np.asarray(transform)
    return rigid(transform[:3, :3].T, -transform[:3, :3].T @ transform[:3, 3])


def transform_skeleton(skeleton, world_from_wrist):
    if skeleton.get('coordinate_frame') != 'wrist_local':
        raise ValueError('输入骨架不是 wrist_local')
    names, points, orientations = (skeleton[k] for k in ('names', 'positions_local', 'orientations_local_xyzw'))
    sanity = validate_nodes(names, points, orientations)
    if np.asarray(points).shape != (25, 3) or not np.isfinite(points).all():
        raise ValueError('骨架位置须为 25 个有限的三维坐标')
    if sanity['max_quaternion_norm_error'] > 1e-3:
        raise ValueError('骨架四元数不是单位四元数')
    T = rigid(world_from_wrist[:3, :3], world_from_wrist[:3, 3])
    world = np.asarray(points) @ T[:3, :3].T + T[:3, 3]
    rotations = [list(matrix_to_quaternion_xyzw(T[:3, :3] @ quaternion_xyzw_to_matrix(q))) for q in orientations]
    return dict(names=list(names), positions_world_m=world.tolist(), orientations_world_xyzw=rotations,
                wrist_world_m=T[:3, 3].tolist(), T_world_from_wrist=T.tolist(),
                coordinate_frame='table_world', position_unit='m', quaternion_order='xyzw')


def pair_skeleton(history, camera_host_ns, config):
    valid = [s for s in history if s.get('hand_side') == config['hand_side']
             and type(s.get('bridge_timestamp_sec')) in (int, float)
             and np.isfinite(s['bridge_timestamp_sec'])]
    if not valid:
        raise ValueError('等待已标定手套的骨架输出')
    def delta(s):
        return s['bridge_timestamp_sec'] * 1000 + config['glove_time_offset_ms'] - camera_host_ns / 1e6
    found = min(valid, key=lambda s: abs(delta(s)))
    error = delta(found)
    if abs(error) > config['max_pair_delta_ms']:
        raise ValueError(f'手套与图像时间差 {error:.1f} ms 超出配对范围')
    return found, error


def solve_pose(objects, pixels, K, D, model):
    """Solve in undistorted coordinates; score in original distorted image pixels."""
    obj = np.ascontiguousarray(objects, dtype=np.float64).reshape(-1, 3)
    img = np.ascontiguousarray(pixels, dtype=np.float64).reshape(-1, 2)
    if len(obj) < 4 or len(obj) != len(img):
        raise ValueError('位姿对应点不足')
    rank = np.linalg.matrix_rank(obj - obj.mean(axis=0), tol=1e-7)
    if rank < 2:
        raise ValueError('标定点共线，无法估计位姿')
    uv = (cv2.fisheye.undistortPoints(img.reshape(-1, 1, 2), K, D, P=K)
          if model == 'fisheye' else cv2.undistortPoints(img.reshape(-1, 1, 2), K, D, P=K))
    flag = cv2.SOLVEPNP_IPPE if rank == 2 else cv2.SOLVEPNP_SQPNP
    ok, rotations, translations, _ = cv2.solvePnPGeneric(obj, uv, K, None, flags=flag)
    candidates = []
    if ok:
        for rvec, tvec in zip(rotations, translations):
            rotation = cv2.Rodrigues(rvec)[0]
            if np.any((obj @ rotation.T + tvec.ravel())[:, 2] <= 0):
                continue
            projected = (cv2.fisheye.projectPoints(obj.reshape(-1, 1, 3), rvec, tvec, K, D)[0]
                         if model == 'fisheye' else cv2.projectPoints(obj, rvec, tvec, K, D)[0])
            rms = float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - img)**2, axis=1))))
            candidates.append((rms, rigid(rotation, tvec.ravel())))
    if not candidates:
        raise ValueError('没有位于相机前方的有效位姿')
    candidates.sort(key=lambda item: item[0])
    error, result = candidates[0]
    ambiguous = False
    if len(candidates) > 1:
        angle = np.degrees(np.arccos(np.clip((np.trace(result[:3, :3].T @ candidates[1][1][:3, :3]) - 1)/2, -1, 1)))
        ambiguous = candidates[1][0] - error < .5 and angle > 15
    # 2026-12-01: every in-front solution (rms, pose), best first, for callers that resolve the planar ambiguity
    return result, dict(reprojection_rms_px=error, ambiguous=bool(ambiguous), points=len(obj), candidates=candidates)


def detect_scene(gray, K, D, model, config):
    board = exo_calibration._board(config['table_square_mm'])
    corners, ids, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(gray)
    dictionary = cv2.aruco.getPredefinedDictionary(DICTIONARIES[config['marker_dictionary']])
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    tag_corners, tag_ids, _ = cv2.aruco.ArucoDetector(dictionary, parameters).detectMarkers(gray)
    result = dict(board_corner_count=0 if ids is None else len(ids),
                  detected_marker_ids=[] if tag_ids is None else tag_ids.ravel().tolist())
    if ids is None or len(ids) < 8 or board.checkCharucoCornersCollinear(ids):
        result['reason'] = '未识别到足够的桌面标定板角点；移动头戴时需持续看到固定桌面板'
        return result
    obj, img = board.matchImagePoints(corners, ids)
    camera_from_board, table_quality = solve_pose(obj, img, K, D, model)
    result['table_quality'] = table_quality
    if table_quality['ambiguous'] or table_quality['reprojection_rms_px'] > config['max_reprojection_px']:
        result['reason'] = '桌面板位姿存在歧义或重投影误差过大'
        return result
    camera_from_world = camera_from_board @ BOARD_FROM_WORLD
    result['T_world_from_camera'] = inverse(camera_from_world).tolist()
    if not config['table_confirmed']:
        result['reason'] = '已看到桌面板，请核对实测格长并确认桌面标定板'
        return result
    rows = {row['idx']: row for row in config['markers']}
    objects, pixels, used = [], [], []
    for marker_id, cs in zip(result['detected_marker_ids'], tag_corners):
        if marker_id not in rows:
            continue
        row = rows[marker_id]
        points = marker_object_points(row['side_m'])
        R = quaternion_xyzw_to_matrix(row['quaternion_xyzw'])
        objects.extend(points @ R.T + np.asarray(row['position_m']))
        pixels.extend(cs.reshape(4, 2))
        used.append(marker_id)
    result['used_marker_ids'] = used
    if not used:
        result['reason'] = '当前画面未看到已配置的手背标签'
        return result
    camera_from_target, quality = solve_pose(objects, pixels, K, D, model)
    result['hand_quality'] = quality
    if quality['ambiguous'] or quality['reprojection_rms_px'] > config['max_reprojection_px']:
        result['reason'] = '手背标定位姿存在歧义或误差过大；调整视角或使用可见的多面标签'
        return result
    world_from_target = inverse(camera_from_world) @ camera_from_target
    if config['marker_frame'] == 'block_local':
        result['T_world_from_block'] = world_from_target.tolist()
    result.update(mount_status(config))
    if not mount_enabled(config):
        result['reason'] = '标定块已定位；等待标定块相对腕部的安装变换，暂不放置完整手骨架'
        return result
    if config['marker_frame'] == 'block_local':
        world_from_target = world_from_target @ inverse(np.asarray(config['T_wrist_from_block']))
    result['T_world_from_wrist'] = world_from_target.tolist()
    return result


class LiveWorld:
    def __init__(self, app):
        self.app = app
        self.path = app.root / 'calibration/world-space.json'
        self.lock = threading.RLock()
        from .exo_station import square_mm
        declared = json.loads(self.path.read_text(encoding='utf-8')) if self.path.exists() else {}
        square = square_mm(app)
        if declared.get('table_square_mm') != square:
            declared.update(table_square_mm=square, table_confirmed=False)
        self.config = validate_config(declared)
        self.result = dict(available=False, reason='等待实时标定画面')
        self.last_frame = None
        self.last_poll = 0.
        self.anchor = None
        self.anchor_requested = False
        self.anchor_samples = []
        self.eye_previews = {}
        self.calibration_samples = []
        self.collecting = False
        self.calibrating = False
        self.calibration_message = '尚未采集 EXO 双目标定样本'
        self.saved_quality = None
        selected = self.profiles().get(self.config['exo_profile'])
        if selected:
            try:
                self.saved_quality = stereo.read_profile(selected).get('quality')
                self.calibration_message = '已选择保存的双目标定档案；请将 EXO 固定到采集位置并锁定桌面坐标'
            except (OSError, ValueError) as exc:
                self.calibration_message = '双目档案待检查：' + str(exc)
        self.last_sample = 0.
        self.last_feed_token = None
        self.last_board_check = 0.
        self.last_board_metrics = {}
        self.tag_regions = None
        self.region_context = None
        self.profile_cache = None
        self.preview_at = 0.
        self.board_pending = None
        self.board_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='exo-table-check')
        from .pose_worker import PoseWorker
        self.pose_worker = PoseWorker()
        self.observers = ThreadPoolExecutor(max_workers=2, thread_name_prefix='exo-eye')
        from .ego_head_world import LiveEgoHead
        self.ego_head = LiveEgoHead(self)
        self.thread = threading.Thread(target=self.run, name='ego-table-world', daemon=True)
        self.thread.start()

    def save(self, value):
        config = validate_config(value)
        if config['exo_profile'] and config['exo_profile'] not in self.profiles():
            raise ValueError('找不到所选 EXO 双目标定档案')
        with self.app.devices.lock, self.lock:
            if self.app.devices.session:
                raise ValueError('请先结束录制，再修改世界系标定')
            if self.collecting or self.calibrating:
                raise ValueError('请先结束双目标定采集/计算，再修改设置')
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp = self.path.with_suffix('.tmp')
            temp.write_text(json.dumps(config, ensure_ascii=False, indent=2))
            temp.replace(self.path)
            # Changing glove mounting must not discard an otherwise valid fixed
            # camera/table anchor. Camera or board changes still invalidate it.
            anchor_keys = ('camera', 'exo_profile', 'exo_layout', 'table_square_mm', 'table_confirmed')
            reset_anchor = any(config[k] != self.config[k] for k in anchor_keys)
            self.config = config
            self.result = dict(available=False, reason='参数已保存，等待新帧')
            self.last_frame = None
            if reset_anchor:
                self.anchor = None
                self.anchor_requested = False
                self.anchor_samples.clear()
        return self.snapshot()

    def snapshot(self, live=False, *, observation_only=False):
        # Live and recording readers don't mutate published camera/pose data.
        clone = (lambda value: dict(value) if value is not None else None) if live or observation_only else deepcopy
        with self.lock:
            self.last_poll = time.monotonic()
            out = clone(self.result)
            config = clone(self.config)
            if not observation_only:
                calibration = dict(collecting=self.collecting, computing=self.calibrating,
                                   samples=len(self.calibration_samples), message=self.calibration_message,
                                   saved_quality=deepcopy(self.saved_quality))
            anchor = clone(self.anchor)
            requested = self.anchor_requested
        age = (time.monotonic_ns() - out.get('camera_mono_ns', 0))/1e6
        out['frame_age_ms'] = age if out.get('camera_mono_ns') else None
        out['tracking_fresh'] = bool(out.get('T_world_from_block') and age <= config['max_frame_age_ms'])
        if age > config['max_frame_age_ms']:
            out['available'] = False
            out.pop('skeleton', None)
            out.pop('T_world_from_block', None)
            out.pop('T_world_from_wrist', None)
            if out.get('camera_mono_ns'):
                out['reason'] = '图像已过期，世界系骨架已隐藏'
        out.update(mount_status(config))
        if observation_only:
            return dict(out, config=config, table_anchor=anchor)
        if live and out.get('available'):
            # Display articulation at glove rate using the last measured wrist.
            # The time-paired skeleton above remains the recording/API authority.
            with self.app.devices.lock:
                latest = next((s for s in reversed(self.app.devices.skeleton_history)
                               if s.get('hand_side') == config['hand_side']), None)
            now = time.monotonic_ns()
            if latest and 0 <= (now-latest['host_mono_ns'])/1e6 <= 100:
                T = np.asarray(out['T_world_from_wrist'])
                points = np.asarray(latest['positions_local']) @ T[:3, :3].T + T[:3, 3]
                out['skeleton'] = dict(names=latest['names'], positions_world_m=points.tolist(),
                                       coordinate_frame='table_world', position_unit='m')
                out['display_sample_ns'] = latest['host_mono_ns']
                out['glove_age_ms'] = (now-latest['host_mono_ns'])/1e6
                out['glove_input_age_ms'] = (time.time_ns()-latest['bridge_timestamp_sec']*1e9)/1e6
                out['glove_sdk_delay_ms'] = (latest['host_ns']-latest['bridge_timestamp_sec']*1e9)/1e6
                out['display_pair_delta_ms'] = (latest['bridge_timestamp_sec']*1e9-out['camera_host_ns'])/1e6
                out['display_temporal_alignment'] = 'latest_glove_with_last_measured_wrist_not_synchronized'
        out['server_mono_ns'] = time.monotonic_ns()
        out['display_smoothing_ms'] = 0
        return dict(out, config=config, frame_note=FRAME_NOTE, mode='live_kinematic',
                    temporal_alignment='host_receipt_unverified',
                    profiles=sorted(self.profiles()), camera_mode='fixed_exo_stereo',
                    stereo_calibration=calibration, table_anchor=anchor, anchor_requested=requested,
                    marker_mount='hand_back', physics_contact_simulated=False,
                    ego_head=(self.ego_head.snapshot(config, anchor, live=live) if config['ego_enabled'] else
                              dict(enabled=False, available=False, reason='EGO 世界系定位已关闭')))

    def profiles(self):
        directory = self.path.parent / 'exo-stereo'
        return {p.name: p for p in directory.glob('*.json') if p.is_file() and not p.is_symlink()}

    def source(self, config):
        # Deliberately no access to devices.latest or head-camera calibration.
        with self.app.devices.lock:
            feed = self.app.devices.exo.feeds.get(config['camera'])
        if feed is None:
            with self.lock:
                self.anchor = None
                self.anchor_samples.clear()
            raise ValueError('固定 EXO 未连接；世界定位不会切换到头戴')
        with feed.lock:
            latest = feed.latest_frame
            source_id = feed.source['id']
            token = (id(feed), feed.capture_generation)
            # PyAV caches a swscale converter on VideoFrame. The preview thread
            # uses the same frame, so conversion must share its lock.
            if latest is not None and latest[2] == self.last_frame:
                return None, latest[1], latest[2], source_id
            gray = native_gray(latest[0]) if latest is not None else None
        with self.lock:
            if token != self.last_feed_token:
                if self.last_feed_token is not None and (self.last_frame is not None or self.anchor is not None):
                    self.anchor = None
                    self.anchor_samples.clear()
                    self.anchor_requested = False
                    if self.collecting:
                        self.collecting = False
                        self.calibration_message = 'EXO 连接重新打开，请重新开始采集双目标定'
                self.last_feed_token = token
        if latest is None:
            raise ValueError('等待固定 EXO 双目画面')
        frame, host, mono = latest
        if (time.monotonic_ns()-mono)/1e6 > config['max_frame_age_ms']:
            with self.lock:
                self.anchor = None
                self.anchor_samples.clear()
            raise ValueError('EXO 图像已过期，桌面定位已失效，请恢复图像后重新锁定')
        eyes = stereo.split_frame(gray, config['exo_layout'])
        return eyes, host, mono, source_id

    def preview(self, eye):
        with self.lock:
            item = self.eye_previews.get(eye)
        if item and time.monotonic_ns()-item[0] < 1_000_000_000:
            return item[1]
        return None

    def action(self, kind, data=None):
        with self.app.devices.lock, self.lock:
            if self.app.devices.session:
                raise ValueError('请先结束录制，再进行相机或桌面标定')
            if self.calibrating:
                raise ValueError('双目标定正在计算，请等待完成')
            if kind == 'collect':
                if not self.config['table_confirmed']:
                    raise ValueError('请先确认桌面板类型与实际格长')
                self.calibration_samples.clear()
                self.collecting = True
                self.anchor = None
                self.anchor_requested = False
                self.calibration_message = '采集中：改变 EXO 与板的相对位置和倾角；可固定板移动整台 EXO，需至少 16 组，建议 25–35 组'
            elif kind == 'stop':
                self.collecting = False
                self.calibration_message = f'已停止采集，保留 {len(self.calibration_samples)} 组样本'
            elif kind == 'anchor':
                if self.collecting or not self.config['exo_profile'] or not self.config['table_confirmed']:
                    raise ValueError('先完成双目标定，再把板固定在桌面并锁定')
                self.anchor = None
                self.anchor_requested = True
                self.anchor_samples.clear()
            elif kind == 'clear_anchor':
                self.anchor = None
                self.anchor_requested = False
                self.anchor_samples.clear()
            elif kind == 'fit':
                if len(self.calibration_samples) < 16:
                    raise ValueError('有效样本不足 16 组，请继续移动和倾斜标定板')
                self.collecting = False
                self.calibrating = True
                samples, config = deepcopy(self.calibration_samples), deepcopy(self.config)
                self.calibration_message = '正在拟合两目内参、左右目外参并验证留出样本'
            else:
                raise ValueError('未知世界系标定操作')
        if kind == 'fit':
            def fit():
                try:
                    profile = stereo.calibrate(samples, config['exo_layout'], samples[0]['source_id'], config['table_square_mm'])
                    folder = self.path.parent/'exo-stereo'
                    folder.mkdir(parents=True, exist_ok=True)
                    name = 'decxin-' + str(time.time_ns()) + '.json'
                    (folder/name).write_text(json.dumps(profile, ensure_ascii=False, indent=2, allow_nan=False))
                    (folder.parent/(name[:-5]+'-samples.json')).write_text(json.dumps(samples, allow_nan=False))
                    with self.lock:
                        self.calibrating = False
                    self.save(dict(config, exo_profile=name))
                    with self.lock:
                        self.saved_quality = profile['quality']
                        self.calibration_message = '双目标定已保存；请固定 EXO 和桌面板，然后锁定桌面坐标'
                except Exception as exc:
                    with self.lock:
                        self.calibrating = False
                        self.calibration_message = '标定未通过：' + str(exc)
            threading.Thread(target=fit, name='exo-stereo-calibration', daemon=True).start()
        return self.snapshot()

    def observe(self, eyes, config, mono, source_id, profile=None):
        with self.lock:
            check_now = self.anchor is None or self.anchor_requested or self.collecting
            anchor_id = self.anchor['locked_host_ns'] if self.anchor else None
        context = (self.last_feed_token, json.dumps(config, sort_keys=True))
        if context != self.region_context:
            self.tag_regions = [stereo.TagRegion(DICTIONARIES[config['marker_dictionary']],
                                [m['idx'] for m in config['markers']]) for _ in eyes]
            self.region_context = context
        pending = [self.observers.submit(region.observe, gray) for region, gray in zip(self.tag_regions, eyes)]
        observations = [future.result() for future in pending]
        def boards():
            return [self.board_pool.submit(stereo.observe, gray, config['table_square_mm'],
                    DICTIONARIES[config['marker_dictionary']], profile[eye] if profile else None,
                    True, False) for gray, eye in zip(eyes, ('eye_a', 'eye_b'))]
        board_views = None
        board_mono = mono
        if check_now:
            board_views = [f.result() for f in boards()]
        else:
            # A fixed-table recheck must not stall fresh hand poses. Results are
            # bounded by age and the camera/config/anchor that requested them.
            if self.board_pending and all(f.done() for f in self.board_pending[3]):
                stamp, key, requested_anchor, futures = self.board_pending
                self.board_pending = None
                if key == context and requested_anchor == anchor_id and (time.monotonic_ns()-stamp)/1e6 < 500:
                    board_views = [f.result() for f in futures]
                    board_mono = stamp
            if self.board_pending is None and time.monotonic()-self.last_board_check >= 1.:
                self.board_pending = (mono, context, anchor_id, boards())
                self.last_board_check = time.monotonic()
        if board_views:
            for observation, board_view in zip(observations, board_views):
                observation.update(board=board_view['board'], board_checked=True, board_mono_ns=board_mono)
        if time.monotonic()-self.preview_at >= .2:
            self.preview_at = time.monotonic()
            for name, gray in zip(('a', 'b'), eyes):
                small = cv2.resize(gray, (640, round(gray.shape[0]*640/gray.shape[1])))
                ok, encoded = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    with self.lock:
                        self.eye_previews[name] = (mono, encoded.tobytes())
        with self.lock:
            if self.collecting and time.monotonic()-self.last_sample > .6:
                try:
                    obj, a, b = stereo.board_points(observations, config['table_square_mm'])
                    previous = self.calibration_samples[-1] if self.calibration_samples else None
                    if previous and previous['source_id'] != source_id:
                        self.collecting = False
                        self.calibration_message = '采集中 EXO 设备发生变化，请重新开始采集'
                        return observations
                    moved = (previous is None or np.asarray(previous['a']).shape != a.shape or
                             np.sqrt(np.mean((np.asarray(previous['a'])-a)**2)) > 6)
                    if moved:
                        self.calibration_samples.append(dict(obj=obj.tolist(), a=a.tolist(), b=b.tolist(),
                                                             host_mono_ns=mono, source_id=source_id))
                        self.last_sample = time.monotonic()
                    if len(self.calibration_samples) >= 50:
                        self.collecting = False
                        self.calibration_message = '已采集 50 组，请计算并验证双目标定'
                except ValueError:
                    pass
        return observations

    def locate(self, observations, profile, config):
        solve = self.pose_worker.solve if hasattr(self, 'pose_worker') else stereo.stereo_pose
        board_checked = all(o.get('board_checked', True) for o in observations)
        result = dict(board_corner_count=len(set(observations[0]['board']) & set(observations[1]['board'])),
                      board_corners_by_eye=[len(o['board']) for o in observations],
                      table_checked_this_frame=board_checked,
                      detected_marker_ids=sorted(set(observations[0]['tags']) | set(observations[1]['tags'])))
        if profile is None:
            return dict(result, reason='固定 EXO 双目已接入；请采集标定板样本，计算两目内参与双目外参')
        with self.lock:
            anchor, requested = deepcopy(self.anchor), self.anchor_requested
            collecting = self.collecting or self.calibrating
        if collecting:
            return dict(result, reason='正在进行 EXO 双目标定；完成后再固定桌面坐标')
        observed = None
        if board_checked:
            try:
                obj, a, b = stereo.board_points(observations, config['table_square_mm'])
                camera_from_board, quality = solve(obj, a, b, profile, config['max_reprojection_px'])
                observed = inverse(camera_from_board @ BOARD_FROM_WORLD)
                result['table_quality'] = quality
            except ValueError as exc:
                result['table_observation_note'] = str(exc)
            self.last_board_metrics = {k: result[k] for k in
                                       ('board_corner_count', 'board_corners_by_eye', 'table_quality', 'table_observation_note')
                                       if k in result}
        else:
            result.update(self.last_board_metrics)
        with self.lock:
            if requested:
                if observed is None:
                    self.anchor_samples.clear()
                else:
                    self.anchor_samples.append(observed)
                    self.anchor_samples = self.anchor_samples[-12:]
                if len(self.anchor_samples) == 12:
                    ts = np.array([p[:3, 3] for p in self.anchor_samples])
                    Rs = np.array([p[:3, :3] for p in self.anchor_samples])
                    u, _, vt = np.linalg.svd(Rs.mean(axis=0))
                    rotation = u @ np.diag([1., 1., np.linalg.det(u@vt)]) @ vt
                    angles = [np.degrees(np.arccos(np.clip((np.trace(rotation.T@r)-1)/2, -1, 1))) for r in Rs]
                    spread = float(np.max(np.linalg.norm(ts-ts.mean(axis=0), axis=1)))
                    result['anchor_stability'] = dict(translation_spread_mm=spread*1000, rotation_spread_deg=float(max(angles)))
                    if spread < .005 and max(angles) < 2:
                        self.anchor = dict(T_world_from_camera=rigid(rotation, ts.mean(axis=0)).tolist(),
                                           locked_host_ns=time.time_ns(), observations=12, source_id=profile['source_id'],
                                           profile=config['exo_profile'], table_square_mm=config['table_square_mm'],
                                           calibratedEyes={k: profile[k] for k in ('eye_a','eye_b','T_b_from_a','layout')},
                                           stereoProfileSha256=hashlib.sha256(json.dumps(profile,sort_keys=True).encode()).hexdigest())
                        self.anchor_requested = False
                result['anchor_frames'] = len(self.anchor_samples)
                anchor = deepcopy(self.anchor)
            if anchor and observed is not None:
                expected = np.asarray(anchor['T_world_from_camera'])
                shift = np.linalg.norm(expected[:3, 3]-observed[:3, 3])
                angle = np.degrees(np.arccos(np.clip((np.trace(expected[:3, :3].T@observed[:3, :3])-1)/2, -1, 1)))
                if shift > .02 or angle > 3:
                    self.anchor = None
                    return dict(result, reason='检测到 EXO 或桌面板位置变化，请重新锁定桌面坐标')
        if not anchor:
            reason = ('正在锁定桌面：等待足够清晰且稳定的双目角点' if requested else
                      '请固定 EXO 与桌面板并点击锁定桌面坐标；需连续稳定识别约 2 秒')
            return dict(result, reason=reason)
        result['T_world_from_camera'] = anchor['T_world_from_camera']
        try:
            obj, a, b, used = stereo.marker_points(observations, config['markers'])
            camera_from_target, quality = solve(obj, a, b, profile, config['max_reprojection_px'],
                                                           adaptive_metric=True)
        except ValueError as exc:
            return dict(result, reason=str(exc))
        result.update(used_marker_ids=used, hand_quality=quality)
        target = np.asarray(anchor['T_world_from_camera']) @ camera_from_target
        if config['marker_frame'] == 'block_local':
            result['T_world_from_block'] = target.tolist()
        result.update(mount_status(config))
        if not mount_enabled(config):
            return dict(result, reason='EXO 双目已定位手背块；等待块到 SDK 腕部的安装对齐')
        if config['marker_frame'] == 'block_local':
            target = target @ inverse(np.asarray(config['T_wrist_from_block']))
        result['T_world_from_wrist'] = target.tolist()
        return result

    def run(self):
        while not self.app.devices.stop.wait(.001):
            if time.monotonic() - self.last_poll > 3 and not self.app.devices.session and not self.collecting and not self.anchor_requested:
                continue  # Do no vision work when the scene has no viewer.
            with self.lock:
                config = deepcopy(self.config)
            started = time.monotonic()
            stages = {}
            try:
                eyes, host, mono, source_id = self.source(config)
                if (time.monotonic_ns()-mono)/1e6 > config['max_frame_age_ms']:
                    raise ValueError('当前相机画面已过期')
                if mono == self.last_frame:
                    continue
                self.last_frame = mono
                stages['source_ms'] = (time.monotonic()-started)*1000
                stages['input_wait_ms'] = (time.monotonic_ns()-mono)/1e6
                path = self.profiles().get(config['exo_profile'])
                cache_key = (str(path), path.stat().st_mtime_ns) if path else None
                if self.profile_cache is None or self.profile_cache[0] != cache_key:
                    self.profile_cache = (cache_key, stereo.read_profile(path) if path else None)
                profile = self.profile_cache[1]
                if profile and (profile['source_id'] != source_id or profile['layout'] != config['exo_layout']):
                    raise ValueError('EXO 设备或分幅与双目标定档案不符，请重新标定')
                phase = time.monotonic()
                observations = self.observe(eyes, config, mono, source_id, profile)
                stages['detection_ms'] = (time.monotonic()-phase)*1000
                phase = time.monotonic()
                result = self.locate(observations, profile, config)
                stages['geometry_ms'] = (time.monotonic()-phase)*1000
                phase = time.monotonic()
                result.update(camera_host_ns=host, camera_mono_ns=mono, camera=config['camera'],
                              intrinsics_source=config['exo_profile'] or 'not_calibrated', available=False,
                              source_id=source_id, stereo_exposure_sync='packed_frame_not_independently_verified')
                board_stamp = observations[0].get('board_mono_ns')
                result['table_observation_mono_ns'] = board_stamp
                result['table_checked_this_frame'] = board_stamp == mono
                if result.get('T_world_from_wrist'):
                    with self.app.devices.lock:
                        history = list(self.app.devices.skeleton_history)
                    skeleton, delta = pair_skeleton(history, host, config)
                    result.update(skeleton=transform_skeleton(skeleton, np.asarray(result['T_world_from_wrist'])),
                                  pairing_delta_ms=delta, glove_input_timestamp_sec=skeleton['bridge_timestamp_sec'],
                                  available=True,
                                  reason=('世界系手骨架 · 粗量预览，安装偏移与倾角尚未验证' if config['mount_preview'] else
                                          '实时桌面世界系（接收时间配对，同步精度尚未标定）'))
                result['processing_ms'] = (time.monotonic()-started)*1000
                stages['skeleton_ms'] = (time.monotonic()-phase)*1000
                stages['receipt_to_pose_ms'] = (time.monotonic_ns()-mono)/1e6
                result['latency_ms'] = stages
                result['tag_search_modes'] = [o['search_mode'] for o in observations]
                if (time.monotonic_ns()-mono)/1e6 > config['max_frame_age_ms']:
                    result.update(available=False, reason='视觉处理超时，当前骨架已隐藏')
                    result.pop('skeleton', None)
            except Exception as exc:
                result = dict(available=False, reason=str(exc))
            with self.lock:
                if config != self.config:
                    continue
                self.result = result
            if result.get('available'):
                try:
                    with self.app.devices.lock:
                        session = self.app.devices.session
                        if session:
                            digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
                            record = dict(result, world_schema='ego-world-pose-v1', config_sha256=digest,
                                          temporal_alignment='host_receipt_unverified', frame_note=FRAME_NOTE)
                            with (session.path/'world_hand.jsonl').open('a') as handle:
                                handle.write(json.dumps(record, allow_nan=False)+'\n')
                            target = session.path/'world-space-config.json'
                            if not target.exists():
                                target.write_text(json.dumps(config, indent=2))
                except (OSError, ValueError) as exc:
                    with self.lock:
                        self.result['recording_error'] = str(exc)
        self.observers.shutdown(wait=False)
        self.board_pool.shutdown(wait=False)
        self.pose_worker.close()
