"""Fixed-reference Ego tracking for the recorder. EXO is a separate observation."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import threading
import time

import cv2
import numpy as np

from . import ego_head_world as head, live_alignment, marker_layout, world_frame, wrist_profiles
from . import exo_station, recording_mono_exo, head_stereo_profiles
from .exo_calibration import validate_board_square
from .fiducial_registration import detect_marker
from .hand_openxr_tracking import matrix_to_quaternion_xyzw
from .world_space import inverse, pair_skeleton
from visuotactile.storage import dump_json

STATE_SCHEMA = 'ego-recording-world-state-v1'
CONFIG_SCHEMA = 'ego-recording-world-config-v1'
SAMPLE_SCHEMA = 'ego-recording-world-sample-v1'
ANCHOR_FILE = 'recording-world-anchor.json'
SAMPLES_FILE = 'recording-world.jsonl'
PERIOD_S = 1 / 30
VIEW_LEASE_S = 1.
FRESH_MS = 700
STATIONARY_PREVIEW_NS = 900_000_000
AUTOMATIC_SETTINGS = {'mode': 'ego_exo', 'origin': 'table'}
BOARD_SOURCE = 'ego_stereo_charuco'


def recorded_keyframe_ready(keyframes, pair, session_id):
    """Whether both exposures of a live pair follow a parameter-set packet that is wholly inside this
    session's camera.bin, i.e. whether the anchor exposure can be decoded again from the recording.
    keyframes=None means the device layer reports no keyframes (older station): no restriction."""
    if keyframes is None:
        return True
    return all(any(k['session_id'] == session_id and k['generation'] == exposure['generation']
                   and int(k['device_ns']) <= int(exposure['device_ns']) for k in rows)
               for rows, exposure in zip(keyframes, pair, strict=True))


def options(value, square_mm):
    if not isinstance(value, dict):
        raise ValueError('请选择录制坐标系')
    mode = value.get('mode', 'ego')
    origin = value.get('origin', 'camera')
    square = value.get('square_mm', square_mm)
    if mode not in ('ego', 'ego_exo') or origin not in ('camera', 'cam0', 'table'):
        raise ValueError('未知定位模式或坐标原点')
    return dict(schema=CONFIG_SCHEMA, mode=mode, origin=origin, square_mm=validate_board_square(square))


class EgoLocator:
    """A reliable stereo keyframe defines the CAM0 origin, or inherits the fixed board pose."""

    def __init__(self, config):
        self.config = config
        self.anchor = None
        self.profile = None
        self.profile_inputs = None
        self.cam0_anchor_optics = None
        self.exo_anchors = {}
        self.scene = None
        self.board = self.board_fast = None
        self.reset_temporal()

    @staticmethod
    def optics(profile):
        return (profile['identity'].get('serial'), profile['eye_a'], profile['eye_b'], profile['T_cam0_from_cam1'])

    def reset_temporal(self):
        if self.scene is not None:
            self.scene.tracks = None
        for board in (self.board, self.board_fast):
            if board is not None:
                for region in board[2]:
                    region.clear()
        self.last_scene_time = -float('inf')
        self.last_background_seed = -float('inf')
        self.last_board_probe = self.last_full_board_probe = -float('inf')
        self.board_measurement = None
        self.board_previews = (None, None)
        self.board_motion = None
        self.marker_regions = [{}, {}]
        self.full_marker_scan = [-float('inf')] * 2
        self.quick_marker_scan = [-float('inf')] * 2

    def detect_tags(self, gray, eye, now, *, allow_native=True):
        """Search locally and verify coarse full-view proposals on native pixels."""
        regions = {idx: row for idx, row in self.marker_regions[eye].items() if now - row[0] < .6}
        height, width = gray.shape
        found = {}

        def search_region(corners):
            pixels = np.asarray(corners)
            padding = max(32, int(np.ptp(pixels, axis=0).max()))
            x0, y0 = np.maximum(pixels.min(axis=0).astype(int) - padding, 0)
            x1, y1 = np.minimum(np.ceil(pixels.max(axis=0)).astype(int) + padding, [width, height])
            for tag in detect_marker(gray[y0:y1, x0:x1], refine=True):
                found.setdefault(tag['id'], dict(tag, corners_px=(np.asarray(tag['corners_px']) + [x0, y0]).tolist()))

        for idx, (_, corners) in regions.items():
            if idx not in found:
                search_region(corners)
        if width > 960 and now - self.quick_marker_scan[eye] >= (.35 if found else .14):
            small = cv2.resize(gray, (960, round(height * 960 / width)), interpolation=cv2.INTER_AREA)
            scale = np.array([width / small.shape[1], height / small.shape[0]])
            for proposal in detect_marker(small, refine=True):
                if proposal['id'] not in found:
                    search_region((np.asarray(proposal['corners_px']) + .5) * scale - .5)
            self.quick_marker_scan[eye] = now

        # Periodic native scans still recover tags too small for the coarse image.
        interval = .70 if width > 960 else (.35 if found else .10)
        if allow_native and now - self.full_marker_scan[eye] >= interval:
            for tag in detect_marker(gray, refine=True):
                found.setdefault(tag['id'], tag)
            self.full_marker_scan[eye] = now
        regions.update({idx: (now, tag['corners_px']) for idx, tag in found.items()})
        self.marker_regions[eye] = regions
        return list(found.values())

    def anchor_from_exo(self, exo, *, follow=False):
        if not exo or not exo['calibrated']:
            return False
        role = exo.get('role')
        previous = self.exo_anchors.get(role)
        current = exo['anchor_id']
        self.exo_anchors[role] = current
        changed = follow and previous is not None and current != previous
        if changed:
            # Background points were tied to the previous table observation.
            self.scene = None
            self.reset_temporal()
        replace = changed and self.anchor and self.anchor.get('exo_anchor_id') == previous
        if self.anchor is None or replace:
            self.anchor = dict(kind='table', source='fixed_exo_table', device_ns=None,
                               axes='x_right_y_up_z_out_of_board',
                               exo_anchor_id=exo['anchor_id'], exo_profile=exo['profile'],
                               T_world_from_exo=exo['T_world_from_camera'])
            if 'profileDigest' in exo:
                self.anchor.update(exo_role=exo['role'], exo_source_id=exo['source_id'],
                                   exo_profile_digest=exo['profileDigest'], exo_model='monocular',
                                   exo_board_rms_px=exo['boardRmsPx'])
        return changed

    def locate(self, pair, reported, transforms, identity, now, *, frame=None, board_preview=False,
               camera_only=False, diagnostics=None, tag_worker=None, anchor_ready=True):
        """anchor_ready=False: this exposure precedes the recording's first decodable keyframe, so it
        may be shown and logged but never becomes the recording anchor (it could not be re-checked)."""
        diagnostics = {} if diagnostics is None else diagnostics
        started = time.perf_counter()
        profile_inputs = (reported, transforms, identity)
        profile = self.profile
        if self.profile_inputs != profile_inputs:
            profile = head.device_profile(*profile_inputs)
            self.profile_inputs = deepcopy(profile_inputs)
        changed = not self.profile or profile['calibration_id'] != self.profile['calibration_id']
        if changed:
            same_optics = self.profile is not None and self.optics(profile) == self.optics(self.profile)
            self.profile = profile
            if not same_optics:
                normalized = dict(reported={f'/ego/camera/{c["frame_id"][-1]}/intrinsics': c
                                            for c in reported.values() if c.get('frame_id') in ('cam0', 'cam1')})
                ext = np.asarray(profile['T_cam0_from_cam1'])
                normalized['reported_transforms'] = {'/ego/camera/1/extrinsics': dict(
                    parent_frame_id='cam0', child_frame_id='cam1', translation=ext[:3, 3].tolist(),
                    rotation=list(matrix_to_quaternion_xyzw(ext[:3, :3])))}
                self.calibration = normalized
                if self.cam0_anchor_optics is None:
                    self.scene = None
                self.board = self.board_fast = None
            self.reset_temporal()
        images = [p['rgb'] for p in pair]
        for image, eye in zip(images, ('eye_a', 'eye_b')):
            if list(image.shape[1::-1]) != profile[eye]['image_size']:
                raise ValueError('Ego 图像分辨率与当前设备内参不一致')
        grays = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in images]
        diagnostics['preparationMs'] = (time.perf_counter() - started) * 1000
        table = self.config['origin'] == 'table'
        camera_only = camera_only or self.config['origin'] == 'camera'
        a, b = pair

        def read_tags():
            tag_started = time.perf_counter()
            native_eye = min(range(2), key=self.full_marker_scan.__getitem__)
            tags = [self.detect_tags(gray, eye, now, allow_native=gray.shape[1] <= 960 or eye == native_eye)
                    for eye, gray in enumerate(grays)]
            return tags, (time.perf_counter() - tag_started) * 1000

        # Board localization and wrist tag decoding use the same immutable images.
        future_tags = tag_worker.submit(read_tags) if tag_worker is not None and frame is not None else None
        pose = None
        try:
            if not camera_only:
                if self.cam0_anchor_optics is not None and self.cam0_anchor_optics != self.optics(profile):
                    raise ValueError('Ego 相机参数已变化，当前位姿未知；保留录制原点')
                if self.scene is None:
                    self.scene = world_frame.SceneReference(self.calibration, live=True)
                if table:
                    board_started = time.perf_counter()
                    pose = self.table_pose(grays, now, a['device_ns'], board_preview, diagnostics)
                    diagnostics['boardMs'] = (time.perf_counter() - board_started) * 1000
        finally:
            if frame is not None:
                tags, diagnostics['wristTagMs'] = future_tags.result() if future_tags is not None else read_tags()
                frame.update(grays=grays, tags=tags, calibration=self.calibration, profile=profile)
        if camera_only:
            return None, grays
        scene_started = time.perf_counter()
        if table and pose is None and self.scene.anchor is None:
            if self.anchor is None:
                return None, grays
            reason = (self.board_measurement or {}).get('reason')
            raise ValueError(reason or '等待 Ego 双目看到同一块固定桌面板')

        # Background tracking uses only CAM0 after the stereo reference is built.
        def scene_gray(gray):
            height, width = gray.shape
            if width <= 960:
                return gray
            return cv2.resize(gray, (960, round(height * 960 / width)), interpolation=cv2.INTER_AREA)

        left = scene_gray(grays[0])
        needs_reference = self.scene.anchor is None and (not table or now - self.last_background_seed >= .65)
        right = scene_gray(grays[1]) if needs_reference else None
        detections = None
        if frame is not None:
            scale = np.asarray(left.shape[::-1]) / np.asarray(grays[0].shape[::-1])
            detections = [dict(tag, corners_px=((np.asarray(tag['corners_px']) + .5) * scale - .5).tolist())
                          for tag in tags[0]]
        if now - self.last_scene_time > .35:
            self.scene.tracks = None
        self.last_scene_time = now
        key = dict(device_ns=a['device_ns'], stereo_delta_ms=abs(a['device_ns'] - b['device_ns']) / 1e6)
        if self.config['origin'] == 'cam0':
            if self.scene.anchor is None and not anchor_ready:
                raise ValueError('等待录制原片的首个关键帧后锁定 CAM0')
            pose = self.scene.locate(None, key, left, right=right, observations=detections)
            diagnostics['sceneDecision'] = 'located' if pose is not None else 'insufficient_background'
            if pose is None:
                raise ValueError('静态背景特征不足或不一致；当前位姿未知' if self.anchor else
                                 '等待可靠的双目静态背景来锁定 CAM0')
        else:
            if pose is not None and needs_reference:
                self.last_background_seed = now
                self.scene.locate(None, key, left, anchor_pose=pose, right=right, observations=detections)
            if pose is None:
                pose = self.scene.locate(None, key, left, observations=detections)
                diagnostics['sceneDecision'] = 'located' if pose is not None else 'insufficient_background'
            if pose is None:
                reason = (self.board_measurement or {}).get('reason')
                raise ValueError(reason or '等待 Ego 双目看到同一块固定桌面板')
        diagnostics['sceneMs'] = (time.perf_counter() - scene_started) * 1000
        if self.anchor is None and anchor_ready and (not table or pose.get('source') == BOARD_SOURCE):
            if not table:
                self.cam0_anchor_optics = self.optics(profile)
            self.anchor = dict(kind=self.config['origin'], device_ns=str(a['device_ns']),
                               source=pose['source'], camera_calibration_id=profile['calibration_id'],
                               axes='x_right_y_up_z_out_of_board' if self.config['origin'] == 'table'
                               else 'cam0_optical_x_right_y_down_z_forward',
                               cameraFromWorld=pose)
        return pose, grays

    def table_pose(self, grays, now, device_ns, preview=False, diagnostics=None):
        diagnostics = {} if diagnostics is None else diagnostics
        # Rescan tag IDs periodically. In between, verify tracked corners in both
        # eyes with the same stereo pose/metric checks as a newly detected board.
        elapsed = now - self.last_board_probe
        redetect = elapsed >= (.45 if self.board_motion else .10)
        if not redetect and self.board_motion is None:
            diagnostics['boardDecision'] = 'awaiting_redetection'
            return None
        lenses = [self.profile[eye] for eye in ('eye_a', 'eye_b')]
        if self.board is None:
            maps, eyes = zip(*(head.rectified_view(lens) for lens in lenses))
            self.board = (maps, dict(self.profile, eye_a=eyes[0], eye_b=eyes[1]), [{}, {}])
            if any(gray.shape[1] > 960 for gray in grays):
                reduced = []
                for gray, lens in zip(grays, lenses):
                    h, w = gray.shape
                    shape = (round(h * 960 / w), 960) if w > 960 else (h, w)
                    reduced.append(dict(lens, image_size=list(shape[::-1]),
                                        K=scaled_native_intrinsics(lens, shape).tolist()))
                fast_maps, fast_eyes = zip(*(head.rectified_view(lens) for lens in reduced))
                self.board_fast = (fast_maps, fast_eyes, [{}, {}], reduced)
        maps, rectified, regions = self.board
        square = self.config['square_mm']

        def estimate(observations):
            started = time.perf_counter()
            try:
                return head.estimate(observations, rectified, square, reject_outliers=True)
            finally:
                diagnostics['boardSolveMs'] = diagnostics.get('boardSolveMs', 0.) + (time.perf_counter() - started) * 1000

        moved = None
        small = [cv2.resize(gray, (960, round(gray.shape[0] * 960 / gray.shape[1])), interpolation=cv2.INTER_AREA)
                 if gray.shape[1] > 960 else gray for gray in grays]
        eye_models = [rectified[eye] for eye in ('eye_a', 'eye_b')]
        if not redetect:
            past_device_ns, past_images, past_corners = self.board_motion
            diagnostics['boardFlow'] = 'exposure_gap'
            if 0 < device_ns - past_device_ns <= 280_000_000:
                try:
                    flow_started = time.perf_counter()
                    moved = [track_board_corners(old, gray, corners)
                             for old, gray, corners in zip(past_images, small, past_corners)]
                    diagnostics['boardFlowMs'] = (time.perf_counter() - flow_started) * 1000
                    diagnostics['boardFlow'] = 'too_few_shared_corners'
                    if len(moved[0].keys() & moved[1].keys()) >= 10:
                        diagnostics['boardFlow'] = 'geometry_rejected'
                        obs = [rectify_board_corners(points, gray.shape, native, lens)
                               for points, gray, native, lens in zip(moved, small, lenses, eye_models)]
                        fit = estimate(obs)
                        self.board_motion = device_ns, small, moved
                        diagnostics.update(boardFlow='accepted', boardDecision='optical_flow')
                        return self.board_pose_record(obs, fit, 'optical_flow')
                except (ValueError, cv2.error) as error:
                    diagnostics['boardFlowError'] = str(error)
            self.board_motion = None
            diagnostics['boardDecision'] = 'awaiting_redetection'
            if elapsed < .10:
                return None
        self.last_board_probe = now
        detection_started = time.perf_counter()
        def scan(images, mappings, models, areas, native_lenses):
            readings = [head.observe_board(gray, mapping, eye, square, area, preview, native_lens=native)
                        for gray, mapping, eye, area, native in zip(images, mappings, models, areas, native_lenses)]
            return tuple(zip(*readings))

        if self.board_fast is None:
            obs, self.board_previews = scan(grays, maps, eye_models, regions, lenses)
        else:
            fast_maps, fast_models, fast_regions, fast_lenses = self.board_fast
            obs, self.board_previews = scan(small, fast_maps, fast_models, fast_regions, fast_lenses)
            for row, fast, full in zip(obs, fast_models, eye_models):
                # Use the original rectified optical coordinates and error limits in the fit.
                original_pixels = np.asarray(full['K']) @ np.linalg.inv(np.asarray(fast['K']))
                row['board'] = {idx: (original_pixels @ [*point, 1.])[:2].tolist()
                                for idx, point in row['board'].items()}
            shared = len(obs[0]['board'].keys() & obs[1]['board'].keys())
            if (shared < 8 or (self.board_measurement or {}).get('reason')) and now - self.last_full_board_probe >= .85:
                self.last_full_board_probe = now
                full_obs, full_previews = scan(grays, maps, eye_models, regions, lenses)
                full_shared = len(full_obs[0]['board'].keys() & full_obs[1]['board'].keys())
                if full_shared >= shared:
                    obs, self.board_previews = full_obs, full_previews
        diagnostics['boardDetectionMs'] = (time.perf_counter() - detection_started) * 1000
        first, second = (eye['board'] for eye in obs)
        common = len(first.keys() & second.keys())
        diagnostics['boardCorners'] = [len(first), len(second), common]
        self.board_motion = None
        try:
            fit = estimate(obs)
        except (ValueError, cv2.error) as error:
            diagnostics['boardDecision'] = 'too_few_shared_corners' if common < 8 else 'geometry_rejected'
            diagnostics['boardError'] = str(error)
            reason = str(error) if first or second else '两眼均未识别 ChArUco 板，请让整块 8×5 板清晰入镜'
            self.board_measurement = dict(corners_by_eye=[len(first), len(second)],
                                          common_corners=len(first.keys() & second.keys()), reason=reason)
            return None
        if len(obs[0]['board'].keys() & obs[1]['board'].keys()) >= 10:
            native_points = [native_board_corners(eye['board'], gray.shape, native, lens)
                             for eye, gray, native, lens in zip(obs, small, lenses, eye_models)]
            self.board_motion = device_ns, small, native_points
        diagnostics['boardDecision'] = 'detected'
        return self.board_pose_record(obs, fit, 'detected')

    def board_pose_record(self, observations, fit, measurement):
        first, second = (eye['board'] for eye in observations)
        self.board_measurement = dict(corners_by_eye=[len(first), len(second)],
                                      common_corners=len(first.keys() & second.keys()), reason=None,
                                      measurement=measurement)
        t = inverse(np.asarray(fit['T_world_from_cam0']))
        return dict(world_frame.pose(t[:3, :3], t[:3, 3], BOARD_SOURCE),
                    quality=fit['quality'], common_board_corners=fit['common_board_corners'],
                    board_measurement=measurement)


def scaled_native_intrinsics(native, shape):
    w, h = native['image_size']
    sx, sy = shape[1] / w, shape[0] / h
    image_scale = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1.]])
    return image_scale @ native['K']


def native_board_corners(rectified, shape, native, lens):
    points = np.array(list(rectified.values()), dtype=np.float64).reshape(-1, 1, 2)
    rays = cv2.perspectiveTransform(points, np.linalg.inv(np.asarray(lens['K'])))
    pixels = cv2.fisheye.distortPoints(rays, scaled_native_intrinsics(native, shape), np.asarray(native['D']))
    return dict(zip(rectified, pixels.reshape(-1, 2)))


def rectify_board_corners(corners, shape, native, lens):
    points = np.array(list(corners.values()), dtype=np.float64).reshape(-1, 1, 2)
    pixels = cv2.fisheye.undistortPoints(points, scaled_native_intrinsics(native, shape),
                                        np.asarray(native['D']), P=np.asarray(lens['K']))
    return dict(board=dict(zip(corners, pixels.reshape(-1, 2))))


def track_board_corners(old, gray, corners):
    # Skip points near the image boundary, including rays rectified out of view.
    rows = [(idx, p) for idx, p in corners.items()
            if np.isfinite(p).all() and np.all(p >= 8) and np.all(p < np.asarray(old.shape[::-1]) - 8)]
    if len(rows) < 10:
        return {}
    previous = np.array([p for _, p in rows], dtype=np.float32).reshape(-1, 1, 2)
    # At pyramid level 2, a 17 px window needs 34 input pixels of support.
    padding = 56
    low = np.maximum(np.floor(previous.min(axis=(0, 1))).astype(int) - padding, 0)
    high = np.minimum(np.ceil(previous.max(axis=(0, 1))).astype(int) + padding + 1, old.shape[::-1])
    x0, y0 = low
    x1, y1 = high
    old_roi, gray_roi = old[y0:y1, x0:x1], gray[y0:y1, x0:x1]
    previous -= low.astype(np.float32)
    current, forward, _ = cv2.calcOpticalFlowPyrLK(old_roi, gray_roi, previous, None, winSize=(17, 17), maxLevel=2)
    if current is None:
        return {}
    usable = forward.ravel().astype(bool) & np.isfinite(current.reshape(-1, 2)).all(axis=1)
    keep = np.flatnonzero(usable)
    if len(keep) < 10:
        return {}
    checked = current[keep]
    back, backward, _ = cv2.calcOpticalFlowPyrLK(gray_roi, old_roi, checked, None, winSize=(17, 17), maxLevel=2)
    if back is None:
        return {}
    errors = np.linalg.norm((back - previous[keep]).reshape(-1, 2), axis=1)
    inside = ((checked.reshape(-1, 2) >= 8) & (checked.reshape(-1, 2) < (high - low) - 8)).all(axis=1)
    return {rows[index][0]: point + low for index, point, ok, error, in_frame in
            zip(keep, checked.reshape(-1, 2), backward.ravel(), errors, inside)
            if ok and in_frame and error <= .7}


def background_signature(grays):
    """Low-resolution gradient patches for conservative stationary-camera preview."""
    return [cv2.Laplacian(cv2.resize(gray, (192, 108), interpolation=cv2.INTER_AREA), cv2.CV_32F)
            for gray in grays]


def stationary_background(reference, current):
    # A majority of widely distributed, textured patches must match in BOTH eyes at zero shift.
    for old, new in zip(reference, current, strict=True):
        matched = set()
        for row in range(3):
            for col in range(4):
                patch = np.s_[36*row:36*(row+1), 48*col:48*(col+1)]
                a, b = old[patch].ravel(), new[patch].ravel()
                denom = np.linalg.norm(a) * np.linalg.norm(b)
                if denom >= 64 * len(a) and np.dot(a, b) >= .98 * denom:
                    matched.add((row, col))
        if len(matched) < 7 or len({row for row, _ in matched}) < 3 or len({col for _, col in matched}) < 3:
            return False
    return True


def paired_hands(frame, layouts, skeletons, host_ns):
    left, right = frame['grays']
    wrists = world_frame.locate_wrists(left, frame['calibration'], layouts, right, observations=frame['tags'],
                                       right_mono=True)
    skeleton_by_side = {}
    for side in layouts:
        if not wrists.get(side, {}).get('cameraFromWrist'):
            continue
        try:
            # The EXO-to-glove correction applies only to the EXO path.
            skeleton_by_side[side], _ = pair_skeleton(
                skeletons, host_ns, dict(glove_time_offset_ms=0, max_pair_delta_ms=50., hand_side=side))
        except ValueError:
            pass
    return wrists, skeleton_by_side


def exo_view(sources, state, config):
    """Only attach a fixed pose to a matching, currently observed, calibrated EXO."""
    if config['mode'] != 'ego_exo':
        return None
    world_config = state.get('config', {})
    role = world_config.get('camera', 'exo1')
    available = [key for key, value in sources.items() if value.get('ready')]
    source = sources.get(role, {})
    online = role in available
    anchor = state.get('table_anchor')
    packed = online and source.get('shape') == world_config.get('exo_layout', {}).get('frame_size')
    compatible = bool(packed and anchor and world_config.get('table_confirmed') and
                      source.get('id') == anchor.get('source_id') and
                      abs(config['square_mm'] - anchor.get('table_square_mm', 0)) < 1e-6)
    fixed_pose = anchor['T_world_from_camera'] if compatible and config['origin'] == 'table' else None
    result = dict(role=role, online=online, available_views=available, calibrated=bool(fixed_pose),
                  T_world_from_camera=fixed_pose, source_id=source.get('id'),
                  split=packed)
    if fixed_pose:
        result.update(anchor_id=str(anchor['locked_host_ns']), profile=anchor['profile'])
        if state.get('available') and state.get('skeleton'):
            result['hand'] = dict(side=world_config['hand_side'], skeleton=state['skeleton'],
                                  mount_quality=state.get('mount_quality'), source='exo_stereo',
                                  host_ns=state.get('camera_host_ns'))
    return result


class RecordingWorld:
    def __init__(self, app, square_mm):
        self.app = app
        self.lock = threading.RLock()
        self.locator = EgoLocator(options(AUTOMATIC_SETTINGS, square_mm))
        self.result = {}
        self.wrist_frame = None
        self.mono_state = None
        self.wrist_revision = 0
        self.exo_revision = 0
        self.last_poll = -float('inf')
        self.last_camera_poll = -float('inf')
        self.last_board_preview = -float('inf')
        self.session_id = None
        self.thread = threading.Thread(target=self.run, name='ego-recording-world', daemon=True)
        self.thread.start()

    def configure(self, value, *, reset=False, starting=False):
        with self.app.devices.lock, self.lock:
            if self.app.devices.session:
                raise ValueError('录制中使用已选原点，停止后可再调整')
            config = options(AUTOMATIC_SETTINGS if value == {} else value, self.locator.config['square_mm'])
            # A session's CAM0 anchor must be captured after its raw streams open.
            if starting or reset or config != self.locator.config:
                self.locator = EgoLocator(config)
                self.result = {}
                self.session_id = None
            if reset:
                self.last_poll = time.monotonic()
            if starting and config['mode'] == 'ego_exo' and config['origin'] == 'table':
                return dict(config, mono_exo_profiles=deepcopy(self.app.config.get(exo_station.LIVE_PROFILE_KEY, {})))
            return dict(config)

    def set_table_square(self, square):
        with self.lock:
            config = self.locator.config
            if config['square_mm'] == square:
                return
            config = options(dict(config, square_mm=square), square)
            if config['origin'] == 'table':
                self.locator = EgoLocator(config)
                self.result = {}
            else:
                self.locator.config = config

    def board_preview(self, eye):
        with self.lock:
            now = self.last_poll = self.last_board_preview = time.monotonic()
            if self.locator.config['origin'] == 'table' and now - self.locator.last_board_probe < .8:
                return self.locator.board_previews[eye]
        return None

    def snapshot(self, view='world'):
        with self.app.devices.lock, self.lock:
            now = time.monotonic()
            if view == 'world':
                self.last_poll = now
            elif view == 'camera':
                self.last_camera_poll = now
            state = dict(self.result, schema=STATE_SCHEMA, config=self.locator.config, anchor=self.locator.anchor)
            session = self.app.devices.session
            session = session if session and session.metadata.get('recording_world') else None
            mono_views, candidates = self._mono_observation(self.locator, session, state.get('exo'))
            state.update(exoMono=mono_views, exoHands=recording_mono_exo.select_hands(candidates))
            if now - self.locator.last_board_probe < .8:
                state['board'] = self.locator.board_measurement
        age = (time.monotonic_ns() - state.get('camera_mono_ns', 0)) / 1e6
        state['frame_age_ms'] = max(0., age) if state.get('camera_mono_ns') else None
        if age > FRESH_MS and (state.get('cameraFromWorld') or state.get('cameraHands')):
            reason = state.get('reason') or 'Ego 定位帧已过期'
            state.update(status='unknown', reason=reason, cameraFromWorld=None, geometry=None,
                         hands={}, cameraHands={}, previewHands={})
        now_ns = time.monotonic_ns()
        if state.get('exoHands'):
            state['exoHands'] = {side: hand for side, hand in state['exoHands'].items()
                                 if now_ns - hand['mono_ns'] < recording_mono_exo.FRESH_NS}
        return state

    def wrist_editor_frame(self):
        with self.lock:
            self.last_camera_poll = time.monotonic()
            frame = self.wrist_frame
        if not frame or (time.monotonic_ns() - frame['pair'][0]['host_mono_ns']) / 1e6 > FRESH_MS:
            return None
        return frame

    def wrist_profile_changed(self):
        with self.lock:
            self.wrist_revision += 1

    def exo_profile_changed(self):
        with self.lock:
            self.exo_revision += 1

    def wrist_layouts(self, session):
        if session:
            profile = wrist_profiles.resolve(session.path, root=self.app.root)
            layouts = session.metadata.get('wristMarkerLayouts', {})
            if profile:
                layouts = {**layouts, **wrist_profiles.layouts(profile)}
        else:
            layouts = wrist_profiles.station_layouts(self.app.root)
        if not layouts and marker_layout.layout_path(self.app.root).is_file():
            layout = marker_layout.load_layout(self.app.root)
            layouts = {'left': {'frame': layout['frame'], 'markers': layout['markers']}}
        return layouts

    def _mono_key(self, locator, session):
        return (locator, session, self.wrist_revision if session is None else None,
                self.exo_revision if session is None else None)

    def _mono_observation(self, locator, session, legacy_exo=None):
        with self.lock:
            state = self.mono_state
            if state is None or state[0] != self._mono_key(locator, session):
                return {}, {}
            _, views, candidates = state
        if legacy_exo and legacy_exo['split']:
            role = legacy_exo['role']
            return ({key: view for key, view in views.items() if key != role},
                    {side: [hand for hand in hands if hand['role'] != role]
                     for side, hands in candidates.items()})
        return views, candidates

    def run_mono(self):
        dev = self.app.devices
        mono = recording_mono_exo.LiveMonoExo()
        last_key, last_bindings = None, None
        layouts, records, last_layout_time = {}, {}, -float('inf')
        with mono.pool:
            while not dev.stop.wait(PERIOD_S):
                now = time.monotonic()
                with dev.lock, self.lock:
                    session = dev.session if dev.session and dev.session.metadata.get('recording_world') else None
                    locator = self.locator
                    mode, config = dev.state['mode'], locator.config
                    if (mode != 'live' or config['mode'] != 'ego_exo' or config['origin'] != 'table'
                            or not session and now - self.last_poll > VIEW_LEASE_S):
                        self.mono_state = None
                        continue
                    key = self._mono_key(locator, session)
                    feeds = dict(dev.exo.feeds)
                    skeletons = list(dev.skeleton_history)
                    bindings = deepcopy(session.metadata['recording_world'].get('mono_exo_profiles', {}) if session else
                                        self.app.config.get(exo_station.LIVE_PROFILE_KEY, {}))
                key_changed = key != last_key
                if key_changed or last_bindings != bindings:
                    records = exo_station.live_records(self.app, bindings)
                    last_bindings = bindings
                if key_changed or (session is None and now - last_layout_time > 2):
                    try:
                        layouts = self.wrist_layouts(session)
                    except (ValueError, OSError, KeyError):
                        layouts = {}
                    last_layout_time = now
                last_key = key
                views, candidates = mono.poll(feeds, bindings, records, config['square_mm'], key[:2],
                                              layouts, key[2], skeletons, session.start_mono_ns if session else 0)
                with dev.lock, self.lock:
                    active = dev.session if dev.session and dev.session.metadata.get('recording_world') else None
                    if key == self._mono_key(self.locator, active) and dev.state['mode'] == 'live':
                        self.mono_state = key, views, candidates

    def run(self):
        self.mono_thread = threading.Thread(target=self.run_mono, name='ego-exo-observations', daemon=True)
        self.mono_thread.start()
        try:
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix='ego-wrist-tags') as tag_worker:
                self._run(tag_worker)
        finally:
            self.mono_thread.join(timeout=2)

    def _run(self, tag_worker):
        dev = self.app.devices
        last_context = sample_key = last_wrist_revision = last_camera_stream = None
        last_inputs = None
        last_world_preview = None
        last_layout_time = -float('inf')
        optics_key = stereo_profile = optics_error = None
        last_optics_check = -float('inf')
        saved_anchor = None
        layouts = {}
        last_mono_sample = ()
        next_update = time.monotonic()
        while not dev.stop.wait(max(0., next_update - time.monotonic())):
            now = time.monotonic()
            next_update = now + PERIOD_S
            if not dev.session and now - max(self.last_poll, self.last_camera_poll) > VIEW_LEASE_S:
                continue
            with dev.lock:
                session = dev.session if dev.session and dev.session.metadata.get('recording_world') else None
                mode = dev.state['mode']
                generation = dev.serial_generation['camera']
                histories = [list(h) for h in dev.world_camera_history]
                camera_state = dev.state.get('camera', {})
                video_faults = [camera_state.get(f'cam{eye}_video_fault') for eye in range(2)]
                reported, transforms, identity = deepcopy((dev.calibration, dev.transforms, dev.identity))
                skeletons = list(dev.skeleton_history)
                keyframes = getattr(dev, 'camera_keyframes', None)
                keyframes = None if keyframes is None else [list(rows) for rows in keyframes]
            with self.lock:
                want_world = self.locator.config['origin'] != 'camera' and (bool(session) or now - self.last_poll <= VIEW_LEASE_S)
                if not session and not want_world and now - self.last_camera_poll > VIEW_LEASE_S:
                    continue
                locator = self.locator
                wrist_revision = self.wrist_revision if session is None else None
                want_board_preview = now - self.last_board_preview < .8
                if session:
                    self.session_id = session.id
                elif self.session_id is not None:
                    self.locator = locator = EgoLocator(locator.config)
                    self.result = {}
                    self.session_id = None
            config = locator.config
            context = (locator, session)
            if context != last_context or wrist_revision != last_wrist_revision or (session is None and now - last_layout_time > 2):
                try:
                    layouts = self.wrist_layouts(session)
                except (ValueError, OSError, KeyError):
                    layouts = {}
                last_layout_time, last_wrist_revision = now, wrist_revision
            if context != last_context:
                sample_key, last_inputs, saved_anchor = None, None, None
                last_world_preview = None
                last_mono_sample = ()
                camera_locator = EgoLocator(config)
                last_context = context
            # Use the same calibrated optics as the wrist editor. During capture
            # the recording's binding takes precedence over the station's latest.
            serial = head_stereo_profiles.profile_serial(identity)
            key = (generation, serial, session.id if session else None)
            if key != optics_key or (now - last_optics_check >= 1 and (not session or not stereo_profile)):
                optics_key, last_optics_check = key, now
                try:
                    if session:
                        binding = head_stereo_profiles.resolve(session.id)
                        stereo_profile = binding['body'] if binding else None
                    else:
                        stereo_profile = head_stereo_profiles.latest(serial) if serial else None
                    optics_error = None
                except (ValueError, KeyError, OSError) as exc:
                    stereo_profile, optics_error = None, str(exc)
            camera_stream = (generation, identity.get('boot_unix_seconds'))
            if camera_stream != last_camera_stream:
                locator.reset_temporal()
                camera_locator.reset_temporal()
                last_world_preview = None
                last_camera_stream = camera_stream
            exo, mono_views, candidates = None, {}, {}
            if mode == 'live' and want_world and config['mode'] == 'ego_exo':
                with dev.lock:
                    sources = dev.exo.state()
                bindings = (session.metadata['recording_world'].get('mono_exo_profiles', {}) if session else
                            self.app.config.get(exo_station.LIVE_PROFILE_KEY, {}))
                fixed, explicit_mono = {}, False
                if sources:
                    try:
                        tracker = self.app.world_space()
                        with tracker.lock:
                            settings = dict(tracker.config)
                        role = settings['camera']
                        source = sources.get(role, {})
                        explicit_mono = bool(source.get('id') and bindings.get(role, {}).get('source_id') == source['id'])
                        fixed = dict(config=settings)
                        if (not explicit_mono and source.get('ready') and
                                source.get('shape') == settings['exo_layout']['frame_size']):
                            fixed = tracker.snapshot(observation_only=True)
                    except (ValueError, OSError, KeyError):
                        pass
                exo = exo_view(sources, fixed, config)
                if explicit_mono:
                    exo['split'] = False
                locator.anchor_from_exo(exo)
                if config['origin'] == 'table':
                    mono_views, candidates = self._mono_observation(locator, session, exo)
                    for view in mono_views.values():
                        if locator.anchor_from_exo(view, follow=session is None):
                            sample_key = None
                            last_world_preview = None
            exo_hands = recording_mono_exo.select_hands(candidates)
            mono_sample = tuple((side, hand['role'], hand['mono_ns']) for side, hand in sorted(exo_hands.items()))
            updates = dict(exo=exo, exoMono=mono_views, exoHands=exo_hands)
            result = dict(status='unknown', reason='等待 Ego 双目画面', cameraFromWorld=None, geometry=None,
                          hands={}, cameraHands={}, camera_generation=generation,
                          camera_boot=camera_stream[1], wrist_revision=wrist_revision)
            stamp, device_ns = None, None
            pose_started = time.perf_counter()
            diagnostics = {}
            editor_frame = None
            frame = {}
            world_from_cam0 = None
            inputs = (generation, reported, transforms, identity, wrist_revision, want_world,
                      stereo_profile and stereo_profile['sha256'], optics_error)
            try:
                if mode != 'live':
                    raise ValueError('返回实时模式后可定位')
                selection_ns = time.monotonic_ns()
                selected = head.select_pair(histories, generation, selection_ns)
                a, b = selected
                stamp = a['host_mono_ns']
                diagnostics['inputAgeMs'] = (selection_ns - stamp) / 1e6
                diagnostics['pairSkewMs'] = abs(a['device_ns'] - b['device_ns']) / 1e6
                diagnostics['decodedFrameIndex'] = [a.get('decoded_index'), b.get('decoded_index')]
                device_ns = str(a['device_ns'])
                token = (generation, device_ns)
                if token == sample_key and inputs == last_inputs:
                    with dev.lock, self.lock:
                        if self.locator is locator:
                            self.result = dict(self.result, **updates)
                            if session and dev.session is session:
                                try:
                                    saved_anchor = self.write_anchor(session, locator, saved_anchor)
                                    if mono_sample != last_mono_sample:
                                        self.write_sample(session, self.result, None, None, exo_hands)
                                        last_mono_sample = mono_sample
                                except (OSError, ValueError) as exc:
                                    self.result['recording_error'] = str(exc)
                    continue
                # Do not let a pre-recording frame masquerade as a recorded sample.
                if session and stamp < session.start_mono_ns:
                    continue
                sample_key, last_inputs = token, inputs
                result.update(camera_mono_ns=stamp, device_ns=device_ns)
                if not session:
                    editor_frame = dict(pair=selected, generation=generation, reported=reported,
                                        transforms=transforms, identity=identity, skeletons=skeletons, world=None)
                frame = editor_frame if editor_frame is not None else {}
                tracker = locator if want_world else camera_locator
                anchor_ready = session is None or recorded_keyframe_ready(keyframes, selected, session.id)
                if not anchor_ready:
                    diagnostics['anchorDeferred'] = 'before_first_recorded_keyframe'
                if optics_error:
                    raise ValueError(optics_error)
                if stereo_profile:
                    calibrated = head_stereo_profiles.apply_profile(
                        dict(reported=reported, reported_transforms=transforms, camera_identity=identity), stereo_profile)
                    reported, transforms = calibrated['reported'], calibrated['reported_transforms']
                pose, _ = tracker.locate(selected, reported, transforms, identity, now,
                                         frame=frame if layouts else None, board_preview=want_board_preview,
                                         camera_only=not want_world, diagnostics=diagnostics,
                                         tag_worker=tag_worker, anchor_ready=anchor_ready)
                if pose is not None:
                    world_from_cam0 = inverse(live_alignment._matrix(pose))
                    result.update(status='located', reason=None, cameraFromWorld=pose,
                                  geometry=head.pose_geometry(world_from_cam0, locator.profile))
                    if editor_frame is not None:
                        editor_frame.update(world=world_from_cam0.tolist(), origin=config['origin'],
                                            anchor=(locator.anchor or {}).get('device_ns') or (locator.anchor or {}).get('exo_anchor_id'))
                else:
                    board = tracker.board_measurement or {}
                    result.update(status='camera', reason=board.get('reason') if want_world else None)
            except (ValueError, KeyError, TypeError, cv2.error, np.linalg.LinAlgError) as exc:
                result['reason'] = str(exc)
                diagnostics['failure'] = 'localization' if stamp else 'input'
                if stamp is None and mode == 'live':
                    diagnostics['inputError'] = str(exc)
                    if any(video_faults):
                        diagnostics['videoFaults'] = video_faults
                        result['reason'] = 'Ego 视频暂不可用：' + '；'.join(dict.fromkeys(filter(None, video_faults)))
                if not stamp and histories[0]:
                    latest = histories[0][-1]
                    if latest['generation'] == generation and (not session or latest['host_mono_ns'] >= session.start_mono_ns):
                        stamp, device_ns = latest['host_mono_ns'], str(latest['device_ns'])
                # A previously processed exposure is never logged as a new lost exposure.
                if stamp and (generation, device_ns) == sample_key and not result.get('device_ns'):
                    stamp, device_ns = None, None
                elif stamp:
                    sample_key, last_inputs = (generation, device_ns), inputs
            wrist_started = time.perf_counter()
            if frame.get('tags') is not None:
                profile = frame['profile']
                result['cameraViews'] = [profile['eye_a'], dict(profile['eye_b'], fromCam0=profile['T_b_from_a'])]
                if world_from_cam0 is not None:
                    last_world_preview = (stamp, profile['calibration_id'], world_from_cam0,
                                          background_signature(frame['grays']))
                try:
                    wrists, skeleton_by_side = paired_hands(frame, layouts, skeletons, a['host_ns'])
                    result['cameraHands'] = live_alignment.place_hands(wrists, layouts, skeleton_by_side, np.eye(4))
                    for side, hand in result['cameraHands'].items():
                        if not hand.get('wrist'):
                            ids = {row['idx'] for row in layouts[side]['markers']}
                            hand['imageTagsByEye'] = [
                                [(np.asarray(tag['corners_px']).reshape(4, 2) / gray.shape[1::-1]).round(5).tolist()
                                 for tag in tags if tag['id'] in ids]
                                for gray, tags in zip(frame['grays'], frame['tags'])]
                    if world_from_cam0 is not None:
                        result['hands'] = live_alignment.place_hands(wrists, layouts, skeleton_by_side, world_from_cam0)
                    elif want_world and last_world_preview is not None and any(
                            row.get('wrist') for row in result['cameraHands'].values()):
                        previous_stamp, previous_profile, preview_transform, signature = last_world_preview
                        if (profile['calibration_id'] == previous_profile and 0 < stamp - previous_stamp < STATIONARY_PREVIEW_NS
                                and stationary_background(signature, background_signature(frame['grays']))):
                            result['previewHands'] = live_alignment.place_hands(wrists, layouts, skeleton_by_side, preview_transform)
                except (ValueError, KeyError, TypeError, cv2.error) as error:
                    result['hand_error'] = str(error)
            diagnostics['wristMs'] = (time.perf_counter() - wrist_started) * 1000
            diagnostics['processingMs'] = (time.perf_counter() - pose_started) * 1000
            if result.get('camera_mono_ns'):
                diagnostics['publishAgeMs'] = (time.monotonic_ns() - stamp) / 1e6
            if diagnostics.get('publishAgeMs', 0) > FRESH_MS:
                diagnostics['failure'] = 'expired_processing'
                reason = result['reason'] or '定位处理超过时效，当前位姿未知'
                result.update(status='unknown', reason=reason, cameraFromWorld=None,
                              geometry=None, hands={}, cameraHands={}, previewHands={})
            result.update(updates, poseDiagnostics=diagnostics)
            with dev.lock, self.lock:
                if self.locator is not locator or (session and dev.session is not session):
                    continue
                changed = (self.result.get('status'), (self.result.get('exo') or {}).get('online')) != (
                    result['status'], (exo or {}).get('online'))
                self.result = result
                self.wrist_frame = editor_frame if dev.session is None else None
                if not session:
                    continue
                try:
                    saved_anchor = self.write_anchor(session, locator, saved_anchor)
                    matched = recording_mono_exo.select_hands(candidates, stamp)
                    if stamp is not None or changed or mono_sample != last_mono_sample:
                        self.write_sample(session, result, stamp, device_ns, matched)
                    if stamp is not None and matched != exo_hands and mono_sample != last_mono_sample:
                        self.write_sample(session, result, None, None, exo_hands)
                    last_mono_sample = mono_sample
                except (OSError, ValueError) as exc:
                    self.result['recording_error'] = str(exc)

    @staticmethod
    def write_anchor(session, locator, saved_anchor):
        if locator.anchor is None or saved_anchor == session.id:
            return saved_anchor
        dump_json(session.path / ANCHOR_FILE, dict(recording_id=session.id, config=locator.config, **locator.anchor))
        return session.id

    @staticmethod
    def write_sample(session, result, stamp, device_ns, exo_hands):
        # Independent EXO measurements keep their own receipt time even when Ego has no exposure.
        observed = stamp or max((hand['mono_ns'] for hand in exo_hands.values()), default=time.monotonic_ns())
        sample = dict(schema=SAMPLE_SCHEMA, status=result['status'], reason=result['reason'],
                      time_s=(observed - session.start_mono_ns) / 1e9, device_ns=device_ns,
                      cameraFromWorld=result['cameraFromWorld'] if stamp else None,
                      hands=result['hands'] if stamp else {}, cameraHands=result['cameraHands'] if stamp else {},
                      cameraFrame='cam0_at_exposure', glove_timing='host_receipt_unverified', exo=result['exo'])
        if result['exoMono'] or exo_hands:
            sample.update(exoMono=result['exoMono'], exoHands=exo_hands)
        with (session.path / SAMPLES_FILE).open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(sample, ensure_ascii=False, allow_nan=False) + '\n')
