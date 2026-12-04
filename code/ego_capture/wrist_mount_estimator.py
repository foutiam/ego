"""Estimate the rigid tag installation from an independently observed stereo palm."""
import atexit
import base64
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from functools import lru_cache
import multiprocessing
import threading
import uuid

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from . import fiducial_registration, world_frame
from .hand_openxr_tracking import (FisheyeCamera, StereoGeometry, fit_rigid_transform,
                                   mediapipe_index, OPENXR_TO_MEDIAPIPE, triangulate_landmarks)
from .world_space import pair_skeleton, rigid


PALM = ('wrist', 'index_proximal', 'middle_proximal', 'ring_proximal', 'little_proximal')
LANDMARKS = [mediapipe_index(OPENXR_TO_MEDIAPIPE[name]) for name in PALM]
TRAIN, HOLDOUT = 5, 2


def delta(a, b):
    shift = np.linalg.norm(a[:3, 3] - b[:3, 3]) * 1000
    angle = np.degrees(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude())
    return float(shift), float(angle)


def palm_pose(stereo, pixels, skeleton):
    tri = triangulate_landmarks(*pixels, stereo, PALM)
    mask = (np.array(tri.valid) & (np.maximum(tri.residual_px_cam0, tri.residual_px_cam1) <= 4)
            & (np.array(tri.depth_cam0_m) > .10) & (np.array(tri.depth_cam0_m) < 1.2))
    if not mask[0] or mask.sum() < 4:
        raise ValueError('两目手腕和指根未能配准，请展开手指，让双目看清手腕及指根')
    observed = np.asarray(tri.points_cam0_m)[mask]
    local = np.array([skeleton['positions_local'][skeleton['names'].index(n)] for n in PALM])[mask]
    for points in (local, observed):
        if np.linalg.svd(points - points.mean(axis=0), compute_uv=False)[1] < .015:
            raise ValueError('掌部关键点分布过窄，请展开手指并减少侧倾')
    rotation, origin, _ = fit_rigid_transform(local, observed)
    errors = np.linalg.norm(local @ rotation.T + origin - observed, axis=1)
    if np.sqrt(np.mean(errors**2)) > .012 or errors.max() > .020:
        raise ValueError('视觉指根与手套骨架偏差过大，请保持手掌自然展开并停稳')
    return rigid(rotation, origin)


def fit_mount(samples):
    if len(samples) != TRAIN + HOLDOUT:
        raise ValueError('需要五组拟合姿态和两组独立核验姿态')
    train = np.stack(samples[:TRAIN])
    candidate = rigid(Rotation.from_matrix(train[:, :3, :3]).mean().as_matrix(),
                      np.median(train[:, :3, 3], axis=0))
    for group, limit_mm, limit_deg, label in (
            (train, 18, 15, '拟合'), (samples[TRAIN:], 15, 12, '独立核验')):
        errors = np.array([delta(candidate, pose) for pose in group])
        mm, deg = errors.max(axis=0)
        if mm > limit_mm or deg > limit_deg:
            raise ValueError(f'{label}偏差 {mm:.1f} mm / {deg:.1f}° 超限。请固定好标定块并保持手腕停稳后重新估算')
    return candidate, dict(mm=round(mm, 1), deg=round(deg, 1))


def preview(images, corners, pixels):
    views = []
    height = round(images[0].shape[0] * 320 / images[0].shape[1])
    for rgb, tag, hand in zip(images, corners, pixels):
        h, w = rgb.shape[:2]
        width = round(w * height/h)
        view = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
        scale = np.array([width/w, height/h])
        if tag is not None:
            cv2.polylines(view, [np.int32(tag * scale)], True, (255, 194, 56), 2)
        if hand is not None:
            for point in np.int32(hand * scale):
                cv2.circle(view, point, 3, (26, 238, 151), -1)
        views.append(view)
    image = cv2.cvtColor(cv2.hconcat(views), cv2.COLOR_RGB2BGR)
    return base64.b64encode(cv2.imencode('.jpg', image)[1]).decode('ascii')


@lru_cache(maxsize=1)
def hand_model():
    import mediapipe as mp
    model = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2,
                                     min_detection_confidence=.40)
    atexit.register(model.close)
    return model


def prepare_detector():
    # Load native inference libraries in the worker before accepting an exposure.
    hand_model()


def detect_hand(rgb, tag, side):
    model = hand_model()
    h, w = rgb.shape[:2]
    center = tag.mean(axis=0)
    radius = max(140, int(np.max(np.linalg.norm(tag - center, axis=1)) * 7))
    x, y = np.maximum(0, np.floor(center-radius).astype(int))
    x1, y1 = np.minimum([w, h], np.ceil(center+radius).astype(int))
    for roi, offset in ((rgb[y:y1, x:x1], [x, y]), (rgb, [0, 0])):
        rh, rw = roi.shape[:2]
        scale = min(1., 800 / max(rh, rw))
        image = cv2.resize(roi, (round(rw*scale), round(rh*scale)), interpolation=cv2.INTER_AREA)
        result = model.process(cv2.flip(image, 1))
        matches = [landmarks for landmarks, label in zip(result.multi_hand_landmarks or [],
                   result.multi_handedness or []) if label.classification[0].label.lower() == side
                   and label.classification[0].score >= .65]
        if len(matches) == 1:
            points = matches[0].landmark
            return np.array([[(1-points[i].x)*rw, points[i].y*rh] for i in LANDMARKS]) + offset
    return None



def detect_pair(images, corners, side):
    return [detect_hand(rgb, tag, side) for rgb, tag in zip(images, corners)]


def locate_block(detections, targets, stereo, corners):
    eyes = []
    for observations in detections:
        counts = Counter(t['id'] for t in observations if t['id'] in targets)
        if any(count > 1 for count in counts.values()):
            raise ValueError('发现重复标签，请只将所选手的标定块放入画面')
        eyes.append({t['id']: np.asarray(t['corners_px'], float).reshape(4, 2)
                     for t in observations if t['id'] in targets})
    common = eyes[0].keys() & eyes[1].keys()
    if not common:
        raise ValueError('请让左右目同时看清标定块的同一个面')
    # Prefer the largest common face and fall back if its stereo fit fails.
    def area(idx):
        return min(cv2.contourArea(eye[idx].astype('float32')) for eye in eyes)
    chosen = None
    for idx in sorted(common, key=lambda i: (-area(i), i)):
        pair = [eye[idx] for eye in eyes]
        size_m, block_from_face = targets[idx]
        pose = world_frame.stereo_marker(*pair, size_m, stereo)
        if pose is None:
            continue
        block = rigid(pose['matrix'], pose['translation_m']) @ np.linalg.inv(block_from_face)
        if chosen is None:
            chosen = idx, block
            corners[:] = pair
        else:
            mm, deg = delta(chosen[1], block)
            if mm > 20 or deg > 15:
                raise ValueError('两个面的观测与标定块几何不一致，请只展示所选手并停稳')
    if chosen is None:
        raise ValueError('标定块双目拟合未通过，请减小倾角并停稳')
    return chosen


class MountEstimator:
    def __init__(self):
        self.lock = threading.Lock()
        self.worker = self.pending = None
        self.run_id = None

    def begin(self, key):
        self.key, self.run_id = key, uuid.uuid4().hex
        self.sensor_key = self.last_frame = self.previous = None
        self.samples, self.poses = [], []
        return dict(run=self.run_id, count=0, train=TRAIN, holdout=HOLDOUT)

    def hand_pixels(self, images, corners, side):
        if self.worker is None:
            self.worker = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context('spawn'))
            self.pending = self.worker.submit(prepare_detector)
        try:
            if self.pending is not None:
                if not self.pending.done():
                    raise ValueError('视觉模型准备中，请保持标签和手腕入镜')
                self.pending.result()
                self.pending = None
            views, scales = [], []
            for rgb in images:
                h, w = rgb.shape[:2]
                width = min(1200, w)
                height = round(h * width/w)
                views.append(cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA))
                scales.append(np.array([width/w, height/h]))
            self.pending = self.worker.submit(detect_pair, views, [t*s for t, s in zip(corners, scales)], side)
            points = self.pending.result(timeout=3)
            self.pending = None
            return [p/s if p is not None else None for p, s in zip(points, scales)]
        except TimeoutError as error:
            raise ValueError('等待手部识别，请保持姿态，下一次将使用新的双目画面') from error
        except BrokenProcessPool as error:
            self.worker.shutdown(wait=False, cancel_futures=True)
            self.worker = self.pending = None
            raise ValueError('手部识别进程已中断，正在重新加载') from error

    def observe(self, frame, calibration, side, targets, reply):
        pair = frame['pair']
        skeleton, _ = pair_skeleton(frame['skeletons'], pair[0]['host_ns'],
            dict(hand_side=side, glove_time_offset_ms=0, max_pair_delta_ms=50.))
        images = [p['rgb'] for p in pair]
        corners, pixels, cameras = [None, None], [None, None], []
        detections = []
        for eye, rgb in enumerate(images):
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            detections.append(fiducial_registration.detect_marker(gray, refine=True))
            lens = calibration['reported'][f'/ego/camera/{eye}/intrinsics']
            scale = gray.shape[1] / lens['width']
            if abs(scale - gray.shape[0] / lens['height']) >= .001:
                raise ValueError('双目标定与当前相机画幅不符')
            cameras.append(FisheyeCamera.from_intrinsics(f'cam{eye}', lens, scale=scale))
        try:
            stereo = StereoGeometry.from_device_transform(*cameras,
                calibration['reported_transforms']['/ego/camera/1/extrinsics'])
            idx, block = locate_block(detections, targets, stereo, corners)
            reply['observedId'] = idx
            pixels = self.hand_pixels(images, corners, side)
            for eye, points in enumerate(pixels):
                if points is None:
                    hand = '左手' if side == 'left' else '右手'
                    raise ValueError(f'CAM{eye} 未识别到清晰的{hand}，请让手腕和指根完整入镜')
            wrist = palm_pose(stereo, pixels, skeleton)
            mount = np.linalg.solve(wrist, block)
            if np.linalg.norm(mount[:3, 3]) > .20:
                raise ValueError('标定块离所选手腕超过 20 cm，请只将所选手放入画面')
            return block, mount
        finally:
            reply['image'] = preview(images, corners, pixels)

    def collect(self, frame, calibration, side, targets, reply):
        stamp = int(frame['pair'][0]['device_ns'])
        if self.last_frame is not None and stamp <= self.last_frame:
            return '等待新的同步画面'
        self.last_frame = stamp
        tag, mount = self.observe(frame, calibration, side, targets, reply)
        for pose in self.poses:
            mm, deg = delta(pose, tag)
            if mm < 30 and deg < 10:
                self.previous = None
                return '此姿态已采过。移动约 4 cm 或轻转手腕约 15°，然后停稳'
        previous = self.previous
        if previous is None or stamp - previous[1] > 4_000_000_000:
            self.previous = (tag, stamp)
            return '保持此姿态不动，等待确认'
        mm, deg = delta(previous[0], tag)
        if mm > 12 or deg > 6:
            self.previous = (tag, stamp)
            return '手腕仍在移动，请短暂停稳'
        if stamp - previous[1] < 200_000_000:
            return '保持此姿态不动，等待确认'
        if len(self.poses) == TRAIN - 1 and max(delta(p, tag)[1] for p in self.poses) < 12:
            return '请轻转手腕约 15° 再停稳，补充不同朝向'
        self.previous = None
        self.samples.append(mount)
        self.poses.append(tag)
        reply['count'] = len(self.samples)
        return '已采入。请轻转或移动手腕，再停稳'
