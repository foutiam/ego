"""Fixed monocular EXO observations in the recorder's shared table frame."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from collections import Counter
import time

import cv2
import numpy as np

from . import exo_calibration as calibration, live_alignment, marker_layout, world_frame
from .fiducial_registration import detect_marker, marker_object_points
from .world_space import BOARD_FROM_WORLD, inverse, native_gray, pair_skeleton, solve_pose


FRESH_NS = 250_000_000
VIDEO_FRESH_NS = 1_000_000_000
PAIR_NS = 50_000_000
FRAME_PERIOD = 1 / 15
BOARD_PERIOD_NS = 600_000_000
ANCHOR_FRAMES = 3


def camera_from_board(gray, board, detector, lens):
    corners, ids, _, _ = detector.detectBoard(gray)
    if ids is None or len(ids) < 10 or board.checkCharucoCornersCollinear(ids):
        return None
    order = np.argsort(ids.ravel())
    obj, pixels = board.matchImagePoints(corners[order], ids[order])
    obj, pixels = obj.reshape(-1, 3), pixels.reshape(-1, 2)
    keep = np.arange(len(obj)) % 4 != 3
    fit, quality = solve_pose(obj[keep], pixels[keep], *lens)
    if quality['ambiguous']:
        return None
    rv, tv = cv2.Rodrigues(fit[:3, :3])[0], fit[:3, 3]
    errors = calibration._errors(obj[~keep], pixels[~keep], rv, tv, *lens)
    rms = float(np.sqrt(np.mean(errors**2)))
    world = inverse(fit @ BOARD_FROM_WORLD)
    if not np.isfinite(rms) or rms > calibration.MAX_RMS_PX or world[2, 3] <= 0:
        return None
    return world, round(rms, 3)


def wrist_from_tags(tags, contours, lens, *, keep_ambiguous=False):
    """The wrist from the declared tags in one image. An ambiguous planar fit returns None, or with keep_ambiguous
    (offline EXO, exo_wrists) status 'fit_ambiguous' and every candidate that passes the corner gate, best first, for a
    caller with a prior to choose (2026-12-01)."""
    objects, pixels, ids = [], [], []
    for marker in tags:
        idx = marker['idx']
        if idx not in contours:
            continue
        mount = marker_layout.marker_in_wrist(marker)
        corners = marker_object_points(marker['side_m'])
        objects.append(corners @ mount['matrix'].T + mount['translation_m'])
        pixels.append(contours[idx])
        ids.append(idx)
    if not ids:
        return None
    obj, image = np.concatenate(objects), np.concatenate(pixels)
    pose, quality = solve_pose(obj, image, *lens)
    if not np.isfinite(quality['reprojection_rms_px']):
        return None
    if quality['ambiguous']:
        if not keep_ambiguous:
            return None
        candidates = []
        for rms, cand in quality.get('candidates') or []:
            rv = cv2.Rodrigues(cand[:3, :3])[0]
            errors = calibration._errors(obj, image, rv, cand[:3, 3], *lens)
            if np.isfinite(errors).all() and np.max(errors) <= calibration.MAX_RMS_PX:
                candidates.append(dict(cameraFromWrist=world_frame.pose(cand[:3, :3], cand[:3, 3], 'exo_mono_tag_fit'),
                                       reprojectionRmsPx=round(float(rms), 3)))
        if len(candidates) < 2:
            return None
        return dict(status='fit_ambiguous', markerIds=ids, candidates=candidates)
    rv = cv2.Rodrigues(pose[:3, :3])[0]
    errors = calibration._errors(obj, image, rv, pose[:3, 3], *lens)
    if not np.isfinite(errors).all() or np.max(errors) > calibration.MAX_RMS_PX:
        return None
    return dict(cameraFromWrist=world_frame.pose(pose[:3, :3], pose[:3, 3], 'exo_mono_tag_fit'),
                status='exo_mono_measured', markerIds=ids,
                reprojectionRmsPx=round(quality['reprojection_rms_px'], 3))


def stable_pose(first, second):
    delta = first[:3, :3].T @ second[:3, :3]
    angle = np.degrees(np.arccos(np.clip((np.trace(delta) - 1) / 2, -1, 1)))
    return angle <= 2 and np.linalg.norm(first[:3, 3] - second[:3, 3]) <= .005


@dataclass
class FixedCamera:
    profile: dict
    square: float
    last_frame: int = 0
    next_board: int = 0
    samples: list = field(default_factory=list)
    world_from_camera: object = None
    board_rms: float | None = None
    anchor_ns: int | None = None
    board_check_ns: int | None = None
    moved_sample: object = None
    relocking: bool = False

    def __post_init__(self):
        self.board = calibration._board(self.square)
        self.detector = cv2.aruco.CharucoDetector(self.board)

    def observe(self, feed, generation, layouts, skeletons):
        with feed.lock:
            latest = feed.latest_frame
            if (feed.capture_generation != generation or latest is None or latest[2] <= self.last_frame
                    or time.monotonic_ns() - latest[2] > FRESH_NS):
                return None
            frame, host_ns, mono_ns = latest
            self.last_frame = mono_ns
            camera, distortion, model = calibration.load_intrinsics(self.profile, (frame.width, frame.height))
            gray = native_gray(frame)
        height, width = gray.shape
        if max(height, width) > 1600:
            scale = 1600 / max(height, width)
            gray = cv2.resize(gray, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
            sy, sx = gray.shape[0] / height, gray.shape[1] / width
            grid = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1.]])
            camera = grid @ camera
        lens = camera, distortion, model
        self.update_anchor(gray, lens, mono_ns)
        result = dict(mono_ns=mono_ns, host_ns=host_ns, hands={}, boardRmsPx=self.board_rms,
                      boardSamples=len(self.samples), boardCheckNs=self.board_check_ns,
                      state='relocking_board' if self.relocking else 'waiting_board')
        target = self.world_from_camera
        if target is None:
            return result
        result.update(state='aligned', anchor_id=str(self.anchor_ns), T_world_from_camera=target.tolist())
        if not layouts:
            return result
        detections = detect_marker(gray, refine=True)
        detector_counts = Counter(item['id'] for item in detections)
        declared_counts = Counter(tag['idx'] for layout in layouts.values() for tag in layout['markers'])
        contours = {item['id']: np.asarray(item['corners_px'], float)
                    for item in detections if detector_counts[item['id']] == declared_counts[item['id']] == 1}
        wrists, paired = {}, {}
        for side, layout in layouts.items():
            try:
                wrist = wrist_from_tags(layout['markers'], contours, lens)
            except (cv2.error, ValueError, np.linalg.LinAlgError):
                continue
            if wrist is None:
                continue
            wrists[side] = wrist
            try:
                paired[side], delta = pair_skeleton(skeletons, host_ns, dict(
                    hand_side=side, glove_time_offset_ms=0, max_pair_delta_ms=PAIR_NS / 1e6))
                wrist['gloveDeltaMs'] = round(delta, 2)
            except ValueError:
                pass
        hands = live_alignment.place_hands(wrists, layouts, paired, target)
        for side, hand in hands.items():
            wrist = wrists[side]
            hand.update(reprojectionRmsPx=wrist['reprojectionRmsPx'], mono_ns=mono_ns, host_ns=host_ns,
                        gloveDeltaMs=wrist.get('gloveDeltaMs'), source='exo_mono', clock='host_receipt_unverified')
        result['hands'] = hands
        return result

    def update_anchor(self, gray, lens, mono_ns):
        if mono_ns < self.next_board:
            return
        self.next_board = mono_ns + BOARD_PERIOD_NS
        self.board_check_ns = mono_ns
        try:
            found = camera_from_board(gray, self.board, self.detector, lens)
        except (cv2.error, ValueError, np.linalg.LinAlgError):
            found = None
        if found is None:
            self.moved_sample = None
            if self.world_from_camera is None:
                self.samples.clear()
            return
        pose, rms = found
        if self.world_from_camera is not None:
            if stable_pose(self.world_from_camera, pose):
                self.moved_sample = None
                return
            previous = self.moved_sample
            if previous is None:
                self.moved_sample = pose, rms
                self.next_board = mono_ns + 100_000_000
                return
            # Two verified disagreements invalidate the old transform even while the
            # board or camera is moving. Establish a new one only from stable poses.
            self.world_from_camera = self.anchor_ns = self.board_rms = None
            self.samples = [previous] if stable_pose(previous[0], pose) else []
            self.moved_sample = None
            self.relocking = True
        if self.samples and not all(stable_pose(previous, pose) for previous, _ in self.samples):
            self.samples.clear()
        self.samples.append((pose, rms))
        if len(self.samples) >= ANCHOR_FRAMES:
            self.world_from_camera, self.board_rms = min(self.samples, key=lambda item: item[1])
            self.anchor_ns = mono_ns
            self.relocking = False
        else:
            self.next_board = mono_ns + 100_000_000


class LiveMonoExo:
    """One latest-only worker per role, independent of the Ego pose calculation."""
    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix='exo-mono')
        self.cameras = {}
        self.inflight = {}
        self.results = {}
        self.last_run = {}

    def poll(self, feeds, bindings, records, square, context, layouts, wrist_revision, skeletons, start_ns):
        now = time.monotonic_ns()
        views, hands = {}, {}
        for role in set(self.cameras) - feeds.keys():
            self.cameras.pop(role, None)
            self.results.pop(role, None)
        for role, feed in sorted(feeds.items()):
            with feed.lock:
                generation = feed.capture_generation
                live = feed.latest_frame is not None and not feed.error and now - feed.latest_frame[2] < VIDEO_FRESH_NS
            source_id = feed.source['id']
            view = dict(role=role, online=live, state='choose_profile', calibrated=False, source_id=source_id)
            views[role] = view
            binding = bindings.get(role, {})
            record = records.get(role)
            key = (feed, generation, binding.get('sha256'), square, context)
            if not live or not record or binding.get('source_id') != source_id:
                self.cameras.pop(role, None)
                self.results.pop(role, None)
                if not live:
                    view['state'] = 'waiting_video'
                elif binding.get('source_id') == source_id and binding.get('profile_id'):
                    view['state'] = 'profile_unavailable'
                continue
            if role not in self.cameras or self.cameras[role][0] != key:
                self.cameras[role] = key, FixedCamera(record, square)
                self.results.pop(role, None)
            tracker = self.cameras[role][1]
            view.update(profile=binding['profile_id'], profileDigest=binding['sha256'], state='waiting_board')
            task = self.inflight.get(role)
            if task and task[1].done():
                self.inflight.pop(role)
                if task[0] is tracker:
                    try:
                        result = task[1].result()
                    except (OSError, ValueError, cv2.error, np.linalg.LinAlgError) as exc:
                        result = dict(mono_ns=now, state='observation_failed', reason=str(exc), hands={})
                    if result:
                        self.results[role] = result, task[2]
            due = self.last_run.get(role, 0) + FRAME_PERIOD <= time.monotonic()
            if role not in self.inflight and due:
                self.last_run[role] = time.monotonic()
                future = self.pool.submit(tracker.observe, feed, generation, layouts, skeletons)
                self.inflight[role] = tracker, future, wrist_revision
            if role not in self.results:
                continue
            result, layout_revision = self.results[role]
            if result['mono_ns'] < start_ns:
                continue
            view.update({k: v for k, v in result.items() if k != 'hands'})
            view['calibrated'] = view['state'] == 'aligned'
            # A locked camera is a static transform. Hand observations still expire.
            if layout_revision == wrist_revision and now - result['mono_ns'] < FRESH_NS:
                for side, hand in result['hands'].items():
                    hands.setdefault(side, []).append(dict(hand, role=role))
        return views, hands


def select_hands(candidates, ego_mono_ns=None):
    """Do not attach an asynchronously received wrist to an unrelated Ego exposure."""
    selected = {}
    for side, rows in candidates.items():
        reference = max(row['mono_ns'] for row in rows) if ego_mono_ns is None else ego_mono_ns
        matched = [row for row in rows if abs(row['mono_ns'] - reference) <= PAIR_NS]
        if matched:
            selected[side] = min(matched, key=lambda row: (
                -len(row['markerIds']), row['reprojectionRmsPx'],
                abs(row['mono_ns'] - ego_mono_ns) if ego_mono_ns is not None else -row['mono_ns'], row['role']))
    return selected
