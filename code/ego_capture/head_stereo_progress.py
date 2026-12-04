"""Live progress of a head-stereo card capture (2026-11-30, display + stop rule): the capture runs until the coverage goals
are met (or the user ends it, or the safety limit), instead of a fixed duration.

Goals, per eye: image mask 4 x 3 cells, a cell counts when >= CELL_FRAMES exposures with the board in BOTH eyes put
>= CELL_CORNERS corners in it; >= CELL_GOAL cells and all four corner cells. Distance: the corner span as a fraction of the
cam0 image width in three bands (near ~0.3 m / mid ~0.5 m / far ~0.75 m), >= DIST_FRAMES each. Tilt: the board turned
>= TILT_DEG left, right, up and down (cam0 PnP with the device intrinsics), >= TILT_FRAMES each. Exposures that add
nothing (same cells / band / tilt bucket seen >= KEEP_SIMILAR times) are dropped. GET /api/calibration/head-stereo/progress.
The solve and corners.json are unchanged; result.json gets the coverage summary."""
import threading
import time

import cv2
import numpy as np

GRID = (4, 3)
MIN_CORNERS = 8
CELL_CORNERS = 3
CELL_FRAMES = 2
CELL_GOAL = 10
CORNER_CELLS = ((0, 0), (GRID[0] - 1, 0), (0, GRID[1] - 1), (GRID[0] - 1, GRID[1] - 1))
# corner-span width / image width (cam0): 7 x 4 inner corners span 6 squares (~0.16 m); fx ~748 px on 1920 px ->
# ~0.20 at 0.3 m, ~0.12 at 0.5 m, ~0.08 at 0.75 m
DIST_BANDS = (('near', .16, 9.), ('mid', .10, .16), ('far', 0., .10))
DIST_FRAMES = 3
TILT_DEG = 20.
TILT_FRAMES = 2
TILTS = ('left', 'right', 'up', 'down')
KEEP_SIMILAR = 3
SAFETY_S = 120.
MAX_KEPT = 150               # kept exposures at most (the solve subsamples to its own frame limit)
CELL_NAMES = {(0, 0): '左上角', (GRID[0] - 1, 0): '右上角', (0, GRID[1] - 1): '左下角', (GRID[0] - 1, GRID[1] - 1): '右下角'}
# Wording (2026-11-30): the board lies still on the table and the person moves / turns the headset, so every hint is
# about moving the head. 'left' = the camera sees the board from the board's left side (the person stands to the left).
DIST_LABEL = {'near': '近（约 30 cm）', 'mid': '中（约 50 cm）', 'far': '远（约 70 cm）'}
# iPad flat on the table, board picture upright toward the person: the board's top edge is the far side (对面), its
# bottom edge the person's side. 'up' = camera on the board's top-edge side, 'down' = bottom-edge side.
TILT_LABEL = {'left': '从板子左侧斜着看', 'right': '从板子右侧斜着看', 'up': '从对面斜着看', 'down': '从自己这一侧斜着看'}
DIST_HINT = {'near': '往前靠近，让板子离头戴约 30 cm', 'mid': '站到离板子约 50 cm', 'far': '往后退，让板子离头戴约 70 cm'}
TILT_HINT = {'left': '往左边挪一步，从板子左侧斜着看（20° 以上）', 'right': '往右边挪一步，从板子右侧斜着看（20° 以上）',
             'up': '绕到板子对面那一侧，从对面斜着看（20° 以上）', 'down': '回到自己这一侧，放低一点从近处斜着看（20° 以上）'}


def cell_name(cell):
    if cell in CELL_NAMES:
        return CELL_NAMES[cell]
    x, y = cell
    row = '上' if y == 0 else '下' if y == GRID[1] - 1 else '中间'
    col = '左' if x == 0 else '右' if x == GRID[0] - 1 else '中'
    return f'{row}{col}（第 {y + 1} 行第 {x + 1} 列）'


def board_tilt(corners, obj_points, K, D, *, pinhole=False):
    """(side deg, height deg, distance m) of the camera relative to the board, from cam0 (fisheye PnP), or None.
    side < 0: the camera looks at the board from the board's left side ('left'), > 0 from its right side; height < 0:
    the camera is on the side of the board's top edge (对面, 'up'), > 0 on its bottom-edge side (the person's side,
    'down'). Locked by
    tests_head_stereo_calibration.test_view_direction_signs."""
    ids = [i for i in corners if i < len(obj_points)]
    if len(ids) < 6:
        return None
    px = np.asarray([corners[i] for i in ids], float).reshape(-1, 1, 2)
    undistort = cv2.undistortPoints if pinhole else cv2.fisheye.undistortPoints
    und = undistort(px, K, D).reshape(-1, 2)
    ok, rvec, tvec = cv2.solvePnP(np.asarray([obj_points[i] for i in ids], float), und, np.eye(3), None,
                                  flags=cv2.SOLVEPNP_IPPE)
    if not ok or not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
        return None
    center = -cv2.Rodrigues(rvec)[0].T @ tvec.reshape(3) - obj_points.mean(axis=0)
    if not np.isfinite(center).all() or center[2] >= 0:
        return None
    yaw, pitch = np.degrees(np.arctan2(center[:2], -center[2]))
    return float(yaw), float(pitch), float(np.linalg.norm(center))


class BoardGuide:
    """Fit a preview-only pinhole model from distinct planar views. The final stereo fit uses its own model."""
    def __init__(self, objects):
        self.objects = objects
        self.views = []
        self.model = None

    def observe(self, corners, size):
        ids = sorted(i for i in corners if 0 <= i < len(self.objects))
        if len(ids) < MIN_CORNERS:
            return self.model
        obj = self.objects[ids].astype(np.float32)
        px = np.float32([corners[i] for i in ids])
        H, _ = cv2.findHomography(obj[:, :2], px)
        if H is None:
            return self.model
        footprint = cv2.perspectiveTransform(self.objects[:, :2].astype(np.float32).reshape(-1, 1, 2), H)
        # A user can tilt around the board centre while keeping it centred in the image.
        # Compare motion with the board's image extent, not the full sensor width.
        min_motion = max(2., .02 * np.linalg.norm(np.ptp(footprint[:, 0, :], axis=0)))
        if any(np.mean(np.linalg.norm(footprint - old, axis=2)) < min_motion for old, _, _ in self.views):
            return self.model
        self.views.append((footprint, obj, px))
        self.views = self.views[-12:]
        if len(self.views) < 4:
            return self.model
        try:
            rms, K, D, _, _ = cv2.calibrateCamera(
                [row[1] for row in self.views], [row[2] for row in self.views], size, None, None,
                flags=cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO |
                      cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
        except cv2.error:
            return self.model
        if rms < 3 and .15 * size[0] < K[0, 0] < 4 * size[0] and np.isfinite(D).all():
            self.model = K, D
        return self.model


def view_text(distance, yaw, pitch):
    """{distance, angle} in words for the card: 「现在约 0.45 m」, 「现在：从左侧斜看 12°」."""
    if distance is None:
        return dict(distance='现在：未检出板子', angle='现在：未检出板子')
    side = '左侧' if yaw < 0 else '右侧'
    height = '对面' if pitch < 0 else '自己这一侧'
    if max(abs(yaw), abs(pitch)) < 5:
        angle = '现在：正对板子'
    elif abs(yaw) >= abs(pitch):
        angle = f'现在：从{side}斜看 {abs(yaw):.0f}°'
    else:
        angle = f'现在：从{height}斜看 {abs(pitch):.0f}°'
    return dict(distance=f'现在约 {distance:.2f} m', angle=angle)


class Progress:
    def __init__(self):
        self.lock = threading.Lock()
        self.value = dict(state='idle')
        self.stop_requested = False

    def snapshot(self):
        with self.lock:
            return dict(self.value)

    def start(self, square_mm, safety_s=SAFETY_S):
        with self.lock:
            self.stop_requested = False
            self.value = dict(state='capturing', squareMm=square_mm, safetyS=float(safety_s), startedAt=time.time(),
                              elapsedS=0., pairs=0, kept=0, both=0, completion=0., goalsMet=False, hint='请把标定板放进两眼画面',
                              cells={'cam0': [], 'cam1': []}, cellFrames={'cam0': {}, 'cam1': {}},
                              distance={b[0]: 0 for b in DIST_BANDS}, tilt={t: 0 for t in TILTS}, latest=None)

    def set(self, state, **extra):
        with self.lock:
            self.value = dict(self.value, state=state, **extra)

    def request_stop(self):
        with self.lock:
            self.stop_requested = True

    def should_stop(self):
        with self.lock:
            return self.stop_requested or bool(self.value.get('goalsMet'))

    def summary(self):
        """The coverage summary kept in result.json."""
        v = self.snapshot()
        return {k: v.get(k) for k in ('completion', 'goalsMet', 'cells', 'distance', 'tilt', 'pairs', 'kept', 'both',
                                      'elapsedS', 'missing', 'stopReason')}

    def callback(self, detect, obj_points=None, intrinsics=None, *, estimate_intrinsics=False):
        """collect_live progress callback; detect(gray) -> {id: [u, v]}; intrinsics (K, D) of cam0 for the tilt.
        Returns False to drop an exposure that adds no coverage."""
        counts = {'cam0': {}, 'cam1': {}}
        buckets = {}
        started = time.monotonic()
        guide = BoardGuide(obj_points) if estimate_intrinsics and intrinsics is None else None

        def update(gray0, gray1, meta, remaining):
            seen = {e: detect(g) for e, g in (('cam0', gray0), ('cam1', gray1))}
            both = all(len(seen[e]) >= MIN_CORNERS for e in seen)
            h, w = gray0.shape[:2]
            band = tilt_dir = distance_now = yaw = pitch = None
            cell_sets = {}
            dirs = []
            if both:
                for eye in ('cam0', 'cam1'):
                    per = {}
                    for u, v in seen[eye].values():
                        if 0 <= u < w and 0 <= v < h:
                            c = (int(u * GRID[0] / w), int(v * GRID[1] / h))
                            per[c] = per.get(c, 0) + 1
                    cell_sets[eye] = frozenset(c for c, n in per.items() if n >= CELL_CORNERS)
                px = np.asarray(list(seen['cam0'].values()), float)
                span = float(np.ptp(px[:, 0]) / w)
                band = next(name for name, lo, hi in DIST_BANDS if lo <= span < hi)
                model = guide.observe(seen['cam0'], (w, h)) if guide else intrinsics
                tilt = None
                if model is not None and obj_points is not None:
                    try:
                        tilt = board_tilt(seen['cam0'], obj_points, *model, pinhole=bool(guide))
                    except cv2.error:
                        pass  # A partial view can be unsuitable for PnP; try the next exposure.
                if tilt is not None:
                    yaw, pitch, distance_now = tilt
                    dirs = [d for d, ok in (('right', yaw >= TILT_DEG), ('left', yaw <= -TILT_DEG),
                                            ('down', pitch >= TILT_DEG), ('up', pitch <= -TILT_DEG)) if ok]
                    tilt_dir = dirs[0] if dirs else 'flat'
            key = (cell_sets.get('cam0'), cell_sets.get('cam1'), band, tuple(dirs))
            new = both and (buckets.get(key, 0) < KEEP_SIMILAR)
            with self.lock:
                v = self.value
                if new and v.get('kept', 0) >= MAX_KEPT // 2:
                    new = (any(counts[eye].get(c, 0) < CELL_FRAMES for eye in counts for c in cell_sets[eye])
                           or v['distance'][band] < DIST_FRAMES or any(v['tilt'][t] < TILT_FRAMES for t in dirs))
                v['pairs'] = v.get('pairs', 0) + 1
                v['both'] = v.get('both', 0) + int(both)
                v['elapsedS'] = round(time.monotonic() - started, 1)
                if new:
                    buckets[key] = buckets.get(key, 0) + 1
                    v['kept'] = v.get('kept', 0) + 1
                    for eye, cs in cell_sets.items():
                        for c in cs:
                            counts[eye][c] = counts[eye].get(c, 0) + 1
                    v['distance'][band] += 1
                    for direction in dirs:
                        v['tilt'][direction] += 1
                done_cells = {e: sorted(c for c, n in counts[e].items() if n >= CELL_FRAMES) for e in counts}
                v['cells'] = {e: [list(c) for c in cs] for e, cs in done_cells.items()}
                v['cellFrames'] = {e: {f'{c[0]},{c[1]}': n for c, n in counts[e].items()} for e in counts}
                missing = []
                cell_score = []
                for eye in ('cam0', 'cam1'):
                    have = set(map(tuple, done_cells[eye]))
                    cell_score.append(min(1., len(have) / CELL_GOAL) * (1 if all(c in have for c in CORNER_CELLS) else .9))
                    missing += [(eye, c) for c in CORNER_CELLS if c not in have]
                    if len(have) < CELL_GOAL:
                        missing += [(eye, c) for c in sorted(set((x, y) for x in range(GRID[0]) for y in range(GRID[1])) - have)
                                    if c not in CORNER_CELLS]
                dist_score = sum(min(1., n / DIST_FRAMES) for n in v['distance'].values()) / len(DIST_BANDS)
                tilt_score = sum(min(1., n / TILT_FRAMES) for n in v['tilt'].values()) / len(TILTS)
                v['completion'] = round(.5 * float(np.mean(cell_score)) + .25 * dist_score + .25 * tilt_score, 3)
                miss_dist = [b for b, n in v['distance'].items() if n < DIST_FRAMES]
                miss_tilt = [t for t, n in v['tilt'].items() if n < TILT_FRAMES]
                cells_ok = all(len(done_cells[e]) >= CELL_GOAL and all(list(c) in v['cells'][e] for c in CORNER_CELLS)
                               for e in done_cells)
                v['goalsMet'] = bool(cells_ok and not miss_dist and not miss_tilt)
                v['missing'] = dict(cells={e: [cell_name(c) for (ee, c) in missing if ee == e] for e in ('cam0', 'cam1')},
                                    distance=miss_dist, tilt=miss_tilt)
                parts = [f'{e} 画面还差：' + '、'.join(names) for e, names in v['missing']['cells'].items() if names]
                if miss_dist:
                    parts.append('距离还差：' + '、'.join(DIST_LABEL[x] for x in miss_dist))
                if miss_tilt:
                    parts.append('角度还差：' + '、'.join(TILT_LABEL[x] for x in miss_tilt))
                v['missingText'] = '；'.join(parts)
                if not both:
                    hint = '两眼没有同时看到整块板子：转头让板子完整出现在画面中间'
                elif missing and any(c in CORNER_CELLS for _, c in missing):
                    eye, c = next((e, c) for e, c in missing if c in CORNER_CELLS)
                    hint = f'转头让板子落到画面{cell_name(c)}（{eye}）'
                elif missing:
                    eye, c = missing[0]
                    hint = f'转头让板子落到画面{cell_name(c)}（{eye}）'
                elif miss_dist:
                    hint = DIST_HINT[miss_dist[0]]
                elif miss_tilt:
                    hint = TILT_HINT[miss_tilt[0]]
                else:
                    hint = '都覆盖到了，正在结束采集'
                v['hint'] = hint
                v['view'] = view_text(distance_now, yaw, pitch)
                if both and distance_now is None:
                    v['view'] = dict(distance='两眼已检出标定板', angle='角度待估计，请从不同位置和倾角观察标定板')
                elif guide and distance_now is not None:
                    v['view']['angle'] += '（板上角点估计）'
                v['latest'] = dict(deviceNs=meta.get('deviceNs'), size=[int(w), int(h)], both=both, band=band, tilt=tilt_dir,
                                   distanceM=None if distance_now is None else round(distance_now, 2),
                                   cam0=[[round(a, 1), round(b, 1)] for a, b in seen['cam0'].values()],
                                   cam1=[[round(a, 1), round(b, 1)] for a, b in seen['cam1'].values()])
            return new
        return update
