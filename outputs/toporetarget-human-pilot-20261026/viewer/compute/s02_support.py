"""02 layer 2 -- table support from the layer-1 shared perception (method scene_support_02_base).

Reads only the 02 shared perception of the segment (s02_base: target / hand masks, FoundationStereo depth) and the
07 model; no S1, no MoGe, no second depth model. The rule is the one S4 used inside s4_track, now run once here:

  * on the first and last `table_frames` exposures with the target mask (object at rest), rectified eye 0:
    a wide ring around the lower part of the target (outer 61 px, minus a 7 px band and the hand) -> table points;
    a narrow ring at the base (outer `local_ring_px`) -> the surface the object actually stands on;
  * RANSAC plane through the table points (`table_ransac_m`), SVD refit on the inliers, normal oriented toward
    the object (the object's own depth points lie above the table);
  * a local plane per rest phase; when its points are more than `local_support_min_m` above the table the object
    stands on a support (coaster, disc, book...), reported with top height, centre and extent.

Output (the 08 format 04 reads): support-surfaces.json (schema ego-08-support-surfaces-v1: frame reference, units m,
table{normalReference, offsetM}, supports[{id, topHeightAboveTableM, centerReferenceM, halfExtentsM,
halfExtentAxesReference}], cupRestsOn{pre_contact, post_release}) and the pointer manifest-08-support-base-30hz.json
(ego-08-support-index-v1) bound to the 01 delivery and to the layer-1 pointer it read.
Runs in runtime/envs/fpose-gpu (CPU only).
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

VIEWER = Path(__file__).resolve().parents[1]
ROOT = VIEWER.parents[2]
PAGE = VIEWER.parent
for p in (str(ROOT / 'scripts'), str(ROOT / 'code'), str(VIEWER / 'compute')):
    if p not in sys.path:
        sys.path.insert(0, p)

METHOD = 'scene_support_02_base'
POINTER = 'manifest-08-support-base-30hz.json'
SUPPORT = dict(object_lift_extra_m=.004)   # object base must sit this much above the support threshold to imply a hidden support
# S02_SUPPORT_V2=1 (dev, default off, 2026-11-29). The v1 table points and plane stay the default; v2 adds:
#  (a) table confidence inlierRatio / rmsM / angleToUpDeg (angle to the 01 up direction, None without one);
#  (b) a weak plane (inlierRatio < min_inlier, or more than max_up_deg from 01 up) is refitted: Open3D segment_plane
#      iterated (multi-plane) over the v1 points plus a wider ring on more rest exposures (before the first / after
#      the last 02 grasp), candidates within candidate_up_deg of up, the plane the resting object base stands on
#      (its lowest stereo points just above it) is kept;
#  (c) the end rest (post_release) is judged only on exposures where both eyes see the object and the hand does
#      not touch it; none left -> 'unknown' (no support claimed from an occluded release).
V2 = os.environ.get('S02_SUPPORT_V2', '1') == '1'
# Local-support gate (2026-11-30, dev, opt-in S02_SUPPORT_GATE=1; promoting it needs a VERSION bump): a local support
# ('support-<phase>') is accepted only with >= min_exposures (or >= min_seconds) rest exposures, a local plane within
# max_tilt_deg of the table (ring supports) and a top within max_top_gap_m of the object's own rest bottom; otherwise
# the phase rests on the table and restPhases[phase].localSupportGate records why. Example: 009 auto-04 end rest,
# one exposure (#324), local tilt 78 deg, top 72 mm above the table while the cup bottom is at 28 mm.
GATE = dict(enabled=os.environ.get('S02_SUPPORT_GATE') == '1', rule='local-support-gate-v1', min_exposures=5,
            min_seconds=.15, max_tilt_deg=15., max_top_gap_m=.02)


def local_support_gate(kind, exposures, times, tilt_deg, top_m, bottom_m):
    """Accept a local support candidate? kind 'ring' (plane fitted to the ring around the object base) or 'hidden'
    (object lowest points above the table; top = bottom, no own tilt). exposures: rest exposure indices; times: their
    times (s) or None. Returns dict(rule, accepted, reasons, ...measurements)."""
    ex = sorted(set(int(i) for i in exposures))
    span = float(max(times) - min(times)) if times is not None and len(times) else 0.
    reasons = []
    if len(ex) < GATE['min_exposures'] and span < GATE['min_seconds']:
        reasons.append(f"{len(ex)} rest exposures / {span:.2f} s (needs >= {GATE['min_exposures']} or >= {GATE['min_seconds']} s)")
    if kind == 'ring':
        if tilt_deg is None or tilt_deg > GATE['max_tilt_deg']:
            reasons.append(f"local plane {tilt_deg if tilt_deg is None else round(tilt_deg, 1)} deg from the table (max {GATE['max_tilt_deg']})")
        if bottom_m is None:
            reasons.append('object rest bottom unknown (cannot check the support top)')
        elif abs(top_m - bottom_m) > GATE['max_top_gap_m']:
            reasons.append(f"support top {top_m * 1e3:.1f} mm vs object bottom {bottom_m * 1e3:.1f} mm above the table "
                           f"(max gap {GATE['max_top_gap_m'] * 1e3:.0f} mm)")
    return dict(rule=GATE['rule'], kind=kind, accepted=not reasons, reasons=reasons, exposures=len(ex),
                seconds=round(span, 3), tiltToTableDeg=None if tilt_deg is None else round(float(tilt_deg), 2),
                topAboveTableM=None if top_m is None else float(top_m),
                objectBottomAboveTableM=None if bottom_m is None else float(bottom_m))
PLANE = dict(min_inlier=.5, max_up_deg=5., candidate_up_deg=10., planes=5, rest_max=30, ring_px=121, hand_touch_px=15,
             hand_touch_fraction=.02, base_below_tol_m=.006, base_above_max_m=.04)
# 01 board-plane fallback (2026-11-30, user-approved): on a recording whose world is the recorded table ChArUco board
# (01 gUpWorld from 'board_normal_camera_check', board face z = 0), an unreliable measured table (inlier ratio below
# min_inlier AND more than max_up_deg from the board up) is replaced by the board plane (normal = gUpWorld, height 0),
# unless the resting cup's lowest stereo points show it stands on the board in no rest phase (closest phase off by
# more than cup_on_board_max_m; then flagged). The measured fit is kept as diagnostics. Recordings without a board frame are
# unchanged (no new fields).
BOARD = dict(rule='board-table-v1', up_source='board_normal_camera_check', cup_on_board_max_m=.02,
             min_object_points=100,
             # 2026-11-30: the 009 calibration board was shown on an iPad lying on the table, so the board world z = 0
             # is the iPad screen, not the table. The fallback table is the board-parallel plane boardAboveTableM below
             # the board (009: iPad 5.9 mm). A recording that does not declare it gets no fallback (unknown offset).
             # Development: S02_BOARD_ABOVE_TABLE_M=<m>.
             board_above_table_m=(float(os.environ['S02_BOARD_ABOVE_TABLE_M'])
                                  if os.environ.get('S02_BOARD_ABOVE_TABLE_M') else None))
BOARD['enabled'] = BOARD['board_above_table_m'] is not None     # env override only (dev); see board_above_table()


def board_above_table(view):
    """(metres, source) of the board carrier height for this delivery, or None when the board-plane rule is off.
    2026-11-30: the 01 delivery carries a top-level boardAboveTableM {valueM, sigmaM, source 'user_declared' |
    'default'} (a per-recording QC setting, default 0 = the board lies on the table). Env S02_BOARD_ABOVE_TABLE_M
    overrides it (development). A delivery without the block (older deliveries) gets None: no board fallback, output
    byte-identical to before. The value is only used on a board-mode world (board_up), ignored otherwise."""
    if BOARD['board_above_table_m'] is not None:
        return float(BOARD['board_above_table_m']), 'env:S02_BOARD_ABOVE_TABLE_M'
    block = (view or {}).get('boardAboveTableM')
    if isinstance(block, dict) and block.get('valueM') is not None:
        return float(block['valueM']), f"delivery:{block.get('source') or 'default'}"
    return None


TABLE_PLANE = dict(max_offset_m=.001, max_angle_deg=1.)


def table_plane_world(view, board, above_m):
    """01 delivery boardAboveTableM.tablePlaneWorld {normal, offsetM, source}: the table plane normal . x + offsetM = 0
    in the world (2026-12-01). None when absent. Compared with board - boardAboveTableM (plane z = -above along the
    board up): agrees within TABLE_PLANE (offset at the world origin along the board up, and angle)."""
    blk = ((view or {}).get('boardAboveTableM') or {}).get('tablePlaneWorld')
    if not isinstance(blk, dict) or blk.get('normal') is None or blk.get('offsetM') is None:
        return None
    n = np.asarray(blk['normal'], float)
    norm = float(np.linalg.norm(n))
    up = np.asarray(board, float) / np.linalg.norm(board)
    n, off = n / norm, float(blk['offsetM']) / norm
    if n @ up < 0:
        n, off = -n, -off
    z0 = -off / float(n @ up)                                   # the plane's height at the world origin, along the board up
    ang = float(np.degrees(np.arccos(np.clip(n @ up, -1, 1))))
    d_off = z0 - (-above_m)
    agrees = abs(d_off) <= TABLE_PLANE['max_offset_m'] and ang <= TABLE_PLANE['max_angle_deg']
    return dict(normal=n.tolist(), offsetM=off, centroid=(z0 * up).tolist(), source=blk.get('source'), agrees=bool(agrees),
                heightAtOriginM=round(z0, 6), offsetVsBoardTableM=round(d_off, 6), angleToBoardUpDeg=round(ang, 4),
                disagreement=None if agrees else 'offset %.1f mm, angle %.2f deg' % (d_off * 1e3, ang))


def board_up(view):
    """01 board world 'up' (unit gUpWorld) when the delivery's world is a recorded calibration board, else None."""
    if not view or view.get('upWorld') is None or view.get('upSource') != BOARD['up_source']:
        return None
    up = np.asarray(view['upWorld'], float)
    return up / np.linalg.norm(up)


def board_plane_decision(up, inlier_ratio, angle_deg, rest_bottoms):
    """-> (apply, reason). rest_bottoms: the resting cup's lowest stereo point height (2nd percentile along up, in the
    board world) per rest phase with enough points."""
    if inlier_ratio >= PLANE['min_inlier'] or angle_deg is None or angle_deg <= PLANE['max_up_deg']:
        return False, 'measured table reliable (inlier ratio >= %.2f or within %.0f deg of the board up)' % (
            PLANE['min_inlier'], PLANE['max_up_deg'])
    if not rest_bottoms:
        return False, 'measured table unreliable, but no resting-cup stereo points to confirm the cup stands on the board'
    # the board is the table when the cup stands on it in at least one rest phase (the closest one); a rest on a raised
    # support in the other phase is then found against the board plane like any other support
    near = float(min(rest_bottoms, key=abs))
    if abs(near) > BOARD['cup_on_board_max_m']:
        return False, 'measured table unreliable, but in no rest phase does the cup bottom lie within %.0f cm of the ' \
                      'board plane (closest %.1f cm)' % (BOARD['cup_on_board_max_m'] * 100, near * 100)
    return True, 'measured table unreliable; resting cup bottom %.1f cm from the board plane' % (near * 100)


BOARD_TABLE = dict(max_offset_m=.003, max_angle_deg=3.)


def measured_vs_table(board, nrm, centroid, obj_pts, above_m):
    """The measured plane against the 01 board table (z = -above along the board up): its height above that table under
    the resting object (median of its points, else the origin) and its angle to the board up."""
    n = np.asarray(nrm, float) / np.linalg.norm(nrm)
    up = np.asarray(board, float) / np.linalg.norm(board)
    if n @ up < 0:
        n = -n
    off = -float(n @ np.asarray(centroid, float))
    c = np.median(obj_pts, 0) if len(obj_pts) else np.zeros(3)
    h_face = float((c - (c @ n + off) / (n @ up) * up) @ up)      # measured plane height along the board up (face = 0)
    return dict(heightAboveTableM=round(h_face + above_m, 5), heightVsBoardFaceM=round(h_face, 5),
                angleToBoardUpDeg=round(float(np.degrees(np.arccos(np.clip(n @ up, -1, 1)))), 3))


BOARD_FACE = dict(rule='board-face-v1', min_above_m=.002, max_angle_deg=5., face_tol_m=.002, base_tol_m=.0025)


def board_face_check(board, nrm, centroid, obj_pts, above_m, angle_deg):
    """Is the measured table the board carrier's face? (board world, declared boardAboveTableM >= min_above_m)
    -> dict(applies, reason, faceHeightM, baseBelowPlaneM, ...). faceHeightM: the measured plane's height along the
    board up under the resting object (board face = 0); baseBelowPlaneM: the object's base (2nd percentile of its lowest
    10 % stereo points) relative to the measured plane."""
    out = dict(rule=BOARD_FACE['rule'], applies=False, angleDeg=round(float(angle_deg), 2), boardAboveTableM=above_m)
    if above_m < BOARD_FACE['min_above_m']:
        return dict(out, reason='declared board height below %.0f mm: board face = table' % (BOARD_FACE['min_above_m'] * 1e3))
    if len(obj_pts) < BOARD['min_object_points']:
        return dict(out, reason='too few resting-object points')
    n = np.asarray(nrm, float) / np.linalg.norm(nrm)
    up = np.asarray(board, float) / np.linalg.norm(board)
    if n @ up < 0:
        n = -n
    off = -float(n @ np.asarray(centroid, float))
    h = obj_pts @ up
    base = obj_pts[h <= np.percentile(h, 10)]
    gap = float(np.percentile(base @ n + off, 2))
    c = np.median(obj_pts, 0)
    face = float((c - (c @ n + off) / (n @ up) * up) @ up)          # plane height under the object, along the board up
    out.update(faceHeightM=round(face, 5), baseBelowPlaneM=round(gap, 5))
    if angle_deg > BOARD_FACE['max_angle_deg']:
        return dict(out, reason='measured plane not board-parallel')
    if abs(face) > BOARD_FACE['face_tol_m']:
        return dict(out, reason='measured plane is not at the board face (%.1f mm)' % (face * 1e3))
    if abs(gap + above_m) > BOARD_FACE['base_tol_m']:
        return dict(out, reason='object base %.1f mm from the measured plane, not about the board height below it' % (gap * 1e3))
    return dict(out, applies=True, reason='measured plane is the board face; table = board - boardAboveTableM '
                                          '(object base %.1f mm below the face, declared %.1f mm)' % (-gap * 1e3, above_m * 1e3))


def multi_plane(P, thr, up, base_pts):
    """Open3D segment_plane iterated on the remaining points; candidates with a normal within candidate_up_deg of
    up; keep the plane under the object base (2nd-percentile base height in [-tol, max]): a gap under 15 mm first,
    then the larger inlier set. Returns (n, centroid, inlier mask over P, inlier points, fit info) or None."""
    pass                        # (Open3D no longer used here)
    rest = np.arange(len(P))
    cands = []
    for k in range(PLANE['planes']):
        if len(rest) < 200:
            break
        # 2026-12-01: seeded numpy RANSAC (ransac_plane) instead of Open3D segment_plane, whose parallel RANSAC gave
        # different planes on identical inputs (009 auto-04)
        _, _, mask_k, _ = ransac_plane(P[rest], thr, rng_seed=k, iters=1000)
        inl = np.flatnonzero(mask_k)
        if len(inl) < 100:
            break
        idx = rest[inl]
        Q = P[idx]
        c = Q.mean(0)
        nn = np.linalg.svd(Q - c)[2][-1]
        if nn @ up < 0:
            nn = -nn
        ang = float(np.degrees(np.arccos(np.clip(nn @ up, -1, 1))))
        if ang <= PLANE['candidate_up_deg']:
            gap = float(np.percentile((base_pts - c) @ nn, 2)) if len(base_pts) >= 50 else None
            cands.append(dict(n=nn, c=c, idx=idx, angle=ang, gap=gap, inl=len(idx) / len(P)))
        rest = np.setdiff1d(rest, idx)
    ok = [q for q in cands if q['gap'] is not None and -PLANE['base_below_tol_m'] <= q['gap'] <= PLANE['base_above_max_m']]
    if not ok:
        return None
    best = min(ok, key=lambda q: (abs(q['gap']) > .015, -len(q['idx'])))
    mask = np.zeros(len(P), bool)
    mask[best['idx']] = True
    details = [dict(angleDeg=round(q['angle'], 2), offsetM=round(-float(q['n'] @ q['c']), 5), inlierRatio=round(q['inl'], 4),
                    baseGapM=None if q['gap'] is None else round(q['gap'], 5), chosen=q is best) for q in cands]
    return best['n'], best['c'], mask, P[best['idx']], dict(rule='multi_plane_under_object_base', candidates=len(cands),
                                                             baseGapM=best['gap'], candidateAnglesDeg=[round(q['angle'], 2) for q in cands],
                                                             _candidateDetails=details)


def _touched(M, i, min_px):
    """Both eyes see the target and the (dilated) hand does not touch it in either eye -> False."""
    import cv2
    k_ = np.ones((PLANE['hand_touch_px'], PLANE['hand_touch_px']), np.uint8)
    return any(M[e]['cup'][i].sum() < min_px or (M[e]['cup'][i] & (cv2.dilate(M[e]['hand'][i].astype(np.uint8), k_) > 0)).sum()
               > PLANE['hand_touch_fraction'] * M[e]['cup'][i].sum() for e in (0, 1))
VERSION = ('support-base-v4-20261201: FoundationStereo (02 layer-1 depth) table ring RANSAC + local rest-phase support; '
           'weak plane -> seeded multi-plane under the resting object, plane confidence, unoccluded end rest; '
           'board world with declared boardAboveTableM: table = board - boardAboveTableM, board as support (board-table-v1)')


def _rel(q):
    """Result URL by the shared rule (s02_seg_source.page_url); development files carry urlBase 'dev'."""
    from s02_seg_source import page_url
    url, base = page_url(q)
    _BASES.add(base)
    return url


_BASES = set()


def _abs(url, pointer=None):
    from s02_seg_source import url_path
    if Path(url).is_absolute():          # older development pointers wrote absolute paths
        return Path(url)
    return url_path(url, pointer)


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def ransac_plane(P, thr, rng_seed=0, iters=300):
    rng = np.random.default_rng(rng_seed)
    best = None
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs((P - a) @ n) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    Q = P[best]
    centroid = Q.mean(0)
    n = np.linalg.svd(Q - centroid)[2][-1]
    return n, centroid, best, Q


def unpack_any(path, key):
    from s4_track import unpack
    return unpack(path, key)


def _wide_rest_points(seg, M, depth, src, cloud, base, n, CFG):
    """Table points on a wider ring around the object on up to rest_max exposures before the first / after the last
    02 grasp (layer-1 contact port); empty without a contact port."""
    import cv2
    if not base.get('touchPath'):
        return np.zeros((0, 3))
    tz = np.load(base['touchPath'], allow_pickle=False)
    # 03 three-state rule: grasp is carried over -1 exposures (a -1 run is not a release), so it is used as is;
    # rest exposures must be known no-grasp (an uncertain exposure may still be in contact)
    g = np.asarray(tz['grasp'], bool)
    known = np.asarray(tz['known'], bool)
    if not g.any():
        return np.zeros((0, 3))
    fg, lg = int(np.argmax(g)), n - 1 - int(np.argmax(g[::-1]))
    idx = ([i for i in range(0, fg) if known[i]][:PLANE['rest_max']]
           + [i for i in range(lg + 1, n) if known[i]][-PLANE['rest_max']:])
    f_, cx_, cy_ = cloud.Q[2, 3], -cloud.Q[0, 3], -cloud.Q[1, 3]
    out = []
    for i in idx:
        mask = cv2.remap(M[0]['cup'][i].astype(np.uint8), *cloud.maps[0], cv2.INTER_NEAREST) > 0
        cam = src.rows[i]['camera']
        if mask.sum() < CFG['min_mask_pixels'] or not cam.get('valid'):
            continue
        hand = cv2.remap(M[0]['hand'][i].astype(np.uint8), *cloud.maps[0], cv2.INTER_NEAREST) > 0
        d = depth[i]
        ys = np.nonzero(mask)[0]
        ring = cv2.dilate(mask.astype(np.uint8), np.ones((PLANE['ring_px'], PLANE['ring_px']), np.uint8)) > 0
        ring &= ~(cv2.dilate((mask | hand).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (d > 0)
        ring[:int(ys.min() + .6 * (ys.max() - ys.min()))] = False
        vv, uu = np.nonzero(ring)
        if len(vv) <= 120:
            continue
        sel = np.linspace(0, len(vv) - 1, 400).astype(int)
        vv, uu = vv[sel], uu[sel]
        Rc, tc = np.asarray(cam['R_cam_from_reference'], float), np.asarray(cam['t_cam_from_reference_m'], float)
        Z = d[vv, uu]
        out.append(((np.c_[(uu - cx_) * Z / f_, (vv - cy_) * Z / f_, Z] @ cloud.R0) - tc) @ Rc)
    return np.concatenate(out) if out else np.zeros((0, 3))


def _gate(phase_row, kind, exposures, src, tilt, top, bottom):
    times = getattr(src, 'times', None)
    ts = [float(times[i]) for i in exposures] if times is not None and len(exposures) else None
    g = local_support_gate(kind, exposures, ts, None if kind == 'hidden' else tilt, top, bottom)
    phase_row['localSupportGate'] = g
    return g


def run(seg):
    import cv2
    import s4_track as T
    from s4_object import ObjectModel
    from v7_stereo_pointcloud import StereoCloud
    from s02_seg_source import source_inputs
    from s02_base import load_base
    from s02_depth_cache import DepthCache
    started = time.perf_counter()
    CFG = T.CONFIG
    base = load_base(seg)
    src = source_inputs(seg)
    n = len(src.rows)
    first = cv2.imread(src.exposure(0)[1][0]['source_image'])
    H, W = first.shape[:2]
    model = ObjectModel(src.shape['object_id'], src.calibration, W, selection=(getattr(src, 'view', None) or {}).get('objectModel'))
    M = T.masks(Path(base['segmentationDir']), trim_support_rule=model.symmetry_axis is not None)
    depth = DepthCache(base['depthPath'])
    if len(depth) != n or len(M[0]['cup']) != n:
        raise ValueError('02 layer-1 perception does not cover this segment')
    cloud = StereoCloud(model, (W, H))
    f_, cx_, cy_ = cloud.Q[2, 3], -cloud.Q[0, 3], -cloud.Q[1, 3]
    table, local, obj = [], dict(start=[], end=[]), []
    obj_phase = dict(start=[], end=[])
    used = dict(start=[], end=[])
    end_excluded = []
    for i in range(n):
        if not (i < CFG['table_frames'] or n - 1 - i < CFG['table_frames']):
            continue
        mask = cv2.remap(M[0]['cup'][i].astype(np.uint8), *cloud.maps[0], cv2.INTER_NEAREST) > 0
        if mask.sum() < CFG['min_mask_pixels']:
            continue
        hand = cv2.remap(M[0]['hand'][i].astype(np.uint8), *cloud.maps[0], cv2.INTER_NEAREST) > 0
        d = depth[i]
        cam = src.rows[i]['camera']
        if not cam.get('valid'):
            continue
        Rc, tc = np.asarray(cam['R_cam_from_reference'], float), np.asarray(cam['t_cam_from_reference_m'], float)
        to_ref = lambda vv, uu: ((np.c_[(uu - cx_) * d[vv, uu] / f_, (vv - cy_) * d[vv, uu] / f_, d[vv, uu]] @ cloud.R0) - tc) @ Rc
        phase = 'start' if i < CFG['table_frames'] else 'end'
        occluded_end = V2 and phase == 'end' and _touched(M, i, CFG['min_mask_pixels'])
        if occluded_end:
            end_excluded.append(i)
        else:
            used[phase].append(i)
        ys = np.nonzero(mask)[0]
        low = int(ys.min() + .6 * (ys.max() - ys.min()))
        for key, outer in (('table', 61), ('local', CFG['local_ring_px'])):
            ring = cv2.dilate(mask.astype(np.uint8), np.ones((outer, outer), np.uint8)) > 0
            ring &= ~(cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~hand & (d > 0)
            ring[:low] = False
            vv, uu = np.nonzero(ring)
            if len(vv) > 120:
                sel = np.linspace(0, len(vv) - 1, 400).astype(int)
                if key == 'table':
                    table.append(to_ref(vv[sel], uu[sel]))
                elif not occluded_end:
                    local[phase].append(to_ref(vv[sel], uu[sel]))
        vv, uu = np.nonzero(mask & (d > 0))
        if len(vv) > 50 and not occluded_end:
            sel = np.linspace(0, len(vv) - 1, 200).astype(int)
            obj.append(to_ref(vv[sel], uu[sel]))
            obj_phase[phase].append(obj[-1])
    P = np.concatenate(table) if table else np.zeros((0, 3))
    warnings, table_source = [], 'rest-frame ring around the object'
    if len(P) < 300:
        # Fallback (object not segmented at rest, e.g. identity not confirmed there): every depth point of the
        # cached ROI that no mask claims (not target / hand / competitor), sampled over the segment; the dominant
        # plane is the table.
        others = [k for k in np.load(Path(base['segmentationDir']) / 'masks-eye0.npz', allow_pickle=False).files
                  if k.startswith('other_')]
        O = [unpack_any(Path(base['segmentationDir']) / 'masks-eye0.npz', k) for k in others]
        pts, cam_pos = [], []
        for i in range(0, n, 3):
            cam = src.rows[i]['camera']
            if not cam.get('valid'):
                continue
            d = depth[i]
            if not (d > 0).any():
                continue
            claimed = M[0]['cup'][i] | M[0]['hand'][i]
            for o in O:
                claimed = claimed | o[i]
            claimed = cv2.remap(claimed.astype(np.uint8), *cloud.maps[0], cv2.INTER_NEAREST) > 0
            vv, uu = np.nonzero((d > 0) & ~cv2.dilate(claimed.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool))
            if len(vv) < 200:
                continue
            sel = np.linspace(0, len(vv) - 1, 300).astype(int)
            Rc, tc = np.asarray(cam['R_cam_from_reference'], float), np.asarray(cam['t_cam_from_reference_m'], float)
            Z = d[vv[sel], uu[sel]]
            pts.append(((np.c_[(uu[sel] - cx_) * Z / f_, (vv[sel] - cy_) * Z / f_, Z] @ cloud.R0) - tc) @ Rc)
            cam_pos.append(-Rc.T @ tc)
        P = np.concatenate(pts) if pts else np.zeros((0, 3))
        if len(P) < 300:
            raise ValueError('too few table points (no rest-frame ring and no free depth in the segment)')
        table_source = 'fallback: unclaimed depth of the segment (object not segmented at rest)'
        warnings.append('table plane from the fallback (no rest-frame ring around the object); object rests unknown')
        if not obj and cam_pos:
            obj.append(np.asarray(cam_pos))          # orient the normal toward the camera (above the table)
    nrm, centroid, inl, Q = ransac_plane(P, CFG['table_ransac_m'])
    O = np.concatenate(obj) if obj else np.zeros((0, 3))
    if len(O) and np.median((O - centroid) @ nrm) < 0:          # normal up = toward the object
        nrm = -nrm
    fit, up = None, None
    if V2:
        if getattr(src, 'view', None) is not None and src.view.get('upWorld') is not None:
            up = np.asarray(src.view['upWorld'], float)
            up = up / np.linalg.norm(up)
        ang0 = float(np.degrees(np.arccos(np.clip(abs(nrm @ up), -1, 1)))) if up is not None else None
        fit = dict(rule='single_ransac', initialInlierRatio=float(inl.mean()), initialAngleToUpDeg=ang0,
                   endRestExcludedOccluded=len(end_excluded))
        if inl.mean() < PLANE['min_inlier'] or (ang0 is not None and ang0 > PLANE['max_up_deg']):
            ref = up if up is not None else nrm
            extra = _wide_rest_points(seg, M, depth, src, cloud, base, n, CFG)
            P2 = np.concatenate([P, extra]) if len(extra) else P
            OB = np.concatenate(obj_phase['start']) if obj_phase['start'] else O
            base_pts = OB[(OB @ ref) <= np.percentile(OB @ ref, 10)] if len(OB) >= 100 else np.zeros((0, 3))
            mp = multi_plane(P2, CFG['table_ransac_m'], ref, base_pts)
            if mp is not None:
                nrm, centroid, inl, Q, info = mp
                P = P2
                if len(O) and np.median((O - centroid) @ nrm) < 0:
                    nrm = -nrm
                candidate_details = info.pop('_candidateDetails', None)
                fit.update(info, widePoints=int(len(extra)))
            else:
                fit['rule'] = 'single_ransac (multi-plane: no plane under the object base)'
    candidate_details = locals().get('candidate_details')
    above_decl = board_above_table(getattr(src, 'view', None))
    board = board_up(getattr(src, 'view', None)) if (V2 and above_decl is not None) else None
    board_info = None
    if board is not None and fit is not None:
        ang_b = float(np.degrees(np.arccos(np.clip(abs(nrm @ board), -1, 1))))
        measured = dict(normalReference=nrm.tolist(), offsetM=-float(nrm @ centroid), inlierRatio=float(inl.mean()),
                        angleToBoardUpDeg=ang_b, rule=fit['rule'], points=int(len(P)))
        above_t = above_decl[0]                         # the table is this far below the board face (world z = 0)
        bottoms = {}
        for ph in ('start', 'end'):
            OPb = np.concatenate(obj_phase[ph]) if obj_phase[ph] else np.zeros((0, 3))
            if len(OPb) >= BOARD['min_object_points']:
                bottoms[ph] = float(np.percentile(OPb @ board, 2)) + above_t      # above the table plane
        # board-table-v1 (2026-12-01): on a board world whose delivery declares boardAboveTableM, 01's geometry is
        # authoritative: the table is the board-parallel plane boardAboveTableM below the board face. The measured 02 fit
        # is a diagnostic only (its height under the resting object and its angle against that table; flagged beyond
        # BOARD_TABLE limits). The board carrier itself is offered as a support of height boardAboveTableM.
        OB0 = np.concatenate(obj_phase['start']) if obj_phase['start'] else (
            np.concatenate(obj_phase['end']) if obj_phase['end'] else np.zeros((0, 3)))
        dev = measured_vs_table(board, nrm, centroid, OB0, above_t)
        measured.update(dev)
        flagged = bool(dev.get('heightAboveTableM') is not None and abs(dev['heightAboveTableM']) > BOARD_TABLE['max_offset_m']
                       or ang_b > BOARD_TABLE['max_angle_deg'])
        measured['flagged'] = flagged
        apply, reason = True, '01 board world with declared boardAboveTableM: table = board - boardAboveTableM ' \
                              '(%.1f mm); measured 02 fit kept as diagnostic' % (above_t * 1e3)
        board_info = dict(rule=BOARD['rule'], applied=apply, reason=reason,
                          boardUp=board.tolist(), boardAboveTableM=above_t,
                          restCupBottomAboveTableM=bottoms, measuredFit=measured, measuredFitFlagged=flagged,
                          **({'candidates': candidate_details} if candidate_details else {}))
        if flagged:
            warnings.append('measured 02 table fit deviates from the 01 board table: %s mm / %.1f deg'
                            % (None if dev.get('heightAboveTableM') is None else round(dev['heightAboveTableM'] * 1e3, 1), ang_b))
        thr = CFG['table_ransac_m']
        nrm, centroid = board.copy(), -above_t * board     # table plane: world z = -boardAboveTableM
        tp = table_plane_world(getattr(src, 'view', None), board, above_t)
        table_from = '01 board - boardAboveTableM'
        if tp is not None:
            board_info['tablePlaneWorld'] = tp
            if tp['agrees']:
                nrm, centroid = tp['normal'], tp['centroid']
                table_from = '01 tablePlaneWorld'
            else:
                warnings.append('01 tablePlaneWorld disagrees with board - boardAboveTableM (%s); board - boardAboveTableM '
                                'used' % tp['disagreement'])
        nrm = np.asarray(nrm, float); centroid = np.asarray(centroid, float)
        inl = np.abs((P - centroid) @ nrm) <= thr
        Q = P[inl] if inl.any() else np.zeros((1, 3))
        fit = dict(fit, rule='01_board_table', source=table_from)
    off = -float(nrm @ centroid)
    board_applied = bool(board_info and board_info['applied'])
    tab = dict(normalReference=nrm.tolist(), offsetM=off,
               source=('01 board world: table plane boardAboveTableM below the board face; measured 02 fit kept in diagnostics'
                       if board_applied else '02 layer-1 FoundationStereo depth, ' + table_source),
               inlierFraction=float(inl.mean()), rmsM=float(np.sqrt(np.mean(((Q - centroid) @ nrm) ** 2))), points=int(len(P)))
    if V2:
        tab.update(inlierRatio=tab['inlierFraction'],
                   angleToUpDeg=float(np.degrees(np.arccos(np.clip(abs(nrm @ up), -1, 1)))) if up is not None else None, fit=fit)
    if board_info is not None:
        tab['diagnostics'] = dict(measuredFit=board_info['measuredFit'])
    supports, rests, phases = [], {}, {}
    for phase, edge in (('start', 'pre_contact'), ('end', 'post_release')):
        pts = np.concatenate(local[phase]) if local[phase] else np.zeros((0, 3))
        if len(pts) < 300:
            rests[edge] = 'unknown'
            phases[phase] = dict(status='unavailable', reason='too few points at the object base', points=int(len(pts)))
            continue
        # the object's own lowest depth points above the table (2nd percentile): a support hidden under / inside the
        # object's outline (a pad smaller than the ring) still lifts the object
        OP = np.concatenate(obj_phase[phase]) if obj_phase[phase] else np.zeros((0, 3))
        obj_low = float(np.percentile(OP @ nrm + off, 2)) if len(OP) >= 100 else None
        lift_thr = CFG['local_support_min_m'] + SUPPORT['object_lift_extra_m']
        base_gap = None
        # plane refitted: low confidence (the 01 board plane is a calibrated plane, not a weak refit)
        weak = bool(V2 and fit is not None and fit.get('rule') not in ('single_ransac', '01_board_plane'))
        if weak and len(OP) >= 100:
            # the object base: its lowest 10 % stereo points; the gap is their 2nd percentile above the plane, and
            # the decision threshold grows with the plane noise (rmsM)
            hh = OP @ nrm + off
            base_gap = float(np.percentile(hh[hh <= np.percentile(hh, 10)], 2))
            lift_thr = max(lift_thr, lift_thr + 2 * float(np.sqrt(np.mean(((Q - centroid) @ nrm) ** 2))))
        ln, lc, linl, LQ = ransac_plane(pts, CFG['table_ransac_m'])
        if ln @ nrm < 0:
            ln = -ln
        h = LQ @ nrm + off
        above = float(np.median(h))
        tilt = float(np.degrees(np.arccos(np.clip(ln @ nrm, -1, 1))))
        phases[phase] = dict(status='complete', heightAboveTableM=above, tiltToTableDeg=tilt, inlierFraction=float(linl.mean()),
                             points=int(len(pts)), exposures=used[phase], objectLowestAboveTableM=obj_low)
        if V2:
            phases[phase].update(objectBaseGapM=base_gap, hiddenSupportThresholdM=lift_thr)
        lift = base_gap if weak and base_gap is not None else obj_low
        if board_applied and phase in (board_info.get('restCupBottomAboveTableM') or {}) \
                and abs(board_info['restCupBottomAboveTableM'][phase]) <= BOARD['cup_on_board_max_m']:
            # board plane: the resting cup's lowest stereo points lie on the board (within cup_on_board_max_m, the
            # same test that chose the board) -> it rests on the board; the noisy local ring / visible-lowest-point
            # heights (a few mm, the cup's bottom edge is not visible) do not make a support here
            phases[phase]['restsOnBoard'] = True
            rests[edge] = 'table'
        elif GATE['enabled'] and (above > CFG['local_support_min_m'] or (lift is not None and lift > lift_thr)) and not \
                _gate(phases[phase], 'ring' if above > CFG['local_support_min_m'] else 'hidden', used[phase], src, tilt,
                      above if above > CFG['local_support_min_m'] else obj_low, obj_low)['accepted']:
            rests[edge] = 'table'             # local support rejected by the gate (reason in restPhases[phase])
        elif above > CFG['local_support_min_m']:
            sid = f'support-{phase}'
            proj = LQ - np.outer(LQ @ nrm + off - above, nrm)
            c = proj.mean(0)
            ax = np.linalg.svd(proj - c, full_matrices=False)[2][:2]
            ext = [float(np.percentile(np.abs((proj - c) @ a), 95)) for a in ax]
            supports.append(dict(id=sid, topHeightAboveTableM=above, centerReferenceM=c.tolist(), halfExtentsM=ext,
                                 halfExtentAxesReference=ax.tolist(),
                                 extentNote='visible ring around the object base only (lower bound of the support)'))
            rests[edge] = sid
        elif lift is not None and lift > lift_thr:
            # the ring sees the table, but the object itself stands higher: a support inside its footprint
            sid = f'support-{phase}'
            OPp = OP[(OP @ nrm + off) < obj_low + .01]
            proj = OPp - np.outer(OPp @ nrm + off - obj_low, nrm)
            c = proj.mean(0)
            ax = np.linalg.svd(proj - c, full_matrices=False)[2][:2]
            ext = [float(np.percentile(np.abs((proj - c) @ a), 95)) for a in ax]
            supports.append(dict(id=sid, topHeightAboveTableM=obj_low, centerReferenceM=c.tolist(), halfExtentsM=ext,
                                 halfExtentAxesReference=ax.tolist(), source='object lowest depth points above the table',
                                 heightIsUpperBound=True, heightConfidence=.3,
                                 extentNote='object base footprint (the support is at least this large)'))
            rests[edge] = sid
        else:
            rests[edge] = 'table'
    if board_applied:
        supports.append(dict(id='board', topHeightAboveTableM=float(board_info['boardAboveTableM']), source='01 board carrier',
                             normalReference=board_info['boardUp'],
                             extentNote='the calibration board carrier (height boardAboveTableM above the table); extent not measured'))
    timing = dict(total=round(time.perf_counter() - started, 1))
    report = dict(schema='ego-08-support-surfaces-v1', owner='02', clip=seg, frame='reference', units='m',
                  methodId=METHOD, solverVersion=VERSION, upSource='measured_table_normal (oriented toward the object)',
                  table=tab, supports=supports, cupRestsOn=rests, restPhases=phases, timingSeconds=timing, warnings=warnings,
                  base=dict(pointerSha256=base['pointerSha256'], deliverySha256=base['pointer']['deliverySha256']),
                  semantics='image-derived (FoundationStereo); not metrology; unknown stays explicit')
    if board_info is not None:
        # only on recordings with a 01 board world (others keep the old output byte for byte)
        report['boardPlane'] = {k: v for k, v in board_info.items() if k != 'measuredFit'}
        if board_applied:
            report.update(upSource='01_board_plane', supportSource='01_board_plane')
    return report, base


def publish(seg, report, base, work):
    from s02_seg_source import result_dir, base_manifest
    work = Path(work)
    work.mkdir(parents=True, exist_ok=False)
    path = work / 'support-surfaces.json'
    path.write_text(json.dumps(report, indent=1), encoding='utf8')
    rel = _rel
    bm = base_manifest(seg)
    pointer = dict(schema='ego-08-support-index-v1', status='complete', owner='02', clip=seg, methodId=METHOD, layer='support',
                   outputHz=30, deliverySha256=bm.get('deliverySha256'), samplingIdentitySha256=bm['samplingIdentitySha256'],
                   targetRevision=bm.get('targetRevision'), supportUrl=rel(path), supportSha256=_sha(path),
                   solverVersion=VERSION, consumes=dict(object_perception_base=base['pointerSha256']),
                   cupRestsOn=report['cupRestsOn'], optional=True, contract08Changed=False,
                   **({'boardPlane': dict(rule=report['boardPlane']['rule'], applied=report['boardPlane']['applied'],
                                          boardUp=report['boardPlane']['boardUp'])} if report.get('boardPlane') else {}),
                   **({'urlBase': 'dev'} if 'dev' in _BASES else {}))
    target = result_dir(seg) / POINTER
    tmp = target.with_suffix('.tmp')
    tmp.write_text(json.dumps(pointer), encoding='utf8')
    from s02_seg_source import replace_file
    replace_file(tmp, target)
    return target


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--clip', required=True)
    ap.add_argument('--work', required=True)
    ap.add_argument('--publish', action='store_true')
    a = ap.parse_args()
    report, base = run(a.clip)
    if a.publish:
        print(json.dumps(dict(pointer=str(publish(a.clip, report, base, a.work)))), flush=True)
    else:
        Path(a.work).mkdir(parents=True, exist_ok=True)
        Path(a.work, 'support-surfaces.json').write_text(json.dumps(report, indent=1), encoding='utf8')
    print(json.dumps(dict(table={k: report['table'][k] for k in ('inlierFraction', 'rmsM', 'points')}, cupRestsOn=report['cupRestsOn'],
                          phases={k: v.get('heightAboveTableM') for k, v in report['restPhases'].items()}, timing=report['timingSeconds'])))
