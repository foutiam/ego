"""02 layer 1, optional EXO view (development, S02_EXO=1; see outputs/dev02-exo-20261130/INTERFACE.md).

When the delivery carries EXO (s02_seg_source.exo_view), the cup and the hand are segmented in the EXO video with
SAM 2, prompted without any later-layer pose: the cup box is the 07 model projected at the head-stereo cup centre
(this base's own masks + depth), the hand box the 01 wrist projected. Three stages, each a separate process:

  prepare   (fpose env, CPU)   seeds, prompts, the paired EXO frames as JPEGs          -> <out>/prep.json, frames/
  sam       (perception env)   SAM 2 video, GPU lease                                  -> <out>/sam-raw.npz
  finalize  (fpose env, CPU)   run-length masks + per-exposure quality                 -> <out>/exo-masks.npz, exo-summary.json

  python s02_exo_masks.py --clip seg-... --segmentation <base seg dir> --depth <base depth.npz> --output <dir> --stage ...
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

VIEWER = Path(__file__).resolve().parents[1]
ROOT = VIEWER.parents[2]
for p in (str(ROOT / 'scripts'), str(ROOT / 'code'), str(VIEWER / 'compute')):
    if p not in sys.path:
        sys.path.insert(0, p)

SCHEMA = 'ego-02-exo-masks-v1'
# 2026-12-01 (generic objects): the EXO prompt is the head mask's own 3D points (head stereo depth) extruded away from
# the head camera by the object's smallest model extent, projected into EXO (filled convex hull). No orientation guess
# (the old prompt rendered the model upright at the seed, which assumed an upright cup)
# 2026-12-01 GPU A/B (016 auto-06 carton, 009 auto-04 cup; EXO IoU of the 02 poses vs the masks): no single variant
# is best for both (v1 0.78 / no cup prompt, v2 0.53 / 0.77, v3 0.68 / 0.75), so the variant is chosen by the
# model's symmetry kind (scope 2026-12-01: cups and the carton only):
#   v1 no outlier filter, far side = extrusion along the head ray        (carton: discrete / none)
#   v2 points within 0.5 x diameter of their median, far side = mirror   (cups: continuous axis)
#   v3 points within 1 x diameter, far side = mirror + extrusion          (not used by default)
PROMPT_VARIANTS = dict(v1=dict(radius_frac=None, mirror=False, extrude=True), v2=dict(radius_frac=.5, mirror=True, extrude=False),
                       v3=dict(radius_frac=1., mirror=True, extrude=True))
PROMPT_BY_KIND = dict(continuous_axis='v2', discrete='v1', none='v1')
PROMPT_RULE = 'exo-prompt-headpoints-v4-bykind(continuous_axis:v2,discrete:v1,none:v1)'
# v3 (history):   # v3: head points beyond the model diameter from their median dropped; far side = mirror + extrusion by the smallest extent; prompt frame = largest head mask per window
CONFIG = dict(prompt_every_s=1., min_head_mask_px=2000, max_prompt_hand_overlap=.6, min_prompt_area_px=3000,
              hand_half_m=.10, sam='base_plus', lease_gb=3., seed_gap_max_s=1.5,
              head_pts_radius_frac=1.)
# lease_gb 6 -> 3 (2026-12-01): measured SAM 2 peak on the EXO video 1.34-1.39 GB (009 auto-04); a 6 GB lease waited
# for GPU budget while other processes held the card. Lease size does not change any output.


def _project(exo, P):
    import cv2
    T = exo['T_world_from_camera']
    R, t = T[:3, :3], T[:3, 3]
    rvec, tvec = cv2.Rodrigues(R.T)[0], -R.T @ t
    uv = cv2.projectPoints(np.asarray(P, float).reshape(-1, 1, 3), rvec, tvec, exo['K'], exo['D'])[0].reshape(-1, 2)
    zc = (np.asarray(P, float).reshape(-1, 3) - t) @ R
    return uv, zc[:, 2]


def _points_silhouette(exo, P, ray, centre, depth_m=0., mirror=True):
    """Filled convex hull, in the EXO image, of world points P (the head-visible surface), their mirror through the
    plane across the head viewing ray at the estimated centre and the same points pushed depth_m along the ray (the
    unseen far side, both estimates); None when any point is behind the EXO camera."""
    import cv2
    if P is None or len(P) < 3:
        return None
    r = np.asarray(ray, float)
    parts = [P, P + depth_m * r]
    if mirror:
        parts.append(P + 2 * ((np.asarray(centre, float) - P) @ r)[:, None] * r)
    Q = np.concatenate(parts)
    uv, z = _project(exo, Q)
    if not (z > .05).all():
        return None
    W, H = exo['size']
    m = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(np.round(uv).astype(np.int32)), 1)
    return m.astype(bool)


def _align_z(up):
    """Rotation taking the model z axis onto up (minimal rotation)."""
    z = np.array([0, 0, 1.])
    u = np.asarray(up, float) / np.linalg.norm(up)
    v = np.cross(z, u)
    s, c = np.linalg.norm(v), float(z @ u)
    if s < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1., -1., -1.])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)


def _silhouette(exo, model, center, Rw):
    import cv2
    V, F = np.asarray(model.V, float), np.asarray(model.F)
    uv, z = _project(exo, V @ Rw.T + center)
    W, H = exo['size']
    if not (z > .05).all():
        return np.zeros((H, W), bool)
    from s4_object import fill_triangles      # 2026-12-01: per-triangle fill (one fillPoly call is even-odd)
    return fill_triangles(uv, F, (H, W)).astype(bool)


def prepare(seg, seg_dir, depth_path, out):
    import cv2
    import s4_track as T
    from s02_seg_source import source_inputs, exo_view
    from s02_depth_cache import DepthCache
    from s4_object import ObjectModel
    from v7_stereo_pointcloud import StereoCloud
    src = source_inputs(seg)
    exo = exo_view(src.view)
    if exo is None:
        raise ValueError('no EXO in this delivery')
    img0 = cv2.imread(src.exposure(0)[1][0]['source_image'])
    H0, W0 = img0.shape[:2]
    model = ObjectModel(src.shape['object_id'], src.calibration, W0, selection=(getattr(src, 'view', None) or {}).get('objectModel'))
    M = T.masks(Path(seg_dir), trim_support_rule=model.symmetry_axis is not None)
    depth = DepthCache(depth_path)
    cloud = StereoCloud(model, (W0, H0))
    f_, cx_, cy_ = cloud.Q[2, 3], -cloud.Q[0, 3], -cloud.Q[1, 3]
    n = len(src.rows)
    up = np.asarray(src.view.get('upWorld') or [0, 0, 1.], float)
    up /= np.linalg.norm(up)
    thick = float(np.min(np.asarray(model.V).max(0) - np.asarray(model.V).min(0)))   # smallest model extent (m)
    variant = PROMPT_BY_KIND.get(getattr(getattr(model, 'symmetry', None), 'kind', None), 'v3')
    pv = PROMPT_VARIANTS[variant]
    seed = np.full((n, 3), np.nan)
    head_area = np.zeros(n, int)
    head_pts = [None] * n                 # world points of the head mask (subsampled) + their head-camera ray
    for i in range(n):
        cam = src.rows[i]['camera']
        if not cam.get('valid'):
            continue
        mask = cv2.remap(M[0]['cup'][i].astype(np.uint8), *cloud.maps[0], cv2.INTER_NEAREST) > 0
        hand = cv2.remap(M[0]['hand'][i].astype(np.uint8), *cloud.maps[0], cv2.INTER_NEAREST) > 0
        d = depth[i]
        vv, uu = np.nonzero(mask & ~hand & (d > 0))
        head_area[i] = int(mask.sum())
        if len(vv) < 200:
            continue
        Rc, tc = np.asarray(cam['R_cam_from_reference'], float), np.asarray(cam['t_cam_from_reference_m'], float)
        P = ((np.c_[(uu - cx_) * d[vv, uu] / f_, (vv - cy_) * d[vv, uu] / f_, d[vv, uu]] @ cloud.R0) - tc) @ Rc
        c = np.median(P, 0)
        cam_c = -Rc.T @ tc
        ray = (c - cam_c) / np.linalg.norm(c - cam_c)
        seed[i] = c + .5 * thick * ray           # the visible surface is in front of the centre (~half the thickness)
        # mask-edge depth bleeds onto the background / table: keep the points that can belong to the object, i.e.
        # within the model diameter (x head_pts_radius_frac) of their median, otherwise far points blow the EXO hull
        # up (009 auto-04, v1: no prompt at all)
        if pv['radius_frac'] is not None:
            P = P[np.linalg.norm(P - c, axis=1) <= pv['radius_frac'] * float(model.diameter)]
        head_pts[i] = (P[::max(1, len(P) // 1500)], ray) if len(P) >= 50 else None
    # hand-occluded exposures (no head seed): the cup moves smoothly, so the seed is interpolated in time across gaps of
    # at most seed_gap_max_s (marked); without it EXO has no expected silhouette exactly where it helps most
    times_ = np.array([f['time_s'] for f in src.view['frames']], float)
    have = np.isfinite(seed).all(1)
    seed_interp = np.zeros(n, bool)
    if have.sum() >= 2:
        hv = np.flatnonzero(have)
        for i in np.flatnonzero(~have):
            lo, hi = hv[hv < i], hv[hv > i]
            if len(lo) and len(hi) and times_[hi[0]] - times_[lo[-1]] <= CONFIG['seed_gap_max_s']:
                a = (times_[i] - times_[lo[-1]]) / (times_[hi[0]] - times_[lo[-1]])
                seed[i] = (1 - a) * seed[lo[-1]] + a * seed[hi[0]]
                seed_interp[i] = True
                near = lo[-1] if a <= .5 else hi[0]          # the nearer measured point set, moved with the seed
                if head_pts[near] is not None:
                    head_pts[i] = (head_pts[near][0] + (seed[i] - seed[near]), head_pts[near][1])
    frames = out / 'frames'
    frames.mkdir(parents=True, exist_ok=True)
    seq = [i for i in range(n) if exo['exo_frame'][i] >= 0]
    want = {}
    for j, i in enumerate(seq):
        want.setdefault(int(exo['exo_frame'][i]), []).append(j)
    cap = cv2.VideoCapture(exo['video'])
    fidx, written = 0, 0
    while want:
        ok, img = cap.read()
        if not ok:
            break
        for j in want.pop(fidx, []):
            cv2.imwrite(str(frames / f'{j:05d}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            written += 1
        fidx += 1
    if written != len(seq):
        raise ValueError(f'EXO video: {written} of {len(seq)} paired frames decoded')
    W, H = exo['size']
    expected = np.full(n, np.nan)
    hand_box, cup_box, hand_ov = [None] * n, [None] * n, np.full(n, np.nan)
    for i in seq:
        if head_pts[i] is not None:
            sil = _points_silhouette(exo, head_pts[i][0], head_pts[i][1], seed[i], thick if pv['extrude'] else 0.,
                                     mirror=pv['mirror'])
            if sil is not None and sil.any():
                expected[i] = float(sil.sum())
                ys, xs = np.nonzero(sil)
                cup_box[i] = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
        w = (src.view['frames'][i].get('wrist') or [None, None])[1] if src.view['frames'][i].get('wrist') else None
        if w is not None:
            corners = np.asarray(w, float) + CONFIG['hand_half_m'] * np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T
            uv, z = _project(exo, corners)
            if (z > .05).all():
                lo, hi = uv.min(0), uv.max(0)
                b = [max(0., lo[0]), max(0., lo[1]), min(W - 1., hi[0]), min(H - 1., hi[1])]
                if b[2] > b[0] and b[3] > b[1]:
                    hand_box[i] = b
        if cup_box[i] and hand_box[i]:
            a, b = cup_box[i], hand_box[i]
            ix = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
            hand_ov[i] = ix / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    # prompt frames: head mask present, seed silhouette fully inside EXO, little hand overlap, ~1 per second
    times = np.array([f['time_s'] for f in src.view['frames']], float)
    # v3: one prompt per prompt_every_s window, the eligible frame with the largest head mask (least occluded)
    prompts, best = [], {}
    eligible = []
    for j, i in enumerate(seq):
        b = cup_box[i]
        if (b is None or seed_interp[i] or head_area[i] < CONFIG['min_head_mask_px'] or expected[i] < CONFIG['min_prompt_area_px']
                or not (b[0] > 2 and b[1] > 2 and b[2] < W - 3 and b[3] < H - 3)
                or (np.isfinite(hand_ov[i]) and hand_ov[i] > CONFIG['max_prompt_hand_overlap'])):
            continue
        eligible.append((j, i))
    if eligible:
        t0 = times[eligible[0][1]]
        for j, i in eligible:
            w_ = int((times[i] - t0) // CONFIG['prompt_every_s'])
            if w_ not in best or head_area[i] > head_area[best[w_][1]]:
                best[w_] = (j, i)
    for w_ in sorted(best):
        j, i = best[w_]
        prompts.append([j, 1, cup_box[i]])
        if hand_box[i]:
            prompts.append([j, 2, hand_box[i]])
    (out / 'prep.json').write_text(json.dumps(dict(
        segment=seg, seq=seq, prompts=prompts, n=n, size=[W, H], expected_area=expected.tolist(),
        hand_overlap=hand_ov.tolist(), seed_center_world=seed.tolist(), seed_interpolated=seed_interp.tolist(), exo_frame=exo['exo_frame'].tolist(),
        exo_time_s=exo['exo_time_s'].tolist(), dt_s=exo['dt_s'].tolist(), promptRule=PROMPT_RULE, promptVariant=variant,
        exo=dict(port=exo['port'], sha256=exo['sha256'], role=exo['role'], video=exo['video'], size=[W, H], K=exo['K'].tolist(),
                 D=exo['D'].tolist(), T_world_from_camera=exo['T_world_from_camera'].tolist(), worldId=exo['worldId'],
                 time_map=exo['time_map']))), encoding='utf8')
    return dict(paired=len(seq), prompts=len([p for p in prompts if p[1] == 1]))


def sam(out):
    import os
    import torch
    from gpu_budget import gpu_lease
    os.environ['S02_GRAY_SKIP'] = '0'
    prep = json.loads((out / 'prep.json').read_text(encoding='utf8'))
    if not prep['prompts']:
        np.savez_compressed(out / 'sam-raw.npz', seq=np.zeros(0, int))
        return dict(prompts=0)
    t0 = time.perf_counter()
    with gpu_lease(CONFIG['lease_gb'], owner='02-exo-masks', stage='sam2-exo'):
        from s4_segment import Video
        v = Video(os.environ.get('S4_SAM', CONFIG['sam']))
        masks = v.run(out / 'frames', [tuple(p[:2]) + (p[2], [], []) for p in prep['prompts']])
        peak = torch.cuda.max_memory_allocated() / 1e9
    W, H = prep['size']
    m = len(prep['seq'])
    cup, hand = np.zeros((m, H, W), bool), np.zeros((m, H, W), bool)
    for obj, arr in ((1, cup), (2, hand)):
        for f, x in (masks.get(obj) or {}).items():
            arr[f] = x
    np.savez_compressed(out / 'sam-raw.npz', cup=cup, hand=hand)
    return dict(seconds=round(time.perf_counter() - t0, 1), peakGpuGb=round(peak, 2), sam=os.environ.get('S4_SAM', CONFIG['sam']))


def rle(mask):
    """Row-major run-length (start, length) pairs of a boolean mask."""
    flat = np.concatenate([[0], mask.ravel().astype(np.int8), [0]])
    d = np.flatnonzero(np.diff(flat))
    return np.c_[d[0::2], d[1::2] - d[0::2]].astype(np.uint32).ravel()


def unrle(runs, shape):
    out = np.zeros(int(shape[0]) * int(shape[1]), bool)
    r = np.asarray(runs).reshape(-1, 2)
    for s, ln in r:
        out[int(s):int(s) + int(ln)] = True
    return out.reshape(int(shape[0]), int(shape[1]))


def finalize(out, sam_info=None):
    import cv2
    prep = json.loads((out / 'prep.json').read_text(encoding='utf8'))
    raw = np.load(out / 'sam-raw.npz')
    n, (W, H) = prep['n'], prep['size']
    seq = prep['seq']
    cup = raw['cup'] if 'cup' in raw.files else np.zeros((0, H, W), bool)
    hand = raw['hand'] if 'hand' in raw.files else np.zeros((0, H, W), bool)
    cup_runs, hand_runs, ci, hi = [], [], [0], [0]
    area = np.zeros(n, np.int32); harea = np.zeros(n, np.int32)
    bbox = np.full((n, 4), np.nan, np.float32); cen = np.full((n, 2), np.nan, np.float32)
    prompt = np.zeros(n, np.int8)
    pos = {i: j for j, i in enumerate(seq)}
    pframes = {p[0] for p in prep['prompts'] if p[1] == 1}
    for i in range(n):
        j = pos.get(i)
        c = cup[j] if j is not None and j < len(cup) else None
        h = hand[j] if j is not None and j < len(hand) else None
        rc = rle(c) if c is not None else np.zeros(0, np.uint32)
        rh = rle(h) if h is not None else np.zeros(0, np.uint32)
        cup_runs.append(rc); hand_runs.append(rh)
        ci.append(ci[-1] + len(rc)); hi.append(hi[-1] + len(rh))
        if c is not None and c.any():
            ys, xs = np.nonzero(c)
            area[i] = len(xs)
            bbox[i] = [xs.min(), ys.min(), xs.max(), ys.max()]
            cen[i] = [xs.mean(), ys.mean()]
        if h is not None:
            harea[i] = int(h.sum())
        if j is not None and j in pframes:
            prompt[i] = 1
    expected = np.asarray(prep['expected_area'], np.float32)
    vis = np.clip(area / np.where(expected > 0, expected, np.nan), 0, 1).astype(np.float32)
    np.savez_compressed(out / 'exo-masks.npz', schema=np.array(SCHEMA), size=np.array([W, H], np.int32),
                        exo_frame=np.asarray(prep['exo_frame'], np.int32), exo_time_s=np.asarray(prep['exo_time_s'], float),
                        dt_s=np.asarray(prep['dt_s'], np.float32),
                        cup_rle=np.concatenate(cup_runs) if cup_runs else np.zeros(0, np.uint32), cup_rle_index=np.asarray(ci, np.int64),
                        hand_rle=np.concatenate(hand_runs) if hand_runs else np.zeros(0, np.uint32), hand_rle_index=np.asarray(hi, np.int64),
                        cup_area=area, cup_bbox=bbox, cup_centroid=cen, hand_area=harea, expected_area=expected,
                        visible_fraction=vis, hand_overlap=np.asarray(prep['hand_overlap'], np.float32),
                        sam_score=np.full(n, np.nan, np.float32), prompt=prompt,
                        seed_center_world=np.asarray(prep['seed_center_world'], np.float32),
                        seed_interpolated=np.asarray(prep.get('seed_interpolated') or [False] * n, bool))
    summary = dict(schema=SCHEMA, exposures=n, paired=len(seq), cupFrames=int((area > 0).sum()), handFrames=int((harea > 0).sum()),
                   promptFrames=int(prompt.sum()), promptRule=prep.get('promptRule'), config=CONFIG, exo=prep['exo'], sam=sam_info,
                   note='sam_score not available from the shared SAM 2 wrapper (NaN)')
    (out / 'exo-summary.json').write_text(json.dumps(summary, indent=1), encoding='utf8')
    return summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--clip', required=True)
    ap.add_argument('--segmentation', type=Path)
    ap.add_argument('--depth', type=Path)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--stage', choices=('prepare', 'sam', 'finalize'), required=True)
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    if a.stage == 'prepare':
        res = prepare(a.clip, a.segmentation, a.depth, a.output)
    elif a.stage == 'sam':
        res = sam(a.output)
        (a.output / 'sam.json').write_text(json.dumps(res), encoding='utf8')
    else:
        info = json.loads((a.output / 'sam.json').read_text(encoding='utf8')) if (a.output / 'sam.json').is_file() else None
        res = finalize(a.output, info)
    print(json.dumps(res, default=str), flush=True)
