"""02 layer 1 -- target identity guard during holds (object independent). Runs in runtime/envs/fpose-gpu.

SAM 2 can let the target mask slide onto a resting look-alike while the hand carries the real target (the hand
covers it). During a hold the held object must move with the hand, so per exposure, from the layer-1 masks and
depth:

  * target 3D position = median of the eye-0 target mask's depth points (recording world);
  * hold = contact port grasp (thumb + another finger), widened by `pad_s`;
  * drift = in a hold and (target farther than reach = `reach_base_m` + 07 diameter from the wrist, or the target
    staying put while the wrist moves: over `window_s` the target moves < `static_m` while the wrist moves >
    `wrist_move_m`), or the target mask overlapping a competitor mask by more than `overlap`;
  * no contact -> no motion: before the first contact the target stays at its start rest position, after the last
    contact at its end rest position (> `rest_move_m` away = the mask is on something else);
  * 3D size: target depth points spanning more than `oversize` x the 07 diameter = a bigger look-alike;
  * mutual exclusion: pixels claimed by the target and a competitor are taken out of the target (unknown).

Modes:
  --plan    report drift runs and, for each, a re-prompt near the hand: the target-text keyframe detection inside a
            drift run closest to the wrist projection, free of competitor masks (SAM 2 box prompt for the target);
  --apply   rewrite masks-eye{0,1}.npz (originals kept as masks-eye{e}.pre-guard.npz): exclusion everywhere, and
            the target mask emptied on exposures still drifting (the target is 'lost' there; trackers get no
            measurement), and write identity-guard.json.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

VIEWER = Path(__file__).resolve().parents[1]
ROOT = VIEWER.parents[2]
for p in (str(ROOT / 'scripts'), str(ROOT / 'code'), str(VIEWER / 'compute')):
    if p not in sys.path:
        sys.path.insert(0, p)

CONFIG = dict(anchor_lead_s=1.0, oversize=1.3, rest_move_m=.04, rest_n=10, pad_s=.2, reach_base_m=.10, window_s=.3, static_m=.01, wrist_move_m=.05, overlap=.3, min_pixels=150,
              min_run=3)


def _pack_save(path, shape, arrays):
    np.savez_compressed(path, shape=np.array(shape), **{k: np.packbits(v, axis=-1) for k, v in arrays.items()})


def static_assets(seg, view):
    """(centre, radius) of the recording's static scene instances for this segment (assets.reader; read only)."""
    from assets.reader import static_instances
    return [(c, r) for c, r, _ in static_instances(seg, view)]


def analyse(seg, seg_dir, depth_path, touch_path):
    import cv2
    from s4_track import unpack
    from s4_object import ObjectModel
    from v7_stereo_pointcloud import StereoCloud
    from s02_seg_source import source_inputs
    from s02_depth_cache import DepthCache
    src = source_inputs(seg)
    n = len(src.rows)
    first = cv2.imread(src.exposure(0)[1][0]['source_image'])
    H, W = first.shape[:2]
    model = ObjectModel(src.shape['object_id'], src.calibration, W, selection=(getattr(src, 'view', None) or {}).get('objectModel'))
    cloud = StereoCloud(model, (W, H))
    f_, cx_, cy_ = cloud.Q[2, 3], -cloud.Q[0, 3], -cloud.Q[1, 3]
    depth = DepthCache(depth_path)
    seg_dir = Path(seg_dir)
    z0 = np.load(seg_dir / 'masks-eye0.npz', allow_pickle=False)
    cup0 = unpack(seg_dir / 'masks-eye0.npz', 'cup')
    rivals = {e: [unpack(seg_dir / f'masks-eye{e}.npz', k) for k in np.load(seg_dir / f'masks-eye{e}.npz', allow_pickle=False).files
                  if k.startswith('other_') and not k.startswith('other_support')] for e in (0, 1)}
    cups = {0: cup0, 1: unpack(seg_dir / 'masks-eye1.npz', 'cup')}
    times = np.array([r['time_s'] for r in src.rows], float)
    T = np.full((n, 3), np.nan)
    E = np.full(n, np.nan)          # 3D extent of the target mask's depth points (10-90 percentile box diagonal)
    for i in range(n):
        m = cv2.remap(cup0[i].astype(np.uint8), *cloud.maps[0], cv2.INTER_NEAREST) > 0
        d = depth[i]
        vv, uu = np.nonzero(m & (d > 0))
        cam = src.rows[i]['camera']
        if len(vv) < 50 or not cam.get('valid'):
            continue
        Z = d[vv, uu]
        P = np.c_[(uu - cx_) * Z / f_, (vv - cy_) * Z / f_, Z]
        Rc, tc = np.asarray(cam['R_cam_from_reference'], float), np.asarray(cam['t_cam_from_reference_m'], float)
        Pw = ((P @ cloud.R0) - tc) @ Rc
        T[i] = np.median(Pw, 0)
        if len(Pw) >= 200:
            E[i] = float(np.linalg.norm(np.percentile(Pw, 90, 0) - np.percentile(Pw, 10, 0)))
    import workflow_02_seg as w
    from s4_pipeline import load_view
    view, _ = load_view(seg)
    Wp = np.array([np.asarray(f['wrist'][1], float) if f.get('wrist') is not None else [np.nan] * 3 for f in view['frames']])
    z = np.load(touch_path, allow_pickle=False) if touch_path else None
    # 03 three-state rule: grasp is carried over -1 exposures (no gap inside a hold); an unverified span (-1 run
    # > 0.5 s in a hold) anchors no hold
    grasp = np.asarray(z['grasp'], bool) if z is not None else np.zeros(n, bool)
    if z is not None and 'unverified' in z.files:
        grasp = grasp & ~np.asarray(z['unverified'], bool)
    pad = int(round(CONFIG['pad_s'] * 30))
    hold = grasp.copy()
    for i in np.flatnonzero(grasp):
        hold[max(0, i - pad):i + pad + 1] = True
    reach = CONFIG['reach_base_m'] + model.diameter
    dist = np.linalg.norm(T - Wp, axis=1)
    k = max(1, int(round(CONFIG['window_s'] * 30)))
    static = np.zeros(n, bool)
    for i in range(k, n):
        if np.isfinite(T[i]).all() and np.isfinite(T[i - k]).all() and np.isfinite(Wp[i]).all() and np.isfinite(Wp[i - k]).all():
            static[i] = (np.linalg.norm(T[i] - T[i - k]) < CONFIG['static_m'] and
                         np.linalg.norm(Wp[i] - Wp[i - k]) > CONFIG['wrist_move_m'])
    overlap = np.zeros(n)
    for i in range(n):
        a = cups[0][i].sum()
        if a >= CONFIG['min_pixels'] and rivals[0]:
            overlap[i] = max(float((cups[0][i] & r[i]).sum()) / a for r in rivals[0])
    far = hold & np.isfinite(dist) & (dist > reach)
    # No contact -> the object cannot be moving: before the first contact it stays at its start rest position, after
    # the last contact at its end rest position (static memory first); a mask elsewhere is something else (the hand,
    # a tag, a look-alike).
    contact = (z['state'] == 1).any(1) & z['known'] if z is not None else None
    moved = np.zeros(n, bool)
    rest_info = None
    if contact is not None and contact.any():
        c0, c1 = int(np.argmax(contact)), int(n - 1 - np.argmax(contact[::-1]))
        ok = np.isfinite(T).all(1)
        pre = [i for i in range(c0) if ok[i]][:CONFIG['rest_n']]
        post = [i for i in range(c1 + 1, n) if ok[i]][-CONFIG['rest_n']:]
        r0 = np.median(T[pre], 0) if len(pre) >= 3 else None
        r1 = np.median(T[post], 0) if len(post) >= 3 else None
        for i in range(n):
            if not ok[i] or contact[max(0, i - pad):i + pad + 1].any():
                continue
            ref = r0 if i < c0 else r1 if i > c1 else None
            if ref is not None and np.linalg.norm(T[i] - ref) > CONFIG['rest_move_m']:
                moved[i] = True
        rest_info = dict(firstContact=c0, lastContact=c1, startRest=None if r0 is None else r0.tolist(),
                         endRest=None if r1 is None else r1.tolist())
    # Static memory: in a hold, once the wrist has left its position at the hold start by more than wrist_move_m,
    # a target still at its pre-contact rest position was left behind -> the mask stays on what was under / next to it.
    if rest_info and rest_info.get('startRest') is not None:
        r0 = np.asarray(rest_info['startRest'])
        for run in w._runs(hold):
            a = run[0]
            w0 = next((Wp[i] for i in run if np.isfinite(Wp[i]).all()), None)
            if w0 is None:
                continue
            for i in run:
                if np.isfinite(T[i]).all() and np.isfinite(Wp[i]).all() and np.linalg.norm(T[i] - r0) < CONFIG['static_m'] * 2                         and np.linalg.norm(Wp[i] - w0) > CONFIG['wrist_move_m']:
                    static[i] = True
    # 3D size: a mask whose depth points span clearly more than the 07 object (a taller / bigger look-alike) is not
    # the target (partial views only make it smaller, so only 'too big' is evidence)
    oversize = np.isfinite(E) & (E > CONFIG['oversize'] * model.diameter)
    # Overlap with a competitor mask is not used as drift evidence: SAM 2 can keep two tracks on the same object
    # (a duplicate competitor), which overlaps the target on every frame. Position / size / contact rules decide.
    # Scene assets (asset_builder, shared per recording): a held target at the place of a known static object (not
    # moved in this segment) is that object, not the target.
    on_asset = np.zeros(n, bool)
    assets = static_assets(seg, view)
    for c_, r_ in assets:
        d_ = np.linalg.norm(T - c_, axis=1)
        on_asset |= hold & np.isfinite(d_) & (d_ < r_)
    drift = hold & (far | static) | moved | oversize | on_asset
    # keep runs of at least min_run exposures (single-frame noise is not a switch)
    runs = []
    for run in w._runs(drift):
        if len(run) >= CONFIG['min_run']:
            runs.append((int(run[0]), int(run[-1])))
    # close short gaps between drift runs (a 1-3 exposure 'return' is the same switch, not a recovery)
    merged = []
    for a, b in runs:
        if merged and a - merged[-1][1] - 1 <= CONFIG['min_run']:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    runs = merged
    drift = np.zeros(n, bool)
    for a, b in runs:
        drift[a:b + 1] = True
    return dict(on_asset=on_asset, assets=len(assets), model=model, view=view, n=n, times=times, T=T, E=E, oversize=oversize, diameter=model.diameter, wrist=Wp, hold=hold, dist=dist, static=static, far=far, overlap=overlap,
                moved=moved, rest=rest_info,
                drift=drift, runs=runs, reach=reach, cups=cups, rivals=rivals, shape=(H, W), z0files=list(z0.files))


def reprompts(seg_dir, prompts_path, runs, first_contact=None, A=None):
    """SAM 2 target prompts (both eyes, stereo-consistent):
      * start anchor -- keyframes at least `anchor_lead_s` before the first contact (object resting, hand away):
        the pair of target-text detections (eye 0 x eye 1) whose stereo triangulation lies closest to the wrist at the
        first contact (the object the hand is about to take), within reach; added when the current target mask is
        not already on it;
      * drift runs -- keyframes inside a drift run: the pair closest to the wrist at that keyframe, within reach.
    Competitor masks are allowed (a look-alike may share the image region in one eye); the 3D test decides."""
    import workflow_02_seg as w
    from s4_track import unpack
    from s1_sam2gd_segment import box_iou
    if A is None:
        return None
    pl = json.loads((Path(seg_dir) / 'plan.json').read_text(encoding='utf8'))
    cups = {e: unpack(Path(seg_dir) / f'masks-eye{e}.npz', 'cup') for e in (0, 1)}
    lead = int(round(CONFIG['anchor_lead_s'] * 30))
    keys = sorted(set(pl['eyes'][0]['keyframes']) & set(pl['eyes'][1]['keyframes']))
    added = {0: [], 1: []}
    for k in keys:
        start = first_contact is not None and k <= first_contact - lead
        drift = any(a <= k <= b for a, b in runs)
        if not (start or drift):
            continue
        ref = A['wrist'][first_contact if start else k]
        if not np.isfinite(ref).all():
            continue
        d0 = [d for d in pl['eyes'][0]['detections'].get(str(k), []) if d['query'] == 'target' and d['score'] >= .2]
        d1 = [d for d in pl['eyes'][1]['detections'].get(str(k), []) if d['query'] == 'target' and d['score'] >= .2]
        best = None
        for a in d0:
            for b in d1:
                r = w.triangulate_seed(A['model'], A['view']['frames'][k], [a['box'], b['box']])
                if r is None:
                    continue
                dd = float(np.linalg.norm(np.asarray(r[0]) - ref))
                if dd < A['reach'] and (best is None or dd < best[0]):
                    best = (dd, a['box'], b['box'])
        if best is None:
            continue
        on = []
        for e, box in ((0, best[1]), (1, best[2])):
            ys, xs = np.nonzero(cups[e][k])
            on.append(len(xs) >= 50 and box_iou([xs.min(), ys.min(), xs.max(), ys.max()], box) > .3)
        if all(on):
            continue
        for e, box in ((0, best[1]), (1, best[2])):
            pl['eyes'][e]['prompts'].append([int(k), 1, box, [[(box[0] + box[2]) / 2, box[1] + .4 * (box[3] - box[1])]], [1]])
            added[e].append(int(k))
    if not any(added.values()):
        return None
    pl['identityGuardReprompts'] = {str(e): v for e, v in added.items()}
    return pl


def apply(seg_dir, A):
    """Mutual exclusion + empty the target on still-drifting exposures; originals kept."""
    from s4_track import unpack
    seg_dir = Path(seg_dir)
    report = dict(excludedPixels=0, lostExposures=[int(i) for i in np.flatnonzero(A['drift'])])
    for e in (0, 1):
        path = seg_dir / f'masks-eye{e}.npz'
        z = np.load(path, allow_pickle=False)
        keys = [k for k in z.files if k != 'shape']
        arrays = {k: unpack(path, k) for k in keys}
        backup = seg_dir / f'masks-eye{e}.pre-guard.npz'
        if not backup.is_file():
            backup.write_bytes(path.read_bytes())
        cup, hand = arrays['cup'], arrays['hand']
        for k in keys:
            if k.startswith('other_') and not k.startswith('other_support'):
                both = cup & arrays[k]
                # only boundary overlaps are excluded; a competitor covering most of the target is a duplicate track
                # of the same object (its pixels stay target evidence)
                frac = both.reshape(len(both), -1).sum(1) / np.maximum(cup.reshape(len(cup), -1).sum(1), 1)
                boundary = (frac < .5)[:, None, None]
                both &= boundary
                report['excludedPixels'] += int(both.sum())
                cup &= ~both
                hand |= both                     # claimed by two objects -> unknown (occluded), not target evidence
        for i in np.flatnonzero(A['drift']):
            hand[i] |= cup[i]
            cup[i] = False
        arrays['cup'], arrays['hand'] = cup, hand
        _pack_save(path, z['shape'], arrays)
    return report


def summary(A):
    return dict(reachM=A['reach'], holdExposures=int(A['hold'].sum()), driftRuns=A['runs'],
                driftExposures=int(A['drift'].sum()), farExposures=int(A['far'].sum()),
                staticWhileWristMoves=int((A['static'] & A['hold']).sum()), overlapExposures=int((A['overlap'] > CONFIG['overlap']).sum()),
                onStaticAsset=int((A['on_asset'] & A['hold']).sum()), sceneAssets=A['assets'],
                movedWithoutContact=int(A['moved'].sum()), oversizeExposures=int(A['oversize'].sum()),
                extentM_p50=float(np.nanmedian(A['E'])) if np.isfinite(A['E']).any() else None, objectDiameterM=A['diameter'], rest=A['rest'])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--clip', required=True)
    ap.add_argument('--segmentation', required=True, type=Path)
    ap.add_argument('--depth', required=True, type=Path)
    ap.add_argument('--touch', type=Path)
    ap.add_argument('--prompts', type=Path)
    ap.add_argument('--mode', choices=('plan', 'apply'), required=True)
    a = ap.parse_args()
    A = analyse(a.clip, a.segmentation, a.depth, a.touch)
    out = dict(config=CONFIG, **summary(A))
    if a.mode == 'plan':
        fc = (A['rest'] or {}).get('firstContact')
        pl = reprompts(a.segmentation, a.prompts, A['runs'], fc, A) if (A['runs'] or fc is not None) and a.prompts else None
        if pl is not None:
            (a.segmentation / 'plan.json').write_text(json.dumps(pl), encoding='utf8')
        out['reprompts'] = None if pl is None else pl['identityGuardReprompts']
    else:
        out.update(apply(a.segmentation, A))
        (a.segmentation / 'identity-guard.json').write_text(json.dumps(out, default=float), encoding='utf8')
    print(json.dumps(out, default=float), flush=True)


if __name__ == '__main__':
    main()
