"""02 measure, EXO as a third view (2026-12-01; flags S02_EXO_ASSIST / S02_MULTIVIEW_POLISH, both default OFF until validated).

S02_EXO_ASSIST=1 -- assisted acceptance. When both head eyes are mostly covered by the hand, no FoundationPose
hypothesis passes the both-eye image checks, although the delivery's EXO view may still see the whole object. An
exposure s4_track would reject is re-examined (object independent; FoundationPose stays on head-left, which has
depth):
  * only when the base segmented EXO for this delivery (exo-masks.npz next to the base segmentation, same EXO sha),
    the exposure has a paired EXO frame and its EXO object mask is large enough and not occluded by the EXO hand;
  * seeds: the evaluated track / register candidates, every kept register hypothesis (top 30) and the last accepted
    pose propagated at constant velocity; each is scored by EXO IoU (hand pixels ignored);
  * the best seeds are refined coarse-to-fine inside +-assist_m / +-assist_deg on EXO IoU + the head visible IoU;
  * accepted when the refined EXO IoU >= min_exo_iou, the head coverage of the visible object pixels is
    >= head_coverage in every eye that sees it (>= head_coverage_low when EXO IoU >= exo_iou_high) and the
    continuity checks pass: measurementKind / source 'exo_assist', reduced quality.
S02_MULTIVIEW_POLISH=1 -- multi-view polish of accepted measurements: when EXO is usable, the accepted pose is
refined inside +-polish_m / +-polish_deg on EXO IoU + the mean head visible IoU of the seeing eyes; the delta is
recorded (multiviewPolish). Polished / assisted exposures are marked so the EXO consistency is reported without them.
"""
import json
import os
from pathlib import Path
import data_root as _data_root

import numpy as np

# 2026-12-01: default OFF again (14:44: not validated yet; the paper-cup runs must not use it); '1' switches on
ENABLED = os.environ.get('S02_EXO_ASSIST', '0') == '1'
POLISH = os.environ.get('S02_MULTIVIEW_POLISH', '0') == '1'
# per-segment switch for validation runs through 8796 (the service environment is shared): segments listed in
# s02_exo_assist.segments.json in the viewer data workspace ({"segments": {"seg-...": {"assist": true, "polish": true}}}) get the
# flags without changing the defaults; the file is a local validation list, removed after the review
SEGMENTS_FILE = _data_root.viewer_data() / 's02_exo_assist.segments.json'


def flags(seg=None):
    """(assist, polish) for this segment: the environment flags, or the segment's entry in SEGMENTS_FILE."""
    a, p = ENABLED, POLISH
    if seg and SEGMENTS_FILE.is_file():
        try:
            e = (json.loads(SEGMENTS_FILE.read_text(encoding='utf8')).get('segments') or {}).get(seg) or {}
        except ValueError:
            e = {}
        a, p = a or bool(e.get('assist')), p or bool(e.get('polish'))
    return a, p
CONFIG = dict(rule='exo-assist-v2', min_exo_px=1500, max_exo_hand_overlap=.3, head_coverage=.9, head_coverage_low=.8,
              exo_iou_high=.8, min_exo_iou=.7, assist_m=.03, assist_deg=25., assist_seeds=3, refine_rounds=6,
              polish_m=.015, polish_deg=10., polish_min_head_gain=.02, polish_min_exo_gain=.03, polish_well_seen_iou=.85,
              quality_scale=.5)


def load(segmentation_dir, view, seg=None):
    """EXO context {exo, z} or None (flag off, no EXO delivered / segmented, or another EXO)."""
    assist_on, polish_on = flags(seg)
    if not (assist_on or polish_on):
        return None
    from s02_seg_source import exo_view
    npz = Path(segmentation_dir).parent / 'exo' / 'exo-masks.npz'
    summ = npz.with_name('exo-summary.json')
    if not npz.is_file() or not summ.is_file():
        return None
    try:
        exo = exo_view(view)
    except (OSError, KeyError, ValueError):
        return None
    if exo is None or (json.loads(summ.read_text(encoding='utf8')).get('exo') or {}).get('sha256') != exo['sha256']:
        return None
    return dict(exo=exo, z=np.load(npz, allow_pickle=False), assist=assist_on, polish=polish_on)


def exo_masks(ctx, i):
    """(object mask, hand mask) of exposure i in EXO, or (None, None) when unusable."""
    from s02_exo_constraint import decode
    z = ctx['z']
    if int(z['exo_frame'][i]) < 0:
        return None, None
    cup, hand = decode(z, 'cup', i), decode(z, 'hand', i)
    if cup.sum() < CONFIG['min_exo_px']:
        return None, None
    import cv2
    near = cv2.dilate(cup.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    if (hand & near).sum() / max(cup.sum(), 1) > CONFIG['max_exo_hand_overlap']:
        return None, None
    return cup, hand


def exo_iou(ctx, model, c, R, cup, hand):
    from s02_exo_masks import _silhouette
    s = _silhouette(ctx['exo'], model, np.asarray(c, float), np.asarray(R, float))
    a, b = s & ~hand, cup & ~hand
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.


def _rot(axis, deg):
    from scipy.spatial.transform import Rotation as Rot
    return Rot.from_rotvec(np.radians(deg) * np.asarray(axis, float)).as_matrix()


def _deg(A, B):
    return float(np.degrees(np.arccos(np.clip((np.trace(np.asarray(A).T @ np.asarray(B)) - 1) / 2, -1, 1))))


def refine(ctx, model, c, R, cup, hand, head_score, box_m=None, box_deg=None, rounds=None):
    """Coarse-to-fine coordinate search around (c, R) on EXO IoU + head_score(c, R), inside +-box_m (per axis) and
    +-box_deg of the start (one view alone does not fix the distance along its ray: the head keeps it)."""
    box_m = CONFIG['assist_m'] if box_m is None else box_m
    box_deg = CONFIG['assist_deg'] if box_deg is None else box_deg
    c0, R0 = np.asarray(c, float), np.asarray(R, float)

    def f(c_, R_):
        if np.abs(c_ - c0).max() > box_m + 1e-9 or _deg(R0, R_) > box_deg + 1e-6:
            return -1.
        return exo_iou(ctx, model, c_, R_, cup, hand) + head_score(c_, R_)
    best = (f(c0, R0), c0, R0)
    step_m, step_d = box_m / 2, box_deg / 2
    for _ in range(rounds or CONFIG['refine_rounds']):
        improved = True
        while improved:
            improved = False
            for ax in np.eye(3):
                for sgn in (1, -1):
                    for cand in ((best[1] + sgn * step_m * ax, best[2]), (best[1], _rot(ax, sgn * step_d) @ best[2])):
                        v = f(*cand)
                        if v > best[0] + 1e-4:
                            best, improved = (v, cand[0], cand[1]), True
        step_m, step_d = step_m / 2, step_d / 2
    return best[1], best[2]


def head_ok(chk, exo):
    cov = [v for v in chk['coverage'] if v is not None]
    need = CONFIG['head_coverage_low'] if exo >= CONFIG['exo_iou_high'] else CONFIG['head_coverage']
    return bool(cov) and min(cov) >= need


def assist(ctx, model, seeds, i, check, ok_continuity):
    """Best EXO-supported, refined pose among the seeds, or None.
    seeds: [dict(center, rotation (3x3), kind, hyp, score)]; check(c, R) -> head check dict (iou / coverage per eye);
    ok_continuity(c, R) -> bool."""
    if ctx is None or not ctx.get('assist', ENABLED) or not seeds:
        return None
    cup, hand = exo_masks(ctx, i)
    if cup is None:
        return None

    def head_score(c_, R_):
        ious = [v for v in check(c_, R_)['iou'] if v is not None]
        return .5 * max(ious) if ious else 0.
    scored = sorted(((exo_iou(ctx, model, s['center'], s['rotation'], cup, hand), n, s) for n, s in enumerate(seeds)),
                    key=lambda x: -x[0])[:CONFIG['assist_seeds']]
    best = None
    for s0, _, s in scored:
        c1, R1 = refine(ctx, model, s['center'], s['rotation'], cup, hand, head_score)
        e1 = exo_iou(ctx, model, c1, R1, cup, hand)
        if best is None or e1 > best['exoIou']:
            best = dict(center=c1, rotation=R1, base=s, exoIou=e1, exoIouBeforeRefine=s0)
    if best is None or best['exoIou'] < CONFIG['min_exo_iou']:
        return None
    best['checks'] = check(best['center'], best['rotation'])
    if not head_ok(best['checks'], best['exoIou']) or not ok_continuity(best['center'], best['rotation']):
        return None
    return best


def polish(ctx, model, c, R, i, check):
    """S02_MULTIVIEW_POLISH: (c, R, info) refined on EXO + both head eyes inside +-polish_m / +-polish_deg, or None."""
    if ctx is None or not ctx.get('polish', POLISH):
        return None
    cup, hand = exo_masks(ctx, i)
    if cup is None:
        return None

    def head_score(c_, R_):
        ious = [v for v in check(c_, R_)['iou'] if v is not None]
        return float(np.mean(ious)) if ious else 0.
    c0, R0 = np.asarray(c, float), np.asarray(R, float)
    e0, h0 = exo_iou(ctx, model, c0, R0, cup, hand), check(c0, R0)
    c1, R1 = refine(ctx, model, c0, R0, cup, hand, head_score, CONFIG['polish_m'], CONFIG['polish_deg'], 4)
    e1, h1 = exo_iou(ctx, model, c1, R1, cup, hand), check(c1, R1)
    mean = lambda h: float(np.mean([v for v in h['iou'] if v is not None])) if any(v is not None for v in h['iou']) else 0.
    # margin rule, gated by head visibility: when every head eye that sees the object already explains it well
    # (visible IoU >= polish_well_seen_iou, at least two eyes), only a head gain moves the pose (an EXO gain alone does
    # not: the EXO calibration is not trusted over two good head views); with at most one well-seen eye an EXO gain is
    # enough. A well-tracked object stays where FoundationPose put it.
    seen = [v for v in h0['iou'] if v is not None]
    well = len(seen) >= 2 and min(seen) >= CONFIG['polish_well_seen_iou']
    head_gain = mean(h1) - mean(h0) >= CONFIG['polish_min_head_gain']
    exo_gain = e1 - e0 >= CONFIG['polish_min_exo_gain']
    branch = ('head_gain' if head_gain else 'none') if well else ('head_gain' if head_gain else 'exo_gain' if exo_gain else 'none')
    applied = branch != 'none'
    info = dict(rule=CONFIG['rule'], applied=applied, branch=branch, headWellSeen=well, deltaMm=(1e3 * (c1 - c0)).round(2).tolist() if applied else [0., 0., 0.],
                deltaDeg=round(_deg(R0, R1), 2) if applied else 0., candidateDeltaMm=(1e3 * (c1 - c0)).round(2).tolist(),
                exoIou=[round(e0, 3), round(e1, 3)],
                headIou=[[None if v is None else round(v, 3) for v in h['iou']] for h in (h0, h1)])
    return (c1, R1, info) if applied else (c0, R0, info)
