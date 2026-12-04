"""02 S4 + touch v3 (testing, object_contact_s4_touch_v3): post-contact tracking on top of the S4 per-exposure stage.

Reads (no recomputation of masks / depth): the 02 layer-1 shared perception (s02_base: target identity, masks,
FoundationStereo depth, contact port) through s4_track; the 02 layer-2 table support when present; touch from the
base contact port, else the 03 fast touch (hand03_touch_fast, contact30), else the 01 glove rule; optionally the 03
hand surface (hand-surface-30hz, 1024 points + touch-site anchors). The 07 object model gives every object parameter.

Whole-segment stage (this file):
  1. v2 graph inputs (s4_pipeline.graph_input: touch hold runs, wrist-reach gate for held measurements, rest);
  2. contact mode per exposure (s4v3_modes: rest / rigid / pinch / slip / free, forward-backward) -> holdPhase;
  3. pickup binding: a hold's grip starts from the last rest pose before the hand moved it (V7 contact memory);
  4. hand-object contact factors (s4v3_contact SDF of the 07 mesh + 03 hand surface): no hand point inside the
     material, touching sites on the object surface;
  5. GTSAM (s4v3_graph.py) and the v2 both-eye re-verification.
Dev entry (`--from-run`): re-runs the whole-segment stage from an existing S4 run directory (its track.json and
segmentation), so v2 and v3 are compared on the same per-exposure measurements, CPU only.
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
VIEWER = HERE.parent
ROOT = VIEWER.parents[2]
PAGE = VIEWER.parent
for p in (str(ROOT / 'scripts'), str(ROOT / 'code'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

# Dev comparisons may pin the v2 modules to a snapshot (S4V3_FROZEN=<dir with s4_pipeline / s4_graph / s4_touch>),
# because the 02 thread keeps improving v2: both arms then use the same v2 stage.
FROZEN = Path(os.environ['S4V3_FROZEN']) if os.environ.get('S4V3_FROZEN') else None
if FROZEN is not None:
    sys.path.insert(0, str(FROZEN))
V2_GRAPH = (FROZEN or HERE) / 's4_graph.py'
import s4_pipeline as S          # noqa: E402  (read only: v2 stages reused, never modified)
import s4v3_contact as SC        # noqa: E402
import s4v3_modes as MODES       # noqa: E402
import s02_traj_consistency as TRAJ  # noqa: E402  (02's whole-path consistency, read only)

METHOD = 'object_contact_s4_touch_v3'
VERSION = ('s4-touch-v3: S4 per-exposure (v2) + touch hold runs with wrist-reach gate + forward-backward contact mode '
           '(rest/rigid/pinch/slip/free) + pickup binding + 03 hand-surface contact / non-penetration factors (07 SDF) + GTSAM'
           ' + graspfix (grasp-aware rest, drift-split grips, wrist outliers, axis sign continuity, chained hold verification, generic orientation) '
           'v3-20261201c')
METHOD_VERSION = 'v3-20261201c'   # b: generic orientation; c: 30 Hz sidecar rotation_reference + symmetry
# 'contact' (03 hand-surface factors) is off by default: 02 and 03 deliver independent observations and finger-level
# contact geometry belongs to 04 Part A (owner decision 2026-11-28); it stays available for experiments.
OPTS = set(filter(None, os.environ.get('S4V3_OPTS', 'modes,bracket,binding,fusion,plausibility,graspfix').split(',')))
FUSION = dict(min_departure_m=.02, min_iou=.5, iou_margin=.15, tie=.05)
BIND = dict(max_rest_age_s=.35, max_wrist_gap=5)     # V7 direct_anchor_age_s: an older rest pose may already have moved


def fast_touch(seg, times, out):
    """03 hand03_touch_fast (contact30) as the 02 contact port format (times, known, grasp, state, sites, info)."""
    p = _data_root.viewer_data() / 'computed' / seg / 'manifest-03-hand03_touch_fast-30hz.json'      # 03's own result (never a 02 dev copy)
    if not p.is_file():
        return None, None
    m = json.loads(p.read_text(encoding='utf8'))
    import workflow_02_seg as w
    if m.get('deliverySha256') != w._manifest(seg).get('deliverySha256'):
        return None, 'stale'
    from s02_seg_source import url_path
    z = np.load(url_path(m['arraysUrl'], m), allow_pickle=False)
    if len(z['source_times_s']) != len(times) or not np.allclose(z['source_times_s'], times, atol=1e-6):
        return None, 'grid mismatch'
    state = np.asarray(z['site_contact_state'], np.int8)
    known = np.asarray(z['tactile_valid'], bool)
    names = [str(x) for x in z['site_ids']]
    is_thumb = np.array([x.startswith('thumb') for x in names])          # by name: any site layout
    is_finger = np.array([not x.startswith(('thumb', 'palm')) for x in names])
    thumb = (state[:, is_thumb] == 1).any(1)
    other = (state[:, is_finger] == 1).any(1)
    path = Path(out) / 'touch-fast.npz'
    info = dict(source='03 hand03_touch_fast (contact30)', pointer=str(p), arraysSha256=m.get('arraysSha256'),
                semantics='site contact 1 / 0 / -1; grasp = thumb + another finger')
    np.savez(path, times=times, known=known, grasp=thumb & other & known, state=state,
             sites=np.array([str(x) for x in z['site_ids']]), info=json.dumps(info),
             **({'state_prob': np.asarray(z['site_contact_confidence'], float)} if 'site_contact_confidence' in z.files else {}))
    return path, 'current'


def reverify_safe(view, model, seg_dir, idx, C, A, frames):
    """S4's both-eye re-verification, skipping exposures without a valid 01 camera pose (no image check there)."""
    empty = dict(check=dict(iou=[None, None], coverage=[None, None], visibleModelFraction=[None, None]), flag=None)
    has_cam = [k for k, i in enumerate(idx) if (view['frames'][i].get('camera') or {}).get('valid')]
    out = [dict(empty) for _ in idx]
    if has_cam:
        sub = S.reverify(view, model, seg_dir, [idx[k] for k in has_cam], np.asarray(C)[has_cam],
                         [A[k] for k in has_cam], frames)
        for k, r in zip(has_cam, sub):
            out[k] = r
    return out


def MODES_RUNS(flags):
    return SC._runs(flags)


def touch_port(seg, times, out, base):
    dev = os.environ.get('S4V3_DEV_TOUCH')       # development only: a 02 dev contact port (never with --publish)
    if dev:
        if '--publish' in sys.argv:
            raise ValueError('S4V3_DEV_TOUCH is development-only')
        return dev, 'dev contact port ' + dev
    if base is not None and base.get('touchPath'):
        return base['touchPath'], '02 base contact port'
    path, state = fast_touch(seg, times, out)
    if path is not None:
        return path, '03 hand03_touch_fast'
    # touch is computed once, in 03 (hand03_touch_fast); 02 does not fall back to its own glove rule
    raise ValueError(f'缺少当前的触觉：02 共享感知没有接触端口，03 快速触觉（hand03_touch_fast）{state or "尚未计算"}，需先计算')


def pickup_binding(t, ok, C, rots, WR, Wt, wv, hold_id, mode, rest):
    """Per hold run: grip = W_a^-1 * O_rest, O_rest = last measured rest pose before the run's first held exposure a."""
    holds = sorted({int(h) for h in hold_id if h >= 0})
    nh = max(holds) + 1 if holds else 0
    valid = np.zeros(nh, bool)
    GR, Gt = np.tile(np.eye(3), (nh, 1, 1)), np.zeros((nh, 3))
    info = {}
    for h in holds:
        members = np.flatnonzero((hold_id == h) & np.isin(mode, MODES.HELD))
        if not len(members):
            continue
        a = int(members[0])
        prev = [j for j in range(a - 1, -1, -1) if t[a] - t[j] <= BIND['max_rest_age_s']]
        j = next((j for j in prev if ok[j] and (rest[j] or mode[j] == 1)), None)
        aw = next((k for k in range(a, min(a + BIND['max_wrist_gap'], len(t))) if wv[k]), None)
        if j is None or aw is None:
            info[h] = dict(status='no rest pose / wrist next to the pickup')
            continue
        GR[h] = WR[aw].T @ rots[j]
        Gt[h] = WR[aw].T @ (C[j] - Wt[aw])
        valid[h] = True
        info[h] = dict(status='bound', restExposure=j, wristExposure=aw, gripInWristM=Gt[h].tolist())
    return valid, GR, Gt, info


TRUST = dict(max_measured_gap_m=.015, min_measured=1)


def contact_trust(model, sdf, track, idx, ok, hold_id, hold, hand, touch):
    """The 03 hand surface is used in a hold run only where it agrees with the images: at the run's accepted
    both-eye measurements the touching sites must lie within `max_measured_gap_m` of the measured object surface
    (median). A run without any accepted measurement keeps the factors (nothing contradicts them)."""
    frames = {r['index']: r for r in track['frames']}
    rows = [dict(frames[i], valid=bool(ok[k]), holdPhase=bool(hold[k])) for k, i in enumerate(idx)]
    sites = SC.site_names(touch)
    hand_d = dict(points=hand['hand_points'], valid=hand['hand_valid'], site_ids=sites, anchor=hand['site_anchor'])
    rep = SC.contact_report(model, sdf, rows, hand_d, touch['state'] if touch is not None else None, sites=sites)
    out = []
    for h in sorted({int(x) for x in hold_id if x >= 0}):
        ks = np.flatnonzero(hold_id == h)
        gaps = [g for k in ks if ok[k] for g in rep[k]['contactGapM'].values()]
        nm = int(sum(ok[k] and bool(rep[k]['contactGapM']) for k in ks))
        med = float(np.median(gaps)) if gaps else None
        trusted = nm < TRUST['min_measured'] or (med is not None and med <= TRUST['max_measured_gap_m'])
        out.append(dict(hold=h, first=int(ks[0]), last=int(ks[-1]), measuredWithContact=nm,
                        measuredGapMedianM=med, trusted=bool(trusted)))
    return out


BRACKET = dict(stable_reject_deg=15., max_tilt_deg=15., clear_iou=.7, clear_moved_m=.02, clear_moved_deg=15., reanchor_min=3, contrary_min=3,
               reanchor_pos_m=.05, reanchor_rot_rad=.5, anchor_window_s=4., anchor_min_iou=.6, rest_frames=3, rest_spread_m=.01, search_s=.6, max_error_m=.03,
               reject_m=.06, reject_deg=30., interval_tol_m=.005, moved_m=.006, rest_reject_m=.015, rest_reject_deg=10., rest_prior_pos_m=.003, rest_prior_rot_rad=.03,
               bind_pos_m=.01, bind_rot_rad=.1, free_rest_reject_m=.006, free_rest_reject_deg=5.,
               free_rest_prior_pos_m=.001, free_rest_prior_rot_rad=.01)


def _rest_anchor(t, ok, C, idx_range, quality, no_contact):
    """A rest pose from >= rest_frames accepted measurements that explain both eyes well (min-eye IoU >= min_iou;
    a hand-occluded eye gives wrong tilt) and lie within rest_spread_m of their median. Among all such groups the
    one seen best is used, preferring exposures where touch reports no contact (the hand is away, nothing can move
    the object) -- not simply the latest group, whose view the approaching hand already disturbs.
    Returns (frames, centre, frame whose rotation is used) or Nones."""
    ks = sorted(k for k in idx_range if ok[k] and quality[k] >= BRACKET['anchor_min_iou'])
    best = None
    for s in range(len(ks) - BRACKET['rest_frames'] + 1):
        grp = ks[s:s + BRACKET['rest_frames']]
        med = np.median(C[grp], 0)
        if np.all(np.linalg.norm(C[grp] - med, axis=1) <= BRACKET['rest_spread_m']):
            score = (all(no_contact[k] for k in grp), float(np.mean([quality[k] for k in grp])))
            if best is None or score > best[0]:
                best = (score, grp, med)
    if best is None:
        return None, None, None
    # the rest pose itself: the median of every well-seen measurement of the same stretch that agrees with the group
    # (a 3-frame group alone keeps ~5-10 mm of per-frame depth noise)
    pref = best[0][0]
    members = [k for k in ks if (no_contact[k] or not pref) and np.linalg.norm(C[k] - best[2]) <= BRACKET['rest_reject_m']]
    grp = members if len(members) >= BRACKET['rest_frames'] else best[1]
    return grp, np.median(C[grp], 0), max(grp, key=lambda k: quality[k])


RIGID = dict(coarse_m=.06, coarse_deg=30., fine_m=.04, fine_deg=15., min_medoid=3, start_window=15, start_max_reject=.5)


OBJ = dict(symmetric=True, rots=None)     # set per segment in whole_segment: the 07 model's symmetry, the rotations


def _w_ori(WR_k, k, A):
    """Orientation of exposure k in the wrist frame: the symmetry axis (symmetric model) or the full rotation."""
    return WR_k.T @ A[k] if OBJ['symmetric'] else WR_k.T @ OBJ['rots'][k]


def _g_ori(gR):
    """Orientation of a grip (in-wrist rotation) in the same form as _w_ori."""
    return gR[:, 2] if OBJ['symmetric'] else gR


def _rel_angle(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.ndim == 2:      # full rotations (non-symmetric object)
        return float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))))
    return float(np.degrees(np.arccos(np.clip(abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))


DRIFT = dict(persist_n=5, min_part_s=.5, wrist_fill_n=3)


def rigid_reject_reasons(rigid_info, hold_id, C, A, WR, Wt):
    """Why rigid_filter rejected each exposure: its in-wrist position / axis error against its hold's grip."""
    out = []
    for k in sorted(set(rigid_info['rejected'])):
        h = int(hold_id[k])
        g = rigid_info['grips'].get(h)
        if g is None or not np.all(np.isfinite(C[k])):
            out.append(dict(exposure=int(k), hold=h, reason='no grip'))
            continue
        pe = float(np.linalg.norm(WR[k].T @ (C[k] - Wt[k]) - g[1]))
        ae = _rel_angle(_w_ori(WR[k], k, A), _g_ori(g[0]))
        out.append(dict(exposure=int(k), hold=h, posErrM=round(pe, 4), axisErrDeg=round(ae, 1),
                        reason='position' if pe > RIGID['fine_m'] else 'axis' if ae > RIGID['fine_deg'] else 'start cluster / coarse'))
    return out


def measurement_sign_to_grip(rigid_info, hold_id, ok, A, WR, wv):
    """Accepted in-hold measurements whose in-wrist axis points against their grip's axis (symmetric object)."""
    rej = set(rigid_info['rejected'])
    out = []
    for h, (gR, _) in rigid_info['grips'].items():
        for k in np.flatnonzero(hold_id == h):
            if ok[k] and wv[k] and k not in rej and float((WR[k].T @ A[k]) @ gR[:, 2]) < 0:
                out.append(int(k))
    return out


def align_grip_signs(rigid_info, hold_id, ok, A, WR, wv):
    """Symmetric object: the grip test (_rel_angle) ignores the axis sign, but the graph compares full rotations.
    Give each grip the axis sign the hold's accepted measurements have in the wrist frame (majority), so a grip taken
    from a reversed reading cannot make the graph mirror the cup and the output checks reject the good readings."""
    rej = set(rigid_info['rejected'])
    fixed = []
    for h, (gR, gt) in list(rigid_info['grips'].items()):
        ks = [k for k in np.flatnonzero(hold_id == h) if ok[k] and wv[k] and k not in rej]
        if not ks:
            continue
        vote = sum(np.sign(float((WR[k].T @ A[k]) @ gR[:, 2])) for k in ks)
        if vote < 0:
            rigid_info['grips'][h] = (gR @ np.diag([1., -1., -1.]), gt)     # 180 deg about body x: axis reversed
            fixed.append(int(h))
    return fixed


WRIST_OUT = dict(window=3, pos_m=.04, rot_deg=30.)


def wrist_outlier_mask(WR, Wt, wv):
    """Exposures whose wrist pose is > pos_m or > rot_deg from the median of its valid neighbours within +-window."""
    wv = np.asarray(wv, bool)
    n, w = len(wv), WRIST_OUT['window']
    out = np.zeros(n, bool)
    for k in np.flatnonzero(wv):
        nb = [j for j in range(max(0, k - w), min(n, k + w + 1)) if j != k and wv[j]]
        if len(nb) < 2:
            continue
        dp = float(np.linalg.norm(Wt[k] - np.median(Wt[nb], 0)))
        dr = float(np.median([np.degrees(np.arccos(np.clip((np.trace(WR[k].T @ WR[j]) - 1) / 2, -1, 1))) for j in nb]))
        out[k] = dp > WRIST_OUT['pos_m'] or dr > WRIST_OUT['rot_deg']
    return out


def fill_wrist(WR, Wt, wv, n_max=None):
    """Wrist pose for the grip check: an exposure without a 01 wrist takes the nearest one within wrist_fill_n
    exposures, so a measurement inside a hold is never exempt from the grip rule just because the wrist dropped out."""
    n_max = DRIFT['wrist_fill_n'] if n_max is None else n_max
    have = np.flatnonzero(wv)
    WRf, Wtf, wvf = np.array(WR, float).copy(), np.array(Wt, float).copy(), np.array(wv, bool).copy()
    if not len(have):
        return WRf, Wtf, wvf
    for k in np.flatnonzero(~np.asarray(wv, bool)):
        j = have[np.argmin(np.abs(have - k))]
        if abs(j - k) <= n_max:
            WRf[k], Wtf[k], wvf[k] = WR[j], Wt[j], True
    return WRf, Wtf, wvf


CHAIN = dict(onset_m=.01, onset_deg=10., switch_n=3, switch_window=10, switch_speed_m_s=.6, switch_floor_m=.02,
             segments_confidence=.7)        # segments_confidence: set by hand (not measured)


def _grip_pose(grip, WR_k, Wt_k):
    gR, gt = grip
    return WR_k @ gt + Wt_k, WR_k @ gR


def _link_err(c1, R1, c2, R2, axis_only):
    pos = float(np.linalg.norm(np.asarray(c1) - np.asarray(c2)))
    if axis_only:      # symmetric object: rotation about its own axis is unobservable, compare the axes only
        return pos, _rel_angle(R1[:, 2], R2[:, 2])
    return pos, float(np.degrees(np.arccos(np.clip((np.trace(R1.T @ R2) - 1) / 2, -1, 1))))


def _before_onset(t, ok, C, A, frames):
    """frames ordered from far to near the grasp: keep those before the object starts to move (centre > onset_m or
    axis > onset_deg from the first accepted frames) -- a finger may already push it while the hand closes and touch
    can miss that, so the rest anchor is taken from motion, not from contact."""
    acc = [k for k in frames if ok[k] and np.all(np.isfinite(C[k]))]
    if len(acc) < BRACKET['rest_frames']:
        return frames
    c0 = np.median(C[acc[:BRACKET['rest_frames']]], 0)
    ori = (lambda k: A[k]) if OBJ['symmetric'] else (lambda k: OBJ['rots'][k])
    a0 = ori(acc[0])
    keep = []
    for k in frames:
        if ok[k] and np.all(np.isfinite(C[k])) and (np.linalg.norm(C[k] - c0) > CHAIN['onset_m'] or
                                                     _rel_angle(ori(k), a0) > CHAIN['onset_deg']):
            break
        keep.append(k)
    return keep


def chain_verify(t, ok, C, A, rots, WR, Wt, wv, touch, hold_id, grips, quality, axis_only, onsets=None):
    """Hold verification per touch grasp run, after 02's prototype (dev02-v3proto-20261201, agreed 2026-12-01): the
    run's grip segments are linked to the NEARER rest (early ones to the rest before the pickup, late ones to the rest
    after the release; rest poses taken before the motion onset) and consecutive segments at each switch. A switch
    closes when the two grips predict the same pose there, or as an observed regrasp: switch_n consecutive accepted
    measurements on each side agree with their own grip and the object's world position is continuous across the
    switch. Status: verified_by_chain (every link closes), segments_verified_ends_finger_driven (every switch closes,
    an end link does not), else unverified."""
    if touch is None:
        return []
    n = len(t)
    g = np.asarray(touch['grasp'], bool)
    runs, k = [], 0
    while k < n:
        if g[k]:
            s0 = k
            while k + 1 < n and (g[k + 1] or (k + 2 < n and g[k + 2])):
                k += 1
            runs.append((s0, k))
        k += 1
    no_contact = MODES.no_contact_mask(touch)
    tol_m, tol_deg = BRACKET['max_error_m'], BRACKET['max_tilt_deg']
    out = []
    for s, e in runs:
        if t[e] - t[s] < .3:
            continue
        pre_frames = [j for j in range(0, s) if t[s] - t[j] <= BRACKET['anchor_window_s']]
        post_frames = [j for j in range(n - 1, e, -1) if t[j] - t[e] <= BRACKET['anchor_window_s']]
        pre_k, pre_c, pre_rot = _rest_anchor(t, ok, C, _before_onset(t, ok, C, A, pre_frames), quality, no_contact)
        post_k, post_c, post_rot = _rest_anchor(t, ok, C, _before_onset(t, ok, C, A, post_frames), quality, no_contact)
        segs = []
        for h in sorted({int(x) for x in hold_id[s:e + 1] if x >= 0}):
            ks = [int(x) for x in np.flatnonzero(hold_id == h) if s <= x <= e]
            if ks and h in grips:
                segs.append(dict(hold=h, first=ks[0], last=ks[-1]))
        links = []
        mid = .5 * (t[s] + t[e])
        for sg in segs:
            near_pre = .5 * (t[sg['first']] + t[sg['last']]) <= mid
            kind = 'pre' if near_pre else 'post'
            if (near_pre and pre_k is None) or (not near_pre and post_k is None):
                links.append(dict(kind=kind, hold=sg['hold'], status='no rest anchor', closes=False))
                continue
            rc, rR = (pre_c, rots[pre_rot]) if near_pre else (post_c, rots[post_rot])
            edge = s if near_pre else e
            best = None
            for a in (a for a in range(n) if wv[a] and abs(t[a] - t[edge]) <= BRACKET['search_s']):
                pos, ang = _link_err(*_grip_pose(grips[sg['hold']], WR[a], Wt[a]), rc, rR, axis_only)
                if best is None or pos + ang / 1000. < best[0] + best[1] / 1000.:
                    best = (pos, ang, a)
            if best is None:
                links.append(dict(kind=kind, hold=sg['hold'], status='no wrist near the rest edge', closes=False))
                continue
            links.append(dict(kind=kind, hold=sg['hold'], wristExposure=int(best[2]), posErrM=round(best[0], 4),
                              angErrDeg=round(best[1], 2), closes=bool(best[0] <= tol_m and best[1] <= tol_deg)))
        for a_, b_ in zip(segs[:-1], segs[1:]):
            sw = b_['first']
            w = min((j for j in range(n) if wv[j]), key=lambda j: abs(j - sw), default=None)
            if w is None:
                links.append(dict(kind='switch', holds=[a_['hold'], b_['hold']], status='no wrist', closes=False))
                continue
            p1, p2 = _grip_pose(grips[a_['hold']], WR[w], Wt[w]), _grip_pose(grips[b_['hold']], WR[w], Wt[w])
            pos, ang = _link_err(p1[0], p1[1], p2[0], p2[1], axis_only)
            rec = dict(kind='switch', holds=[a_['hold'], b_['hold']], exposure=int(sw), wristExposure=int(w),
                       posErrM=round(pos, 4), angErrDeg=round(ang, 2), closes=bool(pos <= tol_m and ang <= tol_deg))
            if not rec['closes']:
                # observed regrasp: switch_n consecutive accepted measurements on each side agree with their own grip
                # and the object does not jump in the world across the switch
                def agree(j, h):
                    if not (wv[j] and ok[j] and np.all(np.isfinite(C[j]))):
                        return False
                    pe, ae = _link_err(C[j], rots[j], *_grip_pose(grips[h], WR[j], Wt[j]), axis_only)
                    return pe <= tol_m and ae <= tol_deg
                # before side anchored at the drift onset: walk back from the switch to the last accepted measurement
                # still on the old grip; the switch_n accepted measurements ending there must all agree with it. The
                # frames between that onset and the switch are a finger-driven transition (neither grip)
                acc_b = [j for j in range(sw - 1, a_['first'] - 1, -1) if ok[j] and wv[j] and np.all(np.isfinite(C[j]))]
                onset = (onsets.get(int(sw)) if onsets is not None and int(sw) in onsets
                         else next((j for j in acc_b if agree(j, a_['hold'])), None))
                rec['onset'] = None if onset is None else int(onset)
                bef = acc_b[acc_b.index(onset):][:CHAIN['switch_n']] if onset is not None and onset in acc_b else []
                aft = [j for j in range(sw, min(sw + CHAIN['switch_window'], n)) if ok[j] and wv[j]][:CHAIN['switch_n']]
                okb = len(bef) == CHAIN['switch_n'] and all(agree(j, a_['hold']) for j in bef)
                if onset is not None and onset + 1 <= sw - 1:
                    rec['transition'] = [int(onset + 1), int(sw - 1)]
                rec['beforeErrors'] = [[int(j)] + [round(x, 4 if i == 0 else 2) for i, x in
                                       enumerate(_link_err(C[j], rots[j], *_grip_pose(grips[a_['hold']], WR[j], Wt[j]), axis_only))]
                                       for j in bef]
                oka = len(aft) == CHAIN['switch_n'] and all(agree(j, b_['hold']) for j in aft)
                cont = bool(bef and aft and np.linalg.norm(C[bef[0]] - C[aft[0]]) <=
                            CHAIN['switch_speed_m_s'] * abs(t[aft[0]] - t[bef[0]]) + CHAIN['switch_floor_m'])
                rec['regrasp'] = dict(before=[int(j) for j in bef], after=[int(j) for j in aft], beforeAgree=bool(okb),
                                      afterAgree=bool(oka), worldContinuous=cont, observed=bool(okb and oka and cont))
                rec['closes'] = rec['regrasp']['observed']
            links.append(rec)
        sw_ok = all(l['closes'] for l in links if l['kind'] == 'switch')
        end_ok = all(l['closes'] for l in links if l['kind'] != 'switch')
        status = ('verified_by_chain' if links and sw_ok and end_ok else
                  'segments_verified_ends_finger_driven' if links and sw_ok else 'unverified')
        out.append(dict(run=[int(s), int(e)], segments=segs, links=links, status=status, axisOnly=bool(axis_only),
                        tolerance=dict(posM=tol_m, angDeg=tol_deg)))
    return out


def split_drifting_holds(hold_id, tight, mode, ok, C, A, WR, Wt, wv, t):
    """Split an unbracketed hold where its in-wrist pose changes for good: persist_n consecutive accepted measurements
    that disagree with the current stretch (> fine_m / fine_deg) but agree with each other start a new stretch (both
    parts at least min_part_s long). Isolated disagreeing readings stay outliers (rigid_filter rejects them).
    Returns (new hold ids, [split info]); new ids are not contiguous (the caller remaps)."""
    hid = np.array(hold_id).copy()
    info, nxt = [], int(hid.max()) + 1 if (hid >= 0).any() else 0
    for h in sorted({int(x) for x in hold_id if x >= 0}):
        if h in tight:
            continue
        span = np.flatnonzero(hold_id == h)
        ks = [k for k in span if mode[k] in (2, 3, 4) and ok[k] and wv[k]]
        rel = {k: (WR[k].T @ (C[k] - Wt[k]), _w_ori(WR[k], k, A)) for k in ks}

        def close(p, q):
            return np.linalg.norm(p[0] - q[0]) <= RIGID['fine_m'] and _rel_angle(p[1], q[1]) <= RIGID['fine_deg']
        group, pend, start = [], [], int(span[0])
        for k in ks:
            ref = rel[group[len(group) // 2]] if group else None
            if ref is None or close(ref, rel[k]):
                group.append(k)
                pend = []
                continue
            pend = [q for q in pend if close(rel[q], rel[k])] + [k]
            if len(pend) >= DRIFT['persist_n'] and t[pend[0]] - t[start] >= DRIFT['min_part_s']                     and t[int(span[-1])] - t[pend[0]] >= DRIFT['min_part_s']:
                cut = pend[0]
                hid[cut:int(span[-1]) + 1][hid[cut:int(span[-1]) + 1] == hid[cut]] = nxt
                info.append(dict(hold=h, splitAt=int(cut), time_s=float(t[cut])))
                nxt += 1
                group, pend, start = list(pend), [], cut
    return hid, info


def rigid_filter(hold_id, mode, ok, C, A, rots, WR, Wt, wv, grips):
    """Hold rule shared with 02's S4 + touch (agreed 2026-11-29). One hold id = one contact-set hold; within it the
    object keeps ONE pose relative to the wrist; the grip changes only between contact-set holds (the graph links
    consecutive grips loosely), so a rest-pose mismatch is absorbed at a contact change / release, never spread
    over a hold. Per hold:
      (a) coarse rejection against the rest-derived (bracket) grip when there is one: > coarse_deg axis or > coarse_m;
      (b) the grip = the wrist-frame medoid of the surviving measurements (position + axis);
      (c) fine rejection against that grip: > fine_deg or > fine_m.
    Image IoU does not separate misreads (a rim-only view read as lying sideways scores as well), so it is not used
    here -- only for confidence. A hold without surviving measurements takes the previous hold's grip (else the
    bracket grip). Returns rejected exposures, per-hold info and grips {h: (R_wrist_object_body, t_wrist)}."""
    rejected, info, grip_out = [], {}, {}
    prev = None
    for h in sorted({int(x) for x in hold_id if x >= 0}):
        ks = [k for k in np.flatnonzero(hold_id == h) if mode[k] in (2, 3, 4) and ok[k] and wv[k]]
        rel = {k: (WR[k].T @ (C[k] - Wt[k]), _w_ori(WR[k], k, A)) for k in ks}

        def close(p, q):
            return np.linalg.norm(p[0] - q[0]) <= RIGID['fine_m'] and _rel_angle(p[1], q[1]) <= RIGID['fine_deg']
        # (0) a new contact-set hold may start with a new grip (fingers can turn the object while closing on it):
        # a consistent cluster of measurements in the hold's first start_window exposures defines it
        # The start cluster must itself pass the coarse check against the rest-derived (bracket) grip, and it may
        # not overrule most of the hold: a few agreeing readings at the moment the fingers close (often a partly
        # hidden cup) that reject more than half of the hold's measurements are a shared misread, not a new grip.
        first = int(np.flatnonzero(hold_id == h)[0])
        early = [k for k in ks if k - first < RIGID['start_window']]
        if h in grips:
            gR0, gt0 = grips[h]
            early = [k for k in early if np.linalg.norm(rel[k][0] - gt0) <= RIGID['coarse_m'] and
                     _rel_angle(rel[k][1], _g_ori(gR0)) <= RIGID['coarse_deg']]
        cluster = max(([b for b in early if close(rel[a], rel[b])] for a in early), key=len, default=[])
        med = fine = None
        if len(cluster) >= RIGID['min_medoid']:
            med = min(cluster, key=lambda a: sum(np.linalg.norm(rel[a][0] - rel[b][0]) / RIGID['fine_m'] +
                                                  _rel_angle(rel[a][1], rel[b][1]) / RIGID['fine_deg'] for b in cluster))
            fine = [k for k in ks if not close(rel[med], rel[k])]
            if len(fine) > RIGID['start_max_reject'] * len(ks):
                med = None
        if med is not None:
            grip_out[h] = prev = (WR[med].T @ rots[med], rel[med][0])
            rejected += fine
            info[h] = dict(grip=f'start of hold: {len(cluster)} agreeing measurements (exposure {int(med)})',
                           measured=len(ks), coarseRejected=0, fineRejected=len(fine))
            continue
        surv = list(ks)
        coarse = []
        if h in grips:
            gR, gt = grips[h]
            coarse = [k for k in ks if np.linalg.norm(rel[k][0] - gt) > RIGID['coarse_m'] or
                      _rel_angle(rel[k][1], _g_ori(gR)) > RIGID['coarse_deg']]
            surv = [k for k in ks if k not in coarse]
        fine = []
        if surv and (len(surv) >= RIGID['min_medoid'] or h not in grips):
            def d(p, q):
                return np.linalg.norm(p[0] - q[0]) / RIGID['fine_m'] + _rel_angle(p[1], q[1]) / RIGID['fine_deg']
            med = min(surv, key=lambda a: sum(d(rel[a], rel[b]) for b in surv))
            fine = [k for k in surv if np.linalg.norm(rel[k][0] - rel[med][0]) > RIGID['fine_m'] or
                    _rel_angle(rel[k][1], rel[med][1]) > RIGID['fine_deg']]
            grip_out[h] = (WR[med].T @ rots[med], rel[med][0])
            source = f'medoid of {len(surv)} (exposure {int(med)})'
        elif not surv and prev is not None:
            # nothing survived: the grip carries over from the previous contact hold (no jump at the contact change)
            grip_out[h] = prev
            source = 'previous hold grip (no surviving measurement)'
        elif h in grips:
            # too few survivors to define a grip of their own: the rest-derived grip holds, and the few survivors
            # are checked against it with the fine tolerance
            grip_out[h] = grips[h]
            fine = [k for k in surv if np.linalg.norm(rel[k][0] - grips[h][1]) > RIGID['fine_m'] or
                    _rel_angle(rel[k][1], _g_ori(grips[h][0])) > RIGID['fine_deg']]
            source = f'bracket grip ({len(surv)} surviving measurements)'
        elif prev is not None:
            grip_out[h] = prev
            source = 'previous hold grip (no surviving measurement)'
        else:
            source = 'none'
        if h in grip_out:
            prev = grip_out[h]
        rejected += coarse + fine
        info[h] = dict(grip=source, measured=len(ks), coarseRejected=len(coarse), fineRejected=len(fine))
    return dict(rejected=rejected, holds=info, grips=grip_out)


def _rest_extent(ok, C, c0, k, step, grasp):
    """Extend a verified rest stretch from exposure k in direction step while the object is not grasped and every
    accepted measurement stays at the rest pose (within rest_reject_m): the same rest, so the same pose."""
    n = len(C)
    j = k
    while 0 <= j + step < n and not grasp[j + step] and (not ok[j + step] or np.linalg.norm(C[j + step] - c0) <= BRACKET['rest_reject_m']):
        j += step
    return j


def _snap_stable(R, normal, cos_list):
    """Rotate R minimally so that its body z makes, with the support normal, the nearest of the stable tilts
    (|cos| values from the 07 stable resting poses; an upright cup: |cos| = 1)."""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    a = R[:, 2]
    c = float(np.clip(abs(a @ n), 0, 1))
    target = min(cos_list, key=lambda x: abs(np.degrees(np.arccos(np.clip(x, 0, 1))) - np.degrees(np.arccos(c))))
    sgn = 1. if a @ n >= 0 else -1.
    u = a - (a @ n) * n
    u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-9 else np.cross(n, [1., 0, 0] if abs(n[0]) < .9 else [0, 1., 0])
    u = u / np.linalg.norm(u)
    a_new = sgn * target * n + np.sqrt(max(0., 1 - target ** 2)) * u
    v, cth = np.cross(a, a_new), float(np.clip(a @ a_new, -1, 1))
    if np.linalg.norm(v) < 1e-9:
        return R
    K_ = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return (np.eye(3) + K_ + K_ @ K_ / (1 + cth)) @ R


def bracket_holds(t, ok, C, A, rots, WR, Wt, wv, touch, quality, stable=None):
    """V6 / V7 contact memory over a whole grasp: the object at rest before the hand closes, carried rigidly by the
    wrist, must arrive at the rest pose seen after the release. For each touch grasp run, the pickup / release
    exposures (a, b) are searched near the run's ends so that W_b W_a^-1 (pre-rest pose) lands on the post-rest pose;
    when the best error is below max_error_m the grasp is bracketed: a..b is wrist-rigid with grip W_a^-1 O_pre, and
    an accepted measurement inside it farther than reject_m from that prediction is another object (rejected)."""
    if touch is None:
        return []
    n = len(t)
    g = np.asarray(touch['grasp'], bool)        # carried over -1 exposures by the 02 port (known False there)
    runs = []
    k = 0
    while k < n:
        if g[k]:
            s = k
            while k + 1 < n and (g[k + 1] or (k + 2 < n and g[k + 2])):    # one-frame dropouts do not split a grasp
                k += 1
            runs.append((s, k))
        k += 1
    out = []
    no_contact = MODES.no_contact_mask(touch)
    for s, e in runs:
        if t[e] - t[s] < .3:
            continue
        pre_k, pre_c, pre_rot = _rest_anchor(t, ok, C, [j for j in range(s - 1, -1, -1) if t[s] - t[j] <= BRACKET['anchor_window_s']], quality, no_contact)
        post_k, post_c, post_rot = _rest_anchor(t, ok, C, [j for j in range(e + 1, n) if t[j] - t[e] <= BRACKET['anchor_window_s']], quality, no_contact)
        if pre_k is None or post_k is None:
            out.append(dict(run=[s, e], status='no rest anchor on both sides'))
            continue
        j_pre = max(pre_k)
        A_ = [a for a in range(max(j_pre + 1, 0), n) if wv[a] and abs(t[a] - t[s]) <= BRACKET['search_s']]
        B_ = [b for b in range(0, min(min(post_k), n)) if wv[b] and abs(t[b] - t[e]) <= BRACKET['search_s'] and b > s]
        best = None
        pairs = []
        for a in A_:
            gp = WR[a].T @ (pre_c - Wt[a])
            for b in B_:
                if b <= a:
                    continue
                err = float(np.linalg.norm(WR[b] @ gp + Wt[b] - post_c))
                pairs.append((err, a, b))
                if best is None or err < best[0]:
                    best = (err, a, b)
        if best is None or best[0] > BRACKET['max_error_m']:
            out.append(dict(run=[s, e], status='pre / post rest poses not wrist-rigid', errorM=None if best is None else best[0]))
            continue
        err, a, b = best
        # uncertainty of the hold's start / end: every (pickup, release) pair closing within interval_tol_m of the best
        near = [p for p in pairs if p[0] <= err + BRACKET['interval_tol_m']]
        pickup_range = [int(min(p[1] for p in near)), int(max(p[1] for p in near))]
        release_range = [int(min(p[2] for p in near)), int(max(p[2] for p in near))]
        # where the object is seen inside a range, the images decide: pickup = first exposure measured off its rest
        # pose, release = the exposure before the first one measured back at its final rest pose
        dep = BRACKET['moved_m']
        moved = [k for k in range(pickup_range[0], pickup_range[1] + 1) if ok[k] and np.linalg.norm(C[k] - pre_c) > dep and wv[k]]
        if moved and moved[0] < a:
            a = moved[0]
        settled = [k for k in range(release_range[0], release_range[1] + 1) if ok[k] and np.linalg.norm(C[k] - post_c) <= dep]
        if settled and a < settled[0] - 1 != b and wv[settled[0] - 1]:
            b = settled[0] - 1
        if (a, b) != best[1:]:
            err = float(np.linalg.norm(WR[b] @ (WR[a].T @ (pre_c - Wt[a])) + Wt[b] - post_c))
        GR = WR[a].T @ rots[pre_rot]
        Gt = WR[a].T @ (pre_c - Wt[a])
        # tilt check of the carried grip against the post-release rest pose (body z = symmetry axis)
        z_pred = (WR[b] @ GR)[:, 2]
        tilt_err = float(np.degrees(np.arccos(np.clip(abs(z_pred @ rots[post_rot][:, 2]), -1, 1))))
        if tilt_err > BRACKET['max_tilt_deg']:
            # the carried grip does not arrive with the tilt seen after the release: the object turned in the hand
            # (or a rest pose is wrong) -- not a verified rigid grasp, nothing is rejected on its basis
            out.append(dict(run=[s, e], status='pre / post rest tilts not wrist-rigid', errorM=err, tiltErrorDeg=tilt_err))
            continue
        # grip from both ends: the pickup grip and the release grip (W_b^-1 O_post) meet halfway (rotation and offset)
        # (tilt only: the body z axes are averaged, so an unobservable yaw about a symmetry axis is never mixed in)
        z0, z1 = GR[:, 2], (WR[b].T @ rots[post_rot])[:, 2]
        zm = z0 + (z1 if z0 @ z1 >= 0 else -z1)
        zm /= np.linalg.norm(zm)
        v, cth = np.cross(z0, zm), float(z0 @ zm)
        if np.linalg.norm(v) > 1e-9:
            K_ = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
            GR = (np.eye(3) + K_ + K_ @ K_ / (1 + cth)) @ GR
        Gt = .5 * (Gt + WR[b].T @ (post_c - Wt[b]))
        # while touch still reports the grasp, the object is still in the hand: the hold lasts at least to the end of
        # the touch grasp run (the closing check above used the best release exposure)
        closing_b = b
        b = max(b, min(e, min(post_k) - 1))
        rejected = []
        for i in ():            # held exposures are judged once, by the hold rule in rigid_filter
            if not ok[i]:
                continue
            w = i if wv[i] else next((j for d in range(1, 4) for j in (i - d, i + d) if 0 <= j < n and wv[j]), None)
            if w is None:
                continue        # no wrist pose within 3 exposures: nothing to check the measurement against, keep it
            far = np.linalg.norm(C[i] - (WR[w] @ Gt + Wt[w])) > BRACKET['reject_m'] + (.01 if w != i else 0.)
            tilted = np.degrees(np.arccos(np.clip(abs(A[i] @ (WR[w] @ GR)[:, 2]), -1, 1))) > BRACKET['reject_deg']
            if far or tilted:
                rejected.append(i)      # another object, or a wrong tilt
        # an object at rest stands in one of the 07 model's stable resting poses on the support (rule shared with 02):
        # the rest anchors' tilts are snapped to the nearest stable tilt about the support normal
        R_pre, R_post = rots[pre_rot], rots[post_rot]
        if stable is not None:
            R_pre, R_post = _snap_stable(R_pre, *stable), _snap_stable(R_post, *stable)
        # rest stretches next to the grasp: the object stands at its anchor pose; measurements elsewhere are rejected
        rb0 = _rest_extent(ok, C, pre_c, min(pre_k), -1, g)
        ra1 = _rest_extent(ok, C, post_c, max(post_k), +1, g)
        for (r0, r1), c0, R0 in (((rb0, a - 1), pre_c, R_pre), ((b + 1, ra1), post_c, R_post)):
            for i in range(r0, r1 + 1):
                # without any finger contact nothing can move the object: a tighter tolerance than while touched;
                # the tilt of a resting object is fixed by its stable pose: an oblique reading is a misread (15 deg)
                lim_m, lim_deg = ((BRACKET['free_rest_reject_m'], BRACKET['free_rest_reject_deg']) if no_contact[i]
                                  else (BRACKET['rest_reject_m'], BRACKET['rest_reject_deg']))
                if stable is not None:
                    lim_deg = max(lim_deg, BRACKET['stable_reject_deg']) if no_contact[i] else BRACKET['stable_reject_deg']
                if not ok[i]:
                    continue
                dev_m = np.linalg.norm(C[i] - c0)
                dev_deg = np.degrees(np.arccos(np.clip(abs(A[i] @ R0[:, 2]), -1, 1)))
                if quality[i] >= BRACKET['clear_iou'] and dev_m > BRACKET['clear_moved_m']:
                    continue    # clearly seen elsewhere: real evidence against the rest position, kept (never rejected)
                if dev_m > lim_m or dev_deg > lim_deg:
                    rejected.append(i)
        out.append(dict(run=[s, e], status='bracketed', pickup=int(a), release=int(b), errorM=err, tiltErrorDeg=tilt_err,
                        pickupRange=pickup_range, releaseRange=release_range,
                        preRestPose=(R_pre, pre_c), postRestPose=(R_post, post_c),
                        anchorFrames=[int(pre_rot), int(post_rot)], preRest=[int(x) for x in pre_k],
                        postRest=[int(x) for x in post_k], gripR=GR, gripT=Gt, rejected=rejected,
                        restBefore=[int(rb0), int(a) - 1], restAfter=[int(b) + 1, int(ra1)]))
    return out


CONF = dict(inferred_cap=dict(hold=.6, rest=.8, other=.5, mask_consistent=.8), mask_consistent_iou=.7, mask_visible_fraction=.5, mask_floor=.4, rejected_penalty=.7, rejected_window=5,
            pos_scale_m=.015, ori_scale_deg=15., hold_tilt_k=1., visible_weight=.5, traj_k=3., gap_ok_m=.005, gap_bad_m=.02, high=.7, medium=.4,
            identity=dict(measured_both_eyes=1., measured_one_eye=.7, carried_by_verified_grasp=.9,
                          verified_rest=.9, rest_no_contact=.85, unverified_hold=.5, rest=.6, interpolation=.3))


def confidence(row, k, bracket_error, no_contact, gaps, rejected_near=False, stable_ok=False, hold_tilt_error=None,
               chain_verified=False):
    """Per-exposure confidence split by quantity (uncalibrated scores in [0, 1], not probabilities):
      identity  -- is this the target object: an accepted measurement scores its worst seen eye's IoU after the
                   graph (x0.7 when only one eye sees it); an unmeasured exposure scores by what carries the identity
                   (a grasp or rest verified by both rest poses, rest while touch reports no contact, an unverified
                   hold, rest, interpolation). The IoU says the mask fits, not how much of the object was seen, so
                   a measured identity is also weighted by the best eye's visible model fraction: x (1 - w + w * vis);
      position  -- of the object centre, from the graph's marginal sigma (capped by the bracket closing error + 5 mm
                   inside a verified grasp): 1 / sqrt(1 + (sigma / 15 mm)^2);
      tilt      -- of the symmetry axis (or full rotation), from the marginal orientation sigma: 1/sqrt(1+(s/15 deg)^2).
                   Inside a verified hold the graph sigma only reflects the factors, not how well the grip is known:
                   sigma is at least hold_tilt_k x the bracket's closing tilt error (rest before vs rest after);
      axialYaw  -- rotation about a symmetry axis: unobservable for a symmetric 07 object (no score);
      contact   -- only with the optional 03 hand-surface factors: touching sites' distance to the surface;
      relation  -- what carries an unseen estimate: fixed in the hand (verified by both rest poses: score from the
                   closing error, 1/sqrt(1+(e/20 mm)^2)), static with no finger contact, static, free;
      presence  -- the approximate location even when the pose is not determinable: centre + radius (2 sigma of the
                   position, at least 5 mm) and its score (identity, or the relation when the object is unseen);
      overall   -- identity x sqrt(position x tilt) x contact, with grade high >= .7, medium >= .4, else low."""
    b = CONF['identity']
    bracketed = bracket_error is not None
    if row['visual_update_accepted']:
        seen = [v for v in row['iouAfterGraph'] if v is not None and v > 0]
        basis = 'measured_both_eyes' if len(seen) >= 2 else 'measured_one_eye'
        idn = (min(seen) if seen else 0.) * b[basis]
        vis = [v for v in (row.get('visibleFractionAfterGraph') or []) if v is not None]
        if vis:
            w = CONF['visible_weight']
            idn *= 1. - w + w * float(np.clip(max(vis), 0, 1))
    elif row['holdPhase']:
        basis = 'carried_by_verified_grasp' if bracketed else 'unverified_hold'
        idn = b[basis]
    elif row['holdMode'] == 'rest':
        basis = 'verified_rest' if bracketed else 'rest_no_contact' if no_contact else 'rest'
        idn = b[basis]
    else:
        basis, idn = 'interpolation', b['interpolation']
    sp, so = row['positionUncertaintyM'], row['orientationUncertaintyDeg']
    if bracketed and not row['visual_update_accepted']:
        sp = min(sp, bracket_error + .005)     # both rest poses and the wrist path agree within bracket_error
    if row['holdPhase'] and hold_tilt_error is not None:
        so = max(so, CONF['hold_tilt_k'] * hold_tilt_error)
    pos = 1. / (1. + (sp / CONF['pos_scale_m']) ** 2) ** .5
    tilt = 1. / (1. + (so / CONF['ori_scale_deg']) ** 2) ** .5
    con = None
    if row['holdPhase'] and gaps:
        gm = float(np.median(list(gaps.values())))
        con = 1. if gm <= CONF['gap_ok_m'] else max(.5, 1. - .5 * (gm - CONF['gap_ok_m']) / (CONF['gap_bad_m'] - CONF['gap_ok_m']))
    score = float(np.clip(idn * (pos * tilt) ** .5 * (con if con is not None else 1.), 0, 1))
    # relation to hand / support that carries the estimate when the object is not seen
    if row['holdPhase']:
        rel = (('fixed_in_hand_verified', 1. / (1. + (bracket_error / .02) ** 2) ** .5) if bracketed
               else ('fixed_in_hand_segments', CHAIN['segments_confidence']) if chain_verified   # hand-set value
               else ('in_hand_unverified', .5))
    elif row['holdMode'] == 'rest':
        rel = ('static_no_contact', 1.) if no_contact else (('static_verified', .9) if bracketed else ('static', .6))
    else:
        rel = ('free', .3)
    mask_ok = None
    if not row['visual_update_accepted']:
        seen = [v for v in row['iouAfterGraph'] if v is not None]
        both = len(seen) == 2 and min(seen) >= CONF['mask_consistent_iou']
        vis = [v for v in (row.get('visibleFractionAfterGraph') or []) if v is not None]
        # the shared physical rule holds for this output: a verified fixed grip in the hand, or off the hand a
        # stable resting tilt on the support (stable_ok, computed by the caller)
        physical = rel[0] == 'fixed_in_hand_verified' if row['holdPhase'] else bool(stable_ok)
        full = both and physical and len(vis) == 2 and min(vis) >= CONF['mask_visible_fraction']
        if full:
            # no accepted measurement, but the output -- which obeys the shared physical rule here (fixed grip in
            # the hand / stable pose off it) -- explains both eyes' masks over a fair share of its silhouette
            # (07 mesh projection vs mask, rule shared with 02): direct image evidence for identity, position, tilt
            mask_ok = float(min(seen))
            idn, basis = max(idn, mask_ok), 'mask_consistent_output'
            pos, tilt = max(pos, mask_ok), max(tilt, mask_ok)
            score = min(float(np.clip(idn * (pos * tilt) ** .5, 0, 1)), CONF['inferred_cap']['mask_consistent'])
        else:
            if both:
                # mask agreement without the physical rule or with only a small visible share (a rim-only view
                # fits a lying cup too): it supports identity and position, never the tilt
                idn, pos = max(idn, float(min(seen))), max(pos, float(min(seen)))
                score = float(np.clip(idn * (pos * tilt) ** .5, 0, 1))
            # an inferred pose is never as certain as a measured one: cap by what carries it, and penalise when this
            # exposure's own masks disagree with it or a clear measurement nearby had to be rejected
            cap = CONF['inferred_cap']['hold' if row['holdPhase'] else 'rest' if row['holdMode'] == 'rest' else 'other']
            img = float(np.clip(CONF['mask_floor'] + min(seen), CONF['mask_floor'], 1.)) if seen else 1.
            score = min(score, cap) * img * (CONF['rejected_penalty'] if rejected_near else 1.)
    r3 = lambda x: round(float(x), 3)
    return dict(score=r3(score), grade='high' if score >= CONF['high'] else 'medium' if score >= CONF['medium'] else 'low',
                relation=dict(kind=rel[0], score=r3(rel[1])),
                # where the object is, even when its pose is not determinable: a sphere around the estimated centre
                presence=dict(centerM=[r3(x) for x in row['center_reference_m']], radiusM=r3(max(.005, 2. * sp)),
                              score=r3(max(idn, rel[1] * (idn if row['visual_update_accepted'] else 1.)))),
                identity=dict(score=r3(idn), basis=basis),
                position=dict(score=r3(pos), sigmaM=r3(sp)),
                tilt=dict(score=r3(tilt), sigmaDeg=r3(so)),
                axialYaw=dict(observable=bool(row['axial_yaw_observable'])),
                contact=None if con is None else dict(score=r3(con)),
                calibrated=False, isProbability=False)


def trajectory_confidence(rows, brackets):
    """Multiply each row's confidence score by 02's trajectory consistency cTraj (k = CONF['traj_k']) and regrade.
    Adds confidence.trajectory {score, transient} per row; returns the transient runs and parameters."""
    out = TRAJ.consistency(rows, brackets, k=CONF['traj_k'])
    ct = np.asarray(out['cTraj'], float)
    inrun = np.zeros(len(rows), bool)
    for tr in out['transients']:
        inrun[max(0, tr['start'] - TRAJ.PARAMS['extend']):tr['end'] + TRAJ.PARAMS['extend'] + 1] = True
    for k, row in enumerate(rows):
        c = row['confidence']
        c['score'] = round(float(c['score'] * ct[k]), 3)
        c['grade'] = 'high' if c['score'] >= CONF['high'] else 'medium' if c['score'] >= CONF['medium'] else 'low'
        c['trajectory'] = dict(score=round(float(ct[k]), 3), transient=bool(inrun[k]))
    return dict(rule='score x cTraj (02 s02_traj_consistency: robust Kalman + RTS, Hampel transients)',
                k=CONF['traj_k'], transients=out['transients'], framesInTransients=int(inrun.sum()))


AXIS = dict(inverted_deg=110., continuity_s=.5, continuity_from_deg=0.)
PLAUS = dict(speed_m_s=1.5, floor_m=.03, flip_deg=60., below_m=.01, cap=.05, window=5, window_m=.06, window_deg=45.,
             plane_min_inliers=.5, plane_max_angle_deg=10.)


def plausibility_guard(rows, model, support):
    """Output-side physical check (the hand-anchoring in holds is 04 A's job). An output exposure is implausible when
      jump   -- its centre is farther than speed*dt + floor from BOTH neighbours (a one-frame spike), or from the
                previous one at a hold-free boundary;
      flip   -- its axis turns by more than flip_deg from both neighbours (an upside-down / sideways read);
      below  -- the 07 mesh's lowest point lies more than below_m under the support plane.
    Such exposures are never presented as measured or confident: visual_update_accepted False, conditional,
    inferred_source 'implausible', confidence capped at `cap` (grade low), reasons in row['implausible']."""
    n = len(rows)
    C = np.array([r['center_reference_m'] for r in rows], float)
    A = np.array([r['axis_reference'] for r in rows], float)
    t = np.array([r['time_s'] for r in rows], float)
    nrm = off = None
    below_tol = PLAUS['below_m']
    if (support or {}).get('status') == 'complete':
        # the below-support test only trusts a confident plane (02 support confidence: inlier ratio, rms, angle to up);
        # a doubtful plane widens the tolerance by its rms, a poor one disables the test
        inl = support.get('inlierRatio', support.get('inlierFraction'))
        ang = support.get('angleToUpDeg', support.get('angleToUp'))
        rms = float(support.get('rmsM') or 0.)
        poor = (inl is not None and float(inl) < PLAUS['plane_min_inliers']) or (ang is not None and float(ang) > PLAUS['plane_max_angle_deg'])
        if not poor:
            nrm, off = np.asarray(support['normalReference'], float), float(support['offsetM'])
            below_tol = PLAUS['below_m'] + 2. * rms

    def far(i, j):
        return np.linalg.norm(C[i] - C[j]) > PLAUS['speed_m_s'] * abs(t[i] - t[j]) + PLAUS['floor_m']

    def turned(i, j):
        return np.degrees(np.arccos(np.clip(A[i] @ A[j], -1, 1))) > PLAUS['flip_deg']
    # robust local trajectory: median centre and mean (sign-aligned) axis over a +-window, excluding the exposure
    w = PLAUS['window']
    flagged = 0
    for k in range(n):
        why = []
        nb = [j for j in (k - 1, k + 1) if 0 <= j < n]
        win = [j for j in range(max(0, k - w), min(n, k + w + 1)) if j != k]
        med_c = np.median(C[win], 0) if win else C[k]
        ref_a = np.sum([A[j] * np.sign(A[j] @ A[win[0]] or 1.) for j in win], 0) if win else A[k]
        ref_a = ref_a / (np.linalg.norm(ref_a) or 1.)
        if (nb and all(far(k, j) for j in nb)) or (win and np.linalg.norm(C[k] - med_c) > PLAUS['window_m']):
            why.append('jump')
        if (nb and all(turned(k, j) for j in nb)) or (win and np.degrees(np.arccos(np.clip(abs(A[k] @ ref_a), -1, 1))) > PLAUS['window_deg']):
            why.append('flip')
        if nrm is not None:
            try:
                h = model.lowest_height(C[k], rows[k].get('rotation_reference') or A[k], nrm, off)
                if h < -below_tol:
                    why.append('below_support')
            except (ValueError, TypeError):
                pass
        if why:
            r = rows[k]
            r['implausible'] = why
            r['visual_update_accepted'] = False
            r['conditional_prediction'] = True
            r['inferred_source'] = 'implausible_' + '_'.join(why)
            c = r['confidence']
            c['score'] = min(c['score'], PLAUS['cap'])
            c['grade'] = 'low'
            flagged += 1
    return dict(flagged=flagged, rule=PLAUS)


REVIEW = dict(closing_m=.015, boundary_free=True, contradiction_iou=.8, contradiction_m=.02, presence=.5, low_iou=.5, pad=2)


def review_flags(rows, quality, brackets, frames, idx):
    """a02ReviewSuggested per exposure (+ a02ReviewReasons): where 04 A+ should spend effort. Only exposures that
    the images do not already settle are flagged:
      unverified_hold      -- held, unmeasured, and the grasp is not verified by both rest poses;
      weak_bracket         -- held, unmeasured, in a grasp whose closing error exceeds closing_m (measured exposures
                              of that grasp are settled by their images and are not flagged);
      weak_measurement     -- held and measured but the graph pose explains the images poorly (min-eye IoU < low_iou);
      open_boundary        -- inside a pickup / release range with no accepted measurement there to decide it;
      contradiction        -- S4 saw the object clearly (min-eye IoU >= contradiction_iou) but the measurement was
                              rejected and lies > contradiction_m from the output: confident evidence against v3;
      low_presence         -- the approximate-location score is below presence.
    Flags are padded by `pad` exposures. Returns the merged windows [first, last, reasons]."""
    n = len(rows)
    reasons = [set() for _ in range(n)]
    weak = {}
    for br in brackets:
        if br['status'] == 'bracketed':
            for k in range(br['pickup'], br['release'] + 1):
                weak[k] = br['errorM'] > REVIEW['closing_m']
            for r0, r1 in (br['pickupRange'], br['releaseRange']):
                if not any(rows[k]['visual_update_accepted'] for k in range(r0, r1 + 1)):
                    for k in range(r0, r1 + 1):
                        reasons[k].add('open_boundary')
    for k, r in enumerate(rows):
        c = r['confidence']
        if r['holdPhase'] and not r['visual_update_accepted']:
            if c['relation']['kind'] == 'in_hand_unverified':
                reasons[k].add('unverified_hold')
            elif weak.get(k):
                reasons[k].add('weak_bracket')
        if r['holdPhase'] and r['visual_update_accepted']:
            seen = [v for v in r['iouAfterGraph'] if v is not None]
            if seen and min(seen) < REVIEW['low_iou']:
                reasons[k].add('weak_measurement')
        tr = frames[idx[k]]
        if r['measurementRejected'] and quality[k] >= REVIEW['contradiction_iou'] and tr.get('center_reference_m') is not None:
            if np.linalg.norm(np.asarray(tr['center_reference_m']) - np.asarray(r['center_reference_m'])) > REVIEW['contradiction_m']:
                reasons[k].add('contradiction')
        if c['presence']['score'] < REVIEW['presence']:
            reasons[k].add('low_presence')
        if r.get('implausible'):
            reasons[k].add('implausible')
    flag = np.array([bool(s) for s in reasons])
    padded = flag.copy()
    for k in np.flatnonzero(flag):
        padded[max(0, k - REVIEW['pad']):k + REVIEW['pad'] + 1] = True
    for k, r in enumerate(rows):
        r['a02ReviewSuggested'] = bool(padded[k])
        r['a02ReviewReasons'] = sorted(reasons[k])
    out = []
    for a, b in SC._runs(padded):
        out.append(dict(first=int(a), last=int(b), startTimeS=float(rows[a]['time_s']), endTimeS=float(rows[b]['time_s']),
                        reasons=sorted(set().union(*reasons[a:b + 1]))))
    return out


def confidence_summary(rows):
    out = dict(semantics='uncalibrated scores in [0,1], not probabilities; see s4v3_pipeline.confidence')
    hold = np.array([r['holdPhase'] for r in rows])
    for q in ('overall', 'identity', 'position', 'tilt'):
        s = np.array([r['confidence']['score'] if q == 'overall' else r['confidence'][q]['score'] for r in rows])
        out[q] = dict(median=float(np.median(s)), holdMedian=float(np.median(s[hold])) if hold.any() else None)
    g = [r['confidence']['grade'] for r in rows]
    out['grades'] = {x: g.count(x) for x in ('high', 'medium', 'low')}
    return out


EXO = dict(measured_scale=3.)
SUPPORT_REST = dict(lowest_m=.015)


def on_support_mask(model, track, ok, C, A):
    """Per exposure: does the cup stand on the support (its 07 lowest point within lowest_m of the plane)? Unmeasured
    exposures carry the last measured answer (True before the first). None without a support plane."""
    sup = track.get('support') or {}
    if sup.get('status') != 'complete' or sup.get('normalReference') is None:
        return None
    nrm, off = np.asarray(sup['normalReference'], float), float(sup['offsetM'])
    out, last = np.ones(len(ok), bool), True
    for k in range(len(ok)):
        if ok[k] and np.all(np.isfinite(C[k])):
            try:
                last = abs(float(model.lowest_height(C[k], A[k], nrm, off))) <= SUPPORT_REST['lowest_m']
            except (ValueError, TypeError):
                pass
        out[k] = last
    return out


def exo_inputs(seg, idx, times, model, n):
    """02's optional EXO helper (s02_exo_constraint.exo_factors); None without EXO, masks or the module."""
    try:
        import s02_exo_constraint as EXC
    except ImportError:
        return None
    ef = EXC.exo_factors(seg, idx, times, model)
    if ef is None or len(ef['valid']) != n:
        return None
    return ef


def hand_inputs(seg, n, times, sites):
    path, method = SC.latest_hand_surface(seg)
    if path is None:
        return None, dict(status='missing')
    h = SC.load_hand_surface(path)
    if len(h['times']) != n or not np.allclose(h['times'], times, atol=1e-6):
        return None, dict(status='grid mismatch', path=str(path))
    # one anchor row per touch column (matched by name, any layout), so graph contact factors index it by column
    hid = [SC.canon_site(x) for x in h['site_ids']]
    site_anchor = np.full((len(sites), h['anchor'].shape[1]), -1, int)
    for s, name in enumerate(sites):
        if SC.canon_site(name) in hid:
            site_anchor[s] = h['anchor'][hid.index(SC.canon_site(name))]
    return dict(hand_points=h['points'], hand_valid=h['valid'], site_anchor=site_anchor,
                hand_confidence=np.asarray(h['confidence'], float)), dict(status='used', method=method, path=str(path))


def whole_segment(seg, view, model, track, seg_dir, work, base=None, log=print):
    timing = {}
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    times = np.array([f['time_s'] for f in view['frames']], float)
    touch_path, touch_source = touch_port(seg, times, work, base)
    gin, idx, hold_v2, hold_info = S.graph_input(view, track, work, touch_path=touch_path)
    z = dict(np.load(gin, allow_pickle=False))
    n = len(idx)
    ok = np.asarray(hold_info.get('measValid', z['meas_valid']), bool).copy()
    A, WR, Wt, wv = z['axes'].copy(), z['wrist_R'], z['wrist_t'], z['wrist_valid']
    OBJ.update(symmetric=model.symmetry_axis is not None, rots=z['rots'])
    wrist_outliers = []
    if 'graspfix' in OPTS:
        # a 01 wrist pose that jumps away from its neighbours and back (cm and tens of degrees in one frame) is a
        # wrist error: with it the grip test would reject the good object reading and the hold would pull the
        # object along the bad wrist. Such exposures count as having no wrist pose.
        bad = wrist_outlier_mask(WR, Wt, wv)
        if bad.any():
            wv = np.asarray(wv, bool) & ~bad
            z['wrist_valid'] = wv
            wrist_outliers = [int(k) for k in np.flatnonzero(bad)]
    # S4 + touch's own held-tilt rejection is undone here: v3 applies the shared hold rule itself (rigid_filter),
    # with its contact-hold grips; applying both would reject against two different grips
    trk0 = {r['index']: r for r in track['frames']}
    restored = []
    for i in ((hold_info.get('heldTiltRejected') or {}).get('rejectedExposures') or []):
        if i in idx:
            k = idx.index(i)
            r = trk0.get(i) or {}
            if r.get('valid') and r.get('center_reference_m') is not None:
                ok[k] = True
                z['centers'][k] = r['center_reference_m']
                A[k] = r['axis_reference']
                from s4_object import _align_z
                z['rots'][k] = (np.asarray(r['rotation_reference'], float) @ model.R_align
                                if r.get('rotation_reference') is not None else _align_z(r['axis_reference']))
                restored.append(int(i))
    # Axis sign of a symmetric object: a measurement may report the axis upside down (rim and base look alike from
    # some views). Make the sign continuous in time, starting upright on the support (its stable pose), so a sign
    # flip is never read as a 160-180 deg turn. A real tipping (up to ~90 deg and beyond, continuously) is kept.
    if model.symmetry_axis is not None:
        from s4_object import _align_z
        sup0 = track.get('support') or {}
        up = np.asarray(sup0['normalReference'], float) if sup0.get('status') == 'complete' else None
        ref, ref_t = up, None
        held_early = None
        if 'graspfix' in OPTS:
            # inside a hold / touch grasp the cup can really be tipped past 90 deg (pouring), smoothly: there the sign
            # follows the previous accepted axis (continuity) as long as it is recent; the upper-hemisphere rule is
            # for the cup off the hand, where a reversed reading is the usual error
            held_early = np.asarray(hold_v2, bool).copy()
            if touch_path:
                held_early |= np.asarray(S.load_touch(touch_path, times[idx])['grasp'], bool)
        tk = times[idx]
        for k in range(len(idx)):
            if not ok[k] or ref is None:
                continue
            ref_tilt = np.degrees(np.arccos(np.clip(ref @ up, -1, 1))) if up is not None else 180.
            if held_early is not None and held_early[k] and ref_t is not None and tk[k] - ref_t <= AXIS['continuity_s']                     and ref_tilt >= AXIS['continuity_from_deg']:
                # already well tipped (pouring): follow the previous axis through 90 deg; below that the
                # upper-hemisphere rule is safer against a single reversed reading
                flip = A[k] @ ref < 0
            elif up is not None and np.degrees(np.arccos(np.clip(ref @ up, -1, 1))) < AXIS['inverted_deg']:
                # not inverted so far: the axis sign is the one on the upper hemisphere (a cup tipped up to ~90 deg
                # keeps its rim up); near the horizontal this is what decides, not the noisy previous reading
                flip = A[k] @ up < 0
            else:
                # the object was really turned over (pouring): follow the previous axis continuously
                flip = A[k] @ ref < 0
            if flip:
                A[k] = -A[k]
                z['rots'][k] = _align_z(A[k])
            ref, ref_t = A[k].copy(), tk[k]
    z['axes'] = A
    # single-eye measurements (02 measurement layer: monoEye, measurementSigmaScale > 1) enter the graph with their
    # sigma enlarged by that scale (the graph divides its base sigma by the quality)
    sigma_scaled = []
    no_rot = np.zeros(len(idx), bool)
    for k, i in enumerate(idx):
        r_ = trk0.get(i) or {}
        s_ = float(r_.get('measurementSigmaScale') or 1.)
        if s_ > 1.:
            z['pos_quality'][k] = z['pos_quality'][k] / s_
            z['ori_quality'][k] = z['ori_quality'][k] / s_
            sigma_scaled.append(int(i))
        # 02: a single-eye measurement gives the position only (orientationUsable false): no tilt from it at all
        no_rot[k] = r_.get('orientationUsable') is False
    z['meas_orientation_unusable'] = no_rot
    # the axis-based rules (modes, hold rule, rest checks) must not judge such a frame by its unusable tilt: it
    # borrows the nearest usable measured axis (the graph ignores its rotation anyway)
    usable = [k for k in range(len(idx)) if ok[k] and not no_rot[k]]
    for k in np.flatnonzero(no_rot):
        if usable:
            j = min(usable, key=lambda u: abs(u - k))
            A[k] = A[j]
            z['rots'][k] = z['rots'][j]
    C = np.where(ok[:, None], z['centers'], np.nan)
    touch = S.load_touch(touch_path, times[idx]) if touch_path else None
    if touch is not None:
        # 03 per-frame contact probability (three-state rule), when the port carries it
        with np.load(touch_path, allow_pickle=False) as tz:
            for f in MODES.PROB_FIELDS:
                if f in tz.files and tz[f].shape == np.asarray(touch['state']).shape:
                    touch[f] = tz[f]
                    break
            if 'unverified' in tz.files and len(tz['unverified']) == len(touch['grasp']):
                touch['unverified'] = np.asarray(tz['unverified'], bool)
    # 2. contact modes
    if 'modes' in OPTS:
        mode, gaps = MODES.select(times[idx], ok, C, A, WR, Wt, wv, z['hold_id'] >= 0, touch,
                                  on_support=on_support_mask(model, track, ok, C, A) if 'graspfix' in OPTS else None)
    else:
        mode, gaps = np.where(z['hold_id'] >= 0, 2, 1), [None] * n
    z['rest'] = z['rest'] | ((mode == 1) & ~(z['hold_id'] >= 0)) if 'modes' in OPTS else z['rest']
    # held stretches the touch grasp found outside v2's hold runs get their own hold (grip variable)
    hid0 = z['hold_id'].copy()
    nxt = int(hid0.max()) + 1
    for r0, r1 in SC._runs(np.isin(mode, MODES.HELD) & (hid0 < 0)):
        hid0[r0:r1 + 1] = nxt
        nxt += 1
    z['hold_id'] = hid0
    # an object held by the hand turns with the wrist: v2's 'keep the world tilt while hidden' is off in v3 holds
    z['tilt_keep'] = z['tilt_keep'] & ~np.isin(mode, MODES.HELD)
    # 2b. bracketed grasps (pre-rest -> wrist -> post-rest): decide the hold, reject other-object measurements
    trk = {r['index']: r for r in track['frames']}
    quality = np.array([min([v for v in (trk[i].get('iou') or []) if v is not None] or [0.]) for i in idx])
    sup = track.get('support') or {}
    stable = None
    if sup.get('status') == 'complete' and len(z['stable_normals_body']):
        # |cos| between body z and the support normal for each 07 stable resting face (face normal points down)
        stable = (np.asarray(sup['normalReference'], float),
                  sorted({round(float(abs(s[2]) / np.linalg.norm(s)), 4) for s in z['stable_normals_body']}))
    brackets = bracket_holds(times[idx], ok, C, A, z['rots'], WR, Wt, wv, touch, quality, stable) if 'bracket' in OPTS else []
    hid = z['hold_id'].copy()
    tight = {}
    rp_ok, rp_R, rp_t = np.zeros(n, bool), np.tile(np.eye(3), (n, 1, 1)), np.zeros((n, 3))
    rp_sig = np.tile([BRACKET['rest_prior_pos_m'], BRACKET['rest_prior_rot_rad']], (n, 1)).astype(float)
    for br in brackets:
        if br['status'] != 'bracketed':
            continue
        a, b = br['pickup'], br['release']
        for (r0, r1), (R0, c0) in ((br['restBefore'], br['preRestPose']), (br['restAfter'], br['postRestPose'])):
            if r1 >= r0:
                # the object stands still at its verified rest pose until the pickup / from the release on -- unless a
                # clear two-eye measurement in the stretch sees it elsewhere (kept by bracket_holds): then the images
                # rule and the stretch is left to the ordinary per-exposure modes (it is not a rest)
                # (position only: a resting object's tilt is fixed by its stable pose, oblique readings are misreads)
                contrary = [k for k in range(r0, r1 + 1) if ok[k] and quality[k] >= BRACKET['clear_iou'] and k not in br['rejected']
                            and np.linalg.norm(C[k] - c0) > BRACKET['clear_moved_m']]
                if len(contrary) >= BRACKET['contrary_min']:
                    # sustained: several clear exposures elsewhere (one stray frame does not undo a verified rest)
                    br.setdefault('restOverruled', []).extend(contrary)
                    # ... and the rest rule's rejections in this stretch are withdrawn: the images rule here
                    br['rejected'] = [i for i in br['rejected'] if not r0 <= i <= r1]
                    # it may slide or settle, but out of the hand it still stands in a stable pose on the support:
                    # oblique readings are rejected and the graph keeps it on the support plane in a stable face
                    if stable is not None:
                        # the surface it stands on there: the local support (coaster, book...) when S4 found one
                        phase = 'start' if r1 < a else 'end'
                        loc = ((sup.get('local') or {}).get(phase) or {})
                        src = loc if loc.get('restsOn') == 'local' and loc.get('status') == 'complete' else sup
                        plane = np.r_[src['normalReference'], src['offsetM']]
                        for k in range(r0, r1 + 1):
                            if ok[k] and np.degrees(np.arccos(np.clip(abs(A[k] @ R0[:, 2]), -1, 1))) > BRACKET['stable_reject_deg']:
                                br['rejected'].append(k)
                            z['upright'][k] = True
                            z['support_plane'][k] = plane
                    continue
                if contrary:
                    br.setdefault('restContraryIgnored', []).extend(contrary)
                hid[r0:r1 + 1] = -1
                mode[r0:r1 + 1] = 1
                z['rest'][r0:r1 + 1] = True
                rp_ok[r0:r1 + 1], rp_R[r0:r1 + 1], rp_t[r0:r1 + 1] = True, R0, c0
                # with no finger contact the object cannot move at all: hold it at the rest pose almost exactly
                nc = MODES.no_contact_mask(touch)[r0:r1 + 1] if touch is not None else False
                rp_sig[r0:r1 + 1] = np.where(np.asarray(nc)[..., None] if touch is not None else False,
                                             [BRACKET['free_rest_prior_pos_m'], BRACKET['free_rest_prior_rot_rad']],
                                             [BRACKET['rest_prior_pos_m'], BRACKET['rest_prior_rot_rad']])
        # a grasp verified by both rest poses is ONE hold with one grip from pickup to release: the object came out of
        # the hand as it went in (closing check), so the contact-set changes inside it did not turn it for good.
        # The grip itself is set by the first agreeing measurements of the grasp (rigid_filter), else the bracket
        h = int(hid.max()) + 1
        hid[a:b + 1] = h
        tight[h] = br
        mode[a:b + 1] = 2
        z['rest'][a:b + 1] = False
        # a verified rigid grasp turns the object with the wrist: v2's 'keep the world tilt while hidden' is off here
        z['tilt_keep'][a:b + 1] = False
        for i in br['rejected']:
            ok[i] = False
            C[i] = np.nan
    z.update(rest_prior_valid=rp_ok, rest_prior_R=rp_R, rest_prior_t=rp_t,
             rest_prior_sigma=rp_sig)
    # hold ids contiguous again
    ids = sorted({int(x) for x in hid if x >= 0})
    remap = {o: k for k, o in enumerate(ids)}
    z['hold_id'] = np.array([remap.get(int(x), -1) for x in hid])
    tight = {remap[h]: br for h, br in tight.items() if h in remap}
    drift_info = []
    if 'graspfix' in OPTS:
        # a long unbracketed hold whose in-wrist pose moves for good (fingers turn the cup while the wrist circles)
        # gets one grip per stable stretch, linked loosely by the graph like a regrasp, not one grip for all of it
        split_hid, drift_info = split_drifting_holds(z['hold_id'], set(tight), mode, ok, C, A, WR, Wt, wv, times[idx])
        if drift_info:
            ids2 = sorted({int(x) for x in split_hid if x >= 0})
            rm2 = {o: k for k, o in enumerate(ids2)}
            z['hold_id'] = np.array([rm2.get(int(x), -1) for x in split_hid])
            tight = {rm2[h]: br for h, br in tight.items() if h in rm2}
            ids = ids2
    # rigid grasps that are not bracketed: one hand-object transform per hold, from the measurements that agree on it
    # unverified touch spans give no hold anchor: their measurements do not define or test a grip
    unver = MODES.unverified_mask(touch, n)
    WRf, Wtf, wvf = (fill_wrist(WR, Wt, wv) if 'graspfix' in OPTS else (WR, Wt, wv))
    rigid_info = rigid_filter(np.where(unver, -1, z['hold_id']), mode, ok, C, A, z['rots'], WRf, Wtf, wvf,
                              {h: (br['gripR'], br['gripT']) for h, br in tight.items()})
    if 'graspfix' in OPTS:
        rigid_info['rejectReasons'] = rigid_reject_reasons(rigid_info, z['hold_id'], C, A, WRf, Wtf)
        if model.symmetry_axis is not None:
            rigid_info['signFixed'] = align_grip_signs(rigid_info, z['hold_id'], ok, A, WRf, wvf)
            # inside one rigid hold the axis keeps ONE sign in the wrist frame: a measurement whose in-wrist axis is
            # reversed against its grip is the same line read the other way round -- reverse the reading (not reject)
            for k in measurement_sign_to_grip(rigid_info, z['hold_id'], ok, A, WRf, wvf):
                A[k] = -A[k]
                z['rots'][k] = z['rots'][k] @ np.diag([1., -1., -1.])
                rigid_info.setdefault('measSignFlipped', []).append(int(k))
            z['axes'] = A
    chain_onsets, grip_refit = None, None
    if 'graspfix' in OPTS and touch is not None:
        # one pass: the finger-driven transition before each regrasp switch (from this fit) is left out of the grip
        # fit, rigid_filter runs once more without it, and the switch is re-checked with the SAME onset
        ok_t, C_t = ok.copy(), C.copy()
        for i in rigid_info['rejected']:
            ok_t[i], C_t[i] = False, np.nan
        pre_chain = chain_verify(times[idx], ok_t, C_t, A, z['rots'], WRf, Wtf, wvf, touch, z['hold_id'],
                                 rigid_info['grips'], quality, axis_only=model.symmetry_axis is not None)
        trans = np.zeros(n, bool)
        chain_onsets = {}
        for run in pre_chain:
            for l in run['links']:
                if l['kind'] == 'switch' and 'onset' in l:
                    chain_onsets[int(l['exposure'])] = l['onset']
                    if l.get('transition'):
                        trans[l['transition'][0]:l['transition'][1] + 1] = True
        if trans.any():
            old = dict(rigid_info['grips'])
            rigid_info = rigid_filter(np.where(unver | trans, -1, z['hold_id']), mode, ok, C, A, z['rots'], WRf, Wtf, wvf,
                                      {h: (br['gripR'], br['gripT']) for h, br in tight.items()})
            rigid_info['rejectReasons'] = rigid_reject_reasons(rigid_info, z['hold_id'], C, A, WRf, Wtf)
            if model.symmetry_axis is not None:
                rigid_info['signFixed'] = align_grip_signs(rigid_info, z['hold_id'], ok, A, WRf, wvf)
            grip_refit = dict(transitionFrames=[int(k) for k in np.flatnonzero(trans)],
                              change={str(h): dict(posMm=round(float(np.linalg.norm(rigid_info['grips'][h][1] - old[h][1])) * 1e3, 1),
                                                   axisDeg=round(_rel_angle(_g_ori(rigid_info['grips'][h][0]), _g_ori(old[h][0])), 2))
                                      for h in old if h in rigid_info['grips']})
    for i in rigid_info['rejected']:
        ok[i] = False
        C[i] = np.nan
    z['meas_valid'] = ok
    z['centers'] = np.nan_to_num(C)
    # a held stretch shorter than TOUCH min_frames outside any verified grasp is noise, not a hold
    for r0, r1 in SC._runs(np.isin(mode, MODES.HELD) & (z['hold_id'] >= 0)):
        if r1 - r0 + 1 < S.TOUCH['min_frames'] and not any(z['hold_id'][r0] == h for h in tight):
            mode[r0:r1 + 1] = 1
    z['hold_mode'] = mode
    # where the measured motion chose 'free', the v2 'no contact -> cannot move' rest chain does not hold
    z['rest'] = z['rest'] & (mode != 5)
    hold = np.isin(mode, MODES.HELD) & (z['hold_id'] >= 0)
    # 3. pickup binding (bracketed grasps use their verified grip with a tight prior)
    bind_info = {}
    if 'binding' in OPTS or tight:
        nh = len(ids)
        if 'binding' in OPTS:
            v, GR, Gt, bind_info = pickup_binding(times[idx], ok, np.nan_to_num(C), z['rots'], WR, Wt, wv, z['hold_id'], mode, z['rest'])
            v, GR, Gt = np.r_[v, np.zeros(nh - len(v), bool)], np.concatenate([GR, np.tile(np.eye(3), (nh - len(v), 1, 1))]), np.r_[Gt, np.zeros((nh - len(Gt), 3))]
        else:
            v, GR, Gt = np.zeros(nh, bool), np.tile(np.eye(3), (nh, 1, 1)), np.zeros((nh, 3))
        sig = np.zeros((nh, 2))
        bracketed_h = np.zeros(nh, bool)
        anchor = np.zeros(n, bool)
        # every hold's grip is fixed at its rigid-rule grip (medoid of the surviving measurements, else carried over)
        for h, (gR, gt) in rigid_info['grips'].items():
            if h < nh:
                v[h], GR[h], Gt[h] = True, gR, gt
                sig[h] = (BRACKET['bind_pos_m'], BRACKET['bind_rot_rad'])
                br = tight.get(h)
                bracketed_h[h] = bool(br)
                bind_info[h] = dict(status='bracketed' if br else 'rigid_hold', grip=rigid_info['holds'][h]['grip'],
                                    **(dict(pickup=br['pickup'], release=br['release'], errorM=br['errorM']) if br else {}))
        z.update(grip_init_valid=v, grip_init_R=GR, grip_init_t=Gt, grip_bind_sigma=sig, meas_anchor=anchor)
        if 'graspfix' in OPTS:
            z['grip_bracketed'] = bracketed_h          # label only: which grips are verified by both rest poses
    # 4. contact factors
    hand_info = dict(status='disabled')
    if 'contact' in OPTS:
        hand, hand_info = hand_inputs(seg, n, times[idx], SC.site_names(touch))
        if hand is not None:
            sdf = SC.ObjectSDF(model.V, model.F, model.symmetry_axis)
            hand_info['runs'] = contact_trust(model, sdf, track, idx, ok, z['hold_id'], hold, hand, touch)
            for run in hand_info['runs']:
                if run['hold'] in tight:
                    run['trusted'] = True        # bracketed grasp: the grip itself is verified by both rest poses
                    run['trustReason'] = 'bracketed_grasp'
                if not run['trusted']:
                    hand['hand_confidence'][run['first']:run['last'] + 1] = 0.
            z.update(hand, sdf_grid=sdf.grid, sdf_lo=sdf.lo, sdf_hi=sdf.hi, sdf_axisymmetric=np.array(sdf.axisymmetric),
                     touch_state=(touch['state'] if touch is not None else np.zeros((n, len(SC.SITES)), np.int8)),
                     touch_prob=(MODES.contact_prob(touch) if touch is not None else np.zeros((n, len(SC.SITES)))))
    # 4b. optional EXO lateral constraint (no-op without EXO: nothing is added to the graph input)
    exo_info, exo_used = dict(status='off' if 'exo' not in OPTS else 'none'), np.zeros(n, bool)
    if 'exo' in OPTS:
        ef = exo_inputs(seg, idx, times, model, n)
        if ef is not None:
            exo_used = np.asarray(ef['valid'], bool)
            z.update(exo_valid=exo_used, exo_origin=np.asarray(ef['ray_origin'], float),
                     exo_dir=np.asarray(ef['ray_dir'], float), exo_sigma_rad=np.asarray(ef['sigma_rad'], float),
                     exo_scale=np.where(ok, EXO['measured_scale'], 1.))
            exo_info = dict(status='used', frames=int(exo_used.sum()), sha256=ef.get('sha256'), frame=ef.get('frame'),
                            rule='EXO ray through the visible cup-mask centroid: lateral (2 DoF) only; x%g sigma where '
                                 'the head cams measured' % EXO['measured_scale'])
    timing['prepare'] = time.perf_counter() - t0
    frames = {r['index']: r for r in track['frames']}

    def solve(tag):
        gin3 = work / f'graph-input-v3{tag}.npz'
        np.savez(gin3, **z)
        gout = work / f'graph-output-v3{tag}.npz'
        timing['graph' + tag] = S._run([S.PY['gtsam'], '-u', HERE / 's4v3_graph.py', '--input', gin3, '--output', gout],
                                       work / f'graph-v3{tag}.log')
        g = np.load(gout, allow_pickle=False)
        t1 = time.perf_counter()
        orient = [(g['axes'][k] if model.symmetry_axis is not None else g['rots'][k] @ model.R_align.T) for k in range(n)]
        rv = reverify_safe(view, model, seg_dir, idx, g['centers'], orient, frames)
        timing['reverify' + tag] = time.perf_counter() - t1
        return g, rv
    g, rv = solve('')
    # 5. fusion (V6): where the solved hold pose departs from a measurement, the same exposure's masks decide
    fusion = []
    if 'fusion' in OPTS:
        anchor = np.array(z.get('meas_anchor', np.zeros(n, bool)), bool)      # keep the re-anchoring clear measurements
        drop = np.zeros(n, bool)
        n_anchor0 = int(anchor.sum())
        for k, i in enumerate(idx):
            if not (ok[k] and hold[k] and wv[k]):     # without a wrist pose there is no grip prediction to prefer
                continue
            dev = float(np.linalg.norm(g['centers'][k] - C[k]))
            if dev <= FUSION['min_departure_m']:
                continue
            mi_all, gi_all = frames[i].get('iou') or [], rv[k]['check']['iou']
            eyes = [e for e in range(2) if e < len(mi_all) and mi_all[e] is not None and gi_all[e] is not None]
            if not eyes:
                continue
            mi, gi = min(mi_all[e] for e in eyes), min(gi_all[e] for e in eyes)
            if mi >= FUSION['min_iou'] and mi >= gi + FUSION['iou_margin']:
                anchor[k] = True
                decision = 'measurement'
            elif gi >= mi - FUSION['tie']:
                drop[k] = True
                decision = 'grip_prediction'
            else:
                decision = 'undecided'
            fusion.append(dict(exposure=int(i), departureM=dev, measurementIou=mi, predictionIou=gi, decision=decision))
        if int(anchor.sum()) > n_anchor0 or drop.any():
            z.update(meas_anchor=anchor, meas_drop=drop)
            ok = ok & ~drop
            g, rv = solve('-fused')
    rots = g['rots']
    rows = []
    sym = getattr(model, 'symmetry', None)
    prev_rw = None
    for k, i in enumerate(idx):
        r = frames[i]
        f = view['frames'][i]
        measured = bool(ok[k])
        flag = rv[k]['flag']
        # a verified rest stretch keeps the rest pose even where one exposure's masks prefer its own measurement
        use_meas = measured and flag is not None and not rp_ok[k] and not no_rot[k]
        c = np.asarray(r['center_reference_m']) if use_meas else g['centers'][k]
        # (the measurement's axis as v3 uses it: sign-continuous for a symmetric object, not the raw reading)
        a = np.asarray(A[k]) if use_meas else g['axes'][k]
        rot = (r.get('rotation_reference') if use_meas else
               (None if model.symmetry_axis is not None else (rots[k] @ model.R_align.T).tolist()))
        # full world <- object rotation of this output (every exposure; for a symmetric object its axis is the output
        # axis and the rotation about it is arbitrary; for a discrete group the equivalent nearest the previous output)
        rw = (np.asarray(z['rots'][k], float) if use_meas else np.asarray(rots[k], float)) @ model.R_align.T
        if model.symmetry_axis is not None:
            from s4_object import _align_z
            rw = _align_z(a / np.linalg.norm(a)) @ model.R_align.T
        if sym is not None and getattr(sym, 'kind', 'none') == 'discrete':
            rw = sym.canonical(rw, prev_rw)
        prev_rw = rw
        inferred = None if measured else ('wrist_hold_' + MODES.NAMES[int(mode[k])] if hold[k] else
                                          'rest_memory' if mode[k] == 1 else 'graph_interpolation')
        if not measured and not (f.get('camera') or {}).get('valid'):
            inferred = 'camera_missing'          # no 01 camera pose: no image check possible (same label as S4)
        rows.append(dict(index=k, time_s=float(f['time_s']), valid=True, frame='recording_world',
                         left_device_ns=int(Path(f['images'][0]).stem), right_device_ns=int(Path(f['images'][1]).stem),
                         center_reference_m=[float(x) for x in c], axis_reference=[float(x) for x in a / np.linalg.norm(a)],
                         visual_update_accepted=measured, conditional_prediction=not measured, inferred_source=inferred,
                         identityState=r['identityState'], hypothesisId=r.get('hypothesisId'), mode=r.get('mode'),
                         positionQuality=r.get('positionQuality'), orientationQuality=r.get('orientationQuality'),
                         positionUncertaintyM=float(g['pos_sigma_m'][k]), orientationUncertaintyDeg=float(g['ori_sigma_deg'][k]),
                         rotation_reference=rot, rotationWorld=rw.tolist(), axialRotationObservable=model.symmetry_axis is None,
                         axial_yaw_observable=model.symmetry_axis is None, fposeScore=r.get('fposeScore'),
                         iouAfterGraph=rv[k]['check']['iou'], coverageAfterGraph=rv[k]['check']['coverage'],
                         visibleFractionAfterGraph=rv[k]['check'].get('visibleModelFraction'),
                         reverifyFlag=flag, holdPhase=bool(hold[k]), holdMode=MODES.NAMES[int(mode[k])],
                         holdModeMargin=gaps[k], lostReason=None if measured else r.get('reason'),
                         measurementRejected=bool(r['valid']) and not measured,   # wrist reach gate or fusion
                         contactSites=hold_info['contactPerExposure'][k], holdSource=hold_info.get('holdSource')))
    # hold intervals with the uncertainty of their start / end (02 decides the grip once; 04 reads this)
    tv = times[idx]
    intervals, boundary = [], np.zeros(n, bool)
    for br in brackets:
        if br['status'] == 'bracketed':
            for r_ in (br['pickupRange'], br['releaseRange']):
                boundary[r_[0]:r_[1] + 1] = True
            intervals.append(dict(status='verified_by_rest_poses', startExposure=br['pickup'], endExposure=br['release'],
                                  startRange=br['pickupRange'], endRange=br['releaseRange'],
                                  startTimeS=float(tv[br['pickup']]), endTimeS=float(tv[br['release']]),
                                  startRangeS=[float(tv[x]) for x in br['pickupRange']],
                                  endRangeS=[float(tv[x]) for x in br['releaseRange']],
                                  closingErrorM=br['errorM'], closingTiltErrorDeg=br['tiltErrorDeg']))
    for run in MODES_RUNS(hold):
        if not any(run[0] <= iv['endExposure'] and iv['startExposure'] <= run[1] for iv in intervals):
            intervals.append(dict(status='unverified', startExposure=run[0], endExposure=run[1], startRange=None, endRange=None,
                                  startTimeS=float(tv[run[0]]), endTimeS=float(tv[run[1]])))
    # chained verification of holds the single bracket could not close (graspfix)
    chain, seg_ver = [], np.zeros(n, bool)
    if 'graspfix' in OPTS:
        chain = chain_verify(times[idx], ok, C, A, z['rots'], WRf, Wtf, wvf, touch, z['hold_id'], rigid_info['grips'],
                             quality, axis_only=model.symmetry_axis is not None, onsets=chain_onsets)
        for run in chain:
            if run['status'] == 'unverified':
                continue
            for iv in intervals:
                if iv['status'] == 'unverified' and iv['startExposure'] <= run['run'][1] and run['run'][0] <= iv['endExposure']:
                    iv['status'] = run['status']
                    seg_ver[iv['startExposure']:iv['endExposure'] + 1] = True
    for run in chain:
        for l in run['links']:
            if l.get('transition') and (l.get('regrasp') or {}).get('observed'):
                for k in range(l['transition'][0], l['transition'][1] + 1):
                    rows[k]['gripTransition'] = True       # finger-driven change between two grips
    # graspPhase: the hand grasps the object (touch opposition), whether or not it is carried yet; holdPhase: carried
    grasp = np.asarray(touch['grasp'], bool) if touch is not None else hold.copy()
    for k, row in enumerate(rows):
        row['holdBoundaryUncertain'] = bool(boundary[k])
        row['graspPhase'] = bool(grasp[k] or hold[k])
    if exo_info.get('status') == 'used':
        for k, row in enumerate(rows):
            row['exoUsed'] = bool(exo_used[k])
    # 6. per-exposure confidence (uncalibrated score, not a probability)
    gaps_final = None
    if hand_info.get('status') == 'used':
        sites = SC.site_names(touch)
        hd = dict(points=hand['hand_points'], valid=hand['hand_valid'], site_ids=sites, anchor=hand['site_anchor'])
        gaps_final = SC.contact_report(model, sdf, rows, hd, touch['state'] if touch is not None else None, sites=sites)
    no_contact = MODES.no_contact_mask(touch) if touch is not None else np.zeros(n, bool)
    # exposures inside a verified bracket (rest before pickup, the hold, rest after release) and its closing error
    br_err = np.full(n, np.nan)
    br_tilt = np.full(n, np.nan)
    for br in brackets:
        if br['status'] == 'bracketed':
            lo_, hi_ = br['restBefore'][0], max(br['restAfter'][1], br['release'])
            br_err[lo_:hi_ + 1] = br['errorM']
            if br.get('tiltErrorDeg') is not None:
                br_tilt[br['pickup']:br['release'] + 1] = br['tiltErrorDeg']
    # off the hand, does the output stand in a 07 stable resting tilt on the support (within stable_reject_deg)?
    stable_out = np.zeros(n, bool)
    if stable is not None:
        nrm = stable[0] / np.linalg.norm(stable[0])
        for k, row in enumerate(rows):
            c = abs(float(np.asarray(row['axis_reference']) @ nrm))
            stable_out[k] = min(abs(np.degrees(np.arccos(np.clip(c, 0, 1))) - np.degrees(np.arccos(np.clip(s, 0, 1))))
                                for s in stable[1]) <= BRACKET['stable_reject_deg']
    clear_rej = np.array([bool(r['measurementRejected']) and quality[k] >= BRACKET['clear_iou'] for k, r in enumerate(rows)])
    wnd = CONF['rejected_window']
    for k, row in enumerate(rows):
        row['confidence'] = confidence(row, k, None if np.isnan(br_err[k]) else float(br_err[k]), bool(no_contact[k]),
                                       gaps_final[k]['contactGapM'] if gaps_final is not None else {},
                                       rejected_near=bool(clear_rej[max(0, k - wnd):k + wnd + 1].any()),
                                       stable_ok=stable_out[k],
                                       hold_tilt_error=None if np.isnan(br_tilt[k]) else float(br_tilt[k]),
                                       chain_verified=bool(seg_ver[k]))
    # whole-path consistency (02's robust Kalman + RTS smoother): a frame or a short run that leaves the motion path
    # and comes back is not credible however good its own image evidence; every exposure's score is multiplied by it
    traj = trajectory_confidence(rows, brackets)
    # (off by default until it goes live together with 02's measurement-layer change; S4V3_OPTS=...,plausibility)
    # support for the check: the 02 layer-2 support (with its plane confidence) when current, else the track's fit
    sup_l2 = ((S.layer2_support(seg) if hasattr(S, 'layer2_support') else None) or {}).get('support')
    plaus = plausibility_guard(rows, model, sup_l2 or sup) if 'plausibility' in OPTS else dict(flagged=0, rule='off')
    review_windows = review_flags(rows, quality, brackets, frames, idx)
    extra = dict(reviewWindows=review_windows, rigidGrasps=rigid_info['holds'], plausibility=plaus,
                 brackets=[{k: v for k, v in br.items() if k not in ('gripR', 'gripT', 'preRestPose', 'postRestPose')}
                           for br in brackets],solverVersion=VERSION, options=sorted(OPTS), touchSource=touch_source, handSurface=hand_info,
                 confidenceSummary=confidence_summary(rows), trajectory=traj, holdIntervals=sorted(intervals, key=lambda x: x['startExposure']),
                 pickupBinding={str(k): v for k, v in bind_info.items()}, fusion=fusion,
                 holdPhases={k: v for k, v in hold_info.items() if k not in ('contactPerExposure', 'measValid')},
                 graph=dict(errorBefore=float(g['error_before']), errorAfter=float(g['error_after']), factors=int(g['factors']),
                            contact=json.loads(str(g['contact_stats'])), gripSource=json.loads(str(g['grip_source']))),
                 modeCounts={MODES.NAMES[m]: int((mode == m).sum()) for m in MODES.NAMES})
    if 'graspfix' in OPTS:
        extra['gripDriftSplits'] = drift_info
        extra['chainVerify'] = chain
        extra['gripRefit'] = grip_refit
        extra['gripSignFixed'] = rigid_info.get('signFixed', [])
        extra['wristOutliers'] = wrist_outliers
        extra['measSignFlipped'] = rigid_info.get('measSignFlipped', [])
        extra['rigidRejectReasons'] = rigid_info.get('rejectReasons', [])
    _sym = getattr(model, 'symmetry', None)
    extra['symmetry'] = dict(kind=getattr(_sym, 'kind', 'continuous_axis' if model.symmetry_axis is not None else 'none'),
                             source=getattr(_sym, 'source', None), visual=getattr(_sym, 'visual', None),
                             rotationAboutAxisObservable=model.symmetry_axis is None)
    if exo_info.get('status') == 'used':          # only then: recordings without EXO stay byte-identical
        extra['exo'] = exo_info
    return rows, extra, timing


def v2_whole_segment(seg, view, model, track, seg_dir, work, touch_path=None):
    """The v2 (02's current s4_pipeline) whole-segment stage on the same track, for the comparison."""
    work = Path(work)
    gin, idx, hold, hold_info = S.graph_input(view, track, work, touch_path=touch_path)
    gout = work / 'graph-output.npz'
    S._run([S.PY['gtsam'], '-u', V2_GRAPH, '--input', gin, '--output', gout], work / 'graph.log')
    g = np.load(gout, allow_pickle=False)
    frames = {r['index']: r for r in track['frames']}
    ok = np.asarray(hold_info['measValid'], bool)
    orient = [(g['axes'][k] if model.symmetry_axis is not None else g['rots'][k] @ model.R_align.T) for k in range(len(idx))]
    rv = reverify_safe(view, model, seg_dir, idx, g['centers'], orient, frames)
    rows = []
    for k, i in enumerate(idx):
        r = frames[i]
        use_meas = ok[k] and rv[k]['flag'] is not None
        c = np.asarray(r['center_reference_m']) if use_meas else g['centers'][k]
        a = np.asarray(r['axis_reference']) if use_meas else g['axes'][k]
        rows.append(dict(index=k, time_s=float(view['frames'][i]['time_s']), valid=True, center_reference_m=c.tolist(),
                         axis_reference=(a / np.linalg.norm(a)).tolist(), visual_update_accepted=bool(ok[k]),
                         holdPhase=bool(hold[k]), iouAfterGraph=rv[k]['check']['iou'], rotation_reference=None))
    return rows


POINTER = 'manifest-s4-touch-v3-30hz.json'
# Per-exposure input: the 02 measurement layer (FoundationPose both-eye per-exposure measurements, track.json).
# Since the 02 restructure (2026-11-29) v3 is the only S4 + touch version; v2's code is used as a library only.
S4_INPUT = ('object_pose_measure_02', 'manifest-02-pose-measure-30hz.json')
V3_FIELDS = ('rotationWorld', 'holdMode', 'holdModeMargin', 'graspPhase', 'holdBoundaryUncertain', 'measurementRejected', 'confidence',
             'a02ReviewSuggested', 'a02ReviewReasons', 'implausible')


def current_measure_run(seg):
    """The 02 measurement layer this v3 result is computed from: the current object_pose_measure_02 pointer of the
    segment; its track.json (checked against trackSha256) and the masks it names. v3 never recomputes segmentation,
    depth or FoundationPose."""
    import workflow_02_seg as w
    from s02_seg_source import result_dir, url_path
    state = w.pointer_state(seg, S4_INPUT[0])
    stale_ok = os.environ.get('S4V3_DEV_ALLOW_STALE') == '1' and '--publish' not in sys.argv   # development only
    if state not in ('current', 'rebound') and not stale_ok:
        raise ValueError(f'02 逐帧测量（{S4_INPUT[0]}）不是当前交付的结果（{state}），需先计算')
    path = result_dir(seg) / S4_INPUT[1]
    p = json.loads(path.read_text(encoding='utf8'))
    track = url_path(p['trackUrl'], p)
    if not track.is_file():
        raise ValueError(f'02 逐帧测量缺少追踪文件：{track}')
    sha = SC_sha(track)
    if sha != p.get('trackSha256'):
        raise ValueError(f'02 逐帧测量的追踪文件与记录的 sha256 不一致：{track}')
    return track.parent.parent, dict(methodId=S4_INPUT[0], pointer=str(path), pointerSha256=SC_sha(path),
                                     trackSha256=sha, solverVersion=p.get('solverVersion'))


def SC_sha(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def publish(seg, rows, extra, timing, work, source):
    """Seg pointer manifest-s4-touch-v3-30hz.json: the S4 v2 exposure contract (ego-02-exposures-v2 fields, same
    meanings) plus the v3 fields, the result-level holdIntervals and the S4 run it was computed from."""
    S.METHOD, S.POINTER = METHOD, POINTER          # reuse the v2 writer for the shared contract fields
    target = S.publish(seg, rows, dict(extra, holdPhases=extra.get('holdPhases')), timing, work)
    from s02_seg_source import url_path
    p0 = json.loads(target.read_text(encoding='utf8'))
    exposures = url_path(p0['v7ExposureUrl'], p0)          # dev results carry urlBase 'dev' (S4 writer, page_url)
    doc = json.loads(exposures.read_text(encoding='utf8'))
    doc['fields'] = list(doc['fields']) + list(V3_FIELDS)
    exposures.write_text(json.dumps(doc, default=float), encoding='utf8')
    # 30 Hz sidecar: each grid frame carries the confidence of its exposure (the page shows it per frame)
    sidecar = url_path(p0['objectSidecarUrl'], p0)
    side = json.loads(sidecar.read_text(encoding='utf8'))
    et = np.array([r['time_s'] for r in rows])
    for f in side['frames']:
        k = int(np.argmin(np.abs(et - f['time_s'])))
        if abs(et[k] - f['time_s']) <= .02:
            c = rows[k]['confidence']
            f['confidence'] = dict(score=c['score'], grade=c['grade'], identity=c['identity']['score'],
                                   position=c['position']['score'], tilt=c['tilt']['score'], relation=c['relation']['kind'],
                                   presenceRadiusM=c['presence']['radiusM'], basis=c['identity']['basis'],
                                   trajectory=(c.get('trajectory') or {}).get('score'),
                                   transient=(c.get('trajectory') or {}).get('transient'))
            f['holdPhase'] = rows[k]['holdPhase']
            if rows[k].get('rotationWorld') is not None:
                f['rotation_reference'] = rows[k]['rotationWorld']        # world <- object, 3 x 3
    side['symmetry'] = extra.get('symmetry')
    sidecar.write_text(json.dumps(side, default=float), encoding='utf8')
    p = json.loads(target.read_text(encoding='utf8'))
    p.update(objectSidecarSha256=SC_sha(sidecar), v7ExposureSha256=SC_sha(exposures), solverVersion=VERSION, methodVersion=METHOD_VERSION, options=extra['options'],
             holdIntervals=extra['holdIntervals'], confidenceSummary=extra['confidenceSummary'], reviewWindows=extra['reviewWindows'], touchSource=extra['touchSource'],
             handSurface=extra['handSurface'], pickupBinding=extra['pickupBinding'], modeCounts=extra['modeCounts'],
             **({'brackets': [{k: br.get(k) for k in ('run', 'status', 'pickup', 'release', 'errorM', 'tiltErrorDeg')}
                              for br in extra['brackets']], 'gripDriftSplits': extra.get('gripDriftSplits', []),
                 'chainVerify': [{k: r[k] for k in ('run', 'status', 'axisOnly')} for r in extra.get('chainVerify', [])]}
                if 'graspfix' in OPTS else {}),
             **({'exo': extra['exo'], 'exoSha256': extra['exo'].get('sha256')} if extra.get('exo') else {}),
             symmetry=extra.get('symmetry'), inputResult=source, v3Fields=list(V3_FIELDS),
             handInput='01 wrists; contact port (02 base, else 03 hand03_touch_fast, else 01 glove rule); no 03 hand fit')
    tmp = target.with_suffix('.tmp')
    tmp.write_text(json.dumps(p, ensure_ascii=False, default=float), encoding='utf8')
    os.replace(tmp, target)
    return target


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--clip', required=True)
    ap.add_argument('--from-run', type=Path, default=None,
                    help='an S4 run dir with track/track.json (default: the current S4 + touch result of the segment)')
    ap.add_argument('--work', required=True, type=Path)
    ap.add_argument('--segmentation', type=Path, default=None, help='masks dir (default: the run\'s own, else the one track.json names, e.g. the 02 base)')
    ap.add_argument('--v2', action='store_true', help='also run the v2 whole-segment stage on the same track')
    ap.add_argument('--publish', action='store_true', help='write the seg pointer ' + POINTER)
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=False)
    source = None
    if a.from_run is None:
        a.from_run, source = current_measure_run(a.clip)
    base = None
    try:
        from s02_base import load_base
        base = load_base(a.clip)                     # 02 layer-1 contact port when it is current
    except Exception:
        base = None
    view, model = S.load_view(a.clip)
    track = json.loads((a.from_run / 'track' / 'track.json').read_text(encoding='utf8'))
    seg_dir = a.segmentation or (_data_root.resolve(track['segmentation']) if not (a.from_run / 'segmentation').is_dir() else a.from_run / 'segmentation')
    rows, extra, timing = whole_segment(a.clip, view, model, track, seg_dir, a.work / 'v3', base=base)
    (a.work / 'v3-rows.json').write_text(json.dumps(dict(rows=rows, extra=extra, timing=timing), default=float), encoding='utf8')
    if a.publish:
        if source is None:      # explicit run (development): record it as the input
            source = dict(methodId=S4_INPUT[0], run=str(a.from_run), trackSha256=SC_sha(a.from_run / 'track' / 'track.json'),
                          note='explicit --from-run (development)')
        extra.update(identity=json.loads((seg_dir / 'identity.json').read_text(encoding='utf8')) if (seg_dir / 'identity.json').is_file() else None,
                     support=((S.layer2_support(a.clip) if hasattr(S, 'layer2_support') else None) or {}).get('support') or track.get('support'),
                     depthModel=track.get('depth'))
        print(json.dumps(dict(pointer=str(publish(a.clip, rows, extra, timing, a.work, source)))), flush=True)
    if a.v2:
        times = np.array([f['time_s'] for f in view['frames']], float)
        tp, _ = touch_port(a.clip, times, a.work, None)
        (a.work / 'v2').mkdir()
        rows2 = v2_whole_segment(a.clip, view, model, track, seg_dir, a.work / 'v2', touch_path=tp)
        (a.work / 'v2-rows.json').write_text(json.dumps(dict(rows=rows2), default=float), encoding='utf8')
    print(json.dumps(dict(modeCounts=extra['modeCounts'], graph=extra['graph'], touch=extra['touchSource'],
                          timing={k: round(v, 1) for k, v in timing.items()})), flush=True)


if __name__ == '__main__':
    main()
