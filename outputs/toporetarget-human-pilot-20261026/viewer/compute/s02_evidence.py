"""02 object evidence (object_evidence_02, role evidence): the target's per-exposure 6D pose as VISUAL EVIDENCE.

Division of work (2026-11-29, user-approved): 02 publishes object evidence; holds, grip and contact attribution are
decided in 04 Part A. This method therefore uses no hold / grip / contact assumption:
  * measurements: the S4 FoundationPose per-exposure poses of the 02 shared perception base (masks + stereo depth of
    object_perception_base), accepted by S4's own both-eye checks (track.json; no touch involved in the track);
  * axis sign of an axisymmetric object: the 07 stable resting sign at the first measurement, then continuity between
    consecutive measurements (a reversed reading is flipped, i.e. rotated 180 deg about a body axis);
  * evidence graph (s4_graph, GTSAM): measurement priors + 'rest' (static) between consecutive exposures measured at
    the start / end rest position + free motion elsewhere; NO hold, tilt-keep, onset, upright or contact factors.
    Unmeasured exposures are filled by this graph only (interpolation with honest, growing covariance);
  * per exposure: pose, 6x6 marginal covariance (body tangent: rot rad x3, trans m x3), the world position covariance,
    measured / inferred flags, the output pose's both-eye mask IoU / coverage / visible share, its height above the
    02 layer-2 support, the displacement from the nearer rest pose and whether a sustained move relative to the support
    is measured; rejection hints of the prior methods (S4 + touch) are attached as hints only (by='prior:...').
Reads (consumes): 02 object_perception_base (masks, depth; its identity guard used 03 contact30 -- an indirect 03
dependency through the base's version), 02 scene_support_02_base, the S4 track measurements, the 07 model.
CPU only (the GPU track is reused from the S4 + touch run on the same base).
"""
import json
import os
from pathlib import Path
import time

import numpy as np

VERSION = 'object-evidence-02-v6-20261201'   # v6: EXO consistency also without EXO-assisted / polished exposures
# v5:   # v5: generic symmetry group (descriptor symmetry; discrete coset continuity); per-triangle silhouettes
# v4 history:   # v4: restCheck on the upright-equivalent bottom; rest = no grasp, no contact (+03 windows), motion-free   # v2: 30 Hz sidecar on the delivery grid; vision-only measurement quality
EXPOSURE_SCHEMA = 'ego-02-evidence-v1'
SIDECAR_SCHEMA = 'ego-02-evidence-30hz-v1'
METHOD = 'object_evidence_02'
POINTER = 'manifest-02-evidence-30hz.json'
SOURCE_METHOD = 'object_pose_measure_02'           # the 02 per-exposure pose measurement (prerequisite layer)
CONFIG = dict(rest_near_m=.01, rest_n=5, move_m=.01, move_frames=3,
              # vision-only measurement quality (2026-11-29): tilt sigma x 1/max(visible share, vis_floor); an
              # axisymmetric reading whose mirror tilt about the viewing ray explains the masks within
              # ambiguity_iou is ambiguous: tilt sigma >= max(ambiguity_min_rad, the mirror angle); a reading turning
              # faster than max_rate_dps from the previous measurement is down-weighted x jump_scale
              vis_floor=.3, ambiguity_iou=.02, ambiguity_min_rad=.5, max_rate_dps=300., jump_scale=4.,
              # axis sign: standing on the support = lowest mesh point within support_contact_m of the table / a
              # local support top, still = measured centre within still_m over +-3 measurements
              support_contact_m=.015, still_m=.01)
FIELDS = ('index', 'time_s', 'left_device_ns', 'right_device_ns', 'frame', 'valid', 'measured', 'inferredSource',
          'identityState', 'center_reference_m', 'axis_reference', 'rotation_reference', 'axialRotationObservable',
          'poseCovariance', 'positionCovarianceWorld', 'positionSigmaM', 'orientationSigmaDeg', 'restAssumed',
          'measurementIou', 'measurementVisibleFraction', 'iou', 'coverage', 'visibleFraction', 'fposeScore',
          'positionQuality', 'orientationQuality', 'axisSignFlipped', 'heightAboveSupportM', 'displacementFromRestM',
          'movedVsSupport', 'rejectionHints', 'ambiguity', 'measurementSigmaScale', 'axisSignCorrected', 'axisSignBasis')


def _ang(u, v):
    return float(np.degrees(np.arccos(np.clip(abs(np.dot(u, v)) / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1))))


def source_track(seg):
    """(pointer row, pointer path, version dir) of the S4 + touch result whose track is reused."""
    import workflow_02_seg as w
    from s02_seg_source import url_path
    path = w._result_dir(seg) / w.POINTERS[SOURCE_METHOD]
    if not path.is_file():
        raise ValueError('object_evidence_02 needs the S4 + touch result (its FoundationPose track) of this segment')
    row = json.loads(path.read_text(encoding='utf8'))
    vdir = url_path(row['trackUrl'], row).parent.parent      # <version dir>/track/track.json
    if not (vdir / 'track' / 'track.json').is_file():
        raise ValueError(f'S4 track measurements missing in {vdir}')
    return row, path, vdir


def support_of(seg):
    """The 02 layer-2 support (table plane + local rest supports), read only."""
    import workflow_02_seg as w
    from s02_base import _abs
    path = w._result_dir(seg) / 'manifest-08-support-base-30hz.json'
    if not path.is_file():
        return None, None
    p = json.loads(path.read_text(encoding='utf8'))
    return json.loads(_abs(p['supportUrl'], p).read_text(encoding='utf8')), path


REST_CHECK = dict(table_m=.015, support_m=.015, min_frames=3,
                  # motion-free rest (2026-12-01): the earliest / latest stable cluster of accepted measurements
                  seed_n=3, moved_m=.015, moved_deg=10.)   # as v3's rest_reject_m / _deg: rest readings scatter ~5 mm


def static_phase_masks(grasp, known, contact=None):
    """Pre-grasp / post-release exposures from the 02 contact port (carried grasp, three-state rule): before the first
    / after the last grasp, contact known and no grasp. contact (2026-12-01, optional, per exposure 'any site touching'):
    exposures where a finger already touches the object are not at rest either -- 009 auto-04 frames 4-8: the fingers
    push the cup over before the grasp (confirmed by the user on the video). None without any grasp."""
    g, k = np.asarray(grasp, bool), np.asarray(known, bool)
    if not g.any():
        return None
    n = len(g)
    first, last = int(np.argmax(g)), n - 1 - int(np.argmax(g[::-1]))
    i = np.arange(n)
    free = ~np.asarray(contact, bool) if contact is not None else np.ones(n, bool)
    return dict(start=(i < first) & k & ~g & free, end=(i > last) & k & ~g & free)


def contact_window_masks(times, touch):
    """Exposures inside 03's contact onset / end windows (touch port span_onset_window_s / span_end_window_s): from the
    earliest onset window start, and up to the latest end window end. 03 confirms per-exposure contact later than the
    onset (009 auto-04: thumb onset 32.328 s, any_contact from exposure 12), so the windows mark contact earlier.
    Returns (before_onset, after_end) boolean masks; all True when the port carries no windows."""
    t = np.asarray(times, float)
    before, after = np.ones(len(t), bool), np.ones(len(t), bool)
    on = np.asarray(touch['span_onset_window_s'], float) if 'span_onset_window_s' in touch.files else np.zeros((0, 2))
    end = np.asarray(touch['span_end_window_s'], float) if 'span_end_window_s' in touch.files else np.zeros((0, 2))
    on, end = on[np.isfinite(on).all(1)] if len(on) else on, end[np.isfinite(end).all(1)] if len(end) else end
    if len(on):
        before = t < float(on[:, 0].min())
    if len(end):
        after = t > float(end[:, 1].max())
    return before, after


def motion_free(mask, C, A, ok, from_end=False):
    """The stable rest cluster inside mask: starting at the earliest (from_end: latest) accepted exposures, the seed
    (seed_n readings) sets the rest centre / axis; the cluster runs until the first accepted reading that moves more
    than moved_m or tilts more than moved_deg from it (the object starts to move). Readings that are not accepted are
    skipped, not counted. Returns the reduced mask."""
    ks = [int(k) for k in np.flatnonzero(mask)]
    if from_end:
        ks = ks[::-1]
    acc = [k for k in ks if ok[k]]
    if len(acc) < REST_CHECK['seed_n']:
        return np.asarray(mask, bool).copy()
    seed = acc[:REST_CHECK['seed_n']]
    c0 = np.median(C[seed], 0)
    a0 = np.median([A[k] / np.linalg.norm(A[k]) * (1 if A[k] @ A[seed[0]] >= 0 else -1) for k in seed], 0)
    a0 /= np.linalg.norm(a0)
    out = np.zeros(len(mask), bool)
    for k in ks:
        if ok[k]:
            a = A[k] / np.linalg.norm(A[k])
            ang = float(np.degrees(np.arccos(np.clip(abs(a @ a0), -1, 1))))
            if np.linalg.norm(C[k] - c0) > REST_CHECK['moved_m'] or ang > REST_CHECK['moved_deg']:
                break
        out[k] = True
    return out


def rest_check(bottoms, phases, cup_rests_on, support_tops, upright=None):
    """Pose-based rest judgement per static phase vs the layer-2 support's cupRestsOn (support output is not changed).
    bottoms: per-exposure lowest object point above the table plane (m; NaN where not measured); upright: the same for
    the object snapped to its upright stable pose about its measured centre (2026-12-01, tilt-robust: a spurious tilt
    of a standing cup cannot fake a height change). The decision uses upright when given, else bottoms.
    phases: static_phase_masks; support_tops: {support id: top height above the table}. Returns evidence.restCheck."""
    out, corrected, flagged = {}, dict(cup_rests_on or {}), False
    for phase, edge in (('start', 'pre_contact'), ('end', 'post_release')):
        m = phases[phase] if phases else np.zeros(len(bottoms), bool)
        low = np.asarray(bottoms, float)[m]
        low = low[np.isfinite(low)]
        up_ = np.asarray(upright, float)[m] if upright is not None else low
        up_ = up_[np.isfinite(up_)]
        h = up_
        said = (cup_rests_on or {}).get(edge)
        rec = dict(supportSays=said, frames=int(len(h)), bottomMedianM=float(np.median(h)) if len(h) else None,
                   lowestPointMedianM=float(np.median(low)) if len(low) else None,
                   uprightBottomMedianM=float(np.median(up_)) if len(up_) else None,
                   lowConfidence=bool(len(h) < REST_CHECK['min_frames']))
        pose_says = None
        if len(h) and not rec['lowConfidence']:
            med = rec['bottomMedianM']
            if abs(med) <= REST_CHECK['table_m']:
                pose_says = 'table'
            else:
                near = [(abs(med - top), sid) for sid, top in (support_tops or {}).items() if top is not None]
                near = [x for x in near if x[0] <= REST_CHECK['support_m']]
                pose_says = min(near)[1] if near else 'unknown'
        rec['poseSays'] = pose_says
        rec['conflict'] = bool(pose_says is not None and said is not None and pose_says != said
                               and not (pose_says == 'unknown' or said == 'unknown'))
        if rec['conflict']:
            corrected[edge] = pose_says
            flagged = True
        out[edge] = rec
    return dict(rule=dict(REST_CHECK, basis='measured pose snapped to the 07 upright stable pose about its centre: lowest '
                                            'model point above the 02 table plane, median over the static phase '
                                            '(bottomMedianM = uprightBottomMedianM; lowestPointMedianM = unsnapped)'),
                phases=out, correctedRestsOn=corrected, flagged=flagged)


def run(seg, work):
    import s4_pipeline as S
    from s4_pipeline import object_graph_inputs, rest_signed_tilts, _sha, PY, VIEWER
    t0 = time.perf_counter()
    timing = {}
    work = Path(work)
    work.mkdir(parents=True, exist_ok=False)
    view, model = S.load_view(seg)
    src_row, src_path, vdir = source_track(seg)
    track = json.loads((vdir / 'track' / 'track.json').read_text(encoding='utf8'))
    frames = {r['index']: r for r in track['frames']}
    idx = sorted(frames)
    n = len(idx)
    if n != len(view['frames']):
        raise ValueError('S4 track does not cover the delivery exposures')
    times = np.array([frames[i]['time_s'] for i in idx])
    ok = np.array([bool(frames[i]['valid']) and bool(frames[i].get('visual_update_accepted', True)) for i in idx])
    C = np.array([frames[i]['center_reference_m'] if ok[k] else [np.nan] * 3 for k, i in enumerate(idx)], float)
    A = np.array([frames[i]['axis_reference'] if ok[k] else [0, 0, 1.] for k, i in enumerate(idx)], float)
    # objects without a continuous axis (2026-12-01): full measured rotations, each the symmetry-equivalent nearest the
    # previous measurement (SymmetryGroup.canonical; identity group -> unchanged)
    Rfull, prev_R, recanon = {}, None, 0
    if model.symmetry_axis is None:
        for k in np.flatnonzero(ok):
            r = frames[idx[k]].get('rotation_reference')
            if r is None:
                continue
            R0_ = np.asarray(r, float)
            Rk = model.symmetry.canonical(R0_, prev_R)
            recanon += int(not np.allclose(Rk, R0_))
            Rfull[k], prev_R, A[k] = Rk, Rk, Rk[:, 2]
    qp = np.array([frames[i].get('positionQuality') or 0. for i in idx])
    qo = np.array([frames[i].get('orientationQuality') or 0. for i in idx])
    support, support_path = support_of(seg)
    table = (support or {}).get('table') or {}
    nrm = np.asarray(table.get('normalReference') or [0, 0, 0], float)
    off = float(table.get('offsetM') or 0.)
    # axis sign of an axisymmetric object (vision + 07 model + support plane only; no hand, no grip):
    #   * still and standing on the support (lowest 07 mesh point at the table / a local support top, the measured
    #     centre not moving over +-3 measurements): the 07 stable resting sign (physical common sense, like 'not
    #     seen moving -> stays put');
    #   * otherwise a clear, unambiguous measurement keeps its own sign;
    #   * otherwise (ambiguous / occluded, e.g. in the hand) continuity with the previous measurement -- flagged
    #     as ambiguous with a large tilt uncertainty below; the sign is not decided by a grip assumption.
    flip = np.zeros(n, bool)
    sign_basis = [None] * n
    amb = [None] * n
    sym = (track.get('objectModel') or {}).get('symmetryAxisObject')
    seg_dir = Path(_base_segdir(seg))
    from s4_track import masks, check_pose
    M = masks(seg_dir, trim_support_rule=model.symmetry_axis is not None)
    if sym and np.linalg.norm(nrm) > 0:
        tilts = rest_signed_tilts(track)
        tops = [0.] + [float(x['topHeightAboveTableM']) for x in (support or {}).get('supports') or []
                       if x.get('topHeightAboveTableM') is not None]

        def stable_flip(a):
            t_ = float(np.degrees(np.arccos(np.clip(a @ nrm, -1, 1))))
            return bool(tilts) and min(abs(180. - t_ - s_) for s_ in tilts) < min(abs(t_ - s_) for s_ in tilts)
        ks = list(np.flatnonzero(ok))
        raw = {k: A[k] / np.linalg.norm(A[k]) for k in ks}
        anchor = {}                                       # measured index -> stable-pose sign flip (on support, still)
        for j, k in enumerate(ks):
            a = raw[k]
            tr = frames[idx[k]]
            h = min(model.lowest_height(C[k], a, nrm, off), model.lowest_height(C[k], -a, nrm, off))
            supported = min(abs(h - t_) for t_ in tops) < CONFIG['support_contact_m']
            nb = ks[max(0, j - 3):j + 4]
            still = max(np.linalg.norm(C[q] - C[k]) for q in nb) < CONFIG['still_m']
            if supported and still and tilts:
                anchor[j] = stable_flip(a)
            i0 = [x for x in (tr.get('iou') or []) if x is not None]
            cam = view['frames'][idx[k]].get('camera') or {}
            if i0 and cam.get('R_cam_from_reference') is not None:
                i1 = [x for x in check_pose(model, C[k], -a, cam, M, idx[k])['iou'] if x is not None]
                if i1 and min(i1) >= min(i0) - CONFIG['ambiguity_iou']:       # upright vs upside down alike
                    amb[k] = dict(axisSign=True)

        def chain(order):
            """sign flips along `order` (measured positions): anchors set the sign, continuity in between;
            returns {j: (flip, distance in measurements to the anchor used)}."""
            out, prev, dist = {}, None, None
            for j in order:
                a = raw[ks[j]]
                if j in anchor:
                    f, dist = anchor[j], 0
                elif prev is not None:
                    f, dist = bool(float(a @ prev) < 0), dist + 1
                else:
                    continue
                out[j] = (f, dist)
                prev = -a if f else a
            return out
        fwd, bwd = chain(range(len(ks))), chain(range(len(ks) - 1, -1, -1))
        for j, k in enumerate(ks):
            cands = [c for c in (fwd.get(j), bwd.get(j)) if c is not None]
            if j in anchor:
                flip[k], sign_basis[k] = anchor[j], 'stable_pose_on_support'
            elif cands:
                f, d = min(cands, key=lambda c: c[1])        # the nearer stable-pose anchor (in measurements)
                flip[k], sign_basis[k] = f, 'continuity_from_support_anchor'
            else:
                flip[k], sign_basis[k] = stable_flip(raw[k]), 'stable_pose_first'
            if flip[k]:
                A[k] = -A[k]
    # rest: measured at the start / end rest position (vision only)
    m = np.flatnonzero(ok)
    rest = np.zeros(n, bool)
    r0 = r1 = None
    if len(m) >= 2 * CONFIG['rest_n']:
        r0, r1 = np.median(C[m[:CONFIG['rest_n']]], 0), np.median(C[m[-CONFIG['rest_n']:]], 0)
        near = ok & (np.minimum(np.linalg.norm(C - r0, axis=1), np.linalg.norm(C - r1, axis=1)) < CONFIG['rest_near_m'])
        rest = near
    # vision-only measurement quality -> per-measurement tilt sigma factor
    scale = np.ones(n)
    prev_k = None
    for k in np.flatnonzero(ok):
        tr = frames[idx[k]]
        vis = [v for v in (tr.get('visibleModelFraction') or []) if v is not None]
        f_vis = 1. / max(min(vis), CONFIG['vis_floor']) if vis else 1. / CONFIG['vis_floor']
        f = f_vis
        cam = view['frames'][idx[k]].get('camera') or {}
        if sym and cam.get('valid', True) and cam.get('R_cam_from_reference') is not None:
            R_ = np.asarray(cam['R_cam_from_reference'], float)
            cc = -R_.T @ np.asarray(cam['t_cam_from_reference_m'], float)
            a = np.asarray(tr['axis_reference'], float)      # the measured (signed) axis, as its iou was measured
            a = a / np.linalg.norm(a)
            v = (C[k] - cc) / np.linalg.norm(C[k] - cc)
            alt = a - 2 * (a @ v) * v                    # mirror tilt about the viewing ray: same projected rim ellipse
            i0 = [x for x in (tr.get('iou') or []) if x is not None]
            i1 = [x for x in check_pose(model, C[k], alt, cam, M, idx[k])['iou'] if x is not None]
            if i0 and i1 and min(i1) >= min(i0) - CONFIG['ambiguity_iou']:
                mirror = float(np.arccos(np.clip(abs(a @ alt), -1, 1)))
                need = max(CONFIG['ambiguity_min_rad'], mirror)
                f = max(f, need / 0.06 * max(float(qo[k]), .2))       # graph: sigma = .06 / max(qo, .2) * f
                amb[k] = dict(amb[k] or {}, kind='mirror_tilt_about_view_ray', iou=round(min(i0), 3), mirrorIou=round(min(i1), 3),
                              mirrorAngleDeg=round(float(np.degrees(mirror)), 1))
        if prev_k is not None:
            dt = max(times[k] - times[prev_k], 1e-3)
            rate = (model.symmetry.rot_distance(Rfull[k], Rfull[prev_k]) if k in Rfull and prev_k in Rfull
                    else _ang(A[k], A[prev_k])) / dt
            if rate > CONFIG['max_rate_dps']:
                f *= CONFIG['jump_scale']
                amb[k] = dict(amb[k] or {}, jumpDegPerS=round(rate, 1))
        scale[k] = f
        prev_k = k
    obj_in = object_graph_inputs(track, idx, frames, ok)
    if flip.any():
        obj_in['rots'][flip] = obj_in['rots'][flip] @ np.diag([1., -1., -1.])
    for k, Rk in Rfull.items():                       # body frame = object frame (no R_align without an axis)
        obj_in['rots'][k] = Rk
    z = np.zeros(n, bool)
    gin = work / 'graph-input.npz'
    np.savez(gin, times=times, meas_valid=ok, centers=np.nan_to_num(C), axes=A, pos_quality=qp, ori_quality=qo,
             wrist_valid=z, wrist_R=np.tile(np.eye(3), (n, 1, 1)), wrist_t=np.zeros((n, 3)), hold_id=np.full(n, -1),
             rest=rest, slip_scale=np.ones(n), onset_tight=z, upright=z, support_plane=np.zeros((n, 4)), tilt_keep=z,
             ori_sigma_scale=scale, **obj_in)
    t1 = time.perf_counter()
    S._run([PY['gtsam'], '-u', VIEWER / 'compute' / 's4_graph.py', '--input', gin, '--output', work / 'graph-output.npz'],
           work / 'graph.log')
    timing['graph'] = time.perf_counter() - t1
    g = np.load(work / 'graph-output.npz')
    t1 = time.perf_counter()
    # both-eye image check of the output poses (the masks loaded once above)
    rv = [dict(check=check_pose(model, g['centers'][k], g['axes'][k], view['frames'][i]['camera'], M, i))
          if (view['frames'][i].get('camera') or {}).get('valid', True) and view['frames'][i].get('camera') else
          dict(check=dict(iou=[None, None], coverage=[None, None], visibleModelFraction=[None, None]))
          for k, i in enumerate(idx)]
    timing['reverify'] = time.perf_counter() - t1
    # prior-method rejection hints (S4 + touch): attached, never used
    hp = src_row.get('holdPhases') or {}
    hints = {}
    for key, reason in (('heldTiltRejected', 'tilt_vs_grip'), ('heldOutOfReach', 'out_of_reach'), ('axisSignFlipped', 'axis_sign')):
        for i in (hp.get(key) or {}).get('rejectedExposures') or (hp.get(key) or {}).get('exposures') or []:
            hints.setdefault(int(i), []).append(dict(reason=reason, by='prior:' + SOURCE_METHOD))
    for k in np.flatnonzero(flip):
        if sign_basis[k] == 'stable_pose_on_support':
            hints.setdefault(int(k), []).append(dict(reason='axis_sign_stable_pose', by='evidence:07_stable_pose_on_support'))
    # support-relative evidence
    disp = np.full(n, np.nan)
    if r0 is not None:
        disp = np.minimum(np.linalg.norm(g['centers'] - r0, axis=1), np.linalg.norm(g['centers'] - r1, axis=1))
    moved_m = ok & (disp > CONFIG['move_m'])
    sustained = np.zeros(n, bool)
    run_, start = 0, None
    meas_k = list(np.flatnonzero(ok))
    for j, k in enumerate(meas_k):                    # consecutive MEASURED exposures
        if moved_m[k]:
            run_ += 1
            start = j if run_ == 1 else start
            if run_ >= CONFIG['move_frames']:
                for q in meas_k[start:j + 1]:
                    sustained[q] = True
        else:
            run_ = 0
    rows = []
    r3 = lambda x: None if x is None or not np.isfinite(x) else round(float(x), 6)
    for k, i in enumerate(idx):
        f = view['frames'][i]
        tr = frames[i]
        R = g['rots'][k]
        cov = g['cov6'][k]
        Pw = R @ cov[3:, 3:] @ R.T
        rot_ref = None if sym else (R @ model.R_align.T).tolist()
        h = model.lowest_height(g['centers'][k], R @ model.R_align.T if not sym else g['axes'][k], nrm, off) \
            if np.linalg.norm(nrm) > 0 else None
        chk = rv[k]['check']
        rows.append(dict(
            index=k, time_s=float(times[k]), left_device_ns=int(Path(f['images'][0]).stem), right_device_ns=int(Path(f['images'][1]).stem),
            frame='recording_world', valid=True, measured=bool(ok[k]),
            inferredSource=None if ok[k] else ('rest_graph' if rest[max(0, k - 1)] and rest[min(n - 1, k + 1)] else 'interpolation_graph'),
            identityState=tr.get('identityState'), center_reference_m=[float(x) for x in g['centers'][k]],
            axis_reference=[float(x) for x in g['axes'][k] / np.linalg.norm(g['axes'][k])], rotation_reference=rot_ref,
            axialRotationObservable=sym is None, poseCovariance=np.round(cov, 10).tolist(), positionCovarianceWorld=np.round(Pw, 10).tolist(),
            positionSigmaM=float(g['pos_sigma_m'][k]), orientationSigmaDeg=float(g['ori_sigma_deg'][k]), restAssumed=bool(rest[k]),
            measurementIou=tr.get('iou') if ok[k] else None, measurementVisibleFraction=tr.get('visibleModelFraction') if ok[k] else None,
            iou=chk.get('iou'), coverage=chk.get('coverage'), visibleFraction=chk.get('visibleModelFraction'),
            fposeScore=tr.get('fposeScore'), positionQuality=tr.get('positionQuality'), orientationQuality=tr.get('orientationQuality'),
            axisSignFlipped=bool(flip[k]), heightAboveSupportM=r3(h), displacementFromRestM=r3(disp[k]),
            movedVsSupport=bool(sustained[k]) if ok[k] else None, rejectionHints=hints.get(k),
            ambiguity=amb[k], measurementSigmaScale=round(float(scale[k]), 3) if ok[k] else None,
            axisSignCorrected=bool(flip[k]), axisSignBasis=sign_basis[k]))
    extra = dict(sourceTrack=dict(method=SOURCE_METHOD, pointerSha256=_sha(src_path), versionDir=str(vdir)),
                 support=dict(pointerSha256=_sha(support_path) if support_path else None, table=table or None,
                              cupRestsOn=(support or {}).get('cupRestsOn')),
                 rest=dict(start=None if r0 is None else r0.tolist(), end=None if r1 is None else r1.tolist(), rule=CONFIG),
                 graph=dict(errorBefore=float(g['error_before']), errorAfter=float(g['error_after']), factors=int(g['factors']),
                            factorsUsed='measurement priors + rest (measured at a rest position) + free motion; no hold / contact'),
                 counts=dict(exposures=n, measured=int(ok.sum()), axisSignFlipped=int(flip.sum()), restAssumed=int(rest.sum()),
                             ambiguous=int(sum(1 for x in amb if x and x.get('kind'))), axisSignAmbiguous=int(sum(1 for x in amb if x and x.get('axisSign'))),
                             signStablePose=int(sum(1 for b in sign_basis if b == 'stable_pose_on_support')), jumps=int(sum(1 for x in amb if x and x.get('jumpDegPerS'))),
                             movedVsSupport=int(sustained.sum()), symmetryRecanonicalised=recanon),
                 symmetry=model.symmetry.describe())
    # objects without a symmetry axis (2026-12-01): the measured full rotations (an axis alone is not a pose)
    Rm = [Rfull.get(k) for k in range(n)] if model.symmetry_axis is None else None
    extra['restCheck'] = rest_check_of(seg, model, C, A, ok, nrm, off, support, Rm)
    # optional EXO cross-view consistency (only when the base segmented the EXO view; otherwise no field)
    try:
        from s02_exo_constraint import consistency
        rots = [np.asarray(r['rotation_reference'], float) if r.get('rotation_reference') is not None
                else np.asarray(model.rotation(r['axis_reference']), float) for r in rows]
        cc = consistency(seg, [r['center_reference_m'] for r in rows], rots, model)
    except (ImportError, OSError, KeyError, ValueError):
        cc = None
    if cc is not None:
        # 2026-12-01 (S02_EXO_ASSIST): exposures measured with the EXO view in the loop are not an independent check;
        # the summary over the other exposures is reported next to the all-exposure one
        assisted = np.array([frames[i].get('measurementKind') == 'exo_assist'
                             or bool((frames[i].get('multiviewPolish') or {}).get('applied')) for i in idx], bool)
        v_ = np.asarray(cc['exoVisible'], bool) & np.isfinite(cc['iou']) & ~assisted
        iv = np.asarray(cc['iou'], float)[v_]
        cc['summary']['independentOfExoAssist'] = dict(
            exoAssisted=int(assisted.sum()), exoAssistedRule='exo_assist or applied multi-view polish', exoVisible=int(v_.sum()),
            iou=dict(n=int(len(iv)), median=round(float(np.median(iv)), 3), p10=round(float(np.percentile(iv, 10)), 3),
                     p90=round(float(np.percentile(iv, 90)), 3)) if len(iv) else None)
        extra['exoConsistency'] = dict(cc['summary'], perExposure=dict(
            iou=[None if not np.isfinite(x) else round(float(x), 3) for x in cc['iou']],
            exoAssisted=[bool(x) for x in assisted],
            centroidPx=[None if not np.isfinite(x) else round(float(x), 1) for x in cc['centroidPx']],
            exoVisible=[bool(x) for x in cc['exoVisible']]))
    timing['total'] = time.perf_counter() - t0
    return rows, extra, timing


def rest_check_of(seg, model, C, A, ok, nrm, off, support, R=None):
    """evidence.restCheck from the measured poses (this layer's own source), the base contact port and the support."""
    from s02_base import load_base
    if np.linalg.norm(nrm) == 0:
        return dict(status='unavailable', reason='no table plane')
    base = load_base(seg, require_current=False)
    if not base.get('touchPath'):
        return dict(status='unavailable', reason='no contact port')
    tz = np.load(base['touchPath'], allow_pickle=False)
    if len(tz['grasp']) != len(C):
        return dict(status='unavailable', reason='contact port not on the exposure grid')
    phases = static_phase_masks(tz['grasp'], tz['known'], tz['any_contact'] if 'any_contact' in tz.files else None)
    if phases is None:
        return dict(status='unavailable', reason='no touch grasp in the segment')
    # 2026-12-01: rest = no grasp, no contact (incl. 03's onset / end windows) and motion-free (the stable cluster
    # before the object starts to move / after it stops); 009 auto-04: the fingers push the cup over from 32.32 s
    if 'times' in tz.files and len(tz['times']) == len(C):
        before, after = contact_window_masks(tz['times'], tz)
        phases = dict(start=phases['start'] & before, end=phases['end'] & after)
    phases = dict(start=motion_free(phases['start'], C, A, ok), end=motion_free(phases['end'], C, A, ok, from_end=True))
    bottoms, upright = rest_bottoms(model, C, A, ok, nrm, off, R)
    tops = {x['id']: x.get('topHeightAboveTableM') for x in (support or {}).get('supports') or []}
    return dict(status='complete', **rest_check(bottoms, phases, (support or {}).get('cupRestsOn'), tops, upright))


def rest_bottoms(model, C, A, ok, nrm, off, R=None):
    """Per exposure: (lowest model point above the plane, the same with the object snapped upright about its centre).
    Upright = the 07 stable pose of an axisymmetric object standing on the plane: its axis along the plane normal with
    the measured axis sign (base down or rim down); an object without a symmetry axis keeps its measured pose."""
    n = np.asarray(nrm, float) / np.linalg.norm(nrm)
    low, up = np.full(len(C), np.nan), np.full(len(C), np.nan)
    for k in np.flatnonzero(ok):
        if model.symmetry_axis is None:     # full rotation needed (R[k], the measured rotation_reference)
            if R is None or R[k] is None:
                continue
            low[k] = up[k] = model.lowest_height(C[k], R[k], nrm, off)
            continue
        a = A[k] / np.linalg.norm(A[k])
        low[k] = min(model.lowest_height(C[k], a, nrm, off), model.lowest_height(C[k], -a, nrm, off))
        s = n if a @ n >= 0 else -n
        up[k] = min(model.lowest_height(C[k], s, nrm, off), model.lowest_height(C[k], -s, nrm, off))
    return low, up


def _base_segdir(seg):
    from s02_base import load_base
    return load_base(seg, require_current=False)['segmentationDir']


def sidecar(rows, grid=None):
    """On the 01 delivery's 30 Hz grid (view['grid'], same rule as workflow_02_seg.write_pointer): linear
    interpolation between neighbouring exposures."""
    times = np.array([r['time_s'] for r in rows])
    if grid is not None and len(grid):
        grid = np.asarray(grid, float)
    else:
        grid = times[0] + np.arange(int(np.floor((times[-1] - times[0]) * 30 + 1e-8)) + 1) / 30 if len(times) > 1 else times
    C = np.array([r['center_reference_m'] for r in rows], float)
    A = np.array([r['axis_reference'] for r in rows], float)
    S = np.array([r['positionSigmaM'] for r in rows], float)
    O = np.array([r['orientationSigmaDeg'] for r in rows], float)
    meas = np.array([r['measured'] for r in rows])
    out = []
    for gt in grid:
        j = int(np.searchsorted(times, gt))
        lo, hi = max(0, j - 1), min(len(times) - 1, j)
        if abs(times[hi] - gt) < 1e-7:
            lo = hi
        w = 0. if hi == lo else (gt - times[lo]) / (times[hi] - times[lo])
        a = (1 - w) * A[lo] + w * A[hi]
        out.append(dict(time_s=float(gt), valid=True, center_reference_m=((1 - w) * C[lo] + w * C[hi]).tolist(),
                        axis_reference=(a / np.linalg.norm(a)).tolist(), measured=bool(meas[lo] and meas[hi] and hi == lo),
                        interpolated=bool(hi != lo), positionSigmaM=float(max(S[lo], S[hi])),
                        orientationSigmaDeg=float(max(O[lo], O[hi]))))
    return out


def publish(seg, rows, extra, timing, work):
    import workflow_02_seg as w
    from s02_seg_source import result_dir, page_url, replace_file
    from s02_base import load_base, _sha
    view = w.delivery(__import__('workflow_segments').Segments().resolve(seg), {},
                      __import__('workflow_segments').Segments().resolve(seg).session / 'calibration.json')
    out = Path(work) / 'published'
    out.mkdir(parents=True, exist_ok=True)
    exposures = out / 'evidence.json'
    exposures.write_text(json.dumps(dict(schema=EXPOSURE_SCHEMA, clip=seg, methodId=METHOD, frame='recording_world', units='m',
                                         samplingIdentitySha256=view['samplingIdentitySha256'], fields=list(FIELDS),
                                         covarianceConvention='poseCovariance: body tangent (rot x,y,z rad; trans x,y,z m); '
                                                              'positionCovarianceWorld: world 3x3 m^2',
                                         frames=rows)), encoding='utf8')
    side = out / 'evidence-30hz.json'
    side.write_text(json.dumps(dict(schema=SIDECAR_SCHEMA, clip=seg, sourceKind='object', outputHz=30,
                                    samplingIdentitySha256=view['samplingIdentitySha256'], frames=sidecar(rows, view.get('grid')))), encoding='utf8')
    bases = set()

    def rel(q):
        url, b = page_url(q)
        bases.add(b)
        return url
    base = load_base(seg, require_current=False)
    pointer = dict(schema='ego-02-seg-result-v1', status='complete', clip=seg, methodId=METHOD, role='evidence', outputHz=30,
                   exposureSchema=EXPOSURE_SCHEMA, sidecarSchema=SIDECAR_SCHEMA, solverVersion=VERSION,
                   samplingIdentitySha256=view['samplingIdentitySha256'], deliverySha256=view['deliverySha256'],
                   frame='recording_world', worldId=view.get('worldId'), units='m', layer='tracking',
                   evidenceUrl=rel(exposures), evidenceSha256=_sha(exposures), objectSidecarUrl=rel(side), objectSidecarSha256=_sha(side),
                   sourceExposureFrames=len(rows), measuredExposures=sum(r['measured'] for r in rows),
                   outputFrames=len(view.get('grid') or rows), objectValidFrames=len(view.get('grid') or rows),
                   recordedObjectId=view['objectId'], targetIdentity=base['pointer'].get('targetIdentity'),
                   consumes=dict(object_perception_base=base['pointerSha256'], scene_support_02_base=extra['support']['pointerSha256'],
                                 **{SOURCE_METHOD: extra['sourceTrack']['pointerSha256']}),
                   indirectInputs=['03:hand03_touch_fast/contact30 (via object_perception_base identity guard)'],
                   extra=extra, timingSeconds={k: round(v, 1) for k, v in timing.items()},
                   **({'urlBase': 'dev'} if 'dev' in bases else {}))
    target = result_dir(seg) / POINTER
    tmp = target.with_suffix('.tmp')
    tmp.write_text(json.dumps(pointer, ensure_ascii=False, default=float), encoding='utf8')
    replace_file(tmp, target)
    return target


def validate(doc):
    """Problems of an ego-02-evidence-v1 document (empty = valid)."""
    problems = []
    if doc.get('schema') != EXPOSURE_SCHEMA:
        problems.append('schema')
    for r in doc.get('frames') or []:
        miss = [f for f in FIELDS if f not in r]
        if miss:
            problems.append(f"frame {r.get('index')}: missing {miss}")
            break
        if r['measured'] and r['inferredSource'] is not None:
            problems.append(f"frame {r['index']}: measured and inferred")
        cov = np.asarray(r['poseCovariance'], float)
        if cov.shape != (6, 6) or not np.allclose(cov, cov.T, atol=1e-9) or np.linalg.eigvalsh((cov + cov.T) / 2).min() <= 0:
            problems.append(f"frame {r['index']}: covariance not symmetric positive definite")
    return problems


if __name__ == '__main__':
    import argparse, sys
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--clip', required=True)
    ap.add_argument('--work', required=True)
    ap.add_argument('--publish', action='store_true')
    a = ap.parse_args()
    rows, extra, timing = run(a.clip, a.work)
    Path(a.work, 'result.json').write_text(json.dumps(dict(rows=rows, extra=extra, timing=timing)), encoding='utf8')
    if a.publish:
        print(json.dumps(dict(pointer=str(publish(a.clip, rows, extra, timing, a.work)))), flush=True)
    print(json.dumps(dict(counts=extra['counts'], timing={k: round(v, 1) for k, v in timing.items()})), flush=True)
