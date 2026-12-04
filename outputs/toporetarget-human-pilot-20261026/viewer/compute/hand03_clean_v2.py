"""03 hand node, method ``human_emf_clean_v2``: complete 30 Hz hand with per-frame provenance and confidence.

Same inputs and repairs as ``human_emf_clean_v1`` (hand03_clean.py, kept unchanged for its results), plus:
  * every 30 Hz frame states how it was produced (observed / interpolated / repaired / held / missing) and the
    time to the nearest good anchor on each side; interpolation quality decays with that distance;
  * wrist gaps of any length are interpolated between good anchors and clip edges are held, with growing sigma;
  * every finger and every joint gets a per-frame confidence and sigma;
  * tactile counts are interpolated in time onto the 30 Hz grid and every finger gets a continuous contact
    confidence (0-1) with per-frame evidence bits (baseline, thresholds, duration, multi-finger consistency).
See HAND03_INTERFACE.md (v2 section).
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
from pathlib import Path
import argparse
import json
import os
import re
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

import hand03_clean as v1
from hand03_clean import CHAINS, FINGERS, FLAG_BITS, _runs, _slerp_dir, sha, _bound, VIEW

METHOD_ID = 'human_emf_clean_v2'
# v3 (2026-11-28): aperture phase published only as hand_aperture_phase (not a hold state); contact rule hand03-touch-v2.
# v4 (2026-11-29): finger_position_error_cm (T, 5); inputs record touchMap + touchWeights + touchSitesCalibration.
SCHEMA = 'ego-03-hand-clean-30hz-v4'
POINTER = 'manifest-03-human_emf_clean_v2-30hz.json'
POINTERS = {'human_emf_clean_v1': 'manifest-03-hand-clean-30hz.json', METHOD_ID: POINTER}

PARAMS = dict(v1.PARAMS)
PARAMS.update(
    observedBracketMaxS=.10,               # a 30 Hz sample between two good exposures this close is "observed"
    wristFillSigmaRate=(.08, 40.),         # m/s, deg/s growth with distance to the nearest good anchor (interior)
    wristHoldSigmaRate=(.20, 90.),         # m/s, deg/s growth when held at a clip edge
    wristSigmaReference=(.004, 1.5),       # sigma that maps to confidence 1 (cam0 tag decoding)
    localSigmaObservedM=.003, localSigmaRateMps=.05, localHoldSigmaRateMps=.12,
    fingerConfidenceTauS=.25, fingerRepairedScale=.9, fingerHeldScale=.6,
    tactileMaxInterpolationGapS=.10,
    contactShortRemovedScale=.3, contactIsolatedWeakScale=.4, contactGapClosedFloor=.6,
)
KIND = ('missing', 'observed', 'interpolated', 'repaired', 'held')
CONTACT_BITS = dict(above_enter=1, hysteresis_hold=2, gap_closed=4, short_removed=8, isolated_weak=16,
                    multi_finger_support=32, strong=64, tactile_invalid=128)


def _nearest_good(t, good):
    """Index and time distance of the nearest good sample to the left and right of every sample."""
    n = len(t)
    idx = np.flatnonzero(good)
    left = np.full(n, -1); right = np.full(n, -1)
    if len(idx):
        pos = np.searchsorted(idx, np.arange(n), side='right') - 1
        left = np.where(pos >= 0, idx[np.clip(pos, 0, None)], -1)
        pos = np.searchsorted(idx, np.arange(n), side='left')
        right = np.where(pos < len(idx), idx[np.clip(pos, None, len(idx) - 1)], -1)
    dl = np.where(left >= 0, t - t[np.clip(left, 0, None)], np.inf)
    dr = np.where(right >= 0, t[np.clip(right, 0, None)] - t, np.inf)
    return left, right, dl, dr


# ----------------------------------------------------------------------------- wrist
def wrist_grid(t, ta, pos, rot, valid, source, corner_rms, p=PARAMS):
    """Bias/spike-cleaned wrist anchors resampled on the 30 Hz grid with kind, gaps, sigma and confidence."""
    pos = np.asarray(pos, float); rot = np.asarray(rot, float)
    wp, wr, ws, wstate, spike, switches, bias = v1.clean_wrist_anchors(ta, pos, rot, valid, source, corner_rms, p)
    good = wstate == 'observed'                         # directly observed, bias-corrected, not a spike
    n = len(t)
    gi = np.flatnonzero(good)
    out_p = np.full((n, 3), np.nan); out_r = np.full((n, 3, 3), np.nan); sig = np.full((n, 2), np.inf)
    kind = np.zeros(n, np.int8); gl = np.full(n, np.inf); gr = np.full(n, np.inf)
    for i, ti in enumerate(t):
        lo = gi[ta[gi] <= ti + 1e-9]; hi = gi[ta[gi] >= ti - 1e-9]
        a = lo[-1] if len(lo) else None; b = hi[0] if len(hi) else None
        if a is not None: gl[i] = ti - ta[a]
        if b is not None: gr[i] = ta[b] - ti
        if a is None and b is None:
            continue
        if a is not None and b is not None:
            if a == b:
                out_p[i], out_r[i], sig[i], kind[i] = wp[a], wr[a], ws[a], 1
                continue
            u = (ti - ta[a]) / (ta[b] - ta[a])
            out_p[i] = (1 - u) * wp[a] + u * wp[b]
            out_r[i] = Slerp([0., 1.], Rotation.from_matrix(wr[[a, b]]))([u]).as_matrix()[0]
            base = np.maximum(ws[a], ws[b])
            if ta[b] - ta[a] <= p['observedBracketMaxS'] + 1e-9:
                sig[i], kind[i] = base, 1
            else:
                sig[i] = base + min(gl[i], gr[i]) * np.asarray(p['wristFillSigmaRate'])
                kind[i] = 2
        else:
            k = a if a is not None else b
            d = gl[i] if a is not None else gr[i]
            out_p[i], out_r[i] = wp[k], wr[k]
            sig[i] = ws[k] + d * np.asarray(p['wristHoldSigmaRate'])
            kind[i] = 4
    ref = np.asarray(p['wristSigmaReference'])
    conf = np.where(kind > 0, np.clip(np.min(ref[None] / sig, axis=1), 0., 1.), 0.)
    return dict(position=out_p, rotation=out_r, sigma=np.where(np.isfinite(sig), sig, np.nan), kind=kind,
                gap_left=gl, gap_right=gr, confidence=conf, spikeAnchors=int(spike.sum()),
                switches=switches, bias=bias)


# ----------------------------------------------------------------------------- fingers
def fingers_grid(t, local, local_valid, sensor_valid, p=PARAMS):
    """Detect bad finger samples (v1 rules), then fill every frame with kind, gaps, sigma and confidence."""
    local = np.asarray(local, float)
    _, _, flags, _, rep = v1.clean_fingers(t, local, local_valid, sensor_valid, p)   # detection + reference bones
    bad = (flags & (FLAG_BITS['joint_spike'] | FLAG_BITS['joint_limit'] | FLAG_BITS['bone_length'] |
                    FLAG_BITS['emf_sensor_invalid'])) > 0
    n = len(t)
    out = np.full_like(local, np.nan); out[:, 0] = 0.
    kind = np.zeros((n, 5), np.int8); gl = np.full((n, 5), np.inf); gr = np.full((n, 5), np.inf)
    conf = np.zeros((n, 5)); lsig = np.full((n, 5), np.nan)
    tau = p['fingerConfidenceTauS']
    for f, c in enumerate(CHAINS):
        good = local_valid & ~bad[:, f]
        bones = np.asarray(rep['referenceBoneLengthsM'][FINGERS[f]])
        left, right, dl, dr = _nearest_good(t, good)
        gl[:, f], gr[:, f] = dl, dr
        for i in range(n):
            a, b = left[i], right[i]
            if good[i]:
                out[i, list(c[1:])] = local[i, list(c[1:])]
                kind[i, f], conf[i, f], lsig[i, f] = 1, 1., p['localSigmaObservedM']
            elif a >= 0 and b >= 0:
                u = (t[i] - t[a]) / (t[b] - t[a]); pts = [np.zeros(3)]
                for s in range(len(c) - 1):
                    d = _slerp_dir(local[a, c[s + 1]] - local[a, c[s]], local[b, c[s + 1]] - local[b, c[s]], u)
                    pts.append(pts[-1] + bones[s] * d)
                out[i, list(c[1:])] = pts[1:]
                near = min(dl[i], dr[i])
                kind[i, f] = 3 if local_valid[i] else 2       # repaired = detected bad; interpolated = no sample
                conf[i, f] = p['fingerRepairedScale'] * np.exp(-near / tau)
                lsig[i, f] = p['localSigmaObservedM'] + near * p['localSigmaRateMps']
            elif a >= 0 or b >= 0:
                k = a if a >= 0 else b; d = dl[i] if a >= 0 else dr[i]
                out[i, list(c[1:])] = local[k, list(c[1:])]
                kind[i, f] = 4
                conf[i, f] = p['fingerHeldScale'] * np.exp(-d / tau)
                lsig[i, f] = p['localSigmaObservedM'] + d * p['localHoldSigmaRateMps']
    return dict(local=out, kind=kind, gap_left=gl, gap_right=gr, confidence=conf, sigma=lsig, flags=flags, report=rep)


# ----------------------------------------------------------------------------- tactile
def tactile_grid(t, ta, counts, count_valid, p=PARAMS):
    """Counts interpolated onto the grid, v1 interval logic, continuous per-finger contact confidence."""
    counts = np.asarray(counts, float); good = np.asarray(count_valid, bool) & np.isfinite(counts).all(1)
    n = len(t)
    grid = np.full((n, 5), np.nan); valid = np.zeros(n, bool)
    gi = np.flatnonzero(good)
    for i, ti in enumerate(t):
        lo = gi[ta[gi] <= ti + 1e-9]; hi = gi[ta[gi] >= ti - 1e-9]
        if len(lo) and len(hi):
            a, b = lo[-1], hi[0]
            if a == b:
                grid[i], valid[i] = counts[a], True
            elif ta[b] - ta[a] <= p['tactileMaxInterpolationGapS'] + 1e-9:
                u = (ti - ta[a]) / (ta[b] - ta[a]); grid[i] = (1 - u) * counts[a] + u * counts[b]; valid[i] = True
    tact = v1.clean_tactile(t, np.nan_to_num(grid), valid, p)
    level = np.zeros((n, 5)); confidence = np.zeros((n, 5)); bits = np.zeros((n, 5), np.int64)
    signal = np.full((n, 5), np.nan)
    for f in range(5):
        info = tact['fingers'][f]
        if info.get('baselineCounts') is None:
            bits[:, f] |= CONTACT_BITS['tactile_invalid']; continue
        s = grid[:, f] - info['baselineCounts']; signal[:, f] = s
        mid = .5 * (info['enterCounts'] + info['leaveCounts'])
        width = max(info['noiseCounts'], .25 * (info['enterCounts'] - info['leaveCounts']))
        level[:, f] = np.where(valid, 1. / (1. + np.exp(-(np.nan_to_num(s) - mid) / width)), 0.)
        raw = tact['raw_active'][:, f]
        bits[valid & (np.nan_to_num(s) >= info['enterCounts']), f] |= CONTACT_BITS['above_enter']
        bits[raw & ~(np.nan_to_num(s) >= info['enterCounts']), f] |= CONTACT_BITS['hysteresis_hold']
        bits[~valid, f] |= CONTACT_BITS['tactile_invalid']
    trusted = tact['active']
    confidence[:] = level
    for iv in tact['intervals']:
        f = FINGERS.index(iv['finger']); sl = slice(iv['startIndex'], iv['endIndex'] + 1)
        closed = ~tact['raw_active'][sl, f]
        bits[sl, f][closed] |= CONTACT_BITS['gap_closed']
        seg = confidence[sl, f]
        seg[closed] = np.maximum(seg[closed], p['contactGapClosedFloor'])
        if 'multi_finger' in iv['reason']:
            bits[sl, f] |= CONTACT_BITS['multi_finger_support']
        if 'strong' in iv['reason']:
            bits[sl, f] |= CONTACT_BITS['strong']
        if not iv['trusted']:
            bits[sl, f] |= CONTACT_BITS['isolated_weak']
            seg *= p['contactIsolatedWeakScale']
        confidence[sl, f] = seg
    # raw hysteresis frames dropped by the minimum-duration rule
    in_interval = np.zeros_like(trusted)
    for iv in tact['intervals']:
        in_interval[iv['startIndex']:iv['endIndex'] + 1, FINGERS.index(iv['finger'])] = True
    removed = tact['raw_active'] & ~in_interval
    bits[removed] |= CONTACT_BITS['short_removed']
    confidence[removed] *= p['contactShortRemovedScale']
    confidence[~valid] = 0.
    return dict(counts=grid, signal=signal, valid=valid, level=level, confidence=np.clip(confidence, 0., 1.),
                bits=bits, tact=tact)


# ----------------------------------------------------------------------------- assembly
def clean_hand(reference, candidate, evidence, p=PARAMS):
    frames, cframes, anchors = reference['frames'], candidate['frames'], reference['sourceAnchors']
    n = len(frames)
    if len(cframes) != n or any(abs(a['time_s'] - b['time_s']) > 1e-7 for a, b in zip(frames, cframes)):
        raise ValueError('03 reference and candidate are not on the same 30 Hz grid')
    t = np.array([f['time_s'] for f in frames], float)
    ta = np.array([a['time_s'] for a in anchors], float)
    if len(evidence['times']) != len(ta) or np.abs(np.asarray(evidence['times']) - ta).max() > 1e-6:
        raise ValueError('03 sensor evidence is not on the source exposures of the reference')
    local_valid = np.array([bool(f.get('local_valid')) and f.get('derived_xyz_local_m') is not None for f in cframes])
    local = np.array([f['derived_xyz_local_m'] if v else np.full((25, 3), np.nan) for f, v in zip(cframes, local_valid)], float)
    nearest = np.clip(np.searchsorted(ta, t), 0, len(ta) - 1)
    lft = np.clip(nearest - 1, 0, len(ta) - 1)
    nearest = np.where(np.abs(ta[lft] - t) < np.abs(ta[nearest] - t), lft, nearest)
    sensor_valid = np.asarray(evidence['emf_valid'], bool)[nearest]
    av = np.array([bool(a['valid']) for a in anchors])
    apos = np.array([a['wrist_translation_reference_m'] if v else [np.nan] * 3 for a, v in zip(anchors, av)], float)
    arot = np.array([a['wrist_rotation_reference_from_wrist'] if v else np.eye(3) for a, v in zip(anchors, av)], float)
    arrays, report = clean_arrays(t, ta, local, local_valid, sensor_valid, apos, arot, av,
                                  np.asarray(evidence['tag_source']).astype(str),
                                  np.asarray(evidence['tag_corner_rms_px'], float),
                                  np.asarray(evidence['finger_delta_counts'], float),
                                  np.isfinite(np.asarray(evidence['pressure_age_s'], float)), p)
    arrays['source_exposure_index'] = nearest
    return arrays, report


def clean_arrays(t, ta, local, local_valid, sensor_valid, apos, arot, av, wrist_source, wrist_rms,
                 counts, count_valid, p=PARAMS):
    """Shared 03 v2 core: finger repair, wrist bias/gap fill and tactile contact on the output clock t.

    ta is the observation clock of the wrist anchors and tactile counts; local/sensor_valid are on t."""
    n = len(t)
    F = fingers_grid(t, local, local_valid, sensor_valid, p)
    W = wrist_grid(t, ta, apos, arot, av, wrist_source, wrist_rms, p)
    T = tactile_grid(t, ta, counts, count_valid, p)
    fk = F['kind']; wk = W['kind']
    local_ok = (fk > 0).all(1)
    wrist_ok = wk > 0
    hand_valid = local_ok & wrist_ok
    joints = np.full((n, 25, 3), np.nan)
    joints[hand_valid] = np.einsum('nij,nkj->nki', W['rotation'][hand_valid], F['local'][hand_valid]) + W['position'][hand_valid][:, None]
    # joint confidence / sigma: wrist joint from the wrist, finger joints from their finger chain
    joint_conf_local = np.ones((n, 25)); joint_sig_local = np.zeros((n, 25))
    for f, c in enumerate(CHAINS):
        joint_conf_local[:, list(c[1:])] = F['confidence'][:, f:f + 1]
        joint_sig_local[:, list(c[1:])] = F['sigma'][:, f:f + 1]
    lever = np.linalg.norm(np.nan_to_num(F['local']), axis=2)
    ws = W['sigma']
    joint_sigma = np.sqrt(ws[:, :1] ** 2 + (lever * np.deg2rad(ws[:, 1:2])) ** 2 + joint_sig_local ** 2)
    joint_conf = joint_conf_local * W['confidence'][:, None]
    finger_flags = F['flags'].copy()
    finger_flags[fk == 3] |= FLAG_BITS['finger_repaired']
    finger_flags[fk == 4] |= FLAG_BITS['finger_held']
    finger_flags[fk == 0] |= FLAG_BITS['local_missing']
    wflags = np.zeros(n, np.int64)
    wflags[wk == 2] |= FLAG_BITS['wrist_filled']; wflags[wk == 4] |= FLAG_BITS['wrist_filled']
    wflags[wk == 0] |= FLAG_BITS['wrist_missing']
    for sw in W['switches']:
        wflags[np.abs(t - sw['timeS']) <= 1 / 60 + 1e-9] |= FLAG_BITS['wrist_label_switch']
    frame_flags = wflags | np.bitwise_or.reduce(finger_flags, axis=1)
    hand_conf = np.where(local_ok, F['confidence'].min(1), 0.)
    arrays = dict(
        source_times_s=t, source_joints_reference_m=joints, source_hand_valid=hand_valid,
        selected_hand_xyz_local_m=F['local'], selected_hand_local_point_valid=np.repeat(local_ok[:, None], 25, 1),
        source_wrist_position_reference_m=W['position'], source_wrist_rotation_reference=W['rotation'],
        source_wrist_valid=wrist_ok,
        wrist_kind=wk, wrist_gap_left_s=W['gap_left'], wrist_gap_right_s=W['gap_right'],
        wrist_sigma_position_m=W['sigma'][:, 0], wrist_sigma_rotation_deg=W['sigma'][:, 1], wrist_confidence=W['confidence'],
        finger_kind=fk, finger_gap_left_s=F['gap_left'], finger_gap_right_s=F['gap_right'],
        finger_confidence=F['confidence'], finger_sigma_local_m=F['sigma'], finger_flags=finger_flags,
        joint_confidence=joint_conf, joint_sigma_m=joint_sigma, joint_confidence_local=joint_conf_local,
        hand_confidence=hand_conf, frame_confidence=hand_conf * W['confidence'],
        frame_flags=frame_flags, bad_frame=((frame_flags & (FLAG_BITS['joint_spike'] | FLAG_BITS['joint_limit'] |
                                             FLAG_BITS['bone_length'] | FLAG_BITS['emf_sensor_invalid'])) > 0),
        tactile_counts=T['counts'], tactile_signal_counts=T['signal'], tactile_valid=T['valid'],
        contact_level_probability=T['level'], contact_confidence=T['confidence'], contact_evidence_bits=T['bits'],
        contact_active=T['tact']['active'], contact_raw_active=T['tact']['raw_active'], grasp_active=T['tact']['grasp'],
        grasp_confidence=np.where(T['tact']['grasp'], np.minimum(T['confidence'][:, 0], T['confidence'][:, 1:].max(1)), 0.),
        raw_hand_xyz_local_m=local, raw_local_valid=local_valid,
        finger_names=np.array(FINGERS), finger_joint_chains=np.array([json.dumps(list(c)) for c in CHAINS]),
        kind_names=np.array(KIND))
    count = lambda k: {KIND[v]: int((k == v).sum()) for v in range(len(KIND))}
    report = dict(frames=n, handValidFrames=int(hand_valid.sum()), wristKinds=count(wk),
                  fingerKinds={FINGERS[f]: count(fk[:, f]) for f in range(5)},
                  wristConfidenceMedian=float(np.median(W['confidence'])),
                  wristSpikeAnchors=W['spikeAnchors'], wristSourceBias=W['bias'], wristLabelSwitches=W['switches'],
                  fingers={k: v for k, v in F['report'].items() if k != 'maxRepairDisplacementM'},
                  tactile=dict(fingers=T['tact']['fingers'], intervals=T['tact']['intervals'], grasps=T['tact']['grasps'],
                               validFrames=int(T['valid'].sum()),
                               trustedActiveFrames={FINGERS[f]: int(T['tact']['active'][:, f].sum()) for f in range(5)}),
                  wristMountSystematicSigma=dict(positionM=p['wristMountSystematicSigma'][0], rotationDeg=p['wristMountSystematicSigma'][1],
                                                 calibrated=False, note='tag-to-wrist mount prior; wrist-to-object offset is estimated by 04'))
    return arrays, report



# ----------------------------------------------------------------------------- recorded entry (01 delivery)
RECORDED_SCHEMA = 'ego-03-hand-clean-recorded-v2'
WORLD01_SOURCE = 'world01_wrist'


def _world_pose(spec):
    """01's worldFromWrist ({rotation, translationM}); None when absent or not a finite rigid transform."""
    if not isinstance(spec, dict):
        return None
    try:
        r = np.asarray(spec['rotation'], float); t = np.asarray(spec['translationM'], float)
    except (KeyError, TypeError, ValueError):
        return None
    if (r.shape != (3, 3) or t.shape != (3,) or not np.isfinite(r).all() or not np.isfinite(t).all()
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(r), 1., atol=1e-5)):
        return None
    return r, t


TOUCH_OVERRIDE_RULES = '04_ABC_partA_moved_to_03'


def apply_touch_override(arrays, report, touch):
    """Replace the tactile/contact fields with an external 03 touch result (scripts/hand03_touch.py).

    touch: counts (n,5), valid (n,), contact_active (n,5), contact_confidence (n,5), near_saturation (n,5),
    hand_aperture_phase (n,), optional grasp_active (n,), enter_counts/leave_counts (5,), phase_names.
    Existing fields keep their meaning: tactile_counts/tactile_signal_counts are baseline-residual counts,
    contact_raw_active is the hysteresis output (no extra duration rule), contact_level_probability equals
    the override confidence. Adds tactile_near_saturation (n,5 bool), hand_aperture_phase (n int) and hand_aperture_phase_names."""
    n = len(arrays['source_times_s'])
    counts = np.asarray(touch['counts'], float).reshape(n, 5)
    valid = np.asarray(touch['valid'], bool).reshape(n) & np.isfinite(counts).all(1)
    active = np.asarray(touch['contact_active'], bool).reshape(n, 5) & valid[:, None]
    confidence = np.where(valid[:, None], np.clip(np.asarray(touch['contact_confidence'], float).reshape(n, 5), 0., 1.), 0.)
    grasp = (np.asarray(touch['grasp_active'], bool).reshape(n) if touch.get('grasp_active') is not None
             else active[:, 0] & (active.sum(1) >= 2)) & valid
    bits = np.zeros((n, 5), np.int64)
    bits[~valid] |= CONTACT_BITS['tactile_invalid']
    if touch.get('enter_counts') is not None:
        above = valid[:, None] & (np.nan_to_num(counts) >= np.asarray(touch['enter_counts'], float)[None, :])
        bits[above] |= CONTACT_BITS['above_enter']
        bits[active & ~above] |= CONTACT_BITS['hysteresis_hold']
    names = [str(x) for x in touch.get('phase_names') or ()]
    arrays.update(
        tactile_counts=counts, tactile_signal_counts=np.where(valid[:, None], counts, np.nan), tactile_valid=valid,
        contact_level_probability=confidence, contact_confidence=confidence, contact_evidence_bits=bits,
        contact_active=active, contact_raw_active=active.copy(), grasp_active=grasp,
        grasp_confidence=np.where(grasp, np.minimum(confidence[:, 0], confidence[:, 1:].max(1)), 0.),
        tactile_near_saturation=np.asarray(touch['near_saturation'], bool).reshape(n, 5) & valid[:, None],
        hand_aperture_phase=np.asarray(touch['hand_aperture_phase'], np.int8).reshape(n),
        hand_aperture_phase_names=np.array(names))
    if touch.get('site_counts') is not None:
        # Per touch block (map-derived sites, hand03_contact.layout), the same alignment as the finger fields.
        arrays.update(
            touch_site_ids=np.array([str(x) for x in touch['site_ids']]),
            touch_site_finger=np.array([str(x) for x in touch['site_finger']]),
            touch_site_segment=np.array([str(x) for x in touch.get('site_segment') or ()]),
            touch_site_face=np.array([str(x) for x in touch.get('site_face') or ()]),
            touch_site_layout_sha=np.array(str(touch.get('site_layout_sha') or '')),
            touch_site_counts=np.asarray(touch['site_counts'], np.float32).reshape(n, -1),
            touch_site_contact=np.asarray(touch['site_contact'], bool).reshape(n, -1) & valid[:, None],
            touch_site_contact_state=np.where(valid[:, None], np.asarray(touch['site_contact_state'], np.int8).reshape(n, -1), -1).astype(np.int8),
            touch_site_contact_confidence=np.asarray(touch['site_intensity'], np.float32).reshape(n, -1),
            touch_site_near_saturation=np.asarray(touch['site_near_saturation'], bool).reshape(n, -1) & valid[:, None])
    t = np.asarray(arrays['source_times_s'], float)
    intervals = [dict(finger=FINGERS[f], startS=float(t[a]), endS=float(t[b]), startIndex=int(a), endIndex=int(b),
                      peakCounts=float(np.nanmax(counts[a:b + 1, f])), trusted=True, reason='hysteresis_p95')
                 for f in range(5) for a, b in _runs(active[:, f])]
    grasps = [dict(startS=float(t[a]), endS=float(t[b]), startIndex=int(a), endIndex=int(b),
                   fingers=[FINGERS[f] for f in range(5) if active[a:b + 1, f].mean() >= .5]) for a, b in _runs(grasp)]
    phase = np.asarray(arrays['hand_aperture_phase'], int)
    report = dict(report, handAperturePhaseNames=names, tactileInput=bool(valid.any()),
                  tactile=dict(source=TOUCH_OVERRIDE_RULES, fingers=[
                      dict(finger=FINGERS[f],
                           enterCounts=None if touch.get('enter_counts') is None else float(touch['enter_counts'][f]),
                           leaveCounts=None if touch.get('leave_counts') is None else float(touch['leave_counts'][f]))
                      for f in range(5)], intervals=intervals, grasps=grasps, validFrames=int(valid.sum()),
                      trustedActiveFrames={FINGERS[f]: int(active[:, f].sum()) for f in range(5)},
                      graspFrames=int(grasp.sum()),
                      nearSaturationFrames={FINGERS[f]: int(arrays['tactile_near_saturation'][:, f].sum()) for f in range(5)},
                      handAperturePhaseFrames={(names[k] if k < len(names) else str(k)): int((phase == k).sum())
                                       for k in range(max(len(names), int(phase.max(initial=0)) + 1))}))
    return arrays, report


def clean_recorded_arrays(frames, counts=None, count_valid=None, p=PARAMS, touch_override=None):
    """03 v2 on a recorded interval delivered by 01.

    frames: per-exposure rows of the EMF/FABRIK entry (time_s, wristLocalPoints, evidence, worldFromWrist,
    wristRegistration). worldFromWrist is 01's wrist pose in the recording world frame; a missing pose is
    filled from neighbouring trusted poses (interpolated / held) with decaying confidence, never invented
    beyond the hold limit of the method. counts: optional (n, 5) tactile delta counts on the same clock.
    Returns (rows, report); each row keeps the raw entry under raw* keys and carries the clean hand.
    """
    n = len(frames)
    if n < 2:
        raise ValueError('03 clean hand needs at least two exposures')
    t = np.array([float(f['time_s']) for f in frames])
    if not np.all(np.diff(t) > 0):
        raise ValueError('03 clean hand needs strictly increasing exposure times')
    local_valid = np.array([f.get('wristLocalPoints') is not None for f in frames])
    local = np.array([f['wristLocalPoints'] if v else np.full((25, 3), np.nan)
                      for f, v in zip(frames, local_valid)], float)
    if local.shape != (n, 25, 3):
        raise ValueError('03 clean hand expects 25 wrist-local joints per exposure')
    sensor_valid = np.zeros((n, 5), bool)
    for i, f in enumerate(frames):
        for k, item in enumerate((f.get('evidence') or [])[:5]):
            sensor_valid[i, k] = item.get('status') == 'derived_from_emf'
    poses = [_world_pose(f.get('worldFromWrist')) for f in frames]
    av = np.array([q is not None for q in poses])
    apos = np.array([q[1] if q else [np.nan] * 3 for q in poses], float)
    arot = np.array([q[0] if q else np.eye(3) for q in poses], float)
    if counts is None:
        counts = np.full((n, 5), np.nan); count_valid = np.zeros(n, bool)
    counts = np.asarray(counts, float)
    count_valid = np.asarray(count_valid if count_valid is not None else np.isfinite(counts).all(1), bool)
    arrays, report = clean_arrays(t, t, local, local_valid, sensor_valid, apos, arot, av,
                                  np.full(n, WORLD01_SOURCE), np.full(n, np.nan), counts, count_valid, p)
    report = dict(report, schema=RECORDED_SCHEMA, methodId=METHOD_ID, wristInput='01 worldFromWrist (recording world frame)',
                  wristObservedFrames=int(av.sum()), tactileInput=bool(count_valid.any()))
    if touch_override is not None:
        arrays, report = apply_touch_override(arrays, report, touch_override)
    return arrays, report


def clean_recorded(frames, counts=None, count_valid=None, p=PARAMS, touch_override=None):
    """Per-exposure rows for the recorded perception payload; see clean_recorded_arrays.

    With touch_override, rows also carry hand03.handAperturePhase and hand03.nearSaturation."""
    arrays, report = clean_recorded_arrays(frames, counts, count_valid, p, touch_override=touch_override)
    names = list(report.get('handAperturePhaseNames') or ())
    kind = lambda v: KIND[int(v)]
    rows = []
    for i, f in enumerate(frames):
        ok = bool(arrays['source_hand_valid'][i])
        local_ok = bool(arrays['selected_hand_local_point_valid'][i, 0])
        rows.append(dict(
            {k: v for k, v in f.items() if k not in ('wristLocalPoints', 'worldPointsM')},
            rawWristLocalPoints=f.get('wristLocalPoints'), rawWorldPointsM=f.get('worldPointsM'),
            wristLocalPoints=arrays['selected_hand_xyz_local_m'][i].tolist() if local_ok else None,
            worldPointsM=arrays['source_joints_reference_m'][i].tolist() if ok else None,
            cleanWorldFromWrist=dict(rotation=arrays['source_wrist_rotation_reference'][i].tolist(),
                                     translationM=arrays['source_wrist_position_reference_m'][i].tolist())
            if arrays['source_wrist_valid'][i] else None,
            hand03=dict(methodId=METHOD_ID, wristKind=kind(arrays['wrist_kind'][i]),
                        wristGapS=[float(arrays['wrist_gap_left_s'][i]), float(arrays['wrist_gap_right_s'][i])],
                        wristConfidence=float(arrays['wrist_confidence'][i]),
                        wristSigma=[float(arrays['wrist_sigma_position_m'][i]), float(arrays['wrist_sigma_rotation_deg'][i])],
                        fingerKinds=[kind(v) for v in arrays['finger_kind'][i]],
                        fingerConfidence=arrays['finger_confidence'][i].tolist(),
                        jointSigmaM=arrays['joint_sigma_m'][i].tolist(),
                        frameConfidence=float(arrays['frame_confidence'][i]), badFrame=bool(arrays['bad_frame'][i]),
                        frameFlags=int(arrays['frame_flags'][i]),
                        contactConfidence=arrays['contact_confidence'][i].tolist(),
                        contactActive=arrays['contact_active'][i].tolist(), grasp=bool(arrays['grasp_active'][i]),
                        tactileValid=bool(arrays['tactile_valid'][i]))))
        if touch_override is not None:
            k = int(arrays['hand_aperture_phase'][i])
            rows[-1]['hand03'].update(handAperturePhase=names[k] if k < len(names) else k,
                                      nearSaturation=arrays['tactile_near_saturation'][i].tolist())
    return rows, report


# Continuous fields are interpolated between the bracketing exposures; labels, flags and confidences take
# the nearer exposure; rotations are slerped. Validity needs both bracketing exposures (as 04's adapter).
_GRID_LINEAR = ('source_joints_reference_m', 'selected_hand_xyz_local_m', 'source_wrist_position_reference_m',
                'tactile_counts', 'tactile_signal_counts', 'raw_hand_xyz_local_m',
                'touch_site_counts', 'touch_site_contact_confidence')
_GRID_BOTH = ('source_hand_valid', 'source_wrist_valid', 'selected_hand_local_point_valid', 'tactile_valid',
              'raw_local_valid')
# Only with a touch override (arrays carry hand_aperture_phase); without it these fields keep the nearest exposure.
_GRID_TOUCH_BOTH = ('contact_active', 'contact_raw_active', 'grasp_active', 'touch_site_contact')
_GRID_KEEP = ('hand_aperture_phase_names', 'touch_site_ids', 'touch_site_finger', 'touch_site_segment', 'touch_site_face',
              'touch_site_layout_sha')   # per-site/phase tables, not per frame


def to_grid(arrays, t_exp, grid):
    """Resample exposure-clock 03 arrays onto the 01 delivery 30 Hz grid (no extrapolation past one frame)."""
    t_exp = np.asarray(t_exp, float); grid = np.asarray(grid, float)
    frame = float(np.median(np.diff(grid)))
    if grid[0] < t_exp[0] - frame or grid[-1] > t_exp[-1] + frame:
        raise ValueError('01 delivery grid lies outside the 03 exposures')
    hi = np.clip(np.searchsorted(t_exp, grid), 1, len(t_exp) - 1); lo = hi - 1
    u = np.clip((grid - t_exp[lo]) / np.maximum(t_exp[hi] - t_exp[lo], 1e-12), 0., 1.)
    near = np.where(u < .5, lo, hi)
    touch = 'hand_aperture_phase' in arrays   # touch_override result: hand_aperture_phase/near_saturation nearest, contact both ends
    out = {}
    for key, value in arrays.items():
        a = np.asarray(value)
        if a.ndim == 0 or a.shape[0] != len(t_exp) or key in _GRID_KEEP:
            out[key] = a
        elif key in _GRID_LINEAR:
            w = u.reshape((-1,) + (1,) * (a.ndim - 1))
            out[key] = ((1 - w) * a[lo] + w * a[hi]).astype(a.dtype) if a.dtype == np.float32 else (1 - w) * a[lo] + w * a[hi]
        elif key in _GRID_BOTH:
            out[key] = a[lo] & a[hi]
        elif key in _GRID_TOUCH_BOTH and touch:
            # touch override: contact holds between exposures only when both ends hold; exact hits keep the sample
            w = u.reshape((-1,) + (1,) * (a.ndim - 1))
            out[key] = np.where(w <= 1e-9, a[lo], np.where(w >= 1 - 1e-9, a[hi], a[lo] & a[hi]))
        elif key == 'source_wrist_rotation_reference':
            r = np.full((len(grid), 3, 3), np.nan)
            ok = np.isfinite(a).all((1, 2))
            for i, (x, y, s) in enumerate(zip(lo, hi, u)):
                if ok[x] and ok[y]:
                    r[i] = Slerp([0., 1.], Rotation.from_matrix(a[[x, y]]))([s]).as_matrix()[0]
                elif ok[x] or ok[y]:
                    r[i] = a[x if ok[x] else y]
            out[key] = r
        else:
            out[key] = a[near]
    out['source_times_s'] = grid
    out['source_exposure_index'] = near
    return out


def prune_plan(computed, clip, method_id, keep, previous_pointer=None):
    """(folders to delete, previous folder kept) for a new 03 publication of one registered segment and method.

    Only viewer/computed/<seg-...>/versions/<16 hex>-03-<method_id> folders other than `keep` qualify; legacy clips,
    other methods and other nodes are never touched. One previous generation is kept: the folder the pointer named
    before this publication (previous_pointer), else the newest remaining one."""
    computed = Path(computed)
    if not re.fullmatch(r'seg-[0-9a-f]{32}', clip) or computed.name != clip:
        return [], None
    versions = (computed / 'versions').resolve()
    keep = Path(keep).resolve()
    pattern = re.compile(r'[0-9a-f]{16}-03-' + re.escape(method_id))
    out = []
    for child in sorted(versions.iterdir()) if versions.is_dir() else []:
        if child.is_symlink() or not child.is_dir() or not pattern.fullmatch(child.name):
            continue
        resolved = child.resolve()
        if resolved == keep or resolved.parent != versions:
            continue
        out.append(resolved)
    previous = None
    if previous_pointer is not None and Path(previous_pointer).is_file():
        try:
            row = json.loads(Path(previous_pointer).read_text(encoding='utf8'))
            url = row.get('arraysUrl')
            if url:
                candidate = computed.parents[2].joinpath(url).resolve().parent
                previous = candidate if candidate in out else None
        except (ValueError, OSError):
            previous = None
    if previous is None and out:
        previous = max(out, key=lambda p: (p.stat().st_mtime_ns, p.name))
    return [p for p in out if p != previous], previous


def prune_run(paths, computed, pointer_path):
    """Delete the planned folders after the pointer switched; never the folder the pointer now names."""
    import shutil
    pointer = json.loads(Path(pointer_path).read_text(encoding='utf8'))
    current = {Path(computed).parents[2].joinpath(pointer[k]).resolve().parent
               for k in ('arraysUrl', 'handCleanUrl', 'receiptUrl') if pointer.get(k)}
    removed = []
    for path in paths:
        if path in current:
            continue
        shutil.rmtree(path, ignore_errors=True)
        if not path.exists():
            removed.append(path.name)
    return removed


def publish_delivered(clip, job_id, arrays, report, delivery, grid, inputs, view=None, sidecars=None, bindings=None,
                      receipt_fields=None, *, method_id=None, schema=None, index_schema=None, pointer_name=None,
                      parameters=None, flag_bits=None, code=None):
    """Write a 03 result for a registered segment and its pointer with the 01 delivery binding.

    delivery: the segment's manifest-01-delivery.json (status complete, samplingIdentitySha256, deliverySha256).
    grid: the delivery 30 Hz frame times; arrays must already be on it (to_grid).
    sidecars: optional {file name: bytes} written into the version folder and listed (url, sha256) in the receipt.
    bindings: optional extra identity fields (e.g. touchMapSha256) copied into both the receipt and the pointer.
    receipt_fields: optional extra receipt-only fields (e.g. touchRegions).
    method_id / schema / index_schema / pointer_name / parameters / flag_bits / code: a derived 03 method publishing
    with this writer (hand03_clean_v3); the defaults are clean_v2's."""
    view = Path(view) if view else VIEW
    method_id = method_id or METHOD_ID
    pointer_name = pointer_name or POINTER
    if not re.fullmatch(r'[a-z][a-z0-9_-]{0,47}', clip) or not re.fullmatch(r'[0-9a-f]{16}', job_id):
        raise ValueError('Invalid segment or job id')
    if delivery.get('clip') != clip or delivery.get('status') != 'complete':
        raise ValueError('01 delivery is not complete for this segment')
    if not np.array_equal(np.asarray(arrays['source_times_s'], float), np.asarray(grid, float)):
        raise ValueError('03 arrays are not on the 01 delivery grid')
    computed = _data_root.data_dir(view) / 'viewer/computed' / clip
    out = computed / 'versions' / f'{job_id}-03-{method_id}'
    out.mkdir(parents=True, exist_ok=False)
    npz = out / 'hand-clean-30hz.npz'
    np.savez_compressed(npz, **arrays)
    rel = lambda q: _data_root.rel(q, view).as_posix()
    code = [Path(__file__).resolve(), Path(v1.__file__).resolve()] + list(code or [])
    bind = dict(clip=clip, methodId=method_id, outputHz=30, samplingIdentitySha256=delivery['samplingIdentitySha256'],
                deliverySha256=delivery['deliverySha256'])
    receipt = dict(schema=schema or SCHEMA, owner='03', status='complete', jobId=job_id, frame='recording_world', units='m',
                   worldId=(delivery.get('worldFrame') or {}).get('worldId'),
                   arraysUrl=rel(npz), arraysSha256=sha(npz), inputs=inputs,
                   code=[dict(path=rel(c) if _data_root.within(c, view) else str(c), sha256=sha(c)) for c in code],
                   parameters=parameters or PARAMS, flagBits=flag_bits or FLAG_BITS, contactEvidenceBits=CONTACT_BITS,
                   kindNames=list(KIND), report=report, rawObservationsModified=False, calibratedUncertainty=False, **bind)
    if report.get('handAperturePhaseNames'):
        receipt['handAperturePhaseNames'] = list(report['handAperturePhaseNames'])
    extra_bind = dict(bindings or {})
    receipt.update(extra_bind)
    receipt.update(receipt_fields or {})
    # Superseded 03 versions of this registered segment and method; removed once the pointer names the new one.
    stale, previous = prune_plan(computed, clip, method_id, out, computed / pointer_name)
    receipt['prunedVersions'] = [p.name for p in stale]
    receipt['keptPreviousVersion'] = previous.name if previous else None
    if sidecars:
        listed = []
        for name, data in sidecars.items():
            if not re.fullmatch(r'[a-z0-9][a-z0-9_.-]{0,63}\.(json|npz)', name) or name in ('hand-clean-30hz.json', 'hand-clean-30hz.npz'):
                raise ValueError('Invalid 03 sidecar name')
            path = out / name
            with path.open('xb') as f:
                f.write(data)
            listed.append(dict(name=name, url=rel(path), sha256=sha(path)))
        receipt['sidecars'] = listed
    receipt_path = out / 'hand-clean-30hz.json'
    with receipt_path.open('x', encoding='utf8') as f:
        json.dump(receipt, f, ensure_ascii=False, allow_nan=False, indent=1, default=str)
    pointer = dict(schema=index_schema or 'ego-03-hand-clean-index-v4', status='complete', owner='03', jobId=job_id,
                   handCleanUrl=rel(receipt_path), handCleanSha256=sha(receipt_path),
                   arraysUrl=receipt['arraysUrl'], arraysSha256=receipt['arraysSha256'], frame='recording_world',
                   worldId=(delivery.get('worldFrame') or {}).get('worldId'), units='m', **bind, **extra_bind)
    target = computed / pointer_name
    import sys
    scripts = str(Path(__file__).resolve().parents[4] / 'scripts')
    if scripts not in sys.path:
        sys.path.append(scripts)
    from workflow_delivery_freshness import replace_pointer   # check first; a failing pointer leaves the old one in place
    replace_pointer(target, pointer, delivery, clip=clip, root=view)
    prune_run(stale, computed, target)
    return pointer


def run(clip, job_id, *, publish=True):
    if not re.fullmatch(r'[a-z][a-z0-9_-]{0,47}', clip) or not re.fullmatch(r'[0-9a-f]{16}', job_id):
        raise ValueError('Invalid clip or job id')
    computed = _data_root.viewer_data().parent / 'viewer/computed' / clip
    index_path = computed / 'manifest-30hz.json'
    index = json.loads(index_path.read_text('utf8'))
    if (index.get('status'), index.get('outputHz'), index.get('clip')) != ('complete', 30, clip):
        raise ValueError('No complete 30 Hz 02/03 index for ' + clip)
    ref_path = _bound(index['handReferenceUrl'], index['handReferenceSha256'])
    cand_path = _bound(index['handSidecarUrl'], index['handSidecarSha256'])
    manifest = json.loads(_bound(index['handManifestUrl']).read_text('utf8'))
    ev_path = cand_path.with_name('sensor-evidence.npz'); ev_sha = sha(ev_path)
    if not any(re.split(r'[\\/]', b['path'])[-1] == 'sensor-evidence.npz' and b['sha256'] == ev_sha for b in manifest.get('source_bindings', [])):
        raise ValueError('sensor-evidence.npz is not bound by the 03 hand manifest')
    reference = json.loads(ref_path.read_text('utf8')); candidate = json.loads(cand_path.read_text('utf8'))
    identity = index['samplingIdentitySha256']
    for doc in (reference, candidate):
        if doc.get('clip') != clip or doc.get('samplingIdentitySha256') != identity or doc.get('outputHz') != 30:
            raise ValueError('03 inputs have a different clip or sampling identity')
    with np.load(ev_path, allow_pickle=False) as z:
        evidence = {k: z[k].copy() for k in z.files}
    arrays, report = clean_hand(reference, candidate, evidence)
    out = computed / 'versions' / f'{job_id}-30-hand-clean-v2'
    out.mkdir(parents=True, exist_ok=False)
    npz = out / 'hand-clean-30hz.npz'
    np.savez_compressed(npz, **arrays)
    rel = lambda q: _data_root.rel(q, VIEW).as_posix()
    code = [Path(__file__).resolve(), Path(v1.__file__).resolve()]
    receipt = dict(schema=SCHEMA, owner='03', methodId=METHOD_ID, status='complete', clip=clip, jobId=job_id,
                   outputHz=30, samplingIdentitySha256=identity, targetRevision=index.get('targetRevision', 'default'),
                   frame='reference', units='m', arraysUrl=rel(npz), arraysSha256=sha(npz),
                   inputs=[dict(role='handReference30Hz', url=index['handReferenceUrl'], sha256=index['handReferenceSha256']),
                           dict(role='handCandidate30Hz', url=index['handSidecarUrl'], sha256=index['handSidecarSha256']),
                           dict(role='sensorEvidence', url=rel(ev_path), sha256=ev_sha),
                           dict(role='index30Hz', url=rel(index_path), sha256=sha(index_path))],
                   code=[dict(path=rel(c) if _data_root.within(c, VIEW) else str(c), sha256=sha(c)) for c in code],
                   parameters=PARAMS, flagBits=FLAG_BITS, contactEvidenceBits=CONTACT_BITS, kindNames=list(KIND),
                   report=report, rawObservationsModified=False, calibratedUncertainty=False,
                   notOwnedHere=['wrist-to-object offset (04)', 'object pose (02)', 'support (08)'])
    receipt_path = out / 'hand-clean-30hz.json'
    with receipt_path.open('x', encoding='utf8') as f:
        json.dump(receipt, f, ensure_ascii=False, allow_nan=False, indent=1, default=str)
    pointer = dict(schema='ego-03-hand-clean-index-v1', status='complete', owner='03', methodId=METHOD_ID, clip=clip,
                   jobId=job_id, outputHz=30, samplingIdentitySha256=identity, targetRevision=receipt['targetRevision'],
                   handCleanUrl=rel(receipt_path), handCleanSha256=sha(receipt_path),
                   arraysUrl=receipt['arraysUrl'], arraysSha256=receipt['arraysSha256'],
                   handReferenceSha256=index['handReferenceSha256'])
    if publish:
        target = computed / POINTER; tmp = target.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(pointer, ensure_ascii=False, indent=1), encoding='utf8'); os.replace(tmp, target)
    return pointer, report


def load_hand_clean(clip, method=METHOD_ID):
    """Reader for 04: select a 03 method by id, verify hashes and sampling identity, return (arrays, receipt)."""
    if method not in POINTERS or not re.fullmatch(r'[a-z][a-z0-9_-]{0,47}', clip):
        raise ValueError('Unknown 03 method or clip')
    computed = _data_root.viewer_data().parent / 'viewer/computed' / clip
    pointer = json.loads((computed / POINTERS[method]).read_text('utf8'))
    if (pointer.get('status'), pointer.get('clip'), pointer.get('outputHz'), pointer.get('methodId')) != ('complete', clip, 30, method):
        raise ValueError('No complete 03 result of ' + method + ' for ' + clip)
    receipt = json.loads(_bound(pointer['handCleanUrl'], pointer['handCleanSha256']).read_text('utf8'))
    index = json.loads((computed / 'manifest-30hz.json').read_text('utf8'))
    if receipt['samplingIdentitySha256'] != index['samplingIdentitySha256'] or pointer['handReferenceSha256'] != index['handReferenceSha256']:
        raise ValueError('03 clean hand was computed from a different 30 Hz source; rerun 03')
    with np.load(_bound(pointer['arraysUrl'], pointer['arraysSha256']), allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in z.files}
    return arrays, receipt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clip', required=True, action='append'); ap.add_argument('--job-id', required=True)
    ap.add_argument('--no-publish', action='store_true')
    a = ap.parse_args()
    for clip in a.clip:
        try:
            pointer, r = run(clip, a.job_id, publish=not a.no_publish)
            print(json.dumps(dict(clip=clip, ok=True, handClean=pointer['handCleanUrl'], frames=r['frames'],
                                  handValidFrames=r['handValidFrames'], wristKinds=r['wristKinds'],
                                  wristConfidenceMedian=round(r['wristConfidenceMedian'], 3),
                                  trusted=r['tactile']['trustedActiveFrames']), ensure_ascii=False))
        except Exception as e:
            print(json.dumps(dict(clip=clip, ok=False, error=str(e)), ensure_ascii=False))


if __name__ == '__main__':
    main()
