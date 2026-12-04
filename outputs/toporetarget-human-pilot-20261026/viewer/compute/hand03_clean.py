"""03 hand node, method ``human_emf_clean_v1``: clean hand, contact intervals and per-frame quality.

Node contract (03 -> 04), see HAND03_INTERFACE.md:
  inputs  : the selected 03 30 Hz hand outputs of one clip (emf-hand-reference-30hz.json,
            emf-hand-candidate-30hz.json, sensor-evidence.npz), read only;
  outputs : versions/<job>-30-hand-clean/hand-clean-30hz.npz + hand-clean-30hz.json and the
            clip pointer manifest-03-hand-clean-30hz.json. Existing 03 results are never rewritten.

Three error types are repaired here and nowhere else:
  1. wrist label error: AprilTag wrist spikes are removed, short occlusion gaps filled between good
     anchors, and every frame gets a wrist uncertainty (the wrist-to-object offset stays with 04);
  2. tactile noise: per-finger baseline, hysteresis, minimum duration and multi-finger consistency
     decide which tactile activity is a trusted contact;
  3. EMF interference on finger joints: temporal spikes, joint-limit and bone-length violations are
     detected per finger and refilled from good neighbouring frames with constant bone lengths.
Raw observations are kept unchanged; every changed value is flagged.
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

METHOD_ID = 'human_emf_clean_v1'
SCHEMA = 'ego-03-hand-clean-30hz-v1'
FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')
CHAINS = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8, 9), (0, 10, 11, 12, 13, 14), (0, 15, 16, 17, 18, 19), (0, 20, 21, 22, 23, 24))

PARAMS = dict(
    # EMF finger joints
    hampelHalfWindowFrames=4, hampelSigma=3.5, jointSpikeFloorDeg=10., tipSpikeFloorM=.008,
    jointSpeedLimitDegPerS=900., boneLengthTolerance=.08,
    jointLimitDeg=dict(thumb=(70., 85., 100.), finger=(100., 115., 100.)),
    fingerRepairMaxGapS=.50, fingerEdgeHoldMaxS=.50,
    # wrist (AprilTag label)
    wristHampelHalfWindowAnchors=4, wristSpikeFloorM=.015, wristSpikeFloorDeg=10.,
    wristFillMaxGapS=.50, wristPrimarySource='original_cam0_decoded', wristBiasMinSamples=5,
    wristBiasBracketMaxS=.13,
    wristSigmaBySource={'original_cam0_decoded': (.004, 1.5), 'cam1_decoded': (.006, 2.5),
                        'pixel_tracked_tag_plane': (.010, 4.0)},
    wristSigmaDefault=(.012, 5.0), wristCornerRmsReferencePx=.8,
    wristFillSigmaRate=(.08, 40.),          # m/s, deg/s growth away from the nearest good anchor
    wristMountSystematicSigma=(.015, 5.0),  # uncalibrated tag-to-wrist prior; actual offset is 04's
    # tactile
    tactileQuietQuantile=.30, tactileEnterCounts=8., tactileLeaveCounts=4., tactileEnterNoiseK=6.,
    tactileLeaveNoiseK=3., tactileMinDurationS=.10, tactileGapCloseS=.10,
    tactileStrongCounts=40., tactileOverlapFraction=.5, graspMinDurationS=.20,
)

FLAG_BITS = dict(joint_spike=1, joint_limit=2, bone_length=4, emf_sensor_invalid=8, finger_repaired=16,
                 finger_held=32, finger_unrepaired=64, wrist_spike=128, wrist_filled=256, wrist_missing=512,
                 local_missing=1024, wrist_label_switch=2048)


# ----------------------------------------------------------------------------- helpers
def _runs(mask):
    mask = np.asarray(mask, bool)
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return list(zip(edges[::2], edges[1::2] - 1))


def _hampel(x, valid, half, k, floor):
    """Robust temporal outliers of a 1-D series (NaN/invalid ignored). Vectorised (2026-12-01): each sample against
    the median / MAD of its valid neighbours within +-half (itself excluded), at least 3 of them; same result as the
    former per-sample loop."""
    x = np.asarray(x, float); valid = np.asarray(valid, bool)
    n = len(x)
    out = np.zeros(n, bool)
    if n == 0 or not valid.any():
        return out
    w = 2 * half + 1
    pad = np.full(n + 2 * half, np.nan)
    pad[half:half + n] = np.where(valid, x, np.nan)
    win = np.lib.stride_tricks.sliding_window_view(pad, w).copy()      # (n, w), centre at column half
    win[:, half] = np.nan
    cnt = np.isfinite(win).sum(1)
    use = valid & (cnt >= 3)
    if not use.any():
        return out
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        med = np.nanmedian(win[use], axis=1)
        mad = 1.4826 * np.nanmedian(np.abs(win[use] - med[:, None]), axis=1)
    out[use] = np.abs(x[use] - med) > np.maximum(k * mad, floor)
    return out


def _slerp_dir(a, b, u):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    c = float(np.clip(a @ b, -1., 1.)); th = np.arccos(c)
    if th < 1e-6:
        v = (1 - u) * a + u * b
    else:
        v = (np.sin((1 - u) * th) * a + np.sin(u * th) * b) / np.sin(th)
    return v / np.linalg.norm(v)


def bend_angles(local):
    """Unsigned bend at the three distal joints of each finger, degrees, shape (N, 5, 3)."""
    out = np.full((len(local), 5, 3), np.nan)
    for f, c in enumerate(CHAINS):
        segs = [local[:, c[i + 1]] - local[:, c[i]] for i in range(len(c) - 1)][-4:]
        for k in range(3):
            u, w = segs[k], segs[k + 1]
            cos = (u * w).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1))
            out[:, f, k] = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    return out


def bone_lengths(local):
    return [np.stack([np.linalg.norm(local[:, c[i + 1]] - local[:, c[i]], axis=1) for i in range(len(c) - 1)], 1)
            for c in CHAINS]


# ----------------------------------------------------------------------------- 3. EMF fingers
def clean_fingers(t, local, local_valid, sensor_valid, p=PARAMS):
    """Detect bad finger frames and refill them with constant bone lengths."""
    n = len(t)
    local = np.asarray(local, float).copy()
    raw = local.copy()
    flags = np.zeros((n, 5), np.int64)
    angles = bend_angles(local)
    lengths = bone_lengths(local)
    dt = np.diff(t)
    status = np.full((n, 5), 'observed', dtype='<U12')
    status[~local_valid] = 'missing'
    bad = np.zeros((n, 5), bool)
    ref_len = []
    for f, c in enumerate(CHAINS):
        ok = local_valid & sensor_valid[:, f]
        flags[~sensor_valid[:, f], f] |= FLAG_BITS['emf_sensor_invalid']
        L = lengths[f]
        med = np.median(L[local_valid], axis=0) if local_valid.any() else np.ones(L.shape[1])
        ref_len.append(med)
        bl = (np.abs(L / med - 1) > p['boneLengthTolerance']).any(1) & local_valid
        flags[bl, f] |= FLAG_BITS['bone_length']
        limits = p['jointLimitDeg']['thumb' if f == 0 else 'finger']
        lim = (angles[:, f] > np.asarray(limits)[None]).any(1) & local_valid
        flags[lim, f] |= FLAG_BITS['joint_limit']
        spike = np.zeros(n, bool)
        for k in range(3):
            a = angles[:, f, k]
            spike |= _hampel(a, ok, p['hampelHalfWindowFrames'], p['hampelSigma'], p['jointSpikeFloorDeg'])
            speed = np.abs(np.diff(a)) / dt
            fast = (speed > p['jointSpeedLimitDegPerS']) & ok[:-1] & ok[1:]
            # a jump followed by a jump back marks the middle sample(s) only
            for i in np.flatnonzero(fast):
                back = np.flatnonzero(fast[i + 1:i + 4])
                if len(back):
                    spike[i + 1:i + 2 + back[0]] = True
        tip = local[:, c[-1]]
        for axis in range(3):
            spike |= _hampel(tip[:, axis], ok, p['hampelHalfWindowFrames'], p['hampelSigma'], p['tipSpikeFloorM'])
        flags[spike, f] |= FLAG_BITS['joint_spike']
        bad[:, f] = local_valid & (~sensor_valid[:, f] | spike | lim | bl)
    # repair per finger
    for f, c in enumerate(CHAINS):
        good = np.flatnonzero(local_valid & ~bad[:, f])
        target = bad[:, f] | ~local_valid
        for a, b in _runs(target):
            lo = good[good < a]; hi = good[good > b]
            frames = np.arange(a, b + 1)
            if len(lo) and len(hi) and t[hi[0]] - t[lo[-1]] <= p['fingerRepairMaxGapS'] + 1e-9:
                i0, i1 = lo[-1], hi[0]
                u = (t[frames] - t[i0]) / (t[i1] - t[i0])
                local[frames, 0] = 0.          # wrist origin of the local frame
                for j, uu in zip(frames, u):
                    pts = [np.zeros(3)]
                    for s in range(len(c) - 1):
                        d = _slerp_dir(local[i0, c[s + 1]] - local[i0, c[s]], local[i1, c[s + 1]] - local[i1, c[s]], uu)
                        pts.append(pts[-1] + ref_len[f][s] * d)
                    local[j, list(c[1:])] = np.asarray(pts[1:]) + local[j, 0] - pts[0]
                status[frames, f] = 'repaired'
                flags[frames, f] |= FLAG_BITS['finger_repaired']
            else:
                src = lo[-1] if len(lo) and (not len(hi) or a - lo[-1] <= hi[0] - b) else (hi[0] if len(hi) else None)
                if src is not None and abs(t[frames] - t[src]).max() <= p['fingerEdgeHoldMaxS'] + 1e-9:
                    local[frames, 0] = 0.
                    local[np.ix_(frames, c[1:])] = local[src, list(c[1:])]
                    status[frames, f] = 'held'
                    flags[frames, f] |= FLAG_BITS['finger_held']
                else:
                    keep = frames[local_valid[frames]]
                    status[keep, f] = 'unrepaired'
                    flags[keep, f] |= FLAG_BITS['finger_unrepaired']
        flags[~local_valid & (status[:, f] == 'missing'), f] |= FLAG_BITS['local_missing']
    weight = dict(observed=1., repaired=.7, held=.4, unrepaired=.1, missing=0.)
    finger_quality = np.vectorize(weight.get)(status).astype(float)
    report = dict(badFingerFrames={FINGERS[f]: int(bad[:, f].sum()) for f in range(5)},
                  repairedFingerFrames={FINGERS[f]: int((status[:, f] == 'repaired').sum()) for f in range(5)},
                  heldFingerFrames={FINGERS[f]: int((status[:, f] == 'held').sum()) for f in range(5)},
                  unrepairedFingerFrames={FINGERS[f]: int((status[:, f] == 'unrepaired').sum()) for f in range(5)},
                  spikeFrames={FINGERS[f]: int((flags[:, f] & FLAG_BITS['joint_spike'] > 0).sum()) for f in range(5)},
                  jointLimitFrames={FINGERS[f]: int((flags[:, f] & FLAG_BITS['joint_limit'] > 0).sum()) for f in range(5)},
                  boneLengthFrames={FINGERS[f]: int((flags[:, f] & FLAG_BITS['bone_length'] > 0).sum()) for f in range(5)},
                  sensorInvalidFrames={FINGERS[f]: int((~sensor_valid[:, f] & local_valid).sum()) for f in range(5)},
                  maxRepairDisplacementM=float(np.nanmax(np.linalg.norm(local - raw, axis=2), initial=0.)),
                  referenceBoneLengthsM={FINGERS[f]: ref_len[f].tolist() for f in range(5)})
    return local, status, flags, finger_quality, report


# ----------------------------------------------------------------------------- 1. wrist label
def _rot_dev(R, i, idx):
    mean = Rotation.from_matrix(R[idx]).mean()
    return (mean.inv() * Rotation.from_matrix(R[i])).magnitude(), (mean.inv() * Rotation.from_matrix(R[idx])).magnitude()


def estimate_source_bias(ta, pos, rot, valid, source, p=PARAMS):
    """Constant per-source tag offset, in the wrist frame, relative to the primary (cam0) decoding.

    Each secondary-source anchor bracketed by primary anchors within wristBiasBracketMaxS gives one
    residual; the robust median is applied only when it is clearly above its own spread.
    """
    primary = np.flatnonzero(valid & (source == p['wristPrimarySource']))
    biases = {}
    for s in sorted(set(source[valid]) - {p['wristPrimarySource']}):
        res, rv = [], []
        for i in np.flatnonzero(valid & (source == s)):
            lo = primary[primary < i]; hi = primary[primary > i]
            if not len(lo) or not len(hi) or ta[hi[0]] - ta[lo[-1]] > p['wristBiasBracketMaxS']:
                continue
            u = (ta[i] - ta[lo[-1]]) / (ta[hi[0]] - ta[lo[-1]])
            p0 = (1 - u) * pos[lo[-1]] + u * pos[hi[0]]
            r0 = Slerp([0., 1.], Rotation.from_matrix(rot[[lo[-1], hi[0]]]))(u)
            res.append(r0.inv().apply(pos[i] - p0)); rv.append((r0.inv() * Rotation.from_matrix(rot[i])).as_rotvec())
        row = dict(source=s, samples=len(res), applied=False)
        if len(res) >= p['wristBiasMinSamples']:
            res, rv = np.asarray(res), np.asarray(rv)
            b, br = np.median(res, 0), np.median(rv, 0)
            spread = 1.4826 * np.median(np.abs(res - b), 0) / np.sqrt(len(res))
            row.update(offsetWristFrameM=b.tolist(), offsetNormM=float(np.linalg.norm(b)),
                       rotationOffsetDeg=float(np.degrees(np.linalg.norm(br))), offsetStandardErrorM=spread.tolist(),
                       applied=bool(np.linalg.norm(b) > 2 * np.linalg.norm(spread)))
            if row['applied']:
                biases[s] = (b, Rotation.from_rotvec(br))
        biases.setdefault('_report', []).append(row)
    return biases


def clean_wrist_anchors(ta, pos, rot, valid, source, corner_rms, p=PARAMS):
    """Source-bias correction, spike removal, gap filling and uncertainty for the AprilTag wrist."""
    n = len(ta)
    pos = np.asarray(pos, float).copy(); rot = np.asarray(rot, float).copy()
    biases = estimate_source_bias(ta, pos, rot, valid, source, p)
    for s, value in biases.items():
        if s == '_report':
            continue
        b, rb = value
        for i in np.flatnonzero(valid & (source == s)):
            r0 = Rotation.from_matrix(rot[i]) * rb.inv()
            pos[i] = pos[i] - r0.apply(b); rot[i] = r0.as_matrix()
    spike = np.zeros(n, bool)
    vi = np.flatnonzero(valid)
    h = p['wristHampelHalfWindowAnchors']
    for k, i in enumerate(vi):
        idx = [j for j in vi[max(0, k - h):k + h + 1] if j != i and abs(ta[j] - ta[i]) <= .35]
        if len(idx) < 3:
            continue
        med = np.median(pos[idx], 0)
        dev = np.linalg.norm(pos[idx] - med, axis=1)
        mad = 1.4826 * np.median(dev)
        if np.linalg.norm(pos[i] - med) > max(p['hampelSigma'] * mad, p['wristSpikeFloorM']):
            spike[i] = True
        di, dn = _rot_dev(rot, i, idx)
        if np.degrees(di) > max(p['hampelSigma'] * 1.4826 * np.degrees(np.median(dn)), p['wristSpikeFloorDeg']):
            spike[i] = True
    good = valid & ~spike
    base = np.array([p['wristSigmaBySource'].get(s, p['wristSigmaDefault']) for s in source], float)
    scale = np.maximum(1., np.nan_to_num(corner_rms, nan=p['wristCornerRmsReferencePx']) / p['wristCornerRmsReferencePx'])
    sig = base * scale[:, None]
    state = np.where(good, 'observed', np.where(spike, 'spike', 'missing')).astype('<U10')
    out_p = np.where(good[:, None], pos, np.nan); out_r = np.where(good[:, None, None], rot, np.nan)
    out_s = np.where(good[:, None], sig, np.nan)
    gi = np.flatnonzero(good)
    for a, b in _runs(~good):
        lo = gi[gi < a]; hi = gi[gi > b]
        if not len(lo) or not len(hi) or ta[hi[0]] - ta[lo[-1]] > p['wristFillMaxGapS'] + 1e-9:
            continue
        i0, i1 = lo[-1], hi[0]
        u = (ta[a:b + 1] - ta[i0]) / (ta[i1] - ta[i0])
        out_p[a:b + 1] = (1 - u)[:, None] * pos[i0] + u[:, None] * pos[i1]
        out_r[a:b + 1] = Slerp([0., 1.], Rotation.from_matrix(rot[[i0, i1]]))(u).as_matrix()
        near = np.minimum(ta[a:b + 1] - ta[i0], ta[i1] - ta[a:b + 1])
        out_s[a:b + 1] = np.maximum(sig[i0], sig[i1])[None] + near[:, None] * np.asarray(p['wristFillSigmaRate'])[None]
        state[a:b + 1] = 'filled'
    # label-source switches between consecutive good anchors: report the step relative to a constant-velocity prediction
    switches = []
    for k in range(1, len(gi) - 1):
        i, j = gi[k], gi[k + 1]
        if source[i] != source[j] and j - i == 1:
            prev = gi[k - 1]
            pred = pos[i] + (pos[i] - pos[prev]) * (ta[j] - ta[i]) / max(ta[i] - ta[prev], 1e-6)
            switches.append(dict(index=int(j), timeS=float(ta[j]), fromSource=str(source[i]), toSource=str(source[j]),
                                 stepResidualM=float(np.linalg.norm(pos[j] - pred))))
    return out_p, out_r, out_s, state, spike, switches, biases.get('_report', [])


# ----------------------------------------------------------------------------- 2. tactile
def clean_tactile(t, counts, count_valid, p=PARAMS):
    """Trusted per-finger contact from tactile counts on the 30 Hz grid."""
    n = len(t)
    dt = float(np.median(np.diff(t)))
    raw_active = np.zeros((n, 5), bool); active = np.zeros((n, 5), bool)
    score = np.zeros((n, 5)); fingers = []
    for f in range(5):
        x = np.where(count_valid, counts[:, f], np.nan)
        finite = np.isfinite(x)
        if finite.sum() < 3:
            fingers.append(dict(finger=FINGERS[f], baselineCounts=None)); continue
        quiet = x[finite][x[finite] <= np.quantile(x[finite], p['tactileQuietQuantile'])]
        base = float(np.median(quiet)); noise = float(max(1., 1.4826 * np.median(np.abs(quiet - base))))
        enter = max(p['tactileEnterCounts'], p['tactileEnterNoiseK'] * noise)
        leave = max(p['tactileLeaveCounts'], p['tactileLeaveNoiseK'] * noise)
        s = x - base
        score[:, f] = np.nan_to_num(s / enter, nan=0.)
        on = False
        for i in range(n):
            if not finite[i]:
                continue
            on = s[i] >= enter if not on else s[i] >= leave
            raw_active[i, f] = on
        col = raw_active[:, f].copy()
        for a, b in _runs(~col):
            if a > 0 and b < n - 1 and (b - a + 1) * dt <= p['tactileGapCloseS'] + 1e-9:
                col[a:b + 1] = True
        for a, b in _runs(col):
            if (b - a + 1) * dt < p['tactileMinDurationS'] - 1e-9:
                col[a:b + 1] = False
        active[:, f] = col
        fingers.append(dict(finger=FINGERS[f], baselineCounts=base, noiseCounts=noise, enterCounts=enter, leaveCounts=leave))
    intervals = []
    for f in range(5):
        for a, b in _runs(active[:, f]):
            others = np.delete(active[a:b + 1], f, axis=1).any(1)
            overlap = float(others.mean())
            peak = float(np.nanmax(counts[a:b + 1, f] - (fingers[f]['baselineCounts'] or 0.)))
            trusted = peak >= p['tactileStrongCounts'] or overlap >= p['tactileOverlapFraction']
            reason = ('strong' if peak >= p['tactileStrongCounts'] else '') + ('+' if peak >= p['tactileStrongCounts'] and overlap >= p['tactileOverlapFraction'] else '') + ('multi_finger' if overlap >= p['tactileOverlapFraction'] else '')
            conf = float(np.clip(.5 * min(1., peak / (2 * p['tactileStrongCounts'])) + .3 * overlap +
                                 .2 * min(1., (t[b] - t[a] + dt) / .5), 0., 1.))
            intervals.append(dict(finger=FINGERS[f], startS=float(t[a]), endS=float(t[b]), startIndex=int(a), endIndex=int(b),
                                  peakCountsAboveBaseline=peak, otherFingerOverlap=overlap, trusted=bool(trusted),
                                  confidence=conf if trusted else min(conf, .3), reason=reason or 'isolated_weak'))
    trusted = np.zeros((n, 5), bool)
    for iv in intervals:
        if iv['trusted']:
            trusted[iv['startIndex']:iv['endIndex'] + 1, FINGERS.index(iv['finger'])] = True
    grasp = trusted[:, 0] & trusted[:, 1:].any(1)
    for a, b in _runs(grasp):
        if t[b] - t[a] + dt < p['graspMinDurationS'] - 1e-9:
            grasp[a:b + 1] = False
    grasps = [dict(startS=float(t[a]), endS=float(t[b]), startIndex=int(a), endIndex=int(b),
                   fingers=[FINGERS[f] for f in range(5) if trusted[a:b + 1, f].mean() >= .5]) for a, b in _runs(grasp)]
    return dict(raw_active=raw_active, active=trusted, score=score, grasp=grasp, intervals=intervals, grasps=grasps, fingers=fingers)


# ----------------------------------------------------------------------------- assembly
def clean_hand(reference, candidate, evidence, p=PARAMS):
    """Pure function: three 03 inputs in, cleaned arrays + report out."""
    frames, cframes, anchors = reference['frames'], candidate['frames'], reference['sourceAnchors']
    n = len(frames)
    if len(cframes) != n or any(abs(a['time_s'] - b['time_s']) > 1e-7 for a, b in zip(frames, cframes)):
        raise ValueError('03 reference and candidate are not on the same 30 Hz grid')
    t = np.array([f['time_s'] for f in frames], float)
    ta = np.array([a['time_s'] for a in anchors], float)
    if len(evidence['times']) != len(ta) or np.abs(np.asarray(evidence['times']) - ta).max() > 1e-6:
        raise ValueError('03 sensor evidence is not on the source exposures of the reference')
    # local hand on the grid
    local_valid = np.array([bool(f.get('local_valid')) and f.get('derived_xyz_local_m') is not None for f in cframes])
    local = np.array([f['derived_xyz_local_m'] if v else np.full((25, 3), np.nan) for f, v in zip(cframes, local_valid)], float)
    nearest = np.clip(np.searchsorted(ta, t), 0, len(ta) - 1)
    left = np.clip(nearest - 1, 0, len(ta) - 1)
    nearest = np.where(np.abs(ta[left] - t) < np.abs(ta[nearest] - t), left, nearest)
    sensor_valid = np.asarray(evidence['emf_valid'], bool)[nearest]
    local_clean, fstatus, fflags, fquality, freport = clean_fingers(t, local, local_valid, sensor_valid, p)
    # wrist at anchors, then the reference's own 30 Hz bracketing
    av = np.array([bool(a['valid']) for a in anchors])
    apos = np.array([a['wrist_translation_reference_m'] if v else [np.nan] * 3 for a, v in zip(anchors, av)], float)
    arot = np.array([a['wrist_rotation_reference_from_wrist'] if v else np.eye(3) for a, v in zip(anchors, av)], float)
    source = np.asarray(evidence['tag_source']).astype(str)
    wp, wr, ws, wstate, wspike, switches, bias_report = clean_wrist_anchors(ta, apos, arot, av, source, np.asarray(evidence['tag_corner_rms_px'], float), p)
    wok = np.isfinite(wp).all(1)
    gp = np.full((n, 3), np.nan); gr = np.full((n, 3, 3), np.nan); gs = np.full((n, 2), np.nan)
    gstate = np.full(n, 'missing', dtype='<U10'); wflags = np.zeros(n, np.int64)
    for i, f in enumerate(frames):
        l, r, al = int(f['source_left_index']), int(f['source_right_index']), float(f['interpolation_alpha'])
        if not (wok[l] and wok[r]) or (l != r and ta[r] - ta[l] > p['wristFillMaxGapS'] + 1e-9):
            wflags[i] |= FLAG_BITS['wrist_missing']; continue
        gp[i] = (1 - al) * wp[l] + al * wp[r]
        gr[i] = Slerp([0., 1.], Rotation.from_matrix(wr[[l, r]]))([al]).as_matrix()[0] if l != r else wr[l]
        gs[i] = np.maximum(ws[l], ws[r])
        states = {wstate[l], wstate[r]}
        gstate[i] = 'observed' if states == {'observed'} else 'filled'
        if gstate[i] == 'filled':
            wflags[i] |= FLAG_BITS['wrist_filled']
        if wspike[l] or wspike[r]:
            wflags[i] |= FLAG_BITS['wrist_spike']
    for sw in switches:
        wflags[np.abs(t - sw['timeS']) <= 1 / 60 + 1e-9] |= FLAG_BITS['wrist_label_switch']
    wq = np.where(gstate == 'observed', 1., np.where(gstate == 'filled', .6, 0.))
    wvalid = gstate != 'missing'
    # tactile on the grid (nearest exposure)
    counts = np.asarray(evidence['finger_delta_counts'], float)[nearest]
    cvalid = np.isfinite(counts).all(1) & (np.abs(ta[nearest] - t) <= 1 / 30 + 1e-6)
    tact = clean_tactile(t, counts, cvalid, p)
    # assemble
    local_ok = np.isin(fstatus, ('observed', 'repaired', 'held')).all(1) & np.isfinite(local_clean).all((1, 2))
    hand_valid = local_ok & wvalid
    joints = np.full((n, 25, 3), np.nan)
    joints[hand_valid] = np.einsum('nij,nkj->nki', gr[hand_valid], local_clean[hand_valid]) + gp[hand_valid][:, None]
    flags = wflags | np.bitwise_or.reduce(fflags, axis=1)
    hand_q = np.where(local_ok, fquality.min(1), 0.)
    quality = hand_q * wq
    bad = (flags & (FLAG_BITS['joint_spike'] | FLAG_BITS['joint_limit'] | FLAG_BITS['bone_length'] |
                    FLAG_BITS['emf_sensor_invalid'] | FLAG_BITS['wrist_spike'])) > 0
    arrays = dict(
        source_times_s=t, source_joints_reference_m=joints, source_hand_valid=hand_valid,
        selected_hand_xyz_local_m=local_clean, selected_hand_local_point_valid=np.repeat(local_ok[:, None], 25, 1),
        source_wrist_position_reference_m=gp, source_wrist_rotation_reference=gr, source_wrist_valid=wvalid,
        raw_hand_xyz_local_m=local, raw_local_valid=local_valid,
        wrist_state=gstate, wrist_sigma_position_m=gs[:, 0], wrist_sigma_rotation_deg=gs[:, 1],
        finger_state=fstatus, finger_flags=fflags, finger_quality=fquality,
        frame_flags=flags, bad_frame=bad, hand_quality=hand_q, wrist_quality=wq, frame_quality=quality,
        contact_active=tact['active'], contact_raw_active=tact['raw_active'], contact_score=tact['score'],
        grasp_active=tact['grasp'], tactile_valid=cvalid, finger_names=np.array(FINGERS),
        finger_joint_chains=np.array([json.dumps(list(c)) for c in CHAINS]),
        source_exposure_index=nearest)
    report = dict(frames=n, handValidFrames=int(hand_valid.sum()), localValidFrames=int(local_valid.sum()), localUsableFrames=int(local_ok.sum()),
                  wristObservedFrames=int((gstate == 'observed').sum()), wristFilledFrames=int((gstate == 'filled').sum()),
                  wristMissingFrames=int((gstate == 'missing').sum()), wristSpikeAnchors=int(wspike.sum()), wristSourceBias=bias_report,
                  wristLabelSwitches=switches, badFrames=int(bad.sum()), fingers=freport,
                  tactile=dict(fingers=tact['fingers'], intervals=tact['intervals'], grasps=tact['grasps'],
                               rawActiveFrames={FINGERS[f]: int(tact['raw_active'][:, f].sum()) for f in range(5)},
                               trustedActiveFrames={FINGERS[f]: int(tact['active'][:, f].sum()) for f in range(5)}),
                  wristMountSystematicSigma=dict(positionM=p['wristMountSystematicSigma'][0], rotationDeg=p['wristMountSystematicSigma'][1],
                                                 calibrated=False, note='tag-to-wrist mount prior; wrist-to-object offset is estimated by 04'))
    return arrays, report


# ----------------------------------------------------------------------------- node runner
ROOT = Path(__file__).resolve().parents[4]
VIEW = ROOT / 'outputs/toporetarget-human-pilot-20261026'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _bound(url, digest=None):
    path = (_data_root.join(VIEW, url)).resolve(strict=True)
    if not path.is_relative_to((_data_root.viewer_data().parent / 'viewer/computed').resolve()):
        raise ValueError('03 input outside viewer/computed: ' + url)
    if digest is not None and sha(path) != digest:
        raise ValueError('03 input changed since its index was written: ' + url)
    return path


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
    hand_manifest = _bound(index['handManifestUrl'])
    ev_path = cand_path.with_name('sensor-evidence.npz')
    manifest = json.loads(hand_manifest.read_text('utf8'))
    ev_sha = sha(ev_path)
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
    out = computed / 'versions' / f'{job_id}-30-hand-clean'
    out.mkdir(parents=True, exist_ok=False)
    npz = out / 'hand-clean-30hz.npz'
    np.savez_compressed(npz, **arrays)
    code = Path(__file__).resolve()
    inputs = [dict(role='handReference30Hz', url=index['handReferenceUrl'], sha256=index['handReferenceSha256']),
              dict(role='handCandidate30Hz', url=index['handSidecarUrl'], sha256=index['handSidecarSha256']),
              dict(role='sensorEvidence', url=_data_root.rel(ev_path, VIEW).as_posix(), sha256=ev_sha),
              dict(role='index30Hz', url=_data_root.rel(index_path, VIEW).as_posix(), sha256=sha(index_path))]
    rel = lambda p_: _data_root.rel(p_, VIEW).as_posix()
    receipt = dict(schema=SCHEMA, owner='03', methodId=METHOD_ID, status='complete', clip=clip, jobId=job_id,
                   outputHz=30, samplingIdentitySha256=identity, targetRevision=index.get('targetRevision', 'default'),
                   frame='reference', units='m', arraysUrl=rel(npz), arraysSha256=sha(npz), inputs=inputs,
                   code=dict(path=rel(code) if _data_root.within(code, VIEW) else str(code), sha256=sha(code)),
                   parameters=PARAMS, flagBits=FLAG_BITS, report=report,
                   rawObservationsModified=False, calibratedUncertainty=False,
                   notOwnedHere=['wrist-to-object offset (04)', 'object pose (02)', 'support (08)'])
    receipt_path = out / 'hand-clean-30hz.json'
    with receipt_path.open('x', encoding='utf8') as f:
        json.dump(receipt, f, ensure_ascii=False, allow_nan=False, indent=1)
    pointer = dict(schema='ego-03-hand-clean-index-v1', status='complete', owner='03', methodId=METHOD_ID, clip=clip,
                   jobId=job_id, outputHz=30, samplingIdentitySha256=identity, targetRevision=receipt['targetRevision'],
                   handCleanUrl=rel(receipt_path), handCleanSha256=sha(receipt_path),
                   arraysUrl=receipt['arraysUrl'], arraysSha256=receipt['arraysSha256'],
                   handReferenceSha256=index['handReferenceSha256'])
    if publish:
        target = computed / 'manifest-03-hand-clean-30hz.json'
        tmp = target.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(pointer, ensure_ascii=False, indent=1), encoding='utf8')
        os.replace(tmp, target)
    return pointer, report


def load_hand_clean(clip):
    """Reader for downstream nodes (04): verify the 03 pointer and return (arrays, receipt)."""
    if not re.fullmatch(r'[a-z][a-z0-9_-]{0,47}', clip):
        raise ValueError('Invalid clip')
    computed = _data_root.viewer_data().parent / 'viewer/computed' / clip
    pointer = json.loads((computed / 'manifest-03-hand-clean-30hz.json').read_text('utf8'))
    if (pointer.get('schema'), pointer.get('status'), pointer.get('clip'), pointer.get('outputHz')) != (
            'ego-03-hand-clean-index-v1', 'complete', clip, 30):
        raise ValueError('No complete 03 clean-hand result for ' + clip)
    receipt = json.loads(_bound(pointer['handCleanUrl'], pointer['handCleanSha256']).read_text('utf8'))
    index = json.loads((computed / 'manifest-30hz.json').read_text('utf8'))
    if receipt['samplingIdentitySha256'] != index['samplingIdentitySha256'] or pointer['handReferenceSha256'] != index['handReferenceSha256']:
        raise ValueError('03 clean hand was computed from a different 30 Hz source; rerun 03')
    with np.load(_bound(pointer['arraysUrl'], pointer['arraysSha256']), allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in z.files}
    return arrays, receipt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clip', required=True, action='append')
    ap.add_argument('--job-id', required=True)
    ap.add_argument('--no-publish', action='store_true')
    a = ap.parse_args()
    for clip in a.clip:
        try:
            pointer, report = run(clip, a.job_id, publish=not a.no_publish)
            print(json.dumps(dict(clip=clip, ok=True, handClean=pointer['handCleanUrl'],
                                  summary={k: report[k] for k in ('frames', 'handValidFrames', 'badFrames', 'wristFilledFrames',
                                                                  'wristMissingFrames', 'wristSpikeAnchors')},
                                  trusted=report['tactile']['trustedActiveFrames']), ensure_ascii=False))
        except Exception as e:
            print(json.dumps(dict(clip=clip, ok=False, error=str(e)), ensure_ascii=False))


if __name__ == '__main__':
    main()
