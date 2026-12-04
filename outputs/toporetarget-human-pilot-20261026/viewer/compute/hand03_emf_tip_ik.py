"""03 hand node, testing method ``human_emf_tip_ik``: EMF fingertips from position + quaternion + the vendor
sensor-to-tip offset, solved with a joint-limited IK in the clean_v3 joint-angle model.

Replaces the EMF/FABRIK layer (fingers pulled to the raw sensor origins, orientation unused) for the fingers only;
the wrist, the tactile contact and every clean_v2 field come from the same clean_v2 run, and the clean_v3 fields
(joint angles, limits, flags) are recomputed on the IK hand. clean_v2 and clean_v3 are unchanged.

Per frame t:
  1. EMF sensor f: position p_f, rotation R_f (quaternion wxyz); corrected tip e_f = p_f + R_f o_f, o_f the
     vendor calibration's input_tip_offset_local (QNBot hand_system.yaml, record the recording reused). This
     convention was chosen from the data: it halves the rigid-fit residual between the EMF tips and the recorded
     SDK tips against the raw origins (normal-4 10.1 -> 5.0 mm, normal-6 9.5 -> 5.8, normal-7 9.7 -> 7.5) and
     beats R^T o, -R o and the hand-scaled variants.
  2. EMF mount (emf <- wrist) per frame: Kabsch of the SDK tips onto the corrected tips, bounded (35 deg / 80 mm)
     around the recording prior (chordal-mean rotation, median translation), as the EMF/FABRIK layer does.
  3. Targets in the wrist frame: tip r^T (e_f - t); distal-bone direction r^T R_f a_f, a_f the sensor axis that
     best matches the SDK distal bone over the recording (chosen per finger, reported).
  4. IK: the 30 clean_v3 angles (DOF_NAMES) inside the clean_v3 limits (DIP / thumb IP relaxed in contact, 0.2 s
     ramp), minimising tip error, direction error, the change from the previous frame and the distance to the
     SDK angles (weak), with the palm bones of the SDK frame and the recording's median SDK bone lengths.
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import hashlib
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import hand03_clean_v3 as v3
import hand03_clean_v2 as v2
from hand03_clean import CHAINS, FINGERS

METHOD_ID = 'human_emf_tip_ik'
SCHEMA = 'ego-03-hand-emf-tip-ik-30hz-v2'   # v2: touch_site_* = map-derived blocks; contact_active = certain contact
INDEX_SCHEMA = 'ego-03-hand-emf-tip-ik-index-v1'
POINTER = 'manifest-03-human_emf_tip_ik-30hz.json'
VERSION = 'hand03-emf-tip-ik-12'  # 12: fused wrist anchors smoothed (Kalman/RTS, anchor sigma) against EXO / tag-switch jumps.
# 11  # 11: hand03_contact three-state contact + map-derived touch blocks.
# 10: contact onset at the rising edge (hand03_touch_fast v6).
#   # 9: contact onsets backtracked (hand03_touch v4).
#   # 8: 8: wrist anchors = 01 fused wrists (head stereo + EXO, handSamples.fusedWrists).
#   # 7: 7: wrist confidence from 01 handSamples.wristSigma (per frame).
#   # 6: 6: per-finger bone-length scale (little +5 %, index -2.5 %).
#   # 5: confidence from the IK fit; wrist sigma from the 01 profile.
#   # 4: thumb guided by clean_v2, no thumb direction term; thumb sign fixed in v3.
#   # 2: batched Jacobian; 3: thumb at the raw sensor origin, no SDK prior on the thumb
ROOT = Path(__file__).resolve().parents[4]
VENDOR_CALIBRATION = _data_root.data_workspace() / ('outputs/capture-station/qnbot-calibration/operator__transparent-depth-capture-station__source__glove.left'
                             '__target__hand.openxr_hand.left__calibration__qnbot.hand.openxr_hand.calibration/hand_system.yaml')
VENDOR_FINGERS = ('thumb', 'first', 'middle', 'ring', 'little')
TIPS = [c[-1] for c in CHAINS]
PRE_TIPS = [c[-2] for c in CHAINS]
FD_STEP_DEG = 1e-4                  # forward-difference step of the batched Jacobian
# Thumb (owner check, normal-4 741 s): the vendor thumb offset moves the thumb target ~18 mm towards the index, while
# the raw thumb sensor origin lies on the visible thumb; and the vendor SDK thumb IP is always ~3 deg, so an SDK prior
# keeps the thumb IP straight. The thumb therefore uses its raw sensor origin and no SDK prior.
PARAMS = dict(tipSigmaM=.004, directionSigmaRad=np.radians(15.), smoothSigmaDeg=4., sdkPriorSigmaDeg=35.,
              mountBoundDeg=35., mountBoundM=.08, minSensors=3, maxNfev=60,
              thumbVendorOffset=False, thumbSdkPrior=False, thumbDirection=False, thumbCleanPriorSigmaDeg=15.,
              # Per-finger scale of the SDK median bone lengths (thumb, index, middle, ring, little). Fitted on normal-4/6/7
              # (the SDK little finger is ~5 % short: its EMF tip error 5.5/3.6/8.2 mm -> 0.6/1.5/1.7 mm, ring unchanged);
              # held out on the 12 segments of 009: little median 5.9 -> 1.2 mm, others equal or within 0.3 mm.
              boneScale=(1., .975, 1., 1., 1.05),
              # Wrist anchors (01 fusedWrists: head stereo / EXO / fused, one tag or another) jump by 10-50 mm between
              # frames where the source or the EXO tag switches. A constant-velocity Kalman filter + RTS smoother per
              # axis, each anchor weighted by its own 01 sigma (sigmaMm / sigmaDeg), with this acceleration noise. Chosen
              # on 009 auto-04 (anchor step P99 35.8 -> 21.6 mm, acceleration P99 42 -> 4.6 mm/frame^2, fit residual
              # median 0.27 sigma); on normal-4 / normal-7 the wrist moves by < 0.5 sigma (stereo anchors already smooth).
              wristSmoothAccelMps2=3., wristSmoothAngAccelRadps2=15., wristSmoothDefaultSigmaMm=10., wristSmoothDefaultSigmaDeg=5.)
FLAG_BITS = dict(v3.FLAG_BITS, ik_sensor_invalid=1 << 20, ik_fallback_clean_v2=1 << 21)


def vendor_offsets(path=VENDOR_CALIBRATION, side='left'):
    """(offsets (5, 3) m in the sensor frame, info) from the QNBot hand_system.yaml."""
    import yaml
    raw = Path(path).read_bytes()
    doc = yaml.safe_load(raw.decode('utf8'))
    tm = doc['data']['hand_system']['tip_mapping'][side]
    off = np.array([tm['input_tip_offset_local'][k] for k in VENDOR_FINGERS], float)
    meta = doc.get('_metadata') or {}
    return off, dict(path=str(_data_root.rel(Path(path), ROOT)).replace('\\', '/'), sha256=hashlib.sha256(raw).hexdigest(),
                     recordId=meta.get('record_id'), side=side, convention='tip = p + R(q) @ offset (scale 1)',
                     offsetsM={FINGERS[f]: off[f].tolist() for f in range(5)})


def _kabsch(src, dst):
    a, b = src.mean(0), dst.mean(0)
    u, s, vt = np.linalg.svd((src - a).T @ (dst - b))
    r = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    return r, b - r @ a, bool(s[1] >= max(s[0] * .02, 1e-10))


def sensors_of(packets):
    """(positions (T, 5, 3) m, rotations (T, 5, 3, 3), valid (T, 5)) from decode_emf-shaped dicts (None = missing)."""
    T = len(packets)
    pos = np.full((T, 5, 3), np.nan); rot = np.tile(np.eye(3), (T, 5, 1, 1)); ok = np.zeros((T, 5), bool)
    for i, emf in enumerate(packets):
        if not emf:
            continue
        for f, s in enumerate(emf.get('fingers', [])[:5]):
            q = s.get('quaternion')
            if not s.get('valid') or not q:
                continue
            pos[i, f] = [s['position_mm'][a] / 1000. for a in 'xyz']
            rot[i, f] = Rotation.from_quat([q['x'], q['y'], q['z'], q['w']]).as_matrix()
            ok[i, f] = True
    return pos, rot, ok


def mounts(sdk_local, tips_emf, ok, p=PARAMS):
    """Per frame emf <- wrist (r, t) bounded around the recording prior; None where it cannot be fitted."""
    n = len(sdk_local)
    fits = []
    for i in range(n):
        m = ok[i] & np.isfinite(sdk_local[i, TIPS]).all(1)
        if m.sum() >= p['minSensors']:
            r, t, good = _kabsch(sdk_local[i, TIPS][m], tips_emf[i][m])
            if good:
                fits.append((r, t))
    if not fits:
        return [None] * n, dict(framesFitted=0)
    u, _, vt = np.linalg.svd(sum(r for r, _ in fits))
    r0 = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    t0 = np.median([t for _, t in fits], axis=0)
    out = []
    for i in range(n):
        m = ok[i] & np.isfinite(sdk_local[i, TIPS]).all(1)
        if m.sum() < p['minSensors']:
            out.append(None); continue
        r, t, good = _kabsch(sdk_local[i, TIPS][m], tips_emf[i][m])
        delta = Rotation.from_matrix(r0.T @ r).as_rotvec() if good else np.zeros(3)
        ang = np.linalg.norm(delta); cap = np.radians(p['mountBoundDeg'])
        if ang > cap:
            delta *= cap / ang
        r = r0 @ Rotation.from_rotvec(delta).as_matrix()
        shift = np.mean(tips_emf[i][m] - sdk_local[i, TIPS][m] @ r.T, axis=0) - t0
        dist = np.linalg.norm(shift)
        if dist > p['mountBoundM']:
            shift *= p['mountBoundM'] / dist
        out.append((r, t0 + shift))
    return out, dict(framesFitted=len(fits), priorRotation=r0.tolist(), priorTranslationM=t0.tolist())


def choose_axes(sdk_local, rot_w, ok):
    """Per finger the sensor axis (+-x, +-y, +-z, in the sensor frame) best aligned with the SDK distal bone."""
    axes = np.vstack([np.eye(3), -np.eye(3)]); names = ['+x', '+y', '+z', '-x', '-y', '-z']
    out, info = np.zeros((5, 3)), {}
    for f, c in enumerate(CHAINS):
        bone = sdk_local[:, c[-1]] - sdk_local[:, c[-2]]
        bone = bone / np.linalg.norm(bone, axis=1, keepdims=True)
        m = ok[:, f] & np.isfinite(bone).all(1)
        if not m.any():
            out[f] = axes[0]; info[FINGERS[f]] = dict(axis='+x', medianCos=None); continue
        cos = [np.median(np.einsum('nij,j,ni->n', rot_w[m, f], a, bone[m])) for a in axes]
        k = int(np.argmax(cos)); out[f] = axes[k]; info[FINGERS[f]] = dict(axis=names[k], medianCos=float(cos[k]))
    return out, info


def solve(t, sdk_local, packets, contact, sign, bones, p=PARAMS, offsets=None, prior_angles=None, prior_weight=None,
          thumb_prior_angles=None):
    """IK hand. Returns dict(local (T, 25, 3), angles (T, 5, 6), targets, errors, valid, report)."""
    n = len(t)
    off, off_info = (offsets, {}) if offsets is not None else vendor_offsets()
    if offsets is None and not p.get('thumbVendorOffset', True):
        off = off.copy(); off[0] = 0.
        off_info = dict(off_info, thumbOffset='not used: thumb target = raw sensor origin')
    pos, rot, ok = sensors_of(packets)
    tips_emf = pos + np.einsum('nfij,fj->nfi', rot, off)
    mount, mount_info = mounts(sdk_local, tips_emf, ok, p)
    have = np.array([m is not None for m in mount]) & np.isfinite(sdk_local).all((1, 2))
    tip_w = np.full((n, 5, 3), np.nan); rot_w = np.tile(np.eye(3), (n, 5, 1, 1))
    for i in np.flatnonzero(have):
        r, tt = mount[i]
        tip_w[i] = (tips_emf[i] - tt) @ r
        rot_w[i] = np.einsum('ij,fjk->fik', r.T, rot[i])
    use = ok & have[:, None]
    axes, axis_info = choose_axes(sdk_local, rot_w, use)
    dir_w = np.einsum('nfij,fj->nfi', rot_w, axes)
    lower, upper = v3.limits_for(contact, t, v3.PARAMS['contactRelaxRampS'])
    sdk_ang = v3.joint_angles(np.nan_to_num(sdk_local), sign) if prior_angles is None else np.asarray(prior_angles, float)
    pw = np.ones(30) if prior_weight is None else np.asarray(prior_weight, float).ravel()
    if prior_weight is None and not p.get('thumbSdkPrior', True):
        pw[:6] = 0.
    if thumb_prior_angles is not None:
        # thumb shape guide: the clean_v2 thumb (owner: its thumb is right), angles in the same joint model
        sdk_ang = np.array(sdk_ang, copy=True); sdk_ang[:, 0] = np.asarray(thumb_prior_angles, float)
        pw[:6] = p['sdkPriorSigmaDeg'] / p.get('thumbCleanPriorSigmaDeg', 15.)
    wdir = np.ones(5, bool); wdir[0] = bool(p.get('thumbDirection', True))
    ang = np.full((n, 5, 6), np.nan); local = np.full((n, 25, 3), np.nan)
    tip_err = np.full((n, 5), np.nan); dir_err = np.full((n, 5), np.nan)
    prev = None
    for i in range(n):
        if not have[i]:
            prev = None
            continue
        L = sdk_local[i:i + 1]
        lo, hi = lower[i].ravel(), upper[i].ravel()
        prior = np.clip(np.nan_to_num(sdk_ang[i]).ravel(), lo, hi)
        x0 = np.clip(prev if prev is not None else prior, lo + 1e-6, hi - 1e-6)
        w = use[i]

        prev_i = prev

        def batch(X):
            """Residuals of k angle vectors X (k, 30) with one forward call (k frames of the same SDK palm)."""
            X = np.atleast_2d(X); k = len(X)
            J = v3.forward(np.broadcast_to(L, (k, 25, 3)), sign, X.reshape(k, 5, 6), bones)
            tips = J[:, TIPS]; dist = tips - J[:, PRE_TIPS]
            dist = dist / np.linalg.norm(dist, axis=2, keepdims=True)
            r = [((tips - tip_w[i]) / p['tipSigmaM'])[:, w].reshape(k, -1),
                 ((dist - dir_w[i]) / p['directionSigmaRad'])[:, w & wdir].reshape(k, -1),
                 pw * (X - prior) / p['sdkPriorSigmaDeg']]
            if prev_i is not None:
                r.append((X - prev_i) / p['smoothSigmaDeg'])
            return np.concatenate(r, axis=1)

        def resid(x):
            return batch(x)[0]

        def jac(x):
            # forward differences, all 30 perturbations in one batched forward call (step away from the bound)
            h = np.where(x + FD_STEP_DEG <= hi, FD_STEP_DEG, -FD_STEP_DEG)
            X = np.repeat(x[None], len(x) + 1, 0); X[1:] += np.diag(h)
            R = batch(X)
            return ((R[1:] - R[0]) / h[:, None]).T

        sol = least_squares(resid, x0, jac=jac, bounds=(lo, hi), max_nfev=p['maxNfev'], x_scale=10.)
        x = sol.x; prev = x
        ang[i] = x.reshape(5, 6)
        J = v3.forward(L, sign, x.reshape(1, 5, 6), bones)[0]
        local[i] = J
        tip_err[i] = np.where(w, np.linalg.norm(J[TIPS] - tip_w[i], axis=1) * 1000, np.nan)
        dist = J[TIPS] - J[[c[-2] for c in CHAINS]]; dist /= np.linalg.norm(dist, axis=1, keepdims=True)
        dir_err[i] = np.where(w, np.degrees(np.arccos(np.clip((dist * dir_w[i]).sum(1), -1, 1))), np.nan)
    report = dict(version=VERSION, vendorCalibration=off_info, sensorAxisForDistalBone=axis_info, mount=mount_info,
                  framesSolved=int(have.sum()), sensorValidFingerFrames={FINGERS[f]: int(use[:, f].sum()) for f in range(5)},
                  tipErrorMmMedian={FINGERS[f]: float(np.nanmedian(tip_err[:, f])) if use[:, f].any() else None for f in range(5)},
                  directionErrorDegMedian={FINGERS[f]: float(np.nanmedian(dir_err[:, f])) if use[:, f].any() else None for f in range(5)},
                  parameters={k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in p.items()})
    return dict(local=local, angles=ang, tip_target=tip_w, dir_target=dir_w, tip_error_mm=tip_err, dir_error_deg=dir_err,
                sensor_valid=use, solved=have, report=report)


CONF = dict(tipSigmaMm=5., dirSigmaDeg=20., boundScale=.8, missingTauS=.25, missingScale=.9, fallbackScale=.5,
            sensorSigmaM=.003, missingSigmaRateMps=.05, wristRotSigmaDeg=1.5, wristRef=(.004, 1.5),
            wristConfSigmaMm=10., wristCoherentK=2., wristMergeRadius=1, wristMissingTauS=.25, wristMissingRateMps=.05,
)
ANCHOR_SOURCES = ('none', 'stereo_only', 'exo_only', 'fused_ivw')   # 01 fusedWrists method per grid frame


def fit_confidence(t, tip_err, dir_err, valid, solved, at_bound, v2_conf, c=CONF):
    """(finger confidence (T, 5), finger local sigma m (T, 5)) from tip_ik's own fit.
    Sensor frames: exp(-1/2 (e_tip / tipSigma)^2) * exp(-1/2 (e_dir / dirSigma)^2) (no direction term for the thumb,
    whose sensor axis was matched to a straight vendor thumb), x boundScale when a joint angle sits on its limit;
    sigma = sqrt(sensorSigma^2 + e_tip^2). Frames without the finger's sensor: missingScale x exp(-d / tau), d = time
    to the nearest sensor frame, sigma growing with d. Frames the IK did not solve keep clean_v2 x fallbackScale."""
    T = len(t)
    conf = np.zeros((T, 5)); sig = np.full((T, 5), np.nan)
    e = np.nan_to_num(np.asarray(tip_err, float), nan=0.); d = np.nan_to_num(np.asarray(dir_err, float), nan=0.)
    fit = np.exp(-.5 * (e / c['tipSigmaMm']) ** 2)
    dterm = np.exp(-.5 * (d / c['dirSigmaDeg']) ** 2); dterm[:, 0] = 1.
    fit = fit * dterm * np.where(at_bound, c['boundScale'], 1.)
    for f in range(5):
        good = valid[:, f] & solved
        _, _, dl, dr = v2._nearest_good(t, good)
        near = np.minimum(dl, dr)
        conf[:, f] = np.where(good, fit[:, f], c['missingScale'] * np.exp(-near / c['missingTauS']))
        sig[:, f] = np.where(good, np.sqrt(c['sensorSigmaM'] ** 2 + (e[:, f] / 1000.) ** 2),
                             c['sensorSigmaM'] + np.where(np.isfinite(near), near, 10.) * c['missingSigmaRateMps'])
    conf[~solved] = np.asarray(v2_conf, float)[~solved] * c['fallbackScale']
    return np.clip(conf, 0., 1.), sig


def wrist_from_profile(A, wrist_sigma_m, c=CONF):
    """Wrist sigma / confidence with the 01 profile's measured error as the observed-frame base (instead of
    clean_v2's 12 mm / 5 deg default for a source it does not know); clean_v2's growth over filled gaps is kept."""
    sp = np.asarray(A['wrist_sigma_position_m'], float); sr = np.asarray(A['wrist_sigma_rotation_deg'], float)
    kind = np.asarray(A['wrist_kind'])
    obs = kind == 1
    base_p = float(np.nanmedian(sp[obs])) if obs.any() else float(np.nanmin(sp))
    base_r = float(np.nanmedian(sr[obs])) if obs.any() else float(np.nanmin(sr))
    new_p = np.maximum(wrist_sigma_m, sp - base_p + wrist_sigma_m)
    new_r = np.maximum(c['wristRotSigmaDeg'], sr - base_r + c['wristRotSigmaDeg'])
    ref = np.asarray(c['wristRef'])
    conf = np.where(kind > 0, np.clip(np.minimum(ref[0] / new_p, ref[1] / new_r), 0., 1.), 0.)
    return new_p, new_r, conf, dict(v2BaseM=base_p, v2BaseDeg=base_r)


def _rts_cv(t, z, sig, q):
    """Constant-velocity Kalman filter + Rauch-Tung-Striebel smoother of one coordinate. z (T,) observations (nan =
    none), sig (T,) their sigma, q acceleration noise (units / s^2). Returns the smoothed value (T,)."""
    T = len(t)
    obs = np.isfinite(z) & np.isfinite(sig) & (sig > 0)
    if not obs.any():
        return np.full(T, np.nan)
    first = int(np.flatnonzero(obs)[0])
    xk = np.array([z[first], 0.]); Pk = np.diag([sig[first] ** 2, 1.])
    xs = np.zeros((T, 2)); Ps = np.zeros((T, 2, 2)); xp = np.zeros((T, 2)); Pp = np.zeros((T, 2, 2)); Fs = np.zeros((T, 2, 2))
    for k in range(T):
        dt = float(t[k] - t[k - 1]) if k else 0.
        F = np.array([[1., dt], [0., 1.]]); Qn = q * q * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt * dt]])
        xk = F @ xk; Pk = F @ Pk @ F.T + Qn
        xp[k] = xk; Pp[k] = Pk; Fs[k] = F
        if obs[k]:
            S = Pk[0, 0] + sig[k] ** 2; K = Pk[:, 0] / S
            xk = xk + K * (z[k] - xk[0]); Pk = Pk - np.outer(K, Pk[0])
        xs[k] = xk; Ps[k] = Pk
    for k in range(T - 2, -1, -1):
        C = Ps[k] @ Fs[k + 1].T @ np.linalg.inv(Pp[k + 1])
        xs[k] = xs[k] + C @ (xs[k + 1] - xp[k + 1])
    return xs[:, 0]


def smooth_wrist(t, pos, rot, ok, sigma_mm, sigma_deg, p=PARAMS):
    """(position (T, 3) m, rotation (T, 3, 3)) of the wrist smoothed over the anchors ok (Kalman/RTS per axis, each
    anchor weighted by its sigma; rotation as a rotation vector around the median anchor). Frames between anchors
    are interpolated by the smoother; the caller keeps its own no-wrist frames."""
    t = np.asarray(t, float); ok = np.asarray(ok, bool) & np.isfinite(pos).all(1) & np.isfinite(rot).all((1, 2))
    s = np.where(np.isfinite(sigma_mm) & (np.asarray(sigma_mm, float) > 0), sigma_mm, p['wristSmoothDefaultSigmaMm']) / 1000.
    sd = np.radians(np.where(np.isfinite(sigma_deg) & (np.asarray(sigma_deg, float) > 0), sigma_deg, p['wristSmoothDefaultSigmaDeg']))
    P = np.where(ok[:, None], pos, np.nan)
    Ps = np.column_stack([_rts_cv(t, P[:, a], np.where(ok, s, np.nan), p['wristSmoothAccelMps2']) for a in range(3)])
    idx = np.flatnonzero(ok)
    ref = Rotation.from_matrix(rot[idx[len(idx) // 2]])
    rv = np.full((len(t), 3), np.nan)
    rv[idx] = (ref.inv() * Rotation.from_matrix(rot[idx])).as_rotvec()
    Rs = np.column_stack([_rts_cv(t, rv[:, a], np.where(ok, sd, np.nan), p['wristSmoothAngAccelRadps2']) for a in range(3)])
    return Ps, (ref * Rotation.from_rotvec(Rs)).as_matrix()


def rebuild_wrist(A, pos, rot, valid):
    """clean_v2's wrist cleaning and gap fill (hand03_clean_v2.wrist_grid) on fused anchors; updates A in place and
    returns the mask of anchors that survived the spike check."""
    import hand03_clean as v1
    t = np.asarray(A['source_times_s'], float)
    source = np.full(len(t), 'world01_wrist')
    rms = np.full(len(t), np.nan)
    state = v1.clean_wrist_anchors(t, pos, rot, valid, source, rms, v2.PARAMS)[3]
    Wg = v2.wrist_grid(t, t, pos, rot, valid, source, rms, v2.PARAMS)
    wk = Wg['kind']
    local_ok = np.asarray(A['selected_hand_local_point_valid'], bool)[:, 0]
    A.update(source_wrist_position_reference_m=Wg['position'], source_wrist_rotation_reference=Wg['rotation'],
             source_wrist_valid=wk > 0, wrist_kind=wk, wrist_gap_left_s=Wg['gap_left'], wrist_gap_right_s=Wg['gap_right'],
             wrist_sigma_position_m=Wg['sigma'][:, 0], wrist_sigma_rotation_deg=Wg['sigma'][:, 1],
             wrist_confidence=Wg['confidence'], source_hand_valid=local_ok & (wk > 0))
    return state == 'observed'


def wrist_from_tags(A, sigma_mm, sigma_deg, wrist_pos_m, c=CONF, anchor_ok=None):
    """Wrist sigma / confidence from 01's per-frame wrist-tag sigma (handSamples.wristSigma).
    A frame uses its tag sigma only where clean_v2 kept the delivered wrist (wrist_kind 1). Neighbours within
    wristMergeRadius frames that are coherent (|p_i - p_j| <= K sqrt(s_i^2 + s_j^2), delivered wrist positions) are
    merged by inverse variance: s = (sum 1/s_j^2)^-1/2. confidence = exp(-1/2 (s / wristConfSigmaMm)^2).
    Other frames with a wrist: the nearest tag frame's value decayed by its distance d (s): confidence x exp(-d / tau),
    sigma + rate x d (rotation scaled alike). No wrist (kind 0): confidence 0. Returns (sp m, sr deg, conf, info)."""
    t = np.asarray(A['source_times_s'], float)
    kind = np.asarray(A['wrist_kind'])
    s = np.asarray(sigma_mm, float); r = np.asarray(sigma_deg, float); pos = np.asarray(wrist_pos_m, float)
    own = (kind == 1) & np.isfinite(s) & (s > 0)
    if anchor_ok is not None:
        own &= np.asarray(anchor_ok, bool)
    T = len(t)
    inv = np.where(own, 1. / np.where(own, s, 1.) ** 2, 0.)
    acc = inv.copy(); merged = np.zeros(T, int)
    for k in range(1, int(c['wristMergeRadius']) + 1):
        for sh in (-k, k):
            j = np.arange(T) + sh
            ok = (j >= 0) & (j < T)
            j = np.clip(j, 0, T - 1)
            pair = own & own[j] & ok & np.isfinite(pos).all(1) & np.isfinite(pos[j]).all(1)
            gap = np.linalg.norm(np.nan_to_num(pos - pos[j]), axis=1) * 1000.
            coh = pair & (gap <= c['wristCoherentK'] * np.sqrt(np.where(own, s, 0.) ** 2 + np.where(own[j], s[j], 0.) ** 2))
            acc = acc + np.where(coh, inv[j], 0.); merged += coh
    s_m = np.where(own, 1. / np.sqrt(np.where(own, acc, 1.)), np.nan)
    r_m = np.where(own, r * s_m / np.where(own, s, 1.), np.nan)
    conf_own = np.exp(-.5 * (s_m / c['wristConfSigmaMm']) ** 2)
    sp = np.full(T, np.nan); sr = np.full(T, np.nan); conf = np.zeros(T)
    if own.any():
        idx = np.flatnonzero(own)
        pos_i = np.clip(np.searchsorted(t[idx], t), 0, len(idx) - 1)
        prev_i = np.clip(pos_i - 1, 0, len(idx) - 1)
        near = np.where(np.abs(t[idx[prev_i]] - t) <= np.abs(t[idx[pos_i]] - t), idx[prev_i], idx[pos_i])
        d = np.abs(t - t[near])
        grow = s_m[near] + c['wristMissingRateMps'] * 1000. * d
        sp = np.where(own, s_m, grow) / 1000.
        sr = np.where(own, r_m, r_m[near] * grow / s_m[near])
        conf = np.where(own, conf_own, conf_own[near] * np.exp(-d / c['wristMissingTauS']))
    conf = np.where(kind > 0, conf, 0.)
    q = lambda x: [round(float(v), 2) for v in np.nanpercentile(x, [5, 50, 95])] if np.isfinite(x).any() else None
    info = dict(tagFrames=int(own.sum()), mergedFrames=int((merged > 0).sum()), decayedFrames=int(((kind > 0) & ~own).sum()),
                noWristFrames=int((kind == 0).sum()), ownSigmaMm=q(np.where(own, s, np.nan)), mergedSigmaMm=q(s_m))
    return sp, sr, np.clip(conf, 0., 1.), info


def ik_arrays(grid_arrays, sdk_local, packets, hand_side='left', p=PARAMS, wrist_sigma_m=None, wrist_sigma_source=None,
              wrist_tag_sigma=None, fused_wrists=None):
    """clean_v2 grid arrays + IK fingers -> arrays with the clean_v3 fields, and the report."""
    A = {k: np.array(v, copy=True) for k, v in grid_arrays.items()}
    t = np.asarray(A['source_times_s'], float)
    sdk_local = np.asarray(sdk_local, float)
    okf = np.isfinite(sdk_local).all((1, 2))
    sign, sign_info = v3.palmar_sign(sdk_local, okf)
    bones = [np.array([np.median(np.linalg.norm(sdk_local[okf, c[k + 1]] - sdk_local[okf, c[k]], axis=1))
                       for k in range(len(c) - 1)]) for c in CHAINS]
    contact = np.asarray(A.get('contact_active', np.zeros((len(t), 5), bool)), bool)
    v2_thumb = None
    v2_local = np.asarray(A['selected_hand_xyz_local_m'], float)
    if p.get('thumbCleanPriorSigmaDeg'):
        v2_thumb = np.nan_to_num(v3.joint_angles(np.nan_to_num(v2_local), sign)[:, 0])
    bones = [b * float(s) for b, s in zip(bones, p.get('boneScale', (1.,) * 5))]
    S = solve(t, sdk_local, packets, contact, sign, bones, p, thumb_prior_angles=v2_thumb)
    S['report']['boneScale'] = [float(s) for s in p.get('boneScale', (1.,) * 5)]
    v2_local = np.asarray(A['selected_hand_xyz_local_m'], float)
    local = np.where(S['solved'][:, None, None], S['local'], v2_local)
    fallback = ~S['solved']
    A['clean_v2_hand_xyz_local_m'] = v2_local
    A['selected_hand_xyz_local_m'] = local
    fused = None
    if fused_wrists is not None:
        # wrist anchors: 01's final wrist (head stereo + EXO fused by 01), then clean_v2's wrist cleaning / gap fill
        fp = np.asarray(fused_wrists['positionM'], float); fr = np.asarray(fused_wrists['rotation'], float)
        fv = np.isfinite(fp).all(1) & np.isfinite(fr).all((1, 2))
        fr = np.where(fv[:, None, None], fr, np.eye(3))
        A['clean_v2_wrist_position_m'] = np.asarray(A['source_wrist_position_reference_m'], float)
        anchor_ok = rebuild_wrist(A, fp, fr, fv)
        wrist_smoothing = None
        # smooth over the anchors that passed the spike check (EXO / tag-switch jumps); no-wrist frames stay as they are
        if p.get('wristSmoothAccelMps2') and (anchor_ok & fv).sum() >= 3:
            sm_p, sm_r = smooth_wrist(t, fp, fr, anchor_ok & fv, np.asarray(fused_wrists['sigmaMm'], float),
                                      np.asarray(fused_wrists['sigmaDeg'], float), p)
            wk = np.asarray(A['wrist_kind']) > 0
            step0 = np.linalg.norm(np.diff(np.asarray(A['source_wrist_position_reference_m'], float)[wk], axis=0), axis=1)
            A['source_wrist_position_reference_m'] = np.where(wk[:, None], sm_p, A['source_wrist_position_reference_m'])
            A['source_wrist_rotation_reference'] = np.where(wk[:, None, None], sm_r, A['source_wrist_rotation_reference'])
            step1 = np.linalg.norm(np.diff(np.asarray(A['source_wrist_position_reference_m'], float)[wk], axis=0), axis=1)
            wrist_smoothing = dict(rule='constant-velocity Kalman + RTS per axis on the 01 fused anchors (spike-checked), '
                                              'each weighted by its sigmaMm / sigmaDeg', accelMps2=p['wristSmoothAccelMps2'],
                                         angAccelRadps2=p['wristSmoothAngAccelRadps2'],
                                         stepP99MmBefore=round(float(np.percentile(step0 * 1000, 99)), 1) if len(step0) else None,
                                         stepP99MmAfter=round(float(np.percentile(step1 * 1000, 99)), 1) if len(step1) else None)
        fsrc = np.asarray(fused_wrists['method'], np.int8)
        A['wrist_anchor_source'] = fsrc
        fused = dict(pos=fp, sigma=np.asarray(fused_wrists['sigmaMm'], float), sigmaDeg=np.asarray(fused_wrists['sigmaDeg'], float),
                     ok=anchor_ok, src=fsrc)
    out, rep = v3.project_arrays(A, hand_side=hand_side)
    flags = np.zeros((len(t), 5), np.int64)
    flags[~S['sensor_valid']] |= FLAG_BITS['ik_sensor_invalid']
    flags[fallback] |= FLAG_BITS['ik_fallback_clean_v2']
    out['finger_flags'] = np.asarray(out['finger_flags'], np.int64) | flags
    out['frame_flags'] = np.asarray(out['frame_flags'], np.int64) | np.bitwise_or.reduce(flags, axis=1)
    out['joint_model_flags'] = np.asarray(out['joint_model_flags'], np.int64) | flags[:, None]
    out.update(ik_tip_target_local_m=S['tip_target'][:, None].astype(np.float32),
               ik_direction_target_local=S['dir_target'][:, None].astype(np.float32),
               ik_tip_error_mm=S['tip_error_mm'][:, None].astype(np.float32),
               ik_direction_error_deg=S['dir_error_deg'][:, None].astype(np.float32),
               ik_sensor_valid=S['sensor_valid'][:, None], ik_solved=S['solved'][:, None],
               sdk_hand_xyz_local_m=sdk_local)
    # ---- confidence from tip_ik's own fit (not clean_v2's): fingers from the IK residuals, wrist from the 01 profile
    ang = np.asarray(out['joint_angles_deg'], float)[:, 0]
    lo, hi = np.asarray(out['joint_limit_lower_deg'], float)[:, 0], np.asarray(out['joint_limit_upper_deg'], float)[:, 0]
    at_bound = ((np.abs(ang - lo) < .05) | (np.abs(ang - hi) < .05)).any(axis=2)
    fconf, fsig = fit_confidence(t, S['tip_error_mm'], S['dir_error_deg'], S['sensor_valid'], S['solved'], at_bound,
                                 A['finger_confidence'])
    wrist_info = dict(source='clean_v2 default (no 01 profile error)')
    if fused is not None and np.isfinite(fused['sigma']).any():
        wp, wr, wconf, tag_info = wrist_from_tags(out, fused['sigma'], fused['sigmaDeg'], fused['pos'], anchor_ok=fused['ok'])
        out.update(wrist_sigma_position_m=wp, wrist_sigma_rotation_deg=wr, wrist_confidence=wconf)
        cnt = {ANCHOR_SOURCES[k]: int((fused['src'] == k).sum()) for k in range(len(ANCHOR_SOURCES))}
        wrist_info = dict(source='01 handSamples.fusedWrists', sha256=fused_wrists.get('sha256'),
                          version=fused_wrists.get('version'), conflictFrames=int(fused_wrists.get('conflicts') or 0),
                          anchors=cnt, spikeRejectedAnchors=int((fused['src'] > 0).sum() - fused['ok'].sum()),
                          rule='anchor: 01 fusedWrists (head stereo + EXO, fused by 01); clean_v2 wrist cleaning / gap '
                               'fill on those anchors. confidence: exp(-1/2 (s/10mm)^2), s merged by inverse variance '
                               'with coherent +-1 frames (|dp| <= 2 sqrt(s_i^2 + s_j^2)); other wrist frames: nearest anchor '
                               'x exp(-d/0.25s), s + 50 mm/s x d; no wrist: 0', smoothing=wrist_smoothing, **tag_info)
    elif wrist_tag_sigma is not None and np.isfinite(np.asarray(wrist_tag_sigma['sigmaMm'], float)).any():
        wp, wr, wconf, tag_info = wrist_from_tags(out, wrist_tag_sigma['sigmaMm'], wrist_tag_sigma['sigmaDeg'],
                                                  wrist_tag_sigma['positionM'])
        out.update(wrist_sigma_position_m=wp, wrist_sigma_rotation_deg=wr, wrist_confidence=wconf)
        wrist_info = dict(source='01 handSamples.wristSigma', sha256=wrist_tag_sigma.get('sha256'),
                          version=wrist_tag_sigma.get('version'),
                          rule='tag frames: exp(-1/2 (s/10mm)^2), s merged by inverse variance with coherent +-1 frames '
                               '(|dp| <= 2 sqrt(s_i^2 + s_j^2)); other wrist frames: nearest tag frame x exp(-d/0.25s), '
                               's + 50 mm/s x d; no wrist: 0', **tag_info)
    elif wrist_sigma_m:
        wp, wr, wconf, base = wrist_from_profile(out, float(wrist_sigma_m))
        out.update(wrist_sigma_position_m=wp, wrist_sigma_rotation_deg=wr, wrist_confidence=wconf)
        wrist_info = dict(source=wrist_sigma_source or '01 calibration profile', observedSigmaM=float(wrist_sigma_m),
                          observedSigmaDeg=CONF['wristRotSigmaDeg'], replaced=base)
    wsp = np.asarray(out['wrist_sigma_position_m'], float); wsr = np.asarray(out['wrist_sigma_rotation_deg'], float)
    lever = np.linalg.norm(np.nan_to_num(np.asarray(out['selected_hand_xyz_local_m'], float)), axis=2)
    jsig_local = np.zeros((len(t), 25)); jconf_local = np.ones((len(t), 25))
    for f, c in enumerate(CHAINS):
        jsig_local[:, list(c[1:])] = fsig[:, f:f + 1]; jconf_local[:, list(c[1:])] = fconf[:, f:f + 1]
    out.update(finger_confidence=fconf, finger_sigma_local_m=fsig,
               joint_sigma_m=np.sqrt(wsp[:, None] ** 2 + (lever * np.deg2rad(wsr)[:, None]) ** 2 + jsig_local ** 2),
               joint_confidence=jconf_local * np.asarray(out['wrist_confidence'], float)[:, None],
               joint_confidence_local=jconf_local, joint_at_limit=at_bound[:, None])
    out['hand_confidence'] = np.where(np.isfinite(out['selected_hand_xyz_local_m']).all((1, 2)), fconf.min(1), 0.)
    out['frame_confidence'] = out['hand_confidence'] * np.asarray(out['wrist_confidence'], float)
    q = lambda x: [round(float(v), 3) for v in np.percentile(x, [5, 25, 50, 75, 95])]
    conf_report = dict(model=CONF, wrist=wrist_info,
                       rule='finger = exp(-1/2(e_tip/5mm)^2) * exp(-1/2(e_dir/20deg)^2) (thumb: tip only) * 0.8 at a joint '
                            'limit; missing sensor: 0.9 exp(-d/0.25s); wrist: see wrist.rule; frame = min finger * wrist',
                       percentiles=dict(frame=q(out['frame_confidence']), wrist=q(out['wrist_confidence']),
                                        hand=q(out['hand_confidence']),
                                        fingers={FINGERS[f]: q(fconf[:, f]) for f in range(5)}),
                       atLimitFingerFrames={FINGERS[f]: int(at_bound[:, f].sum()) for f in range(5)})
    report = dict(S['report'], palmarSide=sign_info, jointModel=rep, ikFallbackFrames=int(fallback.sum()),
                  confidence=conf_report)
    return out, report


def publish(clip, job_id, arrays, report, delivery, grid, inputs, view=None, sidecars=None, bindings=None,
            receipt_fields=None):
    return v2.publish_delivered(clip, job_id, arrays, report, delivery, grid, inputs, view=view, sidecars=sidecars,
                                bindings=bindings, receipt_fields=receipt_fields, method_id=METHOD_ID, schema=SCHEMA,
                                index_schema=INDEX_SCHEMA, pointer_name=POINTER,
                                parameters=dict(v2.PARAMS, jointModel=v3.PARAMS, tipIk=PARAMS), flag_bits=FLAG_BITS,
                                code=[Path(__file__).resolve(), Path(v3.__file__).resolve()])
