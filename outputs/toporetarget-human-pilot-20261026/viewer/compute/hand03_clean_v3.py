"""03 hand node, testing method ``human_emf_clean_v3``: clean_v2 plus a joint-angle hand model.

Starts from the human_emf_clean_v2 arrays on the 01 30 Hz grid (clean_v2 itself is unchanged) and per frame:
  1. signed joint angles per degree of freedom in the wrist-local frame (6 per digit):
       fingers: MCP flexion, MCP abduction, twist, PIP flexion, PIP deviation, DIP flexion;
       thumb:   CMC flexion, CMC abduction, twist, MCP flexion, MCP deviation, IP flexion;
     flexion is positive towards the palm (the palmar side is found per recording, see palmar_sign). The DIP (thumb
     IP) bends about the digit's own axis: the normal of the plane of its last two bones, oriented like the palm axis
     (so a backward bend keeps its negative sign); 'twist' is the roll of that axis about the first digit bone
     relative to the palm axis; PIP (thumb MCP) flexion is about the same rolled axis and 'deviation' is its sideways
     part. The angles reproduce any observed digit exactly; only the limits change it;
  2. anatomical limits per DOF; the DIP (thumb IP) lower limit is relaxed while that finger is in tactile contact
     (a pressed fingertip hyperextends the DIP);
  3. projection onto a hand model with fixed bone lengths and the angles clamped to the limits (forward kinematics
     from the observed palm bones);
  4. a finger whose projected joints are more than residualMissingMm from the clean_v2 joints is treated as missing
     and its angles are interpolated in joint-angle space between the nearest good frames (held at clip edges).
Arrays with a hand axis (T, H, ...) reserve room for two hands; this recording has one (hand_names).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import hand03_clean_v2 as v2
from hand03_clean import CHAINS, FINGERS, FLAG_BITS as V2_FLAG_BITS

METHOD_ID = 'human_emf_clean_v3'
# v2 (2026-11-29, model 4: per-run repair, ambiguous twist missing, contact limit ramp): published method; dof_joint_index / joint_names map each angle to its joint in the 25-joint layout.
SCHEMA = 'ego-03-hand-clean-v3-30hz-v2'
INDEX_SCHEMA = 'ego-03-hand-clean-v3-index-v2'
POINTER = 'manifest-03-human_emf_clean_v3-30hz.json'
VERSION = 'hand03-clean-v3-joint-model-6'   # 6: thumb flexion towards the palm centre; thumb IP -60 (contact -65), MCP dev +-50.
#   # 5: thumb MCP -30 / IP -35 (contact -45), owner 2026-11-29   # 2: repair decided per run; 3: ambiguous twist = missing, interior runs always bridged

DOF_NAMES = ((('cmc_flex', 'cmc_abd', 'twist', 'mcp_flex', 'mcp_dev', 'ip_flex'),) +
             (('mcp_flex', 'mcp_abd', 'twist', 'pip_flex', 'pip_dev', 'dip_flex'),) * 4)
# Joint (index in the 25-joint wrist-local layout, hand03_clean.CHAINS) each DOF acts at: thumb CMC 1 / MCP 2 / IP 3,
# finger MCP 6 + 5k / PIP 7 + 5k / DIP 8 + 5k (twist = roll of the first digit bone, at the CMC / MCP).
DOF_JOINT_INDEX = np.array([[1, 1, 1, 2, 2, 3]] + [[c[2], c[2], c[2], c[3], c[3], c[4]] for c in CHAINS[1:]])
JOINT_NAMES = ('wrist',) + tuple(f'{f}_{j}' for f, js in zip(FINGERS, (('cmc', 'mcp', 'ip', 'tip'),) +
                                 (('metacarpal', 'mcp', 'pip', 'dip', 'tip'),) * 4) for j in js)
MIDDLE_DOF, DISTAL_DOF = 3, 5        # PIP (thumb MCP) and DIP (thumb IP); the DIP lower limit is relaxed in contact
PLANE_MIN_SIN = .10                  # |sin| of a bend below this (about 6 deg): too straight to define its plane
# Anatomical limits, degrees (lower, upper), flexion positive towards the palm. Active range of motion of the adult
# hand (MCP -30..95, PIP 0..110, DIP 0..85; the thumb MCP and IP hyperextend normally: MCP -30..70, IP -35..85) with a few degrees of tolerance for the
# EMF / FABRIK noise; thumb CMC and the twist / deviation DOFs are kept wide because the EMF chains roll and bow
# well beyond the anatomical MCP rotation (~15 deg) on good frames (normal-4: index twist 28 deg median).
LIMITS = dict(
    thumb=((-45., 60.), (-60., 60.), (-60., 60.), (-30., 70.), (-50., 50.), (-60., 85.)),   # thumb MCP / IP hyperextend normally
    finger=((-30., 95.), (-25., 25.), (-40., 40.), (-5., 110.), (-20., 20.), (-5., 85.)),
)
CONTACT_DISTAL_LOWER = dict(thumb=-65., finger=-30.)
# |twist| above this: the digit bends sideways, its own plane is ~perpendicular to the palm axis and the sign of its
# flexion flips with tiny changes (normal-4 741 s, normal-9 839 s: twist +85 <-> -83 deg); such frames are missing.
TWIST_AMBIGUOUS_DEG = dict(thumb=75., finger=60.)
PARAMS = dict(residualMissingMm=15., angleRepairMaxGapS=.50, angleEdgeHoldMaxS=.50, limitsDeg=LIMITS,
              twistAmbiguousDeg=TWIST_AMBIGUOUS_DEG, contactRelaxRampS=.20,
              contactDistalLowerDeg=CONTACT_DISTAL_LOWER, sigmaRateMps=.05, confidenceTauS=.25, repairedScale=.9,
              heldScale=.6)
FLAG_BITS = dict(V2_FLAG_BITS, joint_limit_clamped=4096, projection_residual_missing=8192, angle_interpolated=16384,
                 angle_held=32768, distal_contact_relaxed=65536, angle_unrepaired=131072, angle_bridged=262144,
                 twist_ambiguous=524288)
MODEL_BITS = ('joint_limit_clamped', 'projection_residual_missing', 'angle_interpolated', 'angle_held',
              'distal_contact_relaxed', 'angle_unrepaired', 'angle_bridged', 'twist_ambiguous')


def _unit(v):
    v = np.asarray(v, float)
    n = np.sqrt((v * v).sum(-1, keepdims=True))     # = np.linalg.norm(v, axis=-1), without its per-call overhead
    return np.where(n > 1e-12, v / np.where(n > 1e-12, n, 1.), np.nan)


def _dot(a, b):
    return (a * b).sum(-1)


def _cross(a, b):
    """np.cross for (..., 3) arrays (same arithmetic, without np.cross's per-call overhead)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = np.broadcast_arrays(a, b)
    out = np.empty(a.shape)
    out[..., 0] = a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1]
    out[..., 1] = a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2]
    out[..., 2] = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    return out


def palm_normal_raw(local):
    """(T, 3) unit normal of the palm plane (wrist, index MCP, little MCP), sign not yet palmar."""
    return _unit(_cross(local[:, 6] - local[:, 0], local[:, 21] - local[:, 0]))


def palmar_sign(local, valid):
    """+1 / -1 so that sign * palm_normal_raw points to the palm side, from two cues over the recording: the fingers
    curl to the palm side (summed tip offset from the MCP along the normal) and the thumb tip lies on the palm side.
    Returns (sign, report)."""
    n = palm_normal_raw(local)
    ok = valid & np.isfinite(n).all(1)
    curl = sum(_dot(local[:, c[-1]] - local[:, c[2]], n) for c in CHAINS[1:])
    thumb = _dot(local[:, 4] - local[:, 0], n)
    c, th = float(np.median(curl[ok])) if ok.any() else 0., float(np.median(thumb[ok])) if ok.any() else 0.
    sign = 1. if c >= 0 else -1.
    return sign, dict(rule='sign of the median summed finger curl (tip - MCP) along the palm normal',
                      fingerCurlMedianMm=c * 1000. * sign, thumbTipMedianMm=th * 1000. * sign,
                      cuesAgree=bool(np.sign(c) == np.sign(th)), frames=int(ok.sum()))


def frames_of(local, sign):
    """Per frame and digit the reference directions: palmar normal n (T,3), base direction u (T,5,3) of the bone
    before the first modelled joint (finger metacarpal 5->6 / thumb 0->1) and the flexion axis a (T,5,3)."""
    n = sign * palm_normal_raw(local)
    u = np.stack([_unit(local[:, c[2]] - local[:, c[1]]) if f else _unit(local[:, c[1]] - local[:, c[0]])
                  for f, c in enumerate(CHAINS)], 1)
    a = _unit(_cross(u, n[:, None]))          # flexion of w towards n about a is positive
    # Thumb: flexion is towards the palm centre (mean of the finger MCPs), not along the palm normal; with the palm
    # normal an opposed thumb pressing on an object read as flexed when it was hyperextended (owner, normal-4 741 s).
    pc = local[:, [6, 11, 16, 21]].mean(1)
    nt = _unit(pc - local[:, 1]); ut = u[:, 0]
    nt = _unit(nt - _dot(nt, ut)[:, None] * ut)
    a[:, 0] = _unit(_cross(ut, nt))
    return n, u, a


def _flex(u, w, a):
    return np.degrees(np.arctan2(_dot(_cross(u, w), a), _dot(u, w)))


def _bones(local, c):
    return [local[:, c[i + 1]] - local[:, c[i]] for i in range(len(c) - 1)]


def _digit(local, f):
    """(base bone, first digit bone, middle bone, distal bone) of digit f, each (T, 3)."""
    b = _bones(local, CHAINS[f])
    return (b[0], b[1], b[2], b[3]) if f == 0 else (b[1], b[2], b[3], b[4])


def chain_axis(p, m, d, palm_axis):
    """(T, 3) the digit's own flexion axis: normal of the plane of its last two bones (m, d), else of (p, m) when the
    DIP is straight, else palm_axis; oriented like palm_axis."""
    out = np.array(palm_axis, copy=True)
    for u, w in ((p, m), (m, d)):                       # later pairs take precedence
        c = _cross(u, w); s = np.linalg.norm(c, axis=-1)
        ok = np.isfinite(s) & (s >= PLANE_MIN_SIN)
        c = c / np.where(ok, s, 1.)[:, None]
        c = np.where((_dot(c, palm_axis) < 0)[:, None], -c, c)
        out[ok] = c[ok]
    return out


def distal_axis(p, m, a1):
    """Unit axis perpendicular to m in span(a1, p), on the side of a1: the DIP axis implied by twist and PIP."""
    v = _dot(p, m)[..., None] * a1 - _dot(a1, m)[..., None] * p
    return _unit(v)


def _roll(p, a_from, a_to):
    """Signed angle (deg) about p from a_from to a_to, both projected perpendicular to p."""
    x = _unit(a_from - _dot(a_from, p)[..., None] * p); y = _unit(a_to - _dot(a_to, p)[..., None] * p)
    return np.degrees(np.arctan2(_dot(_cross(x, y), p), _dot(x, y)))


def _rotate(v, k, deg):
    """Rodrigues rotation of v about unit k by deg."""
    th = np.radians(deg)[..., None]
    return v * np.cos(th) + _cross(k, v) * np.sin(th) + k * _dot(k, v)[..., None] * (1 - np.cos(th))


def joint_angles(local, sign):
    """Signed angles (T, 5, 6) in degrees (DOF_NAMES order)."""
    n, u, a = frames_of(local, sign)
    out = np.full((len(local), 5, 6), np.nan)
    for f in range(5):
        base, b1, b2, b3 = _digit(local, f)
        ub, ax = _unit(base), a[:, f]
        p, m, d = _unit(b1), _unit(b2), _unit(b3)
        q = _unit(_cross(ax, ub))
        out[:, f, 0] = np.degrees(np.arctan2(_dot(p, q), _dot(p, ub)))
        out[:, f, 1] = np.degrees(np.arcsin(np.clip(_dot(p, ax), -1., 1.)))
        ac = chain_axis(p, m, d, ax)
        a1 = _unit(ac - _dot(ac, p)[:, None] * p)
        out[:, f, 2] = _roll(p, ax, ac)
        out[:, f, 3] = np.degrees(np.arctan2(_dot(m, _cross(a1, p)), _dot(m, p)))
        out[:, f, 4] = np.degrees(np.arcsin(np.clip(_dot(m, a1), -1., 1.)))
        out[:, f, 5] = _flex(m, d, distal_axis(p, m, a1))
    return out


def forward(local, sign, angles, bones):
    """Joints (T, 25, 3) of the model: palm bones (wrist -> finger base -> MCP; thumb wrist -> CMC) along their
    observed directions with fixed lengths, then the digit bones from the angles (DOF_NAMES order)."""
    n, u, a = frames_of(local, sign)
    out = np.full_like(local, np.nan); out[:, 0] = local[:, 0]
    for f, c in enumerate(CHAINS):
        L = bones[f]; b = _bones(local, c)
        ax = a[:, f]
        if f == 0:
            out[:, c[1]] = out[:, 0] + L[0] * _unit(b[0]); start, base, k0 = c[1], _unit(b[0]), 1
        else:
            out[:, c[1]] = out[:, 0] + L[0] * _unit(b[0])
            out[:, c[2]] = out[:, c[1]] + L[1] * _unit(b[1]); start, base, k0 = c[2], _unit(b[1]), 2
        q = _unit(_cross(ax, base))
        fl, ab = np.radians(angles[:, f, 0:1]), np.radians(angles[:, f, 1:2])
        p = _unit(np.cos(ab) * (np.cos(fl) * base + np.sin(fl) * q) + np.sin(ab) * ax)
        a1 = _rotate(_unit(ax - _dot(ax, p)[:, None] * p), p, angles[:, f, 2])   # palm axis rolled by twist
        th, dev = np.radians(angles[:, f, 3:4]), np.radians(angles[:, f, 4:5])
        m = _unit(np.cos(dev) * (np.cos(th) * p + np.sin(th) * _cross(a1, p)) + np.sin(dev) * a1)
        d = _rotate(m, distal_axis(p, m, a1), angles[:, f, 5])
        pts = [out[:, start]]
        for j, v in enumerate((p, m, d)):
            pts.append(pts[-1] + L[k0 + j] * v)
        for j, idx in enumerate(c[k0 + 1:]):
            out[:, idx] = pts[j + 1]
    return out


def limits_for(contact, t=None, ramp_s=0.):
    """(T, 5, 6) lower and upper limits; DIP / thumb IP lower relaxed where contact (T, 5) is active. With t and
    ramp_s the relaxation fades linearly within ramp_s of a contact frame (a one-frame switch of the limit made the
    clamped DIP jump ~10 mm at contact on / off; normal-7 813 s)."""
    lo = np.array([[x[0] for x in LIMITS['thumb' if f == 0 else 'finger']] for f in range(5)])
    hi = np.array([[x[1] for x in LIMITS['thumb' if f == 0 else 'finger']] for f in range(5)])
    T = len(contact)
    lower = np.repeat(lo[None], T, 0).astype(float); upper = np.repeat(hi[None], T, 0).astype(float)
    relaxed = np.array([CONTACT_DISTAL_LOWER['thumb' if f == 0 else 'finger'] for f in range(5)])
    c = np.asarray(contact, bool)
    w = c.astype(float)
    if t is not None and ramp_s > 0:
        t = np.asarray(t, float)
        for f in range(5):
            on = t[c[:, f]]
            if len(on):
                k = np.clip(np.searchsorted(on, t), 1, len(on)) - 1
                near = np.minimum(np.abs(t - on[k]), np.abs(t - on[np.clip(k + 1, 0, len(on) - 1)]))
                w[:, f] = np.clip(1. - near / ramp_s, 0., 1.)
    lower[:, :, DISTAL_DOF] = lower[:, :, DISTAL_DOF] + w * (relaxed[None] - lower[:, :, DISTAL_DOF])
    return lower, upper


def _interp_angles(t, ang, good, max_gap, hold):
    """Repair of the runs of frames that are not good, decided once per run so the angles never switch source inside a
    run (a hold -> projection -> hold switch inside one long run made the fingertip jump; normal-6 793 s):
      * a run between two good frames: linear interpolation in angle space (kind 1 when the anchors are at most
        max_gap apart, else kind 4 'bridged', with confidence falling with the distance to the anchors);
      * a run at a clip edge (one good neighbour): held from that neighbour (kind 2);
      * a digit with no good frame at all keeps the clamped projection (kind 3, unrepaired).
    `hold` is kept for the receipt (the edge hold is no longer cut, a cut made the angles switch source).
    Returns (angles, kind, distance to the nearest good frame)."""
    out = ang.copy(); kind = np.where(good, 0, 3).astype(np.int8)
    left, right, dl, dr = v2._nearest_good(t, good)
    bad = np.flatnonzero(~good)
    if not len(bad) or not good.any():
        return out, kind, np.minimum(dl, dr)
    for run in np.split(bad, np.flatnonzero(np.diff(bad) > 1) + 1):
        a, b = (run[0] - 1 if run[0] > 0 else -1), (run[-1] + 1 if run[-1] + 1 < len(t) else -1)
        if a >= 0 and b >= 0:
            w = ((t[run] - t[a]) / (t[b] - t[a]))[:, None]
            out[run] = (1 - w) * ang[a] + w * ang[b]
            kind[run] = 1 if t[b] - t[a] <= max_gap + 1e-9 else 4
        else:
            k = a if a >= 0 else b
            out[run] = ang[k]; kind[run] = 2
    return out, kind, np.minimum(dl, dr)


def project_arrays(arrays, hand_side='left', p=PARAMS):
    """clean_v2 grid arrays -> clean_v3 arrays (copy) and report."""
    A = {k: np.array(v, copy=True) for k, v in arrays.items()}
    t = np.asarray(A['source_times_s'], float)
    local = np.asarray(A['selected_hand_xyz_local_m'], float)
    fkind = np.asarray(A['finger_kind'])
    usable = (fkind > 0) & np.isfinite(local[:, 1:]).all((1, 2))[:, None]
    frame_ok = usable.all(1)
    sign, sign_report = palmar_sign(local, frame_ok)
    bones = []
    for f, c in enumerate(CHAINS):
        ref = (fkind[:, f] == 1) & frame_ok
        ref = ref if ref.any() else frame_ok
        bones.append(np.array([np.median(np.linalg.norm(b[ref], axis=1)) for b in _bones(local, c)]))
    observed = joint_angles(local, sign)
    contact = np.asarray(A.get('contact_active', np.zeros((len(t), 5), bool)), bool)
    lower, upper = limits_for(contact, t, p['contactRelaxRampS'])
    violation = np.where(observed < lower, observed - lower, np.where(observed > upper, observed - upper, 0.))
    violation = np.where(np.isfinite(observed), violation, np.nan)
    clamped = np.clip(observed, lower, upper)
    model = forward(local, sign, np.nan_to_num(clamped), bones)
    resid = np.stack([np.nanmax(np.linalg.norm(model[:, list(c[1:])] - local[:, list(c[1:])], axis=2), axis=1)
                      for c in CHAINS], 1) * 1000.
    tw_lim = np.array([p['twistAmbiguousDeg']['thumb' if f == 0 else 'finger'] for f in range(5)])
    ambiguous = usable & (np.abs(np.nan_to_num(observed[:, :, 2])) > tw_lim[None])
    good = usable & (resid <= p['residualMissingMm']) & ~ambiguous
    final = clamped.copy()
    akind = np.zeros((len(t), 5), np.int8); near = np.zeros((len(t), 5))
    for f in range(5):
        if not usable[:, f].any():
            continue
        final[:, f], akind[:, f], d = _interp_angles(t, clamped[:, f], good[:, f], p['angleRepairMaxGapS'],
                                                     p['angleEdgeHoldMaxS'])
        near[:, f] = np.where(good[:, f], 0., d)
    final = np.clip(final, lower, upper)     # limits are convex per DOF; a relaxed bound may end between anchors
    joints_local = forward(local, sign, np.nan_to_num(final), bones)
    joints_local[~frame_ok] = local[~frame_ok]
    flags = np.zeros((len(t), 5), np.int64)
    flags[usable & (violation != 0).any(2)] |= FLAG_BITS['joint_limit_clamped']
    flags[usable & ~good] |= FLAG_BITS['projection_residual_missing']
    flags[akind == 1] |= FLAG_BITS['angle_interpolated']
    flags[akind == 2] |= FLAG_BITS['angle_held']
    flags[(akind == 3) & usable] |= FLAG_BITS['angle_unrepaired']
    flags[akind == 4] |= FLAG_BITS['angle_bridged']
    flags[ambiguous] |= FLAG_BITS['twist_ambiguous']
    flags[contact] |= FLAG_BITS['distal_contact_relaxed']
    # world joints from the clean_v2 wrist; per-finger confidence and sigma degrade with the angle repair distance
    R = A['source_wrist_rotation_reference']; P = A['source_wrist_position_reference_m']
    hv = np.asarray(A['source_hand_valid'], bool)
    world = np.full_like(local, np.nan)
    world[hv] = np.einsum('nij,nkj->nki', R[hv], joints_local[hv]) + P[hv][:, None]
    conf = np.asarray(A['finger_confidence'], float).copy(); sig = np.asarray(A['finger_sigma_local_m'], float).copy()
    rep = (akind == 1) | (akind == 4); hold = akind == 2
    conf[rep] *= p['repairedScale'] * np.exp(-near[rep] / p['confidenceTauS'])
    conf[hold] *= p['heldScale'] * np.exp(-near[hold] / p['confidenceTauS'])
    sig[rep | hold] = sig[rep | hold] + near[rep | hold] * p['sigmaRateMps']
    jsig = np.asarray(A['joint_sigma_m'], float).copy(); jconf = np.asarray(A['joint_confidence'], float).copy()
    for f, c in enumerate(CHAINS):
        extra = np.where(rep[:, f] | hold[:, f], near[:, f] * p['sigmaRateMps'], 0.)
        jsig[:, list(c[1:])] = np.sqrt(jsig[:, list(c[1:])] ** 2 + extra[:, None] ** 2)
        scale = np.where(np.asarray(A['finger_confidence'])[:, f] > 0, conf[:, f] / np.maximum(np.asarray(A['finger_confidence'])[:, f], 1e-9), 0.)
        jconf[:, list(c[1:])] *= scale[:, None]
    A.update(
        pre_projection_hand_xyz_local_m=local.astype(np.float64), selected_hand_xyz_local_m=joints_local,
        source_joints_reference_m=world, finger_confidence=conf, finger_sigma_local_m=sig, joint_sigma_m=jsig,
        joint_confidence=jconf,
        finger_flags=np.asarray(A['finger_flags'], np.int64) | flags,
        frame_flags=np.asarray(A['frame_flags'], np.int64) | np.bitwise_or.reduce(flags, axis=1),
        hand_names=np.array([hand_side]), dof_names=np.array(DOF_NAMES), dof_joint_index=DOF_JOINT_INDEX.astype(np.int16),
        joint_names=np.array(JOINT_NAMES),
        joint_angles_deg=final[:, None].astype(np.float32),
        joint_angles_observed_deg=observed[:, None].astype(np.float32),
        joint_violation_deg=violation[:, None].astype(np.float32),
        joint_limit_lower_deg=lower[:, None].astype(np.float32), joint_limit_upper_deg=upper[:, None].astype(np.float32),
        projection_residual_mm=resid[:, None].astype(np.float32),
        joint_model_flags=flags[:, None], joint_angle_kind=akind[:, None],
        model_bone_lengths_m=np.array([np.r_[b, [np.nan] * (5 - len(b))] for b in bones])[None],
    )
    A['hand_confidence'] = np.where(frame_ok, conf.min(1), 0.)
    A['frame_confidence'] = A['hand_confidence'] * np.asarray(A['wrist_confidence'], float)
    report = dict(version=VERSION, palmarSide=sign_report, limitsDeg=LIMITS, contactDistalLowerDeg=CONTACT_DISTAL_LOWER,
                  residualMissingMm=p['residualMissingMm'], boneLengthsM={FINGERS[f]: bones[f].tolist() for f in range(5)},
                  reversal=reversal_counts(observed, final, lower, usable),
                  projection=dict(
                      clampedFingerFrames={FINGERS[f]: int((flags[:, f] & FLAG_BITS['joint_limit_clamped'] > 0).sum()) for f in range(5)},
                      clampedFramesByDof={f'{FINGERS[f]}.{DOF_NAMES[f][k]}': int((usable[:, f] & (violation[:, f, k] != 0)).sum())
                                          for f in range(5) for k in range(6) if (usable[:, f] & (violation[:, f, k] != 0)).any()},
                      residualMissingFingerFrames={FINGERS[f]: int((usable[:, f] & (resid[:, f] > p['residualMissingMm'])).sum()) for f in range(5)},
                      interpolatedFingerFrames={FINGERS[f]: int((akind[:, f] == 1).sum()) for f in range(5)},
                      bridgedFingerFrames={FINGERS[f]: int((akind[:, f] == 4).sum()) for f in range(5)},
                      twistAmbiguousFingerFrames={FINGERS[f]: int(ambiguous[:, f].sum()) for f in range(5)},
                      heldFingerFrames={FINGERS[f]: int((akind[:, f] == 2).sum()) for f in range(5)},
                      unrepairedFingerFrames={FINGERS[f]: int(((akind[:, f] == 3) & usable[:, f]).sum()) for f in range(5)},
                      residualMmMedian={FINGERS[f]: float(np.nanmedian(resid[usable[:, f], f])) if usable[:, f].any() else None for f in range(5)},
                      residualMmP95={FINGERS[f]: float(np.nanpercentile(resid[usable[:, f], f], 95)) if usable[:, f].any() else None for f in range(5)}),
                  dofNames=[list(x) for x in DOF_NAMES], handNames=[hand_side])
    return A, report


def reversal_counts(before, after, lower, usable):
    """Frames with a reversed (hyperextended beyond the lower limit) PIP / DIP / thumb MCP / IP joint, before (the
    clean_v2 angles) and after (clean_v3), per finger and joint, plus frames with any reversal."""
    out = dict(rule='flexion angle below its lower limit (backward bend); DIP / thumb IP lower relaxed in contact',
               before={}, after={}, framesAnyBefore=0, framesAnyAfter=0)
    anyb = np.zeros(len(before), bool); anya = np.zeros(len(before), bool)
    for f in range(5):
        for k in (MIDDLE_DOF, DISTAL_DOF):
            name = f'{FINGERS[f]}.{DOF_NAMES[f][k]}'
            b = usable[:, f] & (before[:, f, k] < lower[:, f, k] - 1e-6)
            a = usable[:, f] & (after[:, f, k] < lower[:, f, k] - 1e-6)
            out['before'][name] = int(b.sum()); out['after'][name] = int(a.sum())
            anyb |= b; anya |= a
    out['framesAnyBefore'], out['framesAnyAfter'] = int(anyb.sum()), int(anya.sum())
    return out


def publish(clip, job_id, arrays, report, delivery, grid, inputs, view=None, sidecars=None, bindings=None,
            receipt_fields=None):
    """clean_v2's publisher with the clean_v3 method id, schemas, pointer, parameters and flag bits."""
    return v2.publish_delivered(clip, job_id, arrays, report, delivery, grid, inputs, view=view, sidecars=sidecars,
                                bindings=bindings, receipt_fields=receipt_fields, method_id=METHOD_ID, schema=SCHEMA,
                                index_schema=INDEX_SCHEMA, pointer_name=POINTER,
                                parameters=dict(v2.PARAMS, jointModel=PARAMS), flag_bits=FLAG_BITS,
                                code=[Path(__file__).resolve()])
