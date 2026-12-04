"""03 contact method 'hmm-v1' (owner: 03; offline trial 2026-11-30, not yet used for publication).

Per finger region and per block, a two-state (contact / no contact) hidden Markov model gives a per-receipt contact
probability from three features:
  * z      signal-to-noise: amplitude above the recording rest after removing the bend component, / rest noise sigma;
  * area   size of the largest 4-connected patch of finger-PAD cells over rest + 4 noise (front blocks of the distal
           and middle segments; thumb: distal and proximal), not a whole row;
  * stop   finger closure speed |d(sum of the finger's flexion angles)/dt| from 03 tip_ik: closing stops on contact.
Bend component: on no-contact receipts each pressure cell is regressed on its finger's three flexion angles (tip_ik
joint_angles_deg: thumb cmc / mcp / ip flex, fingers mcp / pip / dip flex); the fitted change from the quiet reference
angles is subtracted from the cell before the features. Emissions: per-state histograms of the three features estimated on the recording from the threshold
method's certain labels (fit_emissions; fixed documented densities `llr` when none are given); the per-receipt log-likelihood ratio is scaled by LLR_SCALE (neighbouring receipts are not independent) and
decoded by forward-backward with dwell-time transitions. States: p >= P_HI -> 1, p <= P_LO -> 0, else -1 (uncertain;
downstream applies no contact constraint for -1 and weights contact constraints by p).
"""
from __future__ import annotations

import numpy as np

VERSION = 'hand03-contact-hmm-1'
P_HI, P_LO = .8, .2
LLR_SCALE = .35
DWELL_CONTACT_S, DWELL_NONE_S, PRIOR_CONTACT = 1.0, 1.5, .2
Z_CONTACT_MU, Z_CONTACT_SD, Z_NONE_SCALE = np.log(12.), .7, 1.5
AREA_NONE_MEAN, AREA_CONTACT_MEAN = .3, 5.
STOP_CONTACT_MEAN, STOP_NONE_MEAN = 25., 80.
LLR_CLIP = 6.
FLEX_DOF = (0, 3, 5)                       # thumb: cmc / mcp / ip flex; fingers: mcp / pip / dip flex
FINGER_INDEX = dict(thumb=0, index=1, middle=2, ring=3, little=4)
PAD_SEGMENTS = dict(thumb=('distal', 'proximal'), finger=('distal', 'middle'))


# ----------------------------------------------------------------------------- bend component
def flex_at(times, hand_t, flex):
    """(n, 5, 3) flexion angles (deg) at the receipt times, linearly interpolated from the 03 hand frames."""
    out = np.full((len(times), 5, 3), np.nan)
    ok = np.isfinite(flex).all(axis=(1, 2))
    if ok.sum() < 2:
        return out
    for f in range(5):
        for k in range(3):
            out[:, f, k] = np.interp(times, hand_t[ok], flex[ok, f, k], left=np.nan, right=np.nan)
    return out


def fit_bend(samples, cells_of_finger, min_samples=200, ridge=1.):
    """Per byte (6..465) bend coefficients from no-contact receipts. samples: list of (above (n, 460) counts above
    rest for bytes 6..465, flex (n, 5, 3), quiet (n, 5) bool no-contact per finger). Returns {byte: dict(finger, ref
    (3,), coef (3,), r2)} for the cells of each finger region."""
    out = {}
    for f, cells in cells_of_finger.items():
        fi = FINGER_INDEX[f]
        X = []; Y = []
        for above, flex, quiet in samples:
            sel = quiet[:, fi] & np.isfinite(flex[:, fi]).all(1)
            if sel.any():
                X.append(flex[sel, fi]); Y.append(above[sel][:, [b - 6 for b in cells]])
        if not X:
            continue
        X = np.concatenate(X); Y = np.concatenate(Y)
        if len(X) < min_samples:
            continue
        ref = np.median(X, 0); Xc = X - ref
        A = Xc.T @ Xc + ridge * np.eye(3)
        Yc = Y - Y.mean(0)
        coef = np.linalg.solve(A, Xc.T @ Yc)                     # (3, cells)
        pred = Xc @ coef
        var = (Yc ** 2).sum(0)
        r2 = np.where(var > len(Yc) * .25, 1 - ((Yc - pred) ** 2).sum(0) / np.maximum(var, 1e-9), 0.)   # constant cells: 0
        for j, b in enumerate(cells):
            out[int(b)] = dict(finger=f, ref=ref, coef=coef[:, j], r2=float(r2[j]))
    return out


def remove_bend(above, offsets, flex, bend):
    """above (n, C) counts above rest for `offsets`; subtracts coef . (flex - ref) of each cell's finger."""
    out = np.array(above, float, copy=True)
    for j, b in enumerate(offsets):
        m = bend.get(int(b))
        if m is None:
            continue
        x = flex[:, FINGER_INDEX[m['finger']]] - m['ref']
        comp = np.nan_to_num(x @ m['coef'])
        out[:, j] -= comp
    return out


# ----------------------------------------------------------------------------- features
def largest_patch(over, rc):
    """(n,) size of the largest 4-connected patch of True cells; over (n, k), rc (k, 2) grid row / column."""
    rc = np.asarray(rc, int)
    idx = {(int(r), int(c)): j for j, (r, c) in enumerate(rc)}
    nb = [[idx[(r + dr, c + dc)] for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)) if (r + dr, c + dc) in idx] for r, c in rc]
    out = np.zeros(len(over), np.int16)
    for i in np.flatnonzero(over.any(1)):
        on = over[i]; seen = np.zeros(len(rc), bool); best = 0
        for s in np.flatnonzero(on):
            if seen[s]:
                continue
            stack = [s]; seen[s] = True; size = 0
            while stack:
                u = stack.pop(); size += 1
                for v in nb[u]:
                    if on[v] and not seen[v]:
                        seen[v] = True; stack.append(v)
            best = max(best, size)
        out[i] = best
    return out


def closure_speed(t, flex_f):
    """(n,) |d(sum of the 3 flexion angles)/dt| deg/s, 0.1 s centred median of the angle sum first."""
    from hand03_touch_fast import centred_median
    s = np.nansum(flex_f, axis=1)
    s = centred_median(t, s, .1)
    v = np.gradient(s, t)
    return np.abs(np.nan_to_num(v, nan=0.))


# ----------------------------------------------------------------------------- model
def llr(z, area, stop):
    """Per-receipt log-likelihood ratio contact vs no contact (fixed densities, see the module doc)."""
    z = np.maximum(np.asarray(z, float), 1e-3)
    lz1 = -np.log(z * Z_CONTACT_SD * np.sqrt(2 * np.pi)) - .5 * ((np.log(z) - Z_CONTACT_MU) / Z_CONTACT_SD) ** 2
    lz0 = np.log(np.sqrt(2 / np.pi) / Z_NONE_SCALE) - .5 * (z / Z_NONE_SCALE) ** 2
    a = np.asarray(area, float)
    q0, q1 = AREA_NONE_MEAN / (1 + AREA_NONE_MEAN), AREA_CONTACT_MEAN / (1 + AREA_CONTACT_MEAN)
    la = (np.log(1 - q1) + a * np.log(q1)) - (np.log(1 - q0) + a * np.log(q0))
    sp = np.asarray(stop, float)
    ls = (-np.log(STOP_CONTACT_MEAN) - sp / STOP_CONTACT_MEAN) - (-np.log(STOP_NONE_MEAN) - sp / STOP_NONE_MEAN)
    ls = np.where(np.isfinite(ls), np.clip(ls, -1., 1.), 0.)          # no hand angles: the stop feature is neutral
    return np.clip(LLR_SCALE * (np.clip(lz1 - lz0, -LLR_CLIP, LLR_CLIP) + np.clip(la, -LLR_CLIP, LLR_CLIP) + ls), -LLR_CLIP, LLR_CLIP)


def posterior(t, l, known=None):
    """Forward-backward contact probability; l = per-receipt LLR, known = valid receipts (False -> no evidence)."""
    n = len(t)
    if known is not None:
        l = np.where(known, l, 0.)
    dt = np.r_[np.median(np.diff(t)) if n > 1 else .016, np.diff(t)]
    p01 = 1 - np.exp(-dt / DWELL_NONE_S); p10 = 1 - np.exp(-dt / DWELL_CONTACT_S)
    a = np.zeros((n, 2)); b = np.zeros((n, 2))
    e1 = 1 / (1 + np.exp(-l))                     # normalised emission weights (ratio is what matters)
    em = np.column_stack([1 - e1, e1])
    prev = np.array([1 - PRIOR_CONTACT, PRIOR_CONTACT])
    for i in range(n):
        T = np.array([[1 - p01[i], p01[i]], [p10[i], 1 - p10[i]]])
        prev = (prev @ T) * em[i]; prev /= prev.sum(); a[i] = prev
    nxt = np.ones(2)
    for i in range(n - 1, -1, -1):
        b[i] = nxt
        T = np.array([[1 - p01[i], p01[i]], [p10[i], 1 - p10[i]]])
        nxt = T @ (em[i] * nxt); nxt /= nxt.sum()
    post = a * b
    return post[:, 1] / post.sum(1)


def tri_state(p, known=None):
    st = np.where(p >= P_HI, 1, np.where(p <= P_LO, 0, -1)).astype(np.int8)
    if known is not None:
        st[~known] = -1
    return st


def spans(t, p, known=None):
    """Contact runs (p >= P_HI) with onset window [first p > P_LO before, first p >= P_HI] and end window
    [last p >= P_HI, first p <= P_LO after]."""
    out = []; hi = p >= P_HI; n = len(p); i = 0
    while i < n:
        if hi[i]:
            e = i
            while e < n and hi[e]:
                e += 1
            o = i
            while o - 1 >= 0 and p[o - 1] > P_LO:
                o -= 1
            r = e - 1
            while r + 1 < n and p[r + 1] > P_LO:
                r += 1
            out.append(dict(onsetEarliestS=float(t[o]), onsetLatestS=float(t[i]), endEarliestS=float(t[e - 1]),
                            endLatestS=float(t[r]), peakP=float(p[i:e].max()), durationS=float(t[e - 1] - t[i])))
            i = e
        else:
            i += 1
    return out


# ----------------------------------------------------------------------------- emissions estimated from the recording
Z_BINS = np.r_[0., .5, 1., 1.5, 2., 2.5, 3., 4., 5., 6., 8., 10., 12., 16., 24., 40., np.inf]
AREA_BINS = np.r_[0., 1., 2., 3., 4., 6., 8., 12., np.inf]
STOP_BINS = np.r_[0., 5., 10., 20., 40., 80., 160., np.inf]


def fit_emissions(feats, labels, alpha=1.):
    """Histogram emissions per state from receipts labelled by the threshold method's certain states (1 contact,
    0 none; -1 ignored). feats: dict(z, area, stop) arrays; returns {feature: (bins, log p0, log p1)}."""
    out = {}
    lab = np.asarray(labels)
    for name, bins in (('z', Z_BINS), ('area', AREA_BINS), ('stop', STOP_BINS)):
        x = np.asarray(feats[name], float)
        ok = np.isfinite(x)
        h0 = np.histogram(x[ok & (lab == 0)], bins)[0] + alpha
        h1 = np.histogram(x[ok & (lab == 1)], bins)[0] + alpha
        out[name] = (bins, np.log(h0 / h0.sum()), np.log(h1 / h1.sum()), int((ok & (lab == 0)).sum()), int((ok & (lab == 1)).sum()))
    return out


def llr_fitted(z, area, stop, emis):
    total = 0.
    for name, x in (('z', z), ('area', area), ('stop', stop)):
        bins, l0, l1 = emis[name][:3]
        x = np.asarray(x, float)
        k = np.clip(np.searchsorted(bins, np.nan_to_num(x, nan=-1.), side='right') - 1, 0, len(l0) - 1)
        part = np.clip(l1[k] - l0[k], -LLR_CLIP, LLR_CLIP)
        total = total + np.where(np.isfinite(x), part, 0.)
    return np.clip(LLR_SCALE * total, -LLR_CLIP, LLR_CLIP)
