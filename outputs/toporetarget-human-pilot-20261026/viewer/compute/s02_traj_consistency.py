"""Trajectory consistency of a 02 object track (prototype 2026-11-30, for S4 + touch v3; numpy / scipy only).

A pose is only as trustworthy as the motion around it: a frame, a short run of frames or a few scattered short runs
that leave the motion path and come back (transients) are not credible even when each frame's image evidence looks
fine. This module smooths the whole output path with a robust Kalman + RTS smoother and scores every exposure by how
well it fits the path.

  * Model: constant velocity per coordinate (centre, m; symmetry axis as a unit vector, sign-aligned along the
    track), white-acceleration process noise set per phase -- rest (holdMode 'rest', no hold), hold (holdPhase),
    free (carried / moved without a confirmed hold) -- and raised around contact events (holdPhase changes,
    bracket pickup / release) so real fast motions are not called transients.
  * Measurement noise: the row's positionUncertaintyM / orientationUncertaintyDeg (floors 3 mm / 1 deg).
  * Forward filter with an innovation chi-square gate (gated frames do not pull the path), then RTS smoothing.
  * Residual r = max(position residual / expected, axis-angle residual / expected), expected = sqrt(sigma_meas^2 +
    smoothed variance).
  * Transients: frames with r above max(r_abs, median + n_mad * 1.4826 * MAD) (Hampel), grouped into runs (gaps of
    at most `merge_gap` frames joined); each run reports start / end exposure and time, peak position / angle
    deviation and length.
  * c_traj = 1 / sqrt(1 + (r / k)^2); inside a transient run (extended by `extend` frames each side) every frame
    takes the run's lowest value; then x (1 - density_weight x local transient density within +-density_s).

  consistency(rows, brackets=None, **params) -> dict(cTraj (n,), residual (n,), transients [...], params)
The caller multiplies its per-exposure confidence by cTraj (measured frames too).
"""
import numpy as np
from scipy.stats import chi2

PARAMS = dict(q_pos=dict(rest=.02, hold=1.0, free=3.0),          # m/s^2 white acceleration
              q_ang=dict(rest=.3, hold=15., free=30.),             # rad/s^2 (axis vector components)
              event_s=.3, event_gain=4.,                           # around contact events
              sp_floor=.003, so_floor_deg=1., gate_p=.999,
              r_abs=3., n_mad=4., merge_gap=1, extend=3, k=3., density_s=.5, density_weight=.5)


def _phase(rows):
    out = []
    for r in rows:
        if r.get('holdPhase'):
            out.append('hold')
        elif r.get('holdMode') == 'rest':
            out.append('rest')
        else:
            out.append('free')
    return out


def _event_mask(t, rows, brackets, s):
    hold = np.array([bool(r.get('holdPhase')) for r in rows])
    ev = np.zeros(len(t), bool)
    times = list(t[1:][np.diff(hold.astype(int)) != 0])
    for b in brackets or []:
        for key in ('pickup', 'release'):
            if b.get(key) is not None and 0 <= int(b[key]) < len(t):
                times.append(t[int(b[key])])
    for te in times:
        ev |= np.abs(t - te) <= s
    return ev


def _rts(t, Z, R, q, gate):
    """Independent CV Kalman per column of Z (n, d) with a joint chi-square gate; returns smoothed positions,
    their variances (n, d) and the gated mask."""
    n, d = Z.shape
    x = np.zeros((n, d, 2)); P = np.zeros((n, d, 2, 2))
    xp = np.zeros_like(x); Pp = np.zeros_like(P)
    gated = np.zeros(n, bool)
    xk = np.stack([Z[0], np.zeros(d)], -1)
    Pk = np.tile(np.diag([R[0].mean(), 1.]), (d, 1, 1))
    for i in range(n):
        if i:
            dt = max(t[i] - t[i - 1], 1e-3)
            F = np.array([[1, dt], [0, 1]])
            Q = q[i] ** 2 * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
            xk = xk @ F.T
            Pk = F @ Pk @ F.T + Q
        xp[i], Pp[i] = xk, Pk
        if np.isfinite(Z[i]).all():
            S = Pk[:, 0, 0] + R[i]
            nu = Z[i] - xk[:, 0]
            if float((nu ** 2 / S).sum()) > gate:
                gated[i] = True
            else:
                K = Pk[:, :, 0] / S[:, None]
                xk = xk + K * nu[:, None]
                Pk = Pk - K[:, :, None] * Pk[:, 0, :][:, None, :]
        x[i], P[i] = xk, Pk
    xs, Ps = x.copy(), P.copy()
    for i in range(n - 2, -1, -1):
        dt = max(t[i + 1] - t[i], 1e-3)
        F = np.array([[1, dt], [0, 1]])
        for j in range(d):
            C = P[i, j] @ F.T @ np.linalg.inv(Pp[i + 1, j])
            xs[i, j] = x[i, j] + C @ (xs[i + 1, j] - xp[i + 1, j])
            Ps[i, j] = P[i, j] + C @ (Ps[i + 1, j] - Pp[i + 1, j]) @ C.T
    return xs[:, :, 0], Ps[:, :, 0, 0], gated


def consistency(rows, brackets=None, **params):
    p = dict(PARAMS, **params)
    n = len(rows)
    t = np.array([float(r['time_s']) for r in rows])
    valid = np.array([bool(r.get('valid')) and r.get('center_reference_m') is not None for r in rows])
    C = np.array([r['center_reference_m'] if v else [np.nan] * 3 for r, v in zip(rows, valid)], float)
    A = np.array([r['axis_reference'] if v and r.get('axis_reference') is not None else [np.nan] * 3
                  for r, v in zip(rows, valid)], float)
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    last = None
    for i in range(n):                                   # symmetric object: keep the axis sign continuous
        if np.isfinite(A[i]).all():
            if last is not None and A[i] @ last < 0:
                A[i] = -A[i]
            last = A[i]
    sp = np.array([max(float(r.get('positionUncertaintyM') or p['sp_floor']), p['sp_floor']) for r in rows])
    so = np.radians(np.array([max(float(r.get('orientationUncertaintyDeg') or p['so_floor_deg']), p['so_floor_deg']) for r in rows]))
    ph = _phase(rows)
    ev = _event_mask(t, rows, brackets, p['event_s'])
    gain = np.where(ev, p['event_gain'], 1.)
    qp = np.array([p['q_pos'][x] for x in ph]) * gain
    qa = np.array([p['q_ang'][x] for x in ph]) * gain
    gate = chi2.ppf(p['gate_p'], 3)
    Cs, Pc, g1 = _rts(t, C, np.repeat(sp[:, None] ** 2, 3, 1), qp, gate)
    As, Pa, g2 = _rts(t, A, np.repeat(so[:, None] ** 2, 3, 1), qa, gate)
    As /= np.linalg.norm(As, axis=1, keepdims=True)
    dpos = np.linalg.norm(C - Cs, axis=1)
    dang = np.arccos(np.clip(np.einsum('ij,ij->i', A, As), -1, 1))
    rp = dpos / np.sqrt(sp ** 2 + Pc.mean(1))
    ra = dang / np.sqrt(so ** 2 + Pa.mean(1))
    r = np.where(valid, np.fmax(rp, ra), np.nan)
    med = np.nanmedian(r); mad = 1.4826 * np.nanmedian(np.abs(r - med))
    thr = max(p['r_abs'], med + p['n_mad'] * mad)
    flag = np.nan_to_num(r) > thr
    runs, i = [], 0
    while i < n:
        if flag[i]:
            j = i
            while j + 1 < n and (flag[j + 1] or (j + 2 < n and flag[j + 2] and p['merge_gap'] >= 1)):
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    c = np.where(valid, 1. / np.sqrt(1. + (np.nan_to_num(r) / p['k']) ** 2), 1.)
    transients = []
    for a, b in runs:
        lo, hi = max(0, a - p['extend']), min(n - 1, b + p['extend'])
        cmin = float(c[a:b + 1].min())
        c[lo:hi + 1] = np.minimum(c[lo:hi + 1], cmin)
        transients.append(dict(start=int(a), end=int(b), startS=round(float(t[a]), 3), endS=round(float(t[b]), 3),
                               frames=int(b - a + 1), peakPosCm=round(float(np.nanmax(dpos[a:b + 1])) * 100, 1),
                               peakAngDeg=round(float(np.degrees(np.nanmax(dang[a:b + 1]))), 1),
                               peakResidual=round(float(np.nanmax(r[a:b + 1])), 1), cMin=round(cmin, 3),
                               phase=max(set(ph[a:b + 1]), key=ph[a:b + 1].count)))
    dens = np.array([flag[np.abs(t - t[i]) <= p['density_s']].mean() for i in range(n)])
    c = c * (1. - p['density_weight'] * dens)
    return dict(cTraj=np.round(c, 4), residual=np.round(np.nan_to_num(r), 3), positionDevM=np.round(np.nan_to_num(dpos), 4),
                axisDevDeg=np.round(np.degrees(np.nan_to_num(dang)), 2), transients=transients,
                threshold=round(float(thr), 2), smoothedCenter=Cs, smoothedAxis=As, phase=ph, events=ev,
                gated=int((g1 | g2).sum()), params=p)
