"""02 S4 + touch v3 -- hand-object contact geometry (testing; owner: S4 + touch v3 thread).

Object independent: everything about the object comes from the 07 mesh (s4_object.ObjectModel). Provides
  * ObjectSDF: signed distance (m, negative inside) of the 07 mesh in its own frame, precomputed once on a grid
    (exact point-triangle distance + ray-parity inside test), trilinear lookup;
  * hand surface reading (03 hand-surface-30hz: 1024 points + normals per exposure, bone / touch-site labels);
  * contact_report(): per exposure, for an object trajectory, the hand-surface penetration depth and the distance of
    each in-contact touch site's anchor points to the object surface. Used both as a diagnostic of existing 02
    results and as the residuals of the v3 graph factors (s4v3_graph.py).
No 02 / 03 file is modified; 03 results are read only.
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
VIEWER = HERE.parent
ROOT = VIEWER.parents[2]
for p in (str(ROOT / 'code'), str(ROOT / 'scripts'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

SITES = tuple(f'{f}_{k}' for f in ('thumb', 'index', 'middle', 'ring', 'little') for k in (1, 2, 3))   # fallback only


def canon_site(name):
    """Site name for matching across layouts / versions: 'pinky' and 'little' are the same finger."""
    return str(name).replace('pinky', 'little')


def site_names(touch):
    """Touch site names in column order (any layout: old 15 sites, ~50 patches); SITES only without a touch port."""
    return [str(x) for x in touch['sites']] if touch is not None and touch.get('sites') is not None else list(SITES)


def _point_triangle_distance(P, A, B, C):
    """Unsigned distance of points P (n,3) to triangles (m,3) each -> (n,m). Ericson's closest-point regions."""
    ab, ac = B - A, C - A
    ap = P[:, None, :] - A[None]
    d1 = np.einsum('nmk,mk->nm', ap, ab)
    d2 = np.einsum('nmk,mk->nm', ap, ac)
    bp = P[:, None, :] - B[None]
    d3 = np.einsum('nmk,mk->nm', bp, ab)
    d4 = np.einsum('nmk,mk->nm', bp, ac)
    cp = P[:, None, :] - C[None]
    d5 = np.einsum('nmk,mk->nm', cp, ab)
    d6 = np.einsum('nmk,mk->nm', cp, ac)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    denom = np.where(np.abs(va + vb + vc) < 1e-18, 1e-18, va + vb + vc)
    v = vb / denom
    w = vc / denom
    Q = A[None] + v[..., None] * ab[None] + w[..., None] * ac[None]          # interior
    # edges / vertices
    def seg(X, Y, t):
        return X[None] + np.clip(t, 0, 1)[..., None] * (Y - X)[None]
    t_ab = d1 / np.where(np.abs(d1 - d3) < 1e-18, 1e-18, d1 - d3)
    t_ac = d2 / np.where(np.abs(d2 - d6) < 1e-18, 1e-18, d2 - d6)
    t_bc = (d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) < 1e-18, 1e-18, (d4 - d3) + (d5 - d6))
    region_a = (d1 <= 0) & (d2 <= 0)
    region_b = (d3 >= 0) & (d4 <= d3)
    region_c = (d6 >= 0) & (d5 <= d6)
    region_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    region_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    region_bc = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    for mask, val in ((region_bc, seg(B, C, t_bc)), (region_ac, seg(A, C, t_ac)), (region_ab, seg(A, B, t_ab)),
                      (region_c, np.broadcast_to(C[None], Q.shape)), (region_b, np.broadcast_to(B[None], Q.shape)),
                      (region_a, np.broadcast_to(A[None], Q.shape))):
        Q = np.where(mask[..., None], val, Q)
    return np.linalg.norm(P[:, None, :] - Q, axis=-1)


def _inside(P, A, B, C):
    """Inside test of a closed mesh by ray parity (independent of face orientation): majority of 3 skew rays."""
    votes = np.zeros(len(P), int)
    for d in (np.array([.8017, .5345, .2673]), np.array([-.3015, .9045, -.3015]), np.array([.2357, -.2357, -.9428])):
        e1, e2 = B - A, C - A
        h = np.cross(d, e2)
        det = np.einsum('mk,mk->m', e1, h)
        ok = np.abs(det) > 1e-14
        inv = np.where(ok, 1. / np.where(ok, det, 1.), 0.)
        s = P[:, None, :] - A[None]
        u = np.einsum('nmk,mk->nm', s, h) * inv
        q = np.cross(s, e1[None])
        v = (q @ d) * inv
        t = np.einsum('nmk,mk->nm', q, e2) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
        votes += hit.sum(1) % 2
    return votes >= 2


class ObjectSDF:
    """Signed distance of the 07 mesh (object frame; negative inside), grid precomputed once."""

    def __init__(self, V, F, symmetry_axis=None, step=.002, margin=.04, chunk=1024):
        """symmetry_axis (object frame) given -> the mesh is a surface of revolution and the field is computed
        once on the (r, z) half plane (exact for such a mesh, ~100x cheaper); otherwise on a 3D grid."""
        from scipy.interpolate import RegularGridInterpolator
        V, F = np.asarray(V, float), np.asarray(F, int)
        self.R_align = np.eye(3)
        if symmetry_axis is not None:
            from s4_object import _align_z
            self.R_align = _align_z(np.asarray(symmetry_axis, float))      # aligned z = symmetry axis
        Va = V @ self.R_align
        A, B, C = Va[F[:, 0]], Va[F[:, 1]], Va[F[:, 2]]
        self.axisymmetric = symmetry_axis is not None
        if self.axisymmetric:
            rmax = float(np.linalg.norm(Va[:, :2], axis=1).max())
            axes = [np.arange(0., rmax + margin + step, step),
                    np.arange(Va[:, 2].min() - margin, Va[:, 2].max() + margin + step, step)]
            RR, ZZ = np.meshgrid(*axes, indexing='ij')
            G = np.c_[RR.ravel(), np.zeros(RR.size), ZZ.ravel()]
        else:
            lo, hi = Va.min(0) - margin, Va.max(0) + margin
            axes = [np.arange(lo[k], hi[k] + step, step) for k in range(3)]
            G = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
        out = np.empty(len(G))
        for s in range(0, len(G), chunk):
            P = G[s:s + chunk]
            d = _point_triangle_distance(P, A, B, C).min(1)
            out[s:s + chunk] = np.where(_inside(P, A, B, C), -d, d)   # face orientation of the 07 mesh is not assumed
        self.lo = np.array([a[0] for a in axes])
        self.hi = np.array([a[-1] for a in axes])
        self.step, self.margin = step, margin
        self.grid = out.reshape([len(x) for x in axes])
        self._f = RegularGridInterpolator(axes, self.grid, bounds_error=False, fill_value=None)

    def __call__(self, P):
        """P (n,3) object frame -> signed distance (n,) (negative inside the material). Outside the grid the
        distance to the grid box is added (an upper-bound continuation, only used far from the object)."""
        P = np.asarray(P, float) @ self.R_align
        if self.axisymmetric:
            P = np.c_[np.linalg.norm(P[:, :2], axis=1), P[:, 2]]
        q = np.clip(P, self.lo, self.hi)
        return self._f(q) + np.linalg.norm(P - q, axis=-1)


def latest_hand_surface(seg_key, prefer=('human_emf_clean_v2', 'human_emf', 'human_sdk_raw30')):
    """Newest 03 hand surface of a segment for the first available 03 method in `prefer` (read only)."""
    base = _data_root.viewer_data() / 'computed' / seg_key / 'versions'
    for method in prefer:
        found = sorted(base.glob(f'*-03-{method}/hand-surface-30hz.npz'), key=lambda p: p.stat().st_mtime)
        if found:
            return found[-1], method
    return None, None


def load_hand_surface(path):
    z = np.load(path, allow_pickle=False)
    return dict(times=z['source_times_s'], points=z['surface_points_m'].astype(float), normals=z['surface_normals'].astype(float),
                valid=z['surface_valid'], bone=z['surface_bone'], site=z['surface_sensor_site'],
                site_ids=[str(x) for x in z['touch_site_ids']], anchor=z['touch_site_anchor_index'],
                anchor_w=z['touch_site_anchor_weight'], confidence=z['surface_confidence'], path=str(path))


def object_rotation(model, row):
    if row.get('rotation_reference') is not None:
        return np.asarray(row['rotation_reference'], float)
    return model.rotation(row['axis_reference'])


def to_object(points, center, R):
    """World points -> object frame of a pose (c, R world<-object)."""
    return (np.asarray(points) - np.asarray(center)) @ np.asarray(R)


def contact_report(model, sdf, rows, hand, touch_state, sites=SITES, contact_tol_m=.01):
    """Per exposure: penetration (max depth of hand-surface points inside the object, m), share of points inside,
    and for every touch site in contact (state 1) the distance of its anchor points to the object surface."""
    out = []
    for k, r in enumerate(rows):
        rec = dict(index=k, penetrationM=None, insideFraction=None, contactGapM={}, holdPhase=bool(r.get('holdPhase')))
        if not r.get('valid') or k >= len(hand['points']) or not hand['valid'][k].any():
            out.append(rec)
            continue
        R = object_rotation(model, r)
        v = hand['valid'][k]
        d = sdf(to_object(hand['points'][k][v], r['center_reference_m'], R))
        rec['penetrationM'] = float(max(0., -d.min()))
        rec['insideFraction'] = float((d < 0).mean())
        rec['nearFraction'] = float((d < contact_tol_m).mean())
        if touch_state is not None:
            hid = [canon_site(x) for x in hand['site_ids']]
            for j, name in enumerate(sites):
                if touch_state[k, j] != 1 or canon_site(name) not in hid:
                    continue
                s = hid.index(canon_site(name))
                idx = hand['anchor'][s]
                idx = idx[(idx >= 0) & hand['valid'][k][np.clip(idx, 0, None)]]
                if len(idx):
                    ds = sdf(to_object(hand['points'][k][idx], r['center_reference_m'], R))
                    rec['contactGapM'][name] = float(np.min(np.abs(ds)))
        out.append(rec)
    return out


def _runs(flags):
    out, start = [], None
    for i, f in enumerate(list(flags) + [False]):
        if f and start is None:
            start = i
        elif not f and start is not None:
            out.append((start, i - 1))
            start = None
    return out


def motion_metrics(rows, wrists, hold, measured):
    """02 evaluation measures: per hold run the spread of the object centre in the wrist frame (std, mm, and the
    axis spread in the wrist frame, deg); the jump at each re-acquisition (first measured exposure after an unmeasured
    run, mm / deg vs the previous output exposure); the largest frame-to-frame step inside unmeasured runs."""
    C = np.array([r['center_reference_m'] if r.get('valid') else [np.nan] * 3 for r in rows], float)
    A = np.array([r['axis_reference'] if r.get('valid') else [np.nan] * 3 for r in rows], float)
    def deg(a, b):
        return float(np.degrees(np.arccos(np.clip(abs(float(a @ b)), -1, 1))))
    spread = []
    for a, b in _runs(hold):
        loc, ax = [], []
        for k in range(a, b + 1):
            if wrists[k] is None or not np.isfinite(C[k]).all():
                continue
            R, t = np.asarray(wrists[k][0], float), np.asarray(wrists[k][1], float)
            loc.append(R.T @ (C[k] - t))
            ax.append(R.T @ A[k])
        if len(loc) >= 3:
            loc, ax = np.array(loc), np.array(ax)
            m = ax.mean(0) / np.linalg.norm(ax.mean(0))
            spread.append(dict(run=[a, b], posStdMm=float(np.linalg.norm(loc.std(0)) * 1e3),
                               axisSpreadDeg=float(np.median([deg(x, m) for x in ax]))))
    reacq, occl = [], []
    for a, b in _runs(~np.asarray(measured, bool)):
        if a == 0 or b + 1 >= len(rows):
            continue
        k = b + 1
        if np.isfinite(C[k]).all() and np.isfinite(C[b]).all():
            reacq.append(dict(at=k, jumpMm=float(np.linalg.norm(C[k] - C[b]) * 1e3), axisJumpDeg=deg(A[k], A[b])))
        steps = [float(np.linalg.norm(C[j + 1] - C[j]) * 1e3) for j in range(a - 1, b + 1)
                 if np.isfinite(C[j]).all() and np.isfinite(C[j + 1]).all()]
        if steps:
            occl.append(dict(run=[a, b], maxStepMm=max(steps)))
    axis_steps = [deg(A[j + 1], A[j]) for j in range(len(rows) - 1)
                  if hold[j] and hold[j + 1] and np.isfinite(A[j]).all() and np.isfinite(A[j + 1]).all()]
    return dict(holdSpread=spread,
                holdPosStdMmMax=max((s['posStdMm'] for s in spread), default=None),
                holdAxisSpreadDegMax=max((s['axisSpreadDeg'] for s in spread), default=None),
                reacquisitionJumpMmMax=max((r['jumpMm'] for r in reacq), default=None),
                reacquisitionAxisJumpDegMax=max((r['axisJumpDeg'] for r in reacq), default=None),
                occlusionMaxStepMm=max((o['maxStepMm'] for o in occl), default=None),
                holdAxisStepDegP95=float(np.percentile(axis_steps, 95)) if axis_steps else None)


def summarize(report, mask=None):
    sel = [r for k, r in enumerate(report) if r['penetrationM'] is not None and (mask is None or mask[k])]
    if not sel:
        return dict(n=0)
    pen = np.array([r['penetrationM'] for r in sel])
    gaps = np.array([g for r in sel for g in r['contactGapM'].values()])
    return dict(n=len(sel), penetrationMedianMm=float(np.median(pen) * 1e3), penetrationP90Mm=float(np.percentile(pen, 90) * 1e3),
                framesPenetrating5mm=int((pen > .005).sum()), insideFractionMean=float(np.mean([r['insideFraction'] for r in sel])),
                contactSiteSamples=int(len(gaps)),
                contactGapMedianMm=float(np.median(gaps) * 1e3) if len(gaps) else None,
                contactGapP90Mm=float(np.percentile(gaps, 90) * 1e3) if len(gaps) else None,
                contactWithin10mm=float((gaps < .01).mean()) if len(gaps) else None)
