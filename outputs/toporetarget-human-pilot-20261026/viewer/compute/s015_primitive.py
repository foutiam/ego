"""Node 1.5: primitive fits of a reconstructed (often partial, open-backed) mesh (2026-12-01).

A reconstruction usually sees only part of the object (e.g. two sides and one end of a carton). Its principal-axis
extents are then skewed, because the principal axes of an L-shaped surface do not follow the object's faces. A robust
fit of a simple primitive to the observed surface gives the object's size instead:
  box     -- oriented box (centre, rotation, three half sizes)
  frustum -- axisymmetric truncated cone (centre, axis, bottom / top radius, height), cups and bottles
  ellipsoid -- oriented ellipsoid (centre, rotation, three radii), fruit-like shapes
Residuals are unsigned point-to-surface distances of area samples of the mesh. A low residual means the primitive
explains the observed surface; dimensions along unobserved directions are only bounded by the observed faces.
This is a measurement: the reconstructed mesh, its hash and every gate stay unchanged.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

CLIP_M = 0.02          # residuals clipped at 2 cm (strays and finger fringes)
F_SCALE_M = 0.002      # soft-L1 scale
GOOD = dict(median_mm=1.5, p90_mm=4.0)


def box_distance(L, half):
    """Signed distance of object-frame points L to an axis-aligned box of half sizes half."""
    q = np.abs(L) - half
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)


def _frames(S):
    c0 = S.mean(0)
    U = np.linalg.svd(S - c0, full_matrices=False)[2]
    out = []
    for order in ((1, 2, 0), (2, 1, 0), (0, 2, 1), (0, 1, 2)):
        R = U[list(order)].copy()
        if np.linalg.det(R) < 0:
            R[0] *= -1
        out.append(R)
    return c0, out


def fit_box(S):
    c0, frames = _frames(S)
    best = None
    for R0 in frames:
        L0 = (S - c0) @ R0.T
        h0 = np.maximum((np.percentile(L0, 99, 0) - np.percentile(L0, 1, 0)) / 2, 1e-3)
        x0 = np.r_[Rot.from_matrix(R0).as_rotvec(), c0, h0]

        def res(x):
            L = (S - x[3:6]) @ Rot.from_rotvec(x[:3]).as_matrix().T
            return np.clip(box_distance(L, np.abs(x[6:9])), -CLIP_M, CLIP_M)
        r = least_squares(res, x0, loss='soft_l1', f_scale=F_SCALE_M)
        if best is None or r.cost < best[0].cost:
            best = (r, res)
    r, res = best
    x = r.x
    R = Rot.from_rotvec(x[:3]).as_matrix()
    half = np.abs(x[6:9])
    order = np.argsort(-half)
    return dict(kind='box', dimsM=(2 * half[order]).tolist(), centreM=x[3:6].tolist(),
                axes=R[order].tolist(), residual=np.abs(res(x)))


def _frustum_distance(S, c, a, rb, rt, h):
    v = S - c
    z = v @ a
    r = np.linalg.norm(v - np.outer(z, a), axis=1)
    # 2-D profile in (r, z): bottom cap z=-h/2 (0..rb), side (rb,-h/2)-(rt,h/2), top cap z=+h/2 (0..rt)
    P = np.c_[r, z]
    segs = [((0, -h / 2), (rb, -h / 2)), ((rb, -h / 2), (rt, h / 2)), ((rt, h / 2), (0, h / 2))]
    d = np.full(len(S), np.inf)
    for p0, p1 in segs:
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        e = p1 - p0
        t = np.clip(((P - p0) @ e) / max(e @ e, 1e-12), 0, 1)
        d = np.minimum(d, np.linalg.norm(P - (p0 + np.outer(t, e)), axis=1))
    return d


def fit_frustum(S):
    c0, frames = _frames(S)
    best = None
    U = np.linalg.svd(S - c0, full_matrices=False)[2]
    for a0 in U:
        for sgn in (1, -1):
            a0s = a0 * sgn
            z = (S - c0) @ a0s
            rr = np.linalg.norm((S - c0) - np.outer(z, a0s), axis=1)
            h0 = max(np.percentile(z, 99) - np.percentile(z, 1), 1e-3)
            r0 = max(np.percentile(rr, 90), 1e-3)
            x0 = np.r_[c0, a0s, r0, r0, h0]

            def res(x):
                a = x[3:6] / max(np.linalg.norm(x[3:6]), 1e-9)
                return np.clip(_frustum_distance(S, x[:3], a, abs(x[6]), abs(x[7]), abs(x[8])), 0, CLIP_M)
            r = least_squares(res, x0, loss='soft_l1', f_scale=F_SCALE_M)
            if best is None or r.cost < best[0].cost:
                best = (r, res)
    r, res = best
    x = r.x
    a = x[3:6] / np.linalg.norm(x[3:6])
    rb, rt, h = abs(x[6]), abs(x[7]), abs(x[8])
    if rt < rb:                                   # axis from the narrow end to the wide end
        a, rb, rt = -a, rt, rb
    return dict(kind='frustum', dimsM=[2 * rt, 2 * rb, h], dimsLabel=['top diameter', 'bottom diameter', 'height'],
                centreM=x[:3].tolist(), axis=a.tolist(), residual=res(x))


def ellipsoid_distance(L, radii):
    """Approximate unsigned distance of object-frame points to an axis-aligned ellipsoid (radial projection)."""
    s = np.linalg.norm(L / radii, axis=1)
    return np.linalg.norm(L, axis=1) * np.abs(1 - 1 / np.maximum(s, 1e-9))


def fit_ellipsoid(S):
    """Fruit-like shapes (apple, orange, pear, egg): oriented ellipsoid (centre, rotation, three radii)."""
    c0, frames = _frames(S)
    best = None
    for R0 in frames[:2]:
        L0 = (S - c0) @ R0.T
        r0 = np.maximum((np.percentile(L0, 99, 0) - np.percentile(L0, 1, 0)) / 2, 1e-3)
        x0 = np.r_[Rot.from_matrix(R0).as_rotvec(), c0, r0]

        def res(x):
            L = (S - x[3:6]) @ Rot.from_rotvec(x[:3]).as_matrix().T
            return np.clip(ellipsoid_distance(L, np.maximum(np.abs(x[6:9]), 1e-4)), 0, CLIP_M)
        r = least_squares(res, x0, loss='soft_l1', f_scale=F_SCALE_M)
        if best is None or r.cost < best[0].cost:
            best = (r, res)
    r, res = best
    x = r.x
    R = Rot.from_rotvec(x[:3]).as_matrix()
    rad = np.abs(x[6:9])
    order = np.argsort(-rad)
    return dict(kind='ellipsoid', dimsM=(2 * rad[order]).tolist(), centreM=x[3:6].tolist(), axes=R[order].tolist(),
                residual=res(x))


KINDS = ('box', 'frustum', 'ellipsoid')


def summarise(fit):
    d = np.abs(fit.pop('residual')) * 1000
    fit.update(residualMedianMm=round(float(np.median(d)), 2), residualP90Mm=round(float(np.percentile(d, 90)), 2),
               dimsM=[round(float(v), 4) for v in fit['dimsM']])
    fit['good'] = bool(fit['residualMedianMm'] <= GOOD['median_mm'] and fit['residualP90Mm'] <= GOOD['p90_mm'])
    return fit


def fit_primitives(mesh, samples=6000, seed=0):
    """{box: {...}, frustum: {...}, best: 'box'|'frustum'|None, rule} for a trimesh mesh (metres)."""
    import trimesh
    S = trimesh.sample.sample_surface(mesh, samples, seed=seed)[0] if len(mesh.faces) else np.asarray(mesh.vertices)
    out = dict(box=summarise(fit_box(S)), frustum=summarise(fit_frustum(S)), ellipsoid=summarise(fit_ellipsoid(S)))
    good = [k for k in KINDS if out[k]['good']]
    out['best'] = min(good, key=lambda k: out[k]['residualMedianMm']) if good else None
    out['rule'] = dict(samples=samples, clipM=CLIP_M, fScaleM=F_SCALE_M, good=GOOD,
                       note='measurement of the observed surface; unobserved sides are bounded only by observed faces')
    return out


def symmetry_block(kind, axes=None, axis=None, source='primitive_fit', visual='plain'):
    """Descriptor symmetry (2026-12-01, read by 02): legacy axisymmetric/local_axis kept, plus
    kind continuous_axis | discrete | none, axis (continuous), rotations (discrete, identity first), source, visual.
    A plain box or ellipsoid: identity + 180 deg about each of its three axes; a frustum: continuous about its axis."""
    if kind == 'continuous_axis':
        a = np.asarray(axis, float)
        a = (a / np.linalg.norm(a)).tolist()
        return dict(axisymmetric=True, local_axis=a, kind=kind, axis=a, source=source, visual=visual)
    if kind == 'discrete':
        A = np.eye(3) if axes is None else np.asarray(axes, float)
        rots = [np.eye(3)] + [2 * np.outer(a, a) / (a @ a) - np.eye(3) for a in A]
        return dict(axisymmetric=False, kind=kind, rotations=[np.round(R, 9).tolist() for R in rots], source=source,
                    visual=visual)
    return dict(axisymmetric=False, kind='none', source=source, visual=visual)
