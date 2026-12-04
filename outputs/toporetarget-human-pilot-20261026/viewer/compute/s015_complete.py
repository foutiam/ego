"""Node 1.5: close the unobserved back of a reconstructed model, checked without ground truth (2026-12-01).

A reconstruction only sees part of an object (hands, table, viewpoints). Completion proposes closed candidates in the
reconstruction's own object frame (so its Point2Pose poses still apply):
  box / frustum / ellipsoid  -- the primitive fitted to the observed surface (s015_primitive), when it fits well
  hull                       -- the convex hull of the observed surface (any shape; the fallback)
and accepts a candidate only if BOTH ground-truth-free checks pass:
  data       the observed surface lies on or inside the candidate (outsideFraction: share of observed surface points
             more than 3 mm outside it) -> catches a candidate that is too SMALL
  free space ego frames did not see through it (s015_freespace carvedFraction, as the excess over the open
             reconstruction's own value, which carries the pose / depth noise of the clip) -> catches one too LARGE
Candidates are tried in order of primitive residual, then the hull. The accepted one is written to the 06 library as
<recModelId>-<kind> (watertight, dense surface); nothing is bound. Calibrated on two cartons with known size
(131 x 53 x 37.5 mm): the fitted box and a GT-sized box pass (carved <= 1.2 %); the same box 5 mm larger is carved
13-25 % and rejected; 5 mm smaller leaves observed surface outside it and is rejected by the data check.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

RULE = dict(outside_tol_m=0.003, max_outside_fraction=0.05, max_carved_excess=0.03, max_carved=0.05,
            min_checked_fraction=0.8, max_size_ratio=1.5, size_margin_m=0.01, spacing_m=0.004, data_samples=4000)


# ---------- candidate meshes (closed, dense, object frame) ----------

def _box(fit, spacing):
    from s7_box_mesh import box_mesh
    import trimesh
    ax = np.asarray(fit['axes'], float)
    if np.linalg.det(ax) < 0:
        ax[2] *= -1                                     # mirror symmetric: keep a proper rotation
    V, F = box_mesh(*fit['dimsM'], spacing=spacing)
    return trimesh.Trimesh(V @ ax + np.asarray(fit['centreM']), F, process=False)


def _ellipsoid(fit, spacing):
    import trimesh
    ax = np.asarray(fit['axes'], float)
    if np.linalg.det(ax) < 0:
        ax[2] *= -1
    s = trimesh.creation.icosphere(subdivisions=4)
    V = np.asarray(s.vertices) * (np.asarray(fit['dimsM']) / 2)
    return trimesh.Trimesh(V @ ax + np.asarray(fit['centreM']), np.asarray(s.faces), process=False)


def _frustum(fit, spacing):
    import trimesh
    dt, db, h = fit['dimsM']
    rt, rb = dt / 2, db / 2
    seg = max(32, int(np.ceil(np.pi * max(dt, db) / spacing)))
    rings = max(2, int(np.ceil(h / spacing)) + 1)
    ang = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    V, F = [[0., 0., -h / 2]], []
    for i in range(rings):
        t = i / (rings - 1)
        r, z = rb + (rt - rb) * t, -h / 2 + h * t
        V += [[r * np.cos(a), r * np.sin(a), z] for a in ang]
    V.append([0., 0., h / 2])
    top = len(V) - 1
    ring = lambda i, j: 1 + i * seg + j % seg
    for j in range(seg):
        F.append([0, ring(0, j + 1), ring(0, j)])
        F.append([top, ring(rings - 1, j), ring(rings - 1, j + 1)])
        for i in range(rings - 1):
            F.append([ring(i, j), ring(i, j + 1), ring(i + 1, j + 1)])
            F.append([ring(i, j), ring(i + 1, j + 1), ring(i + 1, j)])
    m = trimesh.Trimesh(np.asarray(V), np.asarray(F), process=False)
    m.fix_normals()
    a = np.asarray(fit['axis'], float)                  # local +z (bottom -> top) -> fitted axis
    from s4_object import _align_z
    R = _align_z(a)
    m.vertices = np.asarray(m.vertices) @ R.T + np.asarray(fit['centreM'])
    return m


def _hull(mesh, spacing):
    import trimesh
    h = mesh.convex_hull
    V, F = trimesh.remesh.subdivide_to_size(h.vertices, h.faces, max_edge=spacing, max_iter=20)
    return trimesh.Trimesh(V, F, process=True)


BUILD = dict(box=_box, frustum=_frustum, ellipsoid=_ellipsoid)


# ---------- ground-truth-free checks ----------

def outside_fraction(observed, candidate, rule):
    """Share of observed surface points more than outside_tol_m outside the closed candidate. Every candidate is convex,
    so the outside distance is the largest signed plane distance of its hull facets (no spatial index needed)."""
    import trimesh
    S = trimesh.sample.sample_surface(observed, rule['data_samples'], seed=2)[0]
    from scipy.spatial import ConvexHull
    eq = ConvexHull(np.asarray(candidate.vertices)).equations             # n . x + d <= 0 inside, n unit outward
    out = (S @ eq[:, :3].T + eq[:, 3]).max(1)
    return float((out > rule['outside_tol_m']).mean())


def work_centre(work, mesh):
    """Object-frame centre of the finalize mesh: final.json centreM, else (older runs) a translation-only alignment
    of the final mesh onto the Point2Pose mesh it was cut from."""
    fin = json.loads((Path(work) / 'final.json').read_text(encoding='utf-8'))
    if fin.get('centreM'):
        return np.asarray(fin['centreM'], float), 'final.json'
    # older runs (before centreM was recorded): finalize is deterministic, so re-run it into a temporary folder and
    # take its centre, after checking that it reproduces the same mesh bytes
    import tempfile
    from s015_prep import finalize
    import data_root
    with tempfile.TemporaryDirectory(dir=data_root.layer('tmp')) as tmp:
        fin2 = finalize(Path(work), Path(work) / 'p2p', Path(tmp))
        same = (Path(tmp) / 'mesh.obj').read_bytes() == (Path(work) / 'mesh.obj').read_bytes()
    if not same:
        raise ValueError('cannot recover the finalize centre: re-running finalize gives a different mesh')
    return np.asarray(fin2['centreM'], float), 'finalize re-run (same mesh bytes)'


def evaluate(observed, candidate, work, centre, base_carved, rule):
    from s015_freespace import free_space
    out = outside_fraction(observed, candidate, rule)
    fs = free_space(work, candidate, centre=centre) if work else None
    carved = fs['carvedFraction'] if fs else None
    excess = None if carved is None or base_carved is None else round(carved - base_carved, 4)
    ok_data = out <= rule['max_outside_fraction']
    checked = fs['checkedFraction'] if fs else 0.
    # free space only speaks for the surface some frame could test, and only when the clip's poses are consistent
    ok_free = (excess is not None and excess <= rule['max_carved_excess'] and carved <= rule['max_carved']
               and checked >= rule['min_checked_fraction'])
    # sanity bound: a completion never grows far beyond what was seen (a degenerate primitive fit can be huge)
    size_obs = float(np.max(observed.bounding_box_oriented.extents))
    size_cand = float(np.max(candidate.bounding_box_oriented.extents))
    ok_size = size_cand <= rule['max_size_ratio'] * size_obs + rule['size_margin_m']
    return dict(outsideFraction=round(out, 4), carvedFraction=carved, carvedExcess=excess, checkedFraction=checked,
                sizeRatio=round(size_cand / max(size_obs, 1e-9), 3),
                dataOk=bool(ok_data), freeSpaceOk=bool(ok_free), sizeOk=bool(ok_size),
                accepted=bool(ok_data and ok_free and ok_size),
                watertight=bool(candidate.is_watertight), volumeMl=round(float(abs(candidate.volume)) * 1e6, 1))


def complete(observed, work=None, kind='auto', rule=None):
    """observed: the reconstruction's mesh (finalize frame). Returns (accepted kind or None, candidate mesh or None,
    report). kind: auto | box | frustum | ellipsoid | hull (a named kind is still checked, returned only if it passes)."""
    from s015_primitive import fit_primitives
    from s015_freespace import free_space
    r = dict(RULE, **(rule or {}))
    fits = fit_primitives(observed)
    centre, centre_src = work_centre(work, observed) if work else (None, None)
    base = free_space(work, observed, centre=centre)['carvedFraction'] if work else None
    if kind == 'auto':
        order = sorted([k for k in BUILD if fits[k]['good']], key=lambda k: fits[k]['residualMedianMm']) + ['hull']
    else:
        order = [kind]
    tried, chosen, mesh = {}, None, None
    for k in order:
        if k != 'hull' and not fits[k]['good']:
            tried[k] = dict(accepted=False, reason=f"primitive does not fit (residual median {fits[k]['residualMedianMm']} mm)")
            continue
        cand = _hull(observed, r['spacing_m']) if k == 'hull' else BUILD[k](fits[k], r['spacing_m'])
        tried[k] = evaluate(observed, cand, work, centre, base, r)
        if tried[k]['accepted']:
            chosen, mesh = k, cand
            break
    report = dict(chosen=chosen, tried=tried, baseCarvedFraction=base, centreSource=centre_src,
                  fits={k: dict(fits[k]) for k in BUILD}, rule=r)
    return chosen, mesh, report
