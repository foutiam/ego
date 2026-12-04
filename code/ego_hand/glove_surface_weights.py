"""Glove cell -> MANO surface weights W (触觉矩阵在 MANO 上的渐变表达), owner 01 设备与标定; read by 03 and 04.

For every region of a glove-touch-map-v2 map:
  1. the painted faces (surfaceFaces) form a patch of the MANO LEFT mesh (01 calibration asset, ego_capture.hand_mesh; frozen 04 reference
     pose); it must be one connected disk (single boundary loop, no hole, manifold), else the region gets an error;
  2. its four corners (region.corners: MANO vertex ids proximal-radial, proximal-ulnar, distal-ulnar, distal-radial,
     i.e. 指根拇指侧, 指根小指侧, 指尖小指侧, 指尖拇指侧; palm: 腕侧 for proximal, 指根侧 for distal) are pinned to the unit
     square (0,0), (1,0), (1,1), (0,1); u runs radial -> ulnar (thumb side -> little side), v proximal -> distal. The
     boundary between corners is spread by arc length and the interior solved with mean-value (Floater) weights:
     always positive, so the map of any single-disk region onto the convex square has no flipped triangle (v1 used
     clamped cotangent weights). Each region reports a distortion grade (好 / 一般 / 差) and warnings when a corner
     sits in a concave dent (interior angle > 210 degrees on the curved skin) or one side is much shorter than the others. A region without corners gets automatic corners (source 'auto'): the boundary vertices
     closest to the four corners of the region's (across, along) box, along = the principal axis towards the fingers
     (palm: the hand's up), across = the hand's thumb -> little axis;
  3. its cells become rectangles of the same square from the region direction (proximalToDistal -> v, radialToUlnar
     -> u; cell centre ((i + .5) / n)), and every vertex gets the bilinear tent weight of each cell
     max(0, 1 - |u - uc| / du) * max(0, 1 - |v - vc| / dv) (du, dv = one cell pitch), so neighbouring cells blend;
  4. vertex weights are integrated over the faces (face area x mean of its three vertices) into W (faces x cells), and
     every cell column is normalised to sum 1 (a cell that reaches no vertex takes the face nearest to its centre).

Bend channels (kind bend) whose cells lie inside a pressure region's cell rectangle (e.g. the index bend row 19 between
the index rows 17-22) follow that region (followsRegion): they need no faces or corners of their own; the host is
unfolded once with the cell rectangle of its pressure plus bend cells, and the bend columns of W come from the bend
cells' place in that square, exactly like normal cells. A bend region outside every pressure rectangle is unfolded
from its own painted faces as before.

The other hand (2026-11-30): W is computed on the MANO LEFT mesh for a left map. The right hand of a 档案 whose
otherHand is 'mirror' gets the mirrored W (ego_capture.hand_mirror): official MANO right vertex i = left vertex i with
x negated (exact), right face faceFromLeft[i] = left face i with reversed winding (984 faces renumbered), so W's
face ids go through faceFromLeft and its numbers stay (face areas do not change under a reflection); glove cells keep
(row, col) under the assumption rightGloveLayout 'same_as_left' (assumed_unverified). W carries an explicit hand
(not part of weightsSha256, so existing W keep their sha).

W is a correspondence model, not a metric sensor calibration. It carries algorithmVersion, the map sha256, the MANO
surface sha256 and its own sha256, and is cached at <station>/calibration/glove-touch-maps/weights/<mapId>.json.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

ALGORITHM_VERSION = 'glove-surface-weights-v3'   # v3: bend cells inside a pressure region's grid follow its unfolding
# v2: mean-value interior weights (no flips on any single-disk shape)
SCHEMA = 'glove-surface-weights-v1'
ROOT = Path(__file__).resolve().parents[2]
# The MANO surface is a 01 calibration asset (ego_capture.hand_mesh; 2026-11-30). MANO_SURFACE is the current asset
# file named by its index (03 reads this constant too); a missing asset makes load_mano() raise, with no fallback.
from . import hand_mesh as _hand_mesh
try:
    MANO_SURFACE = _hand_mesh.path('left')
except _hand_mesh.HandMeshMissing:
    MANO_SURFACE = _hand_mesh.ASSET_DIR / 'missing-mano-surface-left.json'
CORNER_NAMES = ('proximal-radial', 'proximal-ulnar', 'distal-ulnar', 'distal-radial')
CORNER_UV = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
_MANO = {}


class PatchError(ValueError):
    pass


def canonical_sha256(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode('utf-8')).hexdigest()


def load_mano(path=None):
    """The MANO surface (default: the 01 asset, verified against its index sha256; raises HandMeshMissing)."""
    default = path is None
    path = Path(MANO_SURFACE if default else path)
    if default and not path.is_file():
        _hand_mesh.path('left')                     # raises the explicit 01 asset error
    key = (str(path), path.stat().st_mtime_ns)
    if key not in _MANO:
        data = _hand_mesh.read_bytes('left') if default else path.read_bytes()
        doc = json.loads(data.decode('utf-8'))
        _MANO.clear()
        _MANO[key] = dict(vertices=np.asarray(doc['vertices'], float), faces=np.asarray(doc['faces'], int),
                          frame=doc['frame'], model=doc.get('model'), sha256=hashlib.sha256(data).hexdigest())
    return _MANO[key]


# ----------------------------------------------------------------------------- patch topology
def patch(vertices, faces, face_ids):
    """Sub-mesh of the painted faces: {faces (global ids), local (k,3) vertex indices, verts (global vertex ids),
    loop (boundary vertex loop, local indices)}. Raises PatchError unless it is one manifold disk."""
    face_ids = np.unique(np.asarray(face_ids, int))
    if len(face_ids) < 2:
        raise PatchError('涂色面片太少（至少 2 个）')
    tri = np.asarray(faces, int)[face_ids]
    verts, local = np.unique(tri, return_inverse=True)
    local = local.reshape(-1, 3)
    edges = {}
    for f, (a, b, c) in enumerate(local):
        for e in ((a, b), (b, c), (c, a)):
            edges.setdefault((min(e), max(e)), []).append(f)
    if any(len(fs) > 2 for fs in edges.values()):
        raise PatchError('涂色区域有非流形的边')
    # connectivity over shared edges
    parent = list(range(len(local)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for fs in edges.values():
        if len(fs) == 2:
            parent[find(fs[0])] = find(fs[1])
    if len({find(f) for f in range(len(local))}) != 1:
        raise PatchError('涂色区域不连通（有分开的几块），请补涂成一整块')
    boundary = [e for e, fs in edges.items() if len(fs) == 1]
    nxt = {}
    for f, (a, b, c) in enumerate(local):
        for x, y in ((a, b), (b, c), (c, a)):
            if len(edges[(min(x, y), max(x, y))]) == 1:
                if x in nxt:
                    raise PatchError('涂色区域的边界在某个顶点处相交（像蝴蝶结），请补涂')
                nxt[x] = y
    if not boundary:
        raise PatchError('涂色区域是封闭的，没有边界')
    start = next(iter(nxt)); loop = [start]
    while True:
        y = nxt.get(loop[-1])
        if y is None:
            raise PatchError('涂色区域的边界不闭合')
        if y == start:
            break
        loop.append(y)
        if len(loop) > len(nxt):
            raise PatchError('涂色区域的边界异常')
    if len(loop) != len(boundary):
        raise PatchError(f'涂色区域有洞（{len(boundary) - len(loop)} 条边界边不在外边界上），请把洞补涂上')
    euler = len(verts) - len(edges) + len(local)
    if euler != 1:
        raise PatchError(f'涂色区域不是一整片（欧拉数 {euler}）')
    return dict(faces=face_ids, local=local, verts=verts, loop=np.asarray(loop, int))


def boundary_vertices(vertices, faces, face_ids):
    """Global ids of the outer boundary vertices of the painted faces (for corner snapping / validation)."""
    p = patch(vertices, faces, face_ids)
    return p['verts'][p['loop']]


# ----------------------------------------------------------------------------- corners
def auto_corners(vertices, faces, face_ids, frame, *, palm=False):
    """Four boundary vertices (global ids) nearest the corners of the region's (across, along) box."""
    p = patch(vertices, faces, face_ids)
    X = np.asarray(vertices, float)[p['verts']]
    up = np.asarray(frame['up'], float); across = np.asarray(frame['across'], float)
    if palm:
        along = up
    else:
        along = np.linalg.svd(X - X.mean(0), full_matrices=False)[2][0]
        if along @ up < 0:
            along = -along
    across = across - along * (across @ along)
    across /= max(np.linalg.norm(across), 1e-12)
    a, b = X @ along, X @ across
    a = (a - a.min()) / max(np.ptp(a), 1e-12); b = (b - b.min()) / max(np.ptp(b), 1e-12)
    loop = p['loop']; chosen = []
    for cu, cv in CORNER_UV:
        d = (b[loop] - cu) ** 2 + (a[loop] - cv) ** 2
        for k in np.argsort(d):
            if loop[k] not in chosen:
                chosen.append(int(loop[k])); break
    return [int(p['verts'][k]) for k in chosen]


# ----------------------------------------------------------------------------- harmonic map
def _cot(a, b, c):
    """cotangent of the angle at a in triangle (a, b, c)."""
    u, v = b - a, c - a
    return float(u @ v) / max(np.linalg.norm(np.cross(u, v)), 1e-15)


def harmonic_uv(vertices, faces, face_ids, corners):
    """{verts (global), uv (n,2), faces (global), local} with the corners pinned to the unit square."""
    p = patch(vertices, faces, face_ids)
    X = np.asarray(vertices, float)[p['verts']]
    index = {int(g): i for i, g in enumerate(p['verts'])}
    try:
        ck = [index[int(c)] for c in corners]
    except KeyError:
        raise PatchError('四角里有顶点不在这个区域的涂色面片上')
    loop = list(p['loop'])
    pos = {v: i for i, v in enumerate(loop)}
    if any(c not in pos for c in ck):
        raise PatchError('四角必须在涂色区域的边界上')
    if len(set(ck)) != 4:
        raise PatchError('四个角必须是不同的顶点')
    n = len(loop)
    order = [pos[c] for c in ck]

    def increasing(seq):
        rel = [(s - seq[0]) % n for s in seq]
        return rel == sorted(rel)
    if not increasing(order):
        loop = loop[::-1]; pos = {v: i for i, v in enumerate(loop)}; order = [pos[c] for c in ck]
        if not increasing(order):
            raise PatchError('四个角沿边界的顺序不对（应依次为指根拇指侧、指根小指侧、指尖小指侧、指尖拇指侧）')
    uv = np.zeros((len(p['verts']), 2)); fixed = np.zeros(len(p['verts']), bool)
    for k in range(4):
        s, e = order[k], order[(k + 1) % 4]
        seg = [loop[(s + i) % n] for i in range(((e - s) % n) + 1)]
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X[seg], axis=0), axis=1))]
        t = length / max(length[-1], 1e-15)
        for vtx, ti in zip(seg, t):
            uv[vtx] = CORNER_UV[k] * (1 - ti) + CORNER_UV[(k + 1) % 4] * ti
            fixed[vtx] = True
    W = mean_value_weights(X, p['local'])
    L = sparse.diags(np.asarray(W.sum(axis=1)).ravel()) - W
    free = np.flatnonzero(~fixed)
    if len(free):
        A = L[free][:, free].tocsc(); B = -L[free][:, np.flatnonzero(fixed)] @ uv[fixed]
        uv[free] = np.column_stack([spsolve(A, B[:, 0]), spsolve(A, B[:, 1])])
    segments = []
    for k in range(4):
        s, e = order[k], order[(k + 1) % 4]
        seg = [loop[(s + i) % n] for i in range(((e - s) % n) + 1)]
        segments.append(float(np.linalg.norm(np.diff(X[seg], axis=0), axis=1).sum()))
    return dict(verts=p['verts'], uv=uv, faces=p['faces'], local=p['local'], positions=X, corners=ck, segments=segments)


def mean_value_weights(X, local):
    """Mean-value (Floater) weights w_ij = (tan(a/2) + tan(b/2)) / |x_i - x_j| (a, b: the angles at i next to edge ij).
    Always positive, so with a convex boundary (the square) the solution is a flip-free embedding."""
    rows, cols, vals = [], [], []
    for tri in local:
        for k in range(3):
            i, j, m = tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]
            e1, e2 = X[j] - X[i], X[m] - X[i]
            l1, l2 = max(np.linalg.norm(e1), 1e-15), max(np.linalg.norm(e2), 1e-15)
            half = np.tan(.5 * np.arccos(np.clip(e1 @ e2 / (l1 * l2), -1., 1.)))
            rows += [i, i]; cols += [j, m]; vals += [half / l1, half / l2]
    return sparse.coo_matrix((vals, (rows, cols)), shape=(len(X),) * 2).tocsr()


def corner_angles(X, local, corners):
    """Interior angle (degrees) of the patch at each corner vertex: the sum of its incident triangle angles."""
    out = []
    for c in corners:
        total = 0.
        for tri in local:
            if c in tri:
                k = list(tri).index(c); j, m = tri[(k + 1) % 3], tri[(k + 2) % 3]
                e1, e2 = X[j] - X[c], X[m] - X[c]
                total += np.arccos(np.clip(e1 @ e2 / max(np.linalg.norm(e1) * np.linalg.norm(e2), 1e-30), -1., 1.))
        out.append(float(np.degrees(total)))
    return out


SIDE_NAMES = ('指根', '小指侧', '指尖', '拇指侧')
PALM_SIDE_NAMES = ('腕侧', '小指侧', '指根侧', '拇指侧')


def grade(metrics):
    """好 / 一般 / 差 from the area-distortion spread and flips."""
    if metrics['flippedFaces'] or metrics['logAreaRatioStd'] > .8:
        return '差'
    return '好' if metrics['logAreaRatioStd'] <= .4 else '一般'


def warnings_for(h, palm=False):
    """Corners in a concave dent, or one side much shorter than the others."""
    names = PALM_SIDE_NAMES if palm else SIDE_NAMES
    out = []
    for k, angle in enumerate(corner_angles(h['positions'], h['local'], h['corners'])):
        if angle > 210:   # curved skin: up to ~200 degrees is a straight edge on the surface
            out.append(f'角 {k + 1} 落在凹进去的地方（内角 {angle:.0f}°），这一角附近会被拉伸')
    seg = np.asarray(h['segments']); mean = seg.mean()
    for k, length in enumerate(seg):
        if length < .3 * mean:
            out.append(f'{names[k]}这条边特别短（{length * 1000:.1f} mm，平均 {mean * 1000:.1f} mm），格子在这一侧会被挤压')
    return out


def distortion(X, local, uv):
    """Area distortion of the unfolding: log(uv area share / 3-D area share) per face, and flipped faces."""
    t = X[local]; a3 = .5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    q = uv[local]
    signed = .5 * ((q[:, 1, 0] - q[:, 0, 0]) * (q[:, 2, 1] - q[:, 0, 1]) - (q[:, 2, 0] - q[:, 0, 0]) * (q[:, 1, 1] - q[:, 0, 1]))
    major = 1 if (signed > 0).sum() >= (signed < 0).sum() else -1
    share3, shareuv = a3 / a3.sum(), np.abs(signed) / max(np.abs(signed).sum(), 1e-15)
    # Faces whose three vertices lie on one side of the square collapse to (near) zero area: reported apart.
    degenerate = shareuv < .02 * share3
    flipped = int(((signed * major) < 0).sum() - ((signed * major < 0) & degenerate).sum())
    ok = ~degenerate
    ratio = np.log(shareuv[ok] / share3[ok]) if ok.any() else np.zeros(1)
    return dict(logAreaRatioStd=round(float(ratio.std()), 4), logAreaRatioP95Abs=round(float(np.quantile(np.abs(ratio), .95)), 4),
                degenerateFaces=int(degenerate.sum()), flippedFaces=flipped, faces=int(len(local)))


# ----------------------------------------------------------------------------- cells and W
def cell_uv(cells, direction):
    """(uc, vc, du, dv) per cell from the region direction (u = radial -> ulnar, v = proximal -> distal)."""
    a = np.asarray(cells, float).reshape(-1, 2)
    coord = {'row': a[:, 0], 'col': a[:, 1]}
    v = (1 if direction['proximalToDistal'][0] == '+' else -1) * coord[direction['proximalToDistal'][1:]]
    u = (1 if direction['radialToUlnar'][0] == '+' else -1) * coord[direction['radialToUlnar'][1:]]
    v = v - v.min(); u = u - u.min(); nv, nu = v.max() + 1, u.max() + 1
    return (u + .5) / nu, (v + .5) / nv, 1. / nu, 1. / nv


def region_weights(vertices, faces, region, frame, extra_cells=()):
    """One region: {corners, cornersSource, uv{verts, uv}, triplets [(face, cellIndex, w)], cells, metrics} or error."""
    face_ids = region.get('surfaceFaces') or []
    cells = region.get('cells') or []
    if not cells or not face_ids:
        raise PatchError('区域没有格子或没有涂色面片')
    if not region.get('direction'):
        raise PatchError('区域没有方向')
    corners = region.get('corners'); source = 'operator'
    if not corners:
        corners = auto_corners(vertices, faces, face_ids, frame, palm=region['region'] == 'palm'); source = 'auto'
    h = harmonic_uv(vertices, faces, face_ids, corners)
    n_main = len(cells); extra_cells = [list(c) for c in extra_cells]
    uc, vc, du, dv = cell_uv(list(cells) + extra_cells, region['direction'])   # one grid for own + follower cells
    uv = h['uv']
    tent = (np.clip(1 - np.abs(uv[:, None, 0] - uc[None]) / du, 0, None) *
            np.clip(1 - np.abs(uv[:, None, 1] - vc[None]) / dv, 0, None))          # (verts, cells)
    X = h['positions']; t = X[h['local']]
    area = .5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    Wf = area[:, None] * tent[h['local']].mean(axis=1)                               # (faces, cells)
    nearest = []
    face_uv = uv[h['local']].mean(axis=1)
    for k in range(Wf.shape[1]):
        if Wf[:, k].sum() <= 0:
            f = int(np.argmin((face_uv[:, 0] - uc[k]) ** 2 + (face_uv[:, 1] - vc[k]) ** 2))
            Wf[f, k] = 1.; nearest.append(k)
    Wf /= Wf.sum(axis=0, keepdims=True)
    fi, ci = np.nonzero(Wf > 1e-6)
    keep = Wf[fi, ci]
    Wf2 = np.zeros_like(Wf); Wf2[fi, ci] = keep; Wf2 /= Wf2.sum(axis=0, keepdims=True)
    triplets = [[int(h['faces'][f]), int(c), round(float(Wf2[f, c]), 6)] for f, c in zip(fi, ci) if c < n_main]
    extra_triplets = [[int(h['faces'][f]), int(c) - n_main, round(float(Wf2[f, c]), 6)] for f, c in zip(fi, ci) if c >= n_main]
    nearest = [k for k in nearest if k < n_main]
    metrics = dict(distortion(X, h['local'], uv), cells=len(cells), facesPerCellMean=round(len(triplets) / len(cells), 2),
                   sideLengthsMm=[round(s * 1000, 1) for s in h['segments']])
    t3 = .5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1); q = uv[h['local']]
    a2 = .5 * np.abs((q[:, 1, 0] - q[:, 0, 0]) * (q[:, 2, 1] - q[:, 0, 1]) - (q[:, 2, 0] - q[:, 0, 0]) * (q[:, 1, 1] - q[:, 0, 1]))
    log_ratio = np.log(np.maximum(a2 / max(a2.sum(), 1e-15), 1e-9) / np.maximum(t3 / t3.sum(), 1e-15))
    return dict(corners=[int(c) for c in corners], cornersSource=source,
                uv=dict(verts=[int(v) for v in h['verts']], uv=np.round(uv, 5).tolist()),
                faces=[int(f) for f in h['faces']], faceLogAreaRatio=np.round(np.clip(log_ratio, -5, 5), 3).tolist(),
                cellUV=dict(u=np.round(uc[:n_main], 5).tolist(), v=np.round(vc[:n_main], 5).tolist(), du=float(du), dv=float(dv)),
                extraCellUV=dict(u=np.round(uc[n_main:], 5).tolist(), v=np.round(vc[n_main:], 5).tolist()),
                extraTriplets=extra_triplets, triplets=triplets, cellsOnNearestFace=len(nearest), metrics=metrics, grade=grade(metrics),
                warnings=warnings_for(h, palm=region['region'] == 'palm'))


def follow_hosts(regions):
    """{bend region index: host pressure region index} for bend regions whose cells all lie inside the cell rectangle
    of a pressure region that has painted faces and a direction (the host is the smallest such rectangle)."""
    out = {}
    for i, r in enumerate(regions):
        if r.get('kind', 'pressure') != 'bend' or not r.get('cells'):
            continue
        best = None
        for j, h in enumerate(regions):
            if h.get('kind', 'pressure') != 'pressure' or not h.get('cells') or not h.get('surfaceFaces') or not h.get('direction'):
                continue
            rows = [c[0] for c in h['cells']]; cols = [c[1] for c in h['cells']]
            if all(min(rows) <= c[0] <= max(rows) and min(cols) <= c[1] <= max(cols) for c in r['cells']):
                size = (max(rows) - min(rows) + 1) * (max(cols) - min(cols) + 1)
                if best is None or size < best[0]:
                    best = (size, j)
        if best is not None:
            out[i] = best[1]
    return out


def compute(body, map_sha256, mano=None):
    """W for a whole map: {schema, algorithmVersion, mapId, mapSha256, manoSurfaceSha256, cells [{region, kind, r, c}],
    regions [{region, kind, status, error?, corners, cornersSource, uv, metrics, cellRange}], W {faces, cells, weights}
    (sparse COO, faces x cells, each cell column sums to 1), weightsSha256}."""
    mano = mano or load_mano()
    hosts = follow_hosts(body['regions'])
    computed = {}
    for i, region in enumerate(body['regions']):
        if i in hosts:
            continue
        extra = [c for j, h in hosts.items() if h == i for c in body['regions'][j]['cells']]
        try:
            computed[i] = region_weights(mano['vertices'], mano['faces'], region, mano['frame'], extra_cells=extra)
        except PatchError as error:
            computed[i] = error
    cells, regions, Wf, Wc, Ww = [], [], [], [], []
    for i, region in enumerate(body['regions']):
        kind = region.get('kind', 'pressure')
        start = len(cells)
        row = dict(region=region['region'], kind=kind)
        if i in hosts:
            host = body['regions'][hosts[i]]; got_host = computed[hosts[i]]
            label = f"{host['region']}/{host.get('kind', 'pressure')}"
            if isinstance(got_host, PatchError):
                regions.append(dict(row, status='error', error=f'跟随 {label}，但 {label} 无法展开：{got_host}', followsRegion=label, cellRange=None))
                continue
            offset = sum(len(body['regions'][j]['cells']) for j, h in hosts.items() if h == hosts[i] and j < i)
            mine = range(offset, offset + len(region['cells']))
            for r, c in region['cells']:
                cells.append(dict(region=region['region'], kind=kind, r=int(r), c=int(c)))
            faces_used = set()
            for f, k, w in got_host['extraTriplets']:
                if k in mine:
                    Wf.append(f); Wc.append(start + k - offset); Ww.append(w); faces_used.add(f)
            regions.append(dict(row, status='ok', followsRegion=label, corners=None, cornersSource='follows',
                                faces=sorted(faces_used), cellUV=dict(u=got_host['extraCellUV']['u'][offset:offset + len(mine)],
                                                                    v=got_host['extraCellUV']['v'][offset:offset + len(mine)],
                                                                    du=got_host['cellUV']['du'], dv=got_host['cellUV']['dv']),
                                grade=got_host['grade'], warnings=[f'跟随{label}的展开（自己的涂色面片不再使用）'] if region.get('surfaceFaces') else [],
                                cellRange=[start, len(cells)]))
            continue
        got = computed[i]
        if isinstance(got, PatchError):
            regions.append(dict(row, status='error', error=str(got), cellRange=None))
            continue
        for r, c in region['cells']:
            cells.append(dict(region=region['region'], kind=kind, r=int(r), c=int(c)))
        for f, k, w in got['triplets']:
            Wf.append(f); Wc.append(start + k); Ww.append(w)
        regions.append(dict(row, status='ok', corners=got['corners'], cornersSource=got['cornersSource'], uv=got['uv'],
                            faces=got['faces'], faceLogAreaRatio=got['faceLogAreaRatio'], cellUV=got['cellUV'],
                            metrics=dict(got['metrics'], cellsOnNearestFace=got['cellsOnNearestFace']),
                            grade=got['grade'], warnings=got['warnings'], cellRange=[start, len(cells)]))
    W = dict(faces=Wf, cells=Wc, weights=Ww)
    out = dict(schema=SCHEMA, algorithmVersion=ALGORITHM_VERSION, mapId=body.get('mapId'), mapSha256=map_sha256,
               manoSurfaceSha256=mano['sha256'], manoModel=mano.get('model'), cells=cells, regions=regions, W=W,
               note='u = thumb side -> little side, v = proximal -> distal; W columns sum to 1; correspondence model, not a metric calibration')
    out['weightsSha256'] = canonical_sha256(dict(cells=cells, W=W, algorithmVersion=ALGORITHM_VERSION,
                                                 mapSha256=map_sha256, manoSurfaceSha256=mano['sha256']))
    out['hand'] = body.get('hand', 'left')       # explicit hand (2026-11-30); not part of weightsSha256
    return out


def weights(map_or_rid, root=None, *, cache=True):
    """W of a recording's map (recording id), a mapId, or a {map, sha256[, id]} entry; cached per mapId."""
    from . import glove_touch_maps as gtm
    if isinstance(map_or_rid, dict):
        entry = map_or_rid
    else:
        known = gtm.maps(root)
        entry = known.get(map_or_rid) or gtm.resolve(map_or_rid, root)
        if entry is None:
            raise LookupError(f'{map_or_rid} 没有手套触觉映射')
    body, sha = entry['map'], entry['sha256']
    if body.get('mirroredFrom'):
        # The other hand of a 档案 (ego_capture.hand_mirror): the source map's W with the MANO face ids re-numbered.
        from .hand_mirror import mirror_weights
        source = gtm.maps(root).get(body['mirroredFrom']['mapId'])
        if source is None or source['sha256'] != body['mirroredFrom']['sha256']:
            raise LookupError(f"镜像映射 {body.get('mapId')} 的源映射不在或已改变")
        return mirror_weights(weights(dict(source, id=body['mirroredFrom']['mapId']), root, cache=cache), body['hand'],
                              map_entry=dict(map=body, sha256=sha, id=body.get('mapId')))
    if body.get('hand') == 'right':
        # A 档案 whose main hand is right: unfold on the MANO LEFT reference mesh through the mirror, then move the
        # face ids back to the official right mesh (the same rule, both ways).
        from .hand_mirror import mirror_map, mirror_weights
        left = mirror_map(dict(entry, id=body.get('mapId')), 'left')
        return mirror_weights(compute(left['map'], left['sha256'], load_mano()), 'right',
                              map_entry=dict(map=body, sha256=sha, id=body.get('mapId')))
    mano = load_mano()
    path = gtm.store(root) / 'weights' / f"{body.get('mapId')}.json"
    if cache and path.is_file():
        try:
            got = json.loads(path.read_text(encoding='utf-8'))
            if (got.get('mapSha256'), got.get('manoSurfaceSha256'), got.get('algorithmVersion')) == (sha, mano['sha256'], ALGORITHM_VERSION):
                got.setdefault('hand', body.get('hand', 'left'))    # older cache files: hand is not in weightsSha256
                return got
        except (OSError, ValueError):
            pass
    out = compute(body, sha, mano)
    if cache and body.get('mapId') and sha:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + '.tmp')
        tmp.write_text(json.dumps(out, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
        os.replace(tmp, path)
    return out


def summary(w):
    """Compact view (no uv, no W) for reports."""
    return dict(mapId=w['mapId'], weightsSha256=w['weightsSha256'], algorithmVersion=w['algorithmVersion'],
                regions=[dict(region=r['region'], kind=r['kind'], status=r['status'], error=r.get('error'),
                              cornersSource=r.get('cornersSource'), corners=r.get('corners'), metrics=r.get('metrics'),
                              grade=r.get('grade'), warnings=r.get('warnings'))
                         for r in w['regions']])
