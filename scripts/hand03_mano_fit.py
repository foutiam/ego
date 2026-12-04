"""Per-frame MANO hand for 03 results (owner: 03): one hand for 02 and 04 (2026-11-30).

Model: the official MANO pickle of the touch map's hand (src/mano_v1_2/models/MANO_LEFT.pkl / MANO_RIGHT.pkl), read once
with the restricted unpickler of scripts/export_mano_right_surface.py and cached as plain arrays
(viewer/hand03-mano-model-<hand>.npz): v_template, f, skin weights, J_regressor (rebuilt from the pickled CSC arrays),
kinematic tree, pose correctives (posedirs). Shape blend shapes are not read; the hand size is one scale per segment.

Fit: the 03 world joints (25-point SDK layout) <-> MANO's 16 joints + 5 fingertip vertices (21 points):
  wrist 0->0; thumb 1,2,3,4 -> 13,14,15,tip; index 6,7,8,9 -> 1,2,3,tip; middle 11..14 -> 4,5,6,tip;
  ring 16..19 -> 10,11,12,tip; little 21..24 -> 7,8,9,tip (SDK metacarpal bases 5,10,15,20 have no MANO joint).
  scale = median ratio of 03 / MANO bone lengths (per segment); per frame a global rotation, translation and 15 joint
  axis-angles by least squares, initialised from the previous frame, with a weak pose prior and temporal smoothing.
  The per-frame residual (mm per point) is reported; frames whose median residual exceeds RESIDUAL_FLAG_MM are flagged.
Output (hand-mano-30hz.npz): pose (T,16,3) axis-angle (0 = global), trans (T,3), scale, vertices (T,778,3) float32,
faces, valid, residual_mm (T,21), flagged, and every touch block's MANO point / normal per frame from 01's W faces.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VIEW = ROOT / 'outputs/toporetarget-human-pilot-20261026/viewer'
VERSION = 'hand03-mano-fit-2'   # 2: batched forward kinematics + batched finite-difference Jacobian (same fit)
SCHEMA = 'ego-03-hand-mano-30hz-v1'
TIP_VERTEX = dict(thumb=744, index=320, middle=443, ring=554, little=671)
# (03 SDK joint, MANO joint or 'tip:<finger>')
PAIRS = [(0, 0), (1, 13), (2, 14), (3, 15), (4, 'tip:thumb'), (6, 1), (7, 2), (8, 3), (9, 'tip:index'),
         (11, 4), (12, 5), (13, 6), (14, 'tip:middle'), (16, 10), (17, 11), (18, 12), (19, 'tip:ring'),
         (21, 7), (22, 8), (23, 9), (24, 'tip:little')]
POSE_PRIOR, SMOOTH = .02, .05            # per-radian weights relative to metres (x 1000 below)
# The SDK wrist point and MANO's wrist joint are defined differently (MANO's sits deeper in the carpus): the wrist
# pair gets a low weight so it does not pull the fingers.
POINT_WEIGHT = np.r_[.2, np.ones(20)]
RESIDUAL_FLAG_MM = 12.


def _rodrigues(r):
    r = np.asarray(r, float).reshape(-1, 3)
    th = np.linalg.norm(r, axis=1)[:, None, None]
    k = np.where(th > 1e-12, r[:, :, None] / np.maximum(th, 1e-12), 0.)[:, :, 0]
    K = np.zeros((len(r), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 2], k[:, 1], k[:, 2], -k[:, 0], -k[:, 1], k[:, 0]
    return np.eye(3)[None] + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def mano_dir():
    """Official MANO v1.2 model folder under the compute root (data_root.code_root()/src/mano_v1_2/models)."""
    import data_root
    return data_root.code_root() / 'src' / 'mano_v1_2' / 'models'


def model(hand='left'):
    """Cached plain arrays of the official MANO model of `hand` (regenerable cache under data_root.layer('cache')/03)."""
    import data_root
    folder = data_root.layer('cache') / '03'
    folder.mkdir(parents=True, exist_ok=True)
    cache = folder / f'hand03-mano-model-{hand}.npz'
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    import sys
    sys.path.insert(0, str(ROOT / 'scripts'))
    from export_mano_right_surface import array, load        # restricted unpickler (no code runs)
    pkl = mano_dir() / ('MANO_RIGHT.pkl' if hand == 'right' else 'MANO_LEFT.pkl')
    m = load(pkl)
    st = m['J_regressor'].state
    shape = tuple(st['_shape']); data, ind, ptr = (np.asarray(st[k]) for k in ('data', 'indices', 'indptr'))
    J = np.zeros(shape)
    for c in range(shape[1]):
        J[ind[ptr[c]:ptr[c + 1]], c] = data[ptr[c]:ptr[c + 1]]
    out = dict(v_template=array(m['v_template']).astype(float), f=array(m['f']).astype(np.int64),
               weights=array(m['weights']).astype(float), J_regressor=J,
               parents=np.asarray(array(m['kintree_table'])[0], np.int64).astype(np.int64),
               posedirs=array(m['posedirs']).astype(float), hand=np.array(hand),
               pklSha256=np.array(hashlib.sha256(pkl.read_bytes()).hexdigest()))
    out['parents'][0] = -1
    np.savez_compressed(cache, **out)
    return out


class Mano:
    def __init__(self, hand='left'):
        m = model(hand)
        self.v0 = m['v_template']; self.f = m['f']; self.w = m['weights']; self.parents = m['parents']
        self.Jr = m['J_regressor']; self.J0 = self.Jr @ self.v0; self.posedirs = m['posedirs']
        self.tips = np.array([TIP_VERTEX[k] for k in ('thumb', 'index', 'middle', 'ring', 'little')])
        self.hand = hand; self.pklSha256 = str(m['pklSha256'])

    def transforms(self, pose):
        R = _rodrigues(pose)                                        # (16, 3, 3)
        G = np.zeros((16, 4, 4)); G[:, 3, 3] = 1.
        for j in range(16):
            p = self.parents[j]
            local = np.eye(4); local[:3, :3] = R[j]
            local[:3, 3] = self.J0[j] - (self.J0[p] if p >= 0 else 0.)
            G[j] = local if p < 0 else G[p] @ local
        return R, G

    def joints21(self, pose, verts=None):
        """(21, 3) points in PAIRS order (model frame, before scale / translation)."""
        R, G = self.transforms(pose)
        J = G[:, :3, 3]
        if verts is None:
            verts = self.vertices(pose, R=R, G=G, idx=self.tips)
        tips = dict(zip(('thumb', 'index', 'middle', 'ring', 'little'), verts))
        return np.array([J[m] if isinstance(m, int) else tips[m[4:]] for _, m in PAIRS])

    def joints21_batch(self, poses):
        """(B, 21, 3) points for B local poses (B, 16, 3) at once (batched finite differences)."""
        B = len(poses)
        R = _rodrigues(poses.reshape(-1, 3)).reshape(B, 16, 3, 3)
        G = np.zeros((B, 16, 4, 4)); G[:, :, 3, 3] = 1.
        for j in range(16):
            p = self.parents[j]
            L = np.zeros((B, 4, 4)); L[:, :3, :3] = R[:, j]; L[:, 3, 3] = 1.
            L[:, :3, 3] = self.J0[j] - (self.J0[p] if p >= 0 else 0.)
            G[:, j] = L if p < 0 else G[:, p] @ L
        J = G[:, :, :3, 3]
        vp = self.v0[self.tips][None] + np.einsum('vak,bk->bva', self.posedirs[self.tips],
                                                    (R[:, 1:] - np.eye(3)).reshape(B, -1))
        A = G.copy(); A[:, :, :3, 3] -= np.einsum('bjxy,jy->bjx', G[:, :, :3, :3], self.J0)
        T = np.einsum('vj,bjac->bvac', self.w[self.tips], A)
        tips = np.einsum('bvac,bvc->bva', T[:, :, :3, :3], vp) + T[:, :, :3, 3]
        names = ('thumb', 'index', 'middle', 'ring', 'little')
        cols = [J[:, m] if isinstance(m, int) else tips[:, names.index(m[4:])] for _, m in PAIRS]
        return np.stack(cols, axis=1)

    def vertices(self, pose, R=None, G=None, idx=None):
        if R is None:
            R, G = self.transforms(pose)
        v0 = self.v0 if idx is None else self.v0[idx]
        w = self.w if idx is None else self.w[idx]
        pd = self.posedirs if idx is None else self.posedirs[idx]
        vp = v0 + pd @ (R[1:] - np.eye(3)).reshape(-1)              # pose correctives
        A = G.copy(); A[:, :3, 3] -= np.einsum('jab,jb->ja', G[:, :3, :3], self.J0)
        T = np.einsum('vj,jab->vab', w, A)
        return np.einsum('vab,vb->va', T[:, :3, :3], vp) + T[:, :3, 3]


def fit_segment(world, valid, hand='left'):
    """world (T, 25, 3) 03 joints in metres, valid (T,) -> dict of per-frame MANO arrays."""
    from scipy.optimize import least_squares
    M = Mano(hand)
    T = len(world)
    src = np.array([s for s, _ in PAIRS])
    rest = M.joints21(np.zeros((16, 3)))
    bones = [(1, 2), (2, 3), (3, 4), (5, 6), (6, 7), (7, 8), (9, 10), (10, 11), (11, 12), (13, 14), (14, 15), (15, 16), (17, 18), (18, 19), (19, 20)]
    ok = np.flatnonzero(valid & np.isfinite(world).all((1, 2)))
    ratios = [np.linalg.norm(world[t, src[b]] - world[t, src[a]]) / max(np.linalg.norm(rest[b] - rest[a]), 1e-6) for t in ok for a, b in bones]
    scale = float(np.median(ratios)) if ratios else 1.
    pose = np.zeros((T, 16, 3)); trans = np.full((T, 3), np.nan); resid = np.full((T, 21), np.nan)
    verts = np.full((T, 778, 3), np.nan, np.float32); fitted = np.zeros(T, bool)
    prev = None
    for t in range(T):
        if t not in set(ok):
            continue
        tgt = world[t, src]
        x0 = np.r_[prev] if prev is not None else np.r_[np.zeros(48), tgt[0] - scale * rest[0]]
        if prev is None:          # global rotation from the palm triangle
            from scipy.spatial.transform import Rotation
            a = rest[[0, 5, 17]] - rest[0]; b = tgt[[0, 5, 17]] - tgt[0]
            Rg, _ = Rotation.align_vectors(b[1:], a[1:])
            x0[:3] = Rg.as_rotvec(); x0[48:] = tgt[0] - scale * Rg.apply(rest[0])

        def res_batch(X):
            X = np.atleast_2d(X); B = len(X)
            P = X[:, :48].reshape(B, 16, 3)
            local = P.copy(); local[:, 0] = 0.
            pts = scale * M.joints21_batch(local)
            Rg = _rodrigues(P[:, 0])
            e = (np.einsum('bpa,bca->bpc', pts, Rg) + X[:, None, 48:] - tgt) * 1000. * POINT_WEIGHT[None, :, None]
            r = [e.reshape(B, -1), POSE_PRIOR * 1000. * P[:, 1:].reshape(B, -1)]
            if prev is not None:
                r.append(SMOOTH * 1000. * (X[:, 3:48] - prev[3:48]))
            return np.concatenate(r, axis=1)

        def res(x):
            return res_batch(x)[0]

        def jac(x):
            h = 1e-6
            X = np.repeat(x[None], len(x) + 1, axis=0); X[1:] += h * np.eye(len(x))
            F = res_batch(X)
            return ((F[1:] - F[0]) / h).T
        sol = least_squares(res, x0, jac=jac, method='lm', max_nfev=100)
        x = sol.x; prev = x.copy()
        p = x[:48].reshape(16, 3)
        pose[t] = p; trans[t] = x[48:]
        Rg = _rodrigues(p[0])[0]
        local = np.r_[np.zeros((1, 3)), p[1:]]
        V = scale * M.vertices(local)
        verts[t] = (V @ Rg.T + x[48:]).astype(np.float32)
        pts = scale * M.joints21(local) @ Rg.T + x[48:]
        resid[t] = np.linalg.norm(pts - tgt, axis=1) * 1000.
        fitted[t] = True
    med = np.nanmedian(np.where(fitted[:, None], resid, np.nan), axis=1)
    return dict(pose=pose, trans=trans, scale=scale, vertices=verts, faces=M.f, valid=fitted, residual_mm=resid,
                flagged=fitted & (med > RESIDUAL_FLAG_MM), hand=hand, pklSha256=M.pklSha256)


def site_points(verts, faces, site_face_index, site_face_weight):
    """(T, S, 3) weighted centroid and (T, S, 3) unit normal of each block's MANO faces per frame."""
    v = np.asarray(verts, float); F = np.asarray(faces, int)
    tri = v[:, F]                                            # (T, nF, 3, 3)
    cen = tri.mean(2)
    n = np.cross(tri[:, :, 1] - tri[:, :, 0], tri[:, :, 2] - tri[:, :, 0])
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    S = len(site_face_index); pts = np.full((len(v), S, 3), np.nan); nrm = np.full((len(v), S, 3), np.nan)
    for s in range(S):
        idx = np.asarray(site_face_index[s]); w = np.asarray(site_face_weight[s], float)
        keep = idx >= 0
        if not keep.any():
            continue
        idx, w = idx[keep], w[keep] / w[keep].sum()
        pts[:, s] = np.einsum('f,tfa->ta', w, cen[:, idx])
        m = np.einsum('f,tfa->ta', w, n[:, idx]); nrm[:, s] = m / np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-12)
    return pts, nrm


def mano_npz(times, world, valid, hand, blocks=None):
    """(npz bytes, receipt block) for hand-mano-30hz.npz."""
    import io
    fit = fit_segment(np.asarray(world, float), np.asarray(valid, bool), hand)
    arrays = dict(source_times_s=np.asarray(times, float), mano_pose_axis_angle=fit['pose'].astype(np.float32),
                  mano_trans_m=fit['trans'].astype(np.float32), mano_scale=np.array(fit['scale']),
                  mano_vertices_m=fit['vertices'], mano_faces=fit['faces'].astype(np.int32), mano_valid=fit['valid'],
                  mano_fit_residual_mm=fit['residual_mm'].astype(np.float32), mano_fit_flagged=fit['flagged'],
                  mano_hand=np.array(hand), mano_joint_pairs=np.array([f'{s}->{m}' for s, m in PAIRS]))
    if blocks:
        K = max(len(b['manoFaces']) for b in blocks)
        fi = np.full((len(blocks), K), -1, np.int32); fw = np.zeros((len(blocks), K), np.float32)
        for k, b in enumerate(blocks):
            fi[k, :len(b['manoFaces'])] = [f for f, _ in b['manoFaces']]; fw[k, :len(b['manoFaces'])] = [w for _, w in b['manoFaces']]
        pts, nrm = site_points(np.nan_to_num(fit['vertices'], nan=0.), fit['faces'], fi, fw)
        pts[~fit['valid']] = np.nan; nrm[~fit['valid']] = np.nan
        arrays.update(touch_site_ids=np.array([b['id'] for b in blocks]), touch_site_mano_face_index=fi,
                      touch_site_mano_face_weight=fw, touch_site_mano_point_m=pts.astype(np.float32),
                      touch_site_mano_normal=nrm.astype(np.float32))
    buf = io.BytesIO(); np.savez_compressed(buf, **arrays); data = buf.getvalue()
    r = fit['residual_mm'][fit['valid']]
    block = dict(schema=SCHEMA, version=VERSION, hand=hand, manoPklSha256=fit['pklSha256'], scale=round(fit['scale'], 4),
                 fittedFrames=int(fit['valid'].sum()), flaggedFrames=int(fit['flagged'].sum()),
                 residualMm=dict(median=round(float(np.median(r)), 2), p90=round(float(np.quantile(r, .9)), 2),
                                 max=round(float(r.max()), 2)) if r.size else None,
                 pairs='03 SDK joint -> MANO joint / fingertip vertex: ' + ', '.join(f'{s}->{m}' for s, m in PAIRS),
                 note='touch blocks on MANO faces from 01 W (exact calibrated faces); shape blend shapes not fitted (one scale)')
    return data, block
