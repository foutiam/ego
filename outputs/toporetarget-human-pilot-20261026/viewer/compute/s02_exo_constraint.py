"""Optional EXO lateral constraint for a 02 consumer (S4 + touch v3 builds its own factor; this is a thin helper).

EXO is monocular: for an exposure where EXO sees the cup, the cup centre lies (approximately) on the EXO ray through the
visible cup-mask centroid. The helper returns that ray and a pixel sigma; it constrains the 2 DoF perpendicular to the
ray only (no depth along it, no tilt). Source: the base's exo-masks.npz (compute/s02_exo_masks.py) and the delivery's
EXO camera (s02_seg_source.exo_view). Interface: outputs/dev02-exo-20261130/INTERFACE.md.

  exo_factors(seg, idx, times=None, model=None) -> None | dict
  decode(npz, kind, k) -> bool mask (H, W) of exposure k ('cup' | 'hand')
  lateral_residual(center, origin, direction) -> (2,) m, the offset of a 3D point from the ray, in a ray-normal basis
"""
import json
from pathlib import Path
import sys

import numpy as np

VIEWER = Path(__file__).resolve().parents[1]
ROOT = VIEWER.parents[2]
for p in (str(ROOT / 'scripts'), str(ROOT / 'code'), str(VIEWER / 'compute')):
    if p not in sys.path:
        sys.path.insert(0, p)

CONFIG = dict(base_px=12., min_visible=.3, min_area_px=1500, border_px=3)


def decode(z, kind, k):
    from s02_exo_masks import unrle
    W, H = (int(x) for x in z['size'])
    idx = z[f'{kind}_rle_index']
    return unrle(z[f'{kind}_rle'][idx[k]:idx[k + 1]], (H, W))


def masks_of(seg):
    """(npz, base pointer) of the base's EXO masks, or (None, None)."""
    from s02_base import load_base, _abs
    base = load_base(seg, require_current=False)
    p = base['pointer']
    if not p.get('exoMasksUrl'):
        return None, None
    return np.load(_abs(p['exoMasksUrl'], p), allow_pickle=False), p


def exo_factors(seg, idx, times=None, model=None):
    """Per 02 exposure in idx: EXO ray through the visible cup centroid (world), its sigma and a validity mask;
    None without EXO / masks. times and model are accepted for the agreed signature (not needed by the ray form)."""
    import cv2
    z, pointer = masks_of(seg)
    if z is None:
        return None
    from s02_seg_source import source_inputs, exo_view
    exo = exo_view(source_inputs(seg).view)
    if exo is None or exo['sha256'] != pointer['exo']['sha256']:
        return None
    idx = np.asarray(idx, int)
    T = exo['T_world_from_camera']
    R, t = T[:3, :3], T[:3, 3]
    W, H = exo['size']
    cen = np.asarray(z['cup_centroid'], float)[idx]
    vis = np.asarray(z['visible_fraction'], float)[idx]
    area = np.asarray(z['cup_area'], float)[idx]
    bbox = np.asarray(z['cup_bbox'], float)[idx]
    b = CONFIG['border_px']
    inside = (bbox[:, 0] > b) & (bbox[:, 1] > b) & (bbox[:, 2] < W - 1 - b) & (bbox[:, 3] < H - 1 - b)
    valid = (np.asarray(z['exo_frame'])[idx] >= 0) & np.isfinite(cen).all(1) & np.isfinite(vis) & \
        (vis >= CONFIG['min_visible']) & (area >= CONFIG['min_area_px']) & inside
    d = np.full((len(idx), 3), np.nan)
    ok = np.isfinite(cen).all(1)
    if ok.any():
        n = cv2.undistortPoints(cen[ok].reshape(-1, 1, 2).astype(np.float64), exo['K'], exo['D']).reshape(-1, 2)
        rays = np.c_[n, np.ones(len(n))] @ R.T
        d[ok] = rays / np.linalg.norm(rays, axis=1, keepdims=True)
    sigma_px = np.where(valid, CONFIG['base_px'] / np.clip(vis, 1e-3, 1), np.nan)
    f = float(exo['K'][0, 0])
    return dict(valid=valid, centroid_px=cen, ray_origin=t.copy(), ray_dir=d, sigma_px=sigma_px, sigma_rad=sigma_px / f,
                visible_fraction=vis, dt_s=np.asarray(z['dt_s'], float)[idx], sha256=exo['sha256'],
                frame=exo['worldId'], units=dict(ray_origin='m', ray_dir='unit', sigma_px='px', sigma_rad='rad'))


def lateral_residual(center, origin, direction):
    """Offset (m) of a 3D point from a ray, in a fixed basis normal to the ray (2-vector)."""
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    v = np.asarray(center, float) - np.asarray(origin, float)
    a = np.cross(d, [0, 0, 1.]) if abs(d[2]) < .9 else np.cross(d, [1., 0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(d, a)
    return np.array([v @ a, v @ b])


def consistency(seg, centers, rotations, model):
    """Cross-view check: the 07 model rendered in EXO at each 02 pose vs the EXO cup mask (hand pixels ignored).
    centers (n,3) / rotations (n,3,3) world (None rows skipped). None without EXO masks; else dict of per-exposure
    iou, centroid error (px), visibility flag and a summary."""
    z, pointer = masks_of(seg)
    if z is None:
        return None
    from s02_seg_source import source_inputs, exo_view
    from s02_exo_masks import _silhouette
    exo = exo_view(source_inputs(seg).view)
    if exo is None or exo['sha256'] != pointer['exo']['sha256']:
        return None
    n = len(centers)
    iou = np.full(n, np.nan); cerr = np.full(n, np.nan); seen = np.zeros(n, bool)
    area = np.asarray(z['cup_area'], float)
    for k in range(n):
        if centers[k] is None or rotations[k] is None or int(z['exo_frame'][k]) < 0 or area[k] < CONFIG['min_area_px']:
            continue
        cup, hand = decode(z, 'cup', k), decode(z, 'hand', k)
        pm = _silhouette(exo, model, np.asarray(centers[k], float), np.asarray(rotations[k], float))
        if not pm.any():
            continue
        occl = float((pm & hand).sum() / pm.sum())
        a, b = pm & ~hand, cup & ~hand
        u = (a | b).sum()
        iou[k] = float((a & b).sum() / u) if u else np.nan
        if a.any() and b.any():
            ya, xa = np.nonzero(a); yb, xb = np.nonzero(b)
            cerr[k] = float(np.hypot(xa.mean() - xb.mean(), ya.mean() - yb.mean()))
        seen[k] = occl < .5
    v = seen & np.isfinite(iou)
    st = lambda x: dict(n=int(len(x)), median=round(float(np.median(x)), 3), p10=round(float(np.percentile(x, 10)), 3),
                        p90=round(float(np.percentile(x, 90)), 3)) if len(x) else None
    return dict(iou=iou, centroidPx=cerr, exoVisible=seen,
                summary=dict(exoVisible=int(v.sum()), iou=st(iou[v]), centroidPx=st(cerr[v & np.isfinite(cerr)]),
                             iouBelow05=int((iou[v] < .5).sum()), sha256=exo['sha256'], port=exo.get('port'),
                             rule='07 model at the 02 pose rendered in EXO vs the EXO SAM 2 cup mask, hand pixels ignored'))
