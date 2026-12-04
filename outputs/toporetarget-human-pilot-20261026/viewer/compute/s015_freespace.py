"""Node 1.5: ground-truth-free free-space check of a (completed) object model (2026-12-01).

A completed model claims surface where the reconstruction saw none (the back of a fruit or a carton). Any ego frame
whose depth ray passes a model point and measures something clearly BEHIND it has seen empty space there: the point is
carved. Hands and other occluders are in front of the object, so they never carve. A model that is too large in an
unobserved direction is carved by the frames that saw past it; a model that is right (or too small) is not.

  carvedFraction  share of checked model surface points carved by >= min_frames frames AND by >= ratio of the frames
                  that tested them (a few frames with a bad pose do not carve; lower is better)
  checkedFraction share of model surface points that at least one frame could test (coverage of the check)
Inputs: the reconstruction work dir (seq depth / mask / K, p2p poses, final.json centre); writes nothing.
"""
import json
from pathlib import Path

import numpy as np

RULE = dict(tol_m=0.01, min_frames=3, ratio=0.2, samples=6000, frame_stride=2, edge_px=3)


def _points(mesh, samples, seed=0):
    import trimesh
    return trimesh.sample.sample_surface(mesh, samples, seed=seed)[0]


def free_space(work, mesh, rule=None, centre=None):
    """mesh: trimesh in the finalize (centred) frame of work. Returns {carvedFraction, checkedFraction, ...}."""
    from s015_prep import load_seq
    r = dict(RULE, **(rule or {}))
    work = Path(work)
    fin = json.loads((work / 'final.json').read_text(encoding='utf-8'))
    z = load_seq(work / 'seq')
    T = np.load(work / 'p2p' / 'poses.npz', allow_pickle=False)['T_cam_obj']
    K = np.asarray(z['K'], float)
    dropped = set(fin.get('droppedFrames') or [])
    P = _points(mesh, r['samples']) + np.asarray(fin['centreM'] if centre is None else centre)
    carve = np.zeros(len(P), int)
    tested = np.zeros(len(P), int)
    e = r['edge_px']
    for k in range(0, len(T), r['frame_stride']):
        if k in dropped or not np.isfinite(T[k]).all():
            continue
        depth = z['depth'][k]
        H, W = depth.shape
        Pc = P @ T[k][:3, :3].T + T[k][:3, 3]
        zc = Pc[:, 2]
        ok = zc > .05
        u = np.full(len(P), -1)
        v = np.full(len(P), -1)
        u[ok] = np.round(K[0, 0] * Pc[ok, 0] / zc[ok] + K[0, 2]).astype(int)
        v[ok] = np.round(K[1, 1] * Pc[ok, 1] / zc[ok] + K[1, 2]).astype(int)
        ok &= (u >= e) & (u < W - e) & (v >= e) & (v < H - e)
        idx = np.nonzero(ok)[0]
        if not len(idx):
            continue
        # min over a small window: a depth edge (object silhouette) must not carve
        win = np.stack([depth[v[idx] + dv, u[idx] + du] for dv in (-e, 0, e) for du in (-e, 0, e)], 1)
        valid = (win > 0).all(1)
        dmin = win.min(1)
        tested[idx[valid]] += 1
        carve[idx[valid & (dmin > zc[idx] + r['tol_m'])]] += 1
    checked = tested > 0
    carved = (carve >= r['min_frames']) & (carve >= r['ratio'] * np.maximum(tested, 1))
    return dict(carvedFraction=round(float(carved[checked].mean()) if checked.any() else float('nan'), 4),
                checkedFraction=round(float(checked.mean()), 4), points=int(len(P)),
                framesUsed=int(len(range(0, len(T), r['frame_stride'])) - len(dropped & set(range(0, len(T), r['frame_stride'])))),
                rule=r)
