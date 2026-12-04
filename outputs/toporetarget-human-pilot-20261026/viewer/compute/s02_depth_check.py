"""Depth consistency of a 02 pose measurement (development switch S4_DEPTH_CHECK=1, default off).

The 07 object surface at the measured pose (rectified eye-0 camera, FoundationPose convention poseRect) is rendered
as a point z-buffer and compared with the 02 FoundationStereo depth on the target mask pixels the hand does not cover:
d = stereo - model per pixel (m; positive: the stereo surface is farther than the pose). Occluders in front of the
object (fingers the hand mask misses) only make d negative on some pixels, so the decision uses the far side of the
distribution: p80(d) < -max_residual_m (even the farthest object pixels are well in front of the pose: the pose is
too far / behind the surface) or p50(d) > +max_residual_m (the pose floats in front of the seen surface) rejects.

  surface_points(mesh, n) -> (n, 3) object-frame points (sampled once per object)
  residual(pose_rect, pts, K, depth, mask, hand=None) -> dict(residualM, pixels) | None (too few pixels)
"""
import numpy as np

CONFIG = dict(max_residual_m=.03, min_pixels=40, points=20000)


def surface_points(mesh, n=None):
    import trimesh
    pts, _ = trimesh.sample.sample_surface(mesh, n or CONFIG['points'], seed=0)
    return np.asarray(pts, float)


def render_depth(pose_rect, pts, K, shape):
    T = np.asarray(pose_rect, float)
    P = pts @ T[:3, :3].T + T[:3, 3]
    P = P[P[:, 2] > .05]
    uv = P @ np.asarray(K, float).T
    u = np.round(uv[:, 0] / uv[:, 2]).astype(int)
    v = np.round(uv[:, 1] / uv[:, 2]).astype(int)
    H, W = shape
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    zb = np.full((H, W), np.inf, np.float32)
    np.minimum.at(zb, (v[ok], u[ok]), P[ok, 2].astype(np.float32))
    zb[np.isinf(zb)] = 0
    return zb


def residual(pose_rect, pts, K, depth, mask, hand=None):
    zb = render_depth(pose_rect, pts, K, depth.shape)
    sel = mask & (depth > 0) & (zb > 0)
    if hand is not None:
        sel &= ~hand
    if sel.sum() < CONFIG['min_pixels']:
        return None
    dd = depth[sel] - zb[sel]
    p50, p80 = (float(v) for v in np.percentile(dd, [50, 80]))
    thr = CONFIG['max_residual_m']
    return dict(residualM=p50, residualP80M=p80, pixels=int(sel.sum()), reject=bool(p80 < -thr or p50 > thr))
