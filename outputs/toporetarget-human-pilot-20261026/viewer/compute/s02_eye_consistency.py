"""Two-eye identity consistency of the 02 target masks (development switch S4_EYE_CHECK=1, default off).

Per exposure, on the rectified stereo pair (v7_stereo_pointcloud.StereoCloud): the target mask centroids of both eyes
must lie on the same epipolar row and their disparity must give the depth the eye-0 stereo depth (FoundationStereo,
02 depth cache) measures on the eye-0 mask. A mask pair that fails says the two eyes track different things (e.g.
eye 1 on the glove's wrist module while eye 0 is on the cup); which eye is wrong is decided with the pose evidence
(FoundationPose per-eye mask agreement) in s4_track.py, per exposure and per eye.

  consistency(cup0_rect, cup1_rect, depth0, Q) -> dict(consistent, epipolarPx, epipolarTolPx, disparityDepthM,
                                                       stereoDepthM, depthRatio, reason)
"""
import numpy as np

CONFIG = dict(min_pixels=80, epi_tol_px=20., epi_tol_frac=.35, depth_tol=.35)


def _centroid(m):
    ys, xs = np.nonzero(m)
    return float(xs.mean()), float(ys.mean()), float(ys.max() - ys.min() + 1)


def consistency(cup0_rect, cup1_rect, depth0, Q):
    """cup0_rect / cup1_rect: target masks remapped to each eye's rectified grid; depth0: eye-0 rectified depth (m,
    0 = unknown) or None; Q: StereoCloud.Q. disparity = x0 - x1 for either eye order (s4_stereo_depth convention)."""
    out = dict(consistent=None, epipolarPx=None, epipolarTolPx=None, disparityDepthM=None, stereoDepthM=None,
               depthRatio=None, reason=None)
    if cup0_rect.sum() < CONFIG['min_pixels'] or cup1_rect.sum() < CONFIG['min_pixels']:
        out['reason'] = 'mask too small in an eye'
        return out
    x0, y0, h0 = _centroid(cup0_rect)
    x1, y1, h1 = _centroid(cup1_rect)
    epi = abs(y0 - y1)
    tol = max(CONFIG['epi_tol_px'], CONFIG['epi_tol_frac'] * min(h0, h1))
    out.update(epipolarPx=round(epi, 1), epipolarTolPx=round(tol, 1))
    disp = x0 - x1
    w = Q[3, 2] * disp + Q[3, 3]
    zd = float(Q[2, 3] / w) if abs(w) > 1e-9 else None
    out['disparityDepthM'] = round(zd, 3) if zd is not None else None
    reasons = []
    if epi > tol:
        reasons.append('centroids off the epipolar row')
    if zd is None or not (.1 < zd < 3.):
        reasons.append('disparity gives no valid depth')
    if depth0 is not None:
        d = depth0[cup0_rect & (depth0 > 0)]
        if len(d) >= 30:
            zs = float(np.median(d))
            out['stereoDepthM'] = round(zs, 3)
            if zd is not None and zs > 0:
                ratio = abs(zd - zs) / zs
                out['depthRatio'] = round(ratio, 3)
                if ratio > CONFIG['depth_tol']:
                    reasons.append('disparity depth differs from stereo depth')
    out['consistent'] = not reasons
    out['reason'] = '; '.join(reasons) or None
    return out
