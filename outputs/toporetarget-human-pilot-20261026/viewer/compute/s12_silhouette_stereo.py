"""02 helper for S12: stereo silhouette fit of the cup model to both eyes' S1 masks.

White cups give weak dense stereo inside the mask, but their outline is a strong edge in both
eyes. The cup model (recorded profile dimensions) is fitted to both masks at once, so the
range comes from where the outline sits in each eye (stereo disparity of the whole outline):
  * a free signed boundary offset per eye absorbs a few-pixel width difference between the
    two eyes' masks (segmentation/blur), so apparent size does not set the range;
  * outline pixels next to an occluder (hand), an exclusion or the image border are ignored;
  * a support (disc, coaster) merged into the bottom of one mask is cut off and treated as
    unobserved (trim_support), because one-eye support masks made S1 rest poses 4-12 cm high.
Inputs are only 02/01 data: S1 masks, recorded occluder/exclusion masks, the recorded stereo
calibration and the 01 camera pose. No support surface is read. Values are uncalibrated.
"""
import cv2
import numpy as np


FIT = dict(contour_samples=96, boundary_samples=160, f_scale_px=1.5, max_offset_px=4.0, occluder_dilate_px=7,
           min_boundary_px=60, max_rms_px=1.6)


def _boundary(mask, blocked):
    """Mask boundary pixels that are not next to an occluder/exclusion or the image border."""
    m = mask.astype(np.uint8)
    edge = (m - cv2.erode(m, np.ones((3, 3), np.uint8))) > 0
    near = cv2.dilate(blocked.astype(np.uint8), np.ones((FIT['occluder_dilate_px'],) * 2, np.uint8)) > 0
    edge &= ~near
    edge[:2], edge[-2:], edge[:, :2], edge[:, -2:] = False, False, False, False
    ys, xs = np.nonzero(edge)
    return np.stack([xs, ys], 1).astype(float), near


def _sdf(mask):
    m = mask.astype(np.uint8)
    out = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    inside = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    return out - inside  # > 0 outside the mask


def _sample_polygon(poly, n):
    p = np.vstack([poly, poly[:1]])
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    q = np.linspace(0, s[-1], n, endpoint=False)
    k = np.clip(np.searchsorted(s, q, side='right') - 1, 0, len(seg) - 1)
    w = ((q - s[k]) / np.maximum(seg[k], 1e-9))[:, None]
    return p[k] * (1 - w) + p[k + 1] * w


def stereo_silhouette_fit(model, masks, blocked, camera, seeds, free_scale=False):
    """Fit the cup (centre, axis) to both eyes' S1 masks, with a free per-eye boundary offset.

    The two eyes' masks can differ by a few pixels in width (segmentation/blur); a free signed
    offset per eye absorbs that, so the range comes from where the outline sits in each eye
    (stereo disparity of the whole outline) rather than from its apparent size.
    Returns dict(center_ref, axis_ref, offsetsPx, rmsPx, ...) or dict(reason=...).
    """
    from scipy.optimize import least_squares
    from scipy.ndimage import map_coordinates
    if not camera.get('valid'):
        return dict(reason='camera_unavailable')
    R = np.asarray(camera['R_cam_from_reference'], float)
    t = np.asarray(camera['t_cam_from_reference_m'], float)
    feats = []
    for k in (0, 1):
        pts, near = _boundary(masks[k], blocked[k])
        if len(pts) < FIT['min_boundary_px']:
            return dict(reason='too_few_unoccluded_boundary_px', eye=k, pixels=int(len(pts)))
        if len(pts) > FIT['boundary_samples']:
            pts = pts[np.linspace(0, len(pts) - 1, FIT['boundary_samples']).astype(int)]
        feats.append(dict(eye=k, R=R, t=t, pts=pts, sdf=_sdf(masks[k]), near=near))

    def pose(x, a0):
        u = np.cross(a0, [1., 0, 0] if abs(a0[0]) < .8 else [0, 1., 0])
        u /= np.linalg.norm(u)
        v = np.cross(a0, u)
        a = a0 + x[3] * u + x[4] * v
        return x[:3], a / np.linalg.norm(a)

    dims = (model.height, model.rt, model.rb)

    def residuals(x, a0):
        c, a = pose(x, a0)
        if free_scale:
            # Diagnostic only: a free size factor shows whether stereo range and the recorded
            # cup dimensions agree (1.0 = consistent stereo scale).
            model.height, model.rt, model.rb = (v * x[7] for v in dims)
        out = []
        for k, f in enumerate(feats):
            try:
                poly = model.polygon(c, a, f)
            except (ValueError, cv2.error):
                return np.full(2 * (FIT['contour_samples'] + FIT['boundary_samples']), 50.)
            q = _sample_polygon(poly, FIT['contour_samples'])
            H, W = f['sdf'].shape
            inside = (q[:, 0] >= 0) & (q[:, 0] < W - 1) & (q[:, 1] >= 0) & (q[:, 1] < H - 1)
            qi = np.clip(q, 0, [W - 1, H - 1])
            d = map_coordinates(f['sdf'], [qi[:, 1], qi[:, 0]], order=1)
            hidden = f['near'][qi[:, 1].astype(int), qi[:, 0].astype(int)] | ~inside
            r1 = np.where(hidden, 0., d + x[5 + k])
            contour = poly.astype(np.float32).reshape(-1, 1, 2)
            r2 = np.array([-cv2.pointPolygonTest(contour, (float(px), float(py)), True) for px, py in f['pts']]) - x[5 + k]
            r2 = np.concatenate([r2, np.zeros(FIT['boundary_samples'] - len(r2))])
            out += [r1, r2]
        return np.concatenate(out)

    best = None
    for c0, a0 in seeds:
        if c0 is None or a0 is None:
            continue
        a0 = np.asarray(a0, float) / np.linalg.norm(a0)
        x0 = np.concatenate([np.asarray(c0, float), [0., 0., 0., 0.]] + ([[1.]] if free_scale else []))
        # With a free size factor the per-eye offsets are pinned (they would trade off against size).
        off = .01 if free_scale else FIT['max_offset_px']
        lo = np.concatenate([x0[:3] - .25, [-.6, -.6, -off, -off]] + ([[.7]] if free_scale else []))
        hi = np.concatenate([x0[:3] + .25, [.6, .6, off, off]] + ([[1.3]] if free_scale else []))
        try:
            sol = least_squares(residuals, x0, args=(a0,), bounds=(lo, hi), loss='soft_l1',
                                f_scale=FIT['f_scale_px'], x_scale=[.01, .01, .01, .05, .05, 1., 1.] + ([.02] if free_scale else []),
                                max_nfev=300 if free_scale else 200)
        except (ValueError, np.linalg.LinAlgError):
            continue
        finally:
            model.height, model.rt, model.rb = dims
        if best is None or sol.cost < best[0].cost:
            best = (sol, a0)
    if best is None:
        return dict(reason='no_seed')
    sol, a0 = best
    c, a = pose(sol.x, a0)
    r = sol.fun[sol.fun != 0]
    rms = float(np.sqrt(np.mean(np.clip(r, -5, 5) ** 2))) if len(r) else None
    # Visible outline per eye: fraction of the fitted cup contour samples not hidden by an occluder,
    # exclusion or the image border (the fit ignores those pixels).
    visible = []
    for k, f in enumerate(feats):
        try:
            q = _sample_polygon(model.polygon(c, a, f), FIT['contour_samples'])
        except (ValueError, cv2.error):
            visible.append(0.)
            continue
        H, W = f['near'].shape
        inside = (q[:, 0] >= 0) & (q[:, 0] < W - 1) & (q[:, 1] >= 0) & (q[:, 1] < H - 1)
        qi = np.clip(q, 0, [W - 1, H - 1]).astype(int)
        visible.append(float((inside & ~f['near'][qi[:, 1], qi[:, 0]]).mean()))
    result = dict(center_ref=c.tolist(), axis_ref=a.tolist(), offsetsPx=sol.x[5:7].tolist(), rmsPx=rms,
                  visibleOutlineFraction=visible,
                  sizeFactor=float(sol.x[7]) if free_scale else None,
                  medianAbsPx=float(np.median(np.abs(r))) if len(r) else None, nfev=int(sol.nfev),
                  boundaryPx=[int(len(f['pts'])) for f in feats])
    if rms is None or rms > FIT['max_rms_px']:
        result['reason'] = 'poor_silhouette_fit'
    return result


SUPPORT = dict(rewiden=1.15, rewiden_px=4, beyond_rim=1.04, height_excess=1.15, margin_rows=2)


def _cut(mask, cut, info):
    out = mask.copy()
    out[cut:] = False
    unobserved = np.zeros_like(mask)
    unobserved[cut:] = mask[cut:]
    unobserved = cv2.dilate(unobserved.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    return out, unobserved, dict(info, trimmed=True, cutRow=int(cut), removedPx=int(mask.sum() - out.sum()))


def trim_support(mask, other=None):
    """Remove a support (disc, coaster) merged into the bottom of a cup mask.

    Below its widest (rim) row a cup silhouette only narrows. (1) If the width narrows and then
    widens again by > 15 % to beyond the rim width, the lower part is something under the cup
    (a hand gap in the body re-widens only up to the rim width). (2) If this eye's mask is
    > 15 % taller than the other eye's (the two eyes see the cup with the same height), the extra
    bottom rows are cut. The cut rows are returned as unobserved: the cup bottom there is hidden
    inside the support's mask, not absent. Returns (mask, unobserved, info).
    """
    rows = np.flatnonzero(mask.any(1))
    none = (mask, np.zeros_like(mask), dict(trimmed=False))
    if len(rows) < 10:
        return none
    top, bottom = rows[0], rows[-1]
    widths = np.array([np.count_nonzero(mask[y]) for y in range(top, bottom + 1)])
    peak = int(np.argmax(widths[:max(3, len(widths) // 2)]))
    low, low_at = widths[peak], peak
    for k in range(peak + 1, len(widths)):
        if widths[k] < low:
            low, low_at = widths[k], k
        elif (widths[k] > SUPPORT['rewiden'] * low and widths[k] - low >= SUPPORT['rewiden_px']
              and widths[k:].max() > SUPPORT['beyond_rim'] * widths[peak]):
            # Wider again than the rim itself: a support, not a hand gap in the cup body.
            return _cut(mask, top + low_at - SUPPORT['margin_rows'], dict(rule='rewidening', minWidthPx=int(low),
                                                                          rimWidthPx=int(widths[peak])))
    if other is not None:
        orow = np.flatnonzero(other.any(1))
        if len(orow) >= 10:
            h, ho = bottom - top + 1, orow[-1] - orow[0] + 1
            if h > SUPPORT['height_excess'] * ho:
                return _cut(mask, top + ho + SUPPORT['margin_rows'], dict(rule='taller_than_other_eye', heightPx=int(h),
                                                                         otherHeightPx=int(ho)))
    return none
