"""Frame-local multi-start silhouette fitting for a fixed rotational object.

Inputs are observations already screened by the caller, a projection model,
and numerical seeds from information available at the frame. This module does
not read datasets, create masks, choose the target or turn a fit into truth.
"""
from __future__ import annotations

import numpy as np
import cv2
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

from generic_cup_estimator import _boundary, _edge_distance, _image_residual, unit


def make_full_silhouette_feature(feature, raw_mask):
    """Use the supplied current image's full mask, never unknown cut edges.

    Full-visibility and object-identity eligibility must be established by the
    caller. For partial visibility this conversion is prohibited.
    """
    if not feature.get('full', False):
        raise ValueError('Complete silhouette is not qualified')
    mask = np.asarray(raw_mask)
    if mask.ndim != 2 or mask.shape != np.asarray(feature['distance']).shape:
        raise ValueError('Mask and image grid do not match')
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError('Empty full silhouette')
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(float)
    if len(contour) < 3:
        raise ValueError('Insufficient full silhouette')
    contour = contour[np.linspace(0, len(contour)-1, min(80, len(contour))).astype(int)]
    edge = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(edge, [contour.astype(int)], -1, 1, 1)
    return dict(feature, mask=mask > 0, points=contour,
                distance=cv2.distanceTransform(1-edge, cv2.DIST_L2, 3))


def _axis_frame(axis):
    axis = np.asarray(axis, dtype=float)
    if axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-9:
        raise ValueError('Invalid seed axis')
    axis = unit(axis)
    guide = np.eye(3)[np.argmin(np.abs(axis))]
    u = unit(np.cross(axis, guide))
    return axis, u, np.cross(axis, u)


def _feature_residual(model, center, axis, feature, pixel_scale):
    if not feature.get('full', False):
        # Preserve the existing partial-visibility model: unknown occlusion is
        # not reinterpreted as measured background.
        return np.r_[_image_residual(model, center, axis, feature) * (2.5 / pixel_scale),
                     rim_residual(model,center,axis,feature)/pixel_scale]
    polygon = np.asarray(model.polygon(center, axis, feature), dtype=float)
    if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3 or not np.isfinite(polygon).all():
        raise ValueError('Projection polygon is invalid')
    forward = _edge_distance(feature['points'], polygon, signed=True)
    boundary = _boundary(polygon, count=80)
    reverse = map_coordinates(feature['distance'], [boundary[:, 1], boundary[:, 0]],
                              order=1, mode='constant', cval=40.)
    return np.r_[forward, reverse, rim_residual(model,center,axis,feature)] / pixel_scale


def rim_residual(model, center, axis, feature):
    """Known physical mouth circle against a source-image conic hypothesis."""
    observed=feature.get('rim_pixels')
    if observed is None:return np.zeros(0)
    from ego_capture.hand_openxr_tracking import project_points
    points=model.camera_points(center,axis,feature)[32:]
    if np.any(points[:,2]<=0):return np.full(24,100.+max(0.,-points[:,2].min())*1000.)
    projected=project_points(points,model.cams[feature['eye']])
    theta=np.arange(24)*2*np.pi/24;directions=np.c_[np.cos(theta),np.sin(theta)]
    return np.max(projected@directions.T,axis=0)-np.max(np.asarray(observed)@directions.T,axis=0)


def semantic_image_residual(model, center, axis, feature):
    return np.r_[_image_residual(model,center,axis,feature),rim_residual(model,center,axis,feature)/2.5]


def fit_visual_frame(model, features, seeds, *, max_nfev=70, max_starts=12,
                     pixel_scale=2., f_scale=2., max_rms_px=3., check=None):
    """Fit same-frame qualified observations; return multiple hypotheses.

    Each seed is a mapping with ``center`` and ``axis`` in the model reference
    coordinate system and optional ``name``. Callers must ensure frame/eye and
    identity provenance, calibrated image model and seed temporal availability.
    Partial masks use the existing partial visibility residual. Full masks use
    symmetric silhouette residuals, following the earlier offline experiment.
    Pixel thresholds only reject gross mismatches, not certify pose accuracy.
    """
    check = check or (lambda: None)
    features, seeds = list(features), list(seeds)
    if not features or not seeds or not 1 <= len(seeds) <= max_starts:
        raise ValueError('Need qualified views and 1..max_starts seeds')
    if max_nfev < 1 or not np.isfinite([pixel_scale, f_scale, max_rms_px]).all() or min(pixel_scale, f_scale, max_rms_px) <= 0:
        raise ValueError('Invalid solver parameters')
    for feature in features:
        points = np.asarray(feature.get('points'), dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or not len(points) or not np.isfinite(points).all():
            raise ValueError('Each view needs finite observation points')
    candidates = []
    for i, seed in enumerate(seeds):
        check()
        c0 = np.asarray(seed['center'], dtype=float)
        if c0.shape != (3,) or not np.isfinite(c0).all():
            raise ValueError('Invalid seed center')
        a0, u, v = _axis_frame(seed['axis'])

        def unpack(q):
            return c0 + q[:3], unit(a0 + q[3]*u + q[4]*v)

        def residual(q):
            check()
            c, a = unpack(q)
            return np.concatenate([_feature_residual(model, c, a, f, pixel_scale) for f in features])

        def jacobian(q):
            # Explicit absolute differences avoid zero derivatives through
            # OpenCV's float32 hull, as used in the historical fitter.
            steps = np.array([2e-5, 2e-5, 2e-5, 2e-4, 2e-4])
            cols = []
            for j, step in enumerate(steps):
                hi, lo = q.copy(), q.copy(); hi[j] += step; lo[j] -= step
                cols.append((residual(hi)-residual(lo))/(2*step))
            return np.column_stack(cols)

        try:
            result = least_squares(residual, np.zeros(5), jac=jacobian,
                                   bounds=(np.r_[[-.35]*3, [-5.]*2], np.r_[[.35]*3, [5.]*2]),
                                   x_scale=[.04, .04, .04, .4, .4],
                                   loss='soft_l1', f_scale=f_scale, max_nfev=max_nfev)
            center, axis = unpack(result.x)
            per_view = []
            for feature in features:
                scaled = _feature_residual(model, center, axis, feature, pixel_scale)
                rms = float(np.sqrt(np.mean((scaled*pixel_scale)**2)))
                per_view.append(dict(eye=int(feature['eye']), rms_px=rms,
                                     full_contour=bool(feature.get('full', False))))
            finite = np.isfinite(center).all() and np.isfinite(axis).all()
            depths = []
            for f in features:
                point = np.asarray(f['R']) @ center + np.asarray(f['t'])
                if int(f['eye']) == 1:
                    point = np.asarray(model.r10) @ point + np.asarray(model.t10)
                depths.append(float(point[2]))
            eligible = bool(finite and result.success and all(z > 0.12 and z < 1.5 for z in depths)
                            and all(x['rms_px'] <= max_rms_px for x in per_view))
            singular = np.linalg.svd(result.jac, compute_uv=False)
            condition = float(singular[0]/singular[-1]) if len(singular) and singular[-1] > 1e-12 else None
            candidates.append(dict(seed=str(seed.get('name', i)), center_reference_m=center.tolist(),
                                   axis_reference=axis.tolist(), cost=float(result.cost),
                                   nfev=int(result.nfev), success=bool(result.success),
                                   eligible=eligible, per_view=per_view, condition=condition,
                                   is_metric_truth=False))
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            candidates.append(dict(seed=str(seed.get('name', i)), success=False, eligible=False,
                                   error=str(error), is_metric_truth=False))
    accepted = [x for x in candidates if x['eligible']]
    accepted.sort(key=lambda x: x['cost'])
    return dict(status='candidate' if accepted else 'unknown', best=accepted[0] if accepted else None,
                candidates=candidates, qualified_for_precise_retargeting=False,
                axial_yaw_observable=False, frame_inputs_are_truth=False)
