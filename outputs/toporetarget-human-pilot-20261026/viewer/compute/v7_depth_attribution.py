"""Recheck stereo conflicts after excluding geometrically supported foreground occlusion."""
import numpy as np

from v7_depth_evidence import assess
from v7_editor_stationary import _first_frustum_hit
from v7_stationary_memory import PRECONTACT

VERSION = 'bilateral-wrist-foreground-v1'
MIN_FOREGROUND_FRACTION = .50


def recheck_foreground(model, pose, context, hand):
    """Use camera rays and recorded wrist location, never model residual alone."""
    if hand is None or context.get('status') != 'usable':
        return None
    rotation = np.asarray(context['camera']['R_cam_from_reference'])
    translation = np.asarray(context['camera']['t_cam_from_reference_m'])
    origins = (-rotation.T @ translation,
               -rotation.T @ (translation + model.r10.T @ model.t10))
    weights = context['weights']
    points = context['points']
    relevant = np.flatnonzero((weights > 0.) & (
        np.linalg.norm(points - hand[1], axis=1) <= PRECONTACT['max_foreground_hand_offset_m']))
    if not len(relevant):
        return None
    foreground = np.ones(len(relevant), dtype=bool)
    for origin in origins:
        rays = points[relevant] - origin
        distance = np.linalg.norm(rays, axis=1)
        front = _first_frustum_hit(model, origin, rays / np.maximum(distance[:, None], 1e-8), pose)
        foreground &= np.isfinite(front) & (front-distance >= PRECONTACT['min_foreground_margin_m'])
    removed = relevant[foreground]
    if not len(removed):
        return None
    # Weight fraction is relative to the full candidate projection, including
    # points outside the recorded wrist neighborhood.
    active = np.flatnonzero(weights > 0.)
    on_model_rays = np.ones(len(active), dtype=bool)
    for origin in origins:
        rays = points[active]-origin
        length = np.linalg.norm(rays, axis=1)
        on_model_rays &= np.isfinite(_first_frustum_hit(
            model, origin, rays / np.maximum(length[:, None], 1e-8), pose))
    fraction = float(weights[removed].sum() / max(weights[active[on_model_rays]].sum(), 1e-8))
    if fraction < MIN_FOREGROUND_FRACTION:
        return None
    filtered = weights.copy()
    filtered[removed] = 0.
    evidence = assess(model, pose, dict(context, weights=filtered))
    return dict(filtered=evidence, nearer_wrist_points=len(removed), removed_weight_fraction=fraction,
                policy=VERSION, independent_ground_truth=False)
