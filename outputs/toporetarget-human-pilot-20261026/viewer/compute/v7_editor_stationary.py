"""Stationary candidates tied to a saved editor pose and current stereo pixels."""

import cv2
import numpy as np

from v7_candidate_sequence import CONFIG as PATH_CONFIG, point
from v7_joint_attachment import _axis_angle
from v7_model_guided_masks import project_initialization
from v7_stationary_memory import CONFIG as MEMORY, PRECONTACT, precontact_image_support, stereo_source_disparities

VERSION = 'v7-saved-model-stationary-stereo-v1'
CANDIDATE_ID = 'editor-model:stationary-bracket'


def _first_frustum_hit(model, origin, rays, pose):
    """Compute the front of the model envelope on each camera ray."""
    center, axis = pose
    offset = origin - center
    height = model.height / 2.
    radius_mid = (model.rt + model.rb) / 2.
    taper = (model.rt - model.rb) / model.height
    origin_z = float(offset @ axis)
    ray_z = rays @ axis
    origin_radial = offset - origin_z * axis
    ray_radial = rays - ray_z[:, None] * axis
    a = np.einsum('ij,ij->i', ray_radial, ray_radial) - (taper * ray_z)**2
    radius_at_origin = radius_mid + taper * origin_z
    b = 2. * (ray_radial @ origin_radial - radius_at_origin * taper * ray_z)
    c = float(origin_radial @ origin_radial) - radius_at_origin**2
    discriminant = b*b - 4.*a*c
    root = np.sqrt(np.maximum(0., discriminant))
    with np.errstate(divide='ignore', invalid='ignore'):
        side = np.stack([(-b-root)/(2.*a), (-b+root)/(2.*a)])
        cap = (np.array([-height, height])[:, None] - origin_z) / ray_z
        cap_radial = np.linalg.norm(origin_radial + cap[:, :, None] * ray_radial, axis=2)
        side_valid = (side > 0.) & (np.abs(origin_z + side * ray_z) <= height) & (discriminant >= 0.)
    cap_valid = (cap > 0.) & (cap_radial <= np.array([model.rb, model.rt])[:, None])
    return np.min(np.vstack((np.where(side_valid, side, np.inf),
                             np.where(cap_valid, cap, np.inf))), axis=0)


def stereo_surface_support(stereo, row, eyes, pose, hand):
    """Compare LR-consistent disparity to the saved cup, excluding visible glove depth."""
    disparities = stereo_source_disparities(stereo, eyes)
    if disparities is None:
        return None
    center, axis = pose
    model = stereo.model
    projection = dict(row, center_reference_m=center, axis_reference=axis)
    shape = stereo.size[::-1]
    try:
        regions = [cv2.remap(project_initialization(model, projection, eye, shape)[1].astype('uint8'),
                             *stereo.maps[eye], cv2.INTER_NEAREST) > 0 for eye in (0, 1)]
    except (ValueError, cv2.error):
        return None
    y, x = np.nonzero(regions[0])
    left, right = disparities
    delta = left[y, x].astype(np.float32) / 16.
    peer = np.rint(x - delta).astype(int)
    limit = shape[1]
    in_image = (peer >= 0) & (peer < limit)
    peer = np.clip(peer, 0, limit-1)
    matched = (in_image & (delta * stereo.sign > 0.) & regions[1][y, peer]
               & (np.abs(delta + right[y, peer] / 16.) <= 1.))
    pixels = np.column_stack((x[matched], y[matched], delta[matched])).astype(np.float32)
    minimum = PRECONTACT['min_occlusion_matches']
    if len(pixels) < minimum:
        return None
    rectified = cv2.perspectiveTransform(pixels[:, None, :], stereo.Q)[:, 0, :]
    usable = np.isfinite(rectified).all(1) & (rectified[:, 2] > .15) & (rectified[:, 2] < 1.5)
    camera = row['camera']
    rotation = np.asarray(camera['R_cam_from_reference'])
    translation = np.asarray(camera['t_cam_from_reference_m'])
    world = (rectified[usable] @ stereo.R0 - translation) @ rotation
    origin = -rotation.T @ translation
    rays = world - origin
    distance = np.linalg.norm(rays, axis=1)
    front = _first_frustum_hit(model, origin, rays / distance[:, None], pose)
    reaches_model = np.isfinite(front)
    nearer_hand = (reaches_model & (front - distance >= PRECONTACT['min_foreground_margin_m'])
                   & (np.linalg.norm(world - hand[1], axis=1) <= PRECONTACT['max_foreground_hand_offset_m']))
    remaining = world[reaches_model & ~nearer_hand] - center
    if len(remaining) < minimum:
        return None
    z = remaining @ axis
    radial = np.linalg.norm(remaining - z[:, None] * axis, axis=1)
    radius = model.rb + np.clip(z / model.height + .5, 0., 1.) * (model.rt - model.rb)
    surface = np.hypot(radial - radius, np.maximum(0., np.abs(z) - model.height / 2.))
    median_mm = float(np.median(surface) * 1000.)
    near = int(np.count_nonzero(surface * 1000. <= PRECONTACT['max_anchor_depth_mm']))
    fraction = near / len(remaining)
    return dict(supported=(near >= minimum and median_mm <= PRECONTACT['max_anchor_depth_mm']
                           and fraction >= PRECONTACT['min_anchor_depth_support']),
                inlier_pixels=near, tested_pixels=len(remaining), near_fraction=fraction,
                surface_median_mm=median_mm, nearer_hand_pixels=int(nearer_hand.sum()))


def _contradictory_stereo(bank, pose):
    for candidate in bank:
        depth = candidate.get('stereo_depth_check') or {}
        if (candidate.get('accepted') and not candidate.get('mask_repair_conditioned')
                and depth.get('status') == 'screened' and depth.get('gross_conflict') is False
                and depth.get('weighted_median_mm', float('inf')) <= PRECONTACT['max_anchor_depth_mm']
                and depth.get('weighted_within_12mm', 0.) >= PRECONTACT['min_anchor_depth_support']):
            center, axis = point(candidate)
            if (np.linalg.norm(center - pose[0]) > MEMORY['anchor_distance_m']
                    or _axis_angle(axis, pose[1]) > MEMORY['anchor_axis_rad']):
                return True
    return False


def build_stationary_candidates(rows, eyes_by_frame, banks, sensor, stereo, anchor, pose, *, first_index):
    """Search from an accepted mark to a later stereo witness before contact."""
    report = dict(version=VERSION, anchor_index=first_index + anchor, observations=[], proposed_indices=[])
    if sensor is None or stereo is None:
        return {}, dict(report, stop_reason='source_stereo_or_tactile_unavailable')
    anchor_fit = next((c for c in banks[anchor] if c.get('accepted')
                       and c.get('candidate_id') == 'editor-model:given_pose'), None)
    if anchor_fit is None:
        return {}, dict(report, stop_reason='saved_model_lacks_same_exposure_stereo_support')
    contact = sensor['contacts']
    raw = sensor['raw']
    pressure = raw['finger_delta_counts']
    baseline = pressure[first_index + anchor]
    rise = np.maximum(1., raw['primary_on_counts'] - raw['primary_off_counts'])
    first_t = rows[anchor]['time_s']
    confirmed, proposals = [], {}
    for j in range(anchor, len(rows)):
        index = first_index + j
        row = rows[j]
        t = row['time_s']
        reason = None
        if (not contact[index]['known'] or contact[index]['opposed']
                or np.any(pressure[index] - baseline >= rise)):
            reason = 'tactile_rise_or_grasp_or_unknown'
        elif (t - first_t > PRECONTACT['max_seconds'] or not row['camera'].get('valid')
                or j > anchor and t - rows[j-1]['time_s'] > MEMORY['max_exposure_gap_s']
                or sensor['hands'][index] is None):
            reason = 'source_hand_camera_or_time_unavailable'
        elif _contradictory_stereo(banks[j], pose):
            reason = 'stereo_supports_a_different_pose'
        if reason:
            report.update(stop_reason=reason, stopped_at=index)
            break
        local = precontact_image_support(stereo.model, row, eyes_by_frame[j], pose)
        rim = (len(local) == 2 and all(item['visible_rim_points'] >= PRECONTACT['min_visible_rim_points']
               and item['rim_edge_match'] >= PRECONTACT['min_rim_edge_fraction'] for item in local))
        visible_mask = any(item['visible_mask_support'] >= PRECONTACT['min_visible_mask_fraction']
                           for item in local)
        depth = stereo_surface_support(stereo, row, eyes_by_frame[j], pose, sensor['hands'][index]) if rim else None
        stereo_supported = bool(depth and depth['supported'] and visible_mask)
        report['observations'].append(dict(index=index, bilateral_rim=rim, target_mask_support=visible_mask,
                                           stereo_surface=depth, confirmed=stereo_supported))
        if stereo_supported:
            confirmed.append(j)
        elif not confirmed or not rim or t - rows[confirmed[-1]]['time_s'] > PRECONTACT['max_blind_seconds']:
            report.update(stop_reason='stationary_stereo_support_interrupted', stopped_at=index)
            break
        if j != anchor:
            evidence = report['observations'][-1]
            # A corroborated stationary hypothesis is selected on the same motion clock.
            cost = float(anchor_fit['cost']) + (1. if stereo_supported else 2.)
            proposals[j] = dict(point=pose, candidate_id=CANDIDATE_ID, cost=min(cost, PATH_CONFIG['unknown_cost'] - 1.),
                                accepted=True, preaccept=True, initialization_source='saved_editor_model_pose',
                                editor_stationary_evidence=evidence)
    if len(confirmed) < MEMORY['anchor_min_frames'] or rows[confirmed[-1]]['time_s'] - first_t < MEMORY['min_anchor_span_s']:
        return {}, dict(report, reason='insufficient_separate_stereo_witnesses')
    right = confirmed[-1]
    supported = {j: candidate for j, candidate in proposals.items() if j <= right}
    witnesses = [first_index + j for j in confirmed]
    for candidate in supported.values():
        candidate['editor_stationary_witnesses'] = [first_index + anchor, first_index + right]
    report.update(stereo_witness_indices=witnesses, proposed_indices=[first_index + j for j in supported])
    return supported, report

