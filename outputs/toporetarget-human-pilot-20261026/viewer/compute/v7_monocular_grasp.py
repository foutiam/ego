"""Recover held-object poses using a bound single view and two-sided stereo."""

import numpy as np
from scipy.optimize import least_squares

from v7_bracketed_grasp import _fit_centers
from v7_candidate_sequence import point
from v7_cross_release import MAX_VISUAL_SAMPLES, _held_out_projection, _return_anchor
from v7_forward_grasp import CONFIG as GRASP
from v7_joint_attachment import (CONFIG as JOINT, MEMORY_LIMITS, _as_row, _axis_angle,
                                 _contact_hand, _direct_visual, _memory_motion, _slerp)
from v7_stationary_memory import PRECONTACT, _stationary_image_evidence, _strong_pose_depth
from v7_visual_candidates import _residual_for_feature

VERSION = 'v7-two-sided-single-view-grasp-v1'
SOURCE = 'two_sided_stereo_single_view_wrist_fit'


def _offset(hand, center):
    rotation, translation = hand
    return rotation.T @ (center - translation)


def _depth_verified(candidate):
    depth = candidate.get('stereo_depth_check') or {}
    return (candidate.get('accepted') and not candidate.get('mask_repair_conditioned')
            and not candidate.get('stereo_edge_conditioned')
            and (candidate.get('paired_eye_consistency') or {}).get('state') == 'geometrically_consistent'
            and depth.get('status') == 'screened' and depth.get('gross_conflict') is False
            and depth.get('weighted_median_mm', float('inf')) <= PRECONTACT['max_anchor_depth_mm']
            and depth.get('weighted_within_12mm', 0.) >= PRECONTACT['min_anchor_depth_support'])


def _prior_witnesses(rows, banks, hands, left, end_offset, axis):
    # Multiple fits of one exposure count as one witness. Match the hand-space
    # center to the returning stereo anchor, retaining only the same axis polarity.
    witnesses = []
    for j in range(left, -1, -1):
        if (hands[j] is None or rows[left]['time_s'] - rows[j]['time_s'] > GRASP['direct_anchor_age_s']
                or (j < left and rows[j+1]['time_s'] - rows[j]['time_s'] > MEMORY_LIMITS['max_exposure_gap_s'])):
            break
        if rows[j].get('human_reported_mask_issue'):
            continue
        offsets = []
        for candidate in banks[j]:
            if not _depth_verified(candidate):
                continue
            center, direction = point(candidate)
            relative = _offset(hands[j], center)
            if (np.linalg.norm(relative) <= JOINT['max_anchor_hand_distance_m']
                    and np.linalg.norm(relative - end_offset) <= JOINT['max_relative_center_drift_m']
                    and np.dot(direction, axis) > 0.):
                offsets.append(relative)
        if offsets:
            witnesses.append((j, min(offsets, key=lambda value: np.linalg.norm(value - end_offset))))
    return witnesses


def _closing_anchor(rows, sensor, hands, right, check_pose):
    if right >= len(rows):
        return None
    if hands[right] is None:
        if sensor['contacts'][rows[right]['index']]['opposed']:
            return None
        anchor = _return_anchor(rows, sensor, right - 1, check_pose)
        return (right - 1, anchor) if anchor else None
    # For a gap within a grasp, keep the direct right seam and require another
    # stereo exposure confirming its wrist-local attachment.
    if not _direct_visual(rows[right]) or not _strong_pose_depth(check_pose(rows[right])):
        return None
    center, axis = point(rows[right])
    offset = _offset(hands[right], center)
    for j in range(right + 1, len(rows)):
        if (hands[j] is None or rows[j]['time_s'] - rows[right]['time_s'] > GRASP['direct_anchor_age_s']
                or rows[j]['time_s'] - rows[j-1]['time_s'] > MEMORY_LIMITS['max_exposure_gap_s']):
            break
        if _direct_visual(rows[j]) and _strong_pose_depth(check_pose(rows[j])):
            c, a = point(rows[j])
            if (np.linalg.norm(_offset(hands[j], c) - offset) <= JOINT['max_relative_center_drift_m']
                    and _axis_angle(a, axis) <= JOINT['max_relative_axis_drift_rad']):
                return right, (right, j)
            break
    return None


def _trajectory(rows, hands, model, features, left, end, closing_pose, witnesses):
    base_center, base_axis = point(rows[left])
    end_center, end_axis = closing_pose
    c0, c1 = _offset(hands[left], base_center), _offset(hands[end], end_center)
    cap = JOINT['max_relative_center_drift_m']
    if (max(np.linalg.norm(c0), np.linalg.norm(c1)) > JOINT['max_anchor_hand_distance_m']
            or np.linalg.norm(c1 - c0) > GRASP['max_visual_correction_m']
            or _axis_angle(base_axis, end_axis) > JOINT['max_relative_axis_drift_rad']):
        return ()
    t0, t1 = rows[left]['time_s'], rows[end]['time_s']
    if t1 <= t0:
        return ()
    supported = [j for j, f in features.items() if f]
    if len(supported) < MEMORY_LIMITS['repeat_visual_frames']:
        return ()
    sample = [supported[k] for k in np.linspace(0, len(supported)-1,
                                               min(MAX_VISUAL_SAMPLES, len(supported)), dtype=int)]
    prior = np.median([value for _, value in witnesses], axis=0)
    centers, axes, weights = {}, {}, {}
    for j in features:
        u = (rows[j]['time_s'] - t0) / (t1 - t0)
        blend = u*u*(3.-2.*u)
        rotation, translation = hands[j]
        centers[j] = rotation @ ((1. - blend)*c0 + blend*c1) + translation
        axes[j] = _slerp(base_axis, end_axis, blend)
        # Endpoint position and slope are preserved. Two coefficients allow
        # bounded smooth changes of hand-relative offset through the window.
        envelope = 16. * (u*(1. - u))**2
        weights[j] = envelope * np.hstack(((1.-u)*rotation, u*rotation))

    def residual(delta):
        losses = [(c0 + delta[:3] - prior) / cap, delta / cap]
        for j in sample:
            center = centers[j] + weights[j] @ delta
            for f in features[j]:
                values = _residual_for_feature(model, center, axes[j], f)
                if len(values):
                    losses.append(values / np.sqrt(len(values)))
        return np.concatenate(losses)

    fit = least_squares(residual, np.zeros(6), bounds=(-cap, cap), loss='soft_l1',
                       diff_step=.01, max_nfev=24)
    drift = fit.x.reshape(2, 3)
    drift = (drift / np.maximum(1., np.linalg.norm(drift, axis=1, keepdims=True) / cap)).ravel()
    return tuple({j: (center + weights[j] @ delta, axes[j]) for j, center in centers.items()}
                 for delta in (drift, np.zeros(6)))


def _image_support(rows, model, poses, features, check_pose):
    checks = {}
    for j, pose in poses.items():
        check = check_pose(_as_row(rows[j], pose))
        if (_stationary_image_evidence(check) is None
                or not rows[j].get('camera', {}).get('valid') or rows[j].get('human_reported_mask_issue')):
            continue
        projection = _held_out_projection(model, pose, features[j])
        if projection is None and check.get('status') != 'supported':
            continue
        checks[j] = dict(check, single_view_holdout=projection,
                         single_view_eye=features[j][0]['eye'] if projection is not None else None)
    return checks


def recover_monocular_grasps(rows, sensor, model, banks, get_single_view, check_pose, *, grid_clock):
    """Augment missing exposures only, preserving visual and conditional seams."""
    events = []
    report = dict(version=VERSION, windows=events, recovered_exposures=0)
    if sensor is None:
        return report
    hands = [_contact_hand(row, sensor) for row in rows]
    for first in range(1, len(rows)):
        left = first - 1
        if rows[first]['valid'] or not rows[left]['valid'] or hands[first] is None or hands[left] is None:
            continue
        right = first
        while right < len(rows) and not rows[right]['valid'] and hands[right] is not None:
            right += 1
        if (right - first <= JOINT['max_gap_frames']
                or rows[right-1]['time_s'] - rows[left]['time_s'] > GRASP['max_grasp_s']
                or any(rows[j]['time_s'] - rows[j-1]['time_s'] > MEMORY_LIMITS['max_exposure_gap_s']
                       for j in range(first, right))):
            continue
        event = dict(first=rows[first]['index'], last=rows[right-1]['index'], recovered_indices=[])
        events.append(event)
        closing = _closing_anchor(rows, sensor, hands, right, check_pose)
        if closing is None:
            event['reason'] = 'no_repeated_stereo_after_gap'
            continue
        end, (anchor, confirmation) = closing
        end_pose = point(rows[anchor])
        end_offset = _offset(hands[end], end_pose[0])
        witnesses = _prior_witnesses(rows, banks, hands, left, end_offset, end_pose[1])
        if len(witnesses) < MEMORY_LIMITS['repeat_visual_frames']:
            event['reason'] = 'no_repeated_stereo_before_gap_for_same_attachment'
            continue
        features = {j: get_single_view(rows[j]['index']) for j in range(first, right)
                    if not rows[j].get('human_reported_mask_issue')}
        paths = _trajectory(rows, hands, model, features, left, end, end_pose, witnesses)
        event['visual_anchor_indices'] = sorted(rows[j]['index'] for j, _ in witnesses) + [
            rows[anchor]['index'], rows[confirmation]['index']]
        best = {}
        for poses in paths:
            checks = _image_support(rows, model, poses, features, check_pose)
            screened = {j: poses[j] for j in checks}
            if not screened:
                continue
            fitted = _fit_centers(rows, screened, grid_clock)
            if not fitted:
                continue
            checks = _image_support(rows, model, fitted, features, check_pose)
            screened = {j: fitted[j] for j in checks}
            if len(screened) > len(best) and _memory_motion(rows, screened, grid_clock):
                best = {j: (pose, checks[j]) for j, pose in screened.items()}
        if not best:
            event['reason'] = 'projection_or_original_motion_limits_rejected_fit'
            continue
        for j, (pose, check) in best.items():
            row = _as_row(rows[j], pose)
            row.update(mode='v7_tactile_two_sided_prediction', candidate_source=SOURCE,
                conditional_prediction=True, visual_update_accepted=False, uses_future_observations=True,
                new_human_observation=False, hand_attachment_used=True, contact_axis_source='two_sided_stereo_axis_prior',
                visual_rejection_reason=None, tracking_quality_state='conditional_contact_memory',
                pose_valid_for_retargeting=False, geometry_qualified=False, axial_yaw_observable=False,
                memory_anchor_indices=event['visual_anchor_indices'],
                contact_mode_hypothesis='fresh_opposed_contact_and_hand_marker',
                uncertainty_semantics='single_view_model_projection_with_wrist_and_stereo_brackets',
                conditional_visual_check=check,
                confidence=dict(score=.15, grade='conditional', calibrated=False, is_probability=False))
            if 'contact_evidence' in row:
                row['contact_evidence'] = dict(row['contact_evidence'], used_for_attachment_gate=True, used_for_pose=False)
            rows[j] = row
            event['recovered_indices'].append(row['index'])
        event['status'] = 'accepted'
    report['recovered_exposures'] = sum(len(event['recovered_indices']) for event in events)
    return report
