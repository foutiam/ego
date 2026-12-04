"""Form a conditional same-world-pose candidate from two-sided stereo."""
import time

import numpy as np
from scipy.optimize import minimize

from v7_candidate_sequence import LIMITS, motion_audit, point
from v7_joint_attachment import _affected_grid_motion, _as_row, _axis_angle, _basis
from v7_joint_attachment import _candidate_window, _direct_visual, _grid_template, _memory_motion
from v7_joint_attachment import _unit, _verified_visual_depth
from v7_stationary_memory import CONFIG as MEMORY_LIMITS
from v7_stationary_memory import _no_grasp
from v7_visual_candidates import _fit

VERSION = 'v7-stationary-joint-v2'
MODE = 'v7_stationary_joint_candidate'
CONFIG = dict(half_window_s=.26, max_window_s=.46, min_support=3, max_support_each_side=4,
              cluster_center_m=.025, cluster_axis_rad=.28, max_center_update_m=.035,
              max_axis_update_rad=.30, max_anchor_cost_increase_px=2., fit_seconds=2.,
              max_gap_span_s=.18, max_motion_adjustment_m=.012, max_motion_adjustment_rad=.14,
              motion_fit_attempts=14, motion_fit_seconds=.4,
              boundary_partial_min_foreground=.90, boundary_partial_strong_eye_px=2.,
              boundary_partial_max_eye_px=6., boundary_partial_max_depth_median_mm=8.)
MOTION_FIELDS = (('speed_m_s', 'max_speed_m_s'), ('axis_speed_rad_s', 'max_angular_speed_rad_s'),
                 ('acceleration_m_s2', 'max_acceleration_m_s2'),
                 ('axis_acceleration_rad_s2', 'max_angular_acceleration_rad_s2'))


def _available(rows, first, last, sensor):
    interval = range(first, last + 1)
    return (all(_no_grasp(rows[j], sensor) and rows[j].get('camera', {}).get('valid') is True
                and rows[j]['mode'] not in (MODE, 'v7_stationary_memory_prediction',
                                           'v7_forward_grasp_prediction', 'v7_release_memory_prediction')
                for j in interval)
            and all(rows[j]['time_s'] - rows[j-1]['time_s'] <= MEMORY_LIMITS['max_exposure_gap_s']
                    for j in range(first + 1, last + 1)))


def _bounds(rows, first, last, sensor):
    left, right = first, last
    while (left > 0 and rows[first]['time_s'] - rows[left-1]['time_s'] <= CONFIG['half_window_s']
           and _available(rows, left - 1, left, sensor)):
        left -= 1
    while (right + 1 < len(rows)
           and rows[right+1]['time_s'] - rows[last]['time_s'] <= CONFIG['half_window_s']
           and _available(rows, right, right + 1, sensor)):
        right += 1
    return left, right


def _close(a, b, center_limit, axis_limit):
    return np.linalg.norm(a[0] - b[0]) <= center_limit and _axis_angle(a[1], b[1]) <= axis_limit


def _support(rows, lower, upper, first, last, checked):
    keys = {j: point(rows[j]) for j in range(lower, upper + 1)
            if _direct_visual(rows[j]) and _verified_visual_depth(checked(j))}
    groups = []
    for seed in keys.values():
        close = [j for j, pose in keys.items()
                 if _close(seed, pose, CONFIG['cluster_center_m'], CONFIG['cluster_axis_rad'])]
        before = [j for j in close if j < first][-CONFIG['max_support_each_side']:]
        after = [j for j in close if j > last][:CONFIG['max_support_each_side']]
        if before and after and len(before) + len(after) >= CONFIG['min_support']:
            groups.append(before + after)
    if not groups:
        return []
    middle = (rows[first]['time_s'] + rows[last]['time_s']) / 2.
    return max(groups, key=lambda group: (len(group), -sum(abs(rows[j]['time_s']-middle) for j in group)))


def _fit_pose(model, rows, anchors, features_at):
    centers, axes = zip(*(point(rows[j]) for j in anchors))
    seed = dict(center=np.median(centers, axis=0), axis=_unit(np.mean(axes, axis=0)))
    features = [feature for j in anchors for feature in features_at(rows[j]['index'])]
    pose, _, fit = _fit(model, seed, features, time.monotonic() + CONFIG['fit_seconds'], .020)
    return pose, fit


def _boundary_partial_support(check):
    """Corroborate an isolated held-out contour conflict with foreground and depth."""
    depth = check.get('stereo_depth_check') or {}
    median = depth.get('weighted_median_mm')
    causes = (check.get('paired_eye_consistency') or {}).get('causes') or []
    if (check.get('status') != 'conflict' or depth.get('status') != 'screened' or
            depth.get('gross_conflict') is not False or median is None or
            not 0. <= median <= CONFIG['boundary_partial_max_depth_median_mm'] or
            len(causes) != 1 or not causes[0].endswith('_holdout_raw_mask_geometry_conflict')):
        return False
    views = check.get('visual_metrics') or {}
    good_eye = 'right' if causes[0].startswith('left_') else 'left'
    for eye in ('left', 'right'):
        holdout = views.get(eye, {}).get('holdout', {})
        contour = holdout.get('contour_median_px')
        overlap = holdout.get('foreground_within_4px_fraction')
        cap = CONFIG['boundary_partial_strong_eye_px'] if eye == good_eye else CONFIG['boundary_partial_max_eye_px']
        if (holdout.get('foreground_samples', 0) < 6 or contour is None or not 0. <= contour <= cap or
                overlap is None or not CONFIG['boundary_partial_min_foreground'] <= overlap <= 1.):
            return False
    return True


def _image_compatible(row, pose, new_check, original_check, *, boundary_support=False):
    if boundary_support and not row['valid'] and _boundary_partial_support(new_check):
        return True
    if (new_check.get('status') not in ('supported', 'unknown')
            or (new_check.get('stereo_depth_check') or {}).get('gross_conflict')
            or new_check.get('reason') == 'projection_unavailable'):
        return False
    if point(row) is None or not _direct_visual(row):
        return True
    if not _close(point(row), pose, CONFIG['max_center_update_m'], CONFIG['max_axis_update_rad']):
        return False
    if not _verified_visual_depth(original_check):
        return True
    return (_verified_visual_depth(new_check)
            and new_check['image_cost'] <= original_check['image_cost'] + CONFIG['max_anchor_cost_increase_px'])


def _motion_adjusted_pose(rows, indices, pose, clock):
    """Adjust one common pose at both joins while checking both time axes."""
    start, end = indices[0], indices[-1]
    before = [j for j in range(start) if rows[j]['valid']][-2:]
    after = [j for j in range(end + 1, len(rows)) if rows[j]['valid']][:2]
    source = before + list(indices) + after
    template, affected = _grid_template(rows, indices, clock)
    if not affected:
        return None
    center, axis = pose
    u, v = _basis(axis)
    deadline = time.monotonic() + CONFIG['motion_fit_seconds']
    center_cap, axis_cap = CONFIG['max_motion_adjustment_m'], CONFIG['max_motion_adjustment_rad']

    def unpack(x):
        return center + center_cap * x[:3], _unit(axis + axis_cap * (x[3] * u + x[4] * v))

    def constraints(x):
        if time.monotonic() > deadline:
            raise TimeoutError()
        poses = dict.fromkeys(indices, unpack(x))
        checks = motion_audit(_candidate_window(rows, source, poses))
        checks.extend(_affected_grid_motion(rows, poses, template, affected))
        normalized = [item[field] / LIMITS[key] for item in checks
                      for field, key in MOTION_FIELDS if item[field] is not None]
        return np.r_[1. - 1e-6 - np.square(normalized),
                     1. - np.dot(x[:3], x[:3]), 1. - np.dot(x[3:], x[3:])]

    try:
        fit = minimize(lambda x: np.dot(x, x), np.zeros(5), method='SLSQP',
                       bounds=[(-1., 1.)] * 5, constraints=[dict(type='ineq', fun=constraints)],
                       options=dict(maxiter=22, ftol=1e-8))
        if fit.success and np.min(constraints(fit.x)) >= -1e-8:
            return unpack(fit.x)
    except (ValueError, TimeoutError, FloatingPointError, np.linalg.LinAlgError):
        return None
    return None


def _choose_window(rows, first, last, good, pose, grid_clock, recheck):
    lower, upper = first, last
    while lower - 1 in good:
        lower -= 1
    while upper + 1 in good:
        upper += 1
    # Prefer recovering more missing exposures, then replacing fewer measured frames.
    windows = []
    for start in range(lower, first + 1):
        for end in range(last, upper + 1):
            if rows[end]['time_s'] - rows[start]['time_s'] <= CONFIG['max_window_s']:
                indices = range(start, end + 1)
                holes = sum(not rows[j]['valid'] for j in indices)
                windows.append((holes, -len(indices), start, end))
    ranked = sorted(windows, reverse=True)
    for _, _, start, end in ranked:
        poses = dict.fromkeys(range(start, end + 1), pose)
        if _memory_motion(rows, poses, grid_clock):
            return poses, None
    for _, _, start, end in ranked[:CONFIG['motion_fit_attempts']]:
        indices = range(start, end + 1)
        adjusted = _motion_adjusted_pose(rows, indices, pose, grid_clock)
        if adjusted is not None:
            poses = dict.fromkeys(indices, adjusted)
            if _memory_motion(rows, poses, grid_clock) and recheck(indices, adjusted):
                return poses, adjusted
    return {}, None


def recover_stationary_joint(rows, sensor, model, features_at, check_pose, *, grid_clock):
    """Generate and check a shared pose while the contact sensor reports no grasp."""
    candidates = []
    if sensor is None:
        return dict(version=VERSION, config=CONFIG, candidates=candidates, recovered_exposures=0)

    visual_checks = {}
    def checked(j):
        if j not in visual_checks:
            visual_checks[j] = check_pose(rows[j])
        return visual_checks[j]

    i = 0
    while i < len(rows):
        first = i
        i += 1
        if rows[first]['valid'] or not _available(rows, first, first, sensor):
            continue
        last = first
        while (i < len(rows) and rows[i]['time_s'] - rows[first]['time_s'] <= CONFIG['max_gap_span_s']
               and not _direct_visual(rows[i]) and _available(rows, i - 1, i, sensor)):
            if not rows[i]['valid']:
                last = i
            i += 1
        i = last + 1
        lower, upper = _bounds(rows, first, last, sensor)
        anchors = _support(rows, lower, upper, first, last, checked)
        if not anchors:
            continue
        boundary_support = any(rows[j].get('boundary_same_exposure_stereo_supported') for j in anchors)
        pose, fit = _fit_pose(model, rows, anchors, features_at)
        event = dict(first=rows[first]['index'], last=rows[last]['index'],
                     visual_anchor_indices=[rows[j]['index'] for j in anchors],
                     center_reference_m=pose[0].tolist(), axis_reference=pose[1].tolist(),
                     fit=fit, status='rejected', recovered_indices=[])
        candidates.append(event)
        if fit['training_robust_cost_mean'] is None:
            event['reason'] = 'shared_pose_fit_unavailable'
            continue
        anchor_checks = {j: check_pose(_as_row(rows[j], pose)) for j in anchors}
        if not all(_image_compatible(rows[j], pose, anchor_checks[j], checked(j)) for j in anchors):
            event['reason'] = 'shared_pose_disagrees_with_stereo_anchors'
            continue
        checks = {j: anchor_checks[j] if j in anchor_checks else check_pose(_as_row(rows[j], pose))
                  for j in range(lower, upper + 1)}
        good = {j for j, check in checks.items()
                if _image_compatible(rows[j], pose, check, checked(j) if _direct_visual(rows[j]) else None,
                                     boundary_support=boundary_support)}
        if any(j not in good for j in range(first, last + 1)):
            event['reason'] = 'shared_pose_conflicts_with_current_images'
            continue
        adjusted_checks = {}
        def recheck(indices, adjusted):
            adjusted_checks.clear()
            for j in sorted(set(indices).union(anchors)):
                check = check_pose(_as_row(rows[j], adjusted))
                if not _image_compatible(rows[j], adjusted, check, checked(j) if _direct_visual(rows[j]) else None,
                                         boundary_support=boundary_support):
                    return False
                adjusted_checks[j] = check
            return True

        selected, adjusted = _choose_window(rows, first, last, good, pose, grid_clock, recheck)
        if adjusted is not None:
            checks = adjusted_checks
            event.update(center_reference_m=adjusted[0].tolist(), axis_reference=adjusted[1].tolist(),
                         motion_adjustment_m=float(np.linalg.norm(adjusted[0] - pose[0])),
                         motion_adjustment_axis_rad=_axis_angle(adjusted[1], pose[1]))
        if not selected:
            event['reason'] = 'shared_pose_does_not_join_within_existing_motion_limits'
            continue
        score = min(.30, .5 * min(rows[j]['confidence']['score'] for j in anchors))
        event['boundary_partial_support_indices'] = []
        for j, fit_pose in selected.items():
            check = checks[j]
            if check.get('status') == 'conflict':
                event['boundary_partial_support_indices'].append(rows[j]['index'])
                check = dict(check, static_candidate_evidence='residual_foreground_and_depth_corroboration')
            if not rows[j]['valid']:
                event['recovered_indices'].append(rows[j]['index'])
            row = _as_row(rows[j], fit_pose)
            row.update(mode=MODE, candidate_source='same_run_two_sided_stereo_static_fit',
                       conditional_prediction=True, uses_future_observations=True,
                       visual_update_accepted=False, new_human_observation=False,
                       tracking_quality_state='conditional_stationary_multiview',
                       contact_mode_hypothesis='stationary_object_hypothesis',
                       conditional_visual_check=check, stationary_joint_anchor_indices=event['visual_anchor_indices'],
                       visual_rejection_reason=None, hand_attachment_used=False,
                       pose_valid_for_retargeting=False, geometry_qualified=False,
                       uncertainty_semantics='shared_static_pose_fitted_to_bracketing_stereo_exposures',
                       confidence=dict(score=score, grade='conditional', calibrated=False, is_probability=False))
            rows[j] = row
            visual_checks.pop(j, None)
        event.update(status='accepted', applied_indices=[rows[j]['index'] for j in selected])
    return dict(version=VERSION, config=CONFIG, candidates=candidates,
                recovered_exposures=sum(len(event['recovered_indices']) for event in candidates))
