"""Select visual and wrist-guided alternatives in bounded missing-pose windows."""

import numpy as np

from v7_bracketed_grasp import _fit_centers
from v7_candidate_sequence import point, select
from v7_joint_attachment import (CONFIG as JOINT, MEMORY_LIMITS, _as_row, _axis_angle,
                                 _contact_hand, _memory_motion, _slerp)
from v7_monocular_grasp import _depth_verified
from v7_stationary_memory import PRECONTACT, _stationary_image_evidence

VERSION = 'v7-window-visual-contact-joint-v1'
MAX_WINDOW_S = .75
ANCHOR_LOOK_S = .35
VISUAL_LIMIT = 3


def _offset(hand, center):
    rotation, translation = hand
    return rotation.T @ (center - translation)


def _support(rows, banks, sensor, edge, step, offset, axis):
    """Find an independent stereo observation, including unused candidate-bank entries."""
    for j in range(edge, len(rows) if step > 0 else -1, step):
        row = rows[j]
        if abs(row['time_s'] - rows[edge]['time_s']) > ANCHOR_LOOK_S:
            break
        if row.get('human_reported_mask_issue'):
            continue
        hand = sensor['hands'][row['index']]
        for candidate in banks[j]:
            if not _depth_verified(candidate):
                continue
            c, a = point(candidate)
            if np.dot(a, axis) <= 0.:
                continue
            if hand is not None and np.linalg.norm(_offset(hand, c) - offset) <= JOINT['max_relative_center_drift_m']:
                return j
            # An observation immediately preceding touch anchors the stationary
            # object, without transporting it with an approaching hand.
            if not sensor['contacts'][row['index']]['opposed']:
                endpoint = point(rows[edge])
                if endpoint and np.linalg.norm(c - endpoint[0]) <= JOINT['max_relative_center_drift_m']:
                    return j
    return None


def _windows(rows):
    for first in range(len(rows)):
        if (rows[first]['valid'] or (first > 0 and not rows[first-1]['valid'])
                or rows[first].get('human_reported_mask_issue')):
            continue
        end = first + 1
        while end < len(rows) and not rows[end]['valid'] and not rows[end].get('human_reported_mask_issue'):
            end += 1
        if end - first <= 24:
            yield first, end


def _seeds(rows, sensor, banks, first, right):
    left = first - 1
    if not 0 <= left < right < len(rows):
        return (), [], 'missing_temporal_bracket'
    if (rows[right]['time_s'] - rows[left]['time_s'] > MAX_WINDOW_S
            or any(not rows[j].get('camera', {}).get('valid') or
                rows[j]['time_s'] - rows[j-1]['time_s'] > MEMORY_LIMITS['max_exposure_gap_s']
                for j in range(first, right+1))):
        return (), [], 'window_or_source_gap_exceeds_bound'
    c0, a0 = point(rows[left])
    c1, a1 = point(rows[right])
    if _axis_angle(a0, a1) > JOINT['max_relative_axis_drift_rad']:
        return (), [], 'seam_axes_disagree'
    contacts = [sensor['contacts'][rows[j]['index']] for j in range(first, right)]
    if any(not contact['known'] for contact in contacts):
        return (), [], 'unknown_contact'
    held = all(contact['opposed'] for contact in contacts)
    if not held:
        if (any(contact['opposed'] for contact in contacts)
                or np.linalg.norm(c0-c1) > .020 or _axis_angle(a0, a1) > .20):
            return (), [], 'contact_transition_or_unstable_world_pose'
        if not any(_depth_verified(c) for t in (left, right) for c in banks[t]):
            return (), [], 'world_pose_has_no_stereo_witness'
        supports = [left, right]
    else:
        hands = {j: _contact_hand(rows[j], sensor) for j in range(first, right)}
        if any(hand is None for hand in hands.values()):
            return (), [], 'missing_wrist'
        hl = _contact_hand(rows[left], sensor) or hands[first]
        hr = _contact_hand(rows[right], sensor) or hands[right-1]
        p0, p1 = _offset(hl, c0), _offset(hr, c1)
        if (max(np.linalg.norm(p0), np.linalg.norm(p1)) > JOINT['max_anchor_hand_distance_m']
                or np.linalg.norm(p0-p1) > 2.*JOINT['max_relative_center_drift_m']):
            return (), [], 'wrist_local_seams_disagree'
        supports = [_support(rows, banks, sensor, left, -1, p0, a0),
                    _support(rows, banks, sensor, right, 1, p1, a1)]
    paths = []
    for smooth in (True, False):
        poses = {}
        for j in range(first, right):
            f = (rows[j]['time_s'] - rows[left]['time_s']) / (rows[right]['time_s'] - rows[left]['time_s'])
            u = f*f*(3.-2.*f) if smooth else f
            if held:
                rotation, translation = hands[j]
                center = rotation @ ((1.-u)*p0 + u*p1) + translation
            else:
                center = (1.-u)*c0 + u*c1
            poses[j] = center, _slerp(a0, a1, u)
        paths.append(poses)
    return paths, supports, 'held' if held else 'world'


def _visual_bank(candidates, guides):
    accepted = []
    for candidate in candidates:
        depth = candidate.get('stereo_depth_check') or {}
        if (not candidate.get('accepted') or candidate.get('mask_repair_conditioned')
                or candidate.get('source_observation_provisional')):
            continue
        c, a = point(candidate)
        attributed = candidate.get('depth_attribution')
        if guides:
            if not any(np.linalg.norm(c-p[0]) <= JOINT['max_relative_center_drift_m']
                       and _axis_angle(a,p[1]) <= JOINT['max_gap_axis_shift_rad'] for p in guides):
                continue
        elif (not attributed or depth.get('status') != 'screened'
               or depth.get('weighted_median_mm',np.inf) > PRECONTACT['max_anchor_depth_mm']
               or depth.get('weighted_within_12mm',0.) < PRECONTACT['min_anchor_depth_support']):
            continue
        if depth.get('gross_conflict') or not np.isfinite(candidate.get('cost', np.inf)):
            continue
        cost = float(candidate['cost'])
        accepted.append(dict(candidate, cost=min(13., 3.+cost*.45+(3. if attributed else 0.)),
                             mixed_kind='occlusion_screened_visual' if attributed else 'visual'))
    return sorted(accepted,key=lambda c: c['cost'])[:VISUAL_LIMIT]


def _choose(rows, first, right, mixed, clock):
    fixed_left = [j for j in range(first) if rows[j]['valid']][-2:]
    fixed_right = [j for j in range(right,len(rows)) if rows[j]['valid']][:2]
    indices = fixed_left + list(range(first,right)) + fixed_right
    fixed = set(fixed_left + fixed_right)
    local = [[dict(point=point(rows[j]),accepted=True,cost=0.)] if j in fixed else mixed[j] for j in indices]
    route, _ = select([rows[j]['time_s'] for j in indices],local,
                      configuration=dict(beam_size=90), required=[j in fixed for j in indices])
    selection = {j: bank[k] for j,bank,k in zip(indices,local,route) if j not in fixed and k is not None}
    if _memory_motion(rows, {j:point(c) for j,c in selection.items()}, clock):
        return selection
    return {}


def recover(rows, sensor, banks, check, *, grid_clock, grid_safe):
    report = dict(version=VERSION,windows=[],selected_visual=0,selected_prediction=0)
    if sensor is None:
        return report
    for first, right in _windows(rows):
        event = dict(first=rows[first]['index'],last=rows[right-1]['index'],selected=[])
        report['windows'].append(event)
        paths, supports, phase = _seeds(rows,sensor,banks,first,right)
        visual_only = phase == 'seam_axes_disagree' and all(
            _contact_hand(rows[j],sensor) is not None for j in range(first,right))
        if not paths and not visual_only:
            event['reason']=phase
            continue
        if visual_only:
            event['wrist_prediction_excluded'] = phase
            phase = 'held'
        witnessed = bool(supports) and all(j is not None for j in supports)
        event['stereo_witness_indices'] = [rows[j]['index'] for j in supports if j is not None]
        event['phase'] = phase
        event['visual_candidates']=0
        event['prediction_candidates']=0
        mixed = {j: _visual_bank(banks[j],[p[j] for p in paths])
                 for j in range(first,right)}
        if paths and (witnessed or any(mixed.values())):
            bracket_agrees = (witnessed and phase == 'held' and
                max(np.linalg.norm(paths[0][j][0]-paths[-1][j][0]) for j in paths[0]) <= .020)
            fitted_paths = list(paths)
            # The optimizer enforces both clocks; the wrist prior and visibility
            # checks remain bounded even when the unadjusted trajectory fails.
            for path in paths[:1]:
                fitted = _fit_centers(rows,path,grid_clock)
                if fitted is not path and fitted:
                    fitted_paths.insert(0,fitted)
            for path in fitted_paths:
                for j, pose in path.items():
                    visual, occlusion = check(j,pose)
                    supported = _stationary_image_evidence(visual) == 'supported'
                    unknown = _stationary_image_evidence(visual) == 'unknown'
                    if not (supported or (witnessed and unknown and (occlusion or bracket_agrees))
                            or (witnessed and occlusion and not visual.get('target_depth_conflict'))):
                        continue
                    mixed[j].append(dict(point=pose,accepted=True,cost=7. if supported else 10.,
                        mixed_kind='prediction',verification=visual,occlusion=occlusion))
        event['visual_candidates']=sum(c['mixed_kind']!='prediction' for b in mixed.values() for c in b)
        event['prediction_candidates']=sum(c['mixed_kind']=='prediction' for b in mixed.values() for c in b)
        selected = _choose(rows,first,right,mixed,grid_clock) if any(mixed.values()) else {}
        if not selected or not grid_safe({j:point(c) for j,c in selected.items()}):
            if selected:
                event['reason']='would_remove_previously_valid_grid_output'
            elif any(mixed.values()):
                event['reason']='motion_or_joint_selection_rejected'
            else:
                event['reason']='no_visual_or_supported_prediction'
            continue
        for j,c in selected.items():
            prediction = c['mixed_kind']=='prediction'
            row = _as_row(rows[j],point(c))
            row.update(mode='v7_tactile_two_sided_prediction' if phase=='held' else 'v7_stationary_memory_prediction',
                candidate_source=c.get('candidate_id') if not prediction else VERSION,
                conditional_prediction=True, uses_future_observations=True, visual_update_accepted=False,
                new_human_observation=False, hand_attachment_used=phase=='held', visual_rejection_reason=None,
                tracking_quality_state='conditional_contact_memory' if phase=='held' else 'conditional_stationary_memory',
                pose_valid_for_retargeting=False, geometry_qualified=False, axial_yaw_observable=False,
                memory_anchor_indices=event['stereo_witness_indices'],
                conditional_visual_check=c.get('verification'), stereo_depth_check=c.get('stereo_depth_check'),
                depth_attribution=c.get('depth_attribution'), mixed_window_candidate_kind=c['mixed_kind'],
                uncertainty_semantics='mixed_visual_contact_window_conditioned_on_bound_source_evidence',
                confidence=dict(score=.18 if prediction else .24,grade='conditional',calibrated=False,is_probability=False))
            rows[j] = row
            report['selected_prediction' if prediction else 'selected_visual'] += 1
            event['selected'].append(dict(index=row['index'],kind=c['mixed_kind']))
    return report
