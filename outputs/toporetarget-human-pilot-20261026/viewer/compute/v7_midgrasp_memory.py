"""Resume conditional wrist translation from verified stereo within a grasp."""

import numpy as np

from v7_candidate_sequence import point
from v7_editor_stationary import _contradictory_stereo, stereo_surface_support
from v7_forward_grasp import CONFIG as GRASP, _motion_safe
from v7_joint_attachment import CONFIG as JOINT, MEMORY_LIMITS, _as_row, _axis_angle
from v7_joint_attachment import _contact_hand, _direct_visual, _smooth_memory
from v7_stationary_memory import PRECONTACT, _strong_pose_depth, precontact_image_support

VERSION = 'v7-midgrasp-stereo-wrist-v1'
SOURCE = 'midgrasp_stereo_reanchored_wrist_translation'
MIN_STEREO_WITNESSES = 3


def _stereo_witnesses(rows, first, sensor, check_pose):
    recent = []
    stop_time = rows[first]['time_s'] - GRASP['direct_anchor_age_s']
    for j in range(first - 1, -1, -1):
        row = rows[j]
        hand = _contact_hand(row, sensor)
        if (hand is None or row['time_s'] < stop_time
                or rows[j+1]['time_s'] - row['time_s'] > MEMORY_LIMITS['max_exposure_gap_s']):
            break
        if not _direct_visual(row) or not _strong_pose_depth(check_pose(row)):
            continue
        center, axis = point(row)
        rotation, translation = hand
        offset = rotation.T @ (center - translation)
        if np.linalg.norm(offset) > JOINT['max_anchor_hand_distance_m']:
            break
        if recent:
            _, previous_offset, previous_axis = recent[0]
            if (np.linalg.norm(offset - previous_offset) > JOINT['max_relative_center_drift_m']
                    or _axis_angle(axis, previous_axis) > GRASP['max_visual_correction_axis_rad']):
                break
        recent.append((j, offset, axis))
        if len(recent) == MIN_STEREO_WITNESSES:
            return recent
    return []


def _current_support(stereo, row, eyes, hand, pose):
    model = stereo.model
    projection = precontact_image_support(model, row, eyes, pose)
    usable_eyes = {eye['eye'] for eye in eyes if eye.get('valid')}
    mask_support = (len(projection) == 2 and any(
        eye['eye'] in usable_eyes and eye['visible_mask_support'] >= PRECONTACT['min_visible_mask_fraction']
        for eye in projection))
    if not mask_support:
        return None
    depth = stereo_surface_support(stereo, row, eyes, pose, hand)
    if depth and depth['supported']:
        return dict(views=projection, stereo_surface=depth)
    return None


def recover_midgrasp(rows, sensor, stereo, eyes_by_frame, selection_banks, check_pose, *, grid_clock):
    """Fill only missing held frames with current evidence for wrist translation."""
    report = dict(version=VERSION, recovered_exposures=0, windows=[])
    if sensor is None or stereo is None:
        return report
    locations = {row['index']: j for j, row in enumerate(rows)}
    for first in range(1, len(rows)):
        if rows[first]['valid'] or not rows[first-1]['valid'] or _contact_hand(rows[first], sensor) is None:
            continue
        stop = first
        while stop < len(rows) and not rows[stop]['valid'] and _contact_hand(rows[stop], sensor) is not None:
            stop += 1
        if stop - first <= JOINT['max_gap_frames']:
            continue
        witnesses = _stereo_witnesses(rows, first, sensor, check_pose)
        if not witnesses:
            continue

        anchor, offset, axis = witnesses[0]
        event = dict(first_index=rows[first]['index'],
                     anchor_indices=sorted(rows[j]['index'] for j, _, _ in witnesses),
                     recovered_indices=[])
        report['windows'].append(event)
        raw = {}
        for j in range(first, stop):
            row, time = rows[j], rows[j]['time_s']
            if (time - rows[anchor]['time_s'] > GRASP['max_grasp_s']
                    or time - rows[j-1]['time_s'] > MEMORY_LIMITS['max_exposure_gap_s']
                    or not row['camera'].get('valid') or row.get('human_reported_mask_issue')):
                event.update(stopped_at=row['index'], stop_reason='source_gap_or_unusable_current_exposure')
                break
            rotation, translation = _contact_hand(row, sensor)
            raw[j] = (rotation @ offset + translation, axis)
        # Use the established exposure-clock smoother to suppress marker jitter.
        # Keep the last independently supported world-frame axis fixed.
        smoothed = _smooth_memory(rows, raw, list(raw), [anchor])
        observed = {}
        for j, pose in smoothed.items():
            local = (pose[0], axis)
            if _contradictory_stereo(selection_banks[j], local):
                event.update(stopped_at=rows[j]['index'], stop_reason='current_stereo_supports_a_different_pose')
                break
            support = _current_support(stereo, rows[j], eyes_by_frame[j], _contact_hand(rows[j], sensor), local)
            if support is None:
                event.update(stopped_at=rows[j]['index'], stop_reason='current_mask_or_stereo_surface_unconfirmed')
                break
            observed[j] = (local, support)
        viable = {j: pose for j, (pose, _) in observed.items()}
        selected, stopped_motion = _motion_safe(rows, viable, grid_clock, locations)
        event['motion_veto_indices'] = stopped_motion
        for j, pose in selected.items():
            row = _as_row(rows[j], pose)
            row.update(mode='v7_forward_grasp_prediction', candidate_source=SOURCE,
                visual_update_accepted=False, conditional_prediction=True, new_human_observation=False,
                uses_future_observations=True, hand_attachment_used=True, geometry_qualified=False,
                pose_valid_for_retargeting=False, contact_axis_source='carried_world_axis',
                visual_rejection_reason=None, tracking_quality_state='conditional_forward_grasp',
                memory_anchor_indices=event['anchor_indices'],
                contact_mode_hypothesis='fresh_opposed_contact_and_hand_marker',
                conditional_visual_check=observed[j][1],
                uncertainty_semantics='midgrasp_wrist_translation_with_current_stereo_surface_corroboration',
                confidence=dict(score=.25, grade='conditional', calibrated=False, is_probability=False))
            if 'contact_evidence' in row:
                row['contact_evidence'] = dict(row['contact_evidence'], used_for_attachment_gate=True,
                                               used_for_pose=False)
            rows[j] = row
            event['recovered_indices'].append(row['index'])
        if 'stop_reason' not in event:
            event.update(stopped_at=rows[stop]['index'] if stop < len(rows) else None,
                         stop_reason='current_pose_or_end_of_continuous_grasp')
    report['recovered_exposures'] = sum(len(event['recovered_indices']) for event in report['windows'])
    return report

