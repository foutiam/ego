"""Resolve a short post-release visibility gap using independent stereo recovery."""
import numpy as np

from v7_candidate_sequence import point
from v7_forward_grasp import CONFIG as GRASP_LIMITS, _release_image_evidence
from v7_joint_attachment import (MEMORY_LIMITS, _as_row, _axis_angle, _direct_visual,
                                 _memory_motion, _slerp)
from v7_stationary_memory import _stationary_image_evidence, _strong_pose_depth

VERSION = 'v7-bracketed-release-v1'
CONFIG = dict(max_release_s=GRASP_LIMITS['max_release_memory_s'],
              max_position_difference_m=GRASP_LIMITS['release_bridge_center_m'],
              max_axis_difference_rad=GRASP_LIMITS['release_bridge_axis_rad'],
              confirm_span_s=.20, confirm_views=2)
_RELEASE_MODE = 'v7_release_memory_prediction'


def _transition(t, start, end, kind):
    f = float(np.clip((t-start)/(end-start), 0., 1.))
    return f if kind=='linear' else f*f*(3.-2.*f)


def _release_continuous(rows, sensor, left, right):
    start = int(rows[left+1]['index'])
    pressure = sensor['raw']['finger_delta_counts']
    on = sensor['raw']['primary_on_counts']
    off = sensor['raw']['primary_off_counts']
    for j in range(left+1,right+1):
        i = int(rows[j]['index'])
        contact = sensor['contacts'][i]
        if (not contact['known'] or contact['opposed']
                or rows[j]['time_s']-rows[j-1]['time_s']>MEMORY_LIMITS['max_exposure_gap_s']
                or np.any(pressure[i]-pressure[start]>=on-off)):
            return False
    return True


def _shapes(rows, left, center_anchor, axis_anchor):
    c0, a0 = point(rows[left])
    c1, _ = point(rows[center_anchor])
    a1 = a0 if axis_anchor is None else point(rows[axis_anchor])[1]
    t0, t1 = rows[left]['time_s'], rows[center_anchor]['time_s']
    stop = center_anchor if axis_anchor is None else max(center_anchor,axis_anchor)
    t_axis = rows[stop]['time_s']
    # Try keeping the direction through the occlusion. A bounded interpolation
    # to a separately observed rim can handle a seam that would otherwise jump.
    for center_style, axis_style in (('smooth','delayed'),('linear','delayed'),
                                     ('smooth','smooth'),('linear','linear')):
        poses = {}
        axis_start = t1 if axis_style=='delayed' and t_axis>t1 else t0
        for j in range(left+1,stop):
            row = rows[j]
            t = row['time_s']
            pos_fraction = _transition(t,t0,t1,center_style)
            center = point(row)[0] if j>=center_anchor else (1.-pos_fraction)*c0+pos_fraction*c1
            axis = a0 if axis_anchor is None else _slerp(a0,a1,_transition(t,axis_start,t_axis,axis_style))
            poses[j] = center, axis
        yield poses


def recover_bracketed_releases(rows, sensor, episodes, check_pose, check_axis, *,
                              grid_clock, check_occlusion=None):
    """Keep the released pose in world coordinates and constrain it on return to view."""
    events = []
    result = dict(version=VERSION,config=CONFIG,windows=events,
                  recovered_exposures=0,orientation_refined_exposures=0)
    if sensor is None:
        return result
    locations = {r['index']:j for j,r in enumerate(rows)}
    for episode in episodes:
        left = locations[episode['last_grasp_index']]
        if left+1>=len(rows) or not rows[left].get('hand_attachment_used') or point(rows[left]) is None:
            continue
        release_time = rows[left+1]['time_s']
        passable = [locations[i] for i in episode['associated_visual_indices']
                    if locations[i]>left+1 and rows[locations[i]]['time_s']-release_time<=CONFIG['max_release_s']]
        center_anchor = next((j for j in passable if _direct_visual(rows[j])
                              and _strong_pose_depth(check_pose(rows[j]))),None)
        if center_anchor is None or all(rows[j]['valid'] for j in range(left+1,center_anchor)):
            continue
        event = dict(release_index=rows[left+1]['index'],held_anchor_index=rows[left]['index'],
                     center_anchor_index=rows[center_anchor]['index'],recovered_indices=[],axis_refined_indices=[])
        events.append(event)
        c0, a0 = point(rows[left])
        c1, _ = point(rows[center_anchor])
        center_error = float(np.linalg.norm(c1-c0))
        if center_error>CONFIG['max_position_difference_m']:
            event.update(reason='released_pose_disagrees_with_returned_stereo')
            continue
        if not _release_continuous(rows,sensor,left,center_anchor):
            event.update(reason='release_interrupted_or_tactile_evidence_unavailable')
            continue
        checks = {}
        axis_anchor = None
        for j in range(center_anchor,len(rows)):
            row = rows[j]
            if (row['time_s']-rows[center_anchor]['time_s']>CONFIG['confirm_span_s']
                    or row['time_s']-release_time>CONFIG['max_release_s']
                    or not _release_continuous(rows,sensor,left,j)):
                break
            if not _direct_visual(row):
                continue
            p = point(row)
            check = check_pose(row)
            if not _strong_pose_depth(check):
                continue
            if np.linalg.norm(p[0]-c1)>CONFIG['max_position_difference_m']:
                break
            checks[j] = check
            if axis_anchor is None and (check.get('bilateral_cup_rim') is True or check_axis(row)):
                if _axis_angle(p[1],a0)>CONFIG['max_axis_difference_rad']:
                    break
                axis_anchor = j
            if axis_anchor is not None and len(checks)>=CONFIG['confirm_views']:
                break
        # Require a second independently qualified visible position.
        if sum(_strong_pose_depth(c) for c in checks.values())<CONFIG['confirm_views']:
            event.update(reason='return_to_view_lacks_repeated_stereo_support')
            continue
        if axis_anchor is not None:
            # The axis-only seam must preserve genuine center measurements.
            if any(point(rows[j]) is None for j in range(center_anchor,axis_anchor)):
                axis_anchor = None
        if any(_direct_visual(rows[j]) for j in range(left+1,center_anchor)):
            event.update(reason='intervening_direct_pose_requires_a_separate_release_segment')
            continue
        selected = next((poses for poses in _shapes(rows,left,center_anchor,axis_anchor)
                         if _memory_motion(rows,poses,grid_clock)),{})
        if not selected:
            event.update(reason='source_or_30hz_motion_rejected')
            continue
        visual_checks = {}
        image_vetoes = []
        for j,pose in selected.items():
            if j>=center_anchor:
                continue
            row = rows[j]
            if not row.get('camera',{}).get('valid'):
                image_vetoes.append(j)
                continue
            check = check_pose(_as_row(row,pose))
            depth = check.get('stereo_depth_check') or {}
            evidence = _stationary_image_evidence(check) or _release_image_evidence(check)
            if evidence is None and not depth.get('gross_conflict') and check_occlusion is not None:
                hand = sensor['hands'][row['index']]
                occlusion = check_occlusion(row,pose,hand) if hand is not None else None
                if occlusion and occlusion.get('status')=='supported':
                    evidence = 'stereo_hand_in_front_of_released_object'
                    check = dict(check,release_occlusion=occlusion)
            if evidence is None or depth.get('gross_conflict'):
                image_vetoes.append(j)
            else:
                visual_checks[j] = check
        selected = {j:pose for j,pose in selected.items() if j not in image_vetoes}
        event['image_veto_indices'] = [rows[j]['index'] for j in image_vetoes]
        if not selected or not _memory_motion(rows,selected,grid_clock):
            event.update(reason='remaining_image_compatible_frames_fail_motion')
            continue
        anchor_indices = [rows[left]['index'],rows[center_anchor]['index']]
        if axis_anchor is not None and axis_anchor!=center_anchor:
            anchor_indices.append(rows[axis_anchor]['index'])
        for j,pose in selected.items():
            row = _as_row(rows[j],pose)
            orientation_only = j>=center_anchor
            if orientation_only:
                event['axis_refined_indices'].append(row['index'])
                row.update(release_observed_position=bool(rows[j]['visual_update_accepted']),
                           release_original_visual_axis=rows[j]['axis_reference'])
            elif not rows[j]['valid']:
                event['recovered_indices'].append(row['index'])
            row.update(mode=_RELEASE_MODE,
                candidate_source='released_world_pose_bracketed_by_stereo',
                hand_attachment_used=False, conditional_prediction=True, visual_update_accepted=False,
                uses_future_observations=True, new_human_observation=False, geometry_qualified=False,
                pose_valid_for_retargeting=False, axial_yaw_observable=False,
                contact_axis_source='bilateral_rim_bracket' if axis_anchor is not None else 'carried_world_axis',
                contact_mode_hypothesis='released_object_world_pose_memory',
                visual_rejection_reason='release_pose_conditioned_on_stereo_reacquisition',
                tracking_quality_state='conditional_release_memory', memory_anchor_indices=anchor_indices,
                uncertainty_semantics='release_pose_conditioned_on_returned_stereo_without_wrist_motion',
                confidence=dict(score=.15,grade='conditional',calibrated=False,is_probability=False))
            if j in visual_checks:
                row['conditional_visual_check'] = visual_checks[j]
            rows[j] = row
        event.update(status='accepted',center_difference_m=center_error,
                     axis_anchor_index=rows[axis_anchor]['index'] if axis_anchor is not None else None)
    result['recovered_exposures'] = sum(len(e['recovered_indices']) for e in events)
    result['orientation_refined_exposures'] = sum(len(e['axis_refined_indices']) for e in events)
    return result

