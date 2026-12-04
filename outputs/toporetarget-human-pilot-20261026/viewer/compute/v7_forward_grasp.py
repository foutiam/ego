"""Carry a current V7 pre-pickup object pose forward through an observed grasp."""
from collections import Counter

import numpy as np

from v7_candidate_sequence import motion_audit, point
from v7_joint_attachment import CONFIG as JOINT_LIMITS
from v7_joint_attachment import MEMORY_LIMITS, _affected_grid_motion, _as_row, _axis_angle
from v7_joint_attachment import _candidate_window, _contact_hand, _direct_visual, _grid_template
from v7_joint_attachment import _smooth_memory, _verified_visual_depth
from v7_stationary_memory import CONFIG as STATIONARY_LIMITS, PRECONTACT, _stationary_image_evidence, _strong_pose_depth

VERSION = 'v7-forward-grasp-v6'
CONFIG = dict(direct_anchor_age_s=.35, max_grasp_s=3., max_release_memory_s=.65,
              max_visual_correction_m=.04, max_visual_correction_axis_rad=.35,
              confirmed_visual_conflict_frames=2, max_unverified_grasp_s=.18,
              release_bridge_max_s=.20, release_bridge_center_m=.020, release_bridge_axis_rad=.20,
              release_holdout_min_overlap=.90, release_holdout_max_contour_px=4.)
MOTION_FIELDS = ('previous_index','left_index','right_index')


def _contact(row, sensor):
    return sensor['contacts'][row['index']]


def _released(row, sensor):
    contact = _contact(row, sensor)
    return contact['known'] and not contact['opposed']


def _pickup_anchor(rows, start, sensor, check_visual, locations):
    """Bind only to a recent direct or already supported stationary V7 pose."""
    for j in range(start-1, -1, -1):
        row = rows[j]
        age = rows[start]['time_s']-row['time_s']
        if age>STATIONARY_LIMITS['memory_seconds'] or not _released(row,sensor):
            break
        if rows[j+1]['time_s']-row['time_s']>MEMORY_LIMITS['max_exposure_gap_s']:
            break
        if _direct_visual(row) and age<=CONFIG['direct_anchor_age_s'] and _verified_visual_depth(check_visual(j)):
            return j, [row['index']]
        if row.get('mode')=='v7_stationary_memory_prediction' and row['valid']:
            indices = row.get('memory_anchor_indices') or []
            occlusion = row.get('precontact_hand_occlusion') or {}
            recent_corroborated_precontact = (row.get('precontact_stationary') and age<=CONFIG['direct_anchor_age_s']
                and (row.get('precontact_projection_corroborated') or occlusion.get('status')=='supported'))
            anchor_age_limit = (PRECONTACT['max_seconds'] + age if recent_corroborated_precontact
                                else STATIONARY_LIMITS['memory_seconds'])
            if (indices and all(k in locations and locations[k]<j for k in indices)
                    and rows[start]['time_s']-max(rows[locations[k]]['time_s'] for k in indices)
                    <=anchor_age_limit):
                return j, indices
    return None, []


def _episode_end(rows, start, sensor):
    end = start+1
    while end<len(rows):
        if (rows[end]['time_s']-rows[start]['time_s']>CONFIG['max_grasp_s']
                or rows[end]['time_s']-rows[end-1]['time_s']>MEMORY_LIMITS['max_exposure_gap_s']
                or _contact_hand(rows[end],sensor) is None):
            break
        end += 1
    return end


def _release_end(rows, end, sensor):
    j=end
    while j<len(rows):
        if (rows[j]['time_s']-rows[end-1]['time_s']>CONFIG['max_release_memory_s']
                or rows[j]['time_s']-rows[j-1]['time_s']>MEMORY_LIMITS['max_exposure_gap_s']
                or not _released(rows[j],sensor)):
            break
        j += 1
    return j


def _small_center_change(expected, observed):
    return np.linalg.norm(expected[0]-observed[0])<=CONFIG['max_visual_correction_m']


def _unassociated(row):
    return dict(row, valid=False, center_reference_m=None, axis_reference=None, mode='unknown',
                visual_update_accepted=False, conditional_prediction=False, candidate_source=None,
                visual_rejection_reason='unassociated_with_pickup_bound_target',
                tracking_quality_state='unconfirmed_target_identity',
                confidence=dict(score=0.,grade='unknown',calibrated=False,is_probability=False))


def _track_in_hand(rows, start, end, sensor, center, axis, correction):
    result={}
    t0=rows[start]['time_s']
    for j in range(start,end):
        rotation, translation=_contact_hand(rows[j],sensor)
        local_center,world_axis=center,axis
        if correction is not None:
            last,delta,target_axis=correction
            span=rows[last]['time_s']-t0
            progress=min(1.,(rows[j]['time_s']-t0)/span)
            progress=progress*progress*(3.-2.*progress)
            local_center=center+progress*delta
            if target_axis is not None and j>=last:
                world_axis=target_axis
        result[j]=rotation@local_center+translation,world_axis
    return result


def _motion_safe(rows, poses, clock, locations):
    """Remove inferred samples implicated in motion vetoes on either clock."""
    selected=dict(poses)
    vetoed=[]
    while selected:
        result=_candidate_window(rows,range(len(rows)),selected)
        source=[m for m in motion_audit(result) if not m['passed']]
        template,affected=_grid_template(rows,selected,clock)
        if not affected:
            break
        grid=[m for m in _affected_grid_motion(rows,selected,template,affected) if not m['passed']]
        if not source and not grid:
            return selected,vetoed
        counts=Counter()
        for conflict in source:
            involved={locations.get(conflict[key]) for key in MOTION_FIELDS}
            counts.update(involved.intersection(selected))
        slots={item['index']:{item['left'],item['right']} for item in template}
        for conflict in grid:
            involved=set().union(*(slots.get(conflict[key],set()) for key in MOTION_FIELDS))
            counts.update(involved.intersection(selected))
        if not counts:
            break
        j=max(counts,key=lambda k:(counts[k],k))
        del selected[j]
        vetoed.append(rows[j]['index'])
    return {},vetoed


def _release_image_evidence(check):
    """Allow partial support only for a release bracketed by reliable stereo."""
    depth = check.get('stereo_depth_check') or {}
    causes = (check.get('paired_eye_consistency') or {}).get('causes') or []
    if (check.get('status') != 'conflict' or depth.get('gross_conflict') is not False or
            not causes or not all(cause.endswith('_raw_mask_geometry_conflict') for cause in causes)):
        return None
    views = check.get('visual_metrics') or {}
    supports, disjoint = [], []
    for eye in ('left', 'right'):
        heldout = views.get(eye, {}).get('holdout', {})
        if heldout.get('status') != 'evaluated' or heldout.get('foreground_samples', 0) < 6:
            return None
        overlap = heldout.get('foreground_within_4px_fraction')
        contour = heldout.get('contour_median_px')
        distance = heldout.get('foreground_outside_median_px')
        supports.append(overlap is not None and contour is not None and
                        overlap >= CONFIG['release_holdout_min_overlap'] and
                        contour <= CONFIG['release_holdout_max_contour_px'])
        disjoint.append(overlap is not None and distance is not None and overlap <= .10 and
                        distance >= STATIONARY_LIMITS['disjoint_mask_distance_px'])
    if depth.get('status') == 'screened' and all(supports):
        return 'bracketed_release_bilateral_foreground'
    if depth.get('status') == 'unknown' and ((supports[0] and disjoint[1]) or (supports[1] and disjoint[0])):
        return 'bracketed_release_one_eye_other_mask_disjoint'
    return None


def _render_prediction(rows, trial, start, end, stop, raw,
                       check_pose, grid_clock, locations, correction_index, reacquired, held_occlusion):
    # Smoothing is bounded around the measured hand motion and does not move
    # the initial object pose. The held last pose is carried across release.
    smoothed = _smooth_memory(rows,raw,list(range(start+1,end)),[start]) if end>start+1 else raw
    smooth = {j:(smoothed.get(j,pose)[0],pose[1]) for j,pose in raw.items()}
    best=None
    for trajectory in (smooth,raw):
        held=trajectory[end-1]
        release_agrees = (reacquired is not None and
                          np.linalg.norm(held[0] - reacquired[0]) <= CONFIG['release_bridge_center_m'] and
                          _axis_angle(held[1], reacquired[1]) <= CONFIG['release_bridge_axis_rad'])
        proposed,checks,image_vetoes={},{},[]
        last_corroboration=rows[start]['time_s']
        for j in range(start,stop):
            if trial[j]['valid']:
                if j<end:
                    last_corroboration=rows[j]['time_s']
                continue
            if rows[j].get('camera',{}).get('valid') is not True:
                continue
            pose=trajectory.get(j,held)
            check=check_pose(_as_row(rows[j],pose))
            evidence = _stationary_image_evidence(check)
            if j < end:
                if evidence == 'supported':
                    last_corroboration=rows[j]['time_s']
                else:
                    occlusion=held_occlusion(j,pose) if held_occlusion is not None else None
                    if occlusion and occlusion.get('status')=='supported':
                        last_corroboration=rows[j]['time_s']
                        evidence='stereo_hand_occlusion_during_continuous_grasp'
                        check=dict(check, held_occlusion=occlusion)
                    elif rows[j]['time_s']-last_corroboration>CONFIG['max_unverified_grasp_s']:
                        evidence=None
            if (evidence is None and j >= end and release_agrees and
                    rows[stop]['time_s'] - rows[j]['time_s'] <= CONFIG['release_bridge_max_s']):
                evidence = _release_image_evidence(check)
                if evidence is not None:
                    check = dict(check, release_bridge_evidence=evidence,
                                 release_reacquisition_index=rows[stop]['index'])
            if evidence is None:
                image_vetoes.append(rows[j]['index'])
                continue
            proposed[j],checks[j]=pose,check
        accepted,motion_vetoes=_motion_safe(trial,proposed,grid_clock,locations)
        if best is None or len(accepted)>len(best[0]):
            best=(accepted,checks,image_vetoes,motion_vetoes,correction_index)
        if proposed and len(accepted)==len(proposed):
            break
    return best


def _episode(rows, start, end, anchor, support, sensor, check_pose, check_visual, grid_clock, locations, check_occlusion, check_axis):
    center,axis=point(rows[anchor])
    rotation,translation=_contact_hand(rows[start],sensor)
    local=rotation.T@(center-translation)
    if np.linalg.norm(local)>JOINT_LIMITS['max_anchor_hand_distance_m']:
        return None
    raw=_track_in_hand(rows,start,end,sensor,local,axis,None)
    release_end=_release_end(rows,end,sensor)
    trial=list(rows)
    stop=release_end
    associated={}
    rejected_visual=[]
    contrary=[]
    correction=None
    correction_audit=None
    for j in range(start,release_end):
        row=rows[j]
        if not row['valid']:
            contrary.clear()
            continue
        expected=raw.get(j,raw[end-1])
        candidate=point(row)
        check=check_visual(j) if _direct_visual(row) else {}
        reliable=_strong_pose_depth(check)
        if reliable and _small_center_change(expected,candidate):
            contrary.clear()
            axis_change=_axis_angle(expected[1],candidate[1])
            axis_supported=(j<end and axis_change<=CONFIG['max_visual_correction_axis_rad']
                and (check.get('bilateral_cup_rim') is True or (check_axis is not None and check_axis(row))))
            j_hand=min(j,end-1)
            if j_hand>start and (correction is None or (axis_supported and correction[2] is None)):
                r,_=_contact_hand(rows[j_hand],sensor)
                delta=r.T@(candidate[0]-expected[0])
                correction=j_hand,delta,candidate[1] if axis_supported else None
                correction_audit=dict(visual_index=row['index'],delta_m=float(np.linalg.norm(delta)),
                    axis_delta_rad=axis_change if axis_supported else None)
            if j>=end:
                associated[j]=candidate
                stop=j
                break
            if axis_supported:
                associated[j]=candidate
                continue
            trial[j]=_unassociated(row)
            rejected_visual.append(j)
            continue
        if reliable:
            contrary.append(j)
            if len(contrary)>=CONFIG['confirmed_visual_conflict_frames']:
                stop=contrary[0]
                break
        else:
            contrary.clear()
        trial[j]=_unassociated(row)
        rejected_visual.append(j)
    if stop<end:
        end=stop
        if correction is not None and correction[0]>=end:
            correction,correction_audit=None,None
    if end<=start:
        return None
    for j in rejected_visual:
        if j>=stop:
            trial[j]=rows[j]
    raw={j:raw[j] for j in range(start,end)}
    hypotheses=[(raw,None)]
    if correction is not None:
        hypotheses.insert(0,(_track_in_hand(rows,start,end,sensor,local,axis,correction),
                             correction_audit['visual_index']))
    held_occlusion = None
    if check_occlusion is not None:
        def held_occlusion(j, pose):
            return check_occlusion(rows[j], pose, _contact_hand(rows[j], sensor))
    selected=max((_render_prediction(rows,trial,start,end,stop,trajectory,
                                     check_pose,grid_clock,locations,correction_index,associated.get(stop),held_occlusion)
                  for trajectory,correction_index in hypotheses),key=lambda value:len(value[0]))
    poses,checks,image_vetoes,motion_vetoes,corrected=selected
    if not poses:
        return None
    score=min(.30,.5*float(rows[anchor]['confidence']['score']))
    for j,pose in poses.items():
        held=j<end
        row=_as_row(trial[j],pose)
        row.update(mode='v7_forward_grasp_prediction' if held else 'v7_release_memory_prediction',
                   candidate_source='pickup_bound_hand_track' if held else 'last_grasp_world_pose',
                   conditional_prediction=True, visual_update_accepted=False, new_human_observation=False,
                   uses_future_observations=True, hand_attachment_used=held,
                   visual_rejection_reason='current_target_has_no_associated_visual_pose',
                   tracking_quality_state='conditional_forward_grasp' if held else 'conditional_release_memory',
                   contact_mode_hypothesis='fresh_opposed_contact_and_hand_marker' if held else 'object_memory_hypothesis',
                   memory_anchor_indices=list(support), grasp_pickup_index=rows[start]['index'],
                   grasp_pre_pickup_pose_index=rows[anchor]['index'], grasp_correction_index=corrected,
                   conditional_visual_check=checks[j], pose_valid_for_retargeting=False, geometry_qualified=False,
                   uncertainty_semantics='contact_gated_wrist_center_with_visual_axis_prior',
                   contact_axis_source=('bilateral_rim_correction' if corrected is not None and
                       correction_audit.get('axis_delta_rad') is not None and
                       row['index']>=correction_audit['visual_index'] else 'carried_world_axis'),
                   confidence=dict(score=score,grade='conditional',calibrated=False,is_probability=False))
        if 'contact_evidence' in row:
            row['contact_evidence']=dict(row['contact_evidence'],used_for_attachment_gate=held,used_for_pose=False)
        trial[j]=row
    if any(not m['passed'] for m in motion_audit(trial)):
        return None
    rows[:]=trial
    return dict(pickup_index=rows[start]['index'], pre_pickup_pose_index=rows[anchor]['index'],
                visual_anchor_indices=list(support), last_grasp_index=rows[end-1]['index'],
                initial_hand_offset_m=local.tolist(), correction=correction_audit if corrected is not None else None,
                recovered_indices=sorted(rows[j]['index'] for j in poses),
                replaced_unassociated_indices=[rows[j]['index'] for j in rejected_visual if j<stop],
                held_occlusion_indices=[rows[j]['index'] for j in sorted(poses) if checks[j].get('held_occlusion')],
                release_bridged_indices=[rows[j]['index'] for j in sorted(poses)
                                         if checks[j].get('release_bridge_evidence')],
                image_veto_indices=image_vetoes, motion_veto_indices=motion_vetoes,
                associated_visual_indices=[rows[j]['index'] for j in associated if j<=stop])


def recover_forward_grasps(rows, sensor, check_pose, *, grid_clock, check_occlusion=None, check_axis=None):
    """Use a pre-pickup object position only at an observed pressure transition."""
    windows=[]
    if sensor is not None:
        locations={row['index']:j for j,row in enumerate(rows)}
        verified={}
        def check_visual(j):
            if j not in verified:
                verified[j]=check_pose(rows[j])
            return verified[j]
        for start in range(1,len(rows)):
            if (not _released(rows[start-1],sensor)
                    or _contact_hand(rows[start],sensor) is None
                    or rows[start]['time_s']-rows[start-1]['time_s']>MEMORY_LIMITS['max_exposure_gap_s']):
                continue
            anchor,support=_pickup_anchor(rows,start,sensor,check_visual,locations)
            if anchor is not None:
                mapping=_episode(rows,start,_episode_end(rows,start,sensor),anchor,support,
                                 sensor,check_pose,check_visual,grid_clock,locations,check_occlusion,check_axis)
                if mapping is not None:
                    windows.append(mapping)
    return dict(version=VERSION,config=CONFIG,windows=windows,
                recovered_exposures=sum(len(w['recovered_indices']) for w in windows))
