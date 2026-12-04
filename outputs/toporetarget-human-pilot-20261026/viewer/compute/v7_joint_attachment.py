"""Bounded V7 recovery using jointly adjusted visual and hand-contact anchors.

All object poses supplied to this module are generated in the current V7 run.
The tactile signal gates an attachment hypothesis; it is never an object pose.
"""
import math
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from anchored_contact_tracker import DEFAULTS as MOTION_LIMITS
from sequence_contact_tracker import DEFAULTS as SENSOR_LIMITS, hand_evidence
from v7_candidate_sequence import motion_audit, point

VERSION = 'current-visual-two-sided-hand-grid-joint-v5'
CONFIG = dict(max_gap_frames=3, max_anchor_span_s=.20, max_anchor_hand_distance_m=.30,
              max_relative_center_drift_m=.03, max_relative_axis_drift_rad=.52,
              max_direct_center_shift_m=.015, max_direct_axis_shift_rad=.20,
              max_gap_center_shift_m=.03, max_gap_axis_shift_rad=.35,
              max_visual_cost_increase_px_equivalent=2., max_tag_rms_px=3.,
              grid_motion_check=True, max_attempts=2, max_iterations=100, per_attempt_seconds=10.,
              total_seconds=120.)


def opposed_contacts(fingers, ages, names, on, off):
    fingers = np.asarray(fingers, dtype=float);ages = np.asarray(ages, dtype=float)
    names = [str(name) for name in names];on = np.asarray(on, dtype=float);off = np.asarray(off, dtype=float)
    if (fingers.ndim != 2 or fingers.shape[1] != 5 or ages.shape != (len(fingers),) or
            len(names) != 5 or len(set(names)) != 5 or 'thumb' not in names or
            on.shape != (5,) or off.shape != (5,) or not np.isfinite(on).all() or
            not np.isfinite(off).all() or np.any(off <= 0) or np.any(on < off)):
        raise ValueError('Invalid recorded finger identity or pressure thresholds')
    thumb=names.index('thumb');other=[i for i in range(5) if i != thumb]
    state=False;result=[]
    for values,age in zip(fingers,ages):
        if not np.isfinite(values).all() or not np.isfinite(age) or not 0 <= age <= SENSOR_LIMITS['max_pressure_age_s']:
            state=False;result.append(dict(known=False,opposed=False,loaded=0));continue
        thresholds=off if state else on
        state=bool(values[thumb] >= thresholds[thumb] and np.any(values[other] >= thresholds[other]))
        result.append(dict(known=True,opposed=state,loaded=int(np.sum(values >= on))))
    return result


def load_sensor_evidence(src):
    viewer = Path(src.index_path).resolve().parents[2]
    branch = (viewer.parent / src.index['objectManifestUrl']).resolve()
    path = branch.with_name('sensor-evidence.npz')
    if not path.is_file():
        return None, dict(status='unknown', reason='source_sensor_evidence_absent')
    path = src.checked(path)
    needed = ('times', 'tag_R_ref', 'tag_t_ref_m', 'tag_valid', 'tag_source_age_s',
              'tag_corner_rms_px', 'tag_evidence_source', 'finger_delta_counts', 'pressure_age_s',
              'finger_names', 'primary_on_counts', 'primary_off_counts')
    with np.load(path, allow_pickle=False) as z:
        if any(key not in z.files for key in needed):
            return None, dict(status='unknown', reason='required_hand_or_pressure_field_absent')
        data = {key: np.array(z[key], copy=True) for key in needed}
    n = len(src.times)
    if data['times'].shape != (n,) or not np.allclose(data['times'], src.times, rtol=0, atol=1e-6):
        raise ValueError('Hand or pressure evidence does not match exposure timestamps')
    hands = hand_evidence(data, n, SENSOR_LIMITS)
    contacts = opposed_contacts(data['finger_delta_counts'],data['pressure_age_s'],data['finger_names'],
                                data['primary_on_counts'],data['primary_off_counts'])
    if data['tag_corner_rms_px'].shape != (n,) or data['tag_evidence_source'].shape != (n,):
        raise ValueError('Hand-marker quality evidence does not match exposure timestamps')
    accepted_sources = {'original_cam0_decoded', 'cam1_decoded', 'pixel_tracked_tag_plane'}
    for i in range(n):
        rms = float(data['tag_corner_rms_px'][i])
        source = str(data['tag_evidence_source'][i])
        if not np.isfinite(rms) or rms > CONFIG['max_tag_rms_px'] or source not in accepted_sources:
            hands[i] = None
    return dict(hands=hands, contacts=contacts, raw=data), dict(status='available',
        path=str(path), sha256=src.proof[str(path)], exposure_count=n,
        fresh_hand_count=sum(h is not None for h in hands),
        fresh_opposed_contact_count=sum(c['known'] and c['opposed'] for c in contacts),
        source='same_recording_hand_marker_and_tactile_evidence',
        tactile_semantics='fresh_opposed_contact_gate_not_object_pose',
        finger_names=[str(x) for x in data['finger_names']],
        primary_on_counts=data['primary_on_counts'].tolist(),primary_off_counts=data['primary_off_counts'].tolist(),
        hand_transform_semantics='recorded_marker_to_reference_not_independent_object_pose',
        old_object_pose_inputs=False)


def _axis_angle(a, b):
    return math.acos(float(np.clip(a @ b, -1., 1.)))


def _unit(a):
    a = np.asarray(a, dtype=float)
    norm = float(np.linalg.norm(a))
    if not np.isfinite(norm) or norm < 1e-10:
        raise ValueError('Invalid directed axis')
    return a / norm


def _slerp(a, b, alpha):
    theta = _axis_angle(a, b)
    if theta >= math.pi - 1e-6:
        raise ValueError('Directed axis interpolation is ambiguous')
    if theta < 1e-8:
        return _unit((1. - alpha) * a + alpha * b)
    return _unit((math.sin((1. - alpha) * theta) * a + math.sin(alpha * theta) * b) / math.sin(theta))


def _direct_visual(row):
    return (row.get('valid') is True and row.get('visual_update_accepted') is True and
            not row.get('conditional_prediction') and point(row) is not None)


def attachment_prior(rows, first, right, sensor):
    """Build hand-relative estimates only from fresh two-sided current-run visual anchors."""
    report = dict(status='unknown', uses_future_observations=True, new_human_observation=False,
                  tactile_supplies_pose=False, independent_ground_truth=False,
                  old_object_pose_inputs=False, axial_yaw_observable=False)
    if sensor is None:
        return None, dict(report, reason='source_hand_or_tactile_unavailable')
    left = first - 1
    if left < 0 or right >= len(rows) or not _direct_visual(rows[left]) or not _direct_visual(rows[right]):
        return None, dict(report, reason='two_direct_visual_anchors_unavailable')
    t0, t1 = float(rows[left]['time_s']), float(rows[right]['time_s'])
    if not 0. < t1 - t0 <= CONFIG['max_anchor_span_s']:
        return None, dict(report, reason='visual_anchor_span_outside_limit')
    indices = [int(rows[j]['index']) for j in range(left, right + 1)]
    hands, contacts = sensor['hands'], sensor['contacts']
    if any(i < 0 or i >= len(hands) or hands[i] is None for i in indices):
        return None, dict(report, reason='hand_marker_missing_or_stale')
    if any(i >= len(contacts) or not contacts[i]['known'] or not contacts[i]['opposed'] for i in indices):
        return None, dict(report, reason='opposed_contact_not_continuous_or_stale')
    relative = []
    for j, index in ((left, indices[0]), (right, indices[-1])):
        center, axis = point(rows[j]);rotation, translation = hands[index]
        local_center = rotation.T @ (center - translation)
        if np.linalg.norm(local_center) > CONFIG['max_anchor_hand_distance_m']:
            return None, dict(report, reason='visual_anchor_too_far_from_hand_marker')
        relative.append((local_center, _unit(rotation.T @ axis)))
    center_drift = float(np.linalg.norm(relative[0][0] - relative[1][0]))
    axis_drift = _axis_angle(relative[0][1], relative[1][1])
    if center_drift > CONFIG['max_relative_center_drift_m'] or axis_drift > CONFIG['max_relative_axis_drift_rad']:
        return None, dict(report, reason='visual_anchors_disagree_in_hand_frame',
                          relative_center_drift_m=center_drift, relative_axis_drift_rad=axis_drift)
    targets = {}
    for j in range(first, right):
        alpha = (float(rows[j]['time_s']) - t0) / (t1 - t0)
        local_center = (1. - alpha) * relative[0][0] + alpha * relative[1][0]
        local_axis = _slerp(relative[0][1], relative[1][1], alpha)
        rotation, translation = hands[int(rows[j]['index'])]
        targets[j] = (rotation @ local_center + translation, _unit(rotation @ local_axis))
    report.update(status='supported_hypothesis', reason=None, visual_anchor_indices=[indices[0], indices[-1]],
                  anchor_span_s=t1-t0, relative_center_drift_m=center_drift,
                  relative_axis_drift_rad=axis_drift, fresh_continuous_opposed_contact=True,
                  hand_marker_source=[str(sensor['raw']['tag_evidence_source'][i]) for i in indices],
                  hand_age_s=[float(sensor['raw']['tag_source_age_s'][i]) for i in indices],
                  pressure_age_s=[float(sensor['raw']['pressure_age_s'][i]) for i in indices],
                  semantics='two_current_visual_anchors_interpolated_in_recorded_hand_marker_frame_not_measured_pose')
    return targets, report


def _basis(axis):
    first = _unit(np.cross(axis, np.eye(3)[int(np.argmin(np.abs(axis)))]))
    return first, np.cross(axis, first)


def _gap_seed(rows, first, right, hand_targets):
    left = first - 1
    a, b = point(rows[left]), point(rows[right])
    t0, t1 = rows[left]['time_s'], rows[right]['time_s']
    result = {}
    for j in range(first, right):
        alpha = (rows[j]['time_s'] - t0) / (t1 - t0)
        result[j] = ((1 - alpha) * a[0] + alpha * b[0], _slerp(a[1], b[1], alpha))
    if hand_targets:
        return [dict(kind='hand_attachment', points=hand_targets), dict(kind='reference_interpolation', points=result)]
    return [dict(kind='reference_interpolation', points=result)]


def _local_indices(rows, left, right):
    before = [j for j in range(left) if rows[j].get('valid') and point(rows[j]) is not None][-2:]
    after = [j for j in range(right + 1, len(rows)) if rows[j].get('valid') and point(rows[j]) is not None][:2]
    if len(before) != 2 or len(after) != 2:
        return None
    return before + list(range(left, right + 1)) + after


def _candidate_window(rows, indices, poses):
    result = []
    for j in indices:
        if j in poses:
            center, axis = poses[j]
            result.append(dict(rows[j], valid=True, center_reference_m=center.tolist(), axis_reference=axis.tolist()))
        else:
            result.append(rows[j])
    return result


def _grid_template(rows, variable, clock):
    if clock is None:
        return [], set()
    locations = {int(row['index']): j for j,row in enumerate(rows)}
    variable = set(variable);valid=[];affected=set()
    times, lefts, rights, alphas = (clock[key] for key in ('time_s','left_index','right_index','interpolation_alpha'))
    if not (len(times)==len(lefts)==len(rights)==len(alphas)):
        raise ValueError('30Hz grid mapping fields differ')
    for slot,(t,left,right,alpha) in enumerate(zip(times,lefts,rights,alphas)):
        l=locations.get(int(left));r=locations.get(int(right))
        if l is None or r is None or not (l in variable or rows[l].get('valid')) or not (r in variable or rows[r].get('valid')):
            continue
        if rows[r]['time_s']-rows[l]['time_s']>.2 or not np.isfinite(alpha):
            continue
        entry=dict(index=slot,time_s=float(t),left=l,right=r,alpha=float(alpha))
        if l in variable or r in variable:
            affected.add(slot)
        valid.append(entry)
    positions=[j for j,item in enumerate(valid) if item['index'] in affected]
    if not positions:
        return [],set()
    return valid[max(0,positions[0]-2):min(len(valid),positions[-1]+3)],affected


def _grid_window(rows, poses, template):
    result=[]
    for item in template:
        l,r,alpha=item['left'],item['right'],item['alpha']
        a=poses[l] if l in poses else point(rows[l])
        b=poses[r] if r in poses else point(rows[r])
        if a is None or b is None:
            raise ValueError('30Hz grid anchor has no pose')
        center=(1-alpha)*a[0]+alpha*b[0]
        axis=_unit((1-alpha)*a[1]+alpha*b[1])
        result.append(dict(index=item['index'],time_s=item['time_s'],valid=True,
                           center_reference_m=center.tolist(),axis_reference=axis.tolist()))
    return result


def _affected_grid_motion(rows, poses, template, affected):
    return [item for item in motion_audit(_grid_window(rows,poses,template))
            if any(index in affected for index in (item['previous_index'],item['left_index'],item['right_index']))]


def _optimize(rows, first, right, seed, hand_targets, deadline, grid_clock=None):
    left = first - 1
    indices = _local_indices(rows, left, right)
    if indices is None:
        return None, {'status': 'rejected', 'reason': 'insufficient_boundary_context'}
    variable = list(range(left, right + 1))
    grid_template,grid_affected=_grid_template(rows,variable,grid_clock)
    if grid_clock is not None and not grid_template:
        return None, {'status':'rejected','reason':'affected_30hz_grid_context_unavailable'}
    bases = {j: point(rows[j]) if j in (left, right) else seed[j] for j in variable}
    axes = {j: _basis(bases[j][1]) for j in variable}
    fixed = {j: point(rows[j]) for j in indices if j not in variable}
    bounds = []
    for j in variable:
        center = CONFIG['max_direct_center_shift_m'] if j in (left, right) else CONFIG['max_gap_center_shift_m']
        axis = CONFIG['max_direct_axis_shift_rad'] if j in (left, right) else CONFIG['max_gap_axis_shift_rad']
        bounds.extend([(-center/.01, center/.01)] * 3 + [(-axis/.10, axis/.10)] * 2)
    def unpack(x):
        result = dict(fixed)
        for k, j in enumerate(variable):
            value = np.asarray(x[k*5:(k+1)*5]);center, axis = bases[j];u, v = axes[j]
            result[j] = (center + .01 * value[:3], _unit(axis + .10 * (value[3] * u + value[4] * v)))
        return result
    limits = (('speed_m_s','max_speed_m_s'), ('axis_speed_rad_s','max_angular_speed_rad_s'),
              ('acceleration_m_s2','max_acceleration_m_s2'), ('axis_acceleration_rad_s2','max_angular_acceleration_rad_s2'))
    def constraints(x):
        if time.monotonic() > deadline:
            raise TimeoutError('joint_window_time_budget_exceeded')
        poses = unpack(x);window = _candidate_window(rows, indices, poses)
        checks = motion_audit(window)+_affected_grid_motion(rows,poses,grid_template,grid_affected);values=[]
        for item in checks:
            for field, cap in limits:
                if item[field] is not None:
                    value = item[field] / MOTION_LIMITS[cap]
                    values.append(1. - 1e-6 - value * value if np.isfinite(value) else -1e6)
        for j in variable:
            c, a = poses[j];bc, ba = bases[j]
            center_cap=CONFIG['max_direct_center_shift_m'] if j in (left,right) else CONFIG['max_gap_center_shift_m']
            axis_cap=CONFIG['max_direct_axis_shift_rad'] if j in (left,right) else CONFIG['max_gap_axis_shift_rad']
            values.append(1. - (np.linalg.norm(c-bc)/center_cap)**2)
            values.append(1. - (_axis_angle(a,ba)/axis_cap)**2)
        if hand_targets:
            for j,target in hand_targets.items():
                center,axis=poses[j]
                values.append(1. - (np.linalg.norm(center-target[0])/CONFIG['max_relative_center_drift_m'])**2)
                values.append(1. - (_axis_angle(axis,target[1])/CONFIG['max_relative_axis_drift_rad'])**2)
        return np.asarray(values, dtype=float)
    def objective(x):
        if time.monotonic() > deadline:
            raise TimeoutError('joint_window_time_budget_exceeded')
        poses = unpack(x);value = 0.
        for k,j in enumerate(variable):
            d=np.asarray(x[k*5:(k+1)*5]);weight=1. if j in (left,right) else .2
            value += weight * (np.dot(d[:3],d[:3]) + .6*np.dot(d[3:],d[3:]))
        if hand_targets:
            for j,target in hand_targets.items():
                center,axis=poses[j]
                value += .7*(np.linalg.norm(center-target[0])/.015)**2
                value += .3*(_axis_angle(axis,target[1])/.20)**2
        return float(value)
    try:
        solved=minimize(objective, np.zeros(5*len(variable)), method='SLSQP', bounds=bounds,
                        constraints=[dict(type='ineq',fun=constraints)],
                        options=dict(maxiter=CONFIG['max_iterations'],ftol=1e-8))
        residual=constraints(solved.x)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError, TimeoutError) as exc:
        return None, dict(status='rejected',reason=str(exc) or 'joint_solver_failed')
    if not solved.success or not np.isfinite(solved.x).all() or np.min(residual)<-1e-7:
        return None, dict(status='rejected',reason='joint_motion_solver_not_feasible',
                          solver_status=int(solved.status),minimum_slack=float(np.min(residual)))
    poses=unpack(solved.x)
    window=_candidate_window(rows,indices,poses)
    if not all(item['passed'] for item in motion_audit(window)):
        return None, dict(status='rejected',reason='joint_motion_postcheck_failed')
    grid_checks=_affected_grid_motion(rows,poses,grid_template,grid_affected)
    if not all(item['passed'] for item in grid_checks):
        return None, dict(status='rejected',reason='joint_30hz_motion_postcheck_failed')
    return {j:poses[j] for j in variable}, dict(status='candidate',reason=None,
        objective=float(solved.fun),iterations=int(solved.nit),minimum_slack=float(np.min(residual)),
        context_indices=[int(rows[j]['index']) for j in indices],
        affected_30hz_slots=[slot+1 for slot in sorted(grid_affected)],
        checked_30hz_motion_transitions=len(grid_checks),
        adjusted_indices=[int(rows[j]['index']) for j in variable],
        direct_center_shift_mm={str(rows[j]['index']):float(1000*np.linalg.norm(poses[j][0]-bases[j][0])) for j in (left,right)},
        direct_axis_shift_rad={str(rows[j]['index']):float(_axis_angle(poses[j][1],bases[j][1])) for j in (left,right)})


def _as_row(row, pose):
    return dict(row, valid=True, center_reference_m=pose[0].tolist(), axis_reference=pose[1].tolist())


def _verified_visual_depth(check):
    if not isinstance(check,dict) or check.get('status')!='supported' or check.get('independent_ground_truth') is not False:
        return False
    consistency=check.get('paired_eye_consistency') or {}
    depth=check.get('stereo_depth_check') or {}
    views = check.get('visual_metrics')
    rim_pair = (check.get('bilateral_cup_rim') is True and isinstance(views, list)
                and [view.get('eye') for view in views] == [0, 1]
                and all(isinstance(view.get('rim_rms_px'), (int,float))
                        and 0. <= view['rim_rms_px'] <= 2.5 for view in views))
    return (consistency.get('state')=='geometrically_consistent' and depth.get('status')=='screened' and
            depth.get('gross_conflict') is False and (isinstance(views,dict) or rim_pair))


def recover(rows, sensor, check_pose, *, grid_clock=None, total_seconds=None):
    """Recover short gaps while jointly checking source and, when provided, 30Hz motion."""
    if not callable(check_pose):
        raise ValueError('Joint recovery requires a current-image and depth checker')
    budget = CONFIG['total_seconds'] if total_seconds is None else min(float(total_seconds), CONFIG['total_seconds'])
    if not np.isfinite(budget) or budget <= 0:
        raise ValueError('Joint recovery requires a finite positive time budget')
    started=time.monotonic();reports=[];i=0
    while i<len(rows):
        if rows[i].get('valid'):
            i+=1;continue
        first=i
        while i<len(rows) and not rows[i].get('valid'):
            i+=1
        right=i;last=right-1;left=first-1
        event=dict(first=int(rows[first]['index']),last=int(rows[last]['index']),
                   status='rejected',attempts=[],old_object_pose_inputs=False)
        if time.monotonic()-started>budget:
            event['reason']='joint_total_time_budget_exceeded';reports.append(event);break
        if (left<0 or right>=len(rows) or right-first>CONFIG['max_gap_frames'] or
                not _direct_visual(rows[left]) or not _direct_visual(rows[right])):
            event['reason']='no_bounded_direct_visual_anchors';reports.append(event);continue
        span=rows[right]['time_s']-rows[left]['time_s']
        if not 0<span<=CONFIG['max_anchor_span_s']:
            event['reason']='visual_anchor_span_outside_limit';reports.append(event);continue
        hand_targets,hand_report=attachment_prior(rows,first,right,sensor)
        event['attachment']=hand_report
        original_checks={j:check_pose(rows[j]) for j in (left,right)}
        event['original_anchor_checks']={str(rows[j]['index']):original_checks[j] for j in (left,right)}
        if any(not _verified_visual_depth(value) for value in original_checks.values()):
            event['reason']='original_visual_anchor_not_supported';reports.append(event);continue
        for initial in _gap_seed(rows,first,right,hand_targets)[:CONFIG['max_attempts']]:
            deadline=min(started+budget,time.monotonic()+CONFIG['per_attempt_seconds'])
            poses,attempt=_optimize(rows,first,right,initial['points'],hand_targets,deadline,grid_clock=grid_clock)
            attempt['initialization']=initial['kind'];event['attempts'].append(attempt)
            if poses is None:
                continue
            checks={j:check_pose(_as_row(rows[j],poses[j])) for j in poses}
            rejected=[int(rows[j]['index']) for j,check in checks.items() if not _verified_visual_depth(check)]
            if rejected:
                attempt.update(status='rejected',reason='joint_current_image_or_depth_conflict',rejected_indices=rejected)
                continue
            bad_cost=[]
            for j in (left,right):
                before=original_checks[j].get('image_cost');after=checks[j].get('image_cost')
                if (not isinstance(before,(float,int)) or not isinstance(after,(float,int)) or
                        not np.isfinite(before) or not np.isfinite(after) or
                        after>before+CONFIG['max_visual_cost_increase_px_equivalent']):
                    bad_cost.append(int(rows[j]['index']))
            if bad_cost:
                attempt.update(status='rejected',reason='joint_visual_fit_degraded',rejected_indices=bad_cost)
                continue
            proposed=list(rows)
            for j,pose in poses.items():
                proposed[j]=_as_row(rows[j],pose)
            if any(not c['passed'] for c in motion_audit(proposed)):
                attempt.update(status='rejected',reason='full_trajectory_motion_postcheck_failed')
                continue
            for j,pose in poses.items():
                old=rows[j];is_gap=first<=j<right
                updated=_as_row(old,pose)
                old_conf=old.get('confidence') or {}
                neighbors=[rows[left].get('confidence',{}).get('score',0.),rows[right].get('confidence',{}).get('score',0.)]
                source_score=min(neighbors) if is_gap else float(old_conf.get('score',0.))
                own_quality=(checks[j].get('engineering_quality') or {}).get('score')
                own_score=float(own_quality) if isinstance(own_quality,(int,float,np.floating)) and np.isfinite(own_quality) else 0.
                quality=min(.30,max(0.,float(source_score))*.5,max(0.,own_score)*.5)
                updated.update(mode='v7_joint_hand_visual_prediction' if is_gap and hand_targets else
                                    'v7_joint_visual_prediction' if is_gap else 'v7_joint_visual_anchor_refinement',
                    candidate_source='two_visual_anchors_and_hand_attachment' if is_gap and hand_targets else
                                     'two_visual_anchors_joint_interpolation' if is_gap else 'joint_adjustment_of_current_visual_pose',
                    joint_previous_candidate=old.get('candidate_source'),
                    joint_previous_center_reference_m=old.get('center_reference_m'),
                    joint_previous_axis_reference=old.get('axis_reference'),
                    joint_previous_candidate_score=old.get('candidate_score'),
                    joint_previous_fit_eye=old.get('fit_eye'),
                    joint_previous_initial_pose_source=old.get('initial_pose_source'),
                    joint_attachment_evidence=hand_report,
                    visual_metrics=checks[j]['visual_metrics'],stereo_depth_check=checks[j]['stereo_depth_check'],
                    fit_eye=None,joint_eye_support='both_eyes_checked_after_joint_optimization_not_independent_fit',
                    initial_pose_source='current_run_visual_anchors_and_hand_marker' if hand_targets else 'current_run_visual_anchors',
                    candidate_score=checks[j].get('image_cost'),candidate_score_is_probability=False,
                    candidate_score_semantics='joint_bilateral_image_pixel_equivalent_not_original_candidate_cost',
                    tracking_quality_state='conditional_hand_visual_joint' if hand_targets else 'conditional_visual_joint',
                    conditional_prediction=True,uses_future_observations=True,visual_update_accepted=False,
                    new_human_observation=False,current_visual_consistency_supported=True,
                    visual_rejection_reason=None if not is_gap else 'previous_motion_conflict_conditionally_resolved',
                    joint_visual_check=checks[j],joint_visual_anchor_indices=[int(rows[left]['index']),int(rows[right]['index'])],
                    contact_mode_hypothesis='fresh_opposed_contact_and_hand_marker' if hand_targets else 'unknown',
                    hand_attachment_used=bool(hand_targets),axial_yaw_observable=False,
                    pose_valid_for_retargeting=False,geometry_qualified=False,
                    uncertainty_semantics='current_visual_and_two_sided_joint_conditioned_not_independent_truth',
                    confidence=dict(score=quality,grade='conditional',calibrated=False,is_probability=False,
                                    semantics='minimum_of_anchor_and_current_visual_depth_engineering_quality_not_probability'))
                if 'contact_evidence' in updated:
                    updated['contact_evidence']=dict(updated['contact_evidence'],
                        used_for_attachment_gate=bool(hand_targets),used_for_pose=False)
                proposed[j]=updated
            rows[:]=proposed
            event.update(status='accepted',reason=None,initialization=initial['kind'],
                         recovered_indices=[int(rows[j]['index']) for j in range(first,right)],
                         adjusted_visual_indices=[int(rows[left]['index']),int(rows[right]['index'])],
                         hand_attachment_used=bool(hand_targets),uses_future_observations=True,
                         new_human_observation=False,independent_ground_truth=False)
            attempt['status']='accepted';break
        if event['status']!='accepted':
            event['reason']='no_joint_attempt_passed_visual_depth_and_motion_checks'
        reports.append(event)
    return reports, dict(version=VERSION,elapsed_seconds=time.monotonic()-started,
                         windows_attempted=len(reports),windows_accepted=sum(x['status']=='accepted' for x in reports),
                         recovered_exposures=sum(len(x.get('recovered_indices',[])) for x in reports),
                         source_and_30hz_motion_checked=grid_clock is not None,
                         old_object_pose_inputs=False,independent_ground_truth=False,config=CONFIG)


MEMORY_VERSION = 'v7-contact-memory-v2'
MEMORY_LIMITS = dict(two_sided_s=.75, one_sided_s=.60, max_exposure_gap_s=.12,
                     smoothing_s=.055, max_smoothing_center_m=.015, max_smoothing_axis_rad=.20,
                     repeat_visual_frames=3, repeat_visual_span_s=.15, max_stereo_image_cost=5.)


def _contact_hand(row, sensor):
    index = int(row['index'])
    hand = sensor['hands'][index]
    contact = sensor['contacts'][index]
    return hand if contact['known'] and contact['opposed'] else None


def _hand_relative_pose(row, sensor):
    if not _direct_visual(row):
        return None
    hand = _contact_hand(row, sensor)
    if hand is None:
        return None
    center, axis = point(row)
    rotation, translation = hand
    relative = rotation.T @ (center - translation), _unit(rotation.T @ axis)
    return relative if np.linalg.norm(relative[0]) <= CONFIG['max_anchor_hand_distance_m'] else None


def _same_grasp_pose(a, b):
    return (np.linalg.norm(a[0]-b[0]) <= CONFIG['max_relative_center_drift_m']
            and _axis_angle(a[1],b[1]) <= CONFIG['max_relative_axis_drift_rad'])


def _checked_stereo_contour(check):
    """Repeated bilateral contour support can anchor memory when disparity has no texture."""
    consistency = check.get('paired_eye_consistency') or {}
    depth = check.get('stereo_depth_check') or {}
    error = check.get('image_cost')
    return (check.get('status') in ('supported','unknown') and check.get('independent_ground_truth') is False
            and consistency.get('state') == 'geometrically_consistent'
            and depth.get('status') == 'unknown' and depth.get('gross_conflict') is False
            and isinstance(error, (int,float)) and 0. <= error <= MEMORY_LIMITS['max_stereo_image_cost'])


def _relative_anchor(rows, j, outward, sensor, check_pose):
    relative = _hand_relative_pose(rows[j], sensor)
    if relative is None:
        return None, None
    check = check_pose(rows[j])
    if _verified_visual_depth(check):
        return relative, dict(kind='stereo_and_depth', indices=[rows[j]['index']])
    if not _checked_stereo_contour(check):
        return None, None
    support = [rows[j]['index']]
    for k in (j + outward*i for i in range(1,MEMORY_LIMITS['repeat_visual_frames'])):
        if (not 0 <= k < len(rows)
                or abs(rows[k]['time_s']-rows[j]['time_s']) > MEMORY_LIMITS['repeat_visual_span_s']):
            return None, None
        neighbor = _hand_relative_pose(rows[k], sensor)
        if neighbor is None or not _same_grasp_pose(relative, neighbor):
            return None, None
        evidence = check_pose(rows[k])
        if not (_verified_visual_depth(evidence) or _checked_stereo_contour(evidence)):
            return None, None
        support.append(rows[k]['index'])
    return relative, dict(kind='repeated_stereo_contours_in_same_grasp', indices=support)


def _episode_prefix(rows, anchor, gap, sensor, limit):
    indices = []
    previous = anchor
    for j in gap:
        if (abs(rows[j]['time_s'] - rows[anchor]['time_s']) > limit
                or abs(rows[j]['time_s'] - rows[previous]['time_s']) > MEMORY_LIMITS['max_exposure_gap_s']
                or _contact_hand(rows[j], sensor) is None):
            break
        indices.append(j)
        previous = j
    return indices


def _smooth_memory(rows, poses, indices, anchors):
    """Filter marker jitter in exposure time while keeping both visual anchors fixed."""
    located = sorted((*indices, *anchors))
    times = np.array([rows[j]['time_s'] for j in located])
    values = [poses[j] if j in poses else point(rows[j]) for j in located]
    centers, axes = (np.stack(column) for column in zip(*values))
    bandwidth = MEMORY_LIMITS['smoothing_s']
    filtered = {}
    for j in indices:
        dt = times - rows[j]['time_s']
        weights = np.exp(-.5 * (dt / bandwidth)**2)
        # A local linear intercept avoids a time shift near an anchor or clip end.
        weights[np.abs(dt) > 2.5 * bandwidth] = 0.
        w1, w2 = weights @ dt, weights @ (dt * dt)
        denom = weights.sum() * w2 - w1*w1
        if denom <= 1e-12:
            filtered[j] = poses[j]
            continue
        intercept = weights * (w2 - w1*dt) / denom
        center, axis = intercept @ centers, _unit(intercept @ axes)
        original_center, original_axis = poses[j]
        if (np.linalg.norm(center-original_center) > MEMORY_LIMITS['max_smoothing_center_m']
                or _axis_angle(axis,original_axis) > MEMORY_LIMITS['max_smoothing_axis_rad']):
            filtered[j] = poses[j]
        else:
            filtered[j] = center, axis
    return filtered


def _memory_poses(rows, indices, anchors, relative, sensor):
    first = anchors[0]
    c0, a0 = relative[first]
    result = {}
    for j in indices:
        center, axis = c0, a0
        if len(anchors) == 2:
            last = anchors[1]
            c1, a1 = relative[last]
            alpha = (rows[j]['time_s'] - rows[first]['time_s']) / (rows[last]['time_s'] - rows[first]['time_s'])
            center = (1.-alpha)*c0 + alpha*c1
            axis = _slerp(a0, a1, alpha)
        rotation, translation = _contact_hand(rows[j], sensor)
        result[j] = rotation @ center + translation, _unit(rotation @ axis)
    return result


def _memory_motion(rows, poses, clock):
    affected_source = {rows[j]['index'] for j in poses}
    trial = _candidate_window(rows, range(len(rows)), poses)
    components = ('previous_index', 'left_index', 'right_index')
    if any(not m['passed'] and any(m[key] in affected_source for key in components)
           for m in motion_audit(trial)):
        return False
    template, affected = _grid_template(rows, poses, clock)
    return bool(template) and all(m['passed'] for m in _affected_grid_motion(rows, poses, template, affected))


def _accept_memory(rows, indices, anchors, poses, check_pose, clock):
    """Retain image-compatible samples and check their motion across any remaining holes."""
    both = len(anchors) == 2
    checks = {j: check_pose(_as_row(rows[j], poses[j])) for j in indices}
    accepted = [j for j in indices if checks[j].get('status') in ('supported', 'unknown')]
    rejected = sorted(rows[j]['index'] for j in indices if j not in accepted)
    if not accepted or (both and rejected):
        return {}, {}, rejected, 'current_image_or_depth_conflict'
    for count in (len(accepted),) if both else range(len(accepted), 0, -1):
        candidate = {j: poses[j] for j in accepted[:count]}
        if _memory_motion(rows, candidate, clock):
            return candidate, checks, rejected, None
    return {}, {}, rejected, 'source_or_30hz_motion_conflict'


def recover_contact_memory(rows, sensor, check_pose, *, grid_clock):
    """Fill only gaps backed by a fresh same-grasp episode and V7 visual anchors."""
    events = []
    if sensor is None:
        return dict(version=MEMORY_VERSION, config=MEMORY_LIMITS, windows=events, recovered_exposures=0)

    i = 0
    while i < len(rows):
        if rows[i]['valid']:
            i += 1
            continue
        first = i
        while i < len(rows) and not rows[i]['valid']:
            i += 1
        left, right = first-1, i
        relative, anchor_evidence = {}, {}
        for j, outward in ((left,-1),(right,1)):
            if 0 <= j < len(rows):
                value, evidence = _relative_anchor(rows,j,outward,sensor,check_pose)
                if value is not None:
                    relative[j], anchor_evidence[j] = value, evidence
        if not relative:
            continue
        left_prefix = (_episode_prefix(rows, left, range(first, right), sensor, MEMORY_LIMITS['two_sided_s'])
                       if left in relative else [])
        right_prefix = (_episode_prefix(rows, right, range(right-1, left, -1), sensor, MEMORY_LIMITS['two_sided_s'])
                        if right in relative else [])
        same_episode = len(left_prefix) == len(right_prefix) == right-first
        if same_episode:
            a,b = relative[left], relative[right]
            if not _same_grasp_pose(a,b):
                events.append(dict(first=rows[first]['index'], last=rows[right-1]['index'],
                                   status='rejected', reason='visual_anchors_disagree_in_hand_frame'))
                continue
            if rows[right]['time_s']-rows[left]['time_s'] > MEMORY_LIMITS['two_sided_s']:
                events.append(dict(first=rows[first]['index'], last=rows[right-1]['index'],
                                   status='rejected', reason='two_sided_anchor_span_exceeds_limit'))
                continue
            attempts = [(list(range(first,right)), [left,right])]
        else:
            attempts = [
                (_episode_prefix(rows, anchor, prefix, sensor, MEMORY_LIMITS['one_sided_s']), [anchor])
                for anchor, prefix in ((left,left_prefix),(right,right_prefix)) if prefix
            ]
        for indices, anchors in attempts:
            indices = [j for j in indices if not rows[j]['valid']]
            if not indices:
                continue
            raw = _memory_poses(rows, indices, anchors, relative, sensor)
            smoothed = _smooth_memory(rows, raw, indices, anchors)
            for trajectory in (smoothed, raw):
                selected, checks, image_vetoes, reason = _accept_memory(rows, indices, anchors, trajectory, check_pose, grid_clock)
                if selected:
                    break
            event = dict(first=rows[min(indices)]['index'], last=rows[max(indices)]['index'],
                         anchors=[rows[j]['index'] for j in anchors], status='accepted' if selected else 'rejected',
                         reason=reason, recovered_indices=sorted(rows[j]['index'] for j in selected),
                         anchor_evidence=[anchor_evidence[j] for j in anchors], image_veto_indices=image_vetoes)
            for j, pose in selected.items():
                score = min(float(rows[k]['confidence']['score']) for k in anchors)
                distance = min(abs(rows[j]['time_s'] - rows[k]['time_s']) for k in anchors)
                score = min(.30, score*.5) * (1. - .5 * distance/MEMORY_LIMITS['two_sided_s'])
                two_sided = len(anchors) == 2
                row = _as_row(rows[j], pose)
                row.update(mode=('v7_tactile_two_sided_prediction' if two_sided else 'v7_tactile_memory_prediction'),
                           candidate_source=('interpolated_hand_relative_visual_anchors' if two_sided
                                             else 'last_bound_hand_relative_visual_anchor'),
                           conditional_prediction=True, visual_update_accepted=False,
                           uses_future_observations=any(k > j for k in anchors),
                           new_human_observation=False, hand_attachment_used=True,
                           tracking_quality_state='conditional_contact_memory',
                           contact_mode_hypothesis='fresh_opposed_contact_and_hand_marker',
                           memory_anchor_indices=event['anchors'], memory_anchor_evidence=event['anchor_evidence'],
                           conditional_visual_check=checks[j],
                           pose_valid_for_retargeting=False, geometry_qualified=False,
                           axial_yaw_observable=False,
                           uncertainty_semantics='tactile_gated_hand_relative_prediction_not_measured_object_pose',
                           confidence=dict(score=score, grade='conditional', calibrated=False, is_probability=False))
                if 'contact_evidence' in row:
                    row['contact_evidence'] = dict(row['contact_evidence'], used_for_attachment_gate=True,
                                                   used_for_pose=False)
                rows[j] = row
            events.append(event)
    return dict(version=MEMORY_VERSION, config=MEMORY_LIMITS, windows=events,
                recovered_exposures=sum(len(e.get('recovered_indices', ())) for e in events))
