"""Fill a bounded same-grasp stereo outage from a measured wrist trajectory."""
import numpy as np
from scipy.optimize import minimize

from v7_candidate_sequence import LIMITS, point
from v7_forward_grasp import _motion_safe
from v7_joint_attachment import (MEMORY_LIMITS, _as_row, _contact_hand, _direct_visual,
                                 _grid_template, _memory_motion, _smooth_memory)
from v7_stationary_memory import _stationary_image_evidence, _strong_pose_depth

VERSION = 'v7-bracketed-wrist-bridge-v1'
CONFIG = dict(max_bracket_s=1.2, max_support_gap_s=.20, max_reacquisition_s=.65,
              max_closing_center_error_m=.020,
              max_wrist_deviation_m=MEMORY_LIMITS['max_smoothing_center_m'])


def _linear_dynamics(points, weights, times):
    """Build linear operators for the same derivatives used by motion_audit."""
    dt = np.diff(times)
    velocity = np.diff(points, axis=0) / dt[:, None]
    velocity_weights = np.diff(weights, axis=0) / dt[:, None]
    midpoint = .5 * (dt[1:] + dt[:-1])
    acceleration = np.diff(velocity, axis=0) / midpoint[:, None]
    acceleration_weights = np.diff(velocity_weights, axis=0) / midpoint[:, None]
    for values, matrix, limit in ((velocity, velocity_weights, LIMITS['max_speed_m_s']),
                                   (acceleration, acceleration_weights, LIMITS['max_acceleration_m_s2'])):
        active = np.any(matrix != 0., axis=1)
        yield values[active]/limit, matrix[active]/limit


def _fit_centers(rows, raw, clock):
    if _memory_motion(rows, raw, clock):
        return raw
    indices = sorted(raw)
    cap = CONFIG['max_wrist_deviation_m']
    columns = {index: col for col, index in enumerate(indices)}
    points, weights, times = [], [], []
    position = {}
    for i, row in enumerate(rows):
        variable = i in columns
        if not variable and not row['valid']:
            continue
        center = raw[i][0] if variable else point(row)[0]
        weight = np.zeros(len(indices))
        if variable:
            weight[columns[i]] = cap
        position[i] = center, weight
        points.append(center)
        weights.append(weight)
        times.append(row['time_s'])
    source = list(_linear_dynamics(np.asarray(points), np.asarray(weights), np.asarray(times)))
    template, _ = _grid_template(rows, raw, clock)
    if not template:
        return {}
    points, weights, times = [], [], []
    for slot in template:
        left, right, alpha = (slot[key] for key in ('left','right','alpha'))
        c0, w0 = position[left]
        c1, w1 = position[right]
        points.append((1.-alpha)*c0+alpha*c1)
        weights.append((1.-alpha)*w0+alpha*w1)
        times.append(slot['time_s'])
    grid = list(_linear_dynamics(np.asarray(points), np.asarray(weights), np.asarray(times)))
    # Each point stays inside the existing smoothing radius around the wrist
    # prediction. Translation constraints use both actual exposure time and 30 Hz.
    values = np.vstack([base for base,_ in source+grid] + [np.zeros((len(indices),3))])
    matrix = np.vstack([weights for _,weights in source+grid] + [np.eye(len(indices))])
    def residual(x):
        return values+matrix@x.reshape(-1,3)
    def constraints(x):
        return (1.-1e-6)-np.sum(residual(x)**2,axis=1)
    def jacobian(x):
        return (-2.*matrix[:,:,None]*residual(x)[:,None,:]).reshape(len(matrix),-1)
    result = minimize(lambda x: .5*np.dot(x,x), np.zeros(3*len(indices)), jac=lambda x:x,
        method='SLSQP', bounds=[(-1.,1.)]*(3*len(indices)),
        constraints=[dict(type='ineq',fun=constraints,jac=jacobian)],
        options=dict(maxiter=45,ftol=1e-8))
    if not np.isfinite(result.x).all() or np.min(constraints(result.x)) < -1e-8:
        return {}
    fitted = {j:(raw[j][0]+cap*delta,raw[j][1]) for j,delta in zip(indices,result.x.reshape(-1,3))}
    return fitted if _memory_motion(rows, fitted, clock) else {}


def recover_bracketed_grasps(rows, sensor, episodes, check_pose, *, grid_clock):
    """Bridge missing image data only within corroborated continuous contacts."""
    events = []
    result = dict(version=VERSION, config=CONFIG, windows=events, recovered_exposures=0)
    if sensor is None:
        return result
    locations = {row['index']: i for i, row in enumerate(rows)}
    for episode in episodes:
        start, end = (locations[episode[key]] for key in ('pickup_index','last_grasp_index'))
        visual = [locations[i] for i in episode['associated_visual_indices']]
        support = sorted(set(visual + [locations[i] for i in episode['held_occlusion_indices']]))
        offset = np.asarray(episode['initial_hand_offset_m'])
        i = start
        while i <= end:
            if rows[i]['valid']:
                i += 1
                continue
            first = i
            while i <= end and not rows[i]['valid']:
                i += 1
            if first == start or i > end:
                continue
            left, right = first-1, i
            before = next((j for j in reversed(support) if start<=j<=left),None)
            after = next((j for j in support if right<=j<=end),None)
            closing = next((j for j in visual if j>=right and _direct_visual(rows[j])),None)
            event = dict(first=rows[first]['index'],last=rows[i-1]['index'],recovered_indices=[])
            events.append(event)
            if (before is None or after is None or closing is None
                    or rows[first]['time_s']-rows[before]['time_s']>CONFIG['max_support_gap_s']
                    or rows[after]['time_s']-rows[i-1]['time_s']>CONFIG['max_support_gap_s']
                    or rows[after]['time_s']-rows[before]['time_s']>CONFIG['max_bracket_s']
                    or rows[closing]['time_s']-rows[end]['time_s']>CONFIG['max_reacquisition_s']):
                event.update(reason='no_bounded_visual_bracket')
                continue
            span = range(before,after+1)
            if (any(_contact_hand(rows[j],sensor) is None for j in span)
                    or any(rows[j]['time_s']-rows[j-1]['time_s']>MEMORY_LIMITS['max_exposure_gap_s']
                           for j in range(before+1,after+1))):
                event.update(reason='contact_or_wrist_not_continuous')
                continue
            # Verify closure against the original attachment, before any
            # release correction has already moved the candidate toward it.
            rotation, translation = _contact_hand(rows[min(end,closing)],sensor)
            closure_error = float(np.linalg.norm(rotation@offset+translation-point(rows[closing])[0]))
            if closure_error>CONFIG['max_closing_center_error_m'] or not _strong_pose_depth(check_pose(rows[closing])):
                event.update(reason='independent_reacquisition_does_not_confirm_attachment')
                continue
            left_pose, right_pose = point(rows[left]), point(rows[right])
            lr, lt = _contact_hand(rows[left],sensor)
            rr, rt = _contact_hand(rows[right],sensor)
            p0, p1 = lr.T@(left_pose[0]-lt), rr.T@(right_pose[0]-rt)
            t0, t1 = rows[left]['time_s'], rows[right]['time_s']
            raw = {}
            for j in range(first,right):
                blend = (rows[j]['time_s']-t0)/(t1-t0)
                r, t = _contact_hand(rows[j],sensor)
                raw[j] = r@((1.-blend)*p0+blend*p1)+t, left_pose[1]
            if any(_stationary_image_evidence(check_pose(_as_row(rows[j],pose))) not in ('unknown','supported')
                   for j,pose in raw.items()):
                event.update(reason='current_image_or_depth_conflict')
                continue
            selected = _fit_centers(rows,raw,grid_clock)
            vetoes = []
            if not selected:
                smooth = _smooth_memory(rows,raw,list(raw),[left,right])
                candidate = {j:(smooth[j][0],pose[1]) for j,pose in raw.items()}
                selected, vetoes = _motion_safe(rows,candidate,grid_clock,locations)
            checks = {j:check_pose(_as_row(rows[j],pose)) for j,pose in selected.items()}
            if any(_stationary_image_evidence(check) not in ('unknown','supported') for check in checks.values()):
                event.update(reason='fitted_pose_conflicts_with_current_image')
                continue
            if not selected:
                event.update(reason='source_or_grid_motion_rejected')
                continue
            for j,pose in selected.items():
                row = _as_row(rows[j],pose)
                row.update(mode='v7_tactile_two_sided_prediction',
                    candidate_source='bracketed_wrist_translation_with_visual_axis',
                    conditional_prediction=True, visual_update_accepted=False, uses_future_observations=True,
                    new_human_observation=False, hand_attachment_used=True, contact_axis_source='carried_world_axis',
                    visual_rejection_reason='object_image_missing_during_corroborated_grasp',
                    tracking_quality_state='conditional_contact_memory', pose_valid_for_retargeting=False,
                    geometry_qualified=False, axial_yaw_observable=False,
                    memory_anchor_indices=episode['visual_anchor_indices']+[rows[closing]['index']],
                    grasp_pickup_index=rows[start]['index'],
                    grasp_support_indices=[rows[before]['index'],rows[after]['index']],
                    uncertainty_semantics='visual_bracket_and_contact_gated_wrist_translation',
                    conditional_visual_check=checks[j],
                    confidence=dict(score=.15,grade='conditional',calibrated=False,is_probability=False))
                if 'contact_evidence' in row:
                    row['contact_evidence']=dict(row['contact_evidence'],used_for_attachment_gate=True,used_for_pose=False)
                rows[j] = row
            event.update(status='accepted',recovered_indices=[rows[j]['index'] for j in selected],
                support_indices=[rows[before]['index'],rows[after]['index']],
                visual_reacquisition_index=rows[closing]['index'],closing_center_error_m=closure_error,
                motion_veto_indices=vetoes,max_wrist_deviation_m=max(
                    float(np.linalg.norm(pose[0]-raw[j][0])) for j,pose in selected.items()))
    result['recovered_exposures'] = sum(len(e['recovered_indices']) for e in events)
    return result

