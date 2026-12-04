"""Select independent V7 visual hypotheses with explicit unknowns and motion caps.

No previous object trajectory or prior validity decisions are used. Candidate
scores are engineering costs, not probabilities or independent pose truth.
"""
import itertools
import math
import numpy as np
from scipy.optimize import minimize
from anchored_contact_tracker import DEFAULTS as LIMITS

VERSION='raw-visual-candidate-second-order-v1'
CONFIG=dict(beam_size=250,unknown_cost=15.,max_conditional_gap_frames=2,
            max_conditional_gap_s=.15,max_candidates_per_frame=12)


def point(candidate):
    p=candidate.get('point')
    if p is None:
        p=(candidate.get('center_reference_m'),candidate.get('axis_reference'))
    try:
        c,a=np.asarray(p[0],float),np.asarray(p[1],float)
        if c.shape!=(3,) or a.shape!=(3,) or not np.isfinite(c).all() or not np.isfinite(a).all():return None
        norm=np.linalg.norm(a)
        return (c,a/norm) if norm>=1e-9 else None
    except (TypeError,ValueError,IndexError):return None


def rates(a,b,dt):
    if dt<=0:raise ValueError('Source exposure times must increase')
    cross=np.cross(a[1],b[1]);s=np.linalg.norm(cross);dot=float(np.clip(a[1]@b[1],-1.,1.))
    if s<1e-10:
        w=np.zeros(3) if dot>0 else np.full(3,np.inf)
    else:w=cross*(math.acos(dot)/(s*dt))
    return (b[0]-a[0])/dt,w


def _motion_report(current_rates, dt, previous_rates=None, previous_dt=None):
    v,w=current_rates
    report=dict(speed_m_s=float(np.linalg.norm(v)),axis_speed_rad_s=float(np.linalg.norm(w)),
                acceleration_m_s2=None,axis_acceleration_rad_s2=None,passed=True)
    if previous_rates is not None:
        pv,pw=previous_rates
        mid=(dt+previous_dt)/2
        report.update(acceleration_m_s2=float(np.linalg.norm(v-pv)/mid),
                      axis_acceleration_rad_s2=float(np.linalg.norm(w-pw)/mid))
    pairs=(('speed_m_s','max_speed_m_s'), ('axis_speed_rad_s','max_angular_speed_rad_s'),
           ('acceleration_m_s2','max_acceleration_m_s2'), ('axis_acceleration_rad_s2','max_angular_acceleration_rad_s2'))
    for key,limit in pairs:
        if report[key] is not None and (not np.isfinite(report[key]) or report[key]>LIMITS[limit]+1e-8):report['passed']=False
    return report


def motion(a,b,dt,previous=None,previous_dt=None):
    current_rates=rates(a,b,dt)
    previous_rates=rates(previous,a,previous_dt) if previous is not None else None
    return _motion_report(current_rates,dt,previous_rates,previous_dt)


def motion_audit(rows):
    valid=[(i,pose) for i,row in enumerate(rows) if row.get('valid') and (pose:=point(row)) is not None]
    result=[]
    previous_rates,previous_dt,previous_index=None,None,None
    for (left,a),(right,b) in itertools.pairwise(valid):
        dt=rows[right]['time_s']-rows[left]['time_s']
        current_rates=rates(a,b,dt)
        report=_motion_report(current_rates,dt,previous_rates,previous_dt)
        report.update(left_index=rows[left]['index'],right_index=rows[right]['index'],
                      previous_index=previous_index,spans_unknown=right-left>1)
        result.append(report)
        previous_rates,previous_dt,previous_index=current_rates,dt,rows[left]['index']
    return result


def _accepted(candidate):
    value=candidate.get('accepted',candidate.get('preaccept',candidate.get('visual_supported',False)))
    return isinstance(value,(bool,np.bool_)) and bool(value)


def _batch_rates(c0, a0, c1, a1, dt):
    """The same directed-axis velocity as rates(), with broadcastable pose batches."""
    cross = np.cross(a0, a1)
    length = np.linalg.norm(cross, axis=-1)
    dot = np.clip(np.sum(a0 * a1, axis=-1), -1., 1.)
    rotating = length >= 1e-10
    denominator = np.where(rotating, length * dt, 1.)
    axis_rate = cross * (np.where(rotating, np.arccos(dot), 0.) / denominator)[..., None]
    axis_rate[~rotating & (dot <= 0.)] = np.inf
    return (c1 - c0) / dt[..., None], axis_rate


def _beam_transition_costs(times, current, candidates, states, positions):
    """Reuse rates by last pose and check each surviving state's acceleration in batches."""
    costs = np.zeros((len(states), len(candidates)), dtype=float)
    active = [(i, older, latest) for i, (older, latest) in enumerate(states) if latest is not None]
    if not active or not candidates:
        return costs

    last_indices = dict.fromkeys(latest for _, _, latest in active)
    last_indices = {latest: j for j, latest in enumerate(last_indices)}
    centers, axes = map(np.asarray, zip(*(positions[t][k] for t, k in last_indices)))
    targets, target_axes = map(np.asarray, zip(*(pose for _, pose, _ in candidates)))
    dt = times[current] - times[[t for t, _ in last_indices]]
    linear, angular = _batch_rates(centers[:, None, :], axes[:, None, :], targets, target_axes, dt[:, None])
    speed = np.linalg.norm(linear, axis=-1)
    axis_speed = np.linalg.norm(angular, axis=-1)
    speed_ok = ((speed <= LIMITS['max_speed_m_s'] + 1e-8) &
                (axis_speed <= LIMITS['max_angular_speed_rad_s'] + 1e-8))
    step_cost = np.full(speed.shape, np.inf)
    step_cost[speed_ok] = .05 * speed[speed_ok] ** 2 + .01 * axis_speed[speed_ok] ** 2

    for i, _, latest in active:
        costs[i] = step_cost[last_indices[latest]]
    history = [(i, older, latest) for i, older, latest in active if older is not None]
    if history:
        origin, origin_axis = map(np.asarray, zip(*(positions[t][k] for _, (t, k), _ in history)))
        histories = [last_indices[latest] for _, _, latest in history]
        old_dt = times[[latest[0] for _, _, latest in history]] - times[[older[0] for _, older, _ in history]]
        v0, w0 = _batch_rates(origin, origin_axis, centers[histories], axes[histories], old_dt)
        mid = ((old_dt + dt[histories]) / 2.)[:, None]
        acceleration = np.linalg.norm(linear[histories] - v0[:, None, :], axis=-1) / mid
        axis_acceleration = np.linalg.norm(angular[histories] - w0[:, None, :], axis=-1) / mid
        violates = ((acceleration > LIMITS['max_acceleration_m_s2'] + 1e-8) |
                    (axis_acceleration > LIMITS['max_angular_acceleration_rad_s2'] + 1e-8) |
                    ~np.isfinite(acceleration) | ~np.isfinite(axis_acceleration))
        state_rows, columns = np.nonzero(violates)
        costs[np.asarray([i for i, _, _ in history])[state_rows], columns] = np.inf
    return costs


def select(times,banks,*,configuration=None,required=None):
    cfg=dict(CONFIG,**(configuration or {}));times=np.asarray(times,float)
    if len(times)!=len(banks) or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
        raise ValueError('Candidate banks require strictly increasing source exposure times')
    if cfg['beam_size']<=0 or cfg['max_candidates_per_frame']<=0:raise ValueError('Finite positive candidate caps required')
    # Keep the last two accepted candidate identities, including across unknown
    # frames, so a gap cannot silently bypass an observed velocity change.
    states={(None,None):(0.,())}
    positions=[]
    required = [False] * len(banks) if required is None else required
    if len(required) != len(banks):
        raise ValueError("One required flag is needed per candidate bank")
    for i,bank in enumerate(banks):
        candidates=[]
        for k,c in enumerate(bank):
            cost=c.get('cost')
            if not _accepted(c) or not isinstance(cost,(int,float,np.floating)) or not np.isfinite(cost):continue
            pose=point(c)
            if pose is not None:
                candidates.append((k,pose,float(cost)))
        candidates=sorted(candidates,key=lambda x:(x[2],x[0]))[:cfg['max_candidates_per_frame']]
        positions.append({k:pose for k,pose,_ in candidates})
        costs=_beam_transition_costs(times,i,candidates,states,positions)
        allowed=np.isfinite(costs)
        nxt={}
        def store(key,cost,route,k):
            if key not in nxt or cost<nxt[key][0]:
                nxt[key]=(cost,route,k)
        for j,((older,last),(cost,route)) in enumerate(states.items()):
            if not required[i]:
                store((older,last),cost+cfg['unknown_cost'],route,None)
            for col in np.flatnonzero(allowed[j]):
                k,_,emission=candidates[col]
                store((last,(i,k)),cost+max(0.,emission)+float(costs[j,col]),route,k)
        if not nxt:
            return [None] * len(banks), dict(method="no_feasible_required_path")
        # Preserve insertion-order tie breaks and build history only for beam survivors.
        states={key:(cost,route+(k,)) for key,(cost,route,k) in
                sorted(nxt.items(),key=lambda x:x[1][0])[:cfg['beam_size']]}
    total,route=min(states.values(),key=lambda x:x[0])
    return list(route),dict(method='second_order_bounded_beam',beam_size=cfg['beam_size'],
        total_engineering_cost=float(total),score_is_probability=False,uses_future_observations=True,
        old_object_pose_input_used=False,maximum_candidates_per_frame=cfg['max_candidates_per_frame'])


def _refine_conditional_gap(rows,first,right):
    """Adjust only inferred poses until both ends satisfy the unchanged caps."""
    before=[i for i in range(first) if rows[i].get('valid') and point(rows[i]) is not None][-2:]
    after=[i for i in range(right,len(rows)) if rows[i].get('valid') and point(rows[i]) is not None][:2]
    indices=before+list(range(first,right))+after
    if not before or not after:return None
    variable=list(range(first,right));seed=np.array([np.concatenate(point(rows[i])) for i in variable])
    if not np.isfinite(seed).all():return None
    fixed={i:point(rows[i]) for i in indices if i not in variable}
    def unpack(x):
        x=np.asarray(x).reshape(len(variable),6);result=dict(fixed)
        for i,q in zip(variable,x):
            norm=np.linalg.norm(q[3:])
            if norm<1e-8:return None
            result[i]=(q[:3],q[3:]/norm)
        return result
    def constraints(x):
        p=unpack(x)
        if p is None:return np.full(2*(len(indices)-1)+2*max(0,len(indices)-2),-1e6)
        values=[]
        for k in range(1,len(indices)):
            a,b=indices[k-1:k+1];prev=indices[k-2] if k>=2 else None
            dt=rows[b]['time_s']-rows[a]['time_s']
            previous_dt=rows[a]['time_s']-rows[prev]['time_s'] if prev is not None else None
            result=motion(p[a],p[b],dt,p[prev] if prev is not None else None,previous_dt)
            for metric,limit in (('speed_m_s','max_speed_m_s'),('axis_speed_rad_s','max_angular_speed_rad_s'),
                                 ('acceleration_m_s2','max_acceleration_m_s2'),('axis_acceleration_rad_s2','max_angular_acceleration_rad_s2')):
                if result[metric] is not None:
                    value=result[metric]/LIMITS[limit];values.append(1.-value if np.isfinite(value) else -1e6)
        return np.asarray(values)
    def objective(x):
        delta=(np.asarray(x).reshape(-1,6)-seed)/np.array([.01,.01,.01,.2,.2,.2])
        return float(np.sum(delta*delta))
    bounds=[]
    for row in seed:
        bounds.extend([(x-.03,x+.03) for x in row[:3]]+[(-1.5,1.5)]*3)
    try:
        fit=minimize(objective,seed.ravel(),method='SLSQP',bounds=bounds,
                     constraints=[dict(type='ineq',fun=constraints)],
                     options=dict(maxiter=80,ftol=1e-9))
    except (ValueError,FloatingPointError,np.linalg.LinAlgError):return None
    if not fit.success or np.min(constraints(fit.x))< -1e-8:return None
    p=unpack(fit.x)
    if p is None:return None
    for i in variable:
        rows[i]['center_reference_m']=p[i][0].tolist();rows[i]['axis_reference']=p[i][1].tolist()
        rows[i]['interpolation_kind']='motion_constrained_joint_gap'
    return dict(method='motion_constrained_joint_gap',max_center_adjustment_mm=float(
        max(np.linalg.norm(p[i][0]-s[:3])*1000 for i,s in zip(variable,seed))),
        uses_future_observations=True,new_human_observation=False)


def _joint_candidate_feasible(rows,audits,banks,first,right,limit):
    before=[j for j in range(first) if rows[j].get('valid') and point(rows[j]) is not None][-2:]
    after=[j for j in range(right,len(rows)) if rows[j].get('valid') and point(rows[j]) is not None][:2]
    if not before or not after:return True
    a,b=point(rows[before[-1]]),point(rows[after[0]])
    dot=float(np.clip(a[1]@b[1],-1,1));theta=math.acos(dot)
    if theta>=math.pi-1e-6:return True
    choices=[]
    for j in range(first,right):
        qualified=[c for c in banks[j] if _accepted(c) and point(c) is not None and
                   isinstance(c.get('cost'),(int,float,np.floating)) and np.isfinite(c['cost'])]
        if audits[j].get('qualified_candidate_count',0) and not qualified:return True
        if len(qualified)>limit:return True
        if qualified:
            choices.append(qualified)
        else:
            alpha=(rows[j]['time_s']-rows[before[-1]]['time_s'])/(rows[after[0]]['time_s']-rows[before[-1]]['time_s'])
            center=(1-alpha)*a[0]+alpha*b[0]
            axis=a[1] if theta<1e-8 else (math.sin((1-alpha)*theta)*a[1]+math.sin(alpha*theta)*b[1])/math.sin(theta)
            choices.append([dict(point=(center,axis),accepted=True,cost=0.)])
    if math.prod(len(group) for group in choices)>4096:return True
    for combination in itertools.product(*choices):
        inserted=[]
        for j,candidate in zip(range(first,right),combination):
            center,axis=point(candidate)
            inserted.append(dict(rows[j],valid=True,center_reference_m=center.tolist(),axis_reference=axis.tolist()))
        window=[rows[j] for j in before]+inserted+[rows[j] for j in after]
        if all(check['passed'] for check in motion_audit(window)):return True
    return False


def conditional_gaps(rows,audits,*,banks=None,configuration=None,proposal_check=None,joint_candidate_check=False):
    """Fill only short bracketed gaps, optionally checking each inferred pose against current images."""
    cfg=dict(CONFIG,**(configuration or {}));accepted=[];i=0
    while i<len(rows):
        if rows[i]['valid']:i+=1;continue
        first=i
        while i<len(rows) and not rows[i]['valid']:i+=1
        last=i-1;left,right=first-1,i
        if left<0 or right>=len(rows) or last-first+1>cfg['max_conditional_gap_frames']:continue
        if rows[right]['time_s']-rows[left]['time_s']>cfg['max_conditional_gap_s']:continue
        a,b=point(rows[left]),point(rows[right])
        # A clearly incompatible current candidate can be marked as an image
        # conflict, but it is never silently replaced by a measured pose.
        candidate_conflicts=[];ambiguous=False
        if joint_candidate_check:
            qualified_indices=[j for j in range(first,right) if audits[j].get('qualified_candidate_count',0)]
            if qualified_indices:
                if banks is None or _joint_candidate_feasible(rows,audits,banks,first,right,cfg['max_candidates_per_frame']):
                    ambiguous=True
                else:
                    candidate_conflicts=[rows[j]['index'] for j in qualified_indices]
        else:
            for j in range(first,right):
                if not audits[j].get('qualified_candidate_count',0):continue
                if banks is None:
                    ambiguous=True;break
                qualified=[c for c in banks[j] if _accepted(c) and point(c) is not None]
                if not qualified:
                    ambiguous=True;break
                compatible=[c for c in qualified if
                    motion(a,point(c),rows[j]['time_s']-rows[left]['time_s'])['passed'] and
                    motion(point(c),b,rows[right]['time_s']-rows[j]['time_s'])['passed']]
                if compatible:
                    ambiguous=True;break
                candidate_conflicts.append(rows[j]['index'])
        if ambiguous:continue
        dot=float(np.clip(a[1]@b[1],-1,1));theta=math.acos(dot)
        if theta>=math.pi-1e-6:continue
        proposal=[]
        for j in range(first,right):
            alpha=(rows[j]['time_s']-rows[left]['time_s'])/(rows[right]['time_s']-rows[left]['time_s'])
            center=(1-alpha)*a[0]+alpha*b[0]
            axis=a[1] if theta<1e-8 else (math.sin((1-alpha)*theta)*a[1]+math.sin(alpha*theta)*b[1])/math.sin(theta)
            r=dict(rows[j]);r.update(valid=True,center_reference_m=center.tolist(),axis_reference=axis.tolist(),
                mode='v7_short_gap_conditional_prediction',candidate_source='own_neighbor_interpolation',
                conditional_prediction=True,uses_future_observations=True,visual_update_accepted=False,
                visual_rejection_reason=('current_visual_candidates_incompatible_with_neighbor_motion'
                                         if rows[j]['index'] in candidate_conflicts else 'no_qualified_current_visual_candidate'),
                uncertainty_semantics='conditional_neighbor_estimate_not_current_observation_or_probability',
                interpolation_bracket=[rows[left]['index'],rows[right]['index']],
                pose_valid_for_retargeting=False,geometry_qualified=False)
            proposal.append(r)
        trial=list(rows);trial[first:right]=proposal
        conflict=[x for x in motion_audit(trial) if not x['passed'] and
                  x['left_index']<=rows[right]['index'] and x['right_index']>=rows[left]['index']]
        refinement=None
        if conflict:
            refinement=_refine_conditional_gap(trial,first,right)
            if refinement is None:continue
            conflict=[x for x in motion_audit(trial) if not x['passed'] and
                      x['left_index']<=rows[right]['index'] and x['right_index']>=rows[left]['index']]
            if conflict:continue
        if proposal_check is not None:
            checks=[proposal_check(trial[j]) for j in range(first,right)]
            if any(not isinstance(check,dict) or check.get('status') not in ('supported','unknown','conflict') for check in checks):
                raise ValueError('Invalid conditional proposal check')
            if any(check['status']=='conflict' for check in checks):continue
            for j,check in zip(range(first,right),checks):trial[j]['conditional_visual_check']=check
        rows[first:right]=trial[first:right]
        accepted.append(dict(first=rows[first]['index'],last=rows[last]['index'],left=rows[left]['index'],
            right=rows[right]['index'],current_visual_motion_conflicts=candidate_conflicts,
            refinement=refinement,mode='conditional_interpolation_not_new_observation'))
    return accepted
