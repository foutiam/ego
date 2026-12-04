"""Fit a supported, stationary cup from multiple same-exposure silhouettes."""
import numpy as np
from scipy.optimize import least_squares

from v7_candidate_sequence import point
from v7_joint_attachment import _unit, _basis
from v7_visual_candidates import _residual_for_feature, _summary

VERSION = 'v7-supported-world-pose-v1'
MAX_TAIL_SECONDS = 1.5
MIN_SETTLE_S = .28
MIN_OBSERVATIONS = 4


def _score(model, pose, features):
    errors = {}
    for feature in features:
        h = _summary(model, *pose, feature, 'holdout')
        error = h.get('contour_median_px')
        if (h.get('foreground_samples', 0) >= 6 and error is not None and
                h.get('foreground_within_4px_fraction', 0.) >= .78):
            errors[feature['eye']] = float(error)
    return errors


def _fit(model, model_rows, features, banks, support, tail):
    normal = _unit(support['normal_reference'])
    u, v = _basis(normal)
    basis = np.column_stack((u,v))
    plane = float(support['offset_m'])
    sample = [tail[j] for j in np.linspace(0,len(tail)-1,min(7,len(tail)),dtype=int)]
    centers = []
    for j in sample:
        cam = model_rows[j]['camera']
        origin = -np.asarray(cam['R_cam_from_reference']).T @ np.asarray(cam['t_cam_from_reference_m'])
        for c in sorted((c for c in banks[j] if c.get('accepted')), key=lambda x:x['cost'])[:3]:
            p,_ = point(c)
            ray = p-origin
            if abs(ray @ normal) > .05:
                scale = (model.height*.5 - plane - origin@normal) / (ray@normal)
                if .65 <= scale <= 1.5:
                    centers.append((origin + scale*ray) @ basis)
    if not centers:
        return None
    seed = np.median(centers,axis=0)
    choices = []
    for sign in (1.,-1.):
        def pose(q):
            axis = _unit(sign*normal+basis@q[2:4])
            center = basis@q[:2] - plane*normal
            return center+normal*(-model.gap(center,axis,support)+q[4]), axis
        def residual(q):
            p = pose(q)
            losses = [_residual_for_feature(model,*p,f) for j in sample for f in features[j]]
            return np.concatenate([r/np.sqrt(max(1,len(r))) for r in losses]+[[q[4]/.009]])
        start = np.r_[seed,0.,0.,0.]
        outer = np.array([.065,.065,.18,.18,.008])
        fit = least_squares(residual,start,bounds=(start-outer,start+outer),
                            loss='soft_l1',max_nfev=18,diff_step=.015)
        p = pose(fit.x)
        checks = [_score(model,p,features[j]) for j in sample]
        left = [e[0] for e in checks if 0 in e]
        right = [e[1] for e in checks if 1 in e]
        if (len(left)>=MIN_OBSERVATIONS and len(right)>=MIN_OBSERVATIONS and
                np.median(left)<=2.5 and np.median(right)<=4.5):
            choices.append((float(np.median(left)+.5*np.median(right)),p))
    if not choices:
        return None
    choices.sort(key=lambda x:x[0])
    if len(choices)>1 and choices[1][0]-choices[0][0]<.55:
        return None
    return choices[0][1],sample


def release_candidates(model, model_rows, banks, features_at, sensor, support, first_index):
    report = dict(version=VERSION, windows=[])
    if (sensor is None or not support or not support.get('accepted_for_coarse_interaction')
            or not model.shape.get('rim_diameter_m') or model.rt/model.rb < 1.10):
        return {},report
    output = {}
    contacts = sensor['contacts']
    for first in range(1,len(model_rows)):
        src = first+first_index
        if not contacts[src-1]['opposed'] or not contacts[src]['known'] or contacts[src]['opposed']:
            continue
        end = first
        while end<len(model_rows) and contacts[end+first_index]['known'] and not contacts[end+first_index]['opposed']:
            end+=1
        if end-first<MIN_OBSERVATIONS:
            continue
        lower = next((j for j in range(first,end) if model_rows[end-1]['time_s']-model_rows[j]['time_s']<=MAX_TAIL_SECONDS),end)
        fs = {j: features_at(j+first_index) for j in range(lower,end)}
        tail = [j for j in fs if len(fs[j])==2 and all('samples' in f for f in fs[j])]
        if len(tail)<MIN_OBSERVATIONS:
            continue
        # Fit on the late observations. Validate independently toward release.
        fit = _fit(model,model_rows,fs,banks,support,tail[-max(9,len(tail)//2):])
        if fit is None:
            continue
        p,witnesses=fit
        selected=[]
        for j in range(lower,end):
            if model_rows[j]['time_s']-model_rows[first]['time_s'] < MIN_SETTLE_S:
                continue
            errors=_score(model,p,fs[j])
            if errors.get(0,99.)>2.9 or errors.get(1,0.)>7.:
                continue
            selected.append(j)
        if len(selected)<MIN_OBSERVATIONS:
            continue
        selected = [j for j in selected if (j in witnesses or sum(
            abs(model_rows[i]['time_s']-model_rows[j]['time_s'])<=.16 for i in selected)>=3)]
        if not selected:
            continue
        event=dict(release_index=src,visual_anchor_indices=[j+first_index for j in witnesses],
                   source_indices=[j+first_index for j in selected],center=p[0].tolist(),axis=p[1].tolist())
        report['windows'].append(event)
        for j in selected:
            output[j]=dict(point=p,candidate_id=VERSION, accepted=True,preaccept=True,cost=.12,
                           supported_release=event,release_anchor_bilateral=len(_score(model,p,fs[j]))==2)
    return output,report



def complete_supported_intervals(rows, candidates, grid_clock):
    """Resume a corroborated constant world pose once its direction is established."""
    from v7_bracketed_grasp import _motion_safe
    from v7_joint_attachment import _as_row, _axis_angle, _memory_motion

    recovered = []
    groups = {}
    for j,candidate in candidates.items():
        groups.setdefault(candidate['supported_release']['release_index'],[]).append(j)
    for group in groups.values():
        pose=point(candidates[group[0]])
        anchors = [j for j in group if rows[j]['valid'] and rows[j].get('supported_release')
                   and np.linalg.norm(point(rows[j])[0]-pose[0]) < .008
                   and _axis_angle(point(rows[j])[1],pose[1]) < .12]
        if len(anchors)<2 or rows[anchors[-1]]['time_s']-rows[anchors[0]]['time_s']<.07:
            continue
        supported = {j:pose for j in group if not rows[j]['valid']
                     and min(abs(rows[j]['time_s']-rows[k]['time_s']) for k in anchors)<=.32}
        selected = supported if not supported or _memory_motion(rows,supported,grid_clock) else \
            _motion_safe(rows,supported,grid_clock,{row['index']:j for j,row in enumerate(rows)})[0]
        for j,p in selected.items():
            rows[j]=dict(_as_row(rows[j],p),mode='v7_stationary_joint_candidate',
                         candidate_source=VERSION,visual_update_accepted=False,
                         conditional_prediction=True,uses_future_observations=True,
                         tracking_quality_state='conditional_stationary_multiview',
                         supported_release=candidates[j]['supported_release'],
                         visual_rejection_reason=None,pose_valid_for_retargeting=False,
                         geometry_qualified=False,
                         confidence=dict(score=.22,grade='conditional',calibrated=False,is_probability=False))
            recovered.append(rows[j]['index'])
    return recovered
