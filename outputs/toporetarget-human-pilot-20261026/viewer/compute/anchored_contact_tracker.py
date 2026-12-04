"""Identity-gated object memory and episode-level hand-relative tracking.

Partial silhouettes do not independently reset metric pose. Pressure gates a
conditional attachment, never certifies force closure. Offline endpoint
corrections are recorded separately from measured observations and raw SDK.
"""
from __future__ import annotations

import copy
import math
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

DEFAULTS = dict(min_stereo_edges=12, min_foreground_fraction=.60,
                max_foreground_fraction=1.50, min_edge_span=.60,
                max_stereo_edge_px=7., max_stereo_outside_px=4.,
                static_innovation_m=.025, contact_innovation_m=.035,
                max_memory_seconds=3.,
                max_attachment_m=.30, max_endpoint_correction_m=.08,
                max_endpoint_axis_rad=.85, max_endpoint_delay_s=1.5,
                max_gap_s=.3, reacquire_frames=3,
                max_speed_m_s=1.5, max_acceleration_m_s2=12.,
                max_angular_speed_rad_s=8., max_angular_acceleration_rad_s2=80.,
                monocular_max_edge_px=2.5, monocular_max_outside_px=1.5,
                monocular_max_prior_gap_m=.04, monocular_max_axis_rad=math.pi/6)


def point(row):
    try:
        c=np.asarray(row['center_reference_m'], float); a=np.asarray(row['axis_reference'], float)
        if c.shape!=(3,) or a.shape!=(3,) or not np.isfinite(c).all() or not np.isfinite(a).all() or np.linalg.norm(a)<1e-8:
            return None
        return c,a/np.linalg.norm(a)
    except (TypeError,KeyError,ValueError):
        return None


def stereo_candidates(pool, features, model, cfg):
    accepted=[]
    for candidate in pool:
        # A propagated pose is not an independent reacquisition observation.
        if candidate.get('conditional_prediction') or not candidate.get('visual_supported'):
            continue
        p=point(candidate)
        if p is None:
            continue
        views=[]
        for feature in features:
            eye=int(feature['eye']); score=next((s for s in candidate['per_view'] if s['eye']==eye),None)
            if score is None or score['exposed_count']<cfg['min_stereo_edges']:
                continue
            polygon=model.polygon(*p, feature)
            area=cv2.contourArea(polygon.astype(np.float32)); span=np.ptp(polygon,axis=0)
            observed=np.ptp(feature['exposed'],axis=0)/np.maximum(span,1.)
            fraction=float(feature['mask'].sum())/max(area,1.)
            # A support can hide the base of the real cup. Its separated
            # foreground need not occupy 60% of the whole projected cup.
            # Relax completeness only with an actual well-covered mouth
            # conic in this eye, still requiring independent stereo views.
            rim_supported=(feature.get('support_separation') is not None and
                           feature.get('rim_pixels') is not None and
                           score.get('rim_rms_px') is not None and score['rim_rms_px']<=2.5)
            min_fraction=.25 if rim_supported else cfg['min_foreground_fraction']
            min_span=.35 if rim_supported else cfg['min_edge_span']
            if (min_fraction<=fraction<=cfg['max_foreground_fraction'] and
                    np.min(observed)>=min_span and
                    score['exposed_edge_rms_px']<=cfg['max_stereo_edge_px'] and
                    score['outside_rms_px']<=cfg['max_stereo_outside_px']):
                views.append(eye)
        if set(views)=={0,1}:
            accepted.append(candidate)
    return sorted(accepted,key=lambda c:c['emission_cost'])


def monocular_candidates(pool, features, model, cfg):
    """Current target pixels and fixed shape may condition an existing identity.

    This is a single-eye geometric hypothesis, never stereo depth or a new
    initialization. The caller must additionally check the current motion prior.
    """
    shape=getattr(model,'shape',{})
    if shape.get('object_id') not in ('white_cup_1','white_cup_2'):return []
    accepted=[]
    for candidate in pool:
        if candidate.get('conditional_prediction') or not candidate.get('visual_supported'):continue
        p=point(candidate)
        if p is None:continue
        for feature in features:
            if int(feature['eye'])!=0:continue
            source=feature.get('source',{});geometry=source.get('fixed_geometry',{})
            if (source.get('valid') is not True or source.get('uses_future_initialization') or
                    source.get('identity_reason')!='initialized_target_video_memory_current_pixels_candidate' or
                    source.get('mask_origin')!='single_seed_official_SAM2_video_memory' or
                    geometry.get('object_id')!=shape['object_id'] or
                    any(not np.isclose(geometry.get(k,np.nan),shape.get(k,np.nan),atol=1e-9,rtol=0.)
                        for k in ('height_m','rim_diameter_m','bottom_diameter_m'))):continue
            score=next((s for s in candidate.get('per_view',[]) if s['eye']==0),None)
            if (score is None or score['exposed_count']<cfg['min_stereo_edges'] or
                    score.get('exposed_edge_rms_px') is None or
                    score['exposed_edge_rms_px']>cfg['monocular_max_edge_px'] or
                    score['outside_rms_px']>cfg['monocular_max_outside_px'] or
                    not model.projection_possible(*p,feature)):continue
            polygon=model.polygon(*p,feature)
            fraction=float(feature['mask'].sum())/max(cv2.contourArea(polygon.astype(np.float32)),1.)
            if not len(feature['exposed']):continue
            span=np.ptp(feature['exposed'],axis=0)/np.maximum(np.ptp(polygon,axis=0),1.)
            rim=(feature.get('support_separation') is not None and feature.get('rim_pixels') is not None and
                 score.get('rim_rms_px') is not None and score['rim_rms_px']<=2.5)
            if not ((.25 if rim else cfg['min_foreground_fraction'])<=fraction<=cfg['max_foreground_fraction'] and
                    np.min(span)>=(.35 if rim else cfg['min_edge_span'])):continue
            accepted.append(dict(candidate,observation_kind='monocular_fixed_shape',
                observation_eye=0,metric_depth_observed=False,
                observation_gate=dict(foreground_fraction=fraction,edge_span=span.tolist(),
                    exposed_count=score['exposed_count'],edge_rms_px=score['exposed_edge_rms_px'],
                    outside_rms_px=score['outside_rms_px'],rim_rms_px=score.get('rim_rms_px'),
                    fixed_dimensions=True,identity_is_conditional=True)))
            break
    return sorted(accepted,key=lambda c:c['emission_cost'])


def unit_mean(values):
    a=np.mean(values,axis=0); return a/max(np.linalg.norm(a),1e-8)


def select_visual_attachment_path(candidates, times):
    """Allow gradual finger/pinch motion without a single global offset ball.

    Temporal selection happens between independent visible frames. A later
    valid grasp configuration must not be discarded merely because it is far
    from the first configuration of a long pressure episode.
    """
    ids=sorted({q['index'] for q in candidates})
    groups=[[q for q in candidates if q['index']==i] for i in ids]
    if not groups:return []
    values=[np.array([q['cost'] for q in groups[0]])];back=[None]
    for k in range(1,len(groups)):
        dt=float(times[ids[k]]-times[ids[k-1]])
        transition=np.zeros((len(groups[k-1]),len(groups[k])))
        for a,prior in enumerate(groups[k-1]):
            for b,current in enumerate(groups[k]):
                world=np.linalg.norm(current['world_c']-prior['world_c'])
                local=np.linalg.norm(current['c']-prior['c'])
                angle=float(np.arccos(np.clip(current['a']@prior['a'],-1,1)))
                transition[a,b]=(.35*(local/(.025+.10*dt))**2+
                                  .20*(world/(.025+.6*dt))**2+
                                  .10*(angle/(.35+2.*dt))**2)
                if world>1.5*dt+.015:transition[a,b]+=100.
        totals=values[-1][:,None]+transition
        back.append(np.argmin(totals,axis=0))
        values.append(np.min(totals,axis=0)+np.array([q['cost'] for q in groups[k]]))
    chosen=[int(np.argmin(values[-1]))]
    for k in range(len(groups)-1,0,-1):chosen.append(int(back[k][chosen[-1]]))
    chosen.reverse()
    return [group[i] for group,i in zip(groups,chosen)]


def visual_motion_prediction(output, times, index, memory):
    if memory is None:return None
    prediction=(memory[0].copy(),memory[1].copy())
    if index>=2 and output[index-1]['pose'] is not None and output[index-2]['pose'] is not None:
        dt=times[index-1]-times[index-2]
        velocity=(output[index-1]['pose'][0]-output[index-2]['pose'][0])/dt
        if dt<=.3 and np.linalg.norm(velocity)<=1.5:
            prediction=(prediction[0]+velocity*(times[index]-times[index-1]),prediction[1])
    return prediction


def pick_visual_motion(candidates, prediction, dt):
    if not candidates:return None
    if prediction is None:return point(candidates[0])
    best=min(candidates,key=lambda q:q['emission_cost']+
        .4*(np.linalg.norm(point(q)[0]-prediction[0])/(.025+.6*dt))**2+
        .1*(np.arccos(np.clip(point(q)[1]@prediction[1],-1,1))/(.35+3*dt))**2)
    return point(best)


def episode_filter(times, pools, features, model, contacts, hands, *, config=None, check=None):
    """Return conditional poses using one evolving attachment per touch episode."""
    cfg={**DEFAULTS,**(config or {})}; check=check or (lambda:None)
    n=len(times); observations=[[dict(q,observation_kind='stereo') for q in stereo_candidates(p,fs,model,cfg)] for p,fs in zip(pools,features)]
    stereo_counts=[len(q) for q in observations]
    monocular=[monocular_candidates(p,fs,model,cfg) for p,fs in zip(pools,features)]
    output=[]; memory=None; last_visual=None; last_motion_support=None; stable=[]; pending=[]; attachment=None; episode=-1
    for i in range(n):
        check(); t=times[i]; candidates=observations[i]
        contact=bool(contacts[i]['known'] and contacts[i]['opposed'])
        hand=hands[i]; visual=False; source=None; p=None; reason=None;handoff=False;visual_kind=None
        if i and t-times[i-1]>cfg['max_gap_s']:
            attachment=None; memory=None; stable=[]
        if not contact:
            if attachment is not None:
                stable=[] if memory is None else [memory]
                pending=[]
            attachment=None
        elif attachment is None and hand is not None and memory is not None and last_visual is not None:
            if last_motion_support is not None and t-times[last_motion_support]<=cfg['max_memory_seconds']:
                r,h=hand; c,a=memory
                if np.linalg.norm(c-h)<=cfg['max_attachment_m']:
                    stable=[];pending=[]
                    episode+=1; attachment=dict(first=i, local_c=r.T@(c-h), local_a=r.T@a,
                                                anchor=last_visual, episode=episode)
        if not candidates and memory is not None and monocular[i]:
            prior=(hand[0]@attachment['local_c']+hand[1],hand[0]@attachment['local_a']) if attachment is not None and contact and hand is not None else visual_motion_prediction(output,times,i,memory)
            candidates=[q for q in monocular[i] if prior is not None and
                np.linalg.norm(point(q)[0]-prior[0])<=cfg['monocular_max_prior_gap_m'] and
                np.arccos(np.clip(point(q)[1]@prior[1],-1,1))<=cfg['monocular_max_axis_rad']]
            observations[i]=candidates
            if not candidates:reason='monocular_geometry_conflicts_with_motion_prior'
        candidate_kind='stereo' if stereo_counts[i] else 'monocular_fixed_shape'
        if contact and hand is None:
            # Marker occlusion is not object occlusion. Independent stereo
            # observations can track the object without any current hand pose.
            prediction=visual_motion_prediction(output,times,i,memory)
            p=pick_visual_motion(candidates,prediction,t-times[i-1] if i else .125)
            if p is not None:
                visual=True;last_visual=i;visual_kind=candidate_kind;source='stereo_tracking_hand_unavailable' if candidate_kind=='stereo' else 'monocular_shape_tracking_hand_unavailable'
            else:
                reason='neither_hand_nor_qualified_object_observation'
        elif attachment is not None and contact:
            # Direct, fresh hand measurements do not integrate pose drift.
            # Continuous pressure-supported holding has no arbitrary clip-
            # duration expiry; gaps and missing measurements remain explicit.
            if hand is not None:
                r,h=hand
                if i and hands[i-1] is None and last_visual is not None and t-times[last_visual]<=.3:
                    prediction=visual_motion_prediction(output,times,i,memory)
                    reacquired=pick_visual_motion(candidates,prediction,t-times[i-1])
                    if reacquired is None:reacquired=prediction
                    if reacquired is not None:
                        attachment['local_c']=r.T@(reacquired[0]-h)
                        attachment['local_a']=r.T@reacquired[1]
                        attachment['anchor']=last_visual
                        handoff=True
                p=(r@attachment['local_c']+h,r@attachment['local_a'])
                if candidates:
                    best=min(candidates,key=lambda q:q['emission_cost']+.25*np.linalg.norm(point(q)[0]-p[0])/cfg['contact_innovation_m'])
                    cp=point(best)
                    if np.linalg.norm(cp[0]-p[0])<=cfg['contact_innovation_m']:
                        # A single global attachment is updated, rather than
                        # restarting from a different partial fit every frame.
                        attachment['local_c']=.85*attachment['local_c']+.15*(r.T@(cp[0]-h))
                        attachment['local_a']=unit_mean([attachment['local_a']]*5+[r.T@cp[1]])
                        p=(r@attachment['local_c']+h,r@attachment['local_a']);visual=True;last_visual=i;visual_kind=candidate_kind
                    else:
                        reason='stereo_candidate_conflicts_with_episode_attachment' if candidate_kind=='stereo' else 'monocular_candidate_conflicts_with_episode_attachment'
                source='episode_hand_relative_prediction'
                if visual and candidate_kind=='monocular_fixed_shape':source='monocular_shape_episode_refinement'
            else:
                reason='attachment_hand_missing_or_stale'
        else:
            # Static memory is a model hypothesis supported by prior visual
            # agreement, not an inference that no pressure means no movement.
            if memory is None:
                if candidates:
                    p=point(candidates[0]);visual=True;source='stereo_identity_initialization';stable=[p];last_visual=i
                    visual_kind=candidate_kind
            elif candidates:
                nearby=[q for q in candidates if np.linalg.norm(point(q)[0]-memory[0])<=cfg['static_innovation_m']]
                if nearby:
                    best=min(nearby,key=lambda q:q['emission_cost']);cp=point(best)
                    stable=(stable+[cp])[-12:]
                    p=(np.median([q[0] for q in stable],axis=0),unit_mean([q[1] for q in stable]))
                    visual=True;last_visual=i;pending=[];visual_kind=candidate_kind;source='consistent_stereo_memory' if candidate_kind=='stereo' else 'consistent_monocular_shape_memory'
                else:
                    # Once the old pose is inconsistent, confirm a new
                    # observation path by image quality, not closeness to the
                    # already wrong metric pose (which biases depth/tilt).
                    cp=point(candidates[0])
                    pending.append((i,cp));pending=pending[-cfg['reacquire_frames']:]
                    coherent=(len(pending)==cfg['reacquire_frames'] and
                              all(b[0]==a[0]+1 and np.linalg.norm(b[1][0]-a[1][0])<.06 for a,b in zip(pending,pending[1:])))
                    if coherent:
                        stable=[x[1] for x in pending]
                        p=(np.median([q[0] for q in stable],axis=0),unit_mean([q[1] for q in stable]))
                        visual=True;last_visual=i;visual_kind=candidate_kind;source='confirmed_stereo_relocation' if candidate_kind=='stereo' else 'confirmed_monocular_shape_relocation';pending=[]
                    else:
                        reason='unconfirmed_identity_or_metric_pose_jump'
            if p is None and memory is not None and last_motion_support is not None and t-times[last_motion_support]<=cfg['max_memory_seconds']:
                p=memory;source='last_consistent_object_memory'
        if p is not None:
            # Store predicted motion too, so release keeps the current pose.
            memory=(p[0].copy(),p[1].copy())
            if visual or source=='episode_hand_relative_prediction':
                last_motion_support=i
        output.append(dict(pose=p, visual=visual, source=source, reason=reason,
                           last_visual=last_visual, episode=attachment['episode'] if attachment and contact else None,
                           episode_first=attachment['first'] if attachment and contact else None,
                           endpoint_correction=False, endpoint_index=None,
                           visual_handoff_anchor=handoff,
                           visual_observation_kind=visual_kind,
                           stereo_candidate_count=stereo_counts[i],
                           monocular_candidate_count=len(monocular[i])))
    # A later visible object anchors only a preceding pressure-supported
    # episode. There is no world-space interpolation before pickup or after
    # release, and an unsupported pose is never manufactured across hand gaps.
    episodes=sorted({r['episode'] for r in output if r['episode'] is not None})
    refinements=[];visual_refinements=[]
    for e in episodes:
        ids=[i for i,r in enumerate(output) if r['episode']==e and r['pose'] is not None and hands[i] is not None]
        if len(ids)<2:continue
        first,last=ids[0],ids[-1]
        # Re-estimate the attachment from several independent stereo frames.
        # A strict initialization gate must not lock in an inaccurate early
        # offset forever. Optimize/interpolate in the moving hand frame, not
        # by cutting a straight world-space path through an occluded grasp.
        local=[]
        for j in ids:
            if hands[j] is None:continue
            rr,hh=hands[j]
            for q in observations[j]:
                c,a=point(q);lc=rr.T@(c-hh)
                predicted=output[j]['pose']
                # A well-fitted neighboring cup is not the held target.
                # Offline refinement cannot bypass the online association
                # check by collecting every stereo candidate in an episode.
                associated=(predicted is not None and
                            np.linalg.norm(c-predicted[0])<=cfg['max_endpoint_correction_m'] and
                            np.arccos(np.clip(a@predicted[1],-1,1))<=cfg['max_endpoint_axis_rad'])
                if associated and np.linalg.norm(lc)<=cfg['max_attachment_m']:
                    local.append(dict(index=j,c=lc,a=rr.T@a,cost=q['emission_cost'],world_c=c,
                                      observation_kind=q.get('observation_kind','stereo')))
            if output[j]['visual_handoff_anchor']:
                c,a=output[j]['pose']
                local.append(dict(index=j,c=rr.T@(c-hh),a=rr.T@a,cost=.5,world_c=c,derived_handoff=True))
        if len({q['index'] for q in local if not q.get('derived_handoff')})>=3:
            selected=select_visual_attachment_path(local,times)
            if len(selected)>=3:
                rr,hh=hands[first];p0=output[first]['pose']
                anchors=[dict(index=first,c=rr.T@(p0[0]-hh),a=rr.T@p0[1])]
                for k,q in enumerate(selected):
                    if q['index']==first:
                        # A current visible pose is not discarded merely to
                        # preserve an inaccurate pre-grasp memory estimate.
                        anchors[0]=dict(index=first,c=q['c'],a=q['a'])
                        continue
                    neighbors=selected[max(0,k-1):min(len(selected),k+2)]
                    lc=.65*q['c']+.35*np.median([s['c'] for s in neighbors],axis=0)
                    la=unit_mean([q['a']]*2+[s['a'] for s in neighbors])
                    anchors.append(dict(index=q['index'],c=lc,a=la))
                at=np.array([times[q['index']] for q in anchors]);ac=np.array([q['c'] for q in anchors]);aa=np.array([q['a'] for q in anchors])
                used={q['index'] for q in selected if not q.get('derived_handoff')}
                kinds={q['index']:q.get('observation_kind','stereo') for q in selected if not q.get('derived_handoff')}
                mixed=any(kind=='monocular_fixed_shape' for kind in kinds.values())
                for j in ids:
                    rr,hh=hands[j]
                    lc=np.array([np.interp(times[j],at,ac[:,k]) for k in range(3)])
                    la=np.array([np.interp(times[j],at,aa[:,k]) for k in range(3)]);la/=max(np.linalg.norm(la),1e-8)
                    output[j].update(pose=(rr@lc+hh,rr@la),source='episode_geometric_relative_refinement' if mixed else 'episode_stereo_relative_refinement',
                                     visual=j in used,visual_observation_kind=kinds.get(j),
                                     reason=None if j in used else 'conditional_between_geometric_attachment_anchors' if mixed else 'conditional_between_stereo_attachment_anchors')
                visual_refinements.append(dict(first=first,last=last,
                                                stereo_anchor_indices=sorted(j for j,kind in kinds.items() if kind=='stereo'),
                                                monocular_anchor_indices=sorted(j for j,kind in kinds.items() if kind=='monocular_fixed_shape'),
                                                derived_handoff_indices=[q['index'] for q in selected if q.get('derived_handoff')],
                                                method='time_continuous_hand_local_anchor_path'))
        endpoint=None
        for j in range(last+1,n):
            if times[j]-times[last]>cfg['max_endpoint_delay_s']:break
            if contacts[j]['opposed']:break
            if observations[j] and output[j]['visual']:
                endpoint=j;break
        if endpoint is None or hands[last] is None:continue
        target=point(observations[endpoint][0]);r,h=hands[last];old=output[last]['pose']
        dc=r.T@(target[0]-old[0]);axis_target=r.T@target[1];axis_old=r.T@old[1]
        axis_angle=float(np.arccos(np.clip(axis_target@axis_old,-1,1)))
        if np.linalg.norm(dc)>cfg['max_endpoint_correction_m']:
            refinements.append(dict(first=first,last=last,endpoint=endpoint,status='inconsistent_endpoint_not_forced',delta_m=float(np.linalg.norm(dc))))
            continue
        correct_axis=axis_angle<=cfg['max_endpoint_axis_rad']
        for j in ids:
            if hands[j] is None:continue
            alpha=(times[j]-times[first])/max(times[last]-times[first],1e-6)
            alpha=alpha*alpha*(3.-2.*alpha);rr,hh=hands[j];c,a=output[j]['pose']
            local_axis=rr.T@a+(alpha*(axis_target-axis_old) if correct_axis else 0.);local_axis/=max(np.linalg.norm(local_axis),1e-8)
            output[j].update(pose=(c+rr@(alpha*dc),rr@local_axis),endpoint_correction=True,endpoint_index=endpoint,
                             endpoint_delta_m=float(np.linalg.norm(dc)))
        # Release memory is corrected only until independent vision resumes.
        for j in range(last+1,endpoint):
            if output[j]['source']=='last_consistent_object_memory':
                output[j]['pose']=tuple(x.copy() for x in output[last]['pose'])
                output[j]['endpoint_correction']=True;output[j]['endpoint_index']=endpoint
        refinements.append(dict(first=first,last=last,endpoint=endpoint,status='bounded_relative_endpoint_correction',
                                delta_m=float(np.linalg.norm(dc)),axis_corrected=correct_axis))
    output,boundaries=reconcile_memory_boundaries(output,cfg)
    output,continuity=enforce_continuity(times,output,cfg)
    return output,dict(algorithm='identity-gated-episode-attachment-v1',config=cfg,
                        endpoint_refinements=refinements,uses_future_observations=True,
                        visual_attachment_refinements=visual_refinements,continuity=continuity,
                        memory_boundary_reconciliation=boundaries,
                        observation_counts=dict(stereo_frames=sum(bool(x) for x in stereo_counts),
                            monocular_candidate_frames=sum(bool(x) for x in monocular),
                            monocular_updates=sum(r.get('visual_observation_kind')=='monocular_fixed_shape' and r['visual'] for r in output)),
                        monocular_semantics='fixed_known_shape_current_CAM0_identity_with_motion_prior_not_independent_depth',
                        contact_is_hypothesis=True,raw_hand_modified=False)


def reconcile_memory_boundaries(rows,cfg):
    """Carry revised release states forward, never restore stale online poses."""
    rows=copy.deepcopy(rows);conflicts=[]
    for i,row in enumerate(rows):
        if i and row['source']=='last_consistent_object_memory':
            previous=rows[i-1]['pose']
            row['pose']=None if previous is None else tuple(v.copy() for v in previous)
        if i and row['pose'] is not None and row['visual'] and rows[i-1]['source']=='last_consistent_object_memory':
            prior=rows[i-1]['pose']
            if prior is not None and np.linalg.norm(row['pose'][0]-prior[0])>cfg['max_endpoint_correction_m']:
                j=i-1
                while j>=0 and rows[j]['source']=='last_consistent_object_memory':
                    rows[j].update(pose=None,reason='stale_memory_conflicts_with_confirmed_visual_pose')
                    j-=1
                conflicts.append(dict(first=j+1,last=i-1,visual_index=i,
                                      status='unsupported_memory_withdrawn_no_invented_bridge'))
    return rows,conflicts


def enforce_continuity(times, rows, cfg):
    """Hard source-time motion checks; a reset cannot conceal a teleport.

    These are explicit development bounds, not measured dynamic limits. The
    hand-relative inference runs first; violations stay unknown rather than
    being published as clipped poses or stitched through a hidden reset.
    """
    rows=copy.deepcopy(rows); last=None; velocity=None; angular_velocity=None; rejected=[];group=0
    for i,row in enumerate(rows):
        p=row['pose']; row['continuity_group']=group
        if p is None:
            group+=1;velocity=None;angular_velocity=None;continue
        if last is not None:
            j=last;dt=float(times[i]-times[j]);previous=rows[j]['pose']
            v=(p[0]-previous[0])/dt
            w=float(np.arccos(np.clip(p[1]@previous[1],-1,1)))/dt
            reason=None
            if np.linalg.norm(v)>cfg['max_speed_m_s'] or w>cfg['max_angular_speed_rad_s']:
                reason='speed_or_axis_rate_exceeds_continuous_motion_bound'
            elif velocity is not None and (np.linalg.norm(v-velocity)/dt>cfg['max_acceleration_m_s2'] or
                    abs(w-angular_velocity)/dt>cfg['max_angular_acceleration_rad_s2']):
                reason='acceleration_exceeds_continuous_motion_bound'
            if reason:
                row.update(pose=None,visual=False,reason=reason,source='motion_rejected_unknown')
                rejected.append(dict(index=i,previous_valid_index=j,dt_s=dt,speed_m_s=float(np.linalg.norm(v)),axis_rate_rad_s=w,reason=reason))
                group+=1;velocity=None;angular_velocity=None;continue
            velocity=v;angular_velocity=w
        last=i
    return rows,dict(bounds=cfg,rejected=rejected,poses_clipped=False,unknown_intervals_not_stitched=True)


def associated_features(pose, features, model):
    """Partial contours can refine a known target, but cannot switch identity."""
    result=[]
    for f in features:
        if not model.projection_possible(*pose,f):
            continue
        polygon=model.polygon(*pose,f)
        region=np.zeros(f['mask'].shape,np.uint8)
        cv2.fillPoly(region,[np.rint(polygon).astype(np.int32)],1)
        region=cv2.dilate(region,np.ones((9,9),np.uint8))>0
        overlap=float(np.sum(f['mask'] & region))/max(1,int(f['mask'].sum()))
        if overlap>=.65:
            result.append(f)
    return result


def refine_visible_consistency(times, rows, features, model, check=None):
    """Bounded joint correction with gated partial images and smooth offsets.

    Normalize per-view residuals so adding contour samples does not silently
    overpower the motion model. Missing images contribute no visual residual.
    """
    from generic_cup_estimator import unit
    from visual_pose_multistart import semantic_image_residual as _image_residual
    check=check or (lambda:None); rows=copy.deepcopy(rows); reports=[]; i=0
    while i<len(rows):
        if rows[i]['pose'] is None:i+=1;continue
        ids=[i];i+=1
        while i<len(rows) and rows[i]['pose'] is not None and times[i]-times[i-1]<=.3:
            ids.append(i);i+=1
        n=len(ids)
        if n<2:continue
        centers=np.array([rows[j]['pose'][0] for j in ids]);axes=np.array([rows[j]['pose'][1] for j in ids])
        observed=[associated_features(rows[j]['pose'],features[j],model) for j in ids]
        if not any(observed):continue
        bases=[]
        for a in axes:
            u=unit(np.cross(a,[1.,0,0] if abs(a[0])<.8 else [0.,1,0]));bases.append((u,np.cross(a,u)))
        def unpack(q):
            q=q.reshape(n,5)
            return centers+q[:,:3],np.array([unit(a+x[3]*u+x[4]*v) for a,x,(u,v) in zip(axes,q,bases)])
        def terms(q):
            c,a=unpack(q);q=q.reshape(n,5);result=[]
            for k,j in enumerate(ids):
                for f in observed[k]:
                    r=_image_residual(model,c[k],a[k],f)
                    result.append((r/math.sqrt(max(1,len(r))),[k]))
                result.append((np.r_[q[k,:3]/.020*.35,q[k,3:]/.4*.25],[k]))
                if k:
                    # Regularize corrections, preserving measured hand motion.
                    dt=times[j]-times[ids[k-1]]
                    result.append((np.r_[(q[k,:3]-q[k-1,:3])/(.007+.01*dt),
                                         (q[k,3:]-q[k-1,3:])/.18]*.6,[k-1,k]))
            return result
        zero=np.zeros(n*5);initial=terms(zero);count=sum(len(r) for r,_ in initial)
        sparsity=lil_matrix((count,n*5),dtype=int);offset=0
        for r,dependencies in initial:
            for k in dependencies:sparsity[offset:offset+len(r),k*5:k*5+5]=1
            offset+=len(r)
        def residual(q):
            check();return np.concatenate([r for r,_ in terms(q)])
        bounds=np.tile([.025,.025,.025,.35,.35],n)
        fit=least_squares(residual,zero,jac_sparsity=sparsity.tocsr(),bounds=(-bounds,bounds),
                          loss='soft_l1',f_scale=1.,max_nfev=18)
        c,a=unpack(fit.x)
        for k,j in enumerate(ids):rows[j]['pose']=(c[k],a[k])
        reports.append(dict(first=ids[0],last=ids[-1],nfev=int(fit.nfev),
                            associated_eye_counts=[len(x) for x in observed],
                            objective_before=float(np.sum(np.sqrt(1+residual(zero)**2)-1)),
                            objective_after=float(np.sum(np.sqrt(1+residual(fit.x)**2)-1))))
    return rows,reports


def stabilize_static_blocks(times, rows, features, model, check=None):
    """Test one world pose against several actual, moving-camera observations.

    Static evidence is shared in the estimator, not enforced by smoothing
    rendered pixels. Contact absence alone cannot select this model. A block
    needs clustered metric poses, several visual anchors in both eyes, and a
    bounded image-fit loss relative to the moving alternative.
    """
    from generic_cup_estimator import _edge_distance, unit
    from visual_pose_multistart import semantic_image_residual as _image_residual
    rows=copy.deepcopy(rows);check=check or (lambda:None);reports=[];i=0
    allowed={'stereo_identity_initialization','consistent_stereo_memory','last_consistent_object_memory','confirmed_stereo_relocation'}
    def eligible(j):
        return rows[j]['pose'] is not None and rows[j].get('episode') is None and rows[j]['source'] in allowed
    while i<len(rows):
        if not eligible(i):i+=1;continue
        ids=[i];origin=rows[i]['pose'];i+=1
        while (i<len(rows) and eligible(i) and times[i]-times[i-1]<=.3 and
               rows[i]['source']!='confirmed_stereo_relocation' and
               np.linalg.norm(rows[i]['pose'][0]-origin[0])<=.020 and
               np.arccos(np.clip(rows[i]['pose'][1]@origin[1],-1,1))<=.30):
            ids.append(i);i+=1
        if len(ids)<4 or times[ids[-1]]-times[ids[0]]<.4:continue
        observed=[associated_features(rows[j]['pose'],features[j],model) for j in ids]
        supported=[k for k,(j,fs) in enumerate(zip(ids,observed)) if rows[j]['visual'] and {f['eye'] for f in fs}=={0,1}]
        anchors=len(supported)
        if anchors<3:continue
        # Do not extend a fitted static block beyond its last visual anchor
        # into a possible, but not yet pressure-confirmed, pickup.
        ids=ids[:supported[-1]+1];observed=observed[:supported[-1]+1]
        centers=np.array([rows[j]['pose'][0] for j in ids]);axes=np.array([rows[j]['pose'][1] for j in ids])
        c0=np.median(centers,axis=0);a0=unit_mean(axes)
        if np.max(np.linalg.norm(centers-c0,axis=1))>.012:continue
        u=unit(np.cross(a0,[1.,0,0] if abs(a0[0])<.8 else [0.,1,0]));v=np.cross(a0,u)
        def unpack(q):return c0+q[:3],unit(a0+q[3]*u+q[4]*v)
        def residual(q):
            check();c,a=unpack(q);r=[]
            for fs in observed:
                for f in fs:
                    value=_image_residual(model,c,a,f)
                    r.append(value/math.sqrt(max(1,len(value))))
            r.append(np.r_[q[:3]/.02,q[3:]/.35]*.1)
            return np.concatenate(r)
        fit=least_squares(residual,np.zeros(5),bounds=([-.02]*3+[-.35]*2,[.02]*3+[.35]*2),
                          loss='soft_l1',max_nfev=20)
        shared=unpack(fit.x);before=[];after=[]
        for j,fs in zip(ids,observed):
            for f in fs:
                if len(f['exposed'])<6:continue
                old=_edge_distance(f['exposed'],model.polygon(*rows[j]['pose'],f))
                new=_edge_distance(f['exposed'],model.polygon(*shared,f))
                before.append(float(np.sqrt(np.mean(old**2))));after.append(float(np.sqrt(np.mean(new**2))))
        accepted=(len(after)>=6 and np.median(after)<=min(8.,np.median(before)+1.5) and
                  np.percentile(after,90)<=np.percentile(before,90)+3.)
        reports.append(dict(first=ids[0],last=ids[-1],accepted=bool(accepted),stereo_anchor_count=int(anchors),
            image_edge_median_before=float(np.median(before)) if before else None,
            image_edge_median_after=float(np.median(after)) if after else None,
            center_spread_before_m=float(np.max(np.linalg.norm(centers-c0,axis=1))),
            uses_current_camera_per_frame=True,stationarity_is_hypothesis=True))
        if accepted:
            for j in ids:
                rows[j].update(pose=tuple(x.copy() for x in shared),source='stationary_multiview_batch_fit',
                               stationary_block=ids[0])
    return rows,reports


def bridge_short_observation_gaps(times, rows, contacts, features, model):
    """Offline conditional interpolation, never a new visual measurement.

    Only short gaps inside one fresh contact episode, bracketed by qualified
    visual poses, are considered. Camera failures and rejected motion are
    not filled. Current partial images can veto the interpolated hypothesis.
    """
    from sequence_contact_tracker import score_pose, DEFAULTS as SCORE_CONFIG
    rows=copy.deepcopy(rows);report=[];i=0
    while i<len(rows):
        if rows[i]['pose'] is not None:i+=1;continue
        first=i
        while i<len(rows) and rows[i]['pose'] is None:i+=1
        left=first-1;right=i
        if left<0 or right>=len(rows):continue
        a,b=rows[left],rows[right];dt=times[right]-times[left]
        if dt>.75 or a.get('episode') is None or a.get('episode')!=b.get('episode'):continue
        if not all(q.get('known') and q.get('opposed') for q in contacts[left:right+1]):continue
        if not all(r.get('reason')=='neither_hand_nor_qualified_object_observation' for r in rows[first:right]):continue
        if not all(r.get('visual') and r.get('stereo_candidate_count',0)>0 for r in (a,b)):continue
        c0,u=a['pose'];c1,v=b['pose'];angle=float(np.arccos(np.clip(u@v,-1,1)))
        if np.linalg.norm(c1-c0)/dt>.6 or angle/dt>4. or angle>2.:continue
        candidates=[];valid=True
        for j in range(first,right):
            alpha=(times[j]-times[left])/dt;c=(1-alpha)*c0+alpha*c1
            axis=((np.sin((1-alpha)*angle)*u+np.sin(alpha*angle)*v)/np.sin(angle) if angle>1e-6 else u.copy())
            score=score_pose(model,dict(center_reference_m=c,axis_reference=axis),features[j],SCORE_CONFIG)
            if score is None or score['rejection']=='current_image_conflict':valid=False;break
            candidates.append((j,c,axis))
        if not valid:continue
        for j,c,axis in candidates:
            rows[j].update(pose=(c,axis),visual=False,source='bounded_offline_contact_gap',
                           reason='conditional_interpolation_not_new_measurement',episode=a['episode'],
                           interpolation_bracket=[left,right])
        report.append(dict(first=first,last=right-1,left=left,right=right,duration_s=float(dt),
                           contact_is_hypothesis=True,new_visual_observations=0))
    return rows,report


def apply_to_path(rows, frames, pools, features, model, contacts, hands, check=None):
    times=np.array([r['time_s'] for r in rows],float)
    result,report=episode_filter(times,pools,features,model,contacts,hands,check=check)
    result,visual_report=refine_visible_consistency(times,result,features,model,check)
    result,static_report=stabilize_static_blocks(times,result,features,model,check)
    result,gap_report=bridge_short_observation_gaps(times,result,contacts,features,model)
    result,final_continuity=enforce_continuity(times,result,DEFAULTS)
    report['partial_visual_refinement']=visual_report
    report['static_world_pose_tests']=static_report
    report['bounded_offline_gap_predictions']=gap_report
    report['final_continuity']=final_continuity
    output=[]
    for i,(old,new) in enumerate(zip(frames,result)):
        row=copy.deepcopy(old); p=new['pose']; camera=rows[i]['camera']
        valid=p is not None and bool(camera.get('valid'))
        if valid:
            valid=all(model.projection_possible(*p,dict(eye=eye,R=np.asarray(camera['R_cam_from_reference']),
                         t=np.asarray(camera['t_cam_from_reference_m']))) for eye in (0,1))
        row.update(valid=valid,center_reference_m=p[0].tolist() if valid else None,
            axis_reference=p[1].tolist() if valid else None,
            mode='offline_static_monocular_fixed_shape' if valid and new.get('stationary_block') is not None and new.get('visual_observation_kind')=='monocular_fixed_shape' else 'offline_static_multiview' if valid and new.get('stationary_block') is not None else 'offline_identity_gated_monocular' if valid and new['visual'] and new.get('visual_observation_kind')=='monocular_fixed_shape' else 'offline_identity_gated_stereo' if valid and new['visual'] else 'offline_anchored_contact_prediction' if valid else 'unknown',
            contact_mode_hypothesis='grasp_attachment_hypothesis' if valid and new['episode'] is not None else 'object_memory_hypothesis' if valid else 'unknown',
            candidate_source=new['source'],visual_update_accepted=new['visual'],
            visual_rejection_reason=new['reason'],conditional_prediction=valid and not new['visual'],
            attachment_episode=new['episode'],attachment_anchor_index=new['last_visual'],
            endpoint_correction=new['endpoint_correction'],endpoint_index=new['endpoint_index'],
            continuity_group=new['continuity_group'],
            stereo_identity_candidate_count=new['stereo_candidate_count'],
            monocular_identity_candidate_count=new.get('monocular_candidate_count',0),
            visual_observation_kind=new.get('visual_observation_kind'),
            metric_depth_observed=False if new.get('visual_observation_kind')=='monocular_fixed_shape' else None,
            fusion_decision='identity_gated_episode_path',prior_sequence_mode=old.get('contact_mode_hypothesis'),
            uncertainty_semantics='fixed_shape_single_eye_pose_hypothesis_not_measured_depth_or_calibrated_uncertainty' if new.get('visual_observation_kind')=='monocular_fixed_shape' else 'bounded_conditional_memory_not_measured_pose_or_probability')
        output.append(row)
    return output,report
