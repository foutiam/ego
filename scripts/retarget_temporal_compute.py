"""Offline visible-rim observations and causal object-state propagation with explicit assumptions."""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

from collections import Counter
import copy
import json

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull

from retarget_timeline_compute import ROOT, OUT, SESSION, read, save, stereo_geometry
from cup_occlusion_corrected_review import closest, project, axis_from_parameters
from depth_vla.cup_reconstruction import detect_rim, fit_stereo_circle, basis_from_normal, frustum_points

REVIEW=_data_root.data_workspace()/'outputs/retarget-temporal-review-20261017'
CAMERA=_data_root.data_workspace()/'outputs/human-executable-retarget-20261016/20261012-013914-8e4a7f-geometry.json'


def camera_pose(row):
    camera=row['camera'];return np.array(camera['R_cam_from_reference']),np.array(camera['t_cam_from_reference_m'])


def geometry(center,axis,stereo):
    rotation=basis_from_normal(axis);local=frustum_points(.04,.0275,.098,48)
    angle=np.arange(80)*2*np.pi/80;base=np.c_[.0275*np.cos(angle),.0275*np.sin(angle),np.full(80,-.049)]
    rim=np.c_[.04*np.cos(angle),.04*np.sin(angle),np.full(80,.049)]
    views=[]
    for view in (0,1):
        pp=project(local@rotation.T+center,stereo,view)
        views.append({'hull_px':pp[ConvexHull(pp).vertices].tolist(),'base_px':project(base@rotation.T+center,stereo,view).tolist(),
                      'rim_px':project(rim@rotation.T+center,stereo,view).tolist()})
    return views


def fit_rim_pair(images,seeds,stereo,expected_axes,existing_observations=None):
    observations=existing_observations or [detect_rim(im,seed,search_radius=17,expected_axes=expected_axes) for im,seed in zip(images,seeds)]
    if any(x is None for x in observations):return None,{'reason':'closed_visible_rim_not_detected','seeds_px':seeds}
    try:free=fit_stereo_circle([o['ellipse'] for o in observations],stereo,visible_body_direction_px=[0,1])
    except ValueError as exc:return None,{'reason':str(exc),'seeds_px':seeds}
    if not (.070<free['diameter_m']<.090 and free['rms_conic_residual_px']<2.5):
        return None,{'reason':'free_circle_size_or_residual_screen','free_circle':free,'seeds_px':seeds}
    theta=np.arange(80)*2*np.pi/80;local=np.c_[.04*np.cos(theta),.04*np.sin(theta),np.zeros(80)]
    angles=np.arange(48)*2*np.pi/48;directions=np.c_[np.cos(angles),np.sin(angles)]
    def ellipse_support(ellipse):
        c,axes,a=ellipse;a=np.radians(a);r=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
        return directions@c+np.linalg.norm((directions@r)*(np.array(axes)/2),axis=1)
    targets=[ellipse_support(o['ellipse']) for o in observations]
    axis=np.array(free['normal_toward_visible_interior']);start=np.r_[free['centre_cam0_m'],np.arccos(axis[2]),np.arctan2(axis[1],axis[0])]
    def residual(q):
        points=local@basis_from_normal(axis_from_parameters(q)).T+q[:3]
        return np.concatenate([np.max(project(points,stereo,v)@directions.T,axis=0)-targets[v] for v in (0,1)])
    solved=least_squares(residual,start,bounds=([-1,-1,.15,.001,-np.pi],[1,1,1.5,np.pi-.001,np.pi]),loss='soft_l1',max_nfev=100)
    q=solved.x;axis=axis_from_parameters(q);center=q[:3]-axis*.049;projection=geometry(center,axis,stereo)
    errors=[]
    for v,obs in enumerate(observations):
        points=np.array(obs['contour_px'],float);ring=np.array(projection[v]['rim_px'])
        errors.extend(np.linalg.norm(points-closest(points,ring),axis=1).tolist())
    rms=float(np.sqrt(np.mean(np.array(errors)**2)));p95=float(np.percentile(errors,95))
    if rms>2.0 or p95>4:return None,{'reason':'visible_rim_edge_check_failed','rms_px':rms,'p95_px':p95}
    return {'centre_cam0_m':center.tolist(),'axis_cam0':axis.tolist(),'parameters':np.r_[center,q[3:]].tolist(),
            'visible_edge_rms_px':rms,'visible_edge_max_px':float(max(errors)),'model_projection':projection,
            'observations':[{'side':o['contour_px'][::3],'base':[]} for o in observations],
            'fit_screen_pass':True,'pose_status':'OBSERVED_VISIBLE_RIM_WITH_KNOWN_SIZE_NOT_VALIDATED',
            'observation_kind':'stereo_visible_rim','free_circle_diameter_m':free['diameter_m'],
            'known_size_prior_m':.080,'hidden_rim_observation_used':False,'yaw_observable':False,'global_pose_validated':False,
            'seeds_px':seeds}, {'reason':'passed','rms_px':rms,'p95_px':p95}


def fit_observed_rim(images,seeds,stereo,expected_axes,existing_observations=None):
    if existing_observations:return fit_rim_pair(images,seeds,stereo,expected_axes,existing_observations)
    options=[]
    for image,seed in zip(images,seeds):
        simple=detect_rim(image,seed,search_radius=17)
        constrained=detect_rim(image,seed,search_radius=17,expected_axes=expected_axes)
        options.append([o for o in (simple,constrained) if o is not None])
    fits=[];rejected=[]
    for a in options[0]:
        for b in options[1]:
            cup,diagnostic=fit_rim_pair(images,seeds,stereo,expected_axes,[a,b])
            if cup:fits.append((cup,diagnostic))
            else:rejected.append(diagnostic)
    if not fits:return None,{'reason':'no_stereo_rim_candidate_passed','attempts':rejected,'seeds_px':seeds}
    cup,diagnostic=min(fits,key=lambda x:x[0]['visible_edge_rms_px'])
    diagnostic['stereo_candidate_pairs_passed']=len(fits)
    return cup,diagnostic


def tactile_features(prepared,frames):
    raw=prepared['raw_glove'];times=np.array([r['t_s'] for r in raw]);values=np.array([r['pressure_grid'] for r in raw],float)
    baseline=np.median(values[(times>=.2)&(times<1.6)],axis=0)
    activity=np.mean(np.maximum(values-baseline,0),axis=(1,2))
    initial=activity[(times>=.2)&(times<1.6)];median=np.median(initial);mad=np.median(np.abs(initial-median))
    threshold=float(max(.45,median+8*max(mad,.01)));features=[]
    for frame in frames:
        chosen=activity[(times<=frame['t_s'])&(times>=frame['t_s']-.12)]
        score=float(np.median(chosen)) if len(chosen) else None
        features.append({'activity_above_baseline_raw_counts':score,'active':score is not None and score>threshold,
                         'threshold_raw_counts':threshold,'object_specific_contact_verified':False,'force_unit_available':False})
    return features,{'baseline_interval_s':[.2,1.6],'threshold_raw_counts':threshold,'method':'offline baseline, median positive byte deviation in preceding120ms only',
                     'contact_is_only_a_hypothesis':True}


def choose_carriers(frames,cameras):
    output=[];previous=None;rig=None;rig_checks=[]
    for frame in frames:
        m={x['id']:x for x in frame['markers']}
        if set(m)=={1,2} and all(x['pose_qualified'] for x in m.values()):
            r1,r2=[np.array(m[k]['rotation_cam_from_marker']) for k in (1,2)]
            p1,p2=[np.array(m[k]['translation_cam_m']) for k in (1,2)]
            rig={'rotation':r1.T@r2,'translation':r1.T@(p2-p1),'source_t_s':frame['t_s']};break
    if rig:
        for frame in frames:
            m={x['id']:x for x in frame['markers']}
            if set(m)!={1,2} or frame['t_s']==rig['source_t_s']:continue
            r1,r2=[np.array(m[k]['rotation_cam_from_marker']) for k in (1,2)]
            p1,p2=[np.array(m[k]['translation_cam_m']) for k in (1,2)]
            rig_checks.append({'t_s':frame['t_s'],'relative_position_difference_mm':float(np.linalg.norm(r1@rig['translation']+p1-p2)*1000),
                 'relative_rotation_difference_deg':float(np.degrees(np.arccos(np.clip((np.trace((r1@rig['rotation']).T@r2)-1)/2,-1,1))))})
    save(REVIEW/'marker-rig-internal-check.json',{'offline_same_recording_estimate':True,'reference_time_s':rig['source_t_s'] if rig else None,
         'heldout_same_clip_checks':rig_checks,'does_not_calibrate_wrist':True,'accuracy_validated':False})
    for frame,cam in zip(frames,cameras):
        rc,tc=camera_pose(cam);marker=next((m for m in frame['markers'] if m['id']==2),None)
        via_rig=False
        if marker is None and rig:
            first=next((m for m in frame['markers'] if m['id']==1 and m['pose_qualified']),None)
            if first:
                r1=np.array(first['rotation_cam_from_marker']);p1=np.array(first['translation_cam_m'])
                marker=dict(first,rotation_cam_from_marker=(r1@rig['rotation']).tolist(),translation_cam_m=(r1@rig['translation']+p1).tolist(),alternative_solutions=[])
                via_rig=True
        if marker is None:output.append(None);continue
        options=[marker]+marker.get('alternative_solutions',[]);candidates=[]
        for index,m in enumerate(options):
            if m['corner_rms_px']>marker['corner_rms_px']+.5:continue
            r=rc.T@np.array(m['rotation_cam_from_marker']);t=rc.T@(np.array(m['translation_cam_m'])-tc)
            score=m['corner_rms_px']
            if previous:
                score+=20*np.linalg.norm(t-previous['t_ref'])+np.arccos(np.clip((np.trace(previous['r_ref'].T@r)-1)/2,-1,1))
            candidates.append((score,{'r_ref':r,'t_ref':t,'branch':index,'stereo':len(marker['views'])==2,
                                     'identity_verified':False,'marker_id':2,'t_s':frame['t_s'],'via_offline_rig':via_rig}))
        if not candidates:output.append(None);continue
        selected=min(candidates,key=lambda x:x[0])[1]
        if previous and frame['t_s']-previous['t_s']<.7 and np.linalg.norm(selected['t_ref']-previous['t_ref'])>.18:
            output.append(None);continue
        previous=selected;output.append(selected)
    return output


def estimate(frames,cameras,features,carriers,with_touch=True,masked=()):
    state=None;track=[];last_visual=None;last_visual_p=None;previous_observation=None;anchor=None
    for index,(frame,cam,touch,carrier) in enumerate(zip(frames,cameras,features,carriers)):
        t=frame['t_s'];rc,tc=camera_pose(cam);cup=frame['cup_fit'];observed=cup is not None and cup['fit_screen_pass'] and index not in masked
        dt=t-track[-1]['t_s'] if track else 0.;used_carrier=False;reason=''
        if observed:
            p=rc.T@(np.array(cup['centre_cam0_m'])-tc);n=rc.T@np.array(cup['axis_cam0'])
            velocity=np.zeros(3);static=False
            if previous_observation:
                gap=t-previous_observation['t'];velocity=(p-previous_observation['p'])/max(gap,.001)
                static=gap<.65 and np.linalg.norm(velocity)<.025
            state={'p':p,'n':n,'v':np.clip(velocity,-.6,.6),'static':static,'uncertainty':.008,'mode':'visual_observation'}
            previous_observation={'p':p.copy(),'t':t};last_visual=t;last_visual_p=p.copy()
            if with_touch and touch['active'] and carrier and np.linalg.norm(p-carrier['t_ref'])<.25:
                anchor={'p':carrier['r_ref'].T@(p-carrier['t_ref']),'n':carrier['r_ref'].T@n,'t':t,
                        'source_index':index,'stereo':carrier['stereo']}
            elif not touch['active']:anchor=None
            reason='current visible-rim/body observation; known-size model, not ground truth'
        elif state is not None:
            state=copy.deepcopy(state)
            if (with_touch and state['static'] and touch['active'] and carrier and
                    t-last_visual<1.25 and np.linalg.norm(state['p']-carrier['t_ref'])<.2):
                anchor={'p':carrier['r_ref'].T@(state['p']-carrier['t_ref']),
                        'n':carrier['r_ref'].T@state['n'],'t':t,'source_index':None,
                        'stereo':carrier['stereo'],'attachment_is_hypothesis':True}
                state['static']=False
            if state['static']:
                state['v']=np.zeros(3)
                if touch['active']:
                    state['static']=False;state['mode']='uncertain_motion_prediction';state['uncertainty']=max(.06,state['uncertainty'])+dt*.05
                    reason='tactile change invalidates confident static hold; missing global carrier prevents observing pickup motion'
                else:
                    state['mode']='static_world_prior';state['uncertainty']+=dt*.003
                    reason='last consecutive visual poses stationary in reference; no observation of current immobility'
            elif with_touch and touch['active'] and carrier and anchor and t-anchor['t']<=1.6:
                p=carrier['r_ref']@anchor['p']+carrier['t_ref'];state['v']=(p-state['p'])/max(dt,.001);state['p']=p
                state['n']=carrier['r_ref']@anchor['n'];state['mode']='tactile_marker_no_slip_prior';used_carrier=True
                state['uncertainty']=.014+.012*(t-anchor['t'])+(0 if carrier['stereo'] else .015)
                if carrier.get('via_offline_rig'):state['uncertainty']+=.025
                if anchor.get('attachment_is_hypothesis'):state['uncertainty']+=.025
                reason='raw tactile change + current marker2 pose + prior visual anchor + assumed rigid/no-slip grasp'
            else:
                state['p']+=state['v']*dt;state['v']*=np.exp(-dt/.25);state['mode']='uncertain_motion_prediction'
                state['uncertainty']+=dt*(.025+.1*min(1.,np.linalg.norm(state['v'])))
                reason='object not observed; tactile alone cannot recover absolute position or verify no slip'
        if state is None:
            track.append({'t_s':t,'available':False,'mode':'uninitialized','reason':'no preceding cup observation'});continue
        pcam=rc@state['p']+tc;ncam=rc@state['n'];uncertainty=float(state['uncertainty'])
        entry={'t_s':t,'available':True,'mode':state['mode'],'centre_reference_m':state['p'].tolist(),'axis_reference':state['n'].tolist(),
               'centre_cam0_m':pcam.tolist(),'axis_cam0':ncam.tolist(),'uncertainty_radius_m':uncertainty,
               'uncertainty_is_heuristic_not_calibrated_confidence':True,'visual_observation_used':observed,
               'last_visual_t_s':last_visual,'visual_age_s':t-last_visual,'tactile':touch,'carrier_used':used_carrier,
               'carrier_marker_id':2 if used_carrier else None,'carrier_branch':carrier['branch'] if used_carrier else None,
               'carrier_uses_offline_marker_rig':used_carrier and carrier.get('via_offline_rig',False),
               'carrier_hand_identity_validated':False,'no_slip_assumption':used_carrier,'reason':reason,
               'attachment_was_visually_observed':used_carrier and anchor.get('source_index') is not None,
               'global_pose_validated':False,'eligible_for_training':False,'physical_execution':False,
               'usable_for_mapping':False}
        track.append(entry)
    return track


def refine_static_windows(frames,cameras,stereo):
    """Fit shared reference poses in source-reviewed static windows; hold out actual frames."""
    results=[];theta=np.arange(64)*2*np.pi/64;local=np.c_[.04*np.cos(theta),.04*np.sin(theta),np.zeros(64)]
    for indices in [list(range(0,9)),list(range(38,45)),list(range(119,132))]:
        observed=[i for i in indices if frames[i]['cup_fit'] and frames[i]['cup_fit']['fit_screen_pass'] and frames[i]['cup_fit'].get('observation_kind')=='stereo_visible_rim']
        if len(observed)<3:continue
        held=observed[2::3];train=[i for i in observed if i not in held]
        poses=[]
        for i in train:
            rc,tc=camera_pose(cameras[i]);c=frames[i]['cup_fit'];poses.append((rc.T@(np.array(c['centre_cam0_m'])-tc)+rc.T@np.array(c['axis_cam0'])*.049,rc.T@np.array(c['axis_cam0'])))
        center=np.median([p[0] for p in poses],axis=0);axis=np.mean([p[1] for p in poses],axis=0);axis/=np.linalg.norm(axis)
        start=np.r_[center,np.arccos(axis[2]),np.arctan2(axis[1],axis[0])]
        def residual(q,chosen):
            n=axis_from_parameters(q);rim_ref=local@basis_from_normal(n).T+q[:3];values=[]
            for i in chosen:
                rc,tc=camera_pose(cameras[i]);points=rim_ref@rc.T+tc
                for v in (0,1):
                    obs=np.array(frames[i]['cup_fit']['observations'][v]['side'],float)[::3]
                    curve=project(points,stereo,v);values.extend((obs-closest(obs,curve)).ravel())
            return np.array(values)
        fit=least_squares(lambda q:residual(q,train),start,bounds=([-1,-1,.1,.001,-np.pi],[1,1,1.5,np.pi-.001,np.pi]),loss='soft_l1',f_scale=1,max_nfev=100,diff_step=2e-4)
        train_rms=float(np.sqrt(np.mean(np.sum(residual(fit.x,train).reshape(-1,2)**2,axis=1))))
        hold_rms=float(np.sqrt(np.mean(np.sum(residual(fit.x,held).reshape(-1,2)**2,axis=1)))) if held else None
        accepted=train_rms<2.5 and (hold_rms is None or hold_rms<3.0)
        results.append({'source_reviewed_static_window_indices':[min(indices),max(indices)],'training_indices':train,'heldout_indices':held,
                        'training_edge_rms_px':train_rms,'heldout_edge_rms_px':hold_rms,'adopted':accepted,
                        'shared_pose_uses_offline_window':True,'independent_metric_ground_truth':False})
        if not accepted:continue
        nref=axis_from_parameters(fit.x);cref=fit.x[:3]-nref*.049
        for i in observed:
            rc,tc=camera_pose(cameras[i]);cup=frames[i]['cup_fit'];frames[i]['cup_fit_before_static_window']=copy.deepcopy(cup)
            p=rc@cref+tc;n=rc@nref;error=np.linalg.norm(residual(fit.x,[i]).reshape(-1,2),axis=1)
            cup.update(centre_cam0_m=p.tolist(),axis_cam0=n.tolist(),parameters=np.r_[p,np.arccos(n[2]),np.arctan2(n[1],n[0])].tolist(),
                       model_projection=geometry(p,n,stereo),visible_edge_rms_px=float(np.sqrt(np.mean(error**2))),
                       visible_edge_max_px=float(error.max()),static_window_reference_center_m=cref.tolist(),
                       pose_status='OFFLINE_STATIC_WINDOW_FIT_WITH_CURRENT_VISIBLE_RIM_SUPPORT',uses_offline_window=True,
                       static_window_heldout_edge_rms_px=hold_rms)
    save(REVIEW/'static-window-heldout-check.json',{'windows':results,'static_windows_from_source_image_review':True})


def main():
    baseline=read(REVIEW/'before/computed.json');data=copy.deepcopy(baseline);prepared=read(OUT/'prepared.json')
    cameras=read(CAMERA)['frames'];frames=data['frames'];stereo=stereo_geometry()
    assert all(abs(a['t_s']-b['t_s'])<1e-6 for a,b in zip(frames,cameras))
    spatial=[]
    for row in prepared['skeleton']:
        p=np.array(row['positions_local']);singular=np.linalg.svd(p-p.mean(0),compute_uv=False)
        spatial.append({'extent_mm':(np.ptp(p,axis=0)*1000).tolist(),'singular_values_mm':(singular*1000).tolist(),
                        'best_plane_rms_mm':float(singular[-1]/np.sqrt(len(p))*1000)})
    save(REVIEW/'hand-spatial-audit.json',{'record_count':len(spatial),'rank3_above_1mm':sum(r['singular_values_mm'][-1]>1 for r in spatial),
         'minimum_plane_rms_mm':min(r['best_plane_rms_mm'] for r in spatial),'source_positions_changed':False,'records':spatial})
    # These intervals were reviewed in source images; hidden mouth intervals are excluded.
    segments=[(range(0,10),0,[451,291],[50,30]),(range(38,45),38,[285,420],[65,43]),(range(131,118,-1),131,[359,398],[51,30])]
    rim_results=[];direct_rim=0
    for indices,anchor_index,anchor_seed,expected_axes in segments:
        static_rim_ref=None
        for index in indices:
            frame=frames[index];rc,tc=camera_pose(cameras[index]);images=[cv2.imread(str(SESSION/'derived'/frame['source_frame'][k])) for k in ('image','image1')]
            if static_rim_ref is None:
                seed0=anchor_seed;seed1=(np.array(seed0)+[36,34]).tolist()
            else:
                pc=rc@static_rim_ref+tc;seed0=project(pc[None],stereo,0)[0].tolist();seed1=project(pc[None],stereo,1)[0].tolist()
            reuse=read(_data_root.data_workspace()/'outputs/cup-stereo-retarget-20261016/blind-v4/blind-rim-estimate.json')['observations'] if index==0 else None
            cup,diagnostic=fit_observed_rim(images,[seed0,seed1],stereo,expected_axes,reuse);rim_results.append(dict(index=index,t_s=frame['t_s'],**diagnostic))
            if cup is None:continue
            if static_rim_ref is None:static_rim_ref=rc.T@(np.array(cup['centre_cam0_m'])+np.array(cup['axis_cam0'])*.049-tc)
            frame['cup_fit_previous']=frame['cup_fit'];frame['cup_fit']=cup;frame['cup_fit_gap_reason']=None;direct_rim+=1
    refine_static_windows(frames,cameras,stereo)
    features,tactile_info=tactile_features(prepared,frames);carriers=choose_carriers(frames,cameras)
    track=estimate(frames,cameras,features,carriers)
    for f,state in zip(frames,track):
        if state['available']:
            state['model_projection']=geometry(np.array(state['centre_cam0_m']),np.array(state['axis_cam0']),stereo)
        f['object_state']=state
    available=[i for i,f in enumerate(frames) if f['cup_fit'] and f['cup_fit']['fit_screen_pass']]
    # Shared static-window fits cannot be independent XYZ targets: their positions
    # were deliberately tied. Their actual held-out pixels are tested separately.
    masked=[i for i in available if not frames[i]['cup_fit'].get('uses_offline_window')]
    validation=[]
    for i in masked:
        touch_predictions=estimate(frames,cameras,features,carriers,True,[i])
        motion_predictions=estimate(frames,cameras,features,carriers,False,[i])
        target=np.array(track[i]['centre_reference_m']);a,b=touch_predictions[i],motion_predictions[i]
        validation.append({'index':i,'t_s':frames[i]['t_s'],'touch_prediction_mode':a['mode'],
           'touch_disagreement_mm':float(np.linalg.norm(np.array(a['centre_reference_m'])-target)*1000) if a['available'] else None,
           'motion_disagreement_mm':float(np.linalg.norm(np.array(b['centre_reference_m'])-target)*1000) if b['available'] else None,
           'target_is_model_fit_not_independent_ground_truth':True})
    modes=Counter(s['mode'] for s in track)
    summary={'direct_visual_observation_frames':len(available),'new_visible_rim_observations':direct_rim,
             'state_estimate_frames':sum(s['available'] for s in track),'modes':dict(modes),
             'qualified_global_hand_frames':0,'qualified_object_truth_frames':0,'new_physics_steps':0,'new_training_updates':0,
             'heldout_visual_frames':len(masked),'tactile_superiority_demonstrated':False}
    data['temporal_review']={'summary':summary,'tactile_features':tactile_info,
        'hand_spatial_example_5_547s':spatial[132],'hand_rank3_records':sum(r['singular_values_mm'][-1]>1 for r in spatial),
        'reference_frame':'first CAM0 optical frame from static-background visual camera estimates; not gravity-calibrated world',
        'static_is_a_model_not_an_observation':True,'prediction_requires_prior_anchor':True,
        'missing_object_and_missing_hand_global_pose_cannot_be_fixed_by_touch_alone':True}
    data['summary']['cup_fit_candidates']=sum(f['cup_fit'] is not None for f in frames)
    data['summary']['cup_fit_screen_pass']=len(available)
    save(REVIEW/'rim-observation-checks.json',{'results':rim_results,'visibility_and_seed_source':'assistant source-image inspection; not operator truth'})
    save(REVIEW/'masked-observation-validation.json',{'cases':validation,'target_is_model_fit_not_ground_truth':True,'no_utility_claim':True,
        'static_shared_model_xyz_excluded_as_tautological':True,'static_windows_checked_on_heldout_raw_pixels_separately':True})
    save(REVIEW/'object-state-track.json',{'summary':summary,'frames':track})
    save(REVIEW/'temporal-summary.json',summary);save(OUT/'computed.json',data)
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
