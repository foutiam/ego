"""Existing-data-only, causal-order candidate perception for registered clips.

No manual normal-8 visibility labels are transferred. Silhouette identity is a
geometric candidate from existing masks, never a verified semantic label.
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
from pathlib import Path
import json
import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation

PROJECT=Path(__file__).resolve().parents[4]
ROOT=PROJECT/'outputs/toporetarget-human-pilot-20261026'
SESSION=_data_root.data_workspace()/'data/ego/raw/sessions/legacy-pilot'
FINGERS=['thumb','index','middle','ring','pinky']

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def unit(x):
    x=np.asarray(x,float)
    return x/max(np.linalg.norm(x),1e-12)

def tactile_and_tags(clip,rows,progress,check,markers_override=None,*,session=SESSION):
    from visuotactile.protocol import decode_pressure
    from contact_state import estimate_contact_states
    raw=np.load(_data_root.data_workspace()/'outputs/whitecup-contact-alignment-20261022/raw-emf/sensors.npz',allow_pickle=False)
    cal=read(session/'calibration.json')
    layout=read(PROJECT/'configs/glove-tactile-layout-v1.json')['regions']
    touch=[r for r in layout if r['role']=='touch' and not r.get('excluded_from_contact',False)]
    assert len(touch)==15
    region_indices=[np.array([r*20+c for r in item['rows'] for c in item['cols']])for item in touch]
    times=np.array([r['time_s'] for r in rows])
    indices=np.flatnonzero((raw['receipt_s']>=times[0]-.3)&(raw['receipt_s']<=times[-1]))
    if not len(indices):raise ValueError('No raw pressure packets in selected source window')
    stamp=raw['receipt_s'][indices]
    base=np.asarray(cal['touch_pressure_baseline']['grid'],float).ravel()
    deltas=[]
    with (session/'glove.bin').open('rb') as stream:
        for j,idx in enumerate(indices):
            check();stream.seek(int(raw['byte_end'][idx])-548);packet=stream.read(548)
            if len(packet)!=548 or packet[:2]!=b'\xa5\x5a' or int.from_bytes(packet[-2:],'little')!=(sum(packet[:-2])&65535):
                raise ValueError('Raw packet checksum invalid at '+str(int(idx)))
            flat=decode_pressure(packet).astype(float).ravel()
            deltas.append([float(np.maximum(flat[ii]-base[ii],0).max())for ii in region_indices])
    deltas=np.asarray(deltas)
    last=np.r_[np.flatnonzero(np.diff(stamp)!=0),len(stamp)-1]
    ut=stamp[last]; reg=deltas[last]
    filtered=np.array([np.median(reg[(ut>=t-.08)&(ut<=t)],axis=0)for t in ut])
    finger=np.column_stack([filtered[:,[i for i,r in enumerate(touch) if r['anatomy']==f]].max(axis=1)for f in FINGERS])
    on=np.full(5,8.);off=np.full(5,4.)
    active=False;pending=None;gate=[]
    for i,t in enumerate(ut):
        predicate=(finger[i,0]<=off[0] or np.all(finger[i,1:]<=off[1:])) if active else (finger[i,0]>=on[0] and np.any(finger[i,1:]>=on[1:]))
        if predicate:
            if pending is None:pending=t
            if t-pending>=.1:active=not active;pending=None
        else:pending=None
        gate.append(active)
    fi=np.searchsorted(ut,times,side='right')-1
    ri=np.searchsorted(stamp,times,side='right')-1
    if np.any(fi<0) or np.any(ri<0):raise ValueError('No causal raw sensor observation for first frame')
    markers=markers_override if markers_override is not None else read(_data_root.data_workspace()/'outputs/retarget-whitecup-human-grounded-20261022/source/marker-motion.json')['rows']
    lookup={(r['camera'],int(r['device_ns'])):r for r in markers if r['parent']==clip}
    R=np.full((len(rows),3,3),np.nan);t=np.full((len(rows),3),np.nan)
    rms=np.full(len(rows),np.nan);valid=np.zeros(len(rows),bool)
    camR=np.array([r['camera']['R_cam_from_reference']for r in rows])
    camt=np.array([r['camera']['t_cam_from_reference_m']for r in rows])
    for i,row in enumerate(rows):
        tag=lookup.get((0,int(Path(row['source_paths'][0]).stem)),{}).get('palm_marker')
        if tag is not None and row['camera'].get('valid',False):
            R[i]=camR[i].T@np.asarray(tag['rotation']);t[i]=camR[i].T@(np.asarray(tag['position_cam_m'])-camt[i])
            rms[i]=tag['corner_rms_px'];valid[i]=True
    emf=raw['positions_m'][indices[ri]]
    e=dict(times=times,tag_R_ref=R,tag_t_ref_m=t,tag_valid=valid,tag_corner_rms_px=rms,
        tag_source_age_s=np.zeros(len(rows)),finger_names=np.array(FINGERS),
        touch_region_ids=np.array([r['region_id']for r in touch]),touch_region_delta_counts=filtered[fi],
        finger_delta_counts=finger[fi],primary_on_counts=on,primary_off_counts=off,
        gate_primary=np.asarray(gate)[fi],pressure_age_s=times-stamp[ri],pressure_available_s=stamp[ri],
        pressure_raw_indices=indices[ri],emf_thumb_index_aperture_m=np.linalg.norm(emf[:,0]-emf[:,1],axis=1),
        emf_thumb_middle_distance_m=np.linalg.norm(emf[:,0]-emf[:,2],axis=1),emf_valid=raw['valid'][indices[ri]],
        R_cam0_from_reference=camR,t_cam0_from_reference_m=camt)
    # Recover only current image-supported ID1 evidence; preserve native decoded poses.
    import importlib.util
    helper_path=Path(__file__).parent/'sync7-tag-repair/tag_continuation.py'
    spec=importlib.util.spec_from_file_location('recorded_tag_continuation',helper_path)
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    e,tag_receipt=helper.augment_tag_evidence(rows,lookup,e,cal,progress,check)
    e['tag_source']=e['tag_evidence_source'].copy()
    states=estimate_contact_states(e)
    if isinstance(states,dict):states=states['frames']
    progress('tactile_contact_states',20,len(rows),len(rows))
    return e,states,dict(raw_packets=len(indices),touch_regions=15,baseline='session pre-acquisition taxel baseline',
        thresholds_on_counts=8,thresholds_off_counts=4,dwell_seconds=.1,causal_median_seconds=.08,
        pressure_units='raw baseline-subtracted counts, not force',physical_clock_sync_qualified=False,
        future_pregrasp_local_baseline_used=False,object_identity_from_touch=False,
        tag_evidence_augmentation=tag_receipt,tag_software_dependency=str(helper_path))

def fit_visuals(rows,progress,check):
    from whitecup_cup_support_repair import Fitter,signed_polygon
    from cupchain_human_grounded_geometry import silhouette_features
    from retarget_cup_mask_fit import boundary
    from ego_capture import hand_openxr_tracking as tracking
    fitter=Fitter(); cv2.setNumThreads(1)
    # A legacy first-frame seed only; no future object endpoint is consumed.
    lastc=np.array(rows[0]['center_reference_m'],float);lasta=unit(rows[0]['axis_reference'])
    results=[];solves=0
    for i,row in enumerate(rows):
        check();features={};reasons=[]
        device=[int(Path(p).stem)for p in row['source_paths']]
        gap=abs(device[0]-device[1])/1e6
        rec=dict(frame_index=i,time_s=row['time_s'],valid=False,center_reference_m=None,axis_reference=None,
            used_eyes=[],device_gap_ms=gap,identity_status='unverified_geometric_mask_candidate',
            manually_reviewed_identity=False,pose_metric_accuracy_qualified=False,per_view=[],fit_candidates=[],
            latest_input_time_s=None)
        if not row['camera'].get('valid',False):reasons.append('invalid_camera_reference')
        if not reasons:
            for eye in (0,1):
                if eye==1 and gap>5:continue
                try:
                    f=silhouette_features(row['source_masks'][eye])
                    n,_,stats,_=cv2.connectedComponentsWithStats(f['mask'].astype(np.uint8),8)
                    areas=stats[1:,cv2.CC_STAT_AREA]
                    if len(areas)>1 and np.sort(areas)[-2]>.15*np.max(areas):continue
                    if int(f['mask'].sum())<50:continue
                    features[eye]=f
                except (ValueError,cv2.error,FileNotFoundError):pass
        if 0 not in features:
            rec['reason']=';'.join(reasons or ['CAM0 cup mask absent/fragmented/ambiguous'])
            results.append(rec);progress('single_frame_visual_fit',20+35*(i+1)/len(rows),i+1,len(rows));continue
        used=list(features);rec['used_eyes']=used
        rec['latest_input_time_s']=max(float(row['camera_times_s'][e])for e in used)
        rc=np.asarray(row['camera']['R_cam_from_reference']);tc=np.asarray(row['camera']['t_cam_from_reference_m'])
        moment=cv2.moments(features[0]['mask'].astype(np.uint8));uv=np.array([moment['m10']/moment['m00'],moment['m01']/moment['m00']])
        ray=tracking.undistort_to_normalized(uv[None],fitter.cameras[0]).ravel()
        depth=float(np.clip((rc@lastc+tc)[2],.15,1.2))
        seeds=[lastc.copy(),rc.T@(np.r_[ray,1.]*depth-tc)]
        if 1 in used:
            m=cv2.moments(features[1]['mask'].astype(np.uint8));uv1=np.array([m['m10']/m['m00'],m['m01']/m['m00']])
            ray1=tracking.undistort_to_normalized(uv1[None],fitter.cameras[1]).ravel()
            h=cv2.triangulatePoints(np.c_[np.eye(3),np.zeros(3)],np.c_[fitter.r10,fitter.t10],ray.reshape(2,1),ray1.reshape(2,1)).ravel()
            if abs(h[3])>1e-9 and .12<(h[2]/h[3])<1.5:seeds.append(rc.T@(h[:3]/h[3]-tc))
        a0=lasta.copy();u=unit(np.cross(a0,[1.,0,0]));v=np.cross(a0,u)
        def unpack(x):return x[:3],unit(a0+x[3]*u+x[4]*v)
        def residual(x):
            check();c,a=unpack(x);polys=fitter.polygons(c,a,row);pieces=[]
            for e in used:
                f=features[e];poly=polys[e];b=boundary(poly,80)
                pieces.extend([signed_polygon(f['points'],poly)/2,
                    map_coordinates(f['distance'],[b[:,1],b[:,0]],order=1,mode='constant',cval=40)/2])
            return np.concatenate(pieces)
        def jac(x):
            columns=[]
            for k,h in enumerate([2e-5]*3+[2e-4]*2):
                dx=np.zeros(5);dx[k]=h;columns.append((residual(x+dx)-residual(x-dx))/(2*h))
            return np.stack(columns,axis=1)
        for seed in seeds[:3]:
            sol=least_squares(residual,np.r_[seed,0.,0.],jac=jac,loss='soft_l1',f_scale=1,
                bounds=(np.r_[seed-.3,-2.5,-2.5],np.r_[seed+.3,2.5,2.5]),max_nfev=60,x_scale=[.05,.05,.05,.2,.2])
            solves+=1;c,a=unpack(sol.x);polys=fitter.polygons(c,a,row);metrics=[]
            for e in used:
                f=features[e];poly=polys[e];b=boundary(poly,80);raster=np.zeros(f['mask'].shape,np.uint8)
                cv2.fillConvexPoly(raster,np.int32(poly),1);mask=raster.astype(bool)
                err=np.r_[signed_polygon(f['points'],poly),map_coordinates(f['distance'],[b[:,1],b[:,0]],order=1,mode='constant',cval=40)]
                metrics.append(dict(eye=e,contour_rms_px=float(np.sqrt(np.mean(err**2))),
                    mask_iou=float(np.sum(mask&f['mask'])/max(1,np.sum(mask|f['mask'])))))
            ok=bool(sol.success and .12<(rc@c+tc)[2]<1.5 and all(x['contour_rms_px']<=3 and x['mask_iou']>=.75 for x in metrics))
            rec['fit_candidates'].append(dict(accepted=ok,robust_cost=float(sol.cost),solver_success=bool(sol.success),
                center_reference_m=c.tolist(),axis_reference=a.tolist(),per_view=metrics))
        best=min(rec['fit_candidates'],key=lambda x:(not x['accepted'],x['robust_cost']))
        rec.update(valid=best['accepted'],per_view=best['per_view'],reason='geometrically_consistent_candidate' if best['accepted'] else 'fit_or_visibility_gate_rejected')
        if rec['valid']:
            rec.update(center_reference_m=best['center_reference_m'],axis_reference=best['axis_reference'])
            lastc=np.array(best['center_reference_m']);lasta=np.array(best['axis_reference'])
        results.append(rec);progress('single_frame_visual_fit',20+35*(i+1)/len(rows),i+1,len(rows))
    return results,dict(fits=solves,accepted_frames=sum(r['valid']for r in results),manual_labels_reused=False,
        identity_scope='geometric candidate only; similar white objects can remain ambiguous',
        initial_seed='first historical frame only; its upstream camera/segmentation/localization may be offline',
        future_object_targets_used=False,fit_is_not_independent_accuracy=True)

def track(rows,e,states,visuals,progress,check,options=None):
    """Causal five-DoF candidate tracker with contact-conditioned rigid transport.

    A persistent opposed pinch is a *no-slip hypothesis*, not measured force
    closure. Two fingers need not satisfy the old three-finger state heuristic.
    Weak/partial monocular silhouettes never reset a held-object depth. Strong
    inconsistent stereo observations can invalidate the grasp model; they do
    not silently rewrite its rigid anchor. Counts are not forces and none of
    the engineering scales below are calibrated metric uncertainty.
    """
    from track_contact_visual import CONFIG,visual_covariance,angle_deg
    opt=dict(pinch_on_seconds=.10,dropout_seconds=.25,anchor_max_age_s=.65,
        held_visual_translation_gate_m=.035,held_visual_axis_gate_deg=18.,
        stereo_iou=.88,stereo_rms_px=2.5,tag_translation_speed_limit_m_s=3.,
        tag_rotation_speed_limit_deg_s=720.,allow_soft_pinch=True)
    opt.update(options or {})
    center=axis=P=None;av=0.;binding=None;last_seen=None;last_visual=None
    pending=None;results=[];queue=[];pinch=False;on_since=None;off_since=None
    previous_tag=None;previous_tag_time=None;last_bound_tag_time=None
    for i,(row,state) in enumerate(zip(rows,states)):
        check();t=float(row['time_s']);dt=0 if i==0 else max(0,t-rows[i-1]['time_s'])
        measured=visuals[i]
        if measured['valid']:queue.append(measured)
        available=[v for v in queue if v['latest_input_time_s']<=t+1e-8]
        queue=[v for v in queue if v['latest_input_time_s']>t+1e-8]
        current=max(available,key=lambda x:x['time_s'])if available else None
        pressure=np.asarray(e['finger_delta_counts'][i]);fresh=bool(state['pressure_fresh'])
        opposed=bool(fresh and (state['contact_gate']or (pressure[0]>4 and np.max(pressure[1:])>4 and np.max(pressure)>=24)))
        retained=bool(fresh and (state['contact_gate']or (pressure[0]>4 and np.max(pressure[1:])>3 and np.max(pressure)>=16)))
        on_since=(t if on_since is None else on_since)if opposed else None
        if not pinch and on_since is not None and t-on_since>=opt['pinch_on_seconds']:pinch=True
        if pinch and not retained:
            off_since=t if off_since is None else off_since
            if t-off_since>=opt['dropout_seconds']:pinch=False;binding=None
        else:off_since=None
        history_idx=np.where((e['times']>=t-.6)&(e['times']<t))[0]
        release_evidence=False
        if len(history_idx) and fresh:
            recent_load=np.max(np.sum(e['finger_delta_counts'][history_idx],axis=1))
            apertures=e['emf_thumb_index_aperture_m'][history_idx]
            finite_apertures=apertures[np.isfinite(apertures)]
            opened=bool(len(finite_apertures) and np.isfinite(e['emf_thumb_index_aperture_m'][i]) and e['emf_thumb_index_aperture_m'][i]>np.min(finite_apertures)+.004)
            release_evidence=bool(recent_load>=24 and pressure.sum()<.45*recent_load and opened)
        if release_evidence:pinch=False;binding=None;on_since=None;off_since=None
        active=pinch if opt['allow_soft_pinch']else bool(state['contact_gate']and fresh)
        contact_mode=('persistent_opposed_pinch_hypothesis'if active and opposed else
                      'brief_contact_dropout_hypothesis'if active else 'no_supported_grasp_hypothesis')
        tag=bool(state['tag_valid']and e['tag_valid'][i]and row['camera'].get('valid',False))
        tag_reason='observed_current_tag'if tag else 'tag_or_camera_unobserved'
        if tag:
            R=e['tag_R_ref'][i];T=e['tag_t_ref_m'][i]
            if previous_tag is not None and t-previous_tag_time<.5:
                step_t=np.linalg.norm(T-previous_tag[1]);step_a=np.degrees(np.arccos(np.clip((np.trace(R@previous_tag[0].T)-1)/2,-1,1)))
                gap=max(t-previous_tag_time,1e-3)
                if step_t>.03+opt['tag_translation_speed_limit_m_s']*gap or step_a>15+opt['tag_rotation_speed_limit_deg_s']*gap:
                    tag=False;tag_reason='implausible_tag_or_camera_jump_rejected'
            if tag:previous_tag=(R.copy(),T.copy());previous_tag_time=t
        valid=False;mode='uninitialized';visualstatus='not_available';innovation=None
        anchor_update=False;anchor_reason=None;rigidity_invalidated=False
        if not active:binding=None
        if center is not None:
            mode='unobserved_last_known_only';scale=CONFIG['released_motion_scale_m_per_sqrt_s']
            if active and tag:
                if binding is None and last_visual is not None and t-last_visual['time_s']<=opt['anchor_max_age_s']:
                    # Last visible pose and current tag may have a short gap.
                    # This initialization assumption is recorded, never a measured transform.
                    binding=(R.T@(center-T),R.T@axis)
                    anchor_update=True;anchor_reason='recent_visual_pose_at_grasp_onset_candidate'
                if binding is not None:
                    center=R@binding[0]+T;axis=unit(R@binding[1]);valid=True
                    mode='pinch_rigid_motion_hypothesis';scale=.008
                    last_bound_tag_time=t
                else:mode='grasp_without_observed_object_anchor'
            elif not active and last_seen is not None and t-last_seen<=.35:
                valid=True;mode='short_last_seen_static_hypothesis'
            P=P+np.eye(3)*scale**2*dt;av+=np.deg2rad(4 if active else 10)**2*dt
        prior=None if center is None else center.copy();prioraxis=None if axis is None else axis.copy()
        accept=False
        if current is not None:
            z=np.array(current['center_reference_m']);za=unit(current['axis_reference'])
            metrics=current.get('per_view',[])
            strong=bool(len(current['used_eyes'])==2 and len(metrics)==2 and
                all(m['mask_iou']>=opt['stereo_iou']and m['contour_rms_px']<=opt['stereo_rms_px']for m in metrics))
            V,vav=visual_covariance(current,e['R_cam0_from_reference'][current['frame_index']],CONFIG)
            age=max(0,t-current['time_s']);V+=np.eye(3)*(.04*age)**2
            if center is None:
                accept=strong
                visualstatus='initialized_current_stereo_candidate'if accept else 'initialization_requires_complete_stereo_candidate'
                if accept:center=z;axis=za;P=V;av=vav
            else:
                delta=z-center;theta=angle_deg(za,axis)
                score=float(delta@np.linalg.solve(P+V,delta)+np.deg2rad(theta)**2/(av+vav))
                innovation=dict(position_m=float(np.linalg.norm(delta)),axis_deg=theta,score=score,
                    strong_stereo_candidate=strong)
                consistent=np.linalg.norm(delta)<=opt['held_visual_translation_gate_m']and theta<=opt['held_visual_axis_gate_deg']
                # A low silhouette residual cannot establish completeness of an occluded mask.
                if active and binding is not None:
                    accept=bool(strong and consistent)
                    visualstatus='accepted_rigid_consistent_stereo'if accept else 'held_grasp_partial_or_rigidity_conflict_rejected'
                    if strong and not consistent:
                        coherent=pending is not None and np.linalg.norm(z-pending[0])<.025 and angle_deg(za,pending[1])<12
                        if coherent:
                            # Contradictory current visual evidence ends this no-slip hypothesis.
                            binding=None;rigidity_invalidated=True;accept=True
                            center=z;axis=za;P=V;av=vav
                            visualstatus='reacquired_stereo_grasp_relation_invalidated'
                        else:pending=(z,za)
                else:
                    # Never infer far-away cup depth from a partial mono silhouette.
                    accept=bool(strong or (not active and np.linalg.norm(delta)<.02 and theta<12))
                    visualstatus='accepted_current_stereo_candidate'if accept else 'weak_or_partial_visual_rejected'
                if accept and not rigidity_invalidated:
                    gain=np.linalg.solve((P+V).T,P.T).T;center=center+gain@delta;P=(np.eye(3)-gain)@P
                    alpha=av/(av+vav);axis=unit((1-alpha)*axis+alpha*za);av=(1-alpha)*av
            if accept:
                valid=True;last_seen=t;last_visual=current;pending=None
                mode='visual_and_pinch_updated'if active else 'visual_updated_no_hand_coupling'
                if active and tag:
                    binding=(R.T@(center-T),R.T@axis);anchor_update=True
                    anchor_reason='reacquired_after_relation_invalidated'if rigidity_invalidated else 'strong_stereo_consistent_anchor_correction'
        if not row['camera'].get('valid',False):valid=False;mode='camera_reference_invalid'
        result=dict(frame_index=i,time_s=t,mode=mode,contact_state=state['state'],contact_gate=active,
            original_contact_gate=bool(state['contact_gate']),grasp_hypothesis=contact_mode,release_evidence=release_evidence,
            measured_slip=False,measured_force_closure=False,contact_dropout_duration_s=0 if off_since is None else t-off_since,
            tag_observed=tag,tag_observation_status=tag_reason,tag_source=str(e['tag_source'][i])if 'tag_source'in e else 'original_direct_CAM0_TAG1',visual_status=visualstatus,
            visual_update_accepted=bool(accept),visual_innovation=innovation,
            visual_source_frame_index=current['frame_index']if current else None,
            grasp_anchor_updated=anchor_update,grasp_anchor_update_reason=anchor_reason,
            grasp_relation_invalidated=rigidity_invalidated,
            tag_from_object_center_m=None if binding is None else binding[0].tolist(),
            tag_from_object_axis=None if binding is None else binding[1].tolist(),
            pose_valid_for_retargeting=bool(valid),center_reference_m=center.tolist()if valid else None,
            axis_reference=axis.tolist()if valid else None,display_last_known_center_reference_m=None if center is None else center.tolist(),
            display_last_known_axis_reference=None if axis is None else axis.tolist(),
            prior_center_reference_m=None if prior is None else prior.tolist(),
            prior_axis_reference=None if prioraxis is None else prioraxis.tolist(),
            position_model_scale_xyz_m=None if P is None else np.sqrt(np.maximum(np.diag(P),0)).tolist(),
            uncertainty_is_calibrated=False,identity_status='geometric_candidate_not_independently_reviewed',
            qualified_for_precise_retargeting=False,axial_yaw_observable=False,
            finger_delta_counts=e['finger_delta_counts'][i].tolist(),touch_region_delta_counts=e['touch_region_delta_counts'][i].tolist(),
            pressure_age_s=float(e['pressure_age_s'][i]))
        results.append(result);progress('causal_contact_visual_tracking',55+8*(i+1)/len(rows),i+1,len(rows))
    return results


