"""V7: bounded, evidence-scored recovery of rejected V6 motion windows.

This is an independent review result. It neither modifies V6 nor publishes an
input for source physics. All accepted gap poses are conditional estimates.
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
from collections import Counter
from itertools import product
from pathlib import Path
import argparse
import json
import math
import sys
import time

import cv2
import numpy as np

V = Path(__file__).resolve().parents[1]
ROOT = V.parents[2]
sys.path[:0] = [str(V), str(ROOT/'code'), str(ROOT/'scripts')]
from anchored_contact_tracker import DEFAULTS as LIMITS
from generic_cup_estimator import CupModel, _features
from object_observation_separation import separated_features, separate_attached_supports, observe_visible_rims
from sequence_contact_tracker import DEFAULTS as SCORE, contact_evidence, hand_evidence, pose, score_pose
from source_clock_30hz import build_source_30hz
from unified_pipeline import object_overlay
from shared_v2_pilot import load_bundle
from run_source_30hz import SourceCache, atomic, read, digest

MID = 'object_contact_v7'
SOLVER_VERSION = 'joint-window-v3'
MOTION_REJECTS = {'acceleration_exceeds_continuous_motion_bound',
                  'speed_or_axis_rate_exceeds_continuous_motion_bound'}
NAMES = ('contact-v6-fused.json','tracking-results.json','forward-comparator.json',
         'source-observations.json','sensor-evidence.npz')
MAX_SPAN = .23
MAX_MISSING = 5
POSITION_RADIUS = .028
AXIS_RADIUS = .45


def angle(a,b):
    return float(np.arccos(np.clip(a@b,-1.,1.)))


def slerp(a,b,u):
    rad=angle(a,b)
    if rad<1e-7:return a.copy()
    return (math.sin((1-u)*rad)*a+math.sin(u*rad)*b)/math.sin(rad)


def rates(a,b,dt):
    u,v=a[1],b[1]
    # Cup orientation is a directed axis, with no claim about axial yaw.
    cross=np.cross(u,v); norm=np.linalg.norm(cross)
    w=np.zeros(3) if norm<1e-9 and u@v>0 else (
        cross*(angle(u,v)/(max(norm,1e-12)*dt)) if norm>=1e-9 else np.full(3,np.inf))
    return (b[0]-a[0])/dt,w


def transition(a,b,dt,previous=None,previous_dt=None):
    velocity,axis_rate=rates(a,b,dt)
    if np.linalg.norm(velocity)>LIMITS['max_speed_m_s'] or np.linalg.norm(axis_rate)>LIMITS['max_angular_speed_rad_s']:
        return None
    if previous is None:
        return (.045*np.linalg.norm(velocity)**2+.002*np.linalg.norm(axis_rate)**2)
    old_v,old_w=rates(previous,a,previous_dt)
    # Secant velocities live at interval midpoints. Using the newest dt alone
    # magnifies timing jitter. Comparing angular vectors also detects reversals.
    midpoint_dt=(dt+previous_dt)/2
    acceleration=np.linalg.norm(velocity-old_v)/midpoint_dt
    angular_acceleration=np.linalg.norm(axis_rate-old_w)/midpoint_dt
    if acceleration>LIMITS['max_acceleration_m_s2'] or angular_acceleration>LIMITS['max_angular_acceleration_rad_s2']:
        return None
    return .15*(acceleration/LIMITS['max_acceleration_m_s2'])**2 + .12*(angular_acceleration/LIMITS['max_angular_acceleration_rad_s2'])**2


def choose_window(times, candidates):
    """Second-order DP: keep the best route for each last pair of candidates."""
    states={(None,k):(c['cost'], (k,)) for k,c in enumerate(candidates[0])}
    for i, options in enumerate(candidates[1:],1):
        nxt={}
        for (j0,j1),(cost, route) in states.items():
            a=candidates[i-1][j1]['point']
            for j2,p in enumerate(options):
                t=transition(a,p['point'],times[i]-times[i-1],
                    candidates[i-2][j0]['point'] if j0 is not None else None,
                    times[i-1]-times[i-2] if j0 is not None else None)
                if t is None:continue
                total=cost+t+p['cost']; key=(j1,j2)
                if key not in nxt or total<nxt[key][0]:nxt[key]=total,route+(j2,)
        states=nxt
        if not states:return None
    _,route=min(states.values(),key=lambda x:x[0])
    return [candidates[i][j] for i,j in enumerate(route)]


def hypothesis_bank(cup,i,left,right,times,hands,alternates):
    a,b=pose(cup['frames'][left]),pose(cup['frames'][right])
    alpha=(times[i]-times[left])/(times[right]-times[left])
    center=(1-alpha)*a[0]+alpha*b[0]; axis=slerp(a[1],b[1],alpha)
    base=(center,axis)
    proposals=[('same_episode_anchor_bridge',base)]
    # One-sided rigid offsets and a bidirectional weighted wrist hypothesis.
    if hands[i] is not None:
        wr,wt=hands[i]; local=[]
        for label,j,point in [('left_wrist',left,a),('right_wrist',right,b)]:
            if hands[j] is None:continue
            r,t=hands[j]; rel=r.T@(point[0]-t); axis_rel=r.T@point[1]
            local.append((rel,axis_rel));proposals.append((label,(wr@rel+wt,wr@axis_rel)))
        if len(local)==2:
            l,r=local
            proposals.append(('bidirectional_wrist',(wr@((1-alpha)*l[0]+alpha*r[0])+wt,wr@slerp(l[1],r[1],alpha))))
    for name,data in alternates.items():
        p=pose(data[i])
        if p is not None:proposals.append((name,p))
    for prior in cup['candidate_pools'][i]:
        p=pose(prior)
        if p is not None:proposals.append(('v6_pool:'+prior['source'],p))
    # Distinct subproposals are useful even when a visual fit found the wrong
    # depth basin. Center and axis corrections are tested independently.
    for name,p in proposals[1:].copy():
        proposals.extend(((name+':axis_only',(center,p[1])),
                          (name+':center_only',(p[0],axis))))
    return base,proposals


def reconcile_recovered(out, original, times, cost):
    """Validate neighboring repaired windows together without deleting V6 poses."""
    reverted=[]
    while True:
        conflict=None
        for end in range(1,len(out)):
            if not out[end-1]['valid'] or not out[end]['valid']:continue
            for width in (2,3):
                start=end-width+1
                if start<0 or not out[start]['valid']:continue
                recoveries=[j for j in range(start,end+1) if j in cost]
                if not recoveries:continue
                previous=pose(out[start]) if width==3 else None
                previous_dt=times[end-1]-times[start] if width==3 else None
                if transition(pose(out[end-1]),pose(out[end]),times[end]-times[end-1],previous,previous_dt) is None:
                    conflict=max(recoveries,key=lambda j:(cost[j],j))
                    break
            if conflict is not None:break
        if conflict is None:return reverted
        out[conflict]=dict(original[conflict])
        del cost[conflict];reverted.append(conflict)


def search(cup,features,geometry,model,sensor,alternates):
    base=cup['frames']; n=len(base)
    times=np.array([r['time_s'] for r in base]); hands=hand_evidence(sensor,n,SCORE)
    contacts=contact_evidence(sensor,n,SCORE); out=[dict(r) for r in base]; decisions=[]; selected_cost={}
    i=0
    while i<n:
        if base[i]['valid']:i+=1;continue
        first=i
        while i<n and not base[i]['valid']:i+=1
        l,r=first-1,i
        if l<0 or r>=n or r-first>MAX_MISSING or times[r]-times[l]>MAX_SPAN:continue
        if not all(x.get('visual_rejection_reason') in MOTION_REJECTS for x in base[first:r]):continue
        episode=base[l].get('attachment_episode')
        if episode is None or episode!=base[r].get('attachment_episode'):continue
        if not all(x['known'] and x['opposed'] for x in contacts[l:r+1]):continue
        if transition(pose(base[l]),pose(base[r]),times[r]-times[l]) is None:continue
        pools=[];counts=[]; notes=[]
        for j in range(first,r):
            camera=geometry[j]['camera']; features_j=features[j]
            priors, bank=hypothesis_bank(cup,j,l,r,times,hands,alternates)
            accepted=[]; rejected=Counter()
            if camera.get('valid'):
                rf=np.asarray(camera['R_cam_from_reference']);tf=np.asarray(camera['t_cam_from_reference_m'])
                for name,p in bank:
                    dp=np.linalg.norm(p[0]-priors[0]); da=angle(p[1],priors[1])
                    if dp>POSITION_RADIUS or da>AXIS_RADIUS:rejected['outside_anchor_corridor']+=1;continue
                    if any(np.linalg.norm(q['point'][0]-p[0])<.0005 and angle(q['point'][1],p[1])<.012 for q in accepted):continue
                    if not all(model.projection_possible(*p,dict(eye=eye,R=rf,t=tf)) for eye in (0,1)):
                        rejected['nonprojectable']+=1;continue
                    score=score_pose(model,dict(center_reference_m=p[0],axis_reference=p[1]),features_j,SCORE)
                    if not score or score['rejection']=='current_image_conflict':
                        rejected['image_conflict']+=1;continue
                    if not score['visual_supported'] and hands[j] is None:
                        rejected['missing_both_visual_and_wrist']+=1;continue
                    cost=(score['cost'] if score['cost'] is not None else 1.75)+.2*(dp/POSITION_RADIUS)**2+.1*(da/AXIS_RADIUS)**2
                    accepted.append(dict(point=p,source=name,cost=cost,views=score['views']))
            counts.append(len(accepted)); notes.append(dict(index=j,proposed=len(bank),accepted=len(accepted),rejected=dict(rejected)))
            pools.append(accepted)
        # Boundary velocities can only be checked when the next sample is
        # available; do not cross another invalid interval to invent a tangent.
        ll=l-1 if l and base[l-1]['valid'] and times[l]-times[l-1]<=.08 else l
        rr=r+1 if r+1<n and base[r+1]['valid'] and times[r+1]-times[r]<=.08 else r
        choices=[[dict(point=pose(base[j]),cost=0.)] for j in range(ll,l+1)]+pools+[
            [dict(point=pose(base[j]),cost=0.)] for j in range(r,rr+1)]
        chosen=choose_window(times[ll:rr+1],choices) if all(choices) else None
        decisions.append(dict(first=first,last=r-1,left_anchor=l,right_anchor=r,
            status='accepted_conditional' if chosen else 'no_image_and_motion_consistent_route',candidate_audit=notes))
        if not chosen:continue
        for j in range(first,r):
            result=chosen[j-ll];c,a=result['point'];selected_cost[j]=result['cost']
            out[j].update(valid=True,center_reference_m=c.tolist(),axis_reference=a.tolist(),
                methodId=MID, mode='v7_motion_gated_conditional_recovery',
                conditional_prediction=True, visual_update_accepted=False,
                visual_rejection_reason=None,visual_metrics=result['views'],
                v6_rejection_reason=base[j]['visual_rejection_reason'],
                candidate_source=result['source'],candidate_count=counts[j-first],
                interpolation_bracket=[l,r],attachment_episode=episode,
                contact_mode_hypothesis='grasp_attachment_hypothesis',
                pose_valid_for_retargeting=False,geometry_qualified=False,
                uncertainty_semantics='conditional_recovery_with_image_veto_not_measurement')
    reverted=set(reconcile_recovered(out,base,times,selected_cost))
    for item in decisions:
        if item['status']!='accepted_conditional':continue
        gone=sorted(reverted.intersection(range(item['first'],item['last']+1)))
        if gone:
            item['status']='joint_boundary_rejected' if len(gone)==item['last']-item['first']+1 else 'partly_rejected_at_joint_boundary'
            item['reverted_indices']=gone
    return out,decisions


def refine_identity(result, rows, obs, model, times, checked, v6_pools, window_progress=None):
    from object_identity_support import proposals, WHITE_PROFILES, verify_both, improvement
    from scipy.spatial.transform import Rotation
    if model.shape.get('object_id') not in WHITE_PROFILES:
        return result, dict(status='no_profile_material_model',frames=[])
    raw_options={}; base=[pose(r) if r['valid'] else None for r in result]
    eligible=[i for i,p in enumerate(base) if p is not None and rows[i]['camera'].get('valid')]
    for start in range(0,len(eligible),12):
        ids=eligible[start:start+12]; selected=[rows[i] for i in ids]
        for i in ids:
            for ob in obs['frames'][i]['eyes']:
                eye=ob['eye']
                if checked(rows[i]['source_paths'][eye])!=checked(ob['source_image']):
                    raise ValueError('Wrong source eye in identity refinement')
                for k in ('mask_path','marker_exclusion_path','occluder_path','visible_boundary_path',
                          'known_background_path','unknown_cut_boundary_path'):
                    if ob.get(k):checked(ob[k])
        ff,_=_features(selected,{'frames':[obs['frames'][i] for i in ids]},None,times[ids]-times[0],lambda:None)
        for j, item in proposals([result[i] for i in ids],ff,model,[v6_pools[i] for i in ids]).items():
            raw_options[ids[j]]=dict(options=sorted(item['options'],key=lambda q:-q['gain']),
                old=item['baseline_views'],audit=item['audit'],separation=[dict(eye=f['eye'],**f['recognition']) for f in item['features']],
                compact=[{k:f[k] for k in ('eye','R','t','points','exposed')} for f in item['features']])
    options={j:list(value['options']) for j,value in raw_options.items() if value['options']}
    # Small segments bounded by real unknowns can take a common world
    # translation and a common axis rotation. Both preserve rates exactly
    # inside the segment, unlike a set of individually good image fits.
    shared={}
    i=0
    while i<len(base):
        if base[i] is None:i+=1;continue
        first=i
        while i<len(base) and base[i] is not None:i+=1
        indices=list(range(first,i))
        if not 2<=len(indices)<=12 or times[i-1]-times[first]>.45:continue
        if not all(j in raw_options for j in indices):continue
        candidates=[]
        for j in indices:
            for option in options.get(j,[]):
                if option['fit_eye'] is None:continue
                c,a=option['point'];old_c,old_a=base[j];cross=np.cross(old_a,a)
                rv=cross*(angle(old_a,a)/max(np.linalg.norm(cross),1e-8))
                candidates.append((c-old_c,rv,option['fit_eye']))
        # Also consider the center of the single-frame votes in each eye.
        for eye in (0,1):
            group=[q for q in candidates if q[2]==eye]
            if group:candidates.append((np.median([q[0] for q in group],axis=0),
                np.median([q[1] for q in group],axis=0),eye))
        best=None
        for dc,rv,eye in candidates:
            rot=Rotation.from_rotvec(rv); selected={}
            for j in indices:
                c,a=base[j]; point=(c+dc,rot.apply(a)); raw=raw_options[j]
                scored=verify_both(model,point,raw['compact'])
                gain=improvement(dict(views=raw['old']),scored,None if eye is None else 1-eye)
                if gain is None:break
                selected[j]=dict(point=point,gain=gain,views=scored['views'],fit_eye=eye,
                                 mode='shared_correction_preserving_motion',proposal_source_frame=None)
            if len(selected)==len(indices):
                score=sum(v['gain'] for v in selected.values())
                if best is None or score>best[0]:best=score,selected
        if best:shared.update(best[1])
    for j,current in shared.items():
        # A common correction changes all members of an isolated segment,
        # so these cannot conflict with other individual proposals.
        options[j]=[current]
    motion_veto=set()
    active={j:0 for j in options}
    points=base.copy()
    for j in options:points[j]=options[j][0]['point']
    def admissibility(ps,j,width):
        if width==2:
            vel,rot=rates(ps[j-1],ps[j],times[j]-times[j-1])
            return np.array([np.linalg.norm(vel)/LIMITS['max_speed_m_s'],
                             np.linalg.norm(rot)/LIMITS['max_angular_speed_rad_s']])
        a,b,c=ps[j-2:j+1]; d0=times[j-1]-times[j-2];d1=times[j]-times[j-1]
        v0,w0=rates(a,b,d0);v1,w1=rates(b,c,d1); dt=.5*(d0+d1)
        return np.array([np.linalg.norm(v1-v0)/(dt*LIMITS['max_acceleration_m_s2']),
                         np.linalg.norm(w1-w0)/(dt*LIMITS['max_angular_acceleration_rad_s2'])])
    # Do not worsen inherited discontinuities. Conflicting proposed changes
    # are demoted, starting with the one with weaker image evidence.
    while active:
        conflict=None
        for end in range(1,len(base)):
            for width in (2,3):
                begin=end-width+1
                if begin<0 or any(p is None for p in base[begin:end+1]):continue
                changed=[i for i in range(begin,end+1) if i in active]
                if not changed:continue
                before,after=admissibility(base,end,width),admissibility(points,end,width)
                if np.any(after>np.maximum(1.,before)+1e-8):
                    conflict=min(changed,key=lambda i:(options[i][active[i]]['gain'],i))
                    break
            if conflict is not None:break
        if conflict is None:break
        motion_veto.add((conflict,options[conflict][active[conflict]].get('candidate_id')))
        rank=active[conflict]+1
        if rank<len(options[conflict]):
            active[conflict]=rank;points[conflict]=options[conflict][rank]['point']
        else:
            del active[conflict];points[conflict]=base[conflict]
    refined=[dict(x) for x in result]; audit=[]
    for j,item in sorted(raw_options.items()):
        sel=options[j][active[j]] if j in active else None
        selected_id=sel.get('candidate_id') or 'shared_segment_correction' if sel else None
        for row in item['audit']:
            key=row['candidate_id']
            if key==selected_id:row['status']='selected'
            elif (j,key) in motion_veto:row['status']='motion_veto'
            elif row['status']=='passed_image_check':row['status']='qualified_alternative'
        if selected_id=='shared_segment_correction':
            c,a=sel['point']
            item['audit'].append(dict(candidate_id=selected_id,status='selected',
                center_reference_m=c.tolist(),axis_reference=a.tolist(),views=sel['views'],fit_eye=sel['fit_eye']))
        report=dict(index=j,time_s=float(times[j]),segmentation=item['separation'],
                    candidates=item['audit'],selected_candidate_id=selected_id,
                    baseline_clean_mask_views=item['old'],candidate_count=len(item['options']),
                    status='stereo_checked_refit' if sel else ('motion_veto' if item['options'] else 'other_eye_veto_or_no_gain'))
        if sel:
            c,a=sel['point']; shift=float(np.linalg.norm(c-base[j][0]))
            eye=sel['fit_eye']
            report.update(proposal_eye=eye,check_eye=None if eye is None else 1-eye,
                          validation_kind=('reserved_boundary_both_eyes' if sel.get('heldout_views') else
                                           'other_eye' if eye is not None else 'clean_mask_rescore'),
                          reserved_baseline_views=sel.get('heldout_baseline_views'),
                          accepted_clean_mask_views=sel['views'],mean_image_gain_px=sel['gain'],center_shift_m=shift,
                          correction_mode=sel.get('mode','individual_motion_gated_refit'))
            refined[j].update(center_reference_m=c.tolist(),axis_reference=a.tolist(),methodId=MID,
                mode='v7_stereo_checked_identity_refit',candidate_source=selected_id,
                visual_rejection_reason=None,visual_metrics=sel['views'],identity_refinement=report,
                visual_update_accepted=True,conditional_prediction=True,
                uncertainty_semantics='clean_mask_stereo_check_not_verified_identity_or_3d_truth')
        audit.append(report)
    from v7_joint_window import refine_windows
    before_windows = refined
    refined, windows, candidate_search = refine_windows(refined, audit, raw_options, model, times, rows, LIMITS, rates, window_progress)
    fields = ('index', 'time_s', 'valid', 'center_reference_m', 'axis_reference')
    pre_joint = [{key: row.get(key) for key in fields} for row in before_windows] if windows else []
    return refined, dict(status='complete', frames=audit, checked_both_views=len(audit),
                         corrected_frames=len(active), jointWindows=windows, jointWindowSearch=candidate_search,
                         preJointTrack=pre_joint)


def write_progress(path, status, percent, message):
    if path is None:
        return
    attempts = 4 if status == 'running' else 12
    for _ in range(attempts):
        try:
            atomic(path, dict(status=status, progressPct=percent, message=message))
            return
        except PermissionError as error:
            if getattr(error, 'winerror', None) not in (5, 32):
                raise
            # A Windows reader can hold the existing file during replace.
            time.sleep(.04)
    if status != 'running':
        atomic(path, dict(status=status, progressPct=percent, message=message))


def compute(clip, job, progress=None, *, expected_revision=None):
    import re
    if not re.fullmatch(r'[a-z][a-z0-9_-]{0,47}',clip) or not re.fullmatch(r'[a-f0-9]{16}',job):
        raise ValueError('Bad clip or run identifier')
    def update(status, percent, message):
        write_progress(progress, status, percent, message)

    update('running', 5, '正在校验所选片段的同源双目帧。')
    t0=time.perf_counter(); parent=_data_root.viewer_data()/'computed'/clip; legacy=parent/'manifest.json'
    prior_index=parent/'manifest-30hz.json'; base_bytes=prior_index.read_bytes(); index=json.loads(base_bytes)
    legacy_hash=digest(legacy) if legacy.is_file() else None
    target=V/'targets'/clip/'current.json'
    revision=read(target).get('revision','default') if target.is_file() else 'default'
    if expected_revision is not None and revision != expected_revision:
        raise ValueError('目标选点已改变，请重新计算。')
    if index.get('clip')!=clip or index.get('status')!='complete' or index.get('targetRevision')!=revision:
        raise ValueError('Need a current, saved 30 Hz V6 source')
    cache=SourceCache(clip,revision)
    base_path=cache.artifact(index['sharedBaseManifestUrl'],index['sharedBaseManifestSha256'])
    original,manifest,_=cache.branch(index,'object',base_path,
        index['sharedBaseManifestSha256'],index['samplingIdentitySha256'])
    bound={}
    for b in manifest['source_bindings']:
        bound.setdefault(_data_root.resolve(b['path']).resolve(),set()).add(b['sha256'])
    proof={}
    def checked(path):
        path=Path(path).resolve(strict=True);sha=cache.file(path)
        if sha not in bound.get(path,()):raise ValueError('Unbound evidence: '+path.name)
        proof[str(path)]=sha
        return path
    paths={name:checked((base_path if name=='forward-comparator.json' else original).with_name(name)) for name in NAMES}
    cup=read(paths[NAMES[0]]); shared=read(paths[NAMES[1]]); forward=read(paths[NAMES[2]])
    obs=read(paths[NAMES[3]]); geo=read(checked(manifest['rawPreparation']['geometry'])); rows=geo['frames']
    bundle=load_bundle(V.parent/index['objectBundleUrl'])
    times=np.array([x['time_s'] for x in rows])
    for seq in (cup['frames'],shared['frames'],forward['frames'],obs['frames'],bundle['frames']):
        if len(seq)!=len(rows) or not np.allclose(times,[x['time_s'] for x in seq],rtol=0,atol=1e-6):
            raise ValueError('Exposure identity mismatch')
    if np.any(np.diff(times)<=0) or len(cup['candidate_pools'])!=len(rows):
        raise ValueError('Bad exposure clock/candidate pools')
    # Only windows eligible for repair need image features.
    wanted=set()
    for i,r in enumerate(cup['frames']):
        if r.get('visual_rejection_reason') in MOTION_REJECTS and not r['valid']:wanted.add(i)
    for i in wanted:
        for ob in obs['frames'][i]['eyes']:
            eye=ob['eye']
            if checked(rows[i]['source_paths'][eye])!=checked(ob['source_image']):
                raise ValueError('Wrong source eye')
            for k in ('mask_path','marker_exclusion_path','occluder_path','visible_boundary_path','known_background_path','unknown_cut_boundary_path'):
                if ob.get(k):checked(ob[k])
    cp=[p for p in bound if p.name=='calibration.json']
    if len(cp)!=1:raise ValueError('Missing unique recorded calibration')
    first=cv2.imread(str(checked(rows[0]['source_paths'][0])))
    model=CupModel(manifest['fixedDimensionsMeters'],read(checked(cp[0])),first.shape[1])
    chosen=sorted(wanted);selected=[rows[j] for j in chosen]
    features0,_=_features(selected,{'frames':[obs['frames'][j] for j in chosen]},None,times[chosen]-times[0],lambda:None)
    features0,_=separated_features(selected,features0,model)
    features0,_=separate_attached_supports(selected,features0,model,geo.get('support'))
    features0,_=observe_visible_rims(features0)
    features=[[] for _ in rows]
    for j,fs in zip(chosen,features0):features[j]=fs
    with np.load(paths[NAMES[4]],allow_pickle=False) as z:sensor={k:z[k] for k in z.files}
    if not np.allclose(times,sensor['times'],rtol=0,atol=1e-6):raise ValueError('Sensor clock mismatch')
    update('running', 30, '正在重建 V7 候选与短窗口。')
    result,decisions=search(cup,features,rows,model,sensor,dict(v5_joint=shared['frames'],v5_forward=forward['frames']))
    recovered=[i for i,(old,new) in enumerate(zip(cup['frames'],result)) if not old['valid'] and new['valid']]
    def window_progress(done, total):
        update('running', 60+int(25*done/max(1,total)), f'正在核验全段联合优化候选（{done}/{total} 已筛选）。')

    result,identity=refine_identity(result,rows,obs,model,times,checked,cup['candidate_pools'], window_progress)
    changed=[i for i,(old,new) in enumerate(zip(cup['frames'],result)) if old!=new]
    update('running', 88, '正在校验运动上限并生成 V7 回放。')
    side=build_source_30hz(result,clip=clip,source_kind='object',sampling_identity=index['samplingIdentitySha256'])
    v6_grid=read(V.parent/index['objectSidecarUrl'])
    if [r['time_s'] for r in side['frames']]!=[r['time_s'] for r in v6_grid['frames']]:
        raise ValueError('Clock changed')
    folder=parent/'versions'/(job+'-v7-30-object');folder.mkdir(exist_ok=False)
    rel=lambda p:_data_root.rel(p, V.parent).as_posix()
    data=folder/'contact-v7.json'; grid=folder/'contact-v7-30hz.json'; js=folder/'v7.js'
    for code in (Path(__file__),Path(__file__).with_name('object_identity_support.py'), Path(__file__).with_name('v7_joint_window.py')):
        proof[str(code.resolve())]=cache.file(code)
    report=dict(clip=clip,targetRevision=revision,samplingIdentitySha256=index['samplingIdentitySha256'],
        sourceIndexSha256=cache.file(prior_index),v6ObjectBundleSha256=index['objectBundleSha256'],
        sourceBindings=[dict(path=k,sha256=v) for k,v in sorted(proof.items())],
        v6Valid=sum(x['valid'] for x in cup['frames']),v7Valid=sum(x['valid'] for x in result),
        v6GridValid=sum(x['valid'] for x in v6_grid['frames']),v7GridValid=sum(x['valid'] for x in side['frames']),
        recoveredExposureIndices=recovered, decisions=decisions,sourceFrames=len(rows),identityRefinement=identity,
        unchangedBaselineFrames=len(rows)-len(changed),doesNotChange04=True,independentGroundTruth=False,
        solverVersion=SOLVER_VERSION)
    atomic(data,dict(clip=clip,methodId=MID,frames=result,provenance=report))
    atomic(grid,side)
    for f,r in zip(bundle['frames'],result):
        if r.get('methodId')==MID:
            overlay=object_overlay(dict(r,tag_source=f['overlays']['object_contact_v6_fused'].get('tagObservationSource','none'),
                     visual_status='image_veto_bounded_continuity'),f,manifest['fixedDimensionsMeters'])
        else: overlay=dict(f['overlays']['object_contact_v6_fused'])
        overlay['trackingMethodId']=MID;f['overlays'][MID]=overlay
    payload=json.dumps(bundle,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    js.write_text('(window.REVIEW_COMPUTED_CLIPS ||= {})['+json.dumps(clip)+']='+payload+
        ';\nwindow.REVIEW_COMPUTED_CLIPS['+json.dumps(clip)+'].assetBaseUrl=new URL("../../../..",document.currentScript.src).href;\n',encoding='utf8')
    report['wallSeconds']=time.perf_counter()-t0
    atomic(folder/'comparison.json',report)
    if prior_index.read_bytes()!=base_bytes or (legacy_hash and digest(legacy)!=legacy_hash) or (
            read(target).get('revision','default') if target.is_file() else 'default')!=revision:
        raise ValueError('Inputs changed during V7 computation')
    receipt=dict(schema='ego-source-v7-review-index-v1',status='complete',clip=clip,jobId=job,
        targetRevision=revision,samplingIdentitySha256=index['samplingIdentitySha256'],outputHz=30,
        solverVersion=SOLVER_VERSION, jointWindowCount=len(identity.get('jointWindows', [])),
        sourceExposureFrames=len(rows),outputFrames=len(side['frames']),objectValidFrames=report['v7GridValid'],
        objectBundleUrl=rel(js),objectBundleSha256=digest(js),
        objectSidecarUrl=rel(grid),objectSidecarSha256=digest(grid),v7ExposureUrl=rel(data),
        v7ExposureSha256=digest(data),comparisonUrl=rel(folder/'comparison.json'),
        v6ObjectBundleSha256=index['objectBundleSha256'],v6ObjectSidecarSha256=index['objectSidecarSha256'])
    atomic(parent/'manifest-v7-30hz.json',receipt)
    update('complete', 100, 'V7 短窗口优化已保存。')
    return report


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--clip',required=True);cli.add_argument('--job-id',required=True)
    cli.add_argument('--progress', type=Path)
    cli.add_argument('--target-revision')
    cli.add_argument('--source-candidates',action='store_true',
        help='Review V7 candidates from current stereo/masks/model without old object poses; do not publish a pointer')
    cli.add_argument('--first-slot',type=int,default=1);cli.add_argument('--last-slot',type=int)
    cli.add_argument('--context',type=int,default=3);cli.add_argument('--candidate-cache',type=Path)
    cli.add_argument('--cloud-cache',type=Path);cli.add_argument('--mask-repair-manifest',type=Path)
    cli.add_argument('--model-mask-manifest',type=Path);cli.add_argument('--model-mask-validation',type=Path)
    cli.add_argument('--joint-attachment',action='store_true',help='Jointly adjust current visual anchors and use fresh hand-contact attachment hypotheses')
    cli.add_argument('--strict-depth',action='store_true',help='Veto gross conflict only when stereo evidence is qualified')
    cli.add_argument('--mask-issue-slots',type=int,nargs='*',default=[],help='User-reported unreliable one-based 30Hz mask slots')
    a=cli.parse_args();cv2.setNumThreads(1);started=time.perf_counter()
    if (a.model_mask_manifest or a.model_mask_validation or a.joint_attachment) and not a.source_candidates:
        cli.error('Model-mask inputs and joint attachment require --source-candidates')
    import re
    failed=None
    if a.source_candidates and re.fullmatch(r'[a-z][a-z0-9_-]{0,47}',a.clip) and re.fullmatch(r'[a-f0-9]{16}',a.job_id):
        candidate=_data_root.viewer_data()/'computed'/a.clip/'versions'/(a.job_id+'-v7-30-source-candidates')
        if not candidate.exists():failed=candidate
    try:
        if a.source_candidates:
            from v7_candidate_pipeline import run
            folder,r=run(a.clip,a.job_id,a.progress,a.first_slot,a.last_slot,a.context,a.candidate_cache,
                         a.cloud_cache,a.mask_issue_slots,a.mask_repair_manifest,a.strict_depth,
                         model_mask_manifest=a.model_mask_manifest,model_mask_validation=a.model_mask_validation,
                         joint_attachment=a.joint_attachment)
            r={k:v for k,v in r.items() if k not in ('sourceMotion','gridMotion','timing')}
            r['outputDirectory']=str(folder)
            write_progress(a.progress,'complete',100,'V7独立视觉候选已保存，未自动接入04。')
        else:
            r=compute(a.clip,a.job_id,a.progress,expected_revision=a.target_revision)
    except Exception as error:
        if failed is not None:
            if failed.is_dir() and not (failed/'failure.json').exists():
                (failed/'failure.json').write_text(json.dumps(dict(status='failed_not_published',
                    reason=str(error),wallSeconds=time.perf_counter()-started),ensure_ascii=False),encoding='utf8')
        write_progress(a.progress, 'failed', 0, str(error))
        raise
    print(json.dumps({k:v for k,v in r.items() if k not in ('sourceBindings','identityRefinement','decisions')},ensure_ascii=True))
