"""Deterministic per-session rigid tracking. No LLM, cloud API, or frame annotations.

Existing reviewed observations are optional source-bound inputs. New recordings use
automatic depth/contour hypotheses and expose unknown states when not observable.
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import argparse
import base64
from collections import Counter
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlparse, unquote
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from depth_vla.rigid_object_state import RigidTracker, axis_pose, pose
from retarget_review_events import read, write
from retarget_fast_cache import load_legacy
from ego_capture import hand_openxr_tracking as tracking
from human_retarget_geometry import matches, triangulate, solve_camera
from retarget_continuous_compute import ellipse_candidates, circle_pose, project

OUT=_data_root.data_workspace()/'outputs/retarget-timeline-20261017';BASE=OUT/'rigid-state'
CONFIG=ROOT/'configs/retarget-rigid-objects.json'
VERSION='rigid-session-v1'


def source_path(sid):
    path=OUT/'sessions'/sid/'timeline-data.js'
    return path if path.exists() else OUT/'full-session-timeline.html'


def fingerprint(directory):
    sid=directory.name;p=source_path(sid)
    facts={'version':VERSION,'session':sid,'cache':[p.stat().st_size,p.stat().st_mtime_ns]}
    for name in [__file__,ROOT/'code/depth_vla/rigid_object_state.py',CONFIG,
                 ROOT/'scripts/human_retarget_geometry.py',ROOT/'scripts/retarget_continuous_compute.py']:
        p=Path(name);facts[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    profile=read(CONFIG,{}) .get('sessions',{}).get(sid,{})
    if profile.get('reviewed_observations'):
        p=_data_root.join(ROOT, profile['reviewed_observations']);facts['review']=hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
    p=directory/'calibration.json'
    if p.exists():facts['calibration']=hashlib.sha256(p.read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps(facts,sort_keys=True).encode()).hexdigest()


def load_data(sid):
    fast=read(OUT/'fast-cache'/sid/'report.json')
    if fast:
        from retarget_fast_cache import fingerprint as fast_fingerprint
        directory=_data_root.data_workspace()/'outputs/capture-station/sessions'/sid
        if fast.get('source_revision')==fast_fingerprint(directory):
            p=OUT/unquote(urlparse(fast['core_url']).path).lstrip('/')
            return json.loads(gzip.decompress(p.read_bytes()))
    p=source_path(sid)
    if p.suffix=='.html':
        import re
        data=json.loads(re.search(r'<script[^>]+id="data"[^>]*>(.*?)</script>',p.read_text(encoding='utf-8'),re.S)[1])
    else:data=load_legacy(p)
    if data['session']!=sid:raise ValueError('Replay source/session mismatch')
    return data


def decode(value):
    if value.startswith('data:'):
        return cv2.imdecode(np.frombuffer(base64.b64decode(value.split(',',1)[1]),np.uint8),cv2.IMREAD_COLOR)
    path=(OUT/unquote(urlparse(value).path).lstrip('/')).resolve()
    if not _data_root.within(path, OUT.resolve()):raise ValueError('Image path escaped timeline root')
    return cv2.imread(str(path))


def geometry(directory, derived=None):
    calibration=read(directory/'calibration.json')
    if not calibration:return None,None
    cams=[calibration['reported'][f'/ego/camera/{i}/intrinsics'] for i in (0,1)]
    models=[tracking.FisheyeCamera.from_intrinsics(str(i),c,scale=.5) for i,c in enumerate(cams)]
    stereo=tracking.StereoGeometry.from_device_transform(*models,calibration['reported_transforms']['/ego/camera/1/extrinsics'])
    if derived and derived.get('refinement_adopted'):
        rotation=np.array(derived['rotation_cam1_from_cam0']);translation=np.array(derived['translation_cam1_from_cam0_m'])
        stereo=tracking.StereoGeometry(*models,tuple(rotation.T.reshape(-1)),tuple(-rotation.T@translation),source='Same-session offline refinement used by depth reconstruction')
    return stereo,cams


class BackgroundCamera:
    def __init__(self,stereo):
        self.stereo=stereo;self.detector=cv2.SIFT_create(nfeatures=1600);self.world=None;self.descriptors=None

    def step(self,images,frame):
        if self.stereo is None:return {'valid':False,'reason':'Stereo calibration unavailable'}
        mask=np.full(images[0].shape[:2],255,np.uint8);h,w=mask.shape;mask[:int(h*.40)]=0
        for marker in frame.get('markers',[]):
            pixel=tracking.project_points([marker['translation_cam_m']],self.stereo.camera0)[0]
            if np.isfinite(pixel).all():cv2.circle(mask,tuple(np.rint(pixel).astype(int)),100,0,-1)
        key,desc=self.detector.detectAndCompute(images[0],mask)
        if desc is None:return {'valid':False,'reason':'No background descriptors'}
        if self.world is None:
            key1,desc1=self.detector.detectAndCompute(images[1],None);pairs=matches(desc,desc1)
            if len(pairs)<30:return {'valid':False,'reason':'Insufficient stereo background matches'}
            p0=np.array([key[m.queryIdx].pt for m in pairs]);p1=np.array([key1[m.trainIdx].pt for m in pairs])
            xyz,good,_=triangulate(p0,p1,self.stereo)
            if good.sum()<30:return {'valid':False,'reason':'Insufficient screened background landmarks'}
            self.world=xyz[good];self.descriptors=desc[[m.queryIdx for m in pairs]][good]
            return dict(valid=True,pose=np.eye(4),inliers=int(good.sum()),reference_initialized=True)
        pairs=matches(self.descriptors,desc)
        if len(pairs)<25:return {'valid':False,'reason':'Background relocalization unavailable'}
        pixels=np.array([key[m.trainIdx].pt for m in pairs]);world=self.world[[m.queryIdx for m in pairs]]
        fit=solve_camera(world,pixels,self.stereo)
        if (not fit['valid'] or fit['median_inlier_residual_px']>2 or
            fit['split_fit_camera_position_disagreement_m'] is None or fit['split_fit_camera_position_disagreement_m']>.04):
            return {'valid':False,'reason':'Background PnP repeatability screen failed'}
        return dict(valid=True,pose=pose(fit['R_cam_from_reference'],fit['t_cam_from_reference_m']),
                    inliers=fit['inliers'],rms_scope='RANSAC fit diagnostic, not independent truth',
                    median_inlier_residual_px=fit['median_inlier_residual_px'])


def contact_features(data):
    raw=data['raw_glove'];times=np.array([r['t_s'] for r in raw]);names=['thumb','index','middle','ring','pinky']
    if not raw:return [dict(valid=False,active=False,grasp=False,changed=True,source_t_s=None) for _ in data['computed']['frames']]
    values=np.array([[float((r.get('finger_scores') or {}).get(k,0)) for k in names] for r in raw])
    baseline=np.array([bool(r.get('baseline_ready')) for r in raw]);opposing=(values[:,0]>=6)&(values[:,1:].max(axis=1)>=6)&baseline
    # Preserve transitions between 5 Hz analysis frames; an intervening release
    # must invalidate an attachment even when both endpoint samples look alike.
    run_start=np.full(len(raw),np.nan);breaks=np.zeros(len(raw),int)
    for i,t in enumerate(times):
        gap=i>0 and t-times[i-1]>.03
        edge=i>0 and opposing[i]!=opposing[i-1]
        changed=i>0 and np.linalg.norm(values[i]-values[i-1])/(20+np.linalg.norm(values[i-1]))>.5
        breaks[i]=(breaks[i-1] if i else 0)+int(gap or edge or changed or not baseline[i])
        if opposing[i]:run_start[i]=run_start[i-1] if i and opposing[i-1] and not gap else t
    previous=None;previous_raw=None;output=[]
    for frame in data['computed']['frames']:
        t=frame['t_s'];a,b=np.searchsorted(times,[t-.12,t],side='right');sample=raw[b-1] if b else None
        valid=bool(b>a and baseline[a:b].all() and t-times[b-1]<=.03)
        score=np.median(values[a:b],axis=0) if valid else np.zeros(5)
        active=bool(valid and np.max(score)>=6)
        grasp=bool(valid and score[0]>=6 and np.max(score[1:])>=6 and opposing[b-1] and t-run_start[b-1]>=.12)
        change=1. if previous is None else float(np.linalg.norm(score-previous)/(20+np.linalg.norm(previous)))
        changed=bool(not valid or change>.5 or previous_raw is not None and breaks[b-1]>breaks[previous_raw])
        output.append(dict(valid=valid,active=active,grasp=grasp,
            changed=changed,relative_score_change=change,scores=score.tolist(),source_t_s=float(times[b-1]) if b else None,
            object_specific=False,slip_measured=False,force_units=False))
        previous=score if valid else None;previous_raw=b-1 if valid else None
    return output


def tag_carrier(frame):
    options=[m for m in frame.get('markers',[]) if m['id']==1 and m.get('corner_rms_px',99)<=2.5 and 0 in m.get('views',[])]
    detections=frame.get('marker_detections',[[],[]])[0]
    if sum(m.get('id')==1 for m in detections)>1 or len(options)!=1:return None
    m=options[0];return dict(id=1,observed=True,pose=pose(m['rotation_cam_from_marker'],m['translation_cam_m']),qualified=False)


def plane_input(frame):
    p=frame.get('support_surface') or {}
    if not p.get('available'):return None
    n=np.array(p.get('normal_cam0',[0,0,0]),float);a=p.get('anchor_cam0_m')
    if a is None or np.linalg.norm(n)<.9:return None
    return dict(normal=n.tolist(),offset=float(-n@a),qualified=False,source='Existing visible-plane candidate; table identity unverified')


def automatic_cup(image,camera,tracker,carrier,shape,table,background,touch,identity_age):
    # A nearby ellipse is not instance recognition. Require an existing
    # interaction/support prediction and a recent independently associated seed.
    if camera is None or identity_age is None or identity_age>.8:return None
    prediction=None
    if (tracker.anchor is not None and tracker.anchor_count>=2 and carrier is not None and
        touch.get('valid') and touch.get('grasp') and not touch.get('changed')):
        prediction=carrier['pose']@tracker.anchor['pose']
    elif (tracker.static and tracker.world_pose is not None and background.get('valid') and
          touch.get('valid') and not touch.get('active')):
        prediction=background['pose']@tracker.world_pose
    if prediction is None:return None
    seed=project([prediction[:3,3]+prediction[:3,2]*shape['height_m']/2],camera)[0]
    choices=[]
    for e in ellipse_candidates(image,use_legacy_roi=False):
        distance=np.linalg.norm(e['center']-seed)
        if distance>12:continue
        if prediction is not None and tracker.last_visual is not None:
            projected_radius=camera['K'][0]*.5*shape['radius_top_m']/prediction[2,3]
            if not .8<max(e['axes'])/(2*projected_radius)<1.2:continue
        choices.append((distance+e['error']*8,e))
    choices.sort(key=lambda x:x[0])
    # Duplicate edge contours are not independent competing objects.
    if len(choices)>1 and choices[1][0]-choices[0][0]<8 and np.linalg.norm(choices[0][1]['center']-choices[1][1]['center'])>8:return None
    if not choices:return None
    ellipse=choices[0][1]
    hint=prediction[:3,2] if prediction is not None else np.array(table['normal'] if table else [0,-.8,-.6])
    rim,axis,error=circle_pose(ellipse,camera,hint,radius=shape['radius_top_m']);center=rim-axis*shape['height_m']/2
    if error>1.5 or not .18<center[2]<1.2:return None
    if np.linalg.norm(center-prediction[:3,3])>.025 or axis@prediction[:3,2]<np.cos(np.deg2rad(25)):return None
    return dict(pose=axis_pose(center,axis),uncertainty_m=.04,source='Automatic short-gap rim candidate with existing instance/interaction anchor; tilt unverified')


def associated_component(frame,carrier,previous=None):
    if carrier is None:return None
    candidates=[]
    for obj in frame.get('components',[]):
        vertices=np.array(obj.get('vertices_cam0_m',[]))
        if vertices.shape!=(8,3):continue
        center=vertices.mean(0);size=np.ptp(vertices,axis=0)
        if not(.015<min(size) and max(size)<.25):continue
        distance=np.linalg.norm(center-(previous[:3,3] if previous is not None else carrier['pose'][:3,3]))
        if distance<.22:candidates.append((distance,center,size))
    candidates.sort(key=lambda x:x[0])
    if not candidates or len(candidates)>1 and candidates[1][0]-candidates[0][0]<.04:return None
    return candidates[0]


def compute(directory,progress=lambda *args:None):
    sid=directory.name;revision=fingerprint(directory);started=time.monotonic();data=load_data(sid)
    profile=read(CONFIG,{}).get('sessions',{}).get(sid,{})
    prior=read(_data_root.join(ROOT, profile['reviewed_observations'])) if profile.get('reviewed_observations') else None
    if prior and (prior['session']!=sid or prior['source_revision']!=data.get('cache_revision')):prior=None
    shape={k:v for k,v in profile.items() if k!='reviewed_observations'} if profile else None
    seed=(data.get('tactile_object_model') or {}).get('visual_reference')
    if shape is None and seed:
        shape=dict(kind='cup',**{k:seed[k] for k in ['radius_top_m','radius_bottom_m','height_m','wall_m']},source='This recording existing visual/size prior')
    stereo,cameras=geometry(directory,(data.get('depth_scene_review') or {}).get('calibration'));background=BackgroundCamera(stereo)
    touches=contact_features(data);frames=data['computed']['frames'];depth=(data.get('depth_scene_review') or {}).get('frames',[])
    reviewed={r['index']:r for r in prior['review']['cup_observations']} if prior else {}
    reviewed_tables={r['index']:r for r in prior['review']['table_observations']} if prior else {}
    rejected=set(prior['review'].get('rejected_ellipse_frames',[])) if prior else set()
    tracker=RigidTracker(shape) if shape else None;output=[];counters=Counter();last_plane_world=None;identity_t=None
    for i,frame in enumerate(frames):
        images=[decode(value) for value in data['images'][i]]
        if any(im is None for im in images):raise ValueError(f'Cannot decode session frame {i}')
        carrier=tag_carrier(frame);camera=background.step(images,frame);source=depth[i] if i<len(depth) else {}
        table=plane_input(source)
        if i in reviewed_tables:
            p=reviewed_tables[i];table=dict(normal=p['normal'],offset=p['offset'],qualified=False,source='Preserved screened depth-table candidate')
        if table and camera.get('valid'):
            cm=camera['pose'];n=np.array(table['normal']);last_plane_world=(cm[:3,:3].T@n,float(table['offset']+n@cm[:3,3]))
        if table is None and last_plane_world is not None and camera.get('valid'):
            cm=camera['pose'];n=cm[:3,:3]@last_plane_world[0];table=dict(normal=n.tolist(),offset=float(last_plane_world[1]-n@cm[:3,3]),qualified=False,source='Reference plane reprojected by background camera; persistent-table hypothesis')
        observation=None;component=associated_component(source,carrier,tracker.cam_pose if tracker else None)
        if tracker is None and component is not None:
            shape=dict(kind='box_proxy',size_m=component[2].tolist(),source='First uniquely associated visible-depth extent, frozen; incomplete shape and object identity unverified')
            tracker=RigidTracker(shape)
        if tracker is not None:
            old=frame.get('cup_fit_before_static_window') or frame.get('cup_fit')
            if i in reviewed:
                r=reviewed[i];observation=dict(pose=axis_pose(r['center'],r['axis']),source='Preserved same-session reviewed rim candidate',uncertainty_m=.03)
                identity_t=frame['t_s']
            elif old and old.get('fit_screen_pass') and not old.get('uses_offline_window') and shape['kind']=='cup':
                observation=dict(pose=axis_pose(old['centre_cam0_m'],old['axis_cam0']),source='Existing same-session visual candidate',uncertainty_m=.035)
                identity_t=frame['t_s']
            elif shape['kind']=='cup' and i not in rejected:
                observation=automatic_cup(images[0],cameras[0] if cameras else None,tracker,carrier,shape,table,camera,touches[i],None if identity_t is None else frame['t_s']-identity_t)
            elif shape['kind']=='box_proxy' and component is not None:
                observation=dict(pose=pose(np.eye(3),component[1]),source='Associated depth centroid; fixed box proxy, orientation unobserved',uncertainty_m=.06)
            state=tracker.step(frame['t_s'],visual=observation,carrier=carrier,camera=camera,touch=touches[i],table=table)
        else:state=dict(t_s=frame['t_s'],available=False,pose_current_assumed=False,mode='uninitialized',reason='No unambiguous same-instance geometry/pose anchor',rigid=True,scale=1.,pose_cam0=None,qualified=False,eligible_for_training=False,touch=touches[i])
        camera_record={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in camera.items()}
        state.update(index=i,camera=camera_record,table=table);output.append(state);counters[state['mode']]+=1
        if camera.get('valid'):counters['camera_pose_candidates']+=1
        if i%10==0 or i==len(frames)-1:
            progress('rigid_constraints',i+1,len(frames));write(BASE/sid/'progress.json',dict(session=sid,source_revision=revision,completed=i+1,total=len(frames),state='running'))
    if fingerprint(directory)!=revision:raise ValueError('Source changed during rigid-state computation; retry selected session')
    report=dict(schema=VERSION,session=sid,source_revision=revision,replay_revision=data.get('cache_revision'),
        duration_s=data['duration_s'],frames=output,shape=shape or dict(kind='unknown_rigid'),
        shape_hash=tracker.shape_hash if tracker else None,vertices_object_m=tracker.vertices.tolist() if tracker else [],
        summary=dict(total=len(output),**counters),uses_future_observations=False,source_observations_may_have_offline_preprocessing=True,
        runtime=dict(llm_calls=0,frame_annotation_required=False,seconds=round(time.monotonic()-started,3),engine='Local OpenCV/SciPy; per-session cached inputs'),
        observation_provenance=dict(preserved_reviewed_rim_count=len(reviewed),preserved_rejected_frames=sorted(rejected),
            automatic_observations=sum(s['reason'].startswith(('Automatic','Associated')) for s in output),
            camera_geometry_source=stereo.source if stereo else None),
        qualified=False,eligible_for_training=False,new_physics_steps=0,new_training_updates=0,
        limitations=['Background pose/plane are screened candidates, not independently measured world coordinates',
          'No-slip and no-external-force are conditional priors; unchanged touch is not proof',
          'Missing anchor stays unknown; last-pose ghost is not an immobile-object observation',
          'Unknown objects use a fixed visible-depth proxy only; no cross-session cup-dimension assumption'])
    write(BASE/sid/'report.json',report)
    path=BASE/sid/'report.js';tmp=path.with_suffix('.js.partial');tmp.write_text('window.receiveRigidTimeline('+json.dumps(sid)+','+json.dumps(report,separators=(',',':'))+');\n',encoding='utf-8');tmp.replace(path)
    write(BASE/sid/'progress.json',dict(session=sid,source_revision=revision,completed=len(frames),total=len(frames),state='complete'))
    progress('complete',len(frames),len(frames));return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('session');args=parser.parse_args()
    import re
    if not re.fullmatch(r'\d{8}-\d{6}-[a-z0-9]+',args.session):raise ValueError('Invalid session ID')
    directory=_data_root.data_workspace()/'outputs/capture-station/sessions'/args.session
    existing=read(BASE/args.session/'report.json')
    if existing and existing['source_revision']==fingerprint(directory):print(json.dumps(dict(reused=True,summary=existing['summary'])))
    else:
        result=compute(directory);print(json.dumps(dict(reused=False,summary=result['summary'],runtime=result['runtime'])))
