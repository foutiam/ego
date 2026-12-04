"""Source-only stereo registration; keep recorded SDK articulation immutable."""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'code'), str(ROOT/'scripts')]
OUT = _data_root.data_workspace()/'outputs/whitecup-camera-registration-20261022'
SOURCE = _data_root.data_workspace()/'outputs/retarget-whitecup-human-grounded-20261022/source'
SENSORS = _data_root.data_workspace()/'outputs/retarget-human-contact-20261020/human/native-sensors.npz'
CONFIG = ROOT/'configs/depth-vla-whitecup-camera-registration-20261022.json'
TIPS = [4, 9, 14, 19, 24]
CHAINS = [[0,1,2,3,4],[0,5,6,7,8,9],[0,10,11,12,13,14],[0,15,16,17,18,19],[0,20,21,22,23,24]]
COLORS = [(80,130,250),(255,170,70),(160,215,100),(230,160,200),(70,215,245)]


def read(path): return json.loads(Path(path).read_text(encoding='utf8'))
def write(path, obj): Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf8')


def charge(kind, count=1):
    config = read(CONFIG)
    if config['status'] != 'AUTHORIZED_RUNNING' or datetime.now(timezone.utc) > datetime.fromisoformat(config['close_utc']):
        raise RuntimeError('Source registration package closed')
    path = OUT/'state/ledger.jsonl'
    previous = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    used = sum(r.get(kind, 0) for r in previous)
    if used + count > config['budget'][kind]: raise RuntimeError('Source registration cap: '+kind)
    with path.open('a', encoding='utf8') as f:
        f.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(), **{kind: count}))+'\n')


class Cameras:
    def __init__(self):
        from cupchain_human_grounded_geometry import cameras
        cams, _, self.r10, self.t10 = cameras()
        self.K = [np.asarray(c.K, float).reshape(3,3) for c in cams]
        self.D = [np.asarray(c.D, float) for c in cams]

    def project(self, xyz, eye=0):
        points = np.asarray(xyz, float)
        if eye: points = points @ self.r10.T + self.t10
        return cv2.fisheye.projectPoints(points[None], np.zeros(3), np.zeros(3), self.K[eye], self.D[eye])[0].reshape(-1,2)

    def triangulate(self, pixels):
        rays = [cv2.fisheye.undistortPoints(p[:,None], k, d).reshape(-1,2) for p,k,d in zip(pixels,self.K,self.D)]
        h = cv2.triangulatePoints(np.c_[np.eye(3),np.zeros(3)], np.c_[self.r10,self.t10], rays[0].T, rays[1].T)
        xyz = (h[:3]/h[3]).T
        return xyz, [np.linalg.norm(self.project(xyz,eye)-pixels[eye],axis=1) for eye in (0,1)]


def rigid(source, target):
    u, _, vt = np.linalg.svd((source-source.mean(0)).T @ (target-target.mean(0)))
    r = vt.T @ np.diag([1,1,np.linalg.det(vt.T@u.T)]) @ u.T
    return r, target.mean(0)-r@source.mean(0)


def track_seed():
    path = OUT/'tracked-pad-proxies.json'
    if path.exists(): return read(path)
    native = read(SOURCE/'native/frames.json')['rows']; seed = read(OUT/'named-pad-seed.json')
    all_records = []
    for eye in (0,1):
        sequence = sorted([r for r in native if r['parent']=='hand_identity-1' and r['camera']==eye], key=lambda r:r['time_s'])
        sequence = sequence[min(range(len(sequence)),key=lambda i:abs(sequence[i]['time_s']-seed['time_s'])):]
        points = np.asarray(seed['pixels'][eye],np.float32).reshape(-1,1,2); valid=np.ones(5,bool); old=None
        records=[]
        for index,row in enumerate(sequence):
            charge('image_tracking_frames')
            image=cv2.imread(str(_data_root.join(ROOT, row['path']))); gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            if old is not None:
                new,status,_=cv2.calcOpticalFlowPyrLK(old,gray,points,None,winSize=(25,25),maxLevel=3,
                    criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
                if new is None: break
                back,reverse,_=cv2.calcOpticalFlowPyrLK(gray,old,new,None,winSize=(25,25),maxLevel=3)
                if back is None: break
                valid &= (status.ravel()>0)&(reverse.ravel()>0)&(np.linalg.norm(back-points,axis=2).ravel()<1.2)
                valid &= np.linalg.norm(new-points,axis=2).ravel()<45
                points=new
            hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
            for i,p in enumerate(points[:,0]):
                x,y=np.rint(p).astype(int)
                if not(4<=x<956 and 4<=y<536):valid[i]=False;continue
                area=hsv[y-2:y+3,x-2:x+3]
                if np.mean((area[:,:,1]<125)&(area[:,:,2]>130))<.35: valid[i]=False
            records.append(dict(**row,pixels=points[:,0].tolist(),valid=valid.tolist(),track_index=index,
                                origin='Fixed named surface seed plus forward-backward KLT; no model-guided renaming/reacquisition'))
            old=gray
            if valid.sum()<3: break
        all_records.append(records)
    result=dict(eyes=all_records,seed=seed,not_anatomical_joint_ground_truth=True)
    write(path,result);return result


def fit_mount():
    target=OUT/'mount-fit.json'
    if target.exists():return read(target)
    cam=Cameras();tracks=track_seed();seed=tracks['seed']
    with np.load(SENSORS,allow_pickle=False)as z:times=z['pose_available_s'];allxyz=z['pose_xyz_m'].copy()
    markers=[r for r in read(SOURCE/'marker-motion.json')['rows'] if r['camera']==0]
    marker_by_id={r['device_ns']:r for r in markers}
    observed,epipolar=cam.triangulate([np.array(p)for p in seed['pixels']])
    i=int(np.clip(np.searchsorted(times,seed['time_s'],side='right')-1,0,len(times)-1));local=allxyz[i,TIPS].astype(float)
    r,t=rigid(local,observed)
    charge('CPU_registration_solves')
    sol=least_squares(lambda q:np.concatenate([(cam.project(local@Rotation.from_rotvec(q[:3]).as_matrix().T+q[3:],eye)-seed['pixels'][eye]).ravel()for eye in(0,1)]),np.r_[Rotation.from_matrix(r).as_rotvec(),t],loss='soft_l1',f_scale=3)
    reference=min(markers,key=lambda r:abs(r['time_s']-seed['time_s']))['palm_marker'];rt=np.array(reference['rotation']);tt=np.array(reference['position_cam_m'])
    start=np.r_[Rotation.from_matrix(rt.T@Rotation.from_rotvec(sol.x[:3]).as_matrix()).as_rotvec(),rt.T@(sol.x[3:]-tt)]
    samples=[]
    for index,row in enumerate(tracks['eyes'][0]):
        marker=marker_by_id[row['device_ns']]['palm_marker']
        if marker is None or sum(row['valid'])<3:continue
        counterpart=min(tracks['eyes'][1],key=lambda r:abs(r['time_s']-row['time_s']))
        if abs(counterpart['time_s']-row['time_s'])>.04:continue
        p=int(np.clip(np.searchsorted(times,row['time_s'],side='right')-1,0,len(times)-1))
        samples.append(dict(source=row,check=counterpart,xyz=allxyz[p].astype(float),marker=marker,split='check'if index%3==2 else'fit'))
    def residual(q):
        rw=Rotation.from_rotvec(q[:3]).as_matrix();tw=q[3:];errors=[]
        for row in samples:
            if row['split']!='fit':continue
            marker=row['marker'];r=np.array(marker['rotation']);t=np.array(marker['position_cam_m']);xyz=(row['xyz'][TIPS]@rw.T+tw)@r.T+t
            valid=np.array(row['source']['valid']);errors.extend((cam.project(xyz)[valid]-np.asarray(row['source']['pixels'])[valid]).ravel())
        return errors
    charge('CPU_registration_solves')
    fit=least_squares(residual,start,loss='soft_l1',f_scale=3,max_nfev=250)
    rw=Rotation.from_rotvec(fit.x[:3]).as_matrix();tw=fit.x[3:];evaluated=[];panels=[]
    for row in samples:
        marker=row['marker'];r=np.array(marker['rotation']);t=np.array(marker['position_cam_m']);xyz=(row['xyz']@rw.T+tw)@r.T+t
        record=dict(time_s=row['source']['time_s'],split=row['split'],errors_px=[],valid=[],marker_pose=marker)
        for eye in(0,1):
            record['errors_px'].append(np.linalg.norm(cam.project(xyz[TIPS],eye)-np.asarray(row[['source','check'][eye]]['pixels']),axis=1).tolist())
            record['valid'].append(row[['source','check'][eye]]['valid'])
        evaluated.append(record)
        if len(panels)<9 and row['source']['track_index']%3==0:
            pair=[]
            for eye in(0,1):
                image=cv2.imread(str(_data_root.join(ROOT, row)[['source','check'][eye]]['path']));uv=cam.project(xyz,eye)
                for color,chain in zip(COLORS,CHAINS):cv2.polylines(image,[np.int32(uv[chain])],False,color,2)
                for p in row[['source','check'][eye]]['pixels']:cv2.circle(image,tuple(np.int32(p)),4,(0,0,255),1)
                cv2.putText(image,f'{row["source"]["time_s"]:.3f} {row["split"]} cam{eye}',(230,210),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,255),1);pair.append(image[210:460,230:550])
            panels.append(np.concatenate(pair,axis=1))
    metrics={}
    for eye,split in[(0,'fit'),(0,'check'),(1,'all')]:
        values=[v for row in evaluated if split=='all'or row['split']==split for v,ok in zip(row['errors_px'][eye],row['valid'][eye])if ok]
        metrics[f'cam{eye}_{split}']=dict(n=len(values),median_px=float(np.median(values)),point_rms_px=float(np.sqrt(np.mean(np.square(values)))),max_px=float(max(values)))if values else None
    result=dict(rotation_marker_from_wrist=rw.tolist(),translation_marker_from_wrist_m=tw.tolist(),metrics=metrics,samples=evaluated,
        seed_stereo_reprojection_px=[x.tolist()for x in epipolar],seed_pairdistance_difference_mm=(1000*(np.linalg.norm(observed[:,None]-observed[None],axis=2)-np.linalg.norm(local[:,None]-local[None],axis=2))).tolist(),
        fit_eyes=[0],check_eye=1,original_SDK_articulation_unchanged=True,proxies_not_anatomical_truth=True,
        exact_physical_time_offset_qualified=False,source='New named openhand surfaces, tracked without model-guided relabelling')
    write(target,result)
    if panels:cv2.imwrite(str(OUT/'mount-stereo-overlay.jpg'),np.concatenate(panels,axis=0))
    print('MOUNT_FIT',json.dumps(metrics),flush=True)
    return result


def fit_clock_grid():
    """Separate kinematic clock offset from a constant six-DOF mounting transform."""
    path=OUT/'mount-clock-development.json'
    if path.exists():return read(path)
    cam=Cameras();tracks=track_seed();initial=fit_mount()
    with np.load(SENSORS,allow_pickle=False)as z:times=z['pose_available_s'];poses=z['pose_xyz_m'].copy()
    marker_index={r['device_ns']:r for r in read(SOURCE/'marker-motion.json')['rows'] if r['camera']==0}
    samples=[]
    for index,row in enumerate(tracks['eyes'][0]):
        marker=marker_index[row['device_ns']]['palm_marker']
        if not marker:continue
        other=min(tracks['eyes'][1],key=lambda x:abs(x['time_s']-row['time_s']))
        if abs(other['time_s']-row['time_s'])>.04:continue
        samples.append(dict(time=row['time_s'],marker=marker,eyes=[row,other],development=index%3==2))
    start=np.r_[Rotation.from_matrix(initial['rotation_marker_from_wrist']).as_rotvec(),initial['translation_marker_from_wrist_m']]
    candidates=[]
    for lag in np.arange(-1.2,1.201,.05):
        prepared=[]
        for row in samples:
            index=int(np.clip(np.searchsorted(times,row['time']+lag,side='right')-1,0,len(times)-1))
            prepared.append(dict(row,xyz=poses[index,TIPS].astype(float)))
        def errors(q,development=False):
            rw=Rotation.from_rotvec(q[:3]).as_matrix();out=[]
            for row in prepared:
                if row['development']!=development:continue
                r=np.array(row['marker']['rotation']);t=np.array(row['marker']['position_cam_m']);xyz=(row['xyz']@rw.T+q[3:])@r.T+t
                for eye in(0,1):
                    valid=np.array(row['eyes'][eye]['valid']);out.extend((cam.project(xyz,eye)[valid]-np.asarray(row['eyes'][eye]['pixels'])[valid]).ravel())
            return np.array(out)
        charge('CPU_registration_solves')
        fit=least_squares(errors,start,loss='soft_l1',f_scale=3,max_nfev=70)
        train=errors(fit.x).reshape(-1,2);dev=errors(fit.x,True).reshape(-1,2)
        candidates.append(dict(lag_s=float(lag),parameters=fit.x.tolist(),train_point_rms_px=float(np.sqrt(np.mean(np.sum(train**2,axis=1)))),
            dev_point_rms_px=float(np.sqrt(np.mean(np.sum(dev**2,axis=1)))),dev_median_px=float(np.median(np.linalg.norm(dev,axis=1)))))
    best=min(candidates,key=lambda x:x['dev_point_rms_px'])
    result=dict(best=best,candidates=candidates,frames=len(samples),fit_eyes=[0,1],
        time_offset_is_kinematic_image_alignment_not_physical_pressure_calibration=True,
        existing_seed_track_frames_are_development_not_blind_test=True,original_SDK_articulation_unchanged=True)
    write(path,result);print('MOUNT_CLOCK_DEVELOPMENT',best,flush=True);return result


def glove_masks():
    """Reuse the pinned glove segmenter on a fixed, bounded set of source anchors."""
    path=OUT/'glove-masks.json'
    if path.exists():return read(path)
    from retarget_hand_auto_masks import GloveSegmenter,automatic_prompt
    config=read(ROOT/'configs/retarget-hand-tracking.json');cam=Cameras();mount=fit_mount()
    rw=np.array(mount['rotation_marker_from_wrist']);tw=np.array(mount['translation_marker_from_wrist_m'])
    native=read(SOURCE/'marker-motion.json')['rows'];markers={(r['camera'],r['device_ns']):r for r in native}
    with np.load(SENSORS,allow_pickle=False)as z:pt=z['pose_available_s'];poses=z['pose_xyz_m'].copy()
    candidates=[]
    parents=['hand_identity-1']+sorted({r['parent']for r in native if r['parent']!='hand_identity-1'})
    for parent in parents:
        available=sorted([r for r in native if r['parent']==parent and r['camera']==0 and r['palm_marker']],key=lambda r:r['time_s'])
        if not available:continue
        fractions=np.linspace(0,1,8) if parent=='hand_identity-1' else [.05,.35,.65,.95]
        for fraction in fractions:
            row=available[int(round(fraction*(len(available)-1)))];pair=[row,min([r for r in native if r['camera']==1 and r['parent']==parent],key=lambda r:abs(r['time_s']-row['time_s']))]
            marker=row['palm_marker'];rt=np.array(marker['rotation']);tt=np.array(marker['position_cam_m']);i=int(np.searchsorted(pt,row['time_s'],side='right')-1)
            xyz=(poses[i]@rw.T+tw)@rt.T+tt;palm=xyz[[0,6,11,16,21]].mean(0)
            for eye,record in enumerate(pair):candidates.append(dict(parent=parent,eye=eye,record=record,palm=palm.tolist(),xyz=xyz.tolist(),pose_index=i))
    segmenter=GloveSegmenter(config);results=[];(OUT/'masks').mkdir(exist_ok=True)
    for index,item in enumerate(candidates):
        identity=f'{item["parent"]}-{item["record"]["device_ns"]}-eye{item["eye"]}'
        cache=OUT/'masks'/(identity+'.json')
        if cache.exists():results.append(read(cache));continue
        image=cv2.imread(str(_data_root.join(ROOT, item['record']['path'])));eye=item['eye'];hint=cam.project(np.array(item['palm'])[None],eye)[0]
        prompt=automatic_prompt(image,item['record']['tags'],config,hint)
        if prompt is None:
            write(cache,dict(id=identity,parent=item['parent'],eye=eye,record=item['record'],pose_index=item['pose_index'],available=False,reason='No unambiguous gray-glove prompt'));results.append(read(cache));continue
        charge('optional_segmentation_frames');seg=segmenter.infer(image,prompt)
        result=dict(id=identity,parent=item['parent'],eye=eye,record=item['record'],pose_index=item['pose_index'],available=seg is not None)
        if seg is not None:
            mask,quality=seg;maskpath=OUT/'masks'/(identity+'.png');cv2.imwrite(str(maskpath),mask.astype(np.uint8)*255)
            result.update(mask=_data_root.rel(maskpath, ROOT).as_posix(),quality=quality)
            preview=image.copy();preview[mask]=(.55*preview[mask]+.45*np.array([160,220,80])).astype(np.uint8)
            cv2.imwrite(str(OUT/'masks'/(identity+'-review.jpg')),preview)
        else:result['reason']='Pinned mask rejected association checks'
        write(cache,result);results.append(result)
        print('GLOVE_MASK',index+1,len(candidates),result['available'],flush=True)
    result=dict(rows=results,positive_masks=sum(r['available']for r in results),attempted=len(candidates),
        prompt_uses_marker_plus_fitted_palm_not_wrong_signed_standoff=True,model='Existing pinned SAM2.1tiny and automatic gray-glove association',
        masks_are_visibility_candidates_not_anatomical_truth=True)
    write(path,result);return result


def fit_glove_envelope():
    """Rigid visual correction with observed tag rotation and immutable local SDK."""
    path=OUT/'envelope-fit.json'
    if path.exists():return read(path)
    from scipy.ndimage import map_coordinates
    from scipy.spatial import cKDTree
    from retarget_hand_mask_fit import surface_points
    masks=glove_masks();cam=Cameras();initial=fit_mount()
    rw0=np.array(initial['rotation_marker_from_wrist']);tw0=np.array(initial['translation_marker_from_wrist_m'])
    native=read(SOURCE/'marker-motion.json')['rows'];primary={r['device_ns']:r for r in native if r['camera']==0}
    with np.load(SENSORS,allow_pickle=False)as z:poses=z['pose_xyz_m'].copy()
    grouped={}
    for record in masks['rows']:
        if not record['available']:continue
        row0=min([r for r in primary.values()if r['parent']==record['parent']and r['palm_marker']],key=lambda r:abs(r['time_s']-record['record']['time_s']))
        key=row0['device_ns']
        if key not in grouped:grouped[key]=dict(source=row0,local=poses[record['pose_index']].astype(float),views=[])
        mask=cv2.imread(str(_data_root.join(ROOT, record['mask'])),0)>0;ys,xs=np.where(mask);ids=np.linspace(0,len(xs)-1,min(160,len(xs))).astype(int)
        tagmask=np.zeros(mask.shape,np.uint8)
        for tag in record['record']['tags']:cv2.fillConvexPoly(tagmask,np.int32(tag['corners_px']),1)
        tagmask=cv2.dilate(tagmask,np.ones((5,5),np.uint8))>0
        grouped[key]['views'].append(dict(eye=record['eye'],record=record['record'],mask=mask,
            distance=cv2.distanceTransform((~mask).astype(np.uint8),cv2.DIST_L2,3),pixels=np.c_[xs[ids],ys[ids]],tagmask=tagmask))
    samples=list(grouped.values())
    for row in samples:row['surface']=surface_points(row['local'])
    def transform(row,q):
        r=np.array(row['source']['palm_marker']['rotation']);t=np.array(row['source']['palm_marker']['position_cam_m'])
        rw=rw0@Rotation.from_rotvec(q[:3]).as_matrix();tw=tw0+q[3:]
        return r@rw,r@tw+t
    def values(row,q,full=False):
        r,t=transform(row,q);xyz=row['surface']@r.T+t;parts=[];metrics=[]
        for view in row['views']:
            uv=cam.project(xyz,view['eye']);near=np.rint(uv).astype(int);inside=(near[:,0]>=0)&(near[:,0]<960)&(near[:,1]>=0)&(near[:,1]<540)
            ignored=np.ones(len(uv),bool);ignored[inside]=view['tagmask'][near[inside,1],near[inside,0]]
            forward=map_coordinates(view['distance'],[uv[:,1],uv[:,0]],order=1,mode='constant',cval=0)
            usable=inside&~ignored;reverse=cKDTree(uv).query(view['pixels'])[0]
            parts.extend([np.where(usable,forward,0)*.5,reverse])
            metrics.append(dict(eye=view['eye'],forward_mean_px=float(np.mean(forward[usable]))if usable.any()else None,
                                reverse_mean_px=float(np.mean(reverse)),visible_surface_samples=int(usable.sum())))
        return metrics if full else np.concatenate(parts)
    low=np.r_[[-.35]*3,[-.04]*3];high=-low
    training=[row for i,row in enumerate(samples)if row['source']['parent']=='hand_identity-1'and i%3!=2]
    charge('CPU_registration_solves')
    fit=least_squares(lambda q:np.r_[np.concatenate([values(row,q)for row in training]),q[:3]/.2,q[3:]/.03],np.zeros(6),bounds=(low,high),loss='soft_l1',f_scale=3,max_nfev=120)
    shared=fit.x;rows=[];previous={};preview=[]
    for index,row in enumerate(samples):
        parent=row['source']['parent'];start=previous.get(parent,shared);bounds=(np.maximum(low,shared-np.r_[[.20]*3,[.025]*3]),np.minimum(high,shared+np.r_[[.20]*3,[.025]*3]))
        charge('CPU_registration_solves')
        local=least_squares(lambda q:np.r_[values(row,q),(q[:3]-shared[:3])/.15*2,(q[3:]-shared[3:])/.02*2,(q-start)/np.r_[[.2]*3,[.025]*3]],
            np.clip(start,bounds[0]+1e-8,bounds[1]-1e-8),bounds=bounds,loss='soft_l1',f_scale=3,max_nfev=65)
        previous[parent]=local.x;r,t=transform(row,local.x);metrics=values(row,local.x,True)
        result=dict(parent=parent,time_s=row['source']['time_s'],device_ns=row['source']['device_ns'],parameters=local.x.tolist(),
                    rotation_cam_from_wrist=r.tolist(),translation_cam_from_wrist_m=t.tolist(),metrics=metrics,
                    original_SDK_articulation_unchanged=True,source='Observedtag plus sameframe stereo glove-envelope rigid localization',
                    display_eligible=all(m['forward_mean_px'] is not None and m['forward_mean_px']<=10 and m['reverse_mean_px']<=14 for m in metrics),
                    independent_anatomical_accuracy_qualified=False)
        rows.append(result)
        if parent=='normal-1' or index<4:
            panels=[]
            for view in row['views']:
                im=cv2.imread(str(_data_root.join(ROOT, view['record']['path'])));uv=cam.project(row['local']@r.T+t,view['eye'])
                for color,chain in zip(COLORS,CHAINS):cv2.polylines(im,[np.int32(uv[chain])],False,color,2)
                cv2.putText(im,f'{parent} {result["time_s"]:.3f} cam{view["eye"]}',(220,215),0,.5,(0,255,255),1);panels.append(im[220:500,190:600])
            if len(panels)==2:preview.append(np.concatenate(panels,axis=1))
        print('ENVELOPE_FIT',index+1,len(samples),parent,result['display_eligible'],flush=True)
    result=dict(shared_parameters=shared.tolist(),rotation_marker_from_wrist=(rw0@Rotation.from_rotvec(shared[:3]).as_matrix()).tolist(),
        translation_marker_from_wrist_m=(tw0+shared[3:]).tolist(),anchors=rows,
        original_SDK_articulation_unchanged=True,mask_losses_are_not_independent_accuracy=True,
        source_clock_lag_s=0.,boundary_clock_grid_candidate_rejected=True)
    write(path,result)
    if preview:cv2.imwrite(str(OUT/'envelope-stereo-overlay.jpg'),np.concatenate(preview,axis=0))
    return result


if __name__=='__main__':
    if '--envelope' in sys.argv:fit_glove_envelope()
    elif '--clock' in sys.argv:fit_clock_grid()
    else:fit_mount()
