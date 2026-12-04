"""Shared fixed-shape visual/contact estimator; no recording/frame-specific rules.

Raw pressure and observed hand-marker motion supply conditional, soft motion
priors. They never measure object identity, contact points, force, or cup pose.
The batch result is explicitly offline; the forward comparator consumes only
the current and preceding observations. No existing object trajectory is a loss
target. An optional first-frame pose is numerical initialization only.
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
from pathlib import Path
import time
import numpy as np
import cv2
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation, Slerp
from ego_capture import hand_openxr_tracking as projection

METHOD_ID = 'shared-contact-visual-v1'
PROJECT = Path(__file__).resolve().parents[4]


class NoVisualInitialization(ValueError):
    """No same-frame observation supports an initial object hypothesis."""


def unit(x):
    x=np.asarray(x,float);return x/max(1e-12,float(np.linalg.norm(x)))


def _path(x):
    p=Path(x);return p if p.is_absolute() else _data_root.join(PROJECT, p)


def _edge_distance(points,polygon,signed=False):
    points=np.asarray(points,float);e=np.roll(polygon,-1,axis=0)-polygon
    d=points[:,None]-polygon;u=np.clip(np.sum(d*e,axis=2)/np.maximum(np.sum(e*e,axis=1),1e-12),0,1)
    r=np.linalg.norm(d-u[:,:,None]*e,axis=2).min(1)
    if signed:
        cross=e[None,:,0]*d[:,:,1]-e[None,:,1]*d[:,:,0]
        r=np.where((cross>=-1e-6).all(1)|(cross<=1e-6).all(1),-r,r)
    return r


def _boundary(poly,count=32):
    e=np.roll(poly,-1,axis=0)-poly;length=np.linalg.norm(e,axis=1);cs=np.r_[0,np.cumsum(length)]
    t=np.arange(count)*cs[-1]/count;idx=np.minimum(len(poly)-1,np.searchsorted(cs,t,side='right')-1)
    return poly[idx]+((t-cs[idx])/np.maximum(length[idx],1e-12))[:,None]*e[idx]


class PoseSeries:
    """Interpolation is a model, never promoted to an observed pose."""
    def __init__(self,t,R,p,valid):
        valid=np.asarray(valid,bool)&np.isfinite(R).all((1,2))&np.isfinite(p).all(1)
        self.indices=np.flatnonzero(valid);self.t=np.asarray(t)[valid];self.R=np.asarray(R)[valid];self.p=np.asarray(p)[valid]
        self.slerp=Slerp(self.t,Rotation.from_matrix(self.R))if len(self.t)>1 else None
    def at(self,t):
        if not len(self.t):return np.eye(3),np.zeros(3),float('inf')
        if len(self.t)==1:return self.R[0],self.p[0],abs(t-self.t[0])
        q=float(np.clip(t,self.t[0],self.t[-1]));k=int(np.clip(np.searchsorted(self.t,q),1,len(self.t)-1))
        gap=float(self.t[k]-self.t[k-1]);p=np.array([np.interp(q,self.t,self.p[:,j])for j in range(3)])
        if t<self.t[0]or t>self.t[-1]:gap+=min(abs(t-self.t[0]),abs(t-self.t[-1]))
        return self.slerp([q]).as_matrix()[0],p,gap


class CupModel:
    def __init__(self,shape,calibration,image_width):
        self.shape=dict(shape);self.height=float(shape['height_m']);self.rt=float(shape['rim_diameter_m'])/2;self.rb=float(shape['bottom_diameter_m'])/2
        assert self.height>0 and self.rt>0 and self.rb>0
        # Recorded sessions use 1920-pixel intrinsics; infer their native width
        # through the camera object rather than silently rescaling a crop.
        intr=calibration['reported'];base=projection.FisheyeCamera.from_intrinsics('0',intr['/ego/camera/0/intrinsics'])
        native_width=getattr(base,'width',1920);scale=float(image_width)/native_width
        self.cams=[projection.FisheyeCamera.from_intrinsics(str(i),intr[f'/ego/camera/{i}/intrinsics'],scale=scale)for i in(0,1)]
        stereo=projection.StereoGeometry.from_device_transform(*self.cams,calibration['reported_transforms']['/ego/camera/1/extrinsics'])
        self.r10=stereo.rotation.T;self.t10=-self.r10@stereo.translation
    def points(self,c,a):
        u=unit(np.cross(a,[1.,0,0]if abs(a[0])<.8 else[0,1.,0]));v=np.cross(a,u);p=np.arange(32)*2*np.pi/32
        circle=np.cos(p)[:,None]*u+np.sin(p)[:,None]*v
        return np.vstack([c-self.height*.5*a+self.rb*circle,c+self.height*.5*a+self.rt*circle])
    def camera_points(self,c,a,feature):
        xyz=self.points(c,a)@feature['R'].T+feature['t']
        if feature['eye']:xyz=xyz@self.r10.T+self.t10
        if not np.isfinite(xyz).all():raise ValueError('Non-finite cup projection candidate')
        return xyz
    def projection_possible(self,c,a,feature):
        return bool(np.all(self.camera_points(c,a,feature)[:,2]>0.))
    def polygon(self,c,a,feature):
        xyz=self.camera_points(c,a,feature)
        uv=projection.project_points(xyz,self.cams[feature['eye']]);ids=cv2.convexHull(uv.astype(np.float32),returnPoints=False).ravel()
        return uv[ids]
    def gap(self,c,a,support):
        if not support:return 0.
        n=unit(support['normal_reference']);d=float(support['offset_m']);dot=float(np.clip(n@a,-1,1));r=np.sqrt(max(0,1-dot*dot))
        return min(float(n@c+d+z*dot-radius*r)for z,radius in[(-self.height*.5,self.rb),(self.height*.5,self.rt)])


def _features(rows,observations,camera,relative_times,check):
    result=[];decisions=[]
    for i,(row,record)in enumerate(zip(rows,observations['frames'])):
        check();items=[]
        devices=[int(Path(p).stem)for p in row['source_paths']]
        for ob in record.get('eyes',[]):
            eye=int(ob['eye']);reason=None
            if not ob.get('valid',False):reason=ob.get('identity_reason','source observation unavailable')
            if eye and abs(devices[1]-devices[0])/1e6>5:reason='device_pair_gap_exceeds_5ms'
            if not row['camera'].get('valid',False):reason='camera_reference_unobserved'
            if reason:decisions.append(dict(index=i,eye=eye,used=False,reason=reason));continue
            im=cv2.imread(str(_path(ob.get('source_image',row['source_paths'][eye]))));mask=cv2.imread(str(_path(ob['mask_path'])),0)
            if im is None or mask is None:raise ValueError('Bound source image/mask missing')
            if im.shape[:2]!=mask.shape:raise ValueError('Mask/image coordinates differ')
            hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
            mask=(mask>0)&(hsv[:,:,1]<115)&(hsv[:,:,2]>130)
            contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
            if not contours or mask.sum()<40:
                decisions.append(dict(index=i,eye=eye,used=False,reason='insufficient_supported_cup_pixels'));continue
            co=max(contours,key=cv2.contourArea).reshape(-1,2);clean=np.zeros(mask.shape,np.uint8);cv2.drawContours(clean,[co],-1,1,-1);mask&=clean>0
            points=co[np.linspace(0,len(co)-1,min(40,len(co))).astype(int)].astype(float)
            edge=np.zeros(mask.shape,np.uint8);cv2.drawContours(edge,[co],-1,1,1)
            occ=np.zeros(mask.shape,np.uint8)
            if ob.get('occluder_path'):
                raw=cv2.imread(str(_path(ob['occluder_path'])),0)
                if raw is not None:occ=(raw>0).astype(np.uint8);occ[mask]=0;occ=cv2.dilate(occ,np.ones((5,5),np.uint8))
            excluded=np.zeros(mask.shape,np.uint8)
            if ob.get('marker_exclusion_path'):
                raw=cv2.imread(str(_path(ob['marker_exclusion_path'])),0)
                if raw is not None:excluded=(raw>0).astype(np.uint8)
            unknown_cut=np.zeros(mask.shape,bool)
            if ob.get('unknown_cut_boundary_path'):
                raw=cv2.imread(str(_path(ob['unknown_cut_boundary_path'])),0)
                if raw is not None:unknown_cut=cv2.dilate((raw>0).astype(np.uint8),np.ones((7,7),np.uint8))>0
            visible_edge=edge.copy()
            if ob.get('visible_boundary_path'):
                raw=cv2.imread(str(_path(ob['visible_boundary_path'])),0)
                if raw is not None:visible_edge=(raw>0).astype(np.uint8)
            visible_edge[unknown_cut]=0
            # Unsegmented grey pixels remain UNKNOWN, not certainly visible.
            background=(hsv[:,:,2]<60)&(~mask)&(occ==0)&(excluded==0)&(~unknown_cut)
            if ob.get('known_background_path'):
                raw=cv2.imread(str(_path(ob['known_background_path'])),0)
                if raw is not None:background|=(raw>0)&(~mask)&(occ==0)&(excluded==0)&(~unknown_cut)
            near=cv2.dilate(background.astype(np.uint8),np.ones((7,7),np.uint8))>0;xy=points.astype(int)
            vnear=cv2.dilate(visible_edge,np.ones((3,3),np.uint8))>0
            exposed=points[near[xy[:,1],xy[:,0]]&(occ[xy[:,1],xy[:,0]]==0)&vnear[xy[:,1],xy[:,0]]&(~unknown_cut[xy[:,1],xy[:,0]])]
            # For the forward comparator, do not obtain an eye pose by using a
            # later scene-registration sample. Sub-5ms stereo skew is retained
            # explicitly as a small timing approximation, not hardware sync.
            delta=(devices[eye]-devices[0])/1e9
            R=np.asarray(row['camera']['R_cam_from_reference'],float);t=np.asarray(row['camera']['t_cam_from_reference_m'],float)
            quality=ob.get('quality','partial_visible');full=quality=='full_visible_candidate'and bool(ob.get('full_contour_qualified',False))
            if full:exposed=points
            nearhand=cv2.dilate(occ,np.ones((11,11),np.uint8))>0;proximity=float(np.mean(nearhand[xy[:,1],xy[:,0]]))
            feature=dict(eye=eye,R=R,t=t,points=points,exposed=exposed,mask=mask,distance=cv2.distanceTransform(1-visible_edge,cv2.DIST_L2,3),background=cv2.GaussianBlur(background.astype(np.float32),(5,5),0),full=full,quality=quality,hand_proximity=proximity,source=ob)
            items.append(feature);decisions.append(dict(index=i,eye=eye,used=True,quality=quality,exposed_points=len(exposed),foreground_points=len(points),full_contour_used=full,device_delta_ms=delta*1000,source_mask=ob['mask_path']))
        result.append(items)
    return result,decisions


def _image_residual(model,c,a,feature):
    xyz=model.camera_points(c,a,feature)
    min_depth=float(np.min(xyz[:,2]))
    if min_depth<=0.:
        # SciPy may try a point behind the camera. Preserve a finite residual
        # of the same dimension with a depth gradient, rather than projecting
        # an impossible cup or aborting the whole sequence. The final solution
        # is independently checked before it can become a visual candidate.
        n=len(feature['points'])+32+(0 if feature['full'] else len(feature['exposed']))
        return np.full(n,100.+1000.*max(0.,1e-4-min_depth),dtype=float)
    poly=model.polygon(c,a,feature);signed=_edge_distance(feature['points'],poly,True);b=_boundary(poly)
    dist=map_coordinates(feature['distance'],[b[:,1],b[:,0]],order=1,mode='constant',cval=40)
    if feature['full']:return np.r_[signed/2.5,dist/2.5]
    visibility=map_coordinates(feature['background'],[b[:,1],b[:,0]],order=1,mode='constant',cval=0)
    return np.r_[np.maximum(signed,0)/2.5,_edge_distance(feature['exposed'],poly)/2.5,dist*visibility/2.5]


def estimate_sequence(rows,evidence,observations,fixed_geometry,calibration,*,support=None,initialization=None,config=None,progress=None,check=None):
    """All recordings use the same algorithm and configuration.

    calibration is the original calibration.json dictionary, unchanged. The
    only optional initialization is a FIRST-frame numerical seed, never a
    target. Per-frame historical center/axis fields in rows are never read.
    """
    start=time.perf_counter();check=check or(lambda:None);progress=progress or(lambda *a,**k:None);cfg=dict(max_forward_nfev=20,max_batch_nfev=24,contact_count_on=8.,contact_count_off=4.,max_tag_age_s=.12,hand_model_gap_s=.5,maximum_source_seconds=720.,weak_visual_translation_gate_m=None)
    if config:cfg.update(config)
    assert len(rows)==len(observations['frames'])
    N=len(rows);times=np.array([float(r['time_s'])for r in rows]);device=np.array([int(Path(r['source_paths'][0]).stem)/1e9 for r in rows]);device-=device[0]
    if N<2 or np.any(np.diff(times)<=0):raise ValueError('Need increasing complete source frames')
    if len(evidence['times'])!=N or not np.allclose(evidence['times'],times,atol=1e-6):raise ValueError('Source and sensor times must match exactly')
    Rcam=np.array([r['camera']['R_cam_from_reference']for r in rows]);tcam=np.array([r['camera']['t_cam_from_reference_m']for r in rows]);cam_valid=np.array([bool(r['camera'].get('valid'))for r in rows]);camera=PoseSeries(device,Rcam,tcam,cam_valid)
    im=cv2.imread(str(_path(rows[0]['source_paths'][0])));model=CupModel(fixed_geometry,calibration,im.shape[1]);features,decisions=_features(rows,observations,camera,device,check)
    H=np.asarray(evidence['tag_R_ref']);hp=np.asarray(evidence['tag_t_ref_m']);hv=np.asarray(evidence['tag_valid'],bool).copy();age=np.asarray(evidence.get('tag_source_age_s',np.zeros(N)));hv&=age<=cfg['max_tag_age_s']
    hv&=np.isfinite(H).all((1,2))&np.isfinite(hp).all(1);tag_rejections=[]
    for i in range(1,N):
        if hv[i]and hv[i-1]:
            angle=np.degrees(Rotation.from_matrix(H[i-1].T@H[i]).magnitude())
            if angle>100 and times[i]-times[i-1]<.3:hv[i]=False;tag_rejections.append(dict(index=i,reason='observed_marker_branch_jump_candidate',angle_deg=float(angle)))
    hand=PoseSeries(device,H,hp,hv);hm=[hand.at(t)for t in device];HR=np.array([x[0]for x in hm]);HT=np.array([x[1]for x in hm]);hgap=np.array([x[2]for x in hm])
    fingers=np.asarray(evidence['finger_delta_counts'],float);pressure_age=np.asarray(evidence.get('pressure_age_s',np.zeros(N)));ap=np.asarray(evidence.get('emf_thumb_index_aperture_m',np.full(N,np.nan)))
    touch=np.clip((np.minimum(fingers[:,0],np.max(fingers[:,1:],axis=1))-cfg['contact_count_off'])/(cfg['contact_count_on']-cfg['contact_count_off']),0,1);touch[pressure_age>.12]=0
    loaded=np.sum(fingers>=cfg['contact_count_on'],axis=1);assoc=np.zeros(N);forward=[];solves=0;cprev=None;aprev=None;lasttag=None;lastvisible=None;first_visible=None
    seed_axis=unit(np.asarray(support['normal_reference']))if support else np.array([0.,0.,1.])
    nvisual=0;visual_rejections=[]
    for i in range(N):
        check()
        if time.perf_counter()-start>cfg['maximum_source_seconds']:raise TimeoutError('Bounded shared estimator time budget')
        # Reverse video propagation may be useful offline, but its future
        # target initialization cannot enter the causal comparator.
        f=[x for x in features[i] if not x['source'].get('uses_future_initialization',False)];predc=None if cprev is None else cprev.copy();preda=None if aprev is None else aprev.copy();propagated=False
        if i and cprev is not None and assoc[i-1]>.25 and touch[i]>.05 and hv[i]and lasttag is not None:
            j=lasttag;predc=H[i]@(H[j].T@(cprev-hp[j]))+hp[i];preda=unit(H[i]@H[j].T@aprev);propagated=True
        priorc=None if predc is None else predc.copy();priora=None if preda is None else preda.copy()
        fitted=None;metrics=[];accepted=False
        if f:
            first=f[0];uv=first['points'].mean(0);ray=projection.undistort_to_normalized(uv[None],model.cams[first['eye']]).ravel();span=max(8.,float(np.ptp(first['points'][:,0])));depth=float(np.clip(model.rt*2*model.cams[first['eye']].fx/span,.18,1.2))if hasattr(model.cams[first['eye']],'fx')else .5
            seedcam=np.r_[ray,1.]*depth
            if first['eye']:seedcam=model.r10.T@(seedcam-model.t10)
            image_seed=first['R'].T@(seedcam-first['t']);centers=[predc]if predc is not None else[image_seed]
            if predc is None and initialization is not None:centers.insert(0,np.asarray(initialization['center_reference_m'],float))
            if len(f)>1:
                a0=next((x for x in f if x['eye']==0),None);a1=next((x for x in f if x['eye']==1),None)
                if a0 is not None and a1 is not None:
                    rays=[projection.undistort_to_normalized(x['points'].mean(0)[None],model.cams[x['eye']]).ravel()for x in(a0,a1)];q=cv2.triangulatePoints(np.c_[np.eye(3),np.zeros(3)],np.c_[model.r10,model.t10],rays[0][:,None],rays[1][:,None]).ravel()
                    if abs(q[3])>1e-9 and .15<q[2]/q[3]<1.4:centers.append(a0['R'].T@(q[:3]/q[3]-a0['t']))
            # Initial candidates are geometric seeds, never pose targets.
            axes=[preda]if preda is not None else[seed_axis,-seed_axis,unit(np.cross(seed_axis,[1.,0.,0.]if abs(seed_axis[0])<.8 else[0.,1.,0.]))]
            best=None
            for c0 in centers[:2]:
                for a0 in axes:
                    u=unit(np.cross(a0,[1.,0,0]if abs(a0[0])<.8 else[0,1.,0]));v=np.cross(a0,u)
                    def unpack(q):return c0+q[:3],unit(a0+q[3]*u+q[4]*v)
                    def residual(q):
                        c,a=unpack(q);rr=[_image_residual(model,c,a,x)for x in f]
                        rr.append(np.array([min(0.,model.gap(c,a,support)+.015)/.007]))
                        if priorc is not None:rr.extend([(c-priorc)/.25,(a-priora)/1.5])
                        return np.concatenate(rr)
                    sol=least_squares(residual,np.zeros(5),bounds=(np.r_[[-.35]*3,[-5]*2],np.r_[[.35]*3,[5]*2]),loss='soft_l1',f_scale=2,max_nfev=int(cfg['max_forward_nfev']),diff_step=1e-3,x_scale=[.04,.04,.04,.4,.4]);solves+=1;c,a=unpack(sol.x)
                    if not all(model.projection_possible(c,a,x) for x in f):continue
                    cost=float(sol.cost/max(1,len(residual(sol.x))))
                    if best is None or cost<best[0]:best=(cost,c,a,sol)
            if best:
                _,c,a,sol=best;meters=[]
                for x in f:
                    poly=model.polygon(c,a,x);outside=np.maximum(_edge_distance(x['points'],poly,True),0);edges=_edge_distance(x['exposed'],poly)
                    meters.append(dict(eye=x['eye'],outside_rms_px=float(np.sqrt(np.mean(outside**2))),exposed_edge_rms_px=float(np.sqrt(np.mean(edges**2)))if len(edges)else None,exposed_count=len(edges)))
                z=(Rcam[i]@c+tcam[i])[2];accepted=bool(.12<z<1.5 and all(x['outside_rms_px']<8 and(x['exposed_edge_rms_px']is None or x['exposed_edge_rms_px']<7)for x in meters));metrics=meters;fitted=(c,a)
                if accepted and cfg['weak_visual_translation_gate_m']is not None and not any(x['full']for x in f)and priorc is not None and np.linalg.norm(c-priorc)>cfg['weak_visual_translation_gate_m']:
                    # Partial foreground containment cannot override a recent
                    # target path: a mat/pad may fit inside an arbitrary cup.
                    accepted=False
                    for x in f:x['rejected_by_temporal_identity']=True
                    visual_rejections.append(dict(index=i,reason='partial_visual_conflicts_with_target_motion',innovation_m=float(np.linalg.norm(c-priorc))))
                if accepted:predc=c;preda=a;nvisual+=1;first_visible=i if first_visible is None else first_visible
        innovation=float(np.linalg.norm(predc-priorc))if accepted and priorc is not None else None
        previous=assoc[i-1]if i else 0.;score=previous*.97 if touch[i]>.1 else previous*.45;target_near=False;motion_residual=None
        if accepted and hv[i]:
            dist=float(np.linalg.norm(predc-hp[i]));target_near=.025<dist<.32;proximity=max((x['hand_proximity']for x in f),default=0)
            if target_near and touch[i]>.1:
                score=max(score,.3*touch[i]*min(1.,proximity*3))
                if lastvisible is not None:
                    j=lastvisible;old=forward[j]
                    if hv[j]and times[i]-times[j]<.7:
                        delta=H[i].T@(predc-hp[i])-H[j].T@(np.array(old['center_reference_m'])-hp[j]);motion_residual=float(np.linalg.norm(delta));movement=np.linalg.norm(hp[i]-hp[j])+model.height*Rotation.from_matrix(H[j].T@H[i]).magnitude()
                        object_movement=float(np.linalg.norm(predc-np.array(old['center_reference_m'])))
                        # Small absolute residual is not co-motion evidence
                        # when only the hand approached a stationary object.
                        # Compare the residual against the actually observed
                        # motion excitation, with an explicit engineering floor.
                        if movement>.006 and object_movement>max(.003,.25*movement):
                            score=max(score,touch[i]*np.exp(-(motion_residual/(.006+.45*movement))**2))
                        if motion_residual>.08:score*=.2
            elif not target_near:score=0.
            if innovation is not None and innovation>.08:score*=.2
        elif not accepted and hv[i] and touch[i]>.1 and lastvisible is not None:
            # A brief occluded approach can acquire a *hypothesis* only from
            # an already associated visible target, hand proximity and newly
            # observed contact. Counts alone never establish object identity.
            j=lastvisible
            if times[i]-times[j]<2.5 and forward[j]['center_reference_m'] is not None:
                recent_proximity=max((x['hand_proximity']for x in features[j]),default=0.)
                recent_object=np.asarray(forward[j]['center_reference_m'])
                target_near=.025<float(np.linalg.norm(recent_object-hp[i]))<.24
                current_occlusion=0.
                for ob in observations['frames'][i].get('eyes',[]):
                    if not ob.get('occluder_path')or ob.get('uses_future_initialization'):continue
                    eye=int(ob['eye'])
                    if eye and abs(int(Path(rows[i]['source_paths'][1]).stem)-int(Path(rows[i]['source_paths'][0]).stem))/1e6>5:continue
                    glove=cv2.imread(str(_path(ob['occluder_path'])),0)
                    if glove is None:continue
                    feature=dict(eye=eye,R=Rcam[i],t=tcam[i]);axis=np.asarray(forward[j]['axis_reference'])
                    if not model.projection_possible(recent_object,axis,feature):continue
                    poly=model.polygon(recent_object,axis,feature)
                    region=np.zeros(glove.shape,np.uint8)
                    if np.isfinite(poly).all():cv2.fillConvexPoly(region,np.rint(poly).astype(np.int32),1)
                    current_occlusion=max(current_occlusion,float(((glove>0)&(region>0)).sum()/max(1,region.sum())))
                onset=touch[i]>.5 and (i<3 or np.min(touch[max(0,i-3):i])<.1)
                # A fresh touch onset plus the current hand covering the known
                # target can acquire an uncertain attachment after visibility
                # is lost. Pressure alone still cannot identify the object.
                if target_near and (recent_proximity>.1 or onset and current_occlusion>.1):
                    score=max(score,.45*touch[i]*min(1.,max(recent_proximity,current_occlusion)*3))
        if i and np.isfinite(ap[i])and np.isfinite(ap[max(0,i-2)])and ap[i]-ap[max(0,i-2)]>.008 and touch[i]<.5:score*=.2
        assoc[i]=float(np.clip(score,0,1));mode='visual_observation'if accepted else'contact_conditioned_motion_hypothesis'if propagated else'unobserved_model'if predc is not None else'unknown'
        if accepted and innovation is not None and innovation>.08:mode='visual_conflict_reanchor'
        latest=max([float(rows[i].get('camera_times_s',[times[i],times[i]])[x['eye']])for x in f]+[times[i]])
        forward.append(dict(index=i,frame_index=i,time_s=float(times[i]),available_time_s=latest,center_reference_m=None if predc is None else predc.tolist(),axis_reference=None if preda is None else preda.tolist(),mode=mode,visual_accepted=accepted,visual_metrics=metrics,visual_innovation_m=innovation,contact_target_association=float(assoc[i]),opposed_touch_weight=float(touch[i]),target_near_tag=target_near,hand_object_motion_residual_m=motion_residual,tag_measured=bool(hv[i]),geometry_qualified=False,uses_future_observations=False))
        if predc is not None:cprev=predc;aprev=preda
        if hv[i]:lasttag=i
        if accepted:lastvisible=i
        progress(dict(stage='forward_contact_visual',frameCurrent=i+1,frameTotal=N))
    if first_visible is None:raise NoVisualInitialization('No current-frame geometric observation supports initialization; object remains unknown')
    cinit=np.array([r['center_reference_m']if r['center_reference_m']is not None else forward[first_visible]['center_reference_m']for r in forward]);ainit=np.array([unit(r['axis_reference']if r['axis_reference']is not None else forward[first_visible]['axis_reference'])for r in forward])
    u=np.array([unit(np.cross(a,[1.,0,0]if abs(a[0])<.8 else[0,1.,0]))for a in ainit]);v=np.cross(ainit,u)
    def decode(q):
        z=q.reshape(N,5);c=cinit+z[:,:3];a=ainit+z[:,3,None]*u+z[:,4,None]*v;a/=np.maximum(np.linalg.norm(a,axis=1)[:,None],1e-12);return c,a
    pairs=[]
    for i in range(1,N):
        relation=float(min(assoc[i-1],assoc[i])*min(touch[i-1],touch[i]));observed=hv[i]and hv[i-1];modeled=hgap[i]<cfg['hand_model_gap_s']and hgap[i-1]<cfg['hand_model_gap_s']
        if not(observed or modeled):relation=0.
        pairs.append(dict(index=i,contact_weight=relation,hand_pose_factor='observed'if observed else'interpolated_model'if modeled else'unavailable',rotation_scale_rad=.7 if min(loaded[i-1],loaded[i])<3 else .35))
    usable_features=[[f for f in fs if not f.get('rejected_by_temporal_identity',False)]for fs in features]
    contexts=[(i,f)for i,fs in enumerate(usable_features)for f in fs];calls=0
    # Sparse finite differences repeatedly evaluate unchanged frame blocks.
    # Exact parameter bytes permit reuse without rounding or changing the loss.
    image_cache=[{} for _ in contexts];image_evaluations=0;image_cache_hits=0
    global_started=time.perf_counter();last_global_report=[0.]
    progress(dict(stage='global_contact_visual',frameCurrent=0,frameTotal=0,residualCalls=0))
    def residual(q):
        nonlocal calls,image_evaluations,image_cache_hits
        check();calls+=1;c,a=decode(q);out=[];parameters=q.reshape(N,5)
        for k,(i,f) in enumerate(contexts):
            key=parameters[i].tobytes();cache=image_cache[k]
            value=cache.get(key) if cfg.get('exact_image_cache',True) else None
            if value is None:
                value=_image_residual(model,c[i],a[i],f);image_evaluations+=1
                if cfg.get('exact_image_cache',True):
                    if len(cache)>=16:cache.pop(next(iter(cache)))
                    cache[key]=value
            else:image_cache_hits+=1
            out.append(value)
        now=time.perf_counter()
        if now-last_global_report[0]>=1.:
            progress(dict(stage='global_contact_visual',frameCurrent=0,frameTotal=0,residualCalls=calls,stageElapsedSeconds=now-global_started))
            last_global_report[0]=now
        for i in range(N):out.append(np.array([min(0.,model.gap(c[i],a[i],support)+.015)/.007]))
        for p in pairs:
            i=p['index'];dt=max(.03,times[i]-times[i-1]);scale=np.sqrt(dt/.125);w=np.sqrt(p['contact_weight']);dc=HR[i].T@(c[i]-HT[i])-HR[i-1].T@(c[i-1]-HT[i-1]);da=HR[i].T@a[i]-HR[i-1].T@a[i-1]
            out.extend([w*dc/(.025*scale),w*da/(p['rotation_scale_rad']*scale),(c[i]-c[i-1])/(.12*scale),(a[i]-a[i-1])/(1.0*scale)])
        for i in range(1,N-1):out.extend([(c[i+1]-2*c[i]+c[i-1])/.04,(a[i+1]-2*a[i]+a[i-1])/.4])
        z=q.reshape(N,5);out.extend([z[:,:3].ravel()/.5,z[:,3:].ravel()/5.]);return np.concatenate(out)
    x=np.zeros(N*5);nr=len(residual(x));sp=lil_matrix((nr,N*5),dtype=np.int8);offset=0
    for i,f in contexts:
        n=len(_image_residual(model,cinit[i],ainit[i],f));sp[offset:offset+n,i*5:i*5+5]=1;offset+=n
    for i in range(N):sp[offset:offset+1,i*5:i*5+5]=1;offset+=1
    for i in range(1,N):sp[offset:offset+12,(i-1)*5:i*5+5]=1;offset+=12
    for i in range(1,N-1):sp[offset:offset+6,(i-1)*5:(i+2)*5]=1;offset+=6
    for i in range(N):sp[offset+i*3:offset+i*3+3,i*5:i*5+3]=np.eye(3)
    offset+=N*3
    for i in range(N):sp[offset+i*2:offset+i*2+2,i*5+3:i*5+5]=np.eye(2)
    low=np.tile(np.r_[[-.35]*3,[-5]*2],N);sol=least_squares(residual,x,jac_sparsity=sp.tocsr(),bounds=(low,-low),loss='soft_l1',f_scale=2,max_nfev=int(cfg['max_batch_nfev']),diff_step=1e-3,x_scale=np.tile([.04,.04,.04,.4,.4],N),ftol=2e-4,xtol=2e-4,gtol=2e-4);c,a=decode(sol.x)
    global_profile=dict(wall_seconds=time.perf_counter()-global_started,residual_calls=calls,image_evaluations=image_evaluations,image_cache_hits=image_cache_hits,exact_cache_enabled=cfg.get('exact_image_cache',True))
    output=[];image_metrics=[]
    for i in range(N):
        Rc,tc,cg=camera.at(device[i]);qualified=bool(usable_features[i]);motion=bool(assoc[i]>.25 and touch[i]>.1 and hv[i]);mode='offline_visual_contact_joint'if qualified else'offline_contact_motion_hypothesis'if motion else'offline_unobserved_model'
        projectable=model.projection_possible(c[i],a[i],dict(eye=0,R=Rc,t=tc)) and all(model.projection_possible(c[i],a[i],f) for f in usable_features[i])
        if not projectable:mode='invalid_projection_unknown'
        for f in usable_features[i]:
            if not projectable:continue
            poly=model.polygon(c[i],a[i],f);d=_edge_distance(f['points'],poly,True);ed=_edge_distance(f['exposed'],poly)
            image_metrics.append(dict(index=i,eye=f['eye'],outside_rms_px=float(np.sqrt(np.mean(np.maximum(d,0)**2))),exposed_rms_px=float(np.sqrt(np.mean(ed**2)))if len(ed)else None,exposed_count=len(ed),quality=f['quality']))
        output.append(dict(index=i,frame_index=i,time_s=float(times[i]),center_reference_m=c[i].tolist() if projectable else None,axis_reference=a[i].tolist() if projectable else None,mode=mode,phase='target_associated_contact_candidate'if assoc[i]>.25 else'contact_unknown_target'if touch[i]>.1 else'no_current_grasp_evidence',contact_state='raw_count_supported_candidate'if touch[i]>.1 else'low_or_released_pressure',grasp_hypothesis='soft_two_finger_contact'if assoc[i]>.25 and loaded[i]<3 else'soft_multifinger_contact'if assoc[i]>.25 else'unknown_target_association',contact_target_association=float(assoc[i]),finger_delta_counts=fingers[i].tolist(),pressure_age_s=float(pressure_age[i]),tag_measured=bool(hv[i]),tag_source=str(evidence.get('tag_source',np.repeat('recorded_marker',N))[i]),tag_interpolation_interval_s=float(hgap[i])if np.isfinite(hgap[i])else None,camera_pose_measured=bool(cam_valid[i]),camera_model=dict(R_cam_from_reference=Rc.tolist(),t_cam_from_reference_m=tc.tolist()),visible_source_candidate_eyes=[f['eye']for f in features[i]],visual_status='current_source_factors'if qualified else'no_qualified_current_source',visual_update_accepted=bool(forward[i]['visual_accepted']),pose_valid_for_retargeting=bool(projectable and cam_valid[i]and(qualified or motion)),valid=projectable,geometry_qualified=False,source_sdk_modified=False,uses_future_observations=True,orientation_ambiguous=bool(not qualified or sum(len(f['exposed'])for f in features[i])<12 or loaded[i]<3 and not forward[i]['visual_accepted']),axial_yaw_observable=False,objectGeometry=dict(object_id=fixed_geometry.get('object_id'),fixedDimensionsMeters=dict(height=model.height,topDiameter=model.rt*2,bottomDiameter=model.rb*2),scale_optimized=False),methodId=METHOD_ID,display_last_known_center_reference_m=None,display_last_known_axis_reference=None,position_model_scale_xyz_m=[.03,.03,.05]))
    for i,row in enumerate(output):
        row['model_scale_meaning']='Engineering display scale only; not covariance, calibrated confidence or measured accuracy'
        row['visual_identity_rejected']=any(x['index']==i for x in visual_rejections)
        row['visible_source_candidate_eyes']=[f['eye']for f in usable_features[i]]
        row['visual_rejection_reason']='partial_visual_conflicts_with_target_motion'if row['visual_identity_rejected']else None
    return dict(methodId=METHOD_ID,frames=output,forward_frames=forward,provenance=dict(method_id=METHOD_ID,frames=N,wall_seconds=time.perf_counter()-start,forward_fit_calls=solves,forward_visual_accepted=nvisual,global_fit_calls=1,global_residual_calls=calls,global_profile=global_profile,global_nfev=sol.nfev,global_solver_success=bool(sol.success),global_objective=float(sol.cost),fixed_geometry=fixed_geometry,scale_optimized=False,all_qualified_current_frames_used=True,previous_object_trajectories_used_as_target=False,initialization='current source-image geometric seeds; optional first-frame seed is numerical only',uses_future_observations=True,forward_comparator='current/prior frames only; timestamp is latest current eye receipt, not nominal image time',contact_qualification='Raw pressure, image proximity and observed co-motion yield target-association hypotheses; no force/metric contact point truth',two_point_rotation_constraint='weak rotational prior, not six-dimensional force closure',source_observation_decisions=decisions,tag_rejections=tag_rejections,hand_motion_factors=pairs,image_metrics=image_metrics,config=cfg,scientific_claim='Same-session development estimate, not independent pose accuracy or dynamics success'))
