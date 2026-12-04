"""Optional source-bound stereo quality for V7 candidates, never pose truth."""
import cv2
import numpy as np
from ego_capture.hand_openxr_tracking import project_points

VERSION='bilateral-texture-conditional-stereo-v1'
CONFIG=dict(texture_patch_px=7,texture_std_scale=20.,min_point_weight=.25,
            min_reliable_points=60,min_effective_weight=30.,near_surface_m=.012,
            gross_q25_min_m=.036,gross_q25_shape_fraction=.4,
            gross_max_near_fraction=.10,depth_cost_scale_m=.020,max_depth_cost=4.)


def prepare(model,camera,eyes,points):
    points=np.asarray(points,float)
    empty=dict(points=np.empty((0,3)),weights=np.empty(0),uv=[],image_shapes=[],status='unknown')
    if not camera.get('valid') or points.ndim!=2 or points.shape[1]!=3 or len(points)<60:
        return empty,dict(status='unknown',reason='insufficient_stereo_points',point_count=len(points),independent_ground_truth=False)
    eyes=sorted(eyes,key=lambda e:e['eye'])
    if [e['eye'] for e in eyes]!=[0,1]:return empty,dict(status='unknown',reason='two_eyes_unavailable')
    ids=np.linspace(0,len(points)-1,min(len(points),1200)).astype(int);points=points[ids]
    R=np.asarray(camera['R_cam_from_reference'],float);t=np.asarray(camera['t_cam_from_reference_m'],float)
    values=[];uvs=[];shapes=[];allowed=np.isfinite(points).all(1)
    for eye in eyes:
        image=cv2.imread(str(eye['source_image']),0)
        mask=cv2.imread(str(eye['mask_path']),0) if eye.get('mask_path') else None
        if image is None or mask is None or image.shape!=mask.shape:
            return empty,dict(status='unknown',reason='source_image_or_mask_unavailable')
        gray=image.astype('float32');mean=cv2.boxFilter(gray,-1,(7,7))
        texture=np.sqrt(np.maximum(0.,cv2.boxFilter(gray*gray,-1,(7,7))-mean*mean))
        blocked=np.zeros(image.shape,'uint8')
        for k in ('occluder_path','marker_exclusion_path','unknown_cut_boundary_path'):
            if eye.get(k):
                item=cv2.imread(str(eye[k]),0)
                if item is None or item.shape!=image.shape:return empty,dict(status='unknown',reason='bad_exclusion_mask')
                blocked|=(item>0).astype('uint8')
        blocked=cv2.dilate(blocked,np.ones((3,3),'uint8'))>0
        xyz=points@R.T+t
        if eye['eye']:xyz=xyz@model.r10.T+model.t10
        good=xyz[:,2]>0;uv=np.full((len(points),2),-1,int)
        if good.any():
            projected=project_points(xyz[good],model.cams[eye['eye']]);finite=np.isfinite(projected).all(1)
            ids0=np.flatnonzero(good)[finite];uv[ids0]=np.rint(projected[finite]).astype(int)
        inside=(uv[:,0]>=0)&(uv[:,0]<image.shape[1])&(uv[:,1]>=0)&(uv[:,1]<image.shape[0])
        x=np.clip(uv[:,0],0,image.shape[1]-1);y=np.clip(uv[:,1],0,image.shape[0]-1)
        allowed &= inside & (mask[y,x]>0) & ~blocked[y,x]
        values.append(texture[y,x]);uvs.append(uv);shapes.append(image.shape)
    weights=(np.clip(np.minimum(*values)/CONFIG['texture_std_scale'],0.,1.)**2)*allowed
    qualified=int(np.sum(weights>=CONFIG['min_point_weight']))>=CONFIG['min_reliable_points'] and float(weights.sum())>=CONFIG['min_effective_weight']
    context=dict(points=points,weights=weights,uv=uvs,image_shapes=shapes,status='usable' if qualified else 'unknown',camera=camera)
    report=dict(status=context['status'],source_points=len(points),effective_texture_weight=float(weights.sum()),
        textured_points=int(np.sum(weights>=CONFIG['min_point_weight'])),
        upstream_eye_valid=[bool(e.get('valid')) for e in eyes],
        semantics='two_eye_texture_and_LR_consistency_are_heuristics_not_independent_3D_truth_or_probability',
        independent_ground_truth=False)
    return context,report


def weighted_quantile(values,weights,quantile):
    order=np.argsort(values);d=values[order];w=weights[order];total=w.sum()
    if total<=0:return None
    return float(d[min(np.searchsorted(np.cumsum(w),quantile*total),len(d)-1)])


def assess(model,point,context):
    if context.get('status')!='usable':return dict(status='unknown',reason='stereo_quality_unavailable',gross_conflict=False)
    center,axis=point;pts=context['points'];w=context['weights'].copy();camera=context['camera']
    for eye in (0,1):
        f=dict(eye=eye,R=np.asarray(camera['R_cam_from_reference'],float),
               t=np.asarray(camera['t_cam_from_reference_m'],float))
        if not model.projection_possible(center,axis,f):return dict(status='unknown',reason='model_not_projectable',gross_conflict=False)
        polygon=model.polygon(center,axis,f);mask=np.zeros(context['image_shapes'][eye],'uint8')
        if not np.isfinite(polygon).all() or abs(polygon).max()>1e6:return dict(status='unknown',reason='model_projection_unavailable',gross_conflict=False)
        cv2.fillConvexPoly(mask,np.rint(polygon).astype('int32'),1)
        xy=context['uv'][eye];valid=(xy[:,0]>=0)&(xy[:,0]<mask.shape[1])&(xy[:,1]>=0)&(xy[:,1]<mask.shape[0])
        x=np.clip(xy[:,0],0,mask.shape[1]-1);y=np.clip(xy[:,1],0,mask.shape[0]-1)
        w*=valid&(mask[y,x]>0)
    count=int(np.sum(w>=CONFIG['min_point_weight']));effective=float(w.sum())
    if count<CONFIG['min_reliable_points'] or effective<CONFIG['min_effective_weight']:
        return dict(status='unknown',reason='insufficient_weighted_points_in_candidate_projection',
                    textured_points=count,effective_texture_weight=effective,gross_conflict=False)
    delta=pts-center;z=delta@axis;radial=np.linalg.norm(delta-z[:,None]*axis,axis=1)
    radius=model.rb+np.clip(z/model.height+.5,0.,1.)*(model.rt-model.rb)
    distance=np.hypot(radial-radius,np.maximum(0.,abs(z)-model.height/2))
    q25=weighted_quantile(distance,w,.25);median=weighted_quantile(distance,w,.5)
    near=float(w[distance<CONFIG['near_surface_m']].sum()/effective)
    gross_limit=max(CONFIG['gross_q25_min_m'],CONFIG['gross_q25_shape_fraction']*model.height)
    conflict=bool(q25>gross_limit and near<CONFIG['gross_max_near_fraction'])
    cost=min(CONFIG['max_depth_cost'],q25/CONFIG['depth_cost_scale_m'])
    return dict(status='screened',textured_points=count,effective_texture_weight=effective,
        candidate_projection_selected=True,weighted_q25_mm=1000*q25,weighted_median_mm=1000*median,
        weighted_within_12mm=near,gross_conflict=conflict,gross_q25_limit_mm=1000*gross_limit,
        candidate_cost_addition=float(cost),actual_3d_error_mm=None,independent_ground_truth=False,
        semantics='correlated_inferred_stereo_mask_not_ground_truth; low_texture_not_a_hard_veto')
