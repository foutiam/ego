"""Rigid foam cup, static support and camera motion in calibrated fisheye rays."""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import os
os.environ['DISS_CUP_BATCH']='retarget-whitecup-human-grounded-20261022'
os.environ['DISS_CUP_LEARNING_REVISION']='visible-v13'
import cv2
import numpy as np
from cupchain_common import ROOT,OUT,SESSION,read,write,authority,charge
from ego_capture import hand_openxr_tracking as tr


def unit(value):
    value=np.asarray(value,float)
    return value/max(np.linalg.norm(value),1e-12)


def silhouette_features(path):
    mask=cv2.imread(str(_data_root.join(ROOT, path)),0)>0
    contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not contours:raise ValueError('Missing source cup pixels')
    contour=max(contours,key=cv2.contourArea).reshape(-1,2).astype(float)
    contour=contour[np.linspace(0,len(contour)-1,min(80,len(contour))).astype(int)]
    edge=np.zeros(mask.shape,np.uint8);cv2.drawContours(edge,[contour.astype(int)],-1,1,1)
    return dict(mask=mask,points=contour,distance=cv2.distanceTransform(1-edge,cv2.DIST_L2,3))


def fit_free_cup(rows,rotation_camera=None,previous=None,partial=False):
    """Fit immutable shape to both eyes; no table plane is used in this fit."""
    from scipy.optimize import least_squares
    from scipy.ndimage import map_coordinates
    from depth_vla.rigid_object_state import axis_pose,mesh
    from retarget_cup_mask_fit import boundary
    cams,stereo,r,t=cameras();features=[silhouette_features(row['mask'])for row in rows]
    vertices=mesh(dict(kind='cup',radius_top_m=.04,radius_bottom_m=.024,height_m=.09))
    rays=[tr.undistort_to_normalized(np.asarray(row['center'])[None],cam).ravel()for row,cam in zip(rows,cams)]
    homogeneous=cv2.triangulatePoints(np.c_[np.eye(3),np.zeros(3)],np.c_[r,t],rays[0][:,None],rays[1][:,None]);seed=(homogeneous[:3]/homogeneous[3]).ravel()
    if not np.isfinite(seed).all()or not .15<seed[2]<1.5:
        if previous is None:raise ValueError('Invalid two-eye instance geometry')
        seed=np.asarray(previous['center_cam0_m'])
    prior=unit([0,-.6,-.8])if previous is None else np.asarray(previous['axis_cam0'])
    u=unit(np.cross(prior,[1,0,0]));v=np.cross(prior,u)
    def pose(q):return axis_pose(q[:3],unit(prior+q[3]*u+q[4]*v))
    def polygons(q):
        m=pose(q);xyz=vertices@m[:3,:3].T+m[:3,3]
        return [cv2.convexHull(tr.project_points(xyz if eye==0 else xyz@r.T+t,cams[eye]).astype(np.float32)).reshape(-1,2).astype(float)for eye in (0,1)]
    def edge_distance(points,polygon):
        a=polygon;b=np.roll(a,-1,axis=0);edge=b-a;delta=points[:,None]-a
        z=np.clip(np.sum(delta*edge,axis=2)/np.maximum(np.sum(edge*edge,axis=1),1e-10),0,1)
        return np.linalg.norm(delta-z[:,:,None]*edge,axis=2).min(1)
    def residual(q):
        parts=[]
        for feature,polygon in zip(features,polygons(q)):
            projected=boundary(polygon,80);a=edge_distance(feature['points'],polygon)
            b=map_coordinates(feature['distance'],[projected[:,1],projected[:,0]],order=1,mode='constant',cval=40.)
            if partial:a=np.sort(a)[:max(10,int(len(a)*.7))];b=np.sort(b)[:max(10,int(len(b)*.55))]
            parts.extend([a/np.sqrt(len(a)),b/np.sqrt(len(b))])
        if previous is not None:parts.extend([(q[:3]-np.asarray(previous['center_cam0_m']))/.08,q[3:]/.8])
        return np.concatenate(parts)
    starts=[[0.,0.],[.5,0],[-.5,0],[0,.5],[0,-.5]]if previous is None else[[0.,0.]]
    best=None
    for angles in starts:
        initial=np.r_[seed,angles];solved=least_squares(residual,initial,bounds=(np.r_[seed-.12,-2.,-2.],np.r_[seed+.12,2.,2.]),loss='soft_l1',max_nfev=120,diff_step=1e-3)
        error=float(np.mean(np.sqrt(1+residual(solved.x)**2)-1))
        if best is None or error<best[0]:best=(error,solved.x)
    m=pose(best[1]);polys=polygons(best[1]);ious=[]
    for feature,polygon in zip(features,polys):
        raster=np.zeros(feature['mask'].shape,np.uint8);cv2.fillConvexPoly(raster,np.int32(polygon),1)
        ious.append(float(np.sum(raster.astype(bool)&feature['mask'])/max(1,np.sum(raster.astype(bool)|feature['mask']))))
    raw_errors=[]
    for feature,polygon in zip(features,polys):
        projected=boundary(polygon,80)
        raw_errors.extend(edge_distance(feature['points'],polygon))
        raw_errors.extend(map_coordinates(feature['distance'],[projected[:,1],projected[:,0]],order=1,mode='constant',cval=40.))
    return dict(center_cam0_m=m[:3,3].tolist(),axis_cam0=m[:3,2].tolist(),polygons=[p.tolist()for p in polys],
        normalized_objective_rms=float(np.sqrt(np.mean(residual(best[1])**2))),point_chamfer_rms_px=float(np.sqrt(np.mean(np.square(raw_errors)))),
        mask_IoU=ious,rigid_profile_m=[.048,.080,.090],table_plane_used=False)


def reference_cup_crosscheck():
    authority();folder=OUT/'source/pilot-instance/normal-1';rows=[]
    for eye in (0,1):rows.append(min(read(folder/f'eye{eye}/rows.json'),key=lambda row:abs(row['time_s']-697.531)))
    fit=fit_free_cup(rows);candidate=estimate_support();n=np.array(candidate['normal_cam0']);bottom=np.array(fit['center_cam0_m'])-.045*np.array(fit['axis_cam0'])
    gap=float(bottom@n+candidate['offset_m']);angle=float(np.degrees(np.arccos(np.clip(n@fit['axis_cam0'],-1,1))))
    result=dict(cup=fit,independent_plane_candidate=candidate,resting_cup_bottom_gap_m=gap,axis_plane_disagreement_deg=angle,
        plane_candidate_accepted=abs(gap)<.015 and angle<15,ground_truth_metrology=False)
    write(OUT/'source/reference-cup-crosscheck.json',result);print('REFERENCE_CUP_CROSSCHECK',result,flush=True);return result


def qualified_support():
    """Use measured shape plus independent inertial up; reject bad stereo depth."""
    cup=read(OUT/'source/reference-cup-crosscheck.json')['cup'];imu=read(OUT/'source/inertial-support-check.json')
    n=np.array(imu['normal_cam0']);point=np.array(cup['center_cam0_m'])-.045*np.array(cup['axis_cam0']);offset=float(-n@point)
    accepted=imu['cup_axis_disagreement_deg']<5 and min(cup['mask_IoU'])>.85
    result=dict(normal_reference=n.tolist(),offset_m=offset,accepted_for_coarse_interaction=accepted,
        normal_source='Original recorded inertial gravity through reported imu-camera transform;0.391degagreement with separately fitted cup axis',
        support_point_source='Base of separately segmented measured rigid cup, visibly resting on mat in the reference image',
        rejected_dense_stereo_candidate=read(OUT/'source/reference-cup-crosscheck.json')['independent_plane_candidate'],
        dense_candidate_rejection='67mm base mismatch and44degaxis disagreement despite small internal residual; cannot be accepted',
        position_uncertainty_floor_m=.015,rotation_uncertainty_floor_deg=5.,
        independent_external_metrology=False,support_plane_fixed_in_reference=True,
        distinction='This is a qualified coarse task estimate with explicit15mmfloor, not independently measured table truth. Other supports such as tape are not forced onto the mat.')
    write(OUT/'source/qualified-support.json',result)
    if not accepted:raise ValueError('Inertial/known-shape source support not qualified even for coarse events')
    return result


def track_operations():
    from human_retarget_geometry import matches,solve_camera
    from depth_vla.rigid_object_state import axis_pose,mesh
    authority();support=qualified_support();cams,stereo,_,_=cameras()
    n=np.array(support['normal_reference']);offset=support['offset_m'];x=unit(np.array([1.,0,0])-n*n[0]);basis=np.column_stack([x,np.cross(n,x),n])
    with np.load(OUT/'source/reference-stereo.npz',allow_pickle=False)as cache:
        xyz=cache['xyz'];pixels=cache['p0'];valid=cache['valid'];descriptors=cache['descriptors']
    # Reference foreground is excluded before the world camera model is built.
    valid&=~((pixels[:,0]>140)&(pixels[:,0]<430)&(pixels[:,1]>170))
    valid&=~((pixels[:,0]>580)&(pixels[:,0]<750)&(pixels[:,1]>400))
    world=xyz[valid];descriptors=descriptors[valid]
    sift=cv2.SIFT_create(nfeatures=3500,contrastThreshold=.015)
    markers=read(OUT/'source/marker-motion.json')['rows'];marker_index={(r['camera'],r['device_ns']):r for r in markers}
    source=OUT/'source/corrected-instances';parents=sorted(p.name for p in source.iterdir()if p.is_dir());summaries=[]
    for parent in parents:
        destination=OUT/'source/geometry'/parent;destination.mkdir(parents=True,exist_ok=True)
        if(destination/'trajectory.json').exists():continue
        left=read(source/parent/'eye0/rows.json');right=read(source/parent/'eye1/rows.json')
        rows=[];previous_world=None;previous_camera=None;overlays=[]
        for record in reversed(left):
            authority();other=min(right,key=lambda r:abs(r['time_s']-record['time_s']));images=[cv2.resize(cv2.imread(str(_data_root.join(ROOT, r['path']))),(960,540))for r in[record,other]]
            keys,description=sift.detectAndCompute(images[0],None);matched=matches(descriptors,description)
            camera=solve_camera(np.array([world[m.queryIdx]for m in matched]),np.array([keys[m.trainIdx].pt for m in matched]),stereo)if len(matched)>=20 else dict(valid=False)
            predicted_camera=False
            if not camera.get('valid'):
                if previous_camera is None:raise ValueError('No static scene camera pose for '+parent)
                camera=previous_camera;predicted_camera=True
            rc=np.array(camera['R_cam_from_reference']);tc=np.array(camera['t_cam_from_reference_m'])
            previous=None
            if previous_world is not None:previous=dict(center_cam0_m=(rc@previous_world['center']+tc).tolist(),axis_cam0=(rc@previous_world['axis']).tolist())
            try:
                fit=fit_free_cup([record,other],previous=previous,partial=previous is not None)
                center=rc.T@(np.array(fit['center_cam0_m'])-tc);axis=rc.T@np.array(fit['axis_cam0'])
                quality='observed_candidate'if min(fit['mask_IoU'])>.5 and fit['point_chamfer_rms_px']<5 else'uncertain_partial_fit'
            except ValueError as exc:
                if previous is None:raise
                fit=dict(center_cam0_m=previous['center_cam0_m'],axis_cam0=previous['axis_cam0'],mask_IoU=[0.,0.],point_chamfer_rms_px=None,polygons=[])
                center=previous_world['center'];axis=previous_world['axis'];quality='predicted_gap';fit['reason']=str(exc)
            marker=marker_index.get((0,record['device_ns']),{}).get('palm_marker')
            palm=None
            if marker is not None:
                point=rc.T@(np.array(marker['position_cam_m'])-tc)
                palm=dict(position_reference_m=point.tolist(),position_table_m=(point@basis).tolist(),rotation_reference=(rc.T@np.array(marker['rotation'])).tolist(),corner_rms_px=marker['corner_rms_px'])
            # The lowest point is evaluated on the complete rigid collision shape.
            transform=axis_pose(center,axis);vertices=mesh(dict(kind='cup',radius_top_m=.04,radius_bottom_m=.024,height_m=.09));vertices=vertices@transform[:3,:3].T+center
            gap=float(np.min(vertices@n+offset))
            rows.append(dict(time_s=record['time_s'],camera_times_s=[record['time_s'],other['time_s']],camera=camera,camera_predicted=predicted_camera,
                center_reference_m=center.tolist(),center_table_m=(center@basis).tolist(),axis_reference=axis.tolist(),support_gap_m=gap,
                palm_marker=palm,quality=quality,fit=fit,source_paths=[r['path']for r in[record,other]],source_masks=[r['mask']for r in[record,other]],
                geometry_uncertainty_floor_m=.015,physical_contact_truth=False))
            previous_world=dict(center=center,axis=axis);previous_camera=camera
            if len(rows)%8==0 or len(rows)==1:
                panels=[]
                for eye,image in enumerate(images):
                    if fit['polygons']:cv2.polylines(image,[np.int32(fit['polygons'][eye])],True,(0,210,255),2)
                    cv2.putText(image,f'{parent} {record["time_s"]:.3f}s / gap {gap*1000:.0f}mm / {quality}',(10,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,160,255),1)
                    panels.append(image[150:510,180:650])
                overlays.append(np.concatenate(panels,axis=1))
        rows.sort(key=lambda r:r['time_s']);positions=np.array([r['center_table_m']for r in rows]);times=np.array([r['time_s']for r in rows])
        result=dict(parent=parent,frames=rows,table_basis_reference=basis.tolist(),support=support,
            source_times_s=times.tolist(),times_s=(times-times[0]).tolist(),positions_m=(positions-positions[0]).tolist(),
            rigid_geometry_m=dict(bottom_diameter=.048,rim_diameter=.080,height=.09,wall=.002),
            calibration_independently_verified=False,coarse_inertial_shape_consistency_verified=True,
            source_is_estimated_not_ground_truth=True,source_segmentation_excludes_tape_and_metal=True,
            full_anatomical_SDK_wrist_bridge_claimed=False,palm_frame='Measured ID1reference; IDs0/3not rigidly combined',
            receipt_exposure_offset_not_resolved_here=True)
        write(destination/'trajectory.json',result)
        if overlays:cv2.imwrite(str(destination/'stereo-review.jpg'),np.concatenate(overlays,axis=0))
        summaries.append(dict(parent=parent,frames=len(rows),observed=sum(r['quality']=='observed_candidate'for r in rows),max_gap_m=max(r['support_gap_m']for r in rows),
            palm_visible=sum(r['palm_marker']is not None for r in rows),source=_data_root.rel(destination, ROOT).as_posix()))
        write(OUT/'source/geometry-summary.json',dict(operations=summaries,support=support));print('SOURCE_GEOMETRY',summaries[-1],flush=True)


def cameras():
    cal=read(SESSION/'calibration.json')
    cams=[tr.FisheyeCamera.from_intrinsics(str(i),cal['reported'][f'/ego/camera/{i}/intrinsics'],scale=.5)for i in (0,1)]
    stereo=tr.StereoGeometry.from_device_transform(*cams,cal['reported_transforms']['/ego/camera/1/extrinsics'])
    rotation=stereo.rotation.T;translation=-rotation@stereo.translation
    return cams,stereo,rotation,translation


def reference_images():
    source=_data_root.data_workspace()/'outputs/retarget-whitecup-feedback-20261021/human/native-review'
    records=read(source/'frames.json')['rows'];images=[]
    for eye in (0,1):
        row=min([r for r in records if r['camera']==eye],key=lambda r:abs(r['time_s']-697.531))
        images.append(cv2.resize(cv2.imread(str(source/f'cam{eye}'/f'{row["device_ns"]}.jpg')),(960,540)))
    return images


def estimate_support():
    authority();path=OUT/'source/support-plane.json'
    if path.exists():return read(path)
    cams,stereo,rotation,translation=cameras();images=reference_images();size=(960,540)
    ks=[np.array(c.K).reshape(3,3)for c in cams];ds=[np.array(c.D)for c in cams]
    r0,r1,_,_,_=cv2.fisheye.stereoRectify(*[ks[0],ds[0],ks[1],ds[1]],size,rotation,translation,flags=cv2.CALIB_ZERO_DISPARITY,balance=.3,fov_scale=1.)
    focal=.44*size[0];cx=size[0]/2;cy=size[1]/2;baseline=float((r1@translation)[0]);virtual=np.array([[focal,0,cx],[0,focal,cy],[0,0,1.]])
    q=np.array([[1,0,0,-cx],[0,1,0,-cy],[0,0,0,focal],[0,0,-1/baseline,0]])
    maps=[cv2.fisheye.initUndistortRectifyMap(k,d,r,virtual,size,cv2.CV_32FC1)for k,d,r in zip(ks,ds,[r0,r1])]
    rect=[cv2.cvtColor(cv2.remap(im,*m,cv2.INTER_LINEAR),cv2.COLOR_BGR2GRAY)for im,m in zip(images,maps)]
    def matching(minimum):
        return cv2.StereoSGBM_create(minDisparity=minimum,numDisparities=160,blockSize=7,P1=8*49,P2=32*49,disp12MaxDiff=1,uniquenessRatio=8,speckleWindowSize=40,speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    disparity=matching(-144).compute(*rect).astype(float)/16.
    reverse=matching(-16).compute(rect[1],rect[0]).astype(float)/16.
    yy,xx=np.indices(disparity.shape);xr=np.rint(xx-disparity).astype(int)
    consistent=abs(disparity+reverse[yy,np.clip(xr,0,959)])<1.
    xyz=cv2.reprojectImageTo3D(disparity.astype(np.float32),q)@r0
    raw_roi=np.zeros((540,960),np.uint8);cv2.fillConvexPoly(raw_roi,np.array([[350,400],[500,395],[500,485],[350,485]],np.int32),1)
    inside=cv2.remap(raw_roi,*maps[0],cv2.INTER_NEAREST)>0
    gradient=np.hypot(cv2.Sobel(rect[0],cv2.CV_32F,1,0),cv2.Sobel(rect[0],cv2.CV_32F,0,1))
    valid=inside&consistent&(disparity<-3)&(disparity>-143)&(xyz[:,:,2]>.2)&(xyz[:,:,2]<1.5)&(gradient>4)
    points=xyz[valid][::2];pixels=np.stack(maps[0],-1)[valid][::2]
    if len(points)<40:raise ValueError('Independent static mat stereo has insufficient consistent points')
    rng=np.random.default_rng(222);best=None;prior=np.array([0,-.6,-.8])
    for _ in range(2400):
        a,b,c=points[rng.choice(len(points),3,replace=False)];n=np.cross(b-a,c-a);n=n/max(np.linalg.norm(n),1e-12);n=n if n@prior>0 else -n;d=-n@a;mask=abs(points@n+d)<.004
        if n@prior>.75 and(best is None or mask.sum()>best[0]):best=(int(mask.sum()),n,d,mask)
    if best is None or best[0]<40:raise ValueError('Static support plane RANSAC unsupported')
    selected=points[best[3]];fit=selected[::2];check=selected[1::2];center=fit.mean(0);_,_,vt=np.linalg.svd(fit-center);n=vt[-1];n=n if n@prior>0 else -n;d=-n@center
    rms=float(np.sqrt(np.mean((check@n+d)**2)))
    np.savez_compressed(OUT/'source/support-depth.npz',points=points,pixels=pixels,inlier=best[3])
    overlay=images[0].copy()
    for pixel in pixels[best[3]][::4]:cv2.circle(overlay,tuple(np.int32(pixel)),1,(0,220,0),-1)
    cv2.imwrite(str(OUT/'source/support-depth-inliers.jpg'),overlay)
    result=dict(normal_cam0=n.tolist(),offset_m=float(d),consistent_points=len(points),inliers=best[0],fit_points=len(fit),check_points=len(check),check_rms_m=rms,
        raw_desk_roi=[[350,400],[500,395],[500,485],[350,485]],reference_time_s=697.531,
        support_is_static_in_reference_frame=True,metric_source='Device-reported stereo calibration, independent visible static mat rays; cup silhouettes not fitted to this plane',
        check_is_spatial_holdout_not_independent_metrology=True,physical_calibration_ground_truth=False)
    write(path,result);print('INDEPENDENT_STATIC_SUPPORT',result,flush=True);return result


if __name__=='__main__':
    import sys
    if '--track'in sys.argv:track_operations()
    elif '--crosscheck'in sys.argv:reference_cup_crosscheck()
    else:estimate_support()
