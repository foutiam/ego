"""Reconstruct bounded stereo scene candidates without changing recordings or old fits."""
from __future__ import annotations

import argparse
import base64
import time

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull

from retarget_timeline_compute import ROOT, OUT, SESSION, read, save, sha, stereo_geometry, tracking
from retarget_support_continuity import plane_fit
from human_retarget_geometry import matches

REVIEW=OUT/'depth-scene-review'
SIZE=(960,720)
RECT_K=np.array([[320.,0,480.],[0,320.,360.],[0,0,1.]])
# Source-reviewed patches stay above the front desk edge and exclude the cup/phone.
TABLE_POLYGONS=[[[274,390],[310,394],[322,407],[277,412]],
                [[290,419],[325,425],[325,443],[290,436]],
                [[468,388],[490,392],[493,412],[469,411]],
                [[469,425],[486,428],[486,460],[469,455]],
                [[329,393],[360,394],[359,408],[331,407]]]
PROXY_POLYGONS=[[[345,429],[443,432],[441,460],[345,455]]]
DESK_BOUNDARY=[[245,345],[385,252],[535,261],[743,376],[765,510],[656,534],[246,448]]


def unit(value):
    value=np.asarray(value,float)
    return value/max(np.linalg.norm(value),1e-12)


def calibration(stereo,prepared):
    """Bounded relative-pose refinement; held-out frames never enter the fit."""
    path=REVIEW/'derived-stereo-calibration.json'
    if path.exists():return read(path)
    rotation=stereo.rotation.T;translation=-rotation@stereo.translation;baseline=np.linalg.norm(translation)
    cameras=[stereo.camera0,stereo.camera1];sift=cv2.SIFT_create(nfeatures=4500);sets={}
    for index in [0,6,12,25,36,109]:
        row=prepared['analysis_frames'][index]
        images=[cv2.imread(str(SESSION/'derived'/row[k]),0) for k in ['image','image1']]
        features=[sift.detectAndCompute(image,None) for image in images];links=matches(features[0][1],features[1][1])
        pixels=[np.array([features[j][0][m.queryIdx if j==0 else m.trainIdx].pt for m in links]) for j in [0,1]]
        xy=[cv2.fisheye.undistortPoints(p.reshape(-1,1,2),np.array(c.K).reshape(3,3),np.array(c.D)).reshape(-1,2)
            for p,c in zip(pixels,cameras)]
        sets[index]=[np.c_[a,np.ones(len(a))] for a in xy]

    def transform(q):
        r=cv2.Rodrigues(q[:3])[0]@rotation;t=translation+np.r_[0,q[3:]]
        return r,unit(t)*baseline

    def error(q,a,b):
        r,t=transform(q);cross=np.array([[0,-t[2],t[1]],[t[2],0,-t[0]],[-t[1],t[0],0]])
        e=cross@r;v=a@e.T;u=b@e
        return np.sum(b*v,axis=1)/np.sqrt(np.sum(v[:,:2]**2+u[:,:2]**2,axis=1))*320

    train=[]
    for index in [0,6,12]:
        a,b=sets[index];valid=abs(error(np.zeros(5),a,b))<4;train.append((a[valid],b[valid]))
    def residual(q):return np.r_[*[error(q,a,b) for a,b in train],q[:3]/.02,q[3:]/.005]
    solved=least_squares(residual,np.zeros(5),loss='soft_l1',f_scale=.4,
                         bounds=([-0.03]*3+[-.01]*2,[.03]*3+[.01]*2),max_nfev=120)
    r,t=transform(solved.x);records=[]
    for index,(a,b) in sets.items():
        prior=abs(error(np.zeros(5),a,b));valid=prior<4;after=abs(error(solved.x,a,b))
        records.append(dict(index=index,train=index in [0,6,12],all_count=len(a),fixed_device_screen_count=int(valid.sum()),
                            before_median=float(np.median(prior[valid])),after_median=float(np.median(after[valid])),
                            before_p90=float(np.quantile(prior[valid],.9)),after_p90=float(np.quantile(after[valid],.9))))
    result=dict(rotation_cam1_from_cam0=r.tolist(),translation_cam1_from_cam0_m=t.tolist(),baseline_m=float(baseline),
                delta=solved.x.tolist(),records=records,train_indices=[0,6,12],holdout_indices=[25,36,109],
                device_scale_independently_validated=False,uses_offline_calibration=True)
    save(path,result);return result


class StereoDepth:
    def __init__(self,stereo,derived,scale=1):
        self.stereo=stereo;self.maps=[]
        self.scale=scale;self.size=(SIZE[0]*scale,SIZE[1]*scale);self.intrinsic=RECT_K.copy();self.intrinsic[:2]*=scale
        r=np.array(derived['rotation_cam1_from_cam0']);t=np.array(derived['translation_cam1_from_cam0_m'])
        k=[np.array(c.K).reshape(3,3) for c in [stereo.camera0,stereo.camera1]]
        self.r0,r1,*_=cv2.stereoRectify(k[0],None,k[1],None,(960,540),r,t,flags=cv2.CALIB_ZERO_DISPARITY)
        self.tx=float((r1@t)[0]);self.left_min=-128 if self.tx>0 else 0
        for camera,rr in zip([stereo.camera0,stereo.camera1],[self.r0,r1]):
            intrinsic=np.array(camera.K).reshape(3,3).copy();intrinsic[:2]*=scale
            self.maps.append(cv2.fisheye.initUndistortRectifyMap(intrinsic,np.array(camera.D),rr,self.intrinsic,self.size,cv2.CV_32FC1))
        self.left_min*=scale
        options=dict(numDisparities=128*scale,blockSize=5,P1=8*25,P2=32*25,uniquenessRatio=10,
                     speckleWindowSize=100,speckleRange=2,disp12MaxDiff=1,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        self.left=cv2.StereoSGBM_create(minDisparity=self.left_min,**options)
        self.right=cv2.StereoSGBM_create(minDisparity=0 if self.tx>0 else -128*scale,**options)

    def compute(self,images):
        rect=[cv2.remap(image,*maps,cv2.INTER_LINEAR) for image,maps in zip(images,self.maps)]
        gray=[cv2.cvtColor(image,cv2.COLOR_BGR2GRAY) for image in rect]
        disparity=self.left.compute(*gray).astype(np.float32)/16
        reverse=self.right.compute(*gray[::-1]).astype(np.float32)/16
        yy,xx=np.indices(disparity.shape);xr=np.rint(xx-disparity).astype(int);clipped=np.clip(xr,0,self.size[0]-1)
        lr=abs(disparity+reverse[yy,clipped])
        means=[cv2.boxFilter(image.astype(np.float32),-1,(7,7)) for image in gray]
        variance=cv2.boxFilter(gray[0].astype(np.float32)**2,-1,(7,7))-means[0]**2
        photo=abs((gray[0]-means[0])-(gray[1][yy,clipped]-means[1][yy,clipped]))
        warped=gray[1][yy,clipped].astype(np.float32);warped_mean=cv2.boxFilter(warped,-1,(7,7))
        warped_variance=cv2.boxFilter(warped*warped,-1,(7,7))-warped_mean**2
        covariance=cv2.boxFilter(gray[0].astype(np.float32)*warped,-1,(7,7))-means[0]*warped_mean
        ncc=covariance/np.sqrt(np.maximum(variance*warped_variance,1))
        fx=self.intrinsic[0,0];cx=self.intrinsic[0,2];cy=self.intrinsic[1,2]
        z=-fx*self.tx/np.where(abs(disparity)>1,disparity,np.nan)
        xyz=np.stack([(xx-cx)*z/fx,(yy-cy)*z/fx,z],axis=-1)@self.r0
        sigma=abs(fx*self.tx/np.maximum(abs(disparity),.1)**2)*(.35+.5*lr)
        valid=(disparity>self.left_min)&(disparity*self.tx<0)&(abs(disparity)>4)&(xr>=0)&(xr<self.size[0])&(lr<.8)&(variance>12)&(photo<18)&(ncc>.8)
        for maps,xindex in [(self.maps[0],xx),(self.maps[1],clipped)]:
            mx=maps[0][yy,xindex];my=maps[1][yy,xindex]
            valid&=(mx>=3)&(mx<960*self.scale-3)&(my>=3)&(my<540*self.scale-3)
        valid&=np.isfinite(xyz).all(axis=-1)&(xyz[:,:,2]>.2)&(xyz[:,:,2]<2.)&(sigma<.035)
        pixels=np.stack(self.maps[0],axis=-1)/self.scale
        return dict(rect=rect,points=xyz[valid],pixels=pixels[valid],colors=rect[0][valid][:,::-1],
                    valid_count=int(valid.sum()),lr_median_px=float(np.median(lr[valid])) if valid.any() else None,
                    sigma_m=sigma[valid],rect_valid=valid,rect_disparity=disparity)


def table_candidate(points,pixels,polygons,min_extent=.08,tolerance=.015):
    mask=np.zeros((540,960),np.uint8)
    for polygon in polygons:
        if np.isfinite(polygon).all():cv2.fillPoly(mask,[np.int32(polygon)],255)
    xy=np.int32(np.clip(pixels,[0,0],[959,539]));selected=mask[xy[:,1],xy[:,0]]>0
    # Deterministic thinning preserves spatial coverage, rather than a random point cap.
    selected&=(np.floor(pixels[:,0]).astype(int)%2==0)&(np.floor(pixels[:,1]).astype(int)%2==0)
    xyz=points[selected];pix=pixels[selected];result=dict(available=False,status='INSUFFICIENT_TABLE_POINTS',roi_points=len(xyz))
    if len(xyz)<80:return result
    held=((np.floor(pix[:,0]/20)+3*np.floor(pix[:,1]/20)).astype(int)%4)==0
    train=xyz[~held];best=np.zeros(len(train),bool);rng=np.random.default_rng(17)
    if held.sum()<20:return result
    for _ in range(550):
        sample=train[rng.choice(len(train),3,replace=False)];normal=unit(np.cross(sample[1]-sample[0],sample[2]-sample[0]))
        if np.linalg.norm(normal)<.9:continue
        inliers=abs((train-sample[0])@normal)<.0075
        if inliers.sum()>best.sum():best=inliers
    if best.sum()<30:return result
    normal,offset,_=plane_fit(train[best]);residual=abs(xyz@normal+offset)
    held_rms=float(np.sqrt(np.mean(residual[held]**2)));fraction=float(np.mean(residual<.010))
    anchor=-offset*normal;u=unit(np.cross(normal,[1,0,0]));v=np.cross(normal,u)
    uv=(xyz[residual<.010]-anchor)@np.array([u,v]).T
    extent=np.ptp(uv,axis=0);accepted=held_rms<tolerance and fraction>.65 and min(extent)>min_extent
    # Grow only onto observed near-plane samples within a bounded extension of the ROI.
    alluv=(points-anchor)@np.array([u,v]).T
    lower=uv.min(axis=0)-.12;upper=uv.max(axis=0)+.12
    grown=(abs(points@normal+offset)<.010)&np.all((alluv>=lower)&(alluv<=upper),axis=1)
    footprint=alluv[grown];hull=ConvexHull(footprint)
    vertices=anchor+footprint[hull.vertices,:1]*u+footprint[hull.vertices,1:]*v
    result.update(available=bool(accepted),status='QUALITY_SCREENED_TABLE_CANDIDATE' if accepted else 'TABLE_SCREEN_FAILED',
        normal_cam0=normal.tolist(),offset_cam0_m=float(offset),anchor_cam0_m=anchor.tolist(),axis_u_cam0=u.tolist(),axis_v_cam0=v.tolist(),
        vertices_cam0_m=vertices.tolist(),extent_m=extent.tolist(),training_points=len(train),heldout_points=int(held.sum()),
        heldout_all_roi_rms_m=held_rms,roi_inlier_fraction=fraction,observed_plane_points=int(grown.sum()),
        independently_validated=False,support_constraint_applied=False)
    return result


def components(cloud,plane):
    if not plane['available']:return []
    xyz=cloud['points'];anchor=np.array(plane['anchor_cam0_m']);n=np.array(plane['normal_cam0'])
    u=np.array(plane['axis_u_cam0']);v=np.array(plane['axis_v_cam0']);basis=np.array([u,v,n]);local=(xyz-anchor)@basis.T
    vertices=(np.array(plane['vertices_cam0_m'])-anchor)@basis.T;lower=vertices[:,:2].min(axis=0);upper=vertices[:,:2].max(axis=0)
    chosen=(local[:,2]>.012)&(local[:,2]<.35)&np.all((local[:,:2]>=lower)&(local[:,:2]<=upper),axis=1)
    foreground=local[chosen];original=np.flatnonzero(chosen)
    if len(foreground)<35:return []
    bins=np.floor((foreground[:,:2]-lower)/.008).astype(int);shape=np.ceil((upper-lower)/.008).astype(int)+1
    occupancy=np.zeros(tuple(shape[::-1]),np.uint8);occupancy[bins[:,1],bins[:,0]]=1
    occupancy=cv2.morphologyEx(occupancy,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    count,labels=cv2.connectedComponents(occupancy,connectivity=8);assigned=labels[bins[:,1],bins[:,0]];result=[]
    for label in range(1,count):
        selected=assigned==label
        if selected.sum()<35:continue
        values=foreground[selected];low=np.quantile(values,.02,axis=0);high=np.quantile(values,.98,axis=0)
        if min(high[:2]-low[:2])<.015 or high[2]<.022:continue
        low[2]=max(.0,low[2]);corners=[]
        for bits in range(8):corners.append((anchor+(np.where([(bits>>j)&1 for j in range(3)],high,low)@basis)).tolist())
        result.append(dict(component_id=len(result)+1,kind='unidentified_visible_foreground',points=int(selected.sum()),
                           vertices_cam0_m=corners,visible_extent_m=(high-low).tolist(),height_above_plane_m=float(high[2]),
                           height_relative_to_proxy_not_verified_table=plane.get('kind')=='thin_object_top_surface_proxy',
                           complete_object_dimensions=False,may_include_hand_or_multiple_objects=True,object_identity_verified=False))
    return sorted(result,key=lambda c:c['points'],reverse=True)[:12]


def depth_image(cloud):
    depth=np.zeros((540,960),np.float32);p=np.rint(cloud['pixels']).astype(int);z=cloud['points'][:,2]
    ok=(p[:,0]>=0)&(p[:,0]<960)&(p[:,1]>=0)&(p[:,1]<540)
    depth[p[ok,1],p[ok,0]]=z[ok]
    mapped=cv2.applyColorMap(np.uint8(np.clip((depth-.2)/1.3,0,1)*255),cv2.COLORMAP_TURBO)
    mapped[depth==0]=[16,16,16]
    return mapped,depth


def model_polygons(plane,stereo,camera,first_camera,polygons=TABLE_POLYGONS):
    if not plane.get('available') or not camera.get('valid'):return polygons
    # A fixed plane is used only to transport the reviewed ROI; current stereo refits it.
    first_r=np.array(first_camera['R_cam_from_reference']);first_t=np.array(first_camera['t_cam_from_reference_m'])
    r=np.array(camera['R_cam_from_reference']);t=np.array(camera['t_cam_from_reference_m']);n=np.array(plane['normal_cam0']);d=plane['offset_cam0_m']
    result=[]
    for polygon in polygons:
        rays=cv2.fisheye.undistortPoints(np.array(polygon,float).reshape(-1,1,2),np.array(stereo.camera0.K).reshape(3,3),np.array(stereo.camera0.D)).reshape(-1,2)
        rays=np.c_[rays,np.ones(len(rays))];points=rays*(-d/(rays@n))[:,None]
        reference=(points-first_t)@first_r;current=reference@r.T+t
        result.append(tracking.project_points(current,stereo.camera0).tolist())
    return result


def support_proxy(cloud,stereo,camera,first_camera,initial):
    polygons=model_polygons(initial,stereo,camera,first_camera,PROXY_POLYGONS) if initial else PROXY_POLYGONS
    plane=table_candidate(cloud['points'],cloud['pixels'],polygons,min_extent=.025,tolerance=.008)
    plane.update(kind='thin_object_top_surface_proxy',table_identity_verified=False,object_thickness_m=None,
                 proxy_height_offset_to_table_unknown=True,roi_polygons_cam0_px=polygons)
    if plane.get('available'):
        boundary=model_polygons(initial,stereo,camera,first_camera,[DESK_BOUNDARY])[0] if initial else DESK_BOUNDARY
        rays=cv2.fisheye.undistortPoints(np.array(boundary,float).reshape(-1,1,2),np.array(stereo.camera0.K).reshape(3,3),np.array(stereo.camera0.D)).reshape(-1,2)
        rays=np.c_[rays,np.ones(len(rays))];normal=np.array(plane['normal_cam0']);offset=plane['offset_cam0_m']
        intersections=rays*(-offset/(rays@normal))[:,None]
        plane['observed_patch_vertices_cam0_m']=plane['vertices_cam0_m']
        plane['vertices_cam0_m']=intersections.tolist()
        plane['footprint_source']='Image-reviewed desk boundary, extended as planar hypothesis; occluded interior is not measured'
        plane['status']='PLANAR_PROXY_ONLY_NOT_VERIFIED_TABLE'
    return plane


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--indices',default='all');parser.add_argument('--native',action='store_true');args=parser.parse_args()
    REVIEW.mkdir(exist_ok=True);prepared=read(OUT/'prepared.json');stereo=stereo_geometry();derived=calibration(stereo,prepared)
    held=[r for r in derived['records'] if not r['train']]
    if not all(r['after_median']<.5 and r['after_p90']<1.5 and r['after_median']<r['before_median'] for r in held):
        raise RuntimeError('Derived stereo calibration failed its predeclared held-out epipolar screen')
    engine=StereoDepth(stereo,derived,2 if args.native else 1);cameras=read(OUT/'support-continuity-review/object-tracking.json')['cameras']
    indices=list(range(len(prepared['analysis_frames']))) if args.indices=='all' else [int(x) for x in args.indices.split(',')]
    initial=None;records=[];start=time.monotonic();algorithm=sha(ROOT/'scripts/retarget_depth_scene.py')
    for index in indices:
        row=prepared['analysis_frames'][index];path=REVIEW/f'frame-{index:03d}.json'
        if path.exists() and read(path).get('algorithm_sha256')==algorithm and read(path).get('native_resolution')==args.native:
            record=read(path)
        else:
            images=[cv2.imread(str((REVIEW/'native' if args.native else SESSION/'derived')/row[k])) for k in ['image','image1']]
            if any(image is None for image in images):raise RuntimeError('Required source images are missing')
            cloud=engine.compute(images);polygons=model_polygons(initial,stereo,cameras[index],cameras[0]) if initial else TABLE_POLYGONS
            plane=table_candidate(cloud['points'],cloud['pixels'],polygons)
            proxy=support_proxy(cloud,stereo,cameras[index],cameras[0],initial)
            support=plane if plane['available'] else proxy
            if plane['available']:support.update(kind='depth_table_candidate',table_identity_verified=False)
            if support.get('available') and cameras[index].get('valid'):
                r=np.array(cameras[index]['R_cam_from_reference']);t=np.array(cameras[index]['t_cam_from_reference_m'])
                n=np.array(support['normal_cam0']);support.update(normal_reference=(r.T@n).tolist(),
                    offset_reference_m=float(support['offset_cam0_m']+n@t),reference_camera_independently_validated=False)
            depth,values=depth_image(cloud);cv2.imwrite(str(REVIEW/f'depth-{index:03d}.jpg'),depth,[cv2.IMWRITE_JPEG_QUALITY,82])
            np.savez_compressed(REVIEW/f'cloud-{index:03d}.npz',points_cam0_m=cloud['points'].astype(np.float32),
                colors_rgb=cloud['colors'],pixels_cam0_px=cloud['pixels'],depth_cam0_m=values,depth_sigma_model_m=cloud['sigma_m'])
            stride=max(1,int(np.ceil(len(cloud['points'])/2600)));sample=np.arange(0,len(cloud['points']),stride)
            record=dict(index=index,t_s=row['t_s'],session=prepared['session'],algorithm_sha256=algorithm,source_images=[row[k] for k in ['image','image1']],
                source_image_sha256=[sha(SESSION/'derived'/row[k]) for k in ['image','image1']],stereo_delta_ms=row['stereo_delta_ms'],
                point_count=cloud['valid_count'],left_right_median_px=cloud['lr_median_px'],table=plane,support_surface=support,
                components=components(cloud,support),roi_polygons_cam0_px=polygons,
                cloud_xyzrgb=np.c_[np.round(cloud['points'][sample],5),cloud['colors'][sample]].tolist(),
                depth_image=f'depth-{index:03d}.jpg',depth_range_m=[.2,1.5],unobserved_depth_filled=False,native_resolution=args.native,
                uses_fixed_offline_stereo_refinement=True,uses_future_object_frames=False,qualified_global_pose=False,eligible_for_training=False)
            save(path,record)
        if index==0:initial=record['support_surface']
        records.append(record)
        if len(records)%20==0 or len(records)==len(indices):
            save(REVIEW/'progress.json',dict(completed=len(records),total=len(indices),elapsed_s=round(time.monotonic()-start,1),active=len(records)<len(indices)))
    save(REVIEW/'scene-reconstruction.json',dict(session=prepared['session'],computed_sha256=sha(OUT/'computed.json'),calibration=derived,
         frames=records,summary=dict(frames=len(records),screened_table_candidates=sum(r['table']['available'] for r in records),
         screened_planar_proxies=sum(r['support_surface']['available'] and not r['table']['available'] for r in records),
         min_cloud_points=min(r['point_count'] for r in records),max_cloud_points=max(r['point_count'] for r in records),
         new_physics_steps=0,new_training_updates=0),uses_offline_calibration=True,depth_method='OpenCV fisheye maps and bidirectional SGBM',independently_validated=False))
    print({'frames':len(records),'table_screens':sum(r['table']['available'] for r in records),'elapsed_s':round(time.monotonic()-start,2)})


if __name__=='__main__':main()
