"""Fit one immutable cup to two tracked visible masks with temporal regularization."""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from retarget_cup_video_track import BASE,SID,ROOT
from retarget_rigid_session import load_data,geometry,OUT
from retarget_review_events import read,write
from depth_vla.rigid_object_state import axis_pose,mesh
from retarget_continuous_compute import project

SHAPE=dict(kind='cup',radius_top_m=.04,radius_bottom_m=.0275,height_m=.098,wall_m=.001)
VERTICES=mesh(SHAPE)


def object_pose(q):
    az,theta=q[3:];axis=np.array([np.cos(az)*np.sin(theta),np.sin(az)*np.sin(theta),np.cos(theta)])
    return axis_pose(q[:3],axis)


def boundary(polygon,count=64):
    a=np.vstack([polygon,polygon[:1]]);length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(a,axis=0),axis=1))]
    s=np.arange(count)*length[-1]/count
    return np.c_[np.interp(s,length,a[:,0]),np.interp(s,length,a[:,1])]


def outside_distance(points,polygon):
    a=polygon;b=np.roll(a,-1,axis=0);edge=b-a;delta=points[:,None]-a
    u=np.clip(np.sum(delta*edge,axis=2)/np.maximum(np.sum(edge*edge,axis=1),1e-8),0,1)
    distances=np.linalg.norm(delta-u[:,:,None]*edge,axis=2).min(axis=1)
    cross=edge[:,0]*delta[:,:,1]-edge[:,1]*delta[:,:,0]
    inside=(cross.min(axis=1)>=-1e-6)|(cross.max(axis=1)<=1e-6)
    return np.where(inside,0,distances)


def mask_features(path):
    mask=cv2.imread(str(path),0)>0
    contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not contours or mask.sum()<50:return None
    contour=max(contours,key=cv2.contourArea).reshape(-1,2).astype(float)
    if len(contour)<10:return None
    selected=contour[np.linspace(0,len(contour)-1,64).astype(int)]
    moments=cv2.moments(mask.astype(np.uint8));centroid=np.array([moments['m10'],moments['m01']])/moments['m00']
    return dict(mask=mask,points=selected,centre=centroid,area=int(mask.sum()),
        distance=cv2.distanceTransform((~mask).astype(np.uint8),cv2.DIST_L2,3))


def main():
    global SID,SHAPE,VERTICES
    parser=argparse.ArgumentParser();parser.add_argument('attempt');parser.add_argument('--session',default=SID);parser.add_argument('--masks-from');args=parser.parse_args();SID=args.session
    profile=read(ROOT/'configs/retarget-video-objects.json')['sessions'].get(SID)
    if not profile:raise ValueError('No same-session immutable object model')
    SHAPE=profile['shape'];VERTICES=mesh(SHAPE);target=(BASE/args.attempt).resolve()
    if not _data_root.within(target, BASE.resolve()):raise ValueError('Attempt path escaped output root')
    if (target/'fit-report.json').exists():raise SystemExit('Fit attempt exists; preserve it')
    source=(BASE/(args.masks_from or args.attempt)).resolve();target.mkdir(parents=True,exist_ok=True)
    if not _data_root.within(source, BASE.resolve()):raise ValueError('Mask source escaped output root')
    data=load_data(SID);started=time.monotonic();rows=[read(source/f'mask-track-{eye}.json') for eye in (0,1)]
    bindings=[{r['analysis_index']:r for r in track if r['analysis_index'] is not None} for track in rows]
    end=min(max(b) for b in bindings);stereo,cameras=geometry(_data_root.data_workspace()/'outputs/capture-station/sessions'/SID,data['depth_scene_review']['calibration'])
    r=stereo.rotation.T;t=-r@stereo.translation;previous=None;output=[];old=read(OUT/'rigid-state'/SID/'report.json')
    writer=cv2.VideoWriter(str(target/'moving-cup-comparison.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),5,(1440,810));examples=[]
    for index,frame in enumerate(data['computed']['frames'][:end+1]):
        features=[mask_features(_data_root.join(ROOT, b[index]['mask'])) for b in bindings];available=[i for i,f in enumerate(features) if f is not None]
        if previous is None:
            if len(available)<2:continue
            rays=[]
            for eye,f in enumerate(features):
                k=np.array(cameras[eye]['K'],float).reshape(3,3);k[:2]*=.5
                rays.append(cv2.fisheye.undistortPoints(f['centre'].reshape(1,1,2),k,np.array(cameras[eye]['D'])).reshape(2))
            xyz=cv2.triangulatePoints(np.c_[np.eye(3),np.zeros(3)],np.c_[r,t],rays[0][:,None],rays[1][:,None]);centre=(xyz[:3]/xyz[3]).ravel()
            previous=np.r_[np.clip(centre,[-1,-1,.18],[1,1,1.5]),-np.pi/2,np.arccos(-.55)]
        initial=previous.copy()
        if output and features[0] is not None and output[-1].get('mask_centre'):
            delta=features[0]['centre']-output[-1]['mask_centre'];initial[:2]+=delta*previous[2]/(cameras[0]['K'][0]*.5)
        if len(available)==2:
            rays=[]
            for eye,f in enumerate(features):
                k=np.array(cameras[eye]['K'],float).reshape(3,3);k[:2]*=.5
                rays.append(cv2.fisheye.undistortPoints(f['centre'].reshape(1,1,2),k,np.array(cameras[eye]['D'])).reshape(2))
            homogeneous=cv2.triangulatePoints(np.c_[np.eye(3),np.zeros(3)],np.c_[r,t],rays[0][:,None],rays[1][:,None]);triangulated=(homogeneous[:3]/homogeneous[3]).ravel()
            if np.isfinite(triangulated).all() and .15<triangulated[2]<1.7:
                initial[:3]=.25*initial[:3]+.75*triangulated
        initial=np.clip(initial,[-.99,-.99,.151,-99,-99],[.99,.99,1.69,99,99])
        def polygons(q):
            pose=object_pose(q);points=VERTICES@pose[:3,:3].T+pose[:3,3]
            return [cv2.convexHull(project(points if eye==0 else points@r.T+t,cameras[eye]).astype(np.float32)).reshape(-1,2).astype(float) for eye in range(2)]
        def residual(q):
            parts=[];polys=polygons(q)
            for eye in available:
                f=features[eye];edge=boundary(polys[eye]);outside=outside_distance(f['points'],polys[eye])
                dist=map_coordinates(f['distance'],[edge[:,1],edge[:,0]],order=1,mode='constant',cval=50)
                # Occluded model edges may be absent; a fixed trimmed fraction avoids
                # making hidden cup edges into observed hand/cup boundaries.
                parts.extend([outside,np.sort(dist)[:42]])
            if not parts:return np.r_[(q[:3]-initial[:3])/.01,(q[3:]-initial[3:])/.1]
            return np.r_[np.concatenate(parts),(q[:3]-initial[:3])/.03*2,(q[3:]-previous[3:])/.35]
        fit=least_squares(residual,initial,bounds=([-1,-1,.15,-100,-100],[1,1,1.7,100,100]),loss='soft_l1',f_scale=2,max_nfev=45,diff_step=1e-3)
        q=fit.x;pose=object_pose(q);polys=polygons(q);errors=[];ious=[]
        for eye in available:
            errors.extend(outside_distance(features[eye]['points'],polys[eye]));rendered=np.zeros((540,960),np.uint8)
            cv2.fillConvexPoly(rendered,np.rint(polys[eye]).astype(int),1);mask=features[eye]['mask']
            ious.append(float(np.sum(rendered.astype(bool)&mask)/max(1,np.sum(rendered.astype(bool)|mask))))
        error=float(np.sqrt(np.mean(np.array(errors)**2))) if errors else None
        valid=bool(available and error is not None and error<8 and min(ious)>.1)
        if valid or len(available)==2 and error is not None and error<30:previous=q
        else:pose=object_pose(initial);previous=initial
        mode='stereo_visible_shape_candidate' if valid and len(available)==2 else 'monocular_temporal_candidate' if valid else 'motion_prediction_unqualified'
        row=dict(index=index,t_s=frame['t_s'],pose_cam0=pose.tolist(),mode=mode,visible_eyes=available,
            mask_contours=[b[index]['contour'] for b in bindings],mask_centre=None if features[0] is None else features[0]['centre'].tolist(),
            visible_outside_model_rms_px=error,full_mask_iou=ious,qualified=False,eligible_for_training=False,
            uses_future_observations=False,shape_rigid=True,scale=1.,pose_current_assumed=valid,
            shape_axis_yaw_unobserved=True)
        row['optimizer_converged']=bool(fit.success)
        output.append(row)
        image=cv2.imread(str(source/'frames-0'/f'{bindings[0][index]["index"]:05d}.jpg'))
        overlay=image.copy()
        for contour in row['mask_contours'][:1]:
            if contour:cv2.polylines(image,[np.int32(contour)],True,(80,255,80),2)
        cv2.polylines(image,[np.int32(polys[0])],True,(255,220,60),2)
        if old['frames'][index].get('pose_cam0'):
            matrix=np.array(old['frames'][index]['pose_cam0']);uv=project(VERTICES@matrix[:3,:3].T+matrix[:3,3],cameras[0]);cv2.polylines(overlay,[cv2.convexHull(uv.astype(np.float32)).astype(int)],True,(90,90,255),2)
        cv2.putText(image,f'NEW mask + fixed-shape candidate / t={frame["t_s"]:.3f}s / metric accuracy UNQUALIFIED',(12,25),0,.55,(40,255,255),1)
        cv2.putText(overlay,'PREVIOUS model / red may be stale ghost',(12,25),0,.6,(90,90,255),1)
        canvas=np.vstack([np.hstack([cv2.resize(overlay,(720,405)),cv2.resize(image,(720,405))]),np.zeros((405,1440,3),np.uint8)])
        # Detail crops share the current visual object's location, with full views above.
        c=features[0]['centre'] if features[0] is not None else np.array([480,400]);x=int(np.clip(c[0]-130,0,700));y=int(np.clip(c[1]-100,0,340))
        canvas[405:]=np.hstack([cv2.resize(overlay[y:y+200,x:x+260],(720,405)),cv2.resize(image[y:y+200,x:x+260],(720,405))]);writer.write(canvas)
        if index in [0,10,20,30,40,60,100,200,300,400,520]:examples.append(cv2.resize(canvas,(960,540)))
        if index%20==0:write(target/'fit-progress.json',dict(completed=index+1,total=end+1))
    writer.release()
    if examples:cv2.imwrite(str(target/'shape-comparison.jpg'),np.vstack(examples))
    report=dict(session=SID,source_revision=data['cache_revision'],frames=output,shape=SHAPE,vertices_object_m=VERTICES.tolist(),
        summary=dict(total=len(output),stereo=sum(f['mode']=='stereo_visible_shape_candidate' for f in output),predicted=sum(not f['pose_current_assumed'] for f in output)),
        runtime_seconds=time.monotonic()-started,metric_pose_qualified=False,llm_frame_calls=0,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        mask_attempt=args.masks_from or args.attempt,
        limitations=['Mask persistence does not verify metric pose','Trimmed silhouette residuals permit occlusion but cannot recover arbitrary hidden motion','Cup axis yaw is unobserved; no table support truth applied'])
    write(target/'fit-report.json',report);print(json.dumps(report['summary']))


if __name__=='__main__':main()
