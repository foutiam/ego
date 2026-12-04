"""Rigid hand localization from recovered tags and visible glove-mask evidence.

SDK joints remain immutable. The capsule/palm envelope is a fixed approximation
used for image alignment; its fitted residual is not anatomical ground truth.
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import argparse
import hashlib
import time
from pathlib import Path
import av
import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from retarget_continuous_compute import project
from retarget_hand_palm_continuity import palm_normal, unit
from retarget_review_events import read, write
from retarget_rigid_session import OUT, ROOT, decode, geometry, load_data


def surface_points(local):
    normal = palm_normal(local)
    lateral = unit(local[6]-local[21])
    points = []
    mcps = local[[6, 11, 16, 21]]
    for u in np.linspace(0, 1, 8):
        q = u*3; a = min(int(q), 2); tip = mcps[a]*(1-(q-a))+mcps[a+1]*(q-a)
        wrist = (.5-u)*.05*lateral
        for v in np.linspace(0, 1, 8):
            for sign in [-1, 1]:points.append(wrist*(1-v)+tip*v+sign*.009*normal)
    for start, end, radius in [(1, 4, .010), (6, 9, .0085), (11, 14, .0085), (16, 19, .008), (21, 24, .007)]:
        for a in range(start, end):
            direction = unit(local[a+1]-local[a]); tangent = np.cross(direction, normal)
            if np.linalg.norm(tangent) < 1e-8:tangent = np.cross(direction, lateral)
            tangent = unit(tangent); other = np.cross(direction, tangent)
            for v in np.linspace(0, 1, 4):
                center = local[a]*(1-v)+local[a+1]*v
                for theta in np.arange(8)*np.pi/4:points.append(center+radius*(tangent*np.cos(theta)+other*np.sin(theta)))
    return np.array(points)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    out=args.out;data=load_data(read(out/'initial-frames.json')['session']);old=read(out/'before/tracks.json');recovery=read(out/'tag-recovery/hand-gap-review.json');masks=out/'hand-masks';summary=read(masks/'summary.json')
    if summary['replay_revision']!=data['cache_revision'] or recovery['replay_revision']!=data['cache_revision']:raise ValueError('Source revision mismatch')
    stereo,cameras=geometry(_data_root.data_workspace()/'outputs/capture-station/sessions'/data['session']);camera_report=read(OUT/'static-support'/data['session']/'report.json');tracks=[read(masks/f'track-{e}.json') for e in [0,1]];started=time.monotonic()
    rows={};excluded=[];orientation_sources={v['index']:v['source'] for v in recovery['marker_evidence']}
    for record in recovery['frames']:
        i=record['index'];f=data['computed']['frames'][i];s=min(data['skeleton'],key=lambda s:abs(s['source_t_s']-f['t_s']));h=record['hand'];row=dict(index=i,t_s=f['t_s'],local=np.array(s['positions_local']),sample=s,R=np.array(h['rotation_cam_from_wrist']),t=np.array(h['translation_cam_m']),source=h,views=[]);row['surface']=surface_points(row['local'])
        for eye in [0,1]:
            item=next(v for v in tracks[eye] if v['analysis_index']==i);mask=cv2.imread(str(masks/f'masks-{eye}'/f'{item["local_index"]:05d}.png'),0)>0
            usable=mask.sum()>500 and not(eye==0 and camera_report['frames'][i]['camera_mode']!='observed_camera_candidate')
            if not usable:excluded.append(dict(index=i,eye=eye,reason='Missing/low-confidence source image or mask'))
            yy,xx=np.where(mask);indices=np.linspace(0,len(xx)-1,min(180,len(xx))).astype(int);pixels=np.c_[xx[indices],yy[indices]].astype(float);distance=cv2.distanceTransform((~mask).astype(np.uint8),cv2.DIST_L2,5)
            row['views'].append(dict(usable=usable,mask=mask,distance=distance,pixels=pixels))
        rows[i]=row
    normal=palm_normal(rows[32]['local']);u=unit(np.cross(normal,[0,0,1.]));v=unit(np.cross(normal,u));limit=np.deg2rad(20)/np.sqrt(2)

    def delta(q):return Rotation.from_rotvec(u*q[0]+v*q[1]).as_matrix()@Rotation.from_rotvec(normal*q[2]).as_matrix()
    def place(row,q,shift=None):return row['R']@delta(q),row['t']+row['R']@q[3:]+(np.zeros(3) if shift is None else shift)
    def pixels(row,q,eye,shift=None):
        r,t=place(row,q,shift);xyz=row['surface']@r.T+t
        if eye:xyz=(xyz-np.array(stereo.translation))@stereo.rotation
        return project(xyz,cameras[eye])
    def image_residual(row,q,shift=None):
        values=[]
        for eye,view in enumerate(row['views']):
            if not view['usable']:continue
            uv=pixels(row,q,eye,shift);inside=(uv[:,0]>=0)&(uv[:,0]<=959)&(uv[:,1]>=0)&(uv[:,1]<=539)
            forward=map_coordinates(view['distance'],[uv[:,1],uv[:,0]],order=1,mode='constant',cval=0)
            # Off-screen surfaces are unobserved, not evidence of a wrong hand.
            forward=np.where(inside,forward,0);reverse=cKDTree(uv).query(view['pixels'])[0]
            values.extend([forward*.5,reverse])
        return np.concatenate(values) if values else np.zeros(1)
    train=[32,36,39,45,49]
    def residual(q):return np.r_[np.concatenate([image_residual(rows[i],q) for i in train]),q[:3]/np.deg2rad(20)*3,q[3:]/.08]
    low=np.r_[[-limit,-limit,-np.deg2rad(35)],[-.12]*3];high=-low
    fits=[]
    for twist in [0.,.25,-.25]:
        q=np.array([0.,0.,twist,0.,0.,0.]);fit=least_squares(residual,q,bounds=(low,high),loss='soft_l1',f_scale=3,max_nfev=80)
        if fit.success and np.isfinite(fit.cost):fits.append(fit)
    if not fits:raise RuntimeError('No shared glove-mask fit converged')
    fit=min(fits,key=lambda f:f.cost);q=fit.x;results=[];video_frames=[];montage=[];last_shift=np.zeros(3)
    def metrics(row,rotation,translation):
        xyz=row['surface']@rotation.T+translation;result=[]
        for eye,view in enumerate(row['views']):
            if not view['usable']:continue
            pp=xyz if not eye else (xyz-np.array(stereo.translation))@stereo.rotation;uv=project(pp,cameras[eye]);inside=(uv[:,0]>=0)&(uv[:,0]<960)&(uv[:,1]>=0)&(uv[:,1]<540)
            distance=map_coordinates(view['distance'],[uv[:,1],uv[:,0]],order=1,mode='constant',cval=0);reverse=cKDTree(uv).query(view['pixels'])[0]
            result.append(dict(eye=eye,forward_mean_px=float(distance[inside].mean()) if inside.any() else None,inside_3px_fraction=float(np.mean(distance[inside]<=3)) if inside.any() else 0,reverse_mean_px=float(reverse.mean())))
        return result
    for i,row in rows.items():
        if time.monotonic()-started>480:raise TimeoutError('Bounded CPU glove fitting exceeded8minutes')
        def translation_residual(shift):return np.r_[image_residual(row,q,shift),shift/.035*2,(shift-last_shift)/.025]
        refined=least_squares(translation_residual,last_shift,bounds=(-np.ones(3)*.055,np.ones(3)*.055),loss='soft_l1',f_scale=3,max_nfev=45)
        shift=refined.x if refined.success else last_shift;last_shift=shift;r,t=place(row,q,shift);h=dict(rotation_cam_from_wrist=r.tolist(),quaternion_xyzw=Rotation.from_matrix(r).as_quat().tolist(),translation_cam_m=t.tolist(),mode='glove_mask_localized_candidate',tracking_source='tag_and_glove_mask_candidate',nearest_observation_s=0,installation_qualified=False)
        base=old['frames'][i]['hand'];before=metrics(row,np.array(base['rotation_cam_from_wrist']),np.array(base['translation_cam_m']));after=metrics(row,r,t)
        display_eligible=bool(after) and max(v['forward_mean_px'] for v in after)<=12 and max(v['reverse_mean_px'] for v in after)<=15
        results.append(dict(index=i,t_s=row['t_s'],hand=h,source_glove_index=data['skeleton'].index(row['sample']),source_glove_time_s=row['sample']['source_t_s'],orientation_source=orientation_sources.get(i,'short_gap_interpolation'),mask_views_used=[e for e,s in enumerate(row['views']) if s['usable']],translation_refinement_m=shift.tolist(),translation_bound_active=bool(np.any(np.abs(shift)>.0549)),display_eligible=display_eligible,display_rejection=None if display_eligible else 'Visible glove envelope disagreement exceeds local display gate',before=before,after=after,accuracy_qualified=False))
        views=[]
        for eye in [0,1]:
            for title,placement in [('OLD INTERPOLATION',base),('TAG + VISIBLE GLOVE',h)]:
                im=decode(data['images'][i][eye]);xyz=row['local']@np.array(placement['rotation_cam_from_wrist']).T+placement['translation_cam_m'];xyz=xyz if not eye else (xyz-np.array(stereo.translation))@stereo.rotation;uv=project(xyz,cameras[eye])
                for digit,(start,count) in enumerate([(1,4),(5,5),(10,5),(15,5),(20,5)]):
                    color=[(80,210,255),(80,230,80),(255,180,70),(220,100,220),(180,240,240)][digit]
                    for a,b in zip([0]+list(range(start,start+count-1)),range(start,start+count)):cv2.line(im,tuple(np.rint(uv[a]).astype(int)),tuple(np.rint(uv[b]).astype(int)),color,2)
                cv2.rectangle(im,(0,0),(960,48),(10,15,22),-1);cv2.putText(im,f'{title} CAM{eye} t={row["t_s"]:.3f} / original25joints',(10,19),0,.6,(80,220,255),1);cv2.putText(im,'Visible silhouette fit; unqualified anatomy / CAM1 fallback on poor CAM0',(10,39),0,.5,(80,150,255),1);views.append(im)
        canvas=np.vstack([np.hstack(views[:2]),np.hstack(views[2:])]);video_frames.append(cv2.resize(canvas,(1440,810)))
        if i in [33,36,39,43,47,51]:cv2.imwrite(str(out/f'corrected-{i}.jpg'),canvas);montage.append(cv2.resize(canvas,(960,540)))
        if i%5==0:write(out/'fit-progress.json',dict(completed=i-31,total=len(rows)))
    result=dict(schema='glove-mask-hand-localization-v1',session=data['session'],replay_revision=data['cache_revision'],first=32,last=53,frames=results,parameters=q.tolist(),training_frames=train,excluded_image_views=excluded,marker_evidence=recovery['marker_evidence'],recovered_tag_anchors=recovery['new_local_observations'],old_longest_bracket_s=recovery['original_longest_bracket_s'],new_longest_bracket_s=recovery['new_longest_bracket_s'],mask_envelope=dict(palm_half_thickness_m=.009,wrist_width_m=.05,finger_radii_m=[.010,.0085,.0085,.008,.007]),original_sdk_articulation_unchanged=True,installation_qualified=False,metric_accuracy_qualified=False,default_adopted=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [out/'tag-recovery/hand-gap-review.json',masks/'summary.json']},new_physics_steps=0,new_training_updates=0,seconds=time.monotonic()-started,limitations=['Silhouette fitting checks visible alignment, not independent anatomical accuracy','Fixed capsule/palm envelope is approximate; SDK articulation and bone lengths are unchanged','Source CAM0 corruption is preserved and excluded from fitting where background camera tracking failed','True rotation follows recovered tag motion; no fixed-world palm-down assumption in this interval'])
    write(out/'report.json',result);cv2.imwrite(str(out/'corrected-sequence.jpg'),np.vstack(montage));video=av.open(str(out/'comparison.mp4'),'w');stream=video.add_stream('libx264',rate=5);stream.width,stream.height,stream.pix_fmt=1440,810,'yuv420p';stream.options={'crf':'20','preset':'fast'}
    for frame in video_frames:
        for packet in stream.encode(av.VideoFrame.from_ndarray(frame,format='bgr24')):video.mux(packet)
    for packet in stream.encode():video.mux(packet)
    video.close();print('Completed22 mask-constrained hand candidates in',time.monotonic()-started,'seconds')


if __name__=='__main__':main()
