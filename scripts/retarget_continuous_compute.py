"""Offline continuous review candidates; preserve original joints and observations."""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parents[1]
BASE = _data_root.data_workspace() / 'outputs/retarget-timeline-20261017'
SID = '20261017-193812-669910'
OUT = BASE / 'continuous-scene-review'
# Independently inspected native images: visible white-pad positions, not joint centers.
# Order is thumb, index, middle, ring, little. Null means the pad is not visible.
PAD_OBSERVATIONS = {
    134: [[[751,1063],[722,874],[699,795],[636,773],[607,810]],
          [None,[807,946],[783,866],[715,843],[682,882]]],
    264: [[[690,1041],[706,865],[683,810],[630,753],[557,742]],
          [None,[811,939],[782,881],[722,823],[649,814]]],
    111: [[[743,972],[779,922],[809,806],[747,748],[702,765]],
          [[827,1045],[863,992],[905,871],[844,816],[794,833]]],
    419: [[[802,815],None,None,None,None], [None,None,None,None,None]],
}
TIPS = [4,9,14,19,24]
# Image-reviewed object search proposals only; they do not count as pose observations.
CUP_SEARCH = np.array([[0,400,422],[20,475,337],[40,350,381],[60,375,488],
    [80,391,357],[100,385,499],[120,391,360],[140,388,489],[160,387,490],
    [180,407,342],[200,333,314],[220,280,280],[240,367,331],[260,403,500],
    [280,407,462],[300,403,449],[320,374,462],[340,394,447],[360,455,478],
    [380,409,469],[400,411,464],[420,391,437],[440,402,479],[460,350,350],
    [480,356,333],[500,395,462],[520,397,327]],float)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/name).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def load():
    manifest = read(BASE/'fast-cache'/SID/'report.json')
    core_path = BASE/urlparse(manifest['core_url']).path.lstrip('/')
    data = json.loads(gzip.decompress(core_path.read_bytes()))
    prepared = read(BASE/'sessions'/SID/'prepared.json')
    calibration = read(_data_root.data_workspace()/'outputs/capture-station/sessions'/SID/'calibration.json')
    cameras = [calibration['reported'][f'/ego/camera/{i}/intrinsics'] for i in (0,1)]
    ext = calibration['reported_transforms']['/ego/camera/1/extrinsics']
    r01 = Rotation.from_quat(ext['rotation']).as_matrix();t01=np.array(ext['translation'])
    return data,prepared,cameras,r01,t01,core_path.parent


def project(points, camera):
    k=np.array(camera['K']).reshape(3,3).copy();k[:2]*=.5
    return cv2.fisheye.projectPoints(np.asarray(points,float).reshape(-1,1,3),np.zeros(3),np.zeros(3),k,np.array(camera['D']))[0].reshape(-1,2)


def sample_for(prepared, t):
    times=np.array([s['source_t_s'] for s in prepared['skeleton']])
    return int(np.argmin(abs(times-t)))


def fit_hand():
    data,prepared,cameras,r01,t01,assets=load()
    frames=data['computed']['frames'];rows=[]
    for index,eyes in PAD_OBSERVATIONS.items():
        tag=next(m for m in frames[index]['markers'] if m['id']==1)
        source=sample_for(prepared,frames[index]['t_s']);sample=prepared['skeleton'][source]
        rows.append(dict(index=index,split='fit' if index in (134,264) else 'development_check',
                         local=np.array(sample['positions_local']),marker=tag,source=source,eyes=eyes))
    def placed(row,q):
        local=row['local']@Rotation.from_rotvec(q[:3]).as_matrix().T+q[3:]
        return local@np.array(row['marker']['rotation_cam_from_marker']).T+row['marker']['translation_cam_m']
    def errors(row,q):
        points=placed(row,q);values=[]
        for eye,observed in enumerate(row['eyes']):
            pixels=project(points if eye==0 else (points-t01)@r01,cameras[eye])
            for joint,uv in zip(TIPS,observed):
                if uv is not None:values.extend(pixels[joint]-np.array(uv)/2)
        return np.array(values)
    train=[r for r in rows if r['split']=='fit']
    def residual(q):return np.concatenate([errors(row,q) for row in train])
    starts=Rotation.random(40,random_state=181019).as_rotvec()
    fits=[least_squares(residual,np.r_[r,[0.,0.,.04]],bounds=([-7]*3+[-.17]*3,[7]*3+[.17]*3),
                        loss='soft_l1',f_scale=4,max_nfev=250) for r in starts]
    converged=[f for f in fits if f.success and np.isfinite(f.cost)]
    fit=min(converged,key=lambda f:f.cost)
    report=dict(session=SID,parameters=fit.x.tolist(),rotation_marker_from_wrist=Rotation.from_rotvec(fit.x[:3]).as_matrix().tolist(),
                translation_marker_from_wrist_m=fit.x[3:].tolist(),marker_id=1,
                source_revision=data['cache_revision'],observations_native=PAD_OBSERVATIONS,
                evidence='Assistant inspected visible pad centers; approximate tip proxies, not independent joint-center measurements',
                original_articulation_unchanged=True,installation_qualified=False,rows=[])
    panels=[]
    for row in rows:
        points=placed(row,fit.x);error=np.linalg.norm(errors(row,fit.x).reshape(-1,2),axis=1)*2
        report['rows'].append(dict(index=row['index'],split=row['split'],source_glove_index=row['source'],
                                  point_rms_native_px=float(np.sqrt(np.mean(error**2))),median_native_px=float(np.median(error)),
                                  point_errors_native_px=error.tolist()))
        pair=[]
        for eye in (0,1):
            image=cv2.imread(str(assets/'images'/f"{row['index']}-{eye}.jpg"))
            pixels=project(points if eye==0 else (points-t01)@r01,cameras[eye])
            colors=[(80,210,255),(80,230,80),(255,180,70),(220,100,220),(180,240,240)]
            for digit,(start,count) in enumerate([(1,4),(5,5),(10,5),(15,5),(20,5)]):
                chain=[0]+list(range(start,start+count))
                for a,b in zip(chain,chain[1:]):cv2.line(image,tuple(np.rint(pixels[a]).astype(int)),tuple(np.rint(pixels[b]).astype(int)),colors[digit],2)
                if row['eyes'][eye][digit] is not None:
                    uv=np.array(row['eyes'][eye][digit])/2;cv2.circle(image,tuple(np.rint(uv).astype(int)),4,colors[digit],1)
            cv2.putText(image,f"{row['index']} {row['split']} / CAM{eye} / proxy RMS {report['rows'][-1]['point_rms_native_px']:.1f}px native",(15,25),0,.5,(0,255,255),1)
            pair.append(image[280:540,140:490])
        panels.append(np.hstack(pair))
    cv2.imwrite(str(OUT/'hand-pilot.jpg'),np.vstack(panels))
    save('hand-pilot.json',report)
    print(json.dumps(report['rows']))


def interpolate_vectors(times, observed_times, values, normalize=False):
    values=np.array(values);result=np.column_stack([np.interp(times,observed_times,values[:,i]) for i in range(values.shape[1])])
    if normalize:result/=np.linalg.norm(result,axis=1,keepdims=True)
    return result


def ellipse_candidates(image, roi=None, use_legacy_roi=True):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    edges=cv2.Canny(cv2.GaussianBlur(gray,(3,3),0),45,120)
    contours,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
    result=[]
    for contour in contours:
        if len(contour)<30:continue
        center,axes,angle=cv2.fitEllipse(contour)
        if not (22<min(axes)<100 and max(axes)<115 and min(axes)/max(axes)>.30):continue
        if roi is not None:
            if not (roi[0]<center[0]<roi[2] and roi[1]<center[1]<roi[3]):continue
        elif use_legacy_roi and not (120<center[0]<640 and 240<center[1]<535):continue
        rotation=cv2.getRotationMatrix2D((0,0),angle,1)[:,:2]
        local=(contour.reshape(-1,2)-center)@rotation.T
        radial=np.linalg.norm(local/(np.array(axes)/2),axis=1)
        error=np.abs(radial-1)*np.mean(axes)/2
        phase=np.arctan2(local[:,1]/axes[1],local[:,0]/axes[0])
        coverage=len(np.unique(np.floor((phase+np.pi)/(2*np.pi)*24)))/24
        if np.median(error)>1.8 or coverage<.70:continue
        x,y=np.rint(center).astype(int);patch=gray[max(0,y-5):y+6,max(0,x-5):x+6]
        result.append(dict(center=np.array(center),axes=np.array(axes),angle=angle,error=float(np.median(error)),
                           coverage=coverage,interior=float(np.mean(patch))))
    return result


def circle_pose(ellipse, camera, normal_hint, radius=.04):
    k=np.array(camera['K']).reshape(3,3).copy();k[:2]*=.5;distortion=np.array(camera['D'])
    center=ellipse['center'];axes=ellipse['axes'];angle=np.radians(ellipse['angle'])
    ray=cv2.fisheye.undistortPoints(center.reshape(1,1,2),k,distortion).ravel()
    z=k[0,0]*radius/(max(axes)/2);initial=np.r_[np.r_[ray,1]*z,normal_hint[:2]/max(.1,-normal_hint[2])]
    theta=np.arange(40)*2*np.pi/40
    rotation=np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])
    def geometry(q):
        n=np.r_[q[3:],-1.];n/=np.linalg.norm(n)
        u=np.cross(n,[1.,0.,0.]);u/=np.linalg.norm(u);v=np.cross(n,u)
        return q[:3]+radius*(np.cos(theta)[:,None]*u+np.sin(theta)[:,None]*v),n
    def residual(q):
        points,_=geometry(q);pixels=project(points,camera)
        local=(pixels-center)@rotation.T
        return (np.linalg.norm(local/(axes/2),axis=1)-1)*np.mean(axes)/2
    fits=[]
    for sign in (1,-1):
        start=initial.copy();start[3:]*=sign
        fit=least_squares(residual,np.clip(start,[-1,-1,.15,-5,-5],[1,1,1.7,5,5]),
                          bounds=([-1,-1,.15,-5,-5],[1,1,1.7,5,5]),max_nfev=50,loss='soft_l1')
        pts,n=geometry(fit.x);fits.append((fit,n))
    fit,n=min(fits,key=lambda item:item[0].cost+2*(1-np.dot(item[1],normal_hint)))
    return fit.x[:3],n,float(np.sqrt(np.mean(residual(fit.x)**2)))


def table_fit(points, image, camera, rng):
    if len(points)<30:return None
    uv=project(points[:,:3],camera);pixels=np.rint(uv).astype(int)
    valid=(pixels[:,0]>=220)&(pixels[:,0]<670)&(pixels[:,1]>=320)&(pixels[:,1]<510)
    rgb=points[:,3:6];valid&=(rgb.max(axis=1)<105)&(rgb.max(axis=1)-rgb.min(axis=1)<35)
    xyz=points[valid,:3];pix=uv[valid]
    if len(xyz)<35:return None
    split=((pix[:,0]//35+pix[:,1]//35).astype(int)%3)!=0
    train=xyz[split];held=xyz[~split]
    if len(held)<10 or len(train)<20:return None
    best=None
    for _ in range(80):
        a,b,c=train[rng.choice(len(train),3,replace=False)]
        n=np.cross(b-a,c-a);length=np.linalg.norm(n)
        if length<1e-8:continue
        n/=length
        if n[2]>0:n=-n
        if not(n[1]<-.35 and n[2]<-.15):continue
        d=-n@a;inliers=np.abs(train@n+d)<.006
        if best is None or inliers.sum()>best.sum():best=inliers
    if best is None or best.sum()<15:return None
    center=train[best].mean(0);_,_,v=np.linalg.svd(train[best]-center);n=v[-1]
    if n[2]>0:n=-n
    d=-n@center;dist=np.abs(held@n+d);inside=dist<.008
    if inside.sum()<8 or inside.mean()<.30:return None
    support=xyz[np.abs(xyz@n+d)<.008]
    if len(support)<25:return None
    return dict(normal=n,offset=float(d),points=len(support),heldout_points=len(held),
                heldout_fraction=float(inside.mean()),heldout_inlier_rms_m=float(np.sqrt(np.mean(dist[inside]**2))),
                heldout_all_rms_m=float(np.sqrt(np.mean(dist**2))))


def compute_tracks():
    data,prepared,cameras,r01,t01,assets=load();frames=data['computed']['frames'];times=np.array([f['t_s'] for f in frames])
    pilot=read(OUT/'hand-pilot.json');rx=np.array(pilot['rotation_marker_from_wrist']);tx=np.array(pilot['translation_marker_from_wrist_m'])
    hand=[]
    for frame in frames:
        options=[m for m in frame['markers'] if m['id']==1 and m.get('corner_rms_px',99)<6 and 0 in m['views']]
        if not options:continue
        marker=min(options,key=lambda m:m['corner_rms_px']);r=np.array(marker['rotation_cam_from_marker']);t=np.array(marker['translation_cam_m'])
        if not .15<t[2]<1.5:continue
        hand.append(dict(index=frame['index'],t_s=frame['t_s'],rotation=r@rx,translation=r@tx+t,error=marker['corner_rms_px']*np.sqrt(2)))
    ht=np.array([h['t_s'] for h in hand]);rotations=Rotation.from_matrix(np.array([h['rotation'] for h in hand]));clipped=np.clip(times,ht[0],ht[-1])
    hr=Slerp(ht,rotations)(clipped);hp=interpolate_vectors(times,ht,[h['translation'] for h in hand]);hand_index={h['index']:h for h in hand}
    sys.path.insert(0,str(ROOT/'code'))
    from ego_capture import hand_openxr_tracking as tracking
    from retarget_depth_scene import StereoDepth
    calibration=read(_data_root.data_workspace()/'outputs/capture-station/sessions'/SID/'calibration.json')
    fish=[tracking.FisheyeCamera.from_intrinsics(str(i),cameras[i],scale=.5) for i in (0,1)]
    stereo=tracking.StereoGeometry.from_device_transform(*fish,calibration['reported_transforms']['/ego/camera/1/extrinsics'])
    engine=StereoDepth(stereo,data['depth_scene_review']['calibration'])
    table_rows=[];cup_rows=[];rng=np.random.default_rng(181020)
    previous_rim=None
    for index,frame in enumerate(frames):
        image=cv2.imread(str(assets/'images'/f'{index}-0.jpg'))
        roi_path=OUT/f'table-roi-{index:03d}.npz'
        if roi_path.exists():
            with np.load(roi_path,allow_pickle=False) as archive:cloud=archive['points_rgb']
        else:
            source=prepared['analysis_frames'][index]
            source_root=_data_root.data_workspace()/'outputs/capture-station/sessions'/SID/'derived'
            images=[cv2.imread(str(source_root/source[key])) for key in ('image','image1')]
            dense=engine.compute(images);pixels=dense['pixels'];rgb=dense['colors']
            mask=(pixels[:,0]>215)&(pixels[:,0]<675)&(pixels[:,1]>315)&(pixels[:,1]<515)
            mask&=(rgb.max(axis=1)<110)&(np.ptp(rgb.astype(float),axis=1)<40)
            cloud=np.c_[dense['points'][mask],rgb[mask]]
            np.savez_compressed(roi_path,points_rgb=cloud,pixels=dense['pixels'][mask])
        table=table_fit(cloud,image,cameras[0],rng)
        if table is not None:table_rows.append(dict(index=index,t_s=frame['t_s'],**table))
        seed=np.array([np.interp(index,CUP_SEARCH[:,0],CUP_SEARCH[:,i]) for i in (1,2)])
        candidates=ellipse_candidates(image)
        # Search proposals only select an image contour; they do not set a 3D pose.
        if candidates:
            def score(e):
                vertical=e['center'][1]-seed[1]
                return np.linalg.norm((e['center']-seed)*[1, .8])+abs(vertical+15)*.2+e['error']*4
            candidate=min(candidates,key=score)
            if score(candidate)<45:
                hint=table['normal'] if table is not None else np.array([0,-.8,-.6])
                # An observed white disk is a bottom hypothesis, never silently a visible mouth.
                bottom=candidate['interior']>175
                rim,n,error=circle_pose(candidate,cameras[0],hint,radius=.0275 if bottom else .04)
                if bottom:n=-n
                center=rim+n*.049 if bottom else rim-n*.049
                if .15<center[2]<1.5 and error<2.5:
                    cup_rows.append(dict(index=index,t_s=frame['t_s'],center=center,axis=n,rim=rim,
                                         ellipse_center_px=candidate['center'].tolist(),ellipse_axes_px=candidate['axes'].tolist(),
                                         ellipse_angle_deg=candidate['angle'],contour_rms_px=error,bottom_hypothesis=bottom,
                                         association_score_px=float(score(candidate))))
        if index%20==0:save('progress.json',dict(stage='scene',completed=index+1,total=len(frames),table_observations=len(table_rows),cup_observations=len(cup_rows)))
    save('observation-counts.json',dict(table=len(table_rows),cup=len(cup_rows),hand=len(hand)))
    assert len(table_rows)>10 and len(cup_rows)>10
    tt=np.array([r['t_s'] for r in table_rows]);ct=np.array([r['t_s'] for r in cup_rows])
    normals=interpolate_vectors(times,tt,[r['normal'] for r in table_rows],True)
    normals=median_filter(normals,size=(5,1));normals/=np.linalg.norm(normals,axis=1,keepdims=True)
    offsets=np.interp(times,tt,[r['offset'] for r in table_rows]);offsets=median_filter(offsets,size=5)
    cp=interpolate_vectors(times,ct,[r['center'] for r in cup_rows]);ca=interpolate_vectors(times,ct,[r['axis'] for r in cup_rows],True)
    table_index={r['index']:r for r in table_rows};cup_index={r['index']:r for r in cup_rows};rows=[]
    for index,t in enumerate(times):
        normal=normals[index];anchor=-offsets[index]*normal
        u=np.array([1.,0,0])-normal[0]*normal;u/=np.linalg.norm(u);v=np.cross(normal,u)
        # Bound the displayed surface to the visible workspace; it is not a measured desk outline.
        center=anchor+u*(np.dot([0,.22,.55],u))+v*(np.dot([0,.22,.55],v))
        vertices=[(center+u*x+v*y).tolist() for x,y in [(-.35,-.22),(.35,-.22),(.35,.22),(-.35,.22)]]
        row=dict(index=index,t_s=float(t),hand=dict(rotation_cam_from_wrist=hr[index].as_matrix().tolist(),
                 quaternion_xyzw=hr[index].as_quat().tolist(),translation_cam_m=hp[index].tolist(),
                 mode='tag_observed' if index in hand_index else 'offline_interpolated',nearest_observation_s=float(np.min(abs(ht-t))),
                 installation_qualified=False),
                 table=dict(normal_cam0=normal.tolist(),offset_cam0_m=float(offsets[index]),vertices_cam0_m=vertices,
                            mode='depth_plane_estimate' if index in table_index else 'offline_interpolated',
                            nearest_observation_s=float(np.min(abs(tt-t))),qualified=False),
                 cup=dict(centre_cam0_m=cp[index].tolist(),axis_cam0=ca[index].tolist(),
                          mode='contour_model_estimate' if index in cup_index else 'offline_interpolated',
                          nearest_observation_s=float(np.min(abs(ct-t))),qualified=False))
        if index in table_index:row['table']['conditional_inlier_rms_mm']=table_index[index]['heldout_inlier_rms_m']*1000
        if index in cup_index:row['cup']['contour_rms_px']=cup_index[index]['contour_rms_px']
        rows.append(row)
    def native(value):
        if isinstance(value,np.ndarray):return value.tolist()
        if isinstance(value,np.generic):return value.item()
        raise TypeError(type(value).__name__)
    evidence=dict(hand_observations=hand,table_observations=table_rows,cup_observations=cup_rows)
    (OUT/'observation-evidence.json').write_text(json.dumps(evidence,default=native,indent=2),encoding='utf-8')
    report=dict(schema='continuous-hand-scene-review-v1',session=SID,source_revision=data['cache_revision'],duration_s=data['duration_s'],
                camera0=cameras[0],frames=rows,hand_fit=pilot,object_dimensions_m=dict(radius_top=.04,radius_bottom=.0275,height=.098,wall=.001),
                summary=dict(total=len(rows),hand_tag_observations=len(hand),table_depth_estimates=len(table_rows),cup_contour_estimates=len(cup_rows),
                             complete_display_states=len(rows),qualified_hand_frames=0,qualified_object_frames=0),
                uses_future_observations=True,eligible_for_training=False,
                limitations=['Hand surface-proxy checks still fail across poses; original articulation is retained',
                             'Cup association is image-proposal guided; circle-pose ambiguity and occlusion remain',
                             'Plane thickness and metric truth are not independently validated',
                             'Interpolated states are model predictions, not new measurements'],
                new_physics_steps=0,new_training_updates=0)
    save('tracks.json',report)
    (OUT/'tracks.js').write_text('window.continuousSceneTracks='+json.dumps(report,separators=(',',':'))+';\n',encoding='utf-8')
    save('progress.json',dict(stage='complete',completed=len(rows),total=len(rows)))
    print(json.dumps(report['summary']))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['hand-pilot','tracks'],default='hand-pilot');args=parser.parse_args()
    if args.stage=='hand-pilot':fit_hand()
    else:compute_tracks()
