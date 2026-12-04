"""Current-image target recovery around a causal contact/motion hypothesis.

The proposal is not an object measurement. Current pixels, independent marker
exclusion and a fresh SAM mask must support it before it becomes a visual factor.
No clip/frame names, historical object poses or later target endpoints are used.
"""
from pathlib import Path
import copy
import json
import time
import cv2
import numpy as np
from generic_cup_estimator import CupModel
from ego_capture import hand_openxr_tracking as projection
import generic_cup_observations as image
from generic_video_observations import _OfficialVideoBackend,build_target_seed,DEFAULTS

def visible_negative_pixels(xyz,camera,width,height):
    """Project only finite, front-facing distractors in the current image."""
    xyz=np.asarray(xyz,float).reshape(-1,3)
    front=np.isfinite(xyz).all(1)&(xyz[:,2]>1e-6)
    if not np.any(front):return np.empty((0,2),float),int(len(xyz))
    uv=projection.project_points(xyz[front],camera)
    visible=np.isfinite(uv).all(1)&(uv[:,0]>=0)&(uv[:,0]<width)&(uv[:,1]>=0)&(uv[:,1]<height)
    return uv[visible],int(len(xyz)-np.count_nonzero(visible))


def refine(rows,observations,tracks,shape,calibration,output,*,support=None,config=None,check=None,progress=None):
    cfg={**DEFAULTS,**(config or {})}
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    if (out/'observations.json').exists():
        raise FileExistsError('Preserve an existing recovery result')
    result=copy.deepcopy(observations)
    model=CupModel(shape,calibration,960)
    backend=None
    detector=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),cv2.aruco.DetectorParameters())
    records=[];start=time.monotonic();distractors={}
    if support:
        normal=np.asarray(support['normal_reference']);offset=float(support['offset_m'])
        for eye in (0,1):
            for j,(row,record)in enumerate(zip(rows,observations['frames'])):
                ob=next((o for o in record['eyes']if o['eye']==eye and o.get('valid')and not o.get('uses_future_initialization')),None)
                if ob is None or not row['camera'].get('valid'):continue
                first=cv2.imread(ob['source_image']);target=cv2.imread(ob['mask_path'],0)
                if first is None or target is None:continue
                hsv=cv2.cvtColor(first,cv2.COLOR_BGR2HSV)
                other=(hsv[:,:,1]<95)&(hsv[:,:,2]>150)&~cv2.dilate((target>0).astype(np.uint8),np.ones((17,17),np.uint8)).astype(bool)
                count,labels,stats,centers=cv2.connectedComponentsWithStats(other.astype(np.uint8),8)
                points=[];R=np.asarray(row['camera']['R_cam_from_reference']);t=np.asarray(row['camera']['t_cam_from_reference_m'])
                for k in range(1,count):
                    if not 100<int(stats[k,cv2.CC_STAT_AREA])<6000:continue
                    ray=np.r_[projection.undistort_to_normalized(centers[k][None],model.cams[eye]).ravel(),1.]
                    origin=np.zeros(3)
                    if eye:
                        origin=-model.r10.T@model.t10;ray=model.r10.T@ray
                    origin=R.T@(origin-t);direction=R.T@ray;den=float(normal@direction)
                    if abs(den)<1e-8:continue
                    distance=-(float(normal@origin)+offset)/den
                    if .15<distance<2:points.append(origin+distance*direction)
                distractors[eye]=dict(first_index=j,points=np.asarray(points).reshape(-1,3))
                break
    for i,(row,track,record)in enumerate(zip(rows,tracks,result['frames'])):
        if check:check()
        if progress:progress(dict(stage='visual_target_recovery',frameCurrent=i+1,frameTotal=len(rows)))
        if not track.get('center_reference_m')or not row['camera'].get('valid',False):
            continue
        # Only uncertain/disconnected observations require recovery. A current
        # accepted target is not resegmented merely to make the fit look better.
        if track.get('visual_accepted',track.get('visual_update_accepted',False)):
            continue
        for ob in record['eyes']:
            eye=int(ob['eye'])
            if eye==1 and (ob.get('device_gap_ms')is None or ob['device_gap_ms']>5):
                continue
            current=cv2.imread(ob['source_image'])
            if current is None:continue
            feature=dict(eye=eye,R=np.asarray(row['camera']['R_cam_from_reference']),t=np.asarray(row['camera']['t_cam_from_reference_m']))
            target_xyz=model.points(np.asarray(track['center_reference_m']),np.asarray(track['axis_reference']))@feature['R'].T+feature['t']
            if eye:target_xyz=target_xyz@model.r10.T+model.t10
            if not np.isfinite(target_xyz).all() or np.any(target_xyz[:,2]<=1e-6):
                records.append(dict(index=i,eye=eye,status='recovery_prediction_outside_camera_front'))
                continue
            poly=model.polygon(np.asarray(track['center_reference_m']),np.asarray(track['axis_reference']),feature)
            if not np.isfinite(poly).all():continue
            low=poly.min(0);high=poly.max(0);extent=np.maximum(high-low,[16,16]);center=(low+high)/2
            margin=np.minimum(extent*1.6+16,[170,170])
            lower=np.maximum(0,np.floor(center-margin)).astype(int)
            upper=np.minimum([960,540],np.ceil(center+margin)).astype(int)
            region=np.zeros((540,960),bool);region[lower[1]:upper[1],lower[0]:upper[0]]=True
            known,markers=image._markers(current,detector)
            negative=np.zeros((540,960),np.uint8)
            previous=distractors.get(eye)
            if previous and previous['first_index']<=i and len(previous['points']):
                xyz=previous['points']@feature['R'].T+feature['t']
                if eye:xyz=xyz@model.r10.T+model.t10
                uv,rejected=visible_negative_pixels(xyz,model.cams[eye],current.shape[1],current.shape[0])
                if rejected:records.append(dict(index=i,eye=eye,status='out_of_view_distractors_rejected',count=rejected))
                for point in uv:
                    if np.isfinite(point).all():cv2.circle(negative,tuple(np.rint(point).astype(int)),25,1,-1)
            glove=np.zeros_like(region)
            if ob.get('occluder_path'):
                gm=cv2.imread(ob['occluder_path'],0)
                if gm is not None:glove=gm>0
            hsv=cv2.cvtColor(current,cv2.COLOR_BGR2HSV)
            white=region&(hsv[:,:,1]<95)&(hsv[:,:,2]>150)&~known&~negative.astype(bool)&~cv2.dilate(glove.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
            n,labels,stats,centers=cv2.connectedComponentsWithStats(white.astype(np.uint8),8)
            proposals=[]
            for label in range(1,n):
                area=int(stats[label,cv2.CC_STAT_AREA]);component=labels==label
                if not 100<=area<=max(1000,float(np.prod(extent))*3):continue
                distance=cv2.distanceTransform(component.astype(np.uint8),cv2.DIST_L2,3)
                y,x=np.unravel_index(int(np.argmax(distance)),distance.shape)
                if distance[y,x]<3:continue
                score=np.sqrt(area)/(1+np.linalg.norm((np.asarray([x,y])-center)/np.maximum(extent,25)))
                proposals.append((float(score),[int(x),int(y)]))
            proposals.sort(reverse=True)
            if not proposals:continue
            if len(proposals)>1 and proposals[0][0]<proposals[1][0]*1.25:
                records.append(dict(index=i,eye=eye,status='ambiguous_current_white_components'))
                continue
            if backend is None:
                backend=_OfficialVideoBackend(Path(__file__).resolve().parents[4],cfg)
            seed=build_target_seed(current,None,shape,positive_points=[proposals[0][1]],backend=backend.image_backend,config=cfg)
            if not seed.get('valid'):continue
            mask=seed['mask']&~known
            if int(mask.sum())<100:continue
            boundary=mask&~cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
            hidden=cv2.dilate((glove|known).astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
            exposed=boundary&~hidden
            dark=(hsv[:,:,2]<90)&~mask
            contrast=cv2.dilate(dark.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
            full=bool((boundary&hidden).sum()<max(2,.01*boundary.sum())and (boundary&contrast).sum()/max(1,boundary.sum())>.55)
            prefix=f'{i:05d}-eye{eye}'
            paths={}
            for name,data in [('cup',mask),('visible-boundary',exposed),('markers',known)]:
                path=out/f'{prefix}-{name}.png'
                cv2.imwrite(str(path),data.astype(np.uint8)*255)
                paths[name]=str(path)
            previous={k:ob.get(k)for k in('mask_path','identity_reason','valid')}
            ob.update(valid=True,mask_path=paths['cup'],visible_boundary_path=paths['visible-boundary'],
                marker_exclusion_path=paths['markers'],unknown_cut_boundary_path=None,
                quality='full_visible_candidate'if full else'partial_visible',full_contour_qualified=full,
                identity_reason='current_image_recovery_near_causal_target_motion_hypothesis',
                mask_origin='causal_motion_search_current_SAM2',previous_observation=previous,
                recovery_positive_raw_px=proposals[0][1],manual_reviewed=False,uses_future_initialization=False,
                causal_motion_proposal_not_measurement=True)
            records.append(dict(index=i,eye=eye,status='current_mask_candidate',full_contour_qualified=full,point=proposals[0][1]))
    result['provenance']=dict(result.get('provenance',{}),recovery=dict(
        method='causal_motion_search_current_SAM2',frames=len(rows),records=records,
        wall_seconds=time.monotonic()-start,source_poses='causal comparator hypotheses, not truth',
        initial_other_white_components='approximate support-plane negative proposals; not object truth',
        backend=None if backend is None else backend.provenance))
    (out/'observations.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result
