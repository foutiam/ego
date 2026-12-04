"""Image-backed pad correspondences and explicit derived hand geometry candidates.

Raw SDK joints are never overwritten. Visible white pad centers are surface
proxies, not anatomical joint centers. Fits and independent checks stay separate.
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import copy
import cv2
import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial.transform import Rotation
from whitecup_alignment_package import ROOT, OUT, read, write, charge
from whitecup_camera_registration import Cameras, SOURCE, SENSORS, TIPS, CHAINS, COLORS

OLD=_data_root.data_workspace()/'outputs/whitecup-camera-registration-20261022'
NAMES=['thumb','index','middle','ring','little']


def unit(x):
    return x/max(np.linalg.norm(x),1e-12)


def derived_joints(local, geometry):
    """Keep each chain's joint angles; fit fixed chain lengths and palm width."""
    points=np.asarray(local,float).copy()
    lateral=unit(local[6]-local[21])
    for finger,chain in enumerate(CHAINS):
        base=chain[1]
        shift=lateral*(np.dot(local[base],lateral)*geometry[5])
        points[chain[1:]]=local[base]+shift+(local[chain[1:]]-local[base])*(1+geometry[finger])
    return points


def pad_points(local, geometry):
    pts=derived_joints(local,geometry)
    # A single fitted axial distance is an explicit pad-center proxy offset.
    return np.array([pts[k]+geometry[6]*unit(pts[k]-pts[k-1]) for k in TIPS])


def candidate_components(image,tags):
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    mask=((hsv[:,:,1]<65)&(hsv[:,:,2]>165)).astype(np.uint8)
    excluded=np.zeros(mask.shape,np.uint8)
    for tag in tags:cv2.fillConvexPoly(excluded,np.int32(tag['corners_px']),1)
    mask[cv2.dilate(excluded,np.ones((9,9),np.uint8))>0]=0
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
    n,labels,stats,centers=cv2.connectedComponentsWithStats(mask)
    candidates=[]
    for k in range(1,n):
        x,y,w,h,area=stats[k]
        if not(12<=area<=330 and 3<=w<=30 and 3<=h<=34):continue
        x0=max(0,x-6);x1=min(960,x+w+6);y0=max(0,y-6);y1=min(540,y+h+6)
        component=(labels[y0:y1,x0:x1]==k).astype(np.uint8)
        ring=cv2.dilate(component,np.ones((11,11),np.uint8))-component
        near=hsv[y0:y1,x0:x1][ring>0]
        gray_fraction=float(np.mean((near[:,1]<115)&(near[:,2]<185)&(near[:,2]>35)))
        if gray_fraction<.3:continue
        candidates.append(dict(pixel=centers[k].tolist(),area_px=int(area),gray_border_fraction=gray_fraction))
    return candidates


def recover_marker(hand,initial):
    q=np.asarray(hand['rigid_localization_correction'])
    rw=np.asarray(initial['rotation_marker_from_wrist'])@Rotation.from_rotvec(q[:3]).as_matrix()
    tw=np.asarray(initial['translation_marker_from_wrist_m'])+q[3:]
    r=np.asarray(hand['rotation_cam_from_wrist'])@rw.T
    t=np.asarray(hand['translation_cam_from_wrist_m'])-r@tw
    return r,t


def extract():
    target=OUT/'pad-candidates.json'
    if target.exists():return read(target)
    old=read(OLD/'source-hand-track-refined.json');cam=Cameras()
    records=read(SOURCE/'marker-motion.json')['rows']
    index={(r['parent'],r['camera']):[] for r in records}
    for r in records:index[r['parent'],r['camera']].append(r)
    extracted=[];sheets=[]
    for parent,hands in old['clips'].items():
        for j,h in enumerate(hands):
            views=[]
            for eye in (0,1):
                row=min(index[parent,eye],key=lambda r:abs(r['time_s']-h['time_s']))
                if abs(row['time_s']-h['time_s'])>.04:continue
                charge('image_tracking_frames')
                image=cv2.imread(str(_data_root.join(ROOT, row['path'])))
                c=candidate_components(image,row['tags']);pixels=np.array([a['pixel']for a in c])
                pred=cam.project(np.asarray(h['xyz_cam0_m'])[TIPS],eye)
                candidates=[]
                if len(c):
                    distances=np.linalg.norm(pred[:,None,:]-pixels[None,:,:],axis=2)
                    fi,ci=linear_sum_assignment(distances)
                    for f,k in zip(fi,ci):
                        ordered=np.sort(distances[f]);separation=ordered[1]-ordered[0] if len(ordered)>1 else 100
                        if distances[f,k]>26 or separation<6:continue
                        competitors=np.sort(distances[:,k]);margin=competitors[1]-competitors[0]
                        if margin<5 or f!=np.argmin(distances[:,k]):continue
                        candidates.append(dict(finger=int(f),name=NAMES[f],**c[k],
                            old_model_distance_px=float(distances[f,k]),identity_margin_px=float(min(margin,separation)),
                            identity='Model-assisted association; not blind anatomical validation'))
                views.append(dict(eye=eye,path=row['path'],time_s=row['time_s'],candidates=candidates))
                if j in (10,len(hands)//2,len(hands)-10):
                    for a in candidates:
                        p=tuple(np.int32(a['pixel']));cv2.circle(image,p,5,COLORS[a['finger']],1)
                        cv2.putText(image,NAMES[a['finger']],(p[0]+5,p[1]),0,.4,COLORS[a['finger']],1)
                    cv2.putText(image,f'{parent} {h["time_s"]:.3f} cam{eye}',(180,195),0,.5,(0,255,255),1)
                    sheets.append(image[180:510,170:680])
            extracted.append(dict(parent=parent,time_s=h['time_s'],device_ns=h['device_ns'],views=views))
    write(target,dict(rows=extracted,not_independent_identity_evidence=True))
    for j in range(0,len(sheets),12):
        s=sheets[j:j+12]
        if len(s)%2:s.append(np.zeros_like(s[0]))
        cv2.imwrite(str(OUT/f'pad-candidates-{j//12:02}.jpg'),np.vstack([np.hstack(s[k:k+2])for k in range(0,len(s),2)]))
    return read(target)


if __name__=='__main__':
    extract()
