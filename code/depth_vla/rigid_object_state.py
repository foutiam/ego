"""Causal rigid-object hypotheses with explicit contact and support conditions.

Geometry is immutable. A contact hypothesis is not a force measurement or a proof
of no slip. Unobserved acceleration and missing coordinate transforms stay unknown.
"""
from __future__ import annotations
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation


def pose(rotation, translation):
    matrix=np.eye(4);matrix[:3,:3]=rotation;matrix[:3,3]=translation
    return matrix


def axis_pose(center, axis):
    z=np.asarray(axis,float);z/=np.linalg.norm(z)
    x=np.cross([1.,0,0] if abs(z[0])<.9 else [0,1.,0],z);x/=np.linalg.norm(x)
    return pose(np.column_stack([x,np.cross(z,x),z]),center)


def mesh(shape):
    if shape['kind']=='cup':
        theta=np.arange(48)*2*np.pi/48;points=[]
        for z,r in [(-shape['height_m']/2,shape['radius_bottom_m']),
                    (shape['height_m']/2,shape['radius_top_m'])]:
            points.extend(np.c_[r*np.cos(theta),r*np.sin(theta),np.full(48,z)])
        return np.asarray(points)
    if shape['kind']=='box_proxy':
        size=np.asarray(shape['size_m'])/2
        return np.asarray([size*np.array([1 if b&(1<<i) else -1 for i in range(3)]) for b in range(8)])
    return np.empty((0,3))


def support_gap(object_pose, table, vertices):
    if table is None or not len(vertices):return None
    points=vertices@object_pose[:3,:3].T+object_pose[:3,3]
    return float(np.min(points@np.asarray(table['normal'])+table['offset']))


class RigidTracker:
    def __init__(self, shape):
        self.shape=json.loads(json.dumps(shape));self.vertices=mesh(shape)
        self.shape_hash=hashlib.sha256(json.dumps(shape,sort_keys=True).encode()).hexdigest()
        self.cam_pose=None;self.world_pose=None;self.anchor=None;self.anchor_count=0
        self.last_visual=None;self.previous_visual=None;self.static=False
        self.last_t=None;self.uncertainty=.03;self.release=False

    def step(self,t,*,visual=None,carrier=None,camera=None,touch=None,table=None):
        touch=touch or dict(valid=False,active=False,grasp=False,changed=True)
        dt=0 if self.last_t is None else max(0,t-self.last_t);self.last_t=t
        contact_ok=touch.get('valid',False) and touch.get('grasp',False) and not touch.get('changed',True)
        any_touch=touch.get('active',False) or not touch.get('valid',False)
        carrier_ok=carrier is not None and carrier.get('id')==1 and carrier.get('observed',False)
        tc=carrier['pose'] if carrier_ok else None
        cam=camera['pose'] if camera and camera.get('valid') else None
        if not contact_ok:
            if self.anchor is not None and touch.get('valid') and not touch.get('active'):
                self.release=True
            self.anchor=None;self.anchor_count=0
        mode='uninitialized';reason='No object pose anchor';current=False;observed=visual is not None
        if visual is not None:
            current_pose=np.asarray(visual['pose'],float)
            world=np.linalg.inv(cam)@current_pose if cam is not None else None
            gap=support_gap(current_pose,table,self.vertices)
            self.static=False
            if world is not None and self.previous_visual is not None:
                old_t,old_world=self.previous_visual;elapsed=t-old_t
                if old_world is not None and .05<elapsed<=.65 and not any_touch and gap is not None:
                    speed=np.linalg.norm(world[:3,3]-old_world[:3,3])/elapsed
                    angular=Rotation.from_matrix(old_world[:3,:3].T@world[:3,:3]).magnitude()/elapsed
                    self.static=bool(speed<.025 and angular<.35 and abs(gap)<.025)
            self.previous_visual=(t,world.copy() if world is not None else None)
            self.cam_pose=current_pose.copy();self.world_pose=world;self.last_visual=t;self.release=False
            self.uncertainty=float(visual.get('uncertainty_m',.03));mode='visual_candidate';reason=visual.get('source','Image/depth candidate');current=True
            if contact_ok and carrier_ok and np.linalg.norm(tc[:3,3]-current_pose[:3,3])<.25:
                relative=np.linalg.inv(tc)@current_pose
                consistent=False
                if self.anchor is not None:
                    error=np.linalg.norm(relative[:3,3]-self.anchor['pose'][:3,3])
                    # Rotational symmetry leaves cup yaw unobserved; compare the axis.
                    angle=np.arccos(np.clip(relative[:3,2]@self.anchor['pose'][:3,2],-1,1))
                    consistent=error<.025 and angle<np.deg2rad(25) and t-self.anchor['t']<1.2
                self.anchor_count=self.anchor_count+1 if consistent else 1
                self.anchor=dict(pose=relative,t=t)
        elif self.cam_pose is not None:
            self.uncertainty+=dt*.015
            if contact_ok and carrier_ok and self.anchor is not None and self.anchor_count>=2:
                # Carrier/object relation is estimated directly; SDK wrist calibration
                # is not silently substituted for this interaction-specific anchor.
                self.cam_pose=tc@self.anchor['pose']
                self.world_pose=np.linalg.inv(cam)@self.cam_pose if cam is not None else None
                self.static=False;mode='tactile_rigid_grasp_prior';current=True
                reason='Stable opposing contact plus repeated visual/tag relative pose; no-slip hypothesis'
                self.uncertainty+=dt*.01
            elif self.static and not any_touch and not self.release and self.world_pose is not None and cam is not None:
                self.cam_pose=cam@self.world_pose;mode='supported_world_static_prior';current=True
                reason='Previously stationary supported object; current camera motion applied; external forces unobserved'
            else:
                if any_touch or self.release:self.static=False
                mode='released_motion_unknown' if self.release else 'insufficient_constraints'
                reason='Display retains last pose only; no claim of immobility or current metric position'
                self.uncertainty+=dt*.08
        self.uncertainty=min(2.,self.uncertainty)
        return dict(t_s=float(t),available=self.cam_pose is not None,pose_current_assumed=current,
                    mode=mode,reason=reason,shape_hash=self.shape_hash,rigid=True,scale=1.,
                    pose_cam0=None if self.cam_pose is None else self.cam_pose.tolist(),
                    pose_reference=None if self.world_pose is None else self.world_pose.tolist(),
                    uncertainty_radius_m=float(self.uncertainty),uncertainty_calibrated=False,
                    visual_observation_used=observed,last_visual_t_s=self.last_visual,
                    visual_age_s=None if self.last_visual is None else float(t-self.last_visual),
                    contact_anchor_consistency_count=self.anchor_count,carrier_id=1 if mode=='tactile_rigid_grasp_prior' else None,
                    no_slip_assumed=mode=='tactile_rigid_grasp_prior',touch=touch,
                    supported_static_assumed=mode=='supported_world_static_prior',
                    qualified=False,eligible_for_training=False)
