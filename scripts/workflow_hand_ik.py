"""Measured EMF wrist fit and fixed-length finger reconstruction."""
import numpy as np
from scipy.spatial.transform import Rotation


TIPS = np.array([4,9,14,19,24])



CHAINS = [[1,2,3,4],[6,7,8,9],[11,12,13,14],[16,17,18,19],[21,22,23,24]]



NAMES = ['thumb','index','middle','ring','little']



def unit(value, fallback=None):
    length=np.linalg.norm(value)
    if length>1e-12:
        return value/length
    return np.array([1.,0.,0.]) if fallback is None else fallback



def bounded_wrist(local, measured, r0, t0):
    source=local[TIPS]
    u, singular, vt=np.linalg.svd((source-source.mean(0)).T@(measured-measured.mean(0)))
    candidate=vt.T@np.diag([1,1,np.linalg.det(vt.T@u.T)])@u.T
    delta=Rotation.from_matrix(r0.T@candidate).as_rotvec()
    angle=np.linalg.norm(delta)
    cap=np.deg2rad(35.)
    if angle>cap:delta*=cap/angle
    # A nearly collinear set does not independently determine rotation.
    degenerate=bool(singular[1]<max(singular[0]*.02,1e-10))
    if degenerate:delta*=0.
    rotation=r0@Rotation.from_rotvec(delta).as_matrix()
    translation=np.mean(measured-source@rotation.T,axis=0)
    shift=translation-t0;distance=np.linalg.norm(shift)
    if distance>.080:shift*=.080/distance
    return rotation,t0+shift,dict(rotation_delta_deg=float(np.rad2deg(np.linalg.norm(delta))),
        translation_delta_m=float(np.linalg.norm(shift)),rotation_bound_active=bool(angle>cap),
        translation_bound_active=bool(distance>.080),rotation_geometry_degenerate=degenerate)



def chain_angles(points):
    segments=np.diff(points,axis=0)
    segments=segments/np.maximum(np.linalg.norm(segments,axis=1)[:,None],1e-12)
    return np.degrees(np.arccos(np.clip(np.sum(segments[:-1]*segments[1:],axis=1),-1,1)))


def fabrik(original, target):
    points=np.array(original,float).copy();base=points[0].copy()
    lengths=np.linalg.norm(np.diff(points,axis=0),axis=1)
    total=float(lengths.sum());distance=float(np.linalg.norm(target-base))
    lower=max(0.,float(2*lengths.max()-total))
    reachable=lower-1e-8<=distance<=total+1e-8
    iterations=0
    if distance>total:
        direction=unit(target-base)
        points=base+np.r_[0.,np.cumsum(lengths)][:,None]*direction
    else:
        for iterations in range(1,81):
            points[-1]=target
            for i in range(len(points)-2,-1,-1):
                points[i]=points[i+1]+lengths[i]*unit(points[i]-points[i+1],unit(original[i]-original[i+1]))
            points[0]=base
            for i in range(len(points)-1):
                points[i+1]=points[i]+lengths[i]*unit(points[i+1]-points[i],unit(original[i+1]-original[i]))
            if np.linalg.norm(points[-1]-target)<1e-5:break
    residual=float(np.linalg.norm(points[-1]-target))
    before_angles=chain_angles(original);after_angles=chain_angles(points)
    return points,dict(endpoint_reachable_by_chain_lengths=bool(reachable),endpoint_error_m=residual,
        endpoint_matches_within_2mm=bool(residual<=.002),iterations=iterations,
        bone_lengths_m=lengths.tolist(),max_bone_length_error_m=float(np.max(abs(np.linalg.norm(np.diff(points,axis=0),axis=1)-lengths))),
        original_turn_angles_deg=before_angles.tolist(),derived_turn_angles_deg=after_angles.tolist(),
        max_turn_angle_change_deg=float(np.max(abs(after_angles-before_angles))),
        extreme_turn_above_150deg=bool(np.any(after_angles>150)),
        joint_limits_anatomically_verified=False)

