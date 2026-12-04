"""Shared hand-chain geometry and rotation conversion."""

import math

import numpy as np


TIPS = np.array([4,9,14,19,24])

CHAINS = [[1,2,3,4],[6,7,8,9],[11,12,13,14],[16,17,18,19],[21,22,23,24]]

def unit(value, fallback=None):
    length=np.linalg.norm(value)
    if length>1e-12:
        return value/length
    return np.array([1.,0.,0.]) if fallback is None else fallback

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

def chain_angles(points):
    segments=np.diff(points,axis=0)
    segments=segments/np.maximum(np.linalg.norm(segments,axis=1)[:,None],1e-12)
    return np.degrees(np.arccos(np.clip(np.sum(segments[:-1]*segments[1:],axis=1),-1,1)))


def matrix_to_quaternion_xyzw(matrix) -> tuple:
    """Rotation matrix -> unit quaternion (x, y, z, w), sign-normalised to w >= 0."""
    m = np.asarray(matrix, dtype=float).reshape(3, 3)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    values = np.array([x, y, z, w], dtype=float)
    values /= np.linalg.norm(values)
    if values[3] < 0.0:
        values = -values
    return tuple(float(v) for v in values)
