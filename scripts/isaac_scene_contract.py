"""Deterministic local Isaac scene geometry, independent of object substitution.

These cases only change scene geometry. An explicitly unqualified interface
probe may run the unchanged04 targets through05 R0. Future action adaptation
belongs to06 and is required separately before claiming qualified task data.
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

SCENE_IDS = ('baseline', 'near-left', 'near-tilt')


def joint_reference_hash(path):
    """Bind named04 q values independently of ZIP metadata or compression."""
    root=Path(__file__).resolve().parents[1];path=Path(path).resolve()
    if not _data_root.within(path, root): raise ValueError('Original04 reference must remain in the D project')
    with np.load(path,allow_pickle=False)as data:
        names=data['joint_names'].tolist();q=np.asarray(data['q'],dtype='<f8')
    if len(names)!=29 or q.ndim!=2 or q.shape[1]!=29 or not np.isfinite(q).all(): raise ValueError('Original04 source requires finite named29 q')
    identity=json.dumps(names,separators=(',',':'),ensure_ascii=False).encode('utf-8')+q.tobytes(order='C')
    return hashlib.sha256(identity).hexdigest()


def scene_config_hash(config):
    if 'sceneConfigHash' in config:
        raise ValueError('Scene hash must remain outside its canonical numeric configuration')
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')).hexdigest()


def vector(value, size, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(name+' must be a finite vector of length '+str(size))
    return result


def quaternion(value):
    q = vector(value, 4, 'WXYZ quaternion')
    if abs(np.linalg.norm(q)-1.) > 1e-3:
        raise ValueError('Scene quaternion must be normalized')
    q = q/np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def quat_wxyz(rotation):
    q = rotation.as_quat()[[3, 0, 1, 2]]
    return (q if q[0] >= 0 else -q).tolist()


def tilted_platform(initial_xy, goal_xy, rotation, table_z, height, bottom_radius):
    """One static cuboid supports both poses without overlapping separate pads."""
    matrix = rotation.as_matrix(); normal = matrix[:, 2]; thickness = .018; gap = .0003
    center_xy = (initial_xy+goal_xy)/2-normal[:2]*(height/2+thickness/2+gap)
    local = [np.linalg.solve(matrix[:2, :2], xy-center_xy-normal[:2]*(height/2+thickness/2+gap)) for xy in [initial_xy, goal_xy]]
    half = np.maximum(np.max(np.abs(local), axis=0)+bottom_radius+.015, .060)
    if np.any(half > .30):
        raise ValueError('Local scene support exceeds its bounded600mm workspace')
    size = np.r_[2*half, thickness]
    center = np.r_[center_xy, table_z+np.abs(matrix[2])@(size/2)]
    surface = [center+matrix[:, :2]@uv+normal*thickness/2 for uv in local]
    cup_positions = [point+normal*(height/2+gap) for point in surface]
    support = dict(id='tilted-support', position=center.tolist(), quaternionWxyz=quat_wxyz(rotation), size=size.tolist(), static=True)
    return cup_positions, support, dict(point=surface[1].tolist(), normal=normal.tolist())


def resolve_scene(selection, prepared):
    scene_set = selection.get('sceneSet', 'native_local')
    scene = selection.get('scene', selection.get('sceneId', 'baseline'))
    seed = selection.get('seed', selection.get('sceneSeed', 0))
    if scene_set in ('deployment', 'source_scene'):
        scene = 'baseline'
    elif scene_set != 'native_local' or scene not in SCENE_IDS:
        raise ValueError('Only native_local baseline/near-left/near-tilt are executable; dark/occlusion/moving cases are unavailable')
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= seed <= 2147483647:
        raise ValueError('Scene seed must be an integer in0..2147483647')
    if selection.get('robot', 'fr3_sharpa_right') != 'fr3_sharpa_right' or selection.get('engine', 'isaac') != 'isaac':
        raise ValueError('Local scene contract requires the FR3/Sharpa-right Isaac target')
    start = vector(prepared['objectInitialPosition'], 3, 'Source initial position')
    source_q = quaternion(prepared['objectInitialQuaternionWxyz'])
    source_rotation = Rotation.from_quat(source_q[[1, 2, 3, 0]])
    goal = vector(prepared['objectGoalPosition'], 3, 'Source goal position')
    base = vector(prepared.get('robotBasePosition', [-.1, 0., .432]), 3, 'Robot base')
    table_z = float(prepared.get('tableTopZ', .415))
    height = float(prepared.get('cupHeightM', prepared.get('cup_height_m', .09)))
    bottom = float(prepared.get('cupBottomDiameterM', prepared.get('cup_bottom_diameter_m', .048)))/2
    if not np.isfinite([table_z, height, bottom]).all() or not .02 <= height <= .30 or not .005 <= bottom <= .10:
        raise ValueError('Source object dimensions/table must be finite and inside the local interface bounds')
    if np.linalg.norm(base-np.array([-.1, 0., .432])) > .001:
        raise ValueError('Local scene cases preserve the fixed FR3 base contract')
    supports = []
    if scene == 'baseline':
        if scene_set == 'source_scene' and prepared.get('recordedSupportCuboid'):
            supports = [prepared['recordedSupportCuboid']]
        initial = start.copy(); new_goal = goal.copy(); rotation = source_rotation
        goal_support = dict(point=[float(goal[0]), float(goal[1]), table_z], normal=[0., 0., 1.])
        eye = prepared.get('cameraEye', [1., -.9, 1.05]); target = prepared.get('cameraTarget', [.35, 0., .5])
    else:
        offset, yaw, tilt = ([-.030, .020], 5., 0.) if scene == 'near-left' else ([.025, -.015], -5., 3.)
        rotation = Rotation.from_euler('z', yaw, degrees=True)*Rotation.from_euler('y', tilt, degrees=True)
        delta = rotation*source_rotation.inv()
        initial_xy = start[:2]+np.asarray(offset)
        goal_xy = initial_xy+delta.apply(goal-start)[:2]
        if np.any(np.abs(np.r_[initial_xy-[.35, 0.], goal_xy-[.35, 0.]]) > np.tile([.42, .42], 2)):
            raise ValueError('Variant initial/goal positions exceed the bounded native tabletop region')
        if scene == 'near-left':
            initial = np.r_[initial_xy, table_z+height/2+.0003]
            new_goal = np.r_[goal_xy, table_z+height/2+.0003]
            goal_support = dict(point=[float(goal_xy[0]), float(goal_xy[1]), table_z], normal=[0., 0., 1.])
        else:
            poses, support, goal_support = tilted_platform(initial_xy, goal_xy, rotation, table_z, height, bottom)
            initial, new_goal = poses; supports = [support]
        eye = [1.0, -1.0, 1.12] if scene == 'near-left' else [1.05, -.75, 1.16]
        target = ((initial+new_goal)/2+[0., 0., .025]).tolist()
    delta_rotation = (rotation*source_rotation.inv()).as_matrix()
    delta_translation = initial-delta_rotation@start
    reference=prepared.get('referenceFile')
    original_q_hash=joint_reference_hash(reference)if reference else None
    config = dict(schema='isaac-local-scene-contract-v1', sceneSet=scene_set, sceneId=scene, sceneSeed=int(seed),
        robot='fr3_sharpa_right', engine='isaac', units='m_rad_s', coordinateFrame='Native robot world; Z-up; proper SE3',
        sourceToSceneRotation=delta_rotation.tolist(), sourceToSceneTranslation=delta_translation.tolist(),
        objectInitialPosition=initial.tolist(), objectInitialQuaternionWxyz=quat_wxyz(rotation), objectGoalPosition=new_goal.tolist(),
        robotBasePosition=base.tolist(), tableTopZ=table_z, cameraEye=vector(eye, 3, 'Camera eye').tolist(), cameraTarget=vector(target, 3, 'Camera target').tolist(),
        supportCuboids=supports, goalSupport=goal_support,
        objectDimensionBinding=dict(heightM=height, bottomDiameterM=2*bottom),
        **({'objectPhysicsPrior':prepared['objectPhysicsPrior']} if 'objectPhysicsPrior' in prepared else {}),
        sourceBinding=prepared.get('sourceBinding', {}), objectIdentity=prepared.get('objectId', 'white_cup_2'),
        purpose='interfaceOriginalActionProbe', interfaceOriginalActionProbe=True, interfaceValidationOnly=True,
        actionAdaptationStatus='not_run', actionSource='unmodified_stage04_q',
        requiresActionAdaptationForQualifiedUse=scene!='baseline', reuseJointReferenceAllowedForInterfaceProbe=True,
        sourceQSha256=original_q_hash, sourceQBindingStatus='bound_original04_q'if reference else 'not_available_until04_reference',
        sourceToSceneTransformPurpose='Scene relationship only; not an08 action transform', executable=True,
        qualified=False, qualification='interface_only_unqualified', trainingEligible=False, sourceReconstructionQualified=False,
        stochasticGeometryRandomization=False, repeatedSeedsAreIndependentEvidence=False,
        goalHeightPolicy='Actual declared support surface; XY keeps transformed source-relative displacement',
        supportProvenance='Baseline recorded support approximation' if scene=='baseline' else 'Declared static simulation support, not recovered human-scene geometry')
    return dict(**config, sceneConfig=config, sceneConfigHash=scene_config_hash(config))
