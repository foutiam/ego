"""Bind a V7 mask target to a recorded selection or an explicit automatic seed."""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import base64
from functools import lru_cache
import hashlib
import json
import re
import struct

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from generic_video_observations import _normalize_initial_target
from object_profiles import profile_snapshot, validate_snapshot
from prepare_raw import active_target_asset
from v7_source_inputs import V, digest, own_path


def _same_geometry(a, b):
    if a.get('object_id') != b.get('object_id'):
        return False
    keys = ('height_m', 'rim_diameter_m', 'bottom_diameter_m', 'wall_thickness_m')
    try:
        return all(np.isfinite(float(a[k])) and np.isfinite(float(b[k])) and
                   abs(float(a[k]) - float(b[k])) <= 1e-9 for k in keys)
    except (KeyError, TypeError, ValueError):
        return False


def _profile_for_source(src):
    calibration = [p for p in src.bindings if p.name == 'calibration.json']
    if len(calibration) != 1:
        raise ValueError('Expected exactly one source calibration')
    profile = profile_snapshot(src.shape['object_id'], selected_session=calibration[0].parent.name)
    if not _same_geometry(validate_snapshot(profile), src.shape):
        raise ValueError('Selected 07 object profile differs from prepared geometry')
    profile_source = own_path(profile['source_file'])
    if digest(profile_source) != profile['source_file_sha256']:
        raise ValueError('Object profile source changed')
    src.proof[str(profile_source)] = digest(profile_source)
    mesh = profile.get('robot_mesh', {})
    for key, sha_key in (('mesh_path', 'mesh_sha256'), ('descriptor_path', 'descriptor_sha256')):
        if mesh.get(key):
            path = own_path(mesh[key])
            if digest(path) != mesh.get(sha_key):
                raise ValueError('Object profile asset changed: ' + key)
            src.proof[str(path)] = digest(path)
    return profile


# This is the same built-in geometry the editor displays for this profile.
EDITOR_PREVIEW_ASSETS = {'white_cup_2': 'object-preview-mesh.js'}


def _editor_model(src, profile):
    name = EDITOR_PREVIEW_ASSETS.get(profile['object_id'])
    preview = _data_root.join(V, name) if name else None
    registered = profile['robot_mesh']
    if preview and preview.is_file():
        asset, kind = own_path(preview), 'editor_embedded_stl'
    elif registered.get('available'):
        asset, kind = own_path(registered['mesh_path']), 'registered_stl'
    else:
        return dict(kind='selected_dimensions', object_id=profile['object_id'])
    sha = digest(asset)
    src.proof[str(asset)] = sha
    editor_vertices(str(asset), sha, kind)
    return dict(kind=kind, object_id=profile['object_id'], path=str(asset), sha256=sha)


@lru_cache(maxsize=4)
def editor_vertices(path, sha, kind):
    payload = own_path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != sha:
        raise ValueError('Saved target projection mesh changed')
    if kind == 'editor_embedded_stl':
        field = re.search(rb'window\.EGO_OBJECT_PREVIEW_STL\s*=\s*"([A-Za-z0-9+/=]+)"\s*;', payload)
        if field is None:
            raise ValueError('Malformed target editor STL asset')
        payload = base64.b64decode(field[1], validate=True)
    if len(payload) < 84:
        raise ValueError('Incomplete target projection STL')
    count = struct.unpack_from('<I', payload, 80)[0]
    if not 0 < count <= 200000 or len(payload) != 84 + 50 * count:
        raise ValueError('Malformed target projection STL')
    face = np.dtype([('normal', '<f4', 3), ('verts', '<f4', (3, 3)), ('attribute', '<u2')])
    vertices = np.unique(np.frombuffer(payload, dtype=face, offset=84)['verts'].reshape(-1, 3), axis=0)
    if not np.isfinite(vertices).all():
        raise ValueError('Invalid target projection vertices')
    vertices.setflags(write=False)
    return vertices


def editor_pose_in_reference(row, pose):
    # Convert the optical pose using the camera at the annotated exposure.
    camera = row.get('camera') or {}
    if not camera.get('valid'):
        raise ValueError('Saved target exposure lacks a valid camera pose')
    rotation = np.asarray(camera['R_cam_from_reference'], float)
    translation = np.asarray(camera['t_cam_from_reference_m'], float)
    orientation = Rotation.from_euler('xyz', pose['rotationDeg'], degrees=True).as_matrix()
    center = rotation.T @ (np.asarray(pose['translationM']) - translation)
    return center, rotation.T @ orientation


def _saved_pose(spec):
    if 'targetPose' not in spec:
        return None
    pose = spec['targetPose']
    if not isinstance(pose, dict) or pose.get('frame') != 'cam0_optical':
        raise ValueError('Saved target pose must use CAM0 optical coordinates')
    values = (pose.get('translationM'), pose.get('rotationDeg'))
    if any(not isinstance(v, list) or len(v) != 3 or
           any(type(x) not in (int, float) or not np.isfinite(x) for x in v) for v in values):
        raise ValueError('Saved target pose is invalid')
    (x, y, z), angles = values
    if not (.1 <= z <= 3. and abs(x) <= 3. and abs(y) <= 3. and all(abs(a) <= 180. for a in angles)):
        raise ValueError('Saved target pose is outside the editor bounds')
    return dict(frame='cam0_optical', translationM=[float(x), float(y), float(z)],
                rotationDeg=[float(a) for a in angles])


def resolve_selection(src, mode):
    if mode not in ('automatic', 'target-editor'):
        raise ValueError('Choose automatic or target-editor explicitly')
    profile = _profile_for_source(src)
    result = dict(mode=mode, clip=src.clip, target_revision=src.revision,
                  source_target_revision=src.source_revision, object_profile=profile,
                  human_selected_target=False, human_mask_annotation=False,
                  old_object_poses_used=False, target_identity_independently_verified=False)
    current = V / 'targets' / src.clip / 'current.json'
    if mode == 'automatic':
        if src.revision != 'default' or current.is_file():
            raise ValueError('Automatic selection cannot silently override a saved target')
        result.update(anchor_index=None, anchor_eye=None, positive_point=None,
                      source='same_exposure_geometry_initialization',
                      semantics='automatic_target_hypothesis_not_human_annotation_or_pose_truth')
        return result
    if not current.is_file():
        raise ValueError('targetEditor target has not been saved for this clip')
    pointer = json.loads(current.read_text(encoding='utf8'))
    spec_path = own_path(pointer['specPath'])
    selection_root = (V / 'targets' / src.clip / 'selections').resolve()
    if not _data_root.within(spec_path, selection_root):
        raise ValueError('Target selection is outside this clip')
    spec = json.loads(spec_path.read_text(encoding='utf8'))
    if (spec.get('schema') != 'recorded-target-seed-v1' or spec.get('clip') != src.clip or
            pointer.get('clip') != src.clip or pointer.get('revision') != src.revision or
            spec.get('revision') != src.revision):
        raise ValueError('Saved target selection clip or revision differs')
    snapshot = spec.get('objectProfileSnapshot')
    if not _same_geometry(validate_snapshot(snapshot, require_robot_mesh=False), src.shape):
        raise ValueError('Saved target profile differs from this source model')
    initial = _normalize_initial_target({'initial_target': spec.get('initial_target')}, src.rows)
    if not initial or initial.get('source') != 'user_click' or set(initial['eyes']) != {'0'}:
        raise ValueError('Saved target does not provide the expected left-eye source point')
    eye_seed = initial['eyes']['0']
    points = np.asarray(eye_seed.get('positive'), dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) != 1 or not np.isfinite(points).all():
        raise ValueError('Saved target must contain one finite source-image point')
    anchor = int(initial['anchor_index'])
    row, eyes = src.exposure(anchor)
    eye = eyes[0]
    if int(eye_seed.get('source_device_ns')) != int(eye['device_ns']):
        raise ValueError('Saved target is from a different camera exposure')
    if abs(float(eye_seed.get('source_time_s')) - float(row['time_s'])) > 1e-6:
        raise ValueError('Saved target is from a different exposure time')
    seed_image = active_target_asset(eye_seed['source_image'])
    seed_sha = digest(seed_image)
    if (seed_sha != eye_seed.get('source_sha256') or seed_sha != spec.get('sourceImageSha256') or
            active_target_asset(spec['sourceImage']) != seed_image or str(spec.get('sourceDeviceNs')) != str(eye['device_ns'])):
        raise ValueError('Saved target image or timestamp changed')
    same_image = seed_sha == digest(eye['source_image'])
    if not same_image:
        if (eye_seed.get('source_identity') != 'same_exposure_recorded_preview' or
                not seed_image.stem.isdigit() or int(seed_image.stem) != int(eye['device_ns'])):
            raise ValueError('Saved target image does not match the source exposure')
    image = cv2.imread(str(eye['source_image']))
    selected_image = cv2.imread(str(seed_image))
    if image is None or selected_image is None:
        raise ValueError('Saved target images cannot be decoded')
    if eye_seed.get('seed_coordinate_grid') != [image.shape[1], image.shape[0]]:
        raise ValueError('Saved target pixel grid differs from the source')
    if eye_seed.get('source_image_size') != [selected_image.shape[1], selected_image.shape[0]]:
        raise ValueError('Saved target original image size differs')
    if any(points[0] < 0) or points[0, 0] >= image.shape[1] or points[0, 1] >= image.shape[0]:
        raise ValueError('Saved target point is outside the source image')
    calibration = next(p for p in src.bindings if p.name == 'calibration.json')
    if spec.get('calibrationSha256') != digest(calibration):
        raise ValueError('Saved target calibration differs from the recording')
    src.proof[str(seed_image)] = seed_sha
    src.proof[str(spec_path)] = digest(spec_path)
    src.proof[str(current.resolve())] = digest(current)
    result.update(anchor_index=anchor, anchor_eye=0, positive_point=points[0].tolist(),
                  seed_coordinate_grid=eye_seed.get('seed_coordinate_grid'),
                  selection_path=str(spec_path), selection_sha256=digest(spec_path),
                  source='targetEditor_saved_left_eye_point', human_selected_target=True,
                  semantics='human_target_point_not_human_mask_or_measured_3d_pose')
    pose = _saved_pose(spec)
    if pose is not None:
        result.update(editor_pose_cam0=pose, editor_model=_editor_model(src, profile),
                      source='targetEditor_saved_model_alignment',
                      semantics='human_aligned_model_pose_prior_not_measured_3d_pose')
    return result
