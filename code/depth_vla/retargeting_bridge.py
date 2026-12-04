"""Named SDK mapping and object-relative SE(3) data bridge, without world-pose claims."""
from __future__ import annotations

import numpy as np

SDK21 = ('wrist', 'thumb_metacarpal', 'thumb_proximal', 'thumb_distal', 'thumb_tip',
         'index_proximal', 'index_intermediate', 'index_distal', 'index_tip',
         'middle_proximal', 'middle_intermediate', 'middle_distal', 'middle_tip',
         'ring_proximal', 'ring_intermediate', 'ring_distal', 'ring_tip',
         'little_proximal', 'little_intermediate', 'little_distal', 'little_tip')


def sdk_to_21(record, *, hand_side='left'):
    if record['hand_side'] != hand_side or record['position_unit'] != 'm' or record['coordinate_frame'] != 'wrist_local':
        raise ValueError('SDK hand, unit or coordinate-frame mismatch')
    names = record['names']
    if len(names) != len(set(names)) or len(names) != 25:
        raise ValueError('Duplicate or incomplete SDK joint identities')
    positions = np.asarray(record['positions_local'], float)
    if positions.shape != (25, 3) or not np.isfinite(positions).all():
        raise ValueError('Unavailable SDK geometry')
    return positions[[names.index(name) for name in SDK21]].copy()


def palm_basis(points):
    """A proper anatomical rotation; does not estimate an SDK-to-camera extrinsic."""
    points = np.asarray(points, float)
    x = points[5] - points[17]
    if np.linalg.norm(x) < 1e-5:
        raise ValueError('Degenerate palm width')
    x /= np.linalg.norm(x)
    z = points[9] - points[0]
    z -= x * np.dot(x, z)
    if np.linalg.norm(z) < 1e-5:
        raise ValueError('Degenerate palm length')
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    basis = np.column_stack([x, y, z])
    if not np.allclose(basis.T @ basis, np.eye(3), atol=1e-7) or np.linalg.det(basis) < .999:
        raise ValueError('Invalid anatomical rotation')
    return basis


def named_joint_order(values, source_names, target_names):
    if len(source_names) != len(set(source_names)) or len(target_names) != len(set(target_names)):
        raise ValueError('Ambiguous joint order')
    if set(source_names) != set(target_names):
        raise ValueError('Unmatched joint names; no positional fallback')
    return np.asarray(values)[[source_names.index(name) for name in target_names]]


def validate_se3(value):
    value = np.asarray(value, float)
    if value.shape != (4, 4) or not np.isfinite(value).all() or not np.allclose(value[3], [0, 0, 0, 1]):
        raise ValueError('Invalid homogeneous transform')
    if not np.allclose(value[:3, :3].T @ value[:3, :3], np.eye(3), atol=1e-5) or np.linalg.det(value[:3, :3]) < .999:
        raise ValueError('Rotation is not proper')
    return value


def object_relative_targets(source_eef, source_object, target_object):
    """MimicGen-style rigid subtask transform; generation still needs physics."""
    source_object = validate_se3(source_object)
    target_object = validate_se3(target_object)
    return np.asarray([target_object @ np.linalg.inv(source_object) @ validate_se3(t) for t in source_eef])


def future_label_mask(time_s, available_s, parent_end_s, horizon_s, offset_bound_s=None):
    """Unknown physical offset cannot acquire a fabricated precise pairing mask."""
    if offset_bound_s is None:
        return False
    return bool(available_s <= time_s + horizon_s and time_s + horizon_s + offset_bound_s <= parent_end_s)
