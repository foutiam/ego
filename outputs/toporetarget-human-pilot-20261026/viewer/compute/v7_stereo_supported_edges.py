"""Optional, source-correlated filtering of existing visible boundary pixels.

``filter_edges(model, row, eyes, cloud_points, out_dir)`` returns copied eye
records and a JSON-compatible audit.  The caller must supply a same-exposure,
LR-consistent, source-bound cloud in recording-reference coordinates.  This
module only reprojects those points; it never generates 3-D data or consumes a
candidate object pose.  Unsupported boundary pixels remain unclassified, not
background.  Existing masks, occluders, markers and unknown cuts are unchanged.

Successful eyes receive a new, exclusively created PNG and matching hash.
Cloud support and held-out image tiles are correlated same-frame evidence, not
independent ground truth or a target-identity assertion.
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
from pathlib import Path
import hashlib
import uuid

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[4]
VERSION = 'v7-stereo-supported-edges-v1'
MAX_INPUT_POINTS = 200_000
MAX_PROJECTED_POINTS = 50_000
MAX_IMAGE_PIXELS = 4_500_000
MAX_IMAGE_BYTES = 64 * 1024 * 1024
MIN_UNIQUE_CLOUD_PIXELS = 9
MIN_EDGE_PIXELS = 9
MIN_SPATIAL_SPAN_PX = 8
NEIGHBORHOOD_PX = 11
MAX_STEREO_GAP_NS = 5_000_000


class _Unavailable(Exception):
    pass


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _path(value):
    path = Path(value)
    return (path if path.is_absolute() else _data_root.join(ROOT, path)).resolve()


def _same_path(a, b):
    return _path(a) == _path(b)


def _read_image(path, flag, label, expected_hash=None):
    try:
        resolved = _path(path)
        if not _data_root.within(resolved, ROOT.resolve()) or resolved.suffix.lower() not in (
                '.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp', '.pgm', '.ppm', '.pnm'):
            raise _Unavailable(label + '_outside_project_or_not_image')
        data = resolved.read_bytes()
        if not data or len(data) > MAX_IMAGE_BYTES:
            raise _Unavailable(label + '_empty_or_too_large')
        sha = _hash(data)
        if expected_hash and sha.lower() != str(expected_hash).lower():
            raise _Unavailable(label + '_hash_mismatch')
        image = cv2.imdecode(np.frombuffer(data, np.uint8), flag)
        if image is None or image.ndim < 2 or image.shape[0] * image.shape[1] > MAX_IMAGE_PIXELS:
            raise _Unavailable(label + '_unavailable_or_too_large')
        return image, {'path': str(resolved), 'sha256': sha}
    except (OSError, TypeError, ValueError, cv2.error) as exc:
        raise _Unavailable(label + '_unreadable') from exc


def _rotation(value):
    try:
        matrix = np.asarray(value, float)
        if (matrix.shape != (3, 3) or not np.isfinite(matrix).all() or
                not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-3) or
                abs(float(np.linalg.det(matrix)) - 1.) > 1e-3):
            return None
        return matrix
    except (ValueError, TypeError):
        return None


def _vector(value):
    try:
        result = np.asarray(value, float)
        return result if result.shape == (3,) and np.isfinite(result).all() else None
    except (ValueError, TypeError):
        return None


def _camera(value):
    if not isinstance(value, dict) or value.get('valid') is not True:
        return None
    r = _rotation(value.get('R_cam_from_reference'))
    t = _vector(value.get('t_cam_from_reference_m'))
    return None if r is None or t is None else (r, t)


def _calibration(model):
    try:
        r10, t10 = _rotation(model.r10), _vector(model.t10)
        if r10 is None or t10 is None or np.linalg.norm(t10) < 1e-8 or len(model.cams) != 2:
            raise ValueError('invalid stereo transform')
        cameras = []
        for camera in model.cams:
            k = np.asarray(camera.K, float).reshape(3, 3)
            d = np.asarray(camera.D, float).reshape(-1)
            if (len(d) != 4 or not np.isfinite(k).all() or not np.isfinite(d).all() or
                    k[0, 0] <= 0 or k[1, 1] <= 0):
                raise ValueError('invalid fisheye calibration')
            cameras.append((camera, k, d))
        return r10, t10, cameras
    except (AttributeError, TypeError, ValueError) as exc:
        raise _Unavailable('invalid_stereo_calibration') from exc


def _eye_camera(base, observation, eye, r10, t10):
    own = observation.get('camera')
    if own is not None:
        pose = _camera(own)
        if pose is None:
            raise _Unavailable('invalid_eye_camera')
        if eye == 0 or not (np.allclose(pose[0], base[0], atol=1e-8) and
                             np.allclose(pose[1], base[1], atol=1e-8)):
            return pose
    if eye == 0:
        return base
    return r10 @ base[0], r10 @ base[1] + t10


def _device_ns(value):
    if isinstance(value, (bool, np.bool_)):
        return None
    try:
        stamp = int(value)
        if stamp < 0 or stamp > 2**63 - 1:
            return None
        if isinstance(value, (float, np.floating)) and (not np.isfinite(value) or stamp != value):
            return None
        return stamp
    except (TypeError, ValueError, OverflowError):
        return None


def _dilate(mask, width):
    return cv2.dilate(np.asarray(mask, np.uint8), np.ones((width, width), np.uint8)) > 0


def _sample_xy(mask):
    y, x = np.nonzero(mask)
    if len(x) > 4096:
        indexes = np.linspace(0, len(x) - 1, 4096, dtype=np.int64)
        x, y = x[indexes], y[indexes]
    return x, y


def _holdout(x, y, size, phase):
    return ((x // size + 2 * (y // size) + phase) % 4) == 0


def _distribution(foreground, visible):
    """Mirror the candidate producer's deterministic spatial-tile split."""
    fx, fy = _sample_xy(foreground)
    bx, by = _sample_xy(visible)
    best = (-1., 12, 0)
    selected = None
    for size in (12, 6, 3):
        viable = []
        for phase in range(4):
            fg_held = int(np.sum(_holdout(fx, fy, size, phase)))
            edge_held = int(np.sum(_holdout(bx, by, size, phase)))
            score = (min(fg_held, len(fx) - fg_held) / max(1, len(fx)) +
                     min(edge_held, len(bx) - edge_held) / max(1, len(bx)))
            if score > best[0]:
                best = (score, size, phase)
            if (fg_held >= 6 and len(fx) - fg_held >= 12 and
                    (not len(bx) or (edge_held >= 3 and len(bx) - edge_held >= 6))):
                viable.append((score, size, phase))
        if viable:
            selected = max(viable)[1:]
            break
    size, phase = selected if selected is not None else best[1:]
    y, x = np.nonzero(visible)
    held = _holdout(x, y, size, phase)
    train = min(72, int(np.count_nonzero(~held)))
    holdout = min(24, int(np.count_nonzero(held)))
    span = int(max(np.ptp(bx), np.ptp(by))) if len(bx) else 0
    tiles = len(np.unique(np.column_stack((bx // size, by // size)), axis=0))
    return {'tile_size_px': int(size), 'tile_phase': int(phase),
            'train_samples': train, 'holdout_samples': holdout,
            'distinct_tiles': int(tiles), 'maximum_span_px': span}


def _project(points, r, t, k, d, shape):
    xyz = points @ r.T + t
    if not np.isfinite(xyz).all():
        raise _Unavailable('nonfinite_camera_points')
    positive = xyz[:, 2] > 1e-6
    if int(positive.sum()) < MIN_UNIQUE_CLOUD_PIXELS:
        raise _Unavailable('insufficient_points_in_front_of_eye')
    try:
        uv = cv2.fisheye.projectPoints(xyz[positive].reshape(-1, 1, 3),
                                       np.zeros(3), np.zeros(3), k, d)[0].reshape(-1, 2)
    except cv2.error as exc:
        raise _Unavailable('fisheye_projection_failed') from exc
    if not np.isfinite(uv).all():
        raise _Unavailable('nonfinite_fisheye_projection')
    h, w = shape
    radius = NEIGHBORHOOD_PX // 2
    near_float = ((uv[:, 0] >= -radius - 1) & (uv[:, 0] <= w + radius) &
                  (uv[:, 1] >= -radius - 1) & (uv[:, 1] <= h + radius))
    xy = np.rint(uv[near_float]).astype(np.int64)
    in_image = ((xy[:, 0] >= 0) & (xy[:, 0] < w) &
                (xy[:, 1] >= 0) & (xy[:, 1] < h))
    unique = np.unique(xy[in_image], axis=0)
    if len(unique) < MIN_UNIQUE_CLOUD_PIXELS:
        raise _Unavailable('insufficient_unique_cloud_projections')
    near = ((xy[:, 0] >= -radius) & (xy[:, 0] < w + radius) &
            (xy[:, 1] >= -radius) & (xy[:, 1] < h + radius))
    nearby_xy = xy[near] + radius
    canvas = np.zeros((h + 2 * radius, w + 2 * radius), np.uint8)
    canvas[nearby_xy[:, 1], nearby_xy[:, 0]] = 1
    support = _dilate(canvas, NEIGHBORHOOD_PX)[radius:radius + h, radius:radius + w]
    return support, {'points_in_front': int(positive.sum()),
                     'points_projected_in_image': int(in_image.sum()),
                     'unique_cloud_pixels': int(len(unique))}


def _prepare_directory(out_dir):
    root = ROOT.resolve(strict=True)
    requested = Path(out_dir)
    if not requested.is_absolute():
        requested = root / requested
    parent = requested.parent.resolve(strict=True)
    if not parent.is_dir() or not _data_root.within(parent, root):
        raise _Unavailable('output_parent_outside_project_or_missing')
    directory = parent / requested.name
    if directory.is_symlink():
        raise _Unavailable('output_directory_is_symlink')
    if not directory.exists():
        directory.mkdir(exist_ok=False)
    if not directory.is_dir():
        raise _Unavailable('output_directory_not_directory')
    return directory.resolve()


def _write_edge(path, mask):
    ok, encoded = cv2.imencode('.png', np.asarray(mask, np.uint8) * 255)
    if not ok:
        raise _Unavailable('edge_png_encode_failed')
    data = encoded.tobytes()
    created = False
    try:
        with Path(path).open('xb') as stream:
            created = True
            stream.write(data)
        if _hash(Path(path).read_bytes()) != _hash(data):
            raise _Unavailable('edge_png_persisted_hash_mismatch')
    except (OSError, _Unavailable):
        if created:
            try:
                Path(path).unlink()
            except OSError:
                pass
        raise
    return {'path': str(Path(path).resolve()), 'sha256': _hash(data)}


def _eye_data(model, row, eye, eye_index):
    paths = row.get('source_paths')
    if paths is not None and (not isinstance(paths, (list, tuple)) or len(paths) < 2 or not paths[eye_index]):
        raise _Unavailable('incomplete_source_paths')
    expected = paths[eye_index] if paths is not None else None
    source = eye.get('source_image') or expected
    if not source or (expected and not _same_path(source, expected)):
        raise _Unavailable('source_image_does_not_match_exposure')
    stamp = _device_ns(eye.get('device_ns'))
    if stamp is None:
        raise _Unavailable('invalid_eye_device_time')
    stem = _path(source).stem
    if stem.isdigit() and int(stem) != stamp:
        raise _Unavailable('source_filename_device_time_mismatch')
    if eye.get('coordinate_space') not in (None, 'source_image_pixels'):
        raise _Unavailable('unsupported_pixel_coordinate_space')
    image, image_binding = _read_image(source, cv2.IMREAD_COLOR, 'source_image', eye.get('source_sha256'))
    shape = image.shape[:2]
    camera = model.cams[eye_index]
    width, height = int(getattr(camera, 'width', 0)), int(getattr(camera, 'height', 0))
    if (width and width != shape[1]) or (height and height != shape[0]):
        raise _Unavailable('image_grid_does_not_match_calibration')
    raw, mask_binding = _read_image(eye.get('mask_path'), cv2.IMREAD_GRAYSCALE, 'target_mask', eye.get('mask_sha256'))
    edge, edge_binding = _read_image(eye.get('visible_boundary_path'), cv2.IMREAD_GRAYSCALE,
                                     'visible_boundary', eye.get('visible_boundary_sha256'))
    if raw.shape != shape or edge.shape != shape:
        raise _Unavailable('mask_or_boundary_pixel_grid_mismatch')
    raw, edge = raw > 0, edge > 0
    excluded = np.zeros(shape, bool)
    for key, width in (('occluder_path', 3), ('marker_exclusion_path', 3),
                       ('support_exclusion_path', 3), ('unknown_cut_boundary_path', 5),
                       ('unknown_mask_path', 5)):
        if eye.get(key):
            aux, _ = _read_image(eye[key], cv2.IMREAD_GRAYSCALE, key)
            if aux.shape != shape:
                raise _Unavailable('auxiliary_mask_pixel_grid_mismatch:' + key)
            excluded |= _dilate(aux > 0, width)
    foreground = raw & ~excluded
    eligible = _dilate(raw, 3) & ~_dilate(excluded, 5)
    eligible[[0, -1], :] = False
    eligible[:, [0, -1]] = False
    return {'shape': shape, 'edge': edge, 'foreground': foreground, 'eligible': eligible,
            'image_binding': image_binding, 'mask_binding': mask_binding,
            'edge_binding': edge_binding, 'device_ns': stamp}


def filter_edges(model, row, eyes, cloud_points, out_dir):
    """Condition existing visible contours on caller-verified stereo-cloud support."""
    audit = {'method': VERSION, 'code_version': VERSION,
             'code_sha256': _hash(Path(__file__).read_bytes()),
             'independent_ground_truth': False, 'cloud_computed_here': False,
             'cloud_provenance': 'caller_verified_same_exposure_lr_consistent_recording_reference',
             'unsupported_edge_semantics': 'unknown_not_background',
             'raw_masks_and_exclusions_unchanged': True,
             'holdout_semantics': 'same-frame_cloud_selected_spatial_tiles_correlated_not_independent',
             'neighborhood_px': NEIGHBORHOOD_PX, 'eyes': [], 'status': 'unchanged'}
    if not isinstance(eyes, (list, tuple)) or any(not isinstance(eye, dict) for eye in eyes):
        audit['reason'] = 'invalid_eye_records'
        return [], audit
    derived = [dict(eye) for eye in eyes]
    by_eye = {}
    for position, eye in enumerate(eyes):
        identity = eye.get('eye')
        if (isinstance(identity, (bool, np.bool_)) or not isinstance(identity, (int, np.integer))
                or int(identity) not in (0, 1) or int(identity) in by_eye):
            audit['reason'] = 'invalid_or_duplicate_eye'
            return derived, audit
        by_eye[int(identity)] = (position, eye)
    if set(by_eye) != {0, 1}:
        audit['reason'] = 'two_source_eyes_required'
        return derived, audit
    try:
        if not isinstance(row, dict):
            raise _Unavailable('invalid_source_row')
        base = _camera(row.get('camera'))
        if base is None:
            raise _Unavailable('camera_reference_unavailable')
        r10, t10, cameras = _calibration(model)
        stamps = [_device_ns(by_eye[i][1].get('device_ns')) for i in (0, 1)]
        if any(stamp is None for stamp in stamps):
            raise _Unavailable('invalid_eye_device_time')
        audit['stereo_device_gap_ms'] = abs(stamps[0] - stamps[1]) / 1e6
        if abs(stamps[0] - stamps[1]) > MAX_STEREO_GAP_NS:
            raise _Unavailable('stereo_device_gap_exceeds_5ms')
        if cloud_points is None:
            raise _Unavailable('cloud_unavailable')
        cloud = np.asarray(cloud_points, dtype=float)
        if cloud.ndim != 2 or cloud.shape[1] != 3 or len(cloud) < MIN_UNIQUE_CLOUD_PIXELS:
            raise _Unavailable('insufficient_or_invalid_cloud_shape')
        if len(cloud) > MAX_INPUT_POINTS:
            raise _Unavailable('cloud_exceeds_input_cap')
        if not np.isfinite(cloud).all():
            raise _Unavailable('nonfinite_cloud_points')
        audit['cloud_input_points'] = int(len(cloud))
        if len(cloud) > MAX_PROJECTED_POINTS:
            cloud = cloud[np.linspace(0, len(cloud) - 1, MAX_PROJECTED_POINTS, dtype=np.int64)]
        audit['cloud_used_points'] = int(len(cloud))
    except (_Unavailable, TypeError, ValueError, OverflowError) as exc:
        audit['reason'] = str(exc) or 'invalid_input'
        audit['eyes'] = [{'eye': i, 'status': 'unchanged', 'reason': audit['reason']}
                         for i in (0, 1)]
        return derived, audit

    output = None
    for eye_index in (0, 1):
        position, eye = by_eye[eye_index]
        decision = {'eye': eye_index, 'status': 'unchanged',
                    'independent_ground_truth': False, 'unsupported_edges': 'unknown_not_background'}
        audit['eyes'].append(decision)
        if not eye.get('visible_boundary_path'):
            decision['reason'] = 'visible_boundary_unavailable'
            continue
        try:
            data = _eye_data(model, row, eye, eye_index)
            decision['source_image'] = data['image_binding']
            decision['source_mask'] = data['mask_binding']
            decision['original_edge'] = data['edge_binding']
            decision['original_edge_pixels'] = int(data['edge'].sum())
            if not np.any(data['edge']):
                raise _Unavailable('visible_boundary_empty')
            r, t = _eye_camera(base, eye, eye_index, r10, t10)
            support, projection = _project(cloud, r, t, cameras[eye_index][1],
                                           cameras[eye_index][2], data['shape'])
            decision.update(projection)
            filtered = data['edge'] & support
            eligible = filtered & data['eligible']
            decision['supported_edge_pixels'] = int(filtered.sum())
            decision['unsupported_edge_pixels'] = int((data['edge'] & ~support).sum())
            decision['candidate_eligible_edge_pixels'] = int(eligible.sum())
            decision['foreground_pixels'] = int(data['foreground'].sum())
            distribution = _distribution(data['foreground'], eligible)
            decision['spatial_support'] = distribution
            if (decision['foreground_pixels'] < 40 or int(eligible.sum()) < MIN_EDGE_PIXELS or
                    distribution['train_samples'] < 6 or distribution['holdout_samples'] < 3 or
                    distribution['distinct_tiles'] < 3 or distribution['maximum_span_px'] < MIN_SPATIAL_SPAN_PX):
                raise _Unavailable('insufficient_distributed_edge_and_holdout_support')
            if output is None:
                output = _prepare_directory(out_dir)
            target = output / ('stereo-supported-eye%d-%s.png' % (eye_index, uuid.uuid4().hex))
            generated = _write_edge(target, filtered)
            derived[position]['visible_boundary_path'] = generated['path']
            derived[position]['visible_boundary_sha256'] = generated['sha256']
            decision['generated'] = generated
            decision['status'] = 'filtered_conditional'
        except (_Unavailable, OSError, TypeError, ValueError, cv2.error) as exc:
            decision['reason'] = str(exc) or 'eye_filter_unavailable'
    count = sum(decision['status'] == 'filtered_conditional' for decision in audit['eyes'])
    audit['status'] = 'filtered' if count == 2 else 'partially_filtered' if count else 'unchanged'
    audit['filtered_eye_count'] = count
    return derived, audit
