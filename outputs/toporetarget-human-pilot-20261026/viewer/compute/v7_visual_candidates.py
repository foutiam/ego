"""Bounded same-exposure, fixed-shape stereo visual proposals.

``generate(model, row, eyes, *, cloud=None, max_candidates=9)`` returns
``(candidates, audit)``.  ``model`` is the existing generic CupModel.  ``row``
contains ``time_s``, ``camera`` (camera-0-from-reference rotation/translation),
optional ``source_paths``, and optional same-frame numerical initialization as
``center_reference_m`` / ``axis_reference``, either at top level or in
``geometry_initialization``.  An initialization is an estimate, not a pose
measurement or a fitting constraint.  ``eyes`` is a list of the two source
observation dictionaries, each with eye, valid, device_ns, source_image and
mask_path.  An appearance-only upstream invalidity is retained as provisional,
not a rejection; missing/invalid target masks still remain unknown.  Only the
provided mask_path is used; video-memory candidates are never substituted.
Optional mask paths are occluder_path, marker_exclusion_path,
unknown_cut_boundary_path, unknown_mask_path, support_exclusion_path,
visible_boundary_path and known_background_path.  A supplied auxiliary path
must be readable on the same pixel grid.  Declared background is diagnostic
only and never gates a proposal.  An eye-specific ``camera`` may supply
that eye's camera-from-reference pose; a copy of row.camera denotes camera 0.

``extract_features(model, row, eyes)`` returns reusable array-backed features
and a separate JSON-compatible audit.  ``evaluate(model, point, features)``
independently reports image-space diagnostics for any finite (center, axis).
``generate_from_features`` reuses these features without loading the source
images again; re-extract if the declared mask changes.  Samples are capped;
complete raw masks are retained.  Reserved
tiles are from the same exposure, hence correlated; an external numerical
initializer may itself have used them.  ``accepted`` is a conditional stereo
image-geometry screen, not identity, motion, or ground truth; ``cost`` is a
finite lower-is-better pixel-equivalent score.  Without a visible-boundary mask,
unclassified raw edges remain tentative, not a declared full silhouette.

Optional ``cloud`` is a mapping containing ``points_reference_m``,
``coordinate_system='recording_reference'``, ``inferred_correspondence=True``,
``device_ns``, ``source_paths``, ``source_image_sha256`` and
``source_mask_sha256`` (the latter four are left/right pairs).  Hashes and
current-mask reprojections are checked; reconstruction is still not verified
truth.  Other clouds are ignored with a reason.  No material, motion, or object
pose is assumed.
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
from pathlib import Path
import hashlib
import math
import os
import time

import cv2
import numpy as np
from scipy.optimize import least_squares


PROJECT = Path(__file__).resolve().parents[4]
VERSION = 'same-exposure-raw-stereo-fixed-shape-v1'
MAX_CANDIDATES = 9
MAX_SEEDS = 3
MAX_NFEV = 24
MAX_OPTIMIZATION_SECONDS = 8.0
MAX_IMAGE_PIXELS = 12_000_000
MAX_CLOUD_POINTS = 2048
TILE_SIZE_PX = 12
_SAMPLE_CAPS = {'foreground': 128, 'visible_boundary': 96,
                'tentative_boundary': 48, 'known_background': 64}


class _BudgetExceeded(Exception):
    pass


def _path(value):
    p = Path(value)
    return p if p.is_absolute() else _data_root.join(PROJECT, p)


def _same_path(a, b):
    return os.path.normcase(os.path.normpath(str(_path(a).resolve()))) == os.path.normcase(
        os.path.normpath(str(_path(b).resolve())))


def _target_mask_bound(feature):
    try:
        diagnostics = feature['diagnostics']
        used = feature['used_mask']
        return bool(used and diagnostics.get('mask_key') == 'mask_path' and
                    diagnostics.get('used_mask') and diagnostics.get('mask_path') and
                    _same_path(used, diagnostics['used_mask']) and
                    _same_path(used, diagnostics['mask_path']) and
                    _same_path(used, feature['mask_path']))
    except (KeyError, OSError, TypeError, ValueError):
        return False


def _sha256(path):
    digest = hashlib.sha256()
    with _path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _vector(value):
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if array.shape != (3,) or not np.isfinite(array).all():
        return None
    return array


def _unit(value):
    value = _vector(value)
    if value is None:
        return None
    scale = float(np.max(np.abs(value)))
    if scale < 1e-10:
        return None
    scaled = value / scale
    return scaled / float(np.linalg.norm(scaled))


def _rotation(value):
    try:
        matrix = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-3)
            or abs(float(np.linalg.det(matrix)) - 1.0) > 1e-3):
        return None
    return matrix


def _timestamp(value):
    if isinstance(value, (bool, np.bool_)) or value is None:
        return None
    try:
        result = int(value)
        if result < 0 or result > 2**63 - 1 or (isinstance(value, (float, np.floating)) and
                          (not np.isfinite(value) or value != result)):
            return None
        return result
    except (ValueError, TypeError, OverflowError):
        return None


def _calibration(model):
    try:
        dimensions = np.asarray([model.height, model.rt, model.rb], float)
        cameras = list(model.cams)
        rotation = _rotation(model.r10)
        translation = _vector(model.t10)
        if (dimensions.shape != (3,) or not np.isfinite(dimensions).all()
                or np.any(dimensions <= 0) or len(cameras) != 2
                or rotation is None or translation is None
                or np.linalg.norm(translation) < 1e-8
                or any(not callable(getattr(model, name, None)) for name in
                       ('points', 'camera_points', 'polygon', 'projection_possible'))):
            return None, 'invalid_fixed_model_or_stereo_geometry'
        intrinsics = []
        for camera in cameras:
            k = np.asarray(camera.K, float).reshape(3, 3)
            d = np.asarray(camera.D, float).reshape(-1)
            if (len(d) != 4 or not np.isfinite(k).all() or not np.isfinite(d).all()
                    or k[0, 0] <= 0 or k[1, 1] <= 0):
                return None, 'invalid_fisheye_intrinsics'
            intrinsics.append((k, d))
        size_m = max(float(dimensions[0]), 2. * float(dimensions[1]), 2. * float(dimensions[2]))
        if not math.isfinite(size_m):
            return None, 'invalid_fixed_model_or_stereo_geometry'
        digest = hashlib.sha256()
        for value in (dimensions, rotation, translation, *[x for pair in intrinsics for x in pair]):
            digest.update(np.asarray(value, dtype='<f8').tobytes())
        return {'r10': rotation, 't10': translation, 'intrinsics': intrinsics,
                'fingerprint': digest.hexdigest(), 'size_m': size_m}, None
    except (AttributeError, TypeError, ValueError):
        return None, 'invalid_fixed_model_or_stereo_geometry'


def _camera(camera):
    if not isinstance(camera, dict) or not camera.get('valid', False):
        return None
    r = _rotation(camera.get('R_cam_from_reference'))
    t = _vector(camera.get('t_cam_from_reference_m'))
    return None if r is None or t is None else (r, t)


def _eye_camera(base, observation, eye, calibration):
    own = observation.get('camera')
    if own is None:
        return base
    pose = _camera(own)
    if pose is None:
        return None
    if eye == 0 or (np.allclose(pose[0], base[0], atol=1e-8) and
                    np.allclose(pose[1], base[1], atol=1e-8)):
        return pose
    r10, t10 = calibration['r10'], calibration['t10']
    return r10.T @ pose[0], r10.T @ (pose[1] - t10)


def _holdout(x, y, tile_size=TILE_SIZE_PX, phase=0):
    return ((x // tile_size + 2 * (y // tile_size) + phase) % 4) == 0


def _tile_scheme(foreground, visible, tentative):
    def coordinates(mask):
        y, x = np.nonzero(mask)
        if len(x) > 4096:
            chosen = np.linspace(0, len(x) - 1, 4096, dtype=np.int64)
            x, y = x[chosen], y[chosen]
        return x, y
    fx, fy = coordinates(foreground)
    bx, by = coordinates(visible if np.any(visible) else tentative)
    best = (-1., TILE_SIZE_PX, 0)
    for size in (TILE_SIZE_PX, 6, 3):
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
            return max(viable)[1:]
    return best[1:]


def _sample(mask, cap, tile_size, phase):
    y, x = np.nonzero(mask)
    held = _holdout(x, y, tile_size, phase)
    out = {}
    counts = {}
    for name, selected, limit in (('train', ~held, cap - cap // 4),
                                  ('holdout', held, cap // 4)):
        idx = np.flatnonzero(selected)
        counts[name] = int(len(idx))
        if len(idx) > limit:
            idx = idx[np.linspace(0, len(idx) - 1, limit, dtype=np.int64)]
        out[name] = np.column_stack((x[idx], y[idx])).astype(float)
    return out, counts


def _read_mask(path, shape):
    raw = cv2.imread(str(_path(path)), cv2.IMREAD_GRAYSCALE)
    if raw is None or raw.ndim != 2 or raw.shape != shape:
        return None
    return raw > 0


def _dilate(mask, width):
    return cv2.dilate(mask.astype(np.uint8), np.ones((width, width), np.uint8)) > 0


def _feature(model, row, observation, eye, calibration, base):
    validity = observation.get('valid')
    identity_reason = observation.get('identity_reason')
    if not isinstance(identity_reason, str):
        identity_reason = None
    upstream_reason = identity_reason if identity_reason is not None else observation.get('validity_reason')
    if not isinstance(upstream_reason, str):
        upstream_reason = None
    upstream_valid = bool(validity) if isinstance(validity, (bool, np.bool_)) else None
    appearance_only = (upstream_valid is False and upstream_reason ==
                       'current_mask_appearance_changed_from_initialized_target')
    decision = {'eye': eye, 'status': 'unknown', 'used_mask': None,
                'upstream_valid': upstream_valid, 'upstream_identity_reason': identity_reason,
                'upstream_validity_reason': upstream_reason,
                'appearance_only_provisional': appearance_only}
    if upstream_valid is not True and not appearance_only:
        decision['reason'] = 'invalid_or_unavailable_source_observation'
        return None, decision
    camera = _eye_camera(base, observation, eye, calibration)
    if camera is None:
        decision['reason'] = 'invalid_eye_camera_geometry'
        return None, decision
    stamp = _timestamp(observation.get('device_ns'))
    if stamp is None:
        decision['reason'] = 'missing_or_invalid_eye_device_time'
        return None, decision
    coordinate_space = observation.get('coordinate_space')
    if coordinate_space is not None and coordinate_space != 'source_image_pixels':
        decision['reason'] = 'unsupported_observation_coordinate_space'
        return None, decision
    paths = row.get('source_paths')
    if paths is not None and (not isinstance(paths, (list, tuple)) or len(paths) < 2 or not paths[eye]):
        decision['reason'] = 'incomplete_exposure_source_paths'
        return None, decision
    expected = paths[eye] if paths is not None else None
    image_path = observation.get('source_image') or expected
    if not image_path:
        decision['reason'] = 'missing_source_image_path'
        return None, decision
    try:
        if expected and not _same_path(image_path, expected):
            decision['reason'] = 'source_image_does_not_match_exposure'
            return None, decision
        stem = _path(image_path).stem
        if stem.isdigit() and int(stem) != stamp:
            decision['reason'] = 'source_filename_device_time_mismatch'
            return None, decision
    except (OSError, TypeError, ValueError):
        decision['reason'] = 'invalid_source_image_path'
        return None, decision
    mask_path = observation.get('mask_path')
    if not mask_path:
        decision['reason'] = 'missing_target_mask_path'
        return None, decision
    try:
        source_hash = observation.get('source_sha256')
        if source_hash and _sha256(image_path).lower() != str(source_hash).lower():
            decision['reason'] = 'source_image_hash_mismatch'
            return None, decision
        image = cv2.imread(str(_path(image_path)), cv2.IMREAD_COLOR)
        if image is None or image.ndim < 2 or image.shape[0] * image.shape[1] > MAX_IMAGE_PIXELS:
            decision['reason'] = 'source_image_unavailable_or_exceeds_size_cap'
            return None, decision
        shape = image.shape[:2]
        camera_model = model.cams[eye]
        width, height = int(getattr(camera_model, 'width', 0)), int(getattr(camera_model, 'height', 0))
        if (width and width != shape[1]) or (height and height != shape[0]):
            decision['reason'] = 'image_grid_does_not_match_fisheye_calibration'
            return None, decision
        raw = _read_mask(mask_path, shape)
        if raw is None:
            decision['reason'] = 'target_mask_missing_or_pixel_grid_mismatch'
            return None, decision
        mask_hash = observation.get('mask_sha256')
        if mask_hash and _sha256(mask_path).lower() != str(mask_hash).lower():
            decision['reason'] = 'target_mask_hash_mismatch'
            return None, decision
        aux = {}
        for key in ('occluder_path', 'marker_exclusion_path', 'unknown_cut_boundary_path',
                    'unknown_mask_path', 'support_exclusion_path', 'visible_boundary_path',
                    'known_background_path'):
            path = observation.get(key)
            if path:
                aux[key] = _read_mask(path, shape)
                if aux[key] is None:
                    decision['reason'] = 'auxiliary_mask_missing_or_pixel_grid_mismatch:' + key
                    return None, decision
            else:
                aux[key] = None
    except (OSError, TypeError, ValueError, cv2.error):
        decision['reason'] = 'source_or_mask_unreadable'
        return None, decision

    excluded = np.zeros(shape, bool)
    for key in ('occluder_path', 'marker_exclusion_path', 'support_exclusion_path'):
        if aux[key] is not None:
            excluded |= _dilate(aux[key], 3)
    for key in ('unknown_cut_boundary_path', 'unknown_mask_path'):
        if aux[key] is not None:
            excluded |= _dilate(aux[key], 5)
    background = (np.zeros(shape, bool) if aux['known_background_path'] is None
                  else aux['known_background_path'].copy())
    background_raw_overlap = int(np.count_nonzero(background & raw))
    background &= ~raw & ~excluded
    foreground = raw & ~excluded
    # A raw-mask pixel is a possible foreground observation, not known identity.
    unknown = ~background
    near_excluded = _dilate(excluded, 5)
    raw_edge = raw & ~(cv2.erode(raw.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    edge_allowed = ~near_excluded
    edge_allowed[[0, -1], :] = False
    edge_allowed[:, [0, -1]] = False
    if aux['visible_boundary_path'] is not None:
        visible = aux['visible_boundary_path'] & _dilate(raw, 3) & edge_allowed
        tentative = np.zeros(shape, bool)
        boundary_source = 'explicit_visible_boundary'
    else:
        visible = np.zeros(shape, bool)
        tentative = raw_edge & edge_allowed
        boundary_source = 'unclassified_raw_edge_conditional_geometry_only'
    local_background = background & _dilate(raw, 21)
    masks = {'foreground': foreground, 'visible_boundary': visible,
             'tentative_boundary': tentative, 'known_background': local_background}
    tile_size, tile_phase = _tile_scheme(foreground, visible, tentative)
    samples = {'train': {}, 'holdout': {}}
    sample_counts = {}
    for name, mask in masks.items():
        split, counts = _sample(mask, _SAMPLE_CAPS[name], tile_size, tile_phase)
        for part in ('train', 'holdout'):
            samples[part][name] = split[part]
        sample_counts[name] = counts
    count = int(foreground.sum())
    visible_count = int(visible.sum())
    decision.update(source_image=str(_path(image_path)), mask_path=str(_path(mask_path)),
                    used_mask=str(mask_path), mask_key='mask_path', device_ns=stamp, raw_pixels=int(raw.sum()),
                    possible_foreground_pixels=count, visible_boundary_pixels=visible_count,
                    explicit_unknown_pixels=int(excluded.sum()), boundary_source=boundary_source,
                    source_hash_verified=bool(source_hash), mask_hash_verified=bool(mask_hash),
                    source_path_matches_row=bool(expected),
                    filename_matches_device_time=stem.isdigit(),
                    mask_source_binding='observer_declared_same_source_pixel_grid',
                    declared_background_raw_overlap_pixels=background_raw_overlap,
                    declared_background_use='diagnostic_only',
                    holdout_tiles={'size_px': tile_size, 'phase': tile_phase,
                                   'selection': 'same_frame_support_balancing'},
                    unaccounted_pixels='unknown', target_identity='unverified')
    if count < 40 or len(samples['train']['foreground']) < 12:
        decision['reason'] = 'insufficient_unoccluded_mask_support'
        return None, decision
    decision['status'] = 'provisional_raw_mask' if appearance_only else 'usable_raw_mask'
    feature = {'eye': eye, 'R': camera[0], 't': camera[1], 'device_ns': stamp,
               'source_image': str(_path(image_path)), 'mask_path': str(_path(mask_path)),
               'used_mask': str(mask_path),
               'raw_mask': raw, 'possible_foreground': foreground, 'unknown_mask': unknown,
               'explicit_unknown_mask': excluded, 'visible_boundary_mask': visible,
               'known_background_mask': background, 'samples': samples,
               'sample_counts': sample_counts, 'boundary_source': boundary_source,
               'raw_pixels': int(raw.sum()), 'possible_foreground_pixels': count,
               'visible_boundary_pixels': visible_count, 'image_shape': shape,
               'holdout_tile_size_px': tile_size, 'holdout_tile_phase': tile_phase,
               'model_fingerprint': calibration['fingerprint'],
               'row_camera_R': base[0].copy(), 'row_camera_t': base[1].copy(),
               'exposure_time_s': float(row.get('time_s', row.get('exposure_time_s'))),
               'diagnostics': dict(decision)}
    return feature, decision


def _rays(pixels, eye, calibration):
    points = np.asarray(pixels, float).reshape(-1, 1, 2)
    k, d = calibration['intrinsics'][eye]
    result = cv2.fisheye.undistortPoints(points, k, d).reshape(-1, 2)
    if not np.isfinite(result).all() or np.max(np.abs(result), initial=0) > 1000:
        raise ValueError('fisheye_inverse_out_of_range')
    return result


def _eye_pose(feature, calibration):
    r, t = feature['R'], feature['t']
    if feature['eye'] == 1:
        r, t = calibration['r10'] @ r, calibration['r10'] @ t + calibration['t10']
    return r, t


def _mono_seed(feature, calibration):
    pixels = feature['samples']['train']['foreground']
    normalized = _rays(pixels, feature['eye'], calibration)
    center = np.mean(normalized, axis=0)
    span = float(np.max(np.ptp(normalized, axis=0)))
    depth = float(np.clip(calibration['size_m'] / max(span, 1e-3), .08, 3.0))
    r, t = _eye_pose(feature, calibration)
    reference = r.T @ (np.r_[center, 1.] * depth - t)
    centered = normalized - center
    covariance = centered.T @ centered
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    direction = eigenvectors[:, int(np.argmax(eigenvalues))]
    axis = _unit(r.T @ np.r_[direction, 0.])
    return reference, axis, {'depth_m': depth, 'normalized_span': span,
                              'source': 'same_eye_training_mask_size_estimate'}


def _stereo_seed(features, calibration):
    rays, origins = [], []
    for feature in features:
        pixels = feature['samples']['train']['foreground']
        uv = np.mean(pixels, axis=0, keepdims=True)
        normal = _rays(uv, feature['eye'], calibration)[0]
        r, t = _eye_pose(feature, calibration)
        ray = _unit(r.T @ np.r_[normal, 1.])
        if ray is None:
            return None, {'status': 'unknown', 'reason': 'invalid_centroid_ray'}
        rays.append(ray)
        origins.append(-r.T @ t)
    matrix = np.column_stack((rays[0], -rays[1]))
    singular = np.linalg.svd(matrix, compute_uv=False)
    if singular[-1] < 1e-5:
        return None, {'status': 'unknown', 'reason': 'nearly_parallel_centroid_rays'}
    distance = np.linalg.lstsq(matrix, origins[1] - origins[0], rcond=None)[0]
    p0, p1 = origins[0] + distance[0] * rays[0], origins[1] + distance[1] * rays[1]
    if not np.isfinite(distance).all() or np.any(distance <= 0) or np.any(distance > 5.0):
        return None, {'status': 'unknown', 'reason': 'centroid_ray_depth_out_of_bounds'}
    return (p0 + p1) / 2, {'status': 'estimated_not_measured',
                            'ray_gap_m': float(np.linalg.norm(p0 - p1)),
                            'ray_distances_m': distance.tolist(),
                            'source': 'same_exposure_training_mask_centroids'}


def _cloud_seed(cloud, features, calibration):
    if cloud is None:
        return None, {'status': 'not_supplied'}
    if not isinstance(cloud, dict):
        return None, {'status': 'ignored', 'reason': 'cloud_requires_source_bound_mapping'}
    try:
        if cloud.get('coordinate_system') != 'recording_reference' or cloud.get('inferred_correspondence') is not True:
            raise ValueError('cloud_coordinate_or_correspondence_not_declared')
        times = cloud['device_ns']
        images = cloud['source_paths']
        image_hashes = cloud['source_image_sha256']
        mask_hashes = cloud['source_mask_sha256']
        if not all(len(x) == 2 for x in (times, images, image_hashes, mask_hashes)):
            raise ValueError('cloud_source_metadata_incomplete')
        for i, feature in enumerate(features):
            if (_timestamp(times[i]) != feature['device_ns'] or
                    not _same_path(images[i], feature['source_image']) or
                    _sha256(feature['source_image']).lower() != str(image_hashes[i]).lower() or
                    _sha256(feature['mask_path']).lower() != str(mask_hashes[i]).lower()):
                raise ValueError('cloud_source_binding_mismatch')
        points = np.asarray(cloud['points_reference_m'], float)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 12:
            raise ValueError('cloud_has_insufficient_points')
        if len(points) > MAX_CLOUD_POINTS:
            points = points[np.linspace(0, len(points) - 1, MAX_CLOUD_POINTS, dtype=np.int64)]
        points = points[np.isfinite(points).all(axis=1)]
        keep = np.ones(len(points), bool)
        for feature in features:
            r, t = _eye_pose(feature, calibration)
            xyz = points @ r.T + t
            keep &= xyz[:, 2] > 1e-5
            safe = xyz.copy()
            safe[~keep] = (0., 0., 1.)
            k, d = calibration['intrinsics'][feature['eye']]
            uv = cv2.fisheye.projectPoints(safe.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), k, d)[0].reshape(-1, 2)
            finite = np.isfinite(uv).all(axis=1)
            uv[~finite] = -1
            xy = np.rint(uv).astype(np.int64)
            h, w = feature['image_shape']
            valid = finite & (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
            x, y = np.clip(xy[:, 0], 0, w - 1), np.clip(xy[:, 1], 0, h - 1)
            keep &= valid & feature['possible_foreground'][y, x] & ~_holdout(
                x, y, feature['holdout_tile_size_px'], feature['holdout_tile_phase'])
        points = points[keep]
        if len(points) < 12:
            raise ValueError('cloud_lacks_both_eye_training_mask_support')
        return np.median(points, axis=0), {'status': 'source_hash_bound_estimate_not_measurement',
                                          'supported_points': int(len(points)),
                                          'reconstruction_independently_verified': False}
    except (KeyError, OSError, TypeError, ValueError, cv2.error) as exc:
        return None, {'status': 'ignored', 'reason': str(exc) or 'invalid_cloud'}


def _initializations(row, features, calibration, cloud):
    result = {'geometry': {'status': 'not_supplied'}, 'stereo': {}, 'cloud': {},
              'mono': {}, 'seeds': []}
    entry = row.get('geometry_initialization')
    entry = entry if isinstance(entry, dict) else row
    supplied_center = entry.get('center_reference_m')
    supplied_axis = entry.get('axis_reference')
    center, axis = _vector(supplied_center), _unit(supplied_axis)
    if supplied_center is not None or supplied_axis is not None:
        result['geometry'] = {'status': 'same_frame_estimated_not_measurement',
                              'center_usable': center is not None,
                              'axis_usable': axis is not None,
                              'holdout_disjointness': 'unknown_for_external_initializer'}
    monos = []
    for feature in features:
        try:
            mono_center, mono_axis, report = _mono_seed(feature, calibration)
            monos.append((mono_center, mono_axis))
            result['mono'][str(feature['eye'])] = report
        except (ValueError, np.linalg.LinAlgError, cv2.error) as exc:
            monos.append((None, None))
            result['mono'][str(feature['eye'])] = {'status': 'unknown', 'reason': str(exc)}
    try:
        stereo, result['stereo'] = _stereo_seed(features, calibration)
    except (ValueError, np.linalg.LinAlgError, cv2.error) as exc:
        stereo, result['stereo'] = None, {'status': 'unknown', 'reason': str(exc)}
    dense, result['cloud'] = _cloud_seed(cloud, features, calibration)
    base_axis = axis if axis is not None else monos[0][1]
    axis_source = 'same_frame_scene_geometry_estimated_not_measurement' if axis is not None else 'left_training_mask_major_direction'
    if base_axis is None:
        base_axis = features[0]['R'].T @ np.array([0., 1., 0.])
        axis_source = 'camera_coordinate_numerical_fallback'
    base_axis = _unit(base_axis)
    forward = features[0]['R'].T @ np.array([0., 0., 1.])
    alternative = _unit(forward - base_axis * float(forward @ base_axis))
    if alternative is None:
        candidate = features[0]['R'].T @ np.array([1., 0., 0.])
        alternative = _unit(candidate - base_axis * float(candidate @ base_axis))
    center0 = stereo if stereo is not None else (center if center is not None else monos[0][0])
    label0 = ('stereo_mask_centroid_estimate' if stereo is not None else
              'same_frame_geometry_estimate_not_measurement' if center is not None else
              'left_mask_size_estimate')
    center1 = center if center is not None and stereo is not None else (
        stereo if stereo is not None else monos[1][0] if monos[1][0] is not None else monos[0][0])
    label1 = ('same_frame_geometry_estimate_not_measurement' if center is not None and stereo is not None else
              'stereo_mask_centroid_estimate' if stereo is not None else
              'right_mask_size_estimate' if monos[1][0] is not None else 'left_mask_size_estimate')
    center2 = dense if dense is not None else monos[0][0]
    label2 = 'source_bound_dense_stereo_estimate' if dense is not None else 'left_mask_size_estimate'
    seeds = []
    for index, (c, a, label) in enumerate(((center0, base_axis, label0),
                                           (center1, -base_axis, label1),
                                           (center2, alternative, label2))):
        c, a = _vector(c), _unit(a)
        if c is None or a is None:
            result['seeds'].append({'seed': index, 'status': 'unavailable', 'reason': 'nonfinite_initialization'})
            continue
        seed_axis_source = (axis_source if index == 0 else
                            'reversed_' + axis_source if index == 1 else
                            'orthogonal_camera_direction_numerical_alternative')
        seeds.append({'center': c, 'axis': a, 'source': label, 'axis_source': seed_axis_source,
                      'seed_index': index})
        result['seeds'].append({'seed': index, 'status': 'numerical_estimate_not_measurement',
                                'source': label, 'center_reference_m': c.tolist(),
                                'axis_reference': a.tolist(), 'axis_source': seed_axis_source})
    return seeds, result


def _polygon(model, center, axis, feature):
    if not model.projection_possible(center, axis, feature):
        return None
    polygon = np.asarray(model.polygon(center, axis, feature), float)
    if (polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3 or
            not np.isfinite(polygon).all() or np.max(np.abs(polygon)) > 1e7 or
            abs(cv2.contourArea(polygon.astype(np.float32))) < 1e-5):
        return None
    return polygon


def _signed_distance(points, polygon):
    if not len(points):
        return np.empty(0, float)
    edge = np.roll(polygon, -1, axis=0) - polygon
    delta = points[:, None, :] - polygon[None, :, :]
    along = np.clip(np.sum(delta * edge, axis=2) /
                    np.maximum(np.sum(edge * edge, axis=1), 1e-12), 0., 1.)
    distance = np.sqrt(np.min(np.sum((delta - along[:, :, None] * edge) ** 2, axis=2), axis=1))
    cross = edge[None, :, 0] * delta[:, :, 1] - edge[None, :, 1] * delta[:, :, 0]
    inside = np.all(cross >= -1e-6, axis=1) | np.all(cross <= 1e-6, axis=1)
    return np.where(inside, -distance, distance)


def _residual_for_feature(model, center, axis, feature):
    if feature.get('support_separation') is not None and feature.get('rim_pixels') is not None:
        from visual_pose_multistart import semantic_image_residual
        return semantic_image_residual(model, center, axis, feature)
    samples = feature['samples']['train']
    names = ('foreground', 'visible_boundary', 'tentative_boundary')
    count = sum(len(samples[name]) for name in names)
    try:
        poly = _polygon(model, center, axis, feature)
    except (ValueError, TypeError, cv2.error, FloatingPointError):
        poly = None
    if poly is None:
        try:
            minimum_depth = float(np.min(model.camera_points(center, axis, feature)[:, 2]))
        except (ValueError, TypeError, cv2.error, FloatingPointError):
            minimum_depth = -1.
        if not np.isfinite(minimum_depth):
            minimum_depth = -1.
        return np.full(count, 30. + 100. * max(0., .01 - minimum_depth))
    fg = np.maximum(_signed_distance(samples['foreground'], poly), 0.) / 6.
    vis = np.abs(_signed_distance(samples['visible_boundary'], poly)) / 4.
    tentative = np.abs(_signed_distance(samples['tentative_boundary'], poly)) / 16.
    return np.r_[fg, vis, tentative]


def _summary(model, center, axis, feature, part):
    poly = _polygon(model, center, axis, feature)
    if poly is None:
        return {'status': 'projection_unavailable'}
    samples = feature['samples'][part]
    fg = np.maximum(_signed_distance(samples['foreground'], poly), 0.)
    edge = np.abs(_signed_distance(samples['visible_boundary'], poly))
    tentative = np.abs(_signed_distance(samples['tentative_boundary'], poly))
    bg = np.maximum(-_signed_distance(samples['known_background'], poly), 0.)
    if not all(np.isfinite(values).all() for values in (fg, edge, tentative, bg)):
        raise ValueError('nonfinite_reprojection_residual')
    def median(values):
        return float(np.median(values)) if len(values) else None
    def fraction(values, limit):
        return float(np.mean(values <= limit)) if len(values) else None
    result = {'status': 'evaluated', 'foreground_samples': int(len(fg)),
              'foreground_outside_median_px': median(fg),
              'foreground_within_4px_fraction': fraction(fg, 4.),
              'visible_boundary_samples': int(len(edge)),
              'visible_boundary_median_px': median(edge),
              'visible_boundary_p80_px': float(np.percentile(edge, 80)) if len(edge) else None,
              'visible_boundary_within_8px_fraction': fraction(edge, 8.),
              'tentative_boundary_samples': int(len(tentative)),
              'tentative_boundary_median_px': median(tentative),
              'tentative_boundary_p80_px': float(np.percentile(tentative, 80)) if len(tentative) else None,
              'tentative_boundary_within_8px_fraction': fraction(tentative, 8.),
              'known_background_samples': int(len(bg)),
              'known_background_intrusion_over_4px_fraction':
                  float(np.mean(bg > 4.)) if len(bg) else None}
    contour = edge if len(edge) else tentative
    result['contour_type'] = ('observed_visible_boundary' if len(edge) else
                              'unclassified_raw_boundary' if len(tentative) else 'unknown')
    result['contour_median_px'] = median(contour)
    if len(contour) and len(fg):
        result['cost_px_equivalent'] = float(np.median(contour) + 10. * np.mean(fg > 4.))
    else:
        result['cost_px_equivalent'] = None
    return result


def evaluate(model, point, features):
    """Score only source-frame image geometry; never assert identity or pose truth."""
    views = {}
    report = {'status': 'unknown', 'self_observation': views, 'views': views,
              'paired_eye_residual': {},
              'paired_eye_consistency': {'state': 'unknown', 'consistent': None},
              'preaccept': False, 'accepted': False, 'cost': 1_000_000.0,
              'rejection_reason': None, 'rejection_causes': [],
              'holdout_kind': 'reserved_spatial_tiles_same_exposure_correlated',
              'identity_status': 'unverified_raw_mask_may_include_support',
              'unmatched_raw_pixels': 'unknown_not_background'}
    try:
        if not isinstance(point, (tuple, list)) or len(point) != 2:
            raise ValueError('invalid_point')
        center, axis = _vector(point[0]), _unit(point[1])
        if center is None or axis is None:
            raise ValueError('nonfinite_center_or_unknown_axis')
        by_eye = {int(f['eye']): f for f in features}
        if set(by_eye) != {0, 1} or len(features) != 2:
            raise ValueError('both_source_eyes_required')
        calibration, reason = _calibration(model)
        if reason or any(f.get('model_fingerprint') != calibration['fingerprint']
                         for f in by_eye.values()):
            raise ValueError('feature_model_calibration_or_shape_mismatch')
        if not all(_target_mask_bound(feature) for feature in by_eye.values()):
            raise ValueError('feature_target_mask_not_bound')
        left, right = by_eye[0], by_eye[1]
        stamps = [_timestamp(left.get('device_ns')), _timestamp(right.get('device_ns'))]
        if any(stamp is None for stamp in stamps) or abs(stamps[0] - stamps[1]) > 5_000_000:
            raise ValueError('feature_stereo_time_mismatch')
        if (left['exposure_time_s'] != right['exposure_time_s'] or
                not np.allclose(left['row_camera_R'], right['row_camera_R'], atol=1e-8) or
                not np.allclose(left['row_camera_t'], right['row_camera_t'], atol=1e-8) or
                _same_path(left['source_image'], right['source_image'])):
            raise ValueError('feature_stereo_source_or_camera_mismatch')
    except (OSError, TypeError, KeyError, ValueError) as exc:
        report['rejection_causes'].append(str(exc) or 'invalid_evaluation_input')
        report['rejection_reason'] = '; '.join(report['rejection_causes'])
        return report
    unknown, inconsistent = [], []
    for eye, name in ((0, 'left'), (1, 'right')):
        feature = by_eye[eye]
        try:
            train = _summary(model, center, axis, feature, 'train')
            holdout = _summary(model, center, axis, feature, 'holdout')
        except (ValueError, TypeError, KeyError, cv2.error, FloatingPointError):
            train, holdout = {'status': 'projection_unavailable'}, {'status': 'projection_unavailable'}
        visible_supported = (train.get('visible_boundary_samples', 0) >= 6 and
                             holdout.get('visible_boundary_samples', 0) >= 3)
        tentative_supported = (train.get('tentative_boundary_samples', 0) >= 6 and
                               holdout.get('tentative_boundary_samples', 0) >= 3)
        contour = 'visible_boundary' if visible_supported else 'tentative_boundary' if tentative_supported else None
        support = {'raw_pixels': feature['raw_pixels'],
                   'possible_foreground_pixels': feature['possible_foreground_pixels'],
                   'visible_boundary_pixels': feature['visible_boundary_pixels'],
                   'boundary_source': feature['boundary_source'],
                   'used_mask': feature['diagnostics']['used_mask'],
                   'upstream_valid': feature['diagnostics']['upstream_valid'],
                   'upstream_identity_reason': feature['diagnostics']['upstream_identity_reason'],
                   'upstream_validity_reason': feature['diagnostics']['upstream_validity_reason'],
                   'appearance_only_provisional': feature['diagnostics']['appearance_only_provisional'],
                   'sample_counts_before_caps': feature['sample_counts'],
                   'strength': ('spatially_supported_visible_boundary' if visible_supported else
                                'conditional_unclassified_raw_boundary' if tentative_supported else
                                'weak_or_unknown')}
        report['self_observation'][name] = {'train': train, 'holdout': holdout, 'support': support}
        if train.get('status') != 'evaluated' or holdout.get('status') != 'evaluated':
            inconsistent.append(name + '_projection_unavailable')
            continue
        if (train['foreground_samples'] < 12 or holdout['foreground_samples'] < 6 or contour is None):
            unknown.append(name + '_insufficient_reserved_contour_support')
            continue
        for part, values in (('train', train), ('holdout', holdout)):
            if (values[contour + '_median_px'] > 8. or
                    values[contour + '_within_8px_fraction'] < .7 or
                    values['foreground_within_4px_fraction'] < .5):
                inconsistent.append(name + '_' + part + '_raw_mask_geometry_conflict')
            # Declared background is reported, but never gates this raw-mask producer.
    per_eye = report['self_observation']
    report['paired_eye_residual'] = {
        name: {'holdout_visible_boundary_median_px':
                   per_eye[name]['holdout'].get('visible_boundary_median_px'),
               'holdout_contour_type': per_eye[name]['holdout'].get('contour_type'),
               'holdout_contour_median_px': per_eye[name]['holdout'].get('contour_median_px'),
               'holdout_foreground_within_4px_fraction':
                   per_eye[name]['holdout'].get('foreground_within_4px_fraction'),
               'holdout_cost_px_equivalent': per_eye[name]['holdout'].get('cost_px_equivalent')}
        for name in ('left', 'right')}
    causes = unknown + inconsistent
    state = 'inconsistent' if inconsistent else 'unknown' if unknown else 'geometrically_consistent'
    report['status'] = 'evaluated'
    report['paired_eye_consistency'] = {'state': state,
        'consistent': False if inconsistent else None if unknown else True,
        'causes': causes, 'conditional_on_unverified_mask_identity': True}
    report['preaccept'] = not causes
    report['accepted'] = report['preaccept']
    report['rejection_causes'] = causes
    report['rejection_reason'] = '; '.join(causes) if causes else None
    costs = [report['paired_eye_residual'][name]['holdout_cost_px_equivalent']
             for name in ('left', 'right')]
    report['cost'] = float(sum(min(float(cost), 1_000_000.)
                               if cost is not None and np.isfinite(cost) else 1_000_000.
                               for cost in costs) / 2.)
    return report


def _fit(model, seed, features, deadline, center_cap):
    center, axis = seed['center'], seed['axis']
    basis = _unit(np.cross(axis, np.eye(3)[int(np.argmin(np.abs(axis)))]))
    other = np.cross(axis, basis)
    bounds = np.array([center_cap] * 3 + [1.5, 1.5])
    def unpack(x):
        return center + x[:3], _unit(axis + x[3] * basis + x[4] * other)
    calls, best_x, best_cost = 0, np.zeros(5), float('inf')
    cached_x, cached_r = None, None
    def residual(x):
        nonlocal calls, best_x, best_cost, cached_x, cached_r
        if time.monotonic() >= deadline:
            raise _BudgetExceeded()
        if cached_x is not None and np.array_equal(x, cached_x):
            return cached_r
        calls += 1
        c, a = unpack(x)
        values = np.concatenate([_residual_for_feature(model, c, a, f) for f in features])
        if not np.isfinite(values).all():
            raise ValueError('nonfinite_fit_residual')
        cost = float(np.mean(2. * (np.sqrt(1. + values * values) - 1.)))
        if cost < best_cost:
            best_cost, best_x = cost, np.array(x, copy=True)
        cached_x, cached_r = np.array(x, copy=True), values
        return values
    def jacobian(x):
        base = residual(x)
        columns = []
        for index, step in enumerate((.0005, .0005, .0005, .003, .003)):
            dx = step if x[index] + step <= bounds[index] else -step
            shifted = np.array(x, copy=True)
            shifted[index] += dx
            columns.append((residual(shifted) - base) / dx)
        return np.column_stack(columns)
    try:
        fit = least_squares(residual, np.zeros(5), jac=jacobian, bounds=(-bounds, bounds),
                            loss='soft_l1', max_nfev=MAX_NFEV,
                            x_scale=[max(.02, center_cap / 4)] * 3 + [.4, .4],
                            ftol=1e-3, xtol=1e-3, gtol=1e-3)
        x = np.asarray(fit.x, float)
        returned_cost = float(np.mean(2. * (np.sqrt(1. + fit.fun * fit.fun) - 1.)))
        status = {'success': bool(fit.success), 'code': int(fit.status),
                  'message': str(fit.message), 'nfev': int(fit.nfev),
                  'residual_evaluations': calls, 'max_nfev': MAX_NFEV,
                  'training_robust_cost_mean': returned_cost if np.isfinite(returned_cost) else None,
                  'center_bound_m': center_cap, 'axis_tangent_bound': 1.5}
        return unpack(x), ('converged' if fit.success else 'bounded_nonconverged'), status
    except (_BudgetExceeded, ValueError, TypeError, np.linalg.LinAlgError, cv2.error, FloatingPointError) as exc:
        status = {'success': False, 'code': None, 'message': ('time_budget_exhausted' if
                  isinstance(exc, _BudgetExceeded) else str(exc)[:200]), 'nfev': None,
                  'residual_evaluations': calls, 'max_nfev': MAX_NFEV,
                  'training_robust_cost_mean': float(best_cost) if np.isfinite(best_cost) else None,
                  'center_bound_m': center_cap, 'axis_tangent_bound': 1.5}
        return unpack(best_x), 'finite_iterate_after_fit_interruption', status


def extract_features(model, row, eyes):
    """Return reusable raw-image features and an array-free observation audit."""
    started = time.monotonic()
    audit = {'status': 'unknown', 'reason': None, 'eye_diagnostics': {},
             'stereo_device_gap_ms': None, 'holdout_kind':
             'reserved_spatial_tiles_same_exposure_correlated',
             'material_separation': 'not_used', 'target_identity': 'unverified'}
    features = []
    def finish(reason=None):
        audit['reason'] = reason
        audit['wall_seconds'] = float(time.monotonic() - started)
        return features, audit
    if not isinstance(row, dict):
        return finish('invalid_exposure_row')
    exposure = row.get('time_s', row.get('exposure_time_s'))
    try:
        if exposure is None or not math.isfinite(float(exposure)):
            return finish('missing_or_invalid_exposure_time')
    except (ValueError, TypeError):
        return finish('missing_or_invalid_exposure_time')
    calibration, reason = _calibration(model)
    if reason:
        return finish(reason)
    base = _camera(row.get('camera'))
    if base is None:
        return finish('camera_reference_unavailable')
    if isinstance(eyes, dict):
        eyes = eyes['eyes'] if isinstance(eyes.get('eyes'), (list, tuple)) else list(eyes.values())
    if not isinstance(eyes, (list, tuple)):
        return finish('source_eye_pair_unavailable')
    by_eye = {}
    for observation in eyes:
        if not isinstance(observation, dict):
            continue
        eye = _timestamp(observation.get('eye'))
        if eye not in (0, 1) or eye in by_eye:
            return finish('invalid_or_duplicate_source_eye')
        by_eye[eye] = observation
    if set(by_eye) != {0, 1}:
        return finish('both_source_eyes_required')
    stamps = [_timestamp(by_eye[i].get('device_ns')) for i in (0, 1)]
    if any(x is None for x in stamps):
        return finish('missing_or_invalid_eye_device_time')
    gap = abs(stamps[0] - stamps[1])
    audit['stereo_device_gap_ms'] = gap / 1e6
    if gap > 5_000_000:
        audit['eye_diagnostics'] = {str(i): {'eye': i, 'status': 'unknown',
            'reason': 'stereo_device_gap_exceeds_5ms'} for i in (0, 1)}
        return finish('stereo_device_gap_exceeds_5ms')
    for eye in (0, 1):
        feature, decision = _feature(model, row, by_eye[eye], eye, calibration, base)
        audit['eye_diagnostics'][str(eye)] = decision
        if feature is not None:
            features.append(feature)
    if len(features) != 2:
        return finish('insufficient_source_bound_stereo_observations')
    if _same_path(features[0]['source_image'], features[1]['source_image']):
        for decision in audit['eye_diagnostics'].values():
            decision['status'] = 'unknown'
            decision['reason'] = 'same_source_image_for_both_eyes'
        return finish('same_source_image_for_both_eyes')
    audit['status'] = 'usable_stereo_raw_masks'
    return finish()


def _feature_binding(features, row, calibration):
    if not isinstance(row, dict) or not isinstance(features, (list, tuple)) or len(features) != 2:
        return 'both_source_eyes_required'
    base = _camera(row.get('camera'))
    try:
        exposure = float(row.get('time_s', row.get('exposure_time_s')))
        if base is None or not math.isfinite(exposure):
            return 'camera_or_exposure_unavailable'
        if [int(feature['eye']) for feature in features] != [0, 1]:
            return 'feature_eyes_not_in_left_right_order'
        stamps = []
        for eye, feature in enumerate(features):
            if not _target_mask_bound(feature):
                return 'feature_target_mask_not_bound'
            if (feature['model_fingerprint'] != calibration['fingerprint'] or
                    feature['exposure_time_s'] != exposure or
                    not np.allclose(feature['row_camera_R'], base[0], atol=1e-8) or
                    not np.allclose(feature['row_camera_t'], base[1], atol=1e-8)):
                return 'feature_exposure_model_or_camera_mismatch'
            paths = row.get('source_paths')
            if paths is not None and (not isinstance(paths, (list, tuple)) or len(paths) < 2 or
                    not paths[eye] or not _same_path(paths[eye], feature['source_image'])):
                return 'feature_source_image_mismatch'
            stamp = _timestamp(feature['device_ns'])
            if stamp is None:
                return 'feature_device_time_invalid'
            stamps.append(stamp)
        if abs(stamps[0] - stamps[1]) > 5_000_000:
            return 'stereo_device_gap_exceeds_5ms'
        if _same_path(features[0]['source_image'], features[1]['source_image']):
            return 'same_source_image_for_both_eyes'
    except (KeyError, OSError, TypeError, ValueError):
        return 'invalid_extracted_features'
    return None


def _generate_prepared(model, row, features, observation_audit, cloud, max_candidates):
    started = time.monotonic()
    audit = {'method': 'same_exposure_raw_stereo_fixed_shape_candidates_v1',
             'status': 'unknown', 'reason': None,
             'observation': observation_audit,
             'eye_diagnostics': observation_audit.get('eye_diagnostics', {}),
             'stereo_device_gap_ms': observation_audit.get('stereo_device_gap_ms'),
             'initializations': {}, 'fit_attempts': [], 'candidate_count': 0,
             'max_candidates': 0, 'max_seeds': MAX_SEEDS, 'max_nfev_per_fit': MAX_NFEV,
             'max_optimization_seconds': MAX_OPTIMIZATION_SECONDS,
             'sample_caps_per_eye': dict(_SAMPLE_CAPS), 'scale_optimized': False,
             'axisymmetric_yaw': 'unobservable_not_fitted',
             'material_separation': 'not_used', 'identity': 'unverified',
             'trajectory_or_temporal_data_used': False,
             'camera_time_binding': 'caller_supplied_same_exposure_geometry; no independent clock conversion',
             'holdout_kind': 'reserved_spatial_tiles_same_exposure_correlated',
             'holdout_limitations': 'tile phase is chosen from the same masks; external geometry or dense initialization may use held-out pixels',
             'acceptance_definition': 'conditional current-stereo image geometry only; no identity or temporal claim',
             'cost_definition': 'mean per-eye held-out observed or unclassified raw contour median plus 10 times foreground outlier fraction, px-equivalent; unknown=1000000',
             'reference_frame': 'recording_reference'}
    candidates = []
    def finish(reason=None):
        audit['candidate_count'] = len(candidates)
        audit['reason'] = reason
        audit['wall_seconds'] = float(time.monotonic() - started)
        return candidates, audit
    if isinstance(max_candidates, bool) or not isinstance(max_candidates, (int, np.integer)) or max_candidates < 0:
        return finish('invalid_max_candidates')
    limit = min(int(max_candidates), MAX_CANDIDATES)
    audit['max_candidates'] = limit
    if limit == 0:
        return finish('candidate_limit_is_zero')
    calibration, reason = _calibration(model)
    if reason:
        return finish(reason)
    if observation_audit.get('reason'):
        return finish(observation_audit['reason'])
    reason = _feature_binding(features, row, calibration)
    if reason:
        return finish(reason)
    seeds, audit['initializations'] = _initializations(row, features, calibration, cloud)
    if not seeds:
        return finish('no_finite_same_frame_initialization')
    deadline = time.monotonic() + MAX_OPTIMIZATION_SECONDS
    center_cap = max(.12, min(.4, 3. * calibration['size_m']))
    stopped = None
    for seed in seeds[:MAX_SEEDS]:
        for mode, selected in (('left', [features[0]]), ('right', [features[1]]),
                               ('both', features)):
            if len(candidates) >= limit:
                stopped = 'candidate_cap_reached'
                break
            if time.monotonic() >= deadline:
                audit['fit_attempts'].append({'status': 'not_started', 'reason': 'optimization_time_budget_exhausted',
                                              'seed': seed['seed_index'], 'fit_eye': mode})
                stopped = 'optimization_time_budget_exhausted'
                break
            point, fit_status, optimizer_status = _fit(model, seed, selected, deadline, center_cap)
            center, axis = _vector(point[0]), _unit(point[1])
            identifier = 'seed%d-%s' % (seed['seed_index'], mode)
            if center is None or axis is None:
                audit['fit_attempts'].append({'candidate_id': identifier, 'status': 'no_finite_point',
                                              'optimizer_status': optimizer_status})
                continue
            evaluation = evaluate(model, (center, axis), features)
            rejection = list(evaluation['rejection_causes'])
            if fit_status == 'finite_iterate_after_fit_interruption':
                rejection.append('fit_interrupted_before_completion')
            accepted = bool(evaluation['accepted'] and not rejection)
            candidate = {'point': (center.copy(), axis.copy()), 'candidate_id': identifier,
                         'source': 'same_exposure_raw_masks_fixed_model', 'fit_eye': mode,
                         'initialization_source': seed['source'],
                         'axis_initialization_source': seed['axis_source'],
                         'fit_status': fit_status, 'optimizer_status': optimizer_status,
                         'cost': evaluation['cost'], 'accepted': accepted, 'preaccept': accepted,
                         'source_observation_provisional': any(
                             feature['diagnostics']['appearance_only_provisional'] for feature in features),
                         'rejection_reason': '; '.join(rejection) if rejection else None,
                         'rejection_causes': rejection, 'views': evaluation['views'],
                         'self_observation': evaluation['self_observation'],
                         'paired_eye_residual': evaluation['paired_eye_residual'],
                         'paired_eye_consistency': evaluation['paired_eye_consistency'],
                         'holdout_kind': evaluation['holdout_kind'],
                         'holdout_limitations': audit['holdout_limitations'],
                         'identity_status': evaluation['identity_status'],
                         'cross_eye_note': 'other_eye_not_in_monocular_objective_but_may_influence_initialization',
                         'scale_optimized': False, 'axisymmetric_yaw': 'unobservable_not_fitted'}
            candidates.append(candidate)
            audit['fit_attempts'].append({'candidate_id': identifier, 'status': fit_status,
                                          'accepted': accepted, 'cost': candidate['cost'],
                                          'rejection_reason': candidate['rejection_reason'],
                                          'rejection_causes': list(rejection),
                                          'optimizer_status': optimizer_status})
        if stopped:
            break
    audit['stopped_reason'] = stopped
    audit['status'] = 'proposals' if candidates else 'unknown'
    reason = None if candidates else 'no_finite_fit_proposals'
    return finish(reason)


def generate(model, row, eyes, *, cloud=None, max_candidates=9):
    """Generate at most nine finite hypotheses from two same-exposure source masks."""
    if (isinstance(max_candidates, bool) or not isinstance(max_candidates, (int, np.integer))
            or max_candidates <= 0):
        return _generate_prepared(model, row, [], {'reason': None, 'eye_diagnostics': {}}, cloud, max_candidates)
    features, observation_audit = extract_features(model, row, eyes)
    return _generate_prepared(model, row, features, observation_audit, cloud, max_candidates)


def generate_from_features(model, row, features, *, cloud=None, max_candidates=9):
    """Reuse features returned by extract_features without rereading source files."""
    decisions = {str(f['eye']): f.get('diagnostics', {}) for f in features
                 if isinstance(f, dict) and 'eye' in f} if isinstance(features, (list, tuple)) else {}
    stamps = [_timestamp(f.get('device_ns')) for f in features
              if isinstance(f, dict)] if isinstance(features, (list, tuple)) else []
    gap = abs(stamps[0] - stamps[1]) / 1e6 if len(stamps) == 2 and all(x is not None for x in stamps) else None
    observation_audit = {'status': 'reused_extracted_features', 'reason': None,
                         'eye_diagnostics': decisions, 'stereo_device_gap_ms': gap,
                         'material_separation': 'not_used', 'target_identity': 'unverified',
                         'holdout_kind': 'reserved_spatial_tiles_same_exposure_correlated'}
    return _generate_prepared(model, row, features, observation_audit, cloud, max_candidates)
