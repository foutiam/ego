"""Source-bound, target-selected bilateral mask proposals and model diagnostics.

Masks are estimates from the current images, not manual labels or measured 3D
poses. The model projection is an initializer and a correlated consistency
check; a bad initializer remains unknown rather than silently changing target.
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys
import time

import cv2
import numpy as np

VIEWER = Path(__file__).resolve().parents[1]
ROOT = VIEWER.parents[2]
sys.path[:0] = [str(VIEWER / 'compute'), str(ROOT / 'code'), str(ROOT / 'scripts')]
from ego_capture.hand_openxr_tracking import project_points, undistort_to_normalized
from generic_cup_estimator import CupModel
from generic_video_observations import DEFAULTS as SAM_DEFAULTS, _OfficialVideoBackend
from v7_source_inputs import NoOldObjectRead, SourceInputs, digest
from v7_stereo_pointcloud import StereoCloud, fit_cup
from v7_target_selection import editor_pose_in_reference, editor_vertices, resolve_selection

SCHEMA = 'v7-model-guided-mask-v1'
CONFIG = dict(model_margin_px=6, min_mask_pixels=80, max_image_fraction=.08,
              min_model_overlap=.60, min_score=.35, min_negative_interior_px=3.,
              negative_seed_min_separation_px=15., min_variant_iou=.50,
              min_rectified_row_overlap=.45, max_device_gap_ms=5.,
              unknown_boundary_dilate_px=5, max_exposures=2000, max_wall_seconds=600.,
              source_alternative_min_overlap=.88, source_alternative_min_coverage=.62,
              expansion_max_overlap=.80, expansion_min_coverage=.75, expansion_min_area_ratio=1.30,
              stereo_expansion_width_agreement=.83, stereo_expansion_overlap_gap=.10)


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _save_json(path, item):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    data = json.dumps(_jsonable(item), ensure_ascii=False, indent=2, allow_nan=False).encode('utf8')
    with path.open('xb') as f:
        f.write(data)
    return {'path': str(path.resolve()), 'sha256': hashlib.sha256(data).hexdigest()}


def _save_mask(path, mask):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    ok, data = cv2.imencode('.png', np.asarray(mask, dtype=np.uint8) * 255)
    if not ok:
        raise OSError('Cannot encode mask')
    with path.open('xb') as f:
        f.write(data.tobytes())
    return {'path': str(path.resolve()), 'sha256': digest(path)}


def project_initialization(model, row, eye, shape):
    camera = row.get('camera') or {}
    if not camera.get('valid'):
        raise ValueError('source_camera_unavailable')
    center = np.asarray(row.get('center_reference_m'), dtype=float)
    axis = np.asarray(row.get('axis_reference'), dtype=float)
    rotation = np.asarray(camera.get('R_cam_from_reference'), dtype=float)
    translation = np.asarray(camera.get('t_cam_from_reference_m'), dtype=float)
    if (center.shape != (3,) or axis.shape != (3,) or rotation.shape != (3, 3) or
            translation.shape != (3,) or not all(np.isfinite(x).all() for x in (center, axis, rotation, translation)) or
            np.linalg.norm(axis) < 1e-8):
        raise ValueError('model_initialization_unavailable')
    axis = axis / np.linalg.norm(axis)
    camera_point = rotation @ center + translation
    if eye:
        camera_point = model.r10 @ camera_point + model.t10
    feature = dict(eye=eye, R=rotation, t=translation)
    if camera_point[2] <= .05:
        raise ValueError('model_initialization_not_visible')
    uv = project_points(camera_point.reshape(1, 3), model.cams[eye])[0]
    model_asset = row.get('editor_model')
    if model_asset and model_asset.get('path'):
        vertices = editor_vertices(model_asset['path'], model_asset['sha256'], model_asset['kind'])
        object_rotation = rotation @ row['editor_model_rotation_reference']
        points = vertices @ object_rotation.T
        if eye:
            points = points @ model.r10.T
        points += camera_point
        if np.min(points[:, 2]) <= .05:
            raise ValueError('model_initialization_not_visible')
        pixel_vertices = project_points(points, model.cams[eye])
        polygon = cv2.convexHull(pixel_vertices.astype('float32')).reshape(-1, 2)
    else:
        if not model.projection_possible(center, axis, feature):
            raise ValueError('model_initialization_not_visible')
        polygon = np.asarray(model.polygon(center, axis, feature), dtype=float)
    if not np.isfinite(uv).all() or not np.isfinite(polygon).all() or np.max(np.abs(polygon)) > 100000:
        raise ValueError('invalid_model_projection')
    height, width = shape
    x, y = np.rint(uv).astype(int)
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError('projected_target_outside_source_image')
    silhouette = np.zeros(shape, dtype=np.uint8)
    cv2.fillConvexPoly(silhouette, np.rint(polygon).astype('int32'), 1)
    if np.count_nonzero(silhouette) < CONFIG['min_mask_pixels']:
        raise ValueError('insufficient_projected_model_area')
    return [int(x), int(y)], silhouette.astype(bool), polygon


def selected_target_projection(model, row, source_eyes):
    """Initialize the model from this exposure's source-bound left mask."""
    left = next(eye for eye in source_eyes if eye['eye'] == 0)
    mask = cv2.imread(str(left['mask_path']), cv2.IMREAD_GRAYSCALE) if left.get('valid') and left.get('mask_path') else None
    if mask is None or np.count_nonzero(mask) < CONFIG['min_mask_pixels']:
        raise ValueError('no_current_mask_for_saved_target')
    camera = row.get('camera') or {}
    if not camera.get('valid'):
        raise ValueError('source_camera_unavailable')
    rotation, translation = (np.asarray(camera[key], float) for key in ('R_cam_from_reference', 't_cam_from_reference_m'))
    axis = np.asarray(row['axis_reference'], float)
    original = np.asarray(row['center_reference_m'], float)
    depth = float(np.clip((rotation @ original + translation)[2], .22, 1.15))
    pixels = np.column_stack(np.nonzero(mask)[::-1]).astype(float)
    lo, hi = np.percentile(pixels, [5, 95], axis=0)
    center = (lo + hi) * .5
    ray = np.r_[undistort_to_normalized(center[None], model.cams[0])[0], 1.]
    initial = rotation.T @ (depth * ray - translation)
    polygon = model.polygon(initial, axis, dict(eye=0, R=rotation, t=translation))
    # A partly occluded silhouette can be smaller than the object. Cap
    # the scale correction and use the result only for image prompts.
    ratio = float(np.median(np.ptp(polygon, axis=0) / np.maximum(hi - lo, 1.)))
    depth = float(np.clip(depth * np.clip(ratio, .75, 1.3), .22, 1.15))
    return dict(row, center_reference_m=rotation.T @ (depth * ray - translation))


def exposure_projection(model, row, eyes, selection, index):
    if index == selection.get('anchor_index') and selection.get('editor_pose_cam0'):
        center, orientation = editor_pose_in_reference(row, selection['editor_pose_cam0'])
        return dict(row, center_reference_m=center, axis_reference=orientation[:, 2],
                    editor_model_rotation_reference=orientation, editor_model=selection['editor_model'])
    if selection.get('projection_source') == 'same_exposure_selected_left_mask':
        return selected_target_projection(model, row, eyes)
    return row


def negative_seed(prior_mask, model_silhouette, exclusion, positive):
    kernel = np.ones((2 * CONFIG['model_margin_px'] + 1,) * 2, dtype=np.uint8)
    around = cv2.dilate(model_silhouette.astype('uint8'), kernel) > 0
    outside = (prior_mask > 0) & ~around & ~exclusion
    distances = cv2.distanceTransform(outside.astype('uint8'), cv2.DIST_L2, 3)
    y, x = np.unravel_index(int(np.argmax(distances)), distances.shape)
    if (distances[y, x] < CONFIG['min_negative_interior_px'] or
            np.linalg.norm(np.asarray([x, y]) - positive) < CONFIG['negative_seed_min_separation_px']):
        return None
    return [int(x), int(y)]


def assess_candidate(mask, score, positive, silhouette, exclusion, image_shape):
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != image_shape or not np.isfinite(score):
        return None, {'accepted': False, 'reason': 'invalid_mask_or_score'}
    x, y = positive
    if not (0 <= x < image_shape[1] and 0 <= y < image_shape[0]) or not mask[y, x]:
        return None, {'accepted': False, 'reason': 'positive_seed_not_in_mask'}
    count, components, _, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'), 8)
    component = int(components[y, x])
    if count <= 1 or component == 0:
        return None, {'accepted': False, 'reason': 'no_seed_connected_component'}
    clean = (components == component) & ~exclusion
    metrics = dict(projection_support(clean, silhouette), sam_score=float(score),
                   excluded_pixels=int(np.count_nonzero((components == component) & exclusion)),
                   connected_components=int(count - 1), score_calibrated=False)
    if (metrics['pixels'] < CONFIG['min_mask_pixels'] or
            metrics['pixels'] > image_shape[0] * image_shape[1] * CONFIG['max_image_fraction']):
        return None, dict(metrics, accepted=False, reason='mask_area_outside_bounds')
    if metrics['model_projection_overlap'] < CONFIG['min_model_overlap']:
        return None, dict(metrics, accepted=False, reason='mask_model_projection_disagreement')
    if score < CONFIG['min_score']:
        return None, dict(metrics, accepted=False, reason='weak_uncalibrated_segmentation_score')
    metrics.update(accepted=True, reason=None, ranking_score=mask_rank(metrics, score))
    return clean, metrics


def projection_support(mask, silhouette):
    pixels = int(np.count_nonzero(mask))
    model_area = int(np.count_nonzero(silhouette))
    width = 2 * CONFIG['model_margin_px'] + 1
    model_region = cv2.dilate(silhouette.astype('uint8'), np.ones((width, width), dtype='uint8')) > 0
    return dict(pixels=pixels, model_projection_overlap=np.count_nonzero(mask & model_region) / max(1, pixels),
                model_projection_coverage=np.count_nonzero(mask & silhouette) / max(1, model_area),
                mask_to_projected_area_ratio=pixels / max(1, model_area))


def mask_rank(support, score):
    return (.60 * support['model_projection_overlap'] + .20 * support['model_projection_coverage'] +
            .25 * score)


def _rectified_profile(mask, mapping):
    rectified = cv2.remap(mask.astype('uint8'), *mapping, cv2.INTER_NEAREST)
    return np.count_nonzero(rectified, axis=1)


def _profile_agreement(left, right):
    union = (left > 0) | (right > 0)
    if not np.any(union):
        return {}
    shared = (left > 0) & (right > 0)
    # Rectification aligns rows. A width comparison across their shared rows
    # measures silhouette expansion without assuming zero horizontal disparity.
    return dict(rectified_row_overlap=float(np.count_nonzero(shared) / np.count_nonzero(union)),
                rectified_width_agreement=float(np.minimum(left, right)[shared].sum() /
                    max(1, np.maximum(left, right)[shared].sum())))


def stereo_mask_agreement(masks, maps):
    if len(masks) != 2:
        return {}
    return _profile_agreement(*(_rectified_profile(mask, mapping) for mask, mapping in zip(masks, maps)))


def rectified_row_overlap(masks, maps):
    return stereo_mask_agreement(masks, maps).get('rectified_row_overlap')


def geometry_expansion(support, partner=None, pair=None):
    overlap = support.get('model_projection_overlap', 1.)
    if overlap >= CONFIG['expansion_max_overlap']:
        return False
    covers_model = (support.get('model_projection_coverage', 0.) >= CONFIG['expansion_min_coverage'] and
                    support.get('mask_to_projected_area_ratio', 0.) >= CONFIG['expansion_min_area_ratio'])
    wider_than_other_eye = (
        (partner or {}).get('model_projection_overlap', 0.) - overlap >= CONFIG['stereo_expansion_overlap_gap']
        and (pair or {}).get('rectified_width_agreement', 1.) < CONFIG['stereo_expansion_width_agreement'])
    return covers_model or wider_than_other_eye


def _exclusion(eye, shape):
    output = np.zeros(shape, dtype=bool)
    for key in ('occluder_path', 'marker_exclusion_path'):
        if eye.get(key):
            value = cv2.imread(str(eye[key]), cv2.IMREAD_GRAYSCALE)
            if value is None or value.shape != shape:
                raise ValueError('invalid_source_exclusion:' + key)
            output |= value > 0
    return output


def _boundary(mask, exclusion):
    perimeter = mask & ~(cv2.erode(mask.astype('uint8'), np.ones((3, 3), dtype='uint8')) > 0)
    near_unknown = cv2.dilate(exclusion.astype('uint8'),
                              np.ones((CONFIG['unknown_boundary_dilate_px'],) * 2, dtype='uint8')) > 0
    return perimeter & ~near_unknown, perimeter & near_unknown


def temporal_mask_check(previous_image, current_image, previous_mask, current_mask):
    if (previous_image.shape != current_image.shape or previous_mask.shape != current_mask.shape or
            previous_mask.shape != current_image.shape[:2]):
        return {'status': 'unknown', 'reason': 'temporal_image_grid_mismatch'}
    y, x = np.where(previous_mask | current_mask)
    if not len(x):
        return {'status': 'unknown', 'reason': 'temporal_masks_empty'}
    h, w = previous_mask.shape
    x0, x1 = max(0, int(x.min()) - 32), min(w, int(x.max()) + 33)
    y0, y1 = max(0, int(y.min()) - 32), min(h, int(y.max()) + 33)
    previous = cv2.cvtColor(previous_image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    current = cv2.cvtColor(current_image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(current, previous, None, .5, 2, 21, 2, 5, 1.2, 0)
    yy, xx = np.indices(current.shape, dtype=np.float32)
    warped = cv2.remap(previous_mask[y0:y1, x0:x1].astype('uint8'), xx + flow[:, :, 0],
                       yy + flow[:, :, 1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) > 0
    target = current_mask[y0:y1, x0:x1]
    union = int(np.count_nonzero(warped | target))
    if not union:
        return {'status': 'unknown', 'reason': 'temporal_warp_empty'}
    iou = float(np.count_nonzero(warped & target) / union)
    return {'status': 'supported' if iou >= .30 else 'warning', 'warped_mask_iou': iou,
            'uses_current_and_previous_images': True, 'independent_ground_truth': False}


def _eye_choices(backend, image, eye, positive, silhouette):
    shape = image.shape[:2]
    prior = cv2.imread(str(eye['mask_path']), cv2.IMREAD_GRAYSCALE) if eye.get('mask_path') else None
    if eye.get('mask_path') and (prior is None or prior.shape != shape):
        raise ValueError('source_proposal_mask_unavailable')
    exclusion = _exclusion(eye, shape)
    if exclusion[positive[1], positive[0]]:
        raise ValueError('target_prompt_is_occluded')
    negative = negative_seed(prior, silhouette, exclusion, positive) if prior is not None else None
    backend.set_image(image)
    variants = [('positive', [positive], [1])]
    if negative:
        variants.append(('positive_and_conditional_exterior', [positive, negative], [1, 0]))
    choices, audit = [], []
    for name, points, labels in variants:
        masks, scores = backend.predict(points, labels)
        if len(masks) != len(scores):
            raise ValueError('segmentation_model_output_mismatch')
        for index, (mask, score) in enumerate(zip(masks, scores)):
            clean, metrics = assess_candidate(mask, float(score), positive, silhouette, exclusion, shape)
            metrics.update(variant=name, candidate=index)
            if clean is not None and negative and name != 'positive' and clean[negative[1], negative[0]]:
                metrics.update(accepted=False, reason='negative_prompt_not_respected')
                clean = None
            audit.append(metrics)
            if clean is not None:
                choices.append((clean, metrics))
    report = dict(status='unknown', reason='no_supported_segmentation_candidate', positive=positive,
                  conditional_negative=negative, candidates=audit)
    if not choices:
        return choices, report, exclusion

    unprompted = [mask for mask, detail in choices if detail['variant'] == 'positive']
    for mask, detail in choices:
        if detail['variant'] == 'positive':
            continue
        similarity = max((np.count_nonzero(mask & other) / max(1, np.count_nonzero(mask | other))
                          for other in unprompted), default=0.)
        detail['positive_variant_iou'] = similarity
        if similarity < CONFIG['min_variant_iou']:
            detail.update(accepted=False, reason='conditional_negative_disagrees_with_positive_candidates')
    # Preserve the conservative ambiguity check when the primary segmentation
    # strongly prefers an isolated negative-prompt variant.
    preferred = max(choices, key=lambda choice: choice[1]['sam_score'] +
                    .1 * choice[1]['model_projection_overlap'])[1]
    if not preferred['accepted']:
        report['reason'] = preferred['reason']
        return [], report, exclusion
    choices = [choice for choice in choices if choice[1]['accepted']]
    if prior is not None and eye.get('valid') and geometry_expansion(preferred):
        raw, detail = assess_candidate(prior > 0, .65, positive, silhouette, exclusion, shape)
        if (raw is not None and detail['model_projection_overlap'] >= CONFIG['source_alternative_min_overlap'] and
                detail['model_projection_coverage'] >= CONFIG['source_alternative_min_coverage']):
            detail.update(variant='current_source_mask', candidate=0, sam_score=None,
                          score_source='fixed_source_candidate_prior')
            audit.append(detail)
            choices.append((raw, detail))
    return choices, report, exclusion


def _write_choice(choice, report, exclusion, path_prefix):
    if choice is None:
        return None, report
    selected, best = choice
    visible, unknown = _boundary(selected, exclusion)
    mask_path = _save_mask(path_prefix.with_name(path_prefix.name + '-mask.png'), selected)
    visible_path = _save_mask(path_prefix.with_name(path_prefix.name + '-visible.png'), visible)
    unknown_path = _save_mask(path_prefix.with_name(path_prefix.name + '-unknown-cut.png'), unknown)
    negative = report['conditional_negative']
    report.update(status='candidate', reason=None,
                  positive_source='current_geometry_projection_or_bound_target_click',
                  negative_source='source_mask_outside_unverified_model_projection' if negative else None,
                  selected_variant=best['variant'], selected_candidate=best['candidate'],
                  positive_variant_iou=best.get('positive_variant_iou'),
                  model_projection_support={k:best[k] for k in ('pixels','model_projection_overlap',
                      'model_projection_coverage','mask_to_projected_area_ratio')},
                  mask=mask_path, visible_boundary=visible_path, unknown_cut_boundary=unknown_path,
                  visible_boundary_pixels=int(visible.sum()), mask_is_human_annotation=False,
                  model_projection_is_ground_truth=False, candidate_uses_current_image=True)
    if best['variant'] == 'current_source_mask':
        report['mask_origin'] = 'current_source_model_and_stereo_selected'
    return selected, report


def segment_eye(backend, image, eye, positive, silhouette, path_prefix):
    choices, report, exclusion = _eye_choices(backend, image, eye, positive, silhouette)
    best = max(choices, key=lambda choice: choice[1]['ranking_score'], default=None)
    return _write_choice(best, report, exclusion, path_prefix)


def select_stereo_choices(banks, maps):
    """Rank viable left/right pairs using both shape support and rectified silhouettes."""
    fallback = [max(bank, key=lambda choice: choice[1]['ranking_score'], default=None) for bank in banks]
    if not all(banks):
        return fallback, {}
    profiles = [[_rectified_profile(mask, mapping) for mask, _ in bank] for bank, mapping in zip(banks, maps)]
    best = None
    for (left, lp) in zip(banks[0], profiles[0]):
        for (right, rp) in zip(banks[1], profiles[1]):
            pair = _profile_agreement(lp, rp)
            if pair.get('rectified_row_overlap', 0.) < CONFIG['min_rectified_row_overlap']:
                continue
            expansion = [geometry_expansion(left[1], right[1], pair), geometry_expansion(right[1], left[1], pair)]
            rank = ((left[1]['ranking_score'] + right[1]['ranking_score']) / 2. +
                    .16 * pair['rectified_row_overlap'] + .22 * pair['rectified_width_agreement'] -
                    .16 * sum(expansion))
            if best is None or rank > best[0]:
                best = (rank, left, right, dict(pair, pair_ranking_score=rank, expansion_risk_by_eye=expansion))
    return ([best[1], best[2]], best[3]) if best else (fallback, {})


def run(clip, output_dir, target_mode='automatic', indices=None, *, backend=None, max_wall_seconds=None):
    if not re.fullmatch(r'[a-z][a-z0-9_-]{0,47}', clip):
        raise ValueError('Invalid clip')
    if shutil.disk_usage(ROOT).free < 10 * 1024**3:
        raise ValueError('Active output drive must retain 10 GiB')
    output_dir = Path(output_dir)
    parent = output_dir.parent.resolve(strict=True)
    if not _data_root.within(parent, ROOT.resolve()) or output_dir.exists():
        raise ValueError('Mask output must be a new directory inside the active project')
    output_dir = parent / output_dir.name
    output_dir.mkdir()
    started = time.monotonic()
    limit = CONFIG['max_wall_seconds'] if max_wall_seconds is None else min(float(max_wall_seconds), CONFIG['max_wall_seconds'])
    if limit <= 0:
        raise ValueError('Invalid finite wall-time cap')
    cv2.setNumThreads(1)
    source_guard = NoOldObjectRead(output_dir)
    with source_guard:
        src = SourceInputs(clip, allow_target_mismatch=(target_mode == 'target-editor'))
        selection = resolve_selection(src, target_mode)
        if indices is None:
            indices = list(range(len(src.rows)))
        else:
            indices = list(indices)
        if (not indices or len(indices) > CONFIG['max_exposures'] or
                sorted(set(indices)) != indices or indices[0] < 0 or indices[-1] >= len(src.rows)):
            raise ValueError('Invalid or excessive exposure scope')
        row, eyes = src.exposure(indices[0])
        first_image = cv2.imread(eyes[0]['source_image'])
        if first_image is None:
            raise ValueError('Initial source image unavailable')
        model = CupModel(src.shape, src.calibration, first_image.shape[1])
        stereo = StereoCloud(model, (first_image.shape[1], first_image.shape[0]))
        if target_mode == 'target-editor':
            if selection['anchor_index'] not in indices:
                raise ValueError('Saved target anchor must be included in mask validation')
            anchor_row, anchor_eyes = src.exposure(selection['anchor_index'])
            anchor_image = cv2.imread(anchor_eyes[0]['source_image'])
            if anchor_image is None or selection['seed_coordinate_grid'] != [anchor_image.shape[1], anchor_image.shape[0]]:
                raise ValueError('target_editor_pixel_grid_mismatch')
            clicked = np.rint(selection['positive_point']).astype(int)
            if selection.get('editor_pose_cam0'):
                projection = exposure_projection(model, anchor_row, anchor_eyes, selection, selection['anchor_index'])
                projected, silhouette, _ = project_initialization(model, projection, 0, anchor_image.shape[:2])
                if np.linalg.norm(clicked - projected) > 2. or not silhouette[clicked[1], clicked[0]]:
                    raise ValueError('saved_editor_pose_does_not_project_to_bound_target')
                selection['anchor_projection_check'] = 'saved_editor_model_projected_to_both_source_eyes'
                if src.source_revision == src.revision:
                    selection['projection_source'] = 'same_exposure_selected_left_mask'
            elif src.source_revision == src.revision:
                anchor_mask_path = anchor_eyes[0].get('mask_path')
                anchor_mask = cv2.imread(anchor_mask_path, cv2.IMREAD_GRAYSCALE) if anchor_mask_path else None
                if (not anchor_eyes[0].get('valid') or anchor_mask is None or
                        anchor_mask.shape != anchor_image.shape[:2] or not anchor_mask[clicked[1], clicked[0]]):
                    raise ValueError('saved_target_not_in_current_source_anchor_mask')
                selection['projection_source'] = 'same_exposure_selected_left_mask'
                selection['anchor_projection_check'] = 'saved_click_inside_source_mask_not_identity_truth'
            else:
                _, anchor_silhouette, _ = project_initialization(model, anchor_row, 0, anchor_image.shape[:2])
                near_model = cv2.dilate(anchor_silhouette.astype('uint8'), np.ones((41, 41), dtype='uint8')) > 0
                if not near_model[clicked[1], clicked[0]]:
                    raise ValueError('saved_target_incompatible_with_source_model_initialization')
                selection['anchor_projection_check'] = 'within_estimated_projection_margin_not_identity_truth'
        if backend is None:
            settings = dict(SAM_DEFAULTS, project_root=str(ROOT), device='cuda')
            backend = _OfficialVideoBackend(ROOT, settings).image_backend
        model_provenance = getattr(getattr(backend, 'video', None), 'provenance', {'backend': 'injected_for_test'})
        records, previous_eyes = [], {}
        for index in indices:
            if time.monotonic() - started > limit:
                raise TimeoutError('Finite model-mask wall-time cap exceeded')
            row, source_eyes = src.exposure(index)
            eye_records, choices, exclusions, images = [], [], [], []
            projection_row, projection_error = row, None
            try:
                projection_row = exposure_projection(model, row, source_eyes, selection, index)
            except (ValueError, TypeError, cv2.error) as exc:
                projection_error = str(exc)
            for eye in source_eyes:
                record = dict(eye=eye['eye'], source_image=eye['source_image'],
                              source_image_sha256=digest(eye['source_image']),
                              source_device_ns=eye['device_ns'], original_mask_path=eye.get('mask_path'),
                              original_mask_sha256=digest(eye['mask_path']) if eye.get('mask_path') else None,
                              original_mask_valid=bool(eye.get('valid')))
                image, bank, exclusion = None, [], None
                try:
                    image = cv2.imread(eye['source_image'])
                    if image is None:
                        raise ValueError('source_image_unavailable')
                    if projection_error:
                        raise ValueError(projection_error)
                    positive, silhouette, _ = project_initialization(model, projection_row, eye['eye'], image.shape[:2])
                    if (target_mode == 'target-editor' and index == selection['anchor_index'] and eye['eye'] == 0):
                        positive = np.rint(selection['positive_point']).astype(int).tolist()
                    bank, report, exclusion = _eye_choices(backend, image, eye, positive, silhouette)
                    record.update(report)
                    if projection_row.get('editor_model'):
                        record['projection_initialization'] = 'saved_editor_model_pose'
                except (ValueError, TypeError, cv2.error, OSError) as exc:
                    record.update(status='unknown', reason=str(exc))
                eye_records.append(record)
                choices.append(bank)
                exclusions.append(exclusion)
                images.append(image)
            delta_ms = abs(int(source_eyes[0]['device_ns']) - int(source_eyes[1]['device_ns'])) / 1e6
            if delta_ms <= CONFIG['max_device_gap_ms']:
                pair, pair_report = select_stereo_choices(choices, stereo.maps)
            else:
                pair = [max(bank, key=lambda choice: choice[1]['ranking_score'], default=None) for bank in choices]
                pair_report = {}
            candidate_masks = []
            for record, chosen, exclusion, image in zip(eye_records, pair, exclusions, images):
                mask, record = _write_choice(chosen, record, exclusion,
                    output_dir / f'{index:05d}-eye{record["eye"]}')
                candidate_masks.append(mask)
                eye = record['eye']
                previous = previous_eyes.get(eye)
                if mask is not None and previous and index == previous['index'] + 1 and 0 < row['time_s'] - previous['time_s'] <= .2:
                    report = temporal_mask_check(previous['image'], image, previous['mask'], mask)
                    record['previous_temporal_check'] = report
                    previous['record']['next_temporal_check'] = report
                if mask is not None:
                    previous_eyes[eye] = dict(index=index, time_s=row['time_s'], image=image, mask=mask, record=record)
                else:
                    previous_eyes.pop(eye, None)
            stereo_report = dict(status='unknown', device_delta_ms=delta_ms,
                                 independent_ground_truth=False, model_projection_is_ground_truth=False)
            if delta_ms <= CONFIG['max_device_gap_ms'] and all(mask is not None for mask in candidate_masks):
                stereo_report.update(pair_report or stereo_mask_agreement(candidate_masks, stereo.maps))
                overlap = stereo_report.get('rectified_row_overlap')
                if overlap is not None and overlap >= CONFIG['min_rectified_row_overlap']:
                    stereo_report['status'] = 'supported'
                    corrected = [dict(src_eye, mask_path=record['mask']['path'], valid=True)
                                 for src_eye, record in zip(source_eyes, eye_records)]
                    cloud, cloud_report = stereo.reconstruct(corrected, row['camera'])
                    stereo_report['source_cloud'] = cloud_report
                    if cloud is not None:
                        try:
                            fit_seed = projection_row if projection_row.get('editor_model') else row
                            _, fit_report = fit_cup(cloud, model, (fit_seed['center_reference_m'],
                                                               fit_seed['axis_reference']))
                        except (ValueError, TypeError, np.linalg.LinAlgError, FloatingPointError) as exc:
                            fit_report = dict(reason='model_surface_check_unavailable', detail=str(exc), conditional=True)
                        stereo_report['conditional_model_surface'] = fit_report
                        cloud_path = output_dir / f'{index:05d}-stereo-cloud.npz'
                        if cloud_path.exists():
                            raise FileExistsError(cloud_path)
                        np.savez_compressed(cloud_path, points=cloud,
                                            report_json=np.array(json.dumps(cloud_report, allow_nan=False)))
                        stereo_report['cloud'] = {'path': str(cloud_path.resolve()), 'sha256': digest(cloud_path)}
                else:
                    stereo_report['reason'] = 'rectified_stereo_mask_row_disagreement'
            elif delta_ms > CONFIG['max_device_gap_ms']:
                stereo_report['reason'] = 'stereo_exposure_time_difference'
            else:
                stereo_report['reason'] = 'one_or_both_masks_unknown'
            records.append(dict(index=index, time_s=float(row['time_s']), eyes=eye_records,
                                stereo=stereo_report, eligible_for_v7=stereo_report['status'] == 'supported',
                                mask_is_ground_truth=False))
            if (len(records) % 20 == 0) or len(records) == len(indices):
                print(json.dumps(dict(stage='model_guided_mask', count=len(records), total=len(indices),
                                      elapsed_s=round(time.monotonic() - started, 1))), flush=True)
        proof = src.final_check()
        passed = sum(row['eligible_for_v7'] for row in records)
        hashes = {p.name: digest(p) for p in (Path(__file__), VIEWER / 'compute' / 'v7_target_selection.py',
                  VIEWER / 'compute' / 'v7_source_inputs.py', VIEWER / 'compute' / 'generic_cup_estimator.py',
                  VIEWER / 'compute' / 'v7_stereo_pointcloud.py')}
        receipt = dict(schema=SCHEMA, status='complete', clip=clip, sourceTargetRevision=src.source_revision,
                       targetRevision=src.revision, samplingIdentitySha256=src.sampling_identity,
                       sourceIndexSha256=digest(src.index_path), targetSelection=selection,
                       fixedDimensionsMeters=src.shape, segmentationModel=model_provenance,
                       config=CONFIG, codeHashes=hashes,
                       requestedIndices=indices, records=records, supportedExposureCount=passed,
                       visualReview='not_yet_performed', independentGroundTruth=False,
                       old_object_pose_inputs=False, new_human_mask_observation=False,
                       sourceBindings=proof['sourceBindings'], runtimeSeconds=time.monotonic() - started,
                       qualification='Source/model/stereo consistency is correlated; mask and 3D accuracy remain unverified')
        path = output_dir / 'model-mask-manifest.json'
        _save_json(path, receipt)
    return path, dict(exposures=len(records), supported=passed, runtime_seconds=time.monotonic() - started,
                      no_old_object_poses=not source_guard.report()['old_object_pose_files_read'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clip', required=True)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--target', choices=('automatic', 'target-editor'), required=True)
    parser.add_argument('--indices', nargs='+', type=int)
    parser.add_argument('--wall-seconds', type=float, default=CONFIG['max_wall_seconds'])
    args = parser.parse_args()
    path, summary = run(args.clip, args.output_dir, args.target, args.indices, max_wall_seconds=args.wall_seconds)
    print(json.dumps(dict(manifest=str(path), **summary), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
