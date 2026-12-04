"""Conditional, source-only temporal mask alternatives for V7.

``repair(src, out_dir, *, mask_issue_slots=None, max_gap_frames=6,
max_span_s=.4) -> (absolute_manifest_path, summary)`` accepts the existing
``v7_source_inputs.SourceInputs``.  ``out_dir`` must be a new directory whose
parent already exists inside the active project.  Original observations are
never changed, and an alternative is not a new human observation or a pose.

A false source-validity flag triggers repair only for the declared appearance
reason; one-based 30 Hz slots additionally mark the nearest paired source
exposure in both eyes.  Both anchors must be valid, non-manually-flagged source masks.
Every intervening source image is checked and used, with no learned motion or
object-trajectory input.  Backward-remapped Farneback propagation from each
anchor supplies two hypotheses.  Their unoccluded intersection is conditional;
disagreement, occluders, markers and unqualified cuts remain unknown.  Current
image gradients may support guarded, provisional boundary segments, with only
local unknown-cut relief; they are not verified target boundaries or poses.

The manifest contains ``schema``, ``clip``, ``samplingIdentitySha256``,
``sourceIndexSha256``, ``sourceBindings``, ``repairs`` and ``audit``; it also
records slot mapping, algorithm configuration and code hashes.  Each repair
has ``index``, ``eye``, ``mask``, ``visible_boundary`` and ``unknown_cut``
(path/sha256 records), ``anchor_indices``, ``anchor_times_s``,
``past_future_iou``, ``conditional``, ``uses_future_observations`` and
``new_human_observation``, along with source and original-mask provenance.  A
separate hashed ``gradient_supported_boundary`` mask labels each provisional
current-image gradient pixel; it is correlated and not verified target identity.
A complete manifest means processing finished, not that any repair succeeded.
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
from bisect import bisect_left, bisect_right
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import source_clock_30hz
import v7_mask_annotations
import v7_source_inputs


SCHEMA = 'v7-temporal-mask-repair-v1'
APPEARANCE_REASON = 'current_mask_appearance_changed_from_initialized_target'
MAX_GAP_FRAMES = 6
MAX_SPAN_S = .4
MAX_EXPOSURES = 5000
MAX_IMAGE_PIXELS = 4_500_000
MIN_COMMON_PIXELS = 40
MIN_IOU = .5
MAX_STEREO_GAP_NS = 5_000_000
CANNY_LOW = 40
CANNY_HIGH = 80
GRADIENT_NEAR_RADIUS_PX = 2
GRADIENT_UNKNOWN_GUARD_RADIUS_PX = 6
GRADIENT_CUT_RELIEF_RADIUS_PX = 4
MIN_GRADIENT_SEGMENT_PIXELS = 3
GRADIENT_LABEL = 'current_image_gradient_near_temporal_prediction'
FLOW = {'pyr_scale': .5, 'levels': 3, 'winsize': 21, 'iterations': 3,
        'poly_n': 5, 'poly_sigma': 1.2, 'flags': 0}


class _InputFailure(Exception):
    def __init__(self, reason, detail=None):
        super().__init__(reason)
        self.reason = reason
        self.detail = str(detail)[:300] if detail is not None else None


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _code_hashes():
    return {'v7_temporal_mask_repair.py': _digest(Path(__file__).read_bytes()),
            'v7_source_inputs.py': _digest(Path(v7_source_inputs.__file__).read_bytes()),
            'source_clock_30hz.py': _digest(Path(source_clock_30hz.__file__).read_bytes()),
            'v7_mask_annotations.py': _digest(Path(v7_mask_annotations.__file__).read_bytes())}


def _prepare_output(out_dir):
    root = Path(v7_source_inputs.ROOT).resolve(strict=True)
    requested = Path(out_dir)
    if not requested.is_absolute():
        requested = root / requested
    parent = requested.parent.resolve(strict=True)
    if not parent.is_dir() or not _data_root.within(parent, root):
        raise ValueError('Output parent must be an existing directory inside the project')
    target = parent / requested.name
    if target.exists() or target.is_symlink():
        raise FileExistsError('Repair output directory must be new: ' + str(target))
    target.mkdir(exist_ok=False)
    return target


def _write_png(path, mask):
    ok, encoded = cv2.imencode('.png', (np.asarray(mask) != 0).astype(np.uint8) * 255)
    if not ok:
        raise OSError('PNG encoding failed')
    data = encoded.tobytes()
    with Path(path).open('xb') as stream:
        stream.write(data)
    if _digest(Path(path).read_bytes()) != _digest(data):
        raise OSError('Persisted PNG hash mismatch')
    return {'path': str(Path(path).resolve()), 'sha256': _digest(data)}


def _write_json(path, document):
    data = (json.dumps(document, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + '\n').encode('utf-8')
    with Path(path).open('xb') as stream:
        stream.write(data)
    if _digest(Path(path).read_bytes()) != _digest(data):
        raise OSError('Persisted manifest hash mismatch')
    return _digest(data)


def _bound_bytes(src, value, what):
    if not value:
        raise _InputFailure(what + '_missing')
    try:
        path = Path(src.checked(value))
        data = path.read_bytes()
        sha = _digest(data)
        if src.proof.get(str(path)) != sha:
            raise ValueError('source bytes changed during read')
        return data, {'path': str(path), 'sha256': sha}
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        raise _InputFailure(what + '_unavailable_or_unbound', exc) from exc


def _image(src, value):
    data, binding = _bound_bytes(src, value, 'source_image')
    try:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    except cv2.error as exc:
        raise _InputFailure('source_image_decode_failed', exc) from exc
    if image is None or image.ndim != 2 or image.size > MAX_IMAGE_PIXELS or image.size == 0:
        raise _InputFailure('source_image_invalid_or_too_large')
    return image, binding


def _mask(src, value, shape, what):
    data, binding = _bound_bytes(src, value, what)
    try:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    except cv2.error as exc:
        raise _InputFailure(what + '_decode_failed', exc) from exc
    if image is None:
        raise _InputFailure(what + '_decode_failed')
    if image.shape[:2] != shape:
        raise _InputFailure(what + '_pixel_grid_mismatch')
    if image.ndim == 2:
        mask = image != 0
    elif image.ndim == 3 and image.shape[2] >= 1:
        if image.shape[2] == 4 and np.any(image[:, :, 3] == 0):
            mask = image[:, :, 3] != 0
        else:
            mask = np.any(image[:, :, :min(image.shape[2], 3)] != 0, axis=2)
    else:
        raise _InputFailure(what + '_invalid_channels')
    if mask.shape != shape:
        raise _InputFailure(what + '_pixel_grid_mismatch')
    return mask, binding


def _dilate(mask, width=3):
    return cv2.dilate(np.asarray(mask, np.uint8), np.ones((width, width), np.uint8)) > 0


def _boundary(mask):
    return mask & ~(cv2.erode(np.asarray(mask, np.uint8), np.ones((3, 3), np.uint8)) > 0)


def _valid_true(value):
    return isinstance(value, (bool, np.bool_)) and bool(value)


def _valid_false(value):
    return isinstance(value, (bool, np.bool_)) and not bool(value)


def _appearance_only(observation):
    if not _valid_false(observation.get('valid')):
        return False
    reasons = [observation.get(key) for key in ('identity_reason', 'validity_reason', 'invalid_reason')]
    reasons = [reason for reason in reasons if reason is not None and reason != '']
    return bool(reasons and APPEARANCE_REASON in reasons and
                all(reason == APPEARANCE_REASON for reason in reasons))


def _metadata(src):
    times = np.asarray(src.times, dtype=float)
    if (times.ndim != 1 or not 2 <= len(times) <= MAX_EXPOSURES or
            not np.isfinite(times).all() or np.any(np.diff(times) <= 0) or
            len(src.records) != len(times)):
        raise ValueError('Invalid or excessive source exposure clock')
    exposures = src.sampling['source_exposures']
    if len(exposures) != len(times):
        raise ValueError('Source clock and exposure count differ')
    if (src.sampling.get('samplingIdentitySha256') != src.sampling_identity or
            src.index.get('samplingIdentitySha256') != src.sampling_identity):
        raise ValueError('Source sampling identity mismatch')
    devices = np.empty((len(times), 2), dtype=np.int64)
    for i, entry in enumerate(exposures):
        if not math.isfinite(float(entry['time_s'])) or abs(float(entry['time_s']) - times[i]) > 1e-6:
            raise ValueError('Source exposure clock mismatch')
        for eye, name in ((0, 'left_device_ns'), (1, 'right_device_ns')):
            raw = entry[name]
            if isinstance(raw, (bool, np.bool_)):
                raise ValueError('Invalid device time')
            stamp = int(raw)
            if (stamp < 0 or stamp > np.iinfo(np.int64).max or
                    (isinstance(raw, (float, np.floating)) and (not np.isfinite(raw) or raw != stamp))):
                raise ValueError('Invalid device time')
            devices[i, eye] = stamp
    return times, devices


def _eye_records(src, count):
    records, audit = [], []
    for i in range(count):
        frame = src.records[i]
        entries = frame.get('eyes', []) if isinstance(frame, dict) else []
        if not isinstance(entries, (list, tuple)):
            entries = []
        eyes = {}
        for ob in entries:
            if not isinstance(ob, dict):
                continue
            eye = ob.get('eye')
            if isinstance(eye, (int, np.integer)) and not isinstance(eye, (bool, np.bool_)) and eye in (0, 1) and eye not in eyes:
                eyes[int(eye)] = ob
            else:
                eyes = {}
                break
        if set(eyes) != {0, 1}:
            audit.append({'index': i, 'eye': None, 'status': 'unknown', 'reason': 'malformed_source_eyes'})
        records.append(eyes)
    return records, audit


def _slot_mapping(src, slots, devices, times):
    if slots is None:
        slots = []
    if not isinstance(slots, (list, tuple, set, np.ndarray)) or len(slots) > MAX_EXPOSURES:
        raise ValueError('mask_issue_slots must be a bounded collection of integer 30 Hz slots')
    normalized = []
    for slot in slots:
        if isinstance(slot, (bool, np.bool_)) or not isinstance(slot, (int, np.integer)) or slot < 1:
            raise ValueError('Mask issue slots must be one-based positive integers')
        normalized.append(int(slot))
    normalized = sorted(set(normalized))
    marked = [{}, {}]
    if not normalized:
        return normalized, [], marked
    if float(src.index.get('outputHz', 0)) != 30.:
        raise ValueError('Source index does not declare a 30 Hz timeline')
    duration_steps = float((times[-1] - times[0]) * 30.)
    if not math.isfinite(duration_steps):
        raise ValueError('Invalid source output clock duration')
    count = int(math.floor(duration_steps + 1e-8)) + 1
    mapping = []
    for slot in normalized:
        if slot > count:
            raise ValueError('Mask issue slot outside the one-based source output timeline')
        time_s = float(times[0] + (slot - 1) / 30.)
        right = min(int(np.searchsorted(times, time_s, side='left')), len(times) - 1)
        left = max(0, right - 1)
        exact = bool(np.isclose(times[right], time_s, rtol=0., atol=1e-7))
        if exact:
            left = right
        small_clock = {'time_s': [time_s], 'left_index': [left], 'right_index': [right],
                       'source_time_s': times}
        annotation = v7_mask_annotations.source_mask_anomalies(small_clock, [1])[0]
        annotation['slot_one_based'] = slot
        index = int(annotation['source_exposure_index'])
        offset_ns = int(devices[index, 1]) - int(devices[index, 0])
        for eye in (0, 1):
            marked[eye].setdefault(index, []).append(slot)
        annotation.update(source_left_index=left, source_right_index=right,
            source_left_time_s=float(times[left]), source_right_time_s=float(times[right]),
            source_sample_exact=exact, left_device_ns=int(devices[index, 0]),
            right_device_ns=int(devices[index, 1]), paired_device_gap_ns=abs(offset_ns),
            paired_device_gap_ms=abs(offset_ns) / 1e6,
            right_minus_left_device_ns=offset_ns, eye_host_time_inferred=False,
            source_time_basis='paired_source_host_timeline',
            eyes=[{'eye': eye, 'source_index': index, 'device_ns': int(devices[index, eye])}
                  for eye in (0, 1)])
        mapping.append(annotation)
    return normalized, mapping, marked


def _triggers(records, marked):
    result = [{}, {}]
    for index, eyes in enumerate(records):
        for eye in (0, 1):
            ob = eyes.get(eye)
            slots = marked[eye].get(index, [])
            appearance = bool(ob and _appearance_only(ob))
            if appearance or slots:
                result[eye][index] = {'index': index, 'eye': eye,
                    'triggers': (['appearance_only_upstream_flag'] if appearance else []) +
                                (['user_mask_issue_slot'] if slots else []),
                    'user_slots': list(slots), 'original_mask_path': ob.get('mask_path') if ob else None,
                    'upstream_valid': bool(ob['valid']) if ob and isinstance(ob.get('valid'), (bool, np.bool_)) else None,
                    'upstream_identity_reason': ob.get('identity_reason') if ob else None,
                    'upstream_validity_reason': ob.get('validity_reason') if ob else None,
                    'upstream_invalid_reason': ob.get('invalid_reason') if ob else None,
                    'status': 'unrepaired'}
    return result


def _anchors(records, marked, eye):
    eligible = []
    for i, eyes in enumerate(records):
        ob = eyes.get(eye)
        if ob and _valid_true(ob.get('valid')) and i not in marked[eye] and ob.get('mask_path'):
            eligible.append(i)
    return eligible


def _frame(src, index, eye, exposure_cache):
    try:
        if index not in exposure_cache:
            exposure_cache[index] = src.exposure(index)
        row, eyes = exposure_cache[index]
        by_eye = {int(ob['eye']): ob for ob in eyes}
        if set(by_eye) != {0, 1}:
            raise ValueError('missing eye')
        ob = by_eye[eye]
    except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError) as exc:
        raise _InputFailure('source_exposure_verification_failed', exc) from exc
    image, source = _image(src, ob.get('source_image'))
    shape = image.shape
    exclusion = np.zeros(shape, bool)
    unknown = np.zeros(shape, bool)
    bindings = {}
    for key in ('occluder_path', 'marker_exclusion_path', 'unknown_mask_path',
                'support_exclusion_path', 'unknown_cut_boundary_path'):
        value = ob.get(key)
        if value:
            mask, binding = _mask(src, value, shape, key)
            bindings[key] = binding
            if key == 'unknown_cut_boundary_path':
                unknown |= _dilate(mask)
            else:
                exclusion |= mask
                unknown |= _dilate(mask)
    visible = None
    if ob.get('visible_boundary_path'):
        visible, bindings['visible_boundary_path'] = _mask(
            src, ob['visible_boundary_path'], shape, 'visible_boundary_path')
    unknown[[0, -1], :] = True
    unknown[:, [0, -1]] = True
    return {'row': row, 'eye': ob, 'image': image, 'source_image': source,
            'exclusion': exclusion, 'unknown': unknown, 'visible_boundary': visible,
            'auxiliary_bindings': bindings}


def _anchor_mask(src, frame):
    mask, binding = _mask(src, frame['eye'].get('mask_path'), frame['image'].shape, 'anchor_mask')
    mask &= ~frame['exclusion']
    if int(mask.sum()) < MIN_COMMON_PIXELS:
        raise _InputFailure('anchor_mask_empty_or_insufficient')
    unknown = frame['unknown'].copy()
    edge = _boundary(mask)
    visible = frame['visible_boundary']
    if visible is not None:
        unknown |= edge & ~_dilate(visible)
    else:
        unknown |= edge
    return mask, unknown, binding


def _warp(mask, unknown, from_image, to_image, grid):
    if from_image.shape != to_image.shape:
        raise _InputFailure('source_image_pixel_grid_changed')
    try:
        flow = cv2.calcOpticalFlowFarneback(to_image, from_image, None, **FLOW)
        if flow is None or flow.shape != (*to_image.shape, 2) or not np.isfinite(flow).all():
            raise _InputFailure('nonfinite_optical_flow')
        mapx = grid[0] + flow[:, :, 0]
        mapy = grid[1] + flow[:, :, 1]
        new_mask = cv2.remap(mask.astype(np.uint8), mapx, mapy, cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        new_unknown = cv2.remap(unknown.astype(np.uint8), mapx, mapy, cv2.INTER_NEAREST,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=1) > 0
        return new_mask, new_unknown
    except cv2.error as exc:
        raise _InputFailure('optical_flow_failed', exc) from exc


def _merge_predictions(past, future, past_unknown, future_unknown, current_exclusion, current_unknown):
    past = np.asarray(past, bool) & ~current_exclusion
    future = np.asarray(future, bool) & ~current_exclusion
    union = int(np.count_nonzero(past | future))
    intersection = int(np.count_nonzero(past & future))
    iou = float(intersection / union) if union else 0.
    uncertain = (past ^ future) | past_unknown | future_unknown | current_unknown | current_exclusion
    common = past & future & ~uncertain
    count = int(np.count_nonzero(common))
    report = {'past_future_iou': iou, 'common_pixels': count,
              'past_pixels': int(past.sum()), 'future_pixels': int(future.sum()),
              'disagreement_pixels': int(np.count_nonzero(past ^ future))}
    if union == 0:
        return None, report, 'empty_past_and_future_predictions'
    if iou < MIN_IOU:
        return None, report, 'past_future_iou_below_threshold'
    if count < MIN_COMMON_PIXELS:
        return None, report, 'insufficient_common_pixels'
    edge = _boundary(common)
    near_uncertain = _dilate(uncertain)
    cut = uncertain | (edge & near_uncertain)
    visible = edge & ~_dilate(cut)
    return (common, visible, cut), report, None


def _augment_gradient_edges(image, common, visible, cut, current_unknown):
    """Use only image-supported, guarded consensus edges; never change the mask."""
    common = np.asarray(common, bool)
    temporal_visible = np.asarray(visible, bool)
    visible = np.zeros(common.shape, bool)
    cut = np.asarray(cut, bool).copy()
    original_cut = cut.copy()
    current_unknown = np.asarray(current_unknown, bool)
    supported = np.zeros(common.shape, bool)
    report = {'label': GRADIENT_LABEL, 'status': 'no_supported_segments',
              'conditional': True, 'correlated_with_current_image': True,
              'correlated_with_temporal_prediction': True,
              'target_boundary_verified': False, 'measured_pose': False,
              'canny_pixels': 0, 'near_consensus_pixels': 0, 'guarded_candidate_pixels': 0,
              'temporal_visible_pixels': int(temporal_visible.sum()),
              'temporal_only_demoted_pixels': int(temporal_visible.sum()),
              'supported_pixels': 0, 'new_visible_pixels': 0, 'relieved_unknown_cut_pixels': 0,
              'relieved_temporal_edge_pixels': 0,
              'relieved_disagreement_semantics': 'no_new_background_evidence; disagreement_remains_unclassified'}
    valid_grid = (common.ndim == 2 and common.size and temporal_visible.shape == common.shape and
                  cut.shape == common.shape and current_unknown.shape == common.shape)
    if valid_grid:
        edge = _boundary(common)
        cut |= edge
    if not valid_grid or image is None or image.shape != common.shape:
        report['status'] = 'source_pixel_grid_unavailable'
        return visible, cut, supported, report
    protected = current_unknown.copy()
    protected[[0, -1], :] = True
    protected[:, [0, -1]] = True
    try:
        canny = cv2.Canny(image, CANNY_LOW, CANNY_HIGH) > 0
        near = edge & _dilate(canny, 2 * GRADIENT_NEAR_RADIUS_PX + 1)
        guard = _dilate(protected, 2 * GRADIENT_UNKNOWN_GUARD_RADIUS_PX + 1)
        candidates = near & ~guard
        report['canny_pixels'] = int(canny.sum())
        report['near_consensus_pixels'] = int(near.sum())
        report['guarded_candidate_pixels'] = int(candidates.sum())
        if np.any(candidates):
            count, labels, stats, _ = cv2.connectedComponentsWithStats(
                candidates.astype(np.uint8), connectivity=8)
            keep = np.zeros(count, bool)
            keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= MIN_GRADIENT_SEGMENT_PIXELS
            supported = keep[labels]
        if np.any(supported):
            relief = _dilate(supported, 2 * GRADIENT_CUT_RELIEF_RADIUS_PX + 1)
            cleared = cut & relief & ~protected
            cut[cleared] = False
            report['new_visible_pixels'] = int(np.count_nonzero(supported & ~temporal_visible))
            report['temporal_only_demoted_pixels'] = int(np.count_nonzero(temporal_visible & ~supported))
            visible = supported.copy()
            report['supported_pixels'] = int(supported.sum())
            report['relieved_unknown_cut_pixels'] = int(np.count_nonzero(cleared & original_cut))
            report['relieved_temporal_edge_pixels'] = int(np.count_nonzero(cleared & ~original_cut))
            report['status'] = 'conditional_current_image_support'
    except cv2.error:
        report['status'] = 'current_image_gradient_unavailable'
    return visible, cut, supported, report


def _flow_predictions(frames, left, right, start_mask, start_unknown, end_mask, end_unknown):
    shape = frames[left]['image'].shape
    if any(frames[i]['image'].shape != shape for i in range(left, right + 1)):
        raise _InputFailure('source_image_pixel_grid_changed')
    y, x = np.indices(shape, dtype=np.float32)
    grid = (x, y)
    past = {left: (start_mask, start_unknown)}
    for i in range(left + 1, right):
        mask, unknown = _warp(*past[i - 1], frames[i - 1]['image'], frames[i]['image'], grid)
        past[i] = (mask & ~frames[i]['exclusion'], unknown | frames[i]['unknown'])
    future = {right: (end_mask, end_unknown)}
    for i in range(right - 1, left, -1):
        mask, unknown = _warp(*future[i + 1], frames[i + 1]['image'], frames[i]['image'], grid)
        future[i] = (mask & ~frames[i]['exclusion'], unknown | frames[i]['unknown'])
    return past, future


def _failure(event, reason, detail=None, **extra):
    event['status'] = 'unrepaired'
    event['reason'] = reason
    if detail:
        event['detail'] = str(detail)[:300]
    event.update(extra)


def _make_record(src, output, index, eye, event, frames, anchors, mask_bindings,
                 merged, gradient_support, metrics, devices, times):
    left, right = anchors
    base = 'exposure-%06d-eye%d' % (index, eye)
    files = {}
    for key, array in zip(('mask', 'visible_boundary', 'unknown_cut'), merged):
        files[key] = _write_png(output / (base + '-' + key.replace('_', '-') + '.png'), array)
    files['gradient_supported_boundary'] = _write_png(
        output / (base + '-gradient-supported-boundary.png'), gradient_support)
    files['gradient_supported_boundary'].update(label=GRADIENT_LABEL, conditional=True,
        correlated_with_current_image=True, correlated_with_temporal_prediction=True,
        target_boundary_verified=False, measured_pose=False, new_human_observation=False)
    current = frames[index]
    ob = current['eye']
    return {'index': int(index), 'eye': int(eye), **files,
            'anchor_indices': [int(left), int(right)],
            'anchor_times_s': [float(times[left]), float(times[right])],
            'anchor_time_basis': 'paired_source_host_timeline',
            'anchor_device_ns': [int(devices[left, eye]), int(devices[right, eye])],
            'anchor_masks': [mask_bindings[left], mask_bindings[right]],
            'anchor_source_images': [frames[left]['source_image'], frames[right]['source_image']],
            'source_image': current['source_image'], 'source_device_ns': int(devices[index, eye]),
            'source_time_s': float(times[index]), 'source_time_basis': 'paired_source_host_timeline',
            'paired_device_ns': [int(devices[index, 0]), int(devices[index, 1])],
            'paired_device_gap_ns': abs(int(devices[index, 1]) - int(devices[index, 0])),
            'right_minus_left_device_ns': int(devices[index, 1]) - int(devices[index, 0]),
            'eye_host_time_inferred': False,
            'original_mask': mask_bindings[index],
            'original_mask_valid': bool(ob['valid']) if isinstance(ob.get('valid'), (bool, np.bool_)) else None,
            'original_identity_reason': ob.get('identity_reason'),
            'original_validity_reason': ob.get('validity_reason'),
            'original_invalid_reason': ob.get('invalid_reason'),
            'original_mask_origin': ob.get('mask_origin'),
            'occluder_path': ob.get('occluder_path'),
            'marker_exclusion_path': ob.get('marker_exclusion_path'),
            'original_occluder_path': ob.get('occluder_path'),
            'original_marker_exclusion_path': ob.get('marker_exclusion_path'),
            'original_visible_boundary_path': ob.get('visible_boundary_path'),
            'original_unknown_cut_path': ob.get('unknown_cut_boundary_path'),
            'original_auxiliary_bindings': current['auxiliary_bindings'],
            'flow_input_images': [dict(index=i, device_ns=int(devices[i, eye]),
                                       **frames[i]['source_image']) for i in range(left, right + 1)],
            'past_future_iou': metrics['past_future_iou'],
            'agreement': metrics, 'gradient_evidence': metrics['current_image_gradient'],
            'trigger': list(event['triggers']),
            'user_slots': list(event['user_slots']), 'conditional': True,
            'uses_future_observations': True, 'new_human_observation': False,
            'visible_boundary_status': (GRADIENT_LABEL if np.any(gradient_support)
                                        else 'unknown_no_current_image_gradient'),
            'outside_agreement_status': 'unknown_not_background'}


def repair(src, out_dir, *, mask_issue_slots=None, max_gap_frames=6, max_span_s=.4):
    """Persist conditional mask alternatives and a source-bound audit manifest."""
    if (isinstance(max_gap_frames, bool) or not isinstance(max_gap_frames, (int, np.integer)) or
            not 1 <= int(max_gap_frames) <= MAX_GAP_FRAMES):
        raise ValueError('max_gap_frames must be between 1 and 6')
    try:
        span = float(max_span_s)
    except (TypeError, ValueError):
        raise ValueError('max_span_s must be greater than zero and at most 0.4') from None
    if not math.isfinite(span) or not 0. < span <= MAX_SPAN_S:
        raise ValueError('max_span_s must be greater than zero and at most 0.4')
    times, devices = _metadata(src)
    records, audit = _eye_records(src, len(times))
    slots, mappings, marked = _slot_mapping(src, mask_issue_slots, devices, times)
    triggers = _triggers(records, marked)
    try:
        index_path = str(Path(src.index_path).resolve())
        index_hash = src.proof[index_path]
    except (AttributeError, KeyError, OSError) as exc:
        raise ValueError('Source index has no established hash binding') from exc
    hashes = _code_hashes()
    output = _prepare_output(out_dir)
    repairs = []
    events = {}
    exposure_cache = {}
    for eye in (0, 1):
        eligible = _anchors(records, marked, eye)
        groups = {}
        for index, event in sorted(triggers[eye].items()):
            events[(index, eye)] = event
            event['source_time_s'] = float(times[index])
            event['source_time_basis'] = 'paired_source_host_timeline'
            event['source_device_ns'] = int(devices[index, eye])
            event['paired_device_gap_ns'] = abs(int(devices[index, 1]) - int(devices[index, 0]))
            if not records[index].get(eye):
                _failure(event, 'malformed_source_eye')
                continue
            past_index = bisect_left(eligible, index) - 1
            future_index = bisect_right(eligible, index)
            left = eligible[past_index] if past_index >= 0 else None
            right = eligible[future_index] if future_index < len(eligible) else None
            event['anchor_indices'] = [left, right]
            if left is None or right is None:
                _failure(event, 'no_valid_past_anchor' if left is None else 'no_valid_future_anchor')
                continue
            event['anchor_times_s'] = [float(times[left]), float(times[right])]
            event['anchor_time_basis'] = 'paired_source_host_timeline'
            event['anchor_device_ns'] = [int(devices[left, eye]), int(devices[right, eye])]
            gap = right - left - 1
            event['gap_frames'] = int(gap)
            event['span_s'] = float(times[right] - times[left])
            if gap > int(max_gap_frames):
                _failure(event, 'gap_frames_exceed_limit')
                continue
            if event['span_s'] > span + 1e-12:
                _failure(event, 'anchor_span_exceeds_limit')
                continue
            ob = records[index][eye]
            if not _valid_true(ob.get('valid')) and not _appearance_only(ob):
                _failure(event, 'target_invalid_not_appearance_only')
                continue
            if abs(int(devices[index, 1]) - int(devices[index, 0])) > MAX_STEREO_GAP_NS:
                _failure(event, 'stereo_device_gap_exceeds_5ms')
                continue
            groups.setdefault((left, right), []).append(index)
        for (left, right), targets in groups.items():
            try:
                frames = {i: _frame(src, i, eye, exposure_cache) for i in range(left, right + 1)}
                anchor_left, unknown_left, left_binding = _anchor_mask(src, frames[left])
                anchor_right, unknown_right, right_binding = _anchor_mask(src, frames[right])
                active, masks = [], {left: left_binding, right: right_binding}
                for index in targets:
                    event = events[(index, eye)]
                    camera = frames[index]['row'].get('camera')
                    if not isinstance(camera, dict) or not _valid_true(camera.get('valid')):
                        _failure(event, 'camera_reference_unavailable')
                        continue
                    try:
                        mask, binding = _mask(src, frames[index]['eye'].get('mask_path'),
                                              frames[index]['image'].shape, 'original_mask')
                        if not mask.any():
                            raise _InputFailure('original_mask_empty')
                        masks[index] = binding
                        active.append(index)
                    except _InputFailure as exc:
                        _failure(event, exc.reason, exc.detail)
                if not active:
                    continue
                past, future = _flow_predictions(frames, left, right, anchor_left, unknown_left,
                                                  anchor_right, unknown_right)
                for index in active:
                    event = events[(index, eye)]
                    merged, metrics, reason = _merge_predictions(
                        past[index][0], future[index][0], past[index][1], future[index][1],
                        frames[index]['exclusion'], frames[index]['unknown'])
                    event['agreement'] = metrics
                    if reason:
                        _failure(event, reason)
                        continue
                    visible, cut, gradient_support, gradient_report = _augment_gradient_edges(
                        frames[index]['image'], merged[0], merged[1], merged[2], frames[index]['unknown'])
                    merged = (merged[0], visible, cut)
                    metrics['current_image_gradient'] = gradient_report
                    try:
                        record = _make_record(src, output, index, eye, event, frames,
                                              (left, right), masks, merged, gradient_support,
                                              metrics, devices, times)
                    except (OSError, ValueError, cv2.error) as exc:
                        _failure(event, 'output_write_failed', exc)
                        continue
                    repairs.append(record)
                    event.update(status='repaired', reason=None, mask_sha256=record['mask']['sha256'])
            except _InputFailure as exc:
                for index in targets:
                    if events[(index, eye)]['status'] == 'unrepaired' and not events[(index, eye)].get('reason'):
                        _failure(events[(index, eye)], exc.reason, exc.detail)
    audit.extend(events[key] for key in sorted(events))
    status = 'complete'
    try:
        proof = src.final_check()
        if _code_hashes() != hashes:
            raise ValueError('repair implementation changed during execution')
        source_bindings = proof['sourceBindings']
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
        status = 'aborted_source_integrity'
        source_bindings = [dict(path=k, sha256=v) for k, v in sorted(src.proof.items())]
        for event in audit:
            if event.get('status') == 'repaired':
                event.update(status='withheld', reason='source_integrity_changed')
        audit.append({'status': 'aborted', 'reason': 'source_integrity_changed', 'detail': str(exc)[:300]})
        repairs = []
    repairs.sort(key=lambda r: (r['index'], r['eye']))
    manifest = {'schema': SCHEMA, 'status': status, 'clip': src.clip,
        'samplingIdentitySha256': src.sampling_identity, 'sourceIndexSha256': index_hash,
        'old_object_pose_inputs': False, 'old_object_validity_inputs': False,
        'sourceBindings': source_bindings, 'repairs': repairs, 'audit': audit,
        'maskIssueSlots': slots, 'maskIssueSlotMappings': mappings,
        'algorithm': {'name': 'bidirectional_consecutive_farneback_intersection',
            'flow': dict(FLOW), 'max_gap_frames': int(max_gap_frames), 'max_span_s': span,
            'min_iou': MIN_IOU, 'min_common_pixels': MIN_COMMON_PIXELS,
            'min_anchor_pixels': MIN_COMMON_PIXELS,
            'max_stereo_gap_ms': MAX_STEREO_GAP_NS / 1e6, 'max_image_pixels': MAX_IMAGE_PIXELS,
            'max_exposures': MAX_EXPOSURES, 'opencv_version': cv2.__version__,
            'slot_clock': 'one-based sparse equivalent of source_clock_30hz(src.times); nearest paired exposure',
            'nearest_tie_break': 'earlier_temporal_anchor',
            'source_time_basis': 'paired_source_host_timeline; per-eye host times not inferred',
            'device_offset_semantics': 'right-minus-left recorded device timestamps only, not a host timestamp',
            'mask_warp': 'target_to_previous_flow_backward_remap_nearest',
            'flow_image': 'opencv_decoded_grayscale_no_material_threshold',
            'mask_decoding': 'nonzero_grayscale_or_any_nonzero_color_channel; transparent_rgba_uses_alpha',
            'unknown_dilation_kernel_pixels': 3, 'output_format': 'binary_uint8_png',
            'visible_edge': 'guarded_current_image_gradient_near_consensus; temporal_only_edges_unknown',
            'current_image_gradient': {'label': GRADIENT_LABEL, 'canny_low': CANNY_LOW,
                'canny_high': CANNY_HIGH, 'near_consensus_radius_px': GRADIENT_NEAR_RADIUS_PX,
                'explicit_unknown_guard_radius_px': GRADIENT_UNKNOWN_GUARD_RADIUS_PX,
                'unknown_cut_relief_radius_px': GRADIENT_CUT_RELIEF_RADIUS_PX,
                'min_connected_segment_pixels': MIN_GRADIENT_SEGMENT_PIXELS,
                'conditional': True, 'correlated_with_current_image': True,
                'target_boundary_verified': False, 'measured_pose': False,
                'relieved_disagreement_semantics': 'no_new_background_evidence; disagreement_remains_unclassified'},
            'anchor_policy': 'same_eye_valid_true_and_not_manually_flagged',
            'trigger_policy': 'appearance_only_invalid_or_explicit_user_slot',
            'target_camera_reference_required': True,
            'identity_or_pose_truth_asserted': False},
        'codeHashes': hashes}
    manifest_path = output / 'manifest.json'
    manifest_hash = _write_json(manifest_path, manifest)
    reasons = Counter(event.get('reason') for event in audit if event.get('reason'))
    summary = {'status': status, 'clip': src.clip, 'triggered_count': len(events),
               'repaired_count': len(repairs), 'unrepaired_count': len(events) - len(repairs),
               'gradient_supported_pixels': sum(r['gradient_evidence']['supported_pixels'] for r in repairs),
               'reason_counts': dict(sorted(reasons.items())),
               'output_directory': str(output), 'manifest_sha256': manifest_hash}
    return str(manifest_path), summary
