"""Two-sided mask recovery using source images and checked model-mask anchors.

The output never changes an input mask. A propagated mask is conditional and
is not a new observation. Temporal agreement is not independent ground truth.
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import argparse
import copy
import json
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
from generic_cup_estimator import CupModel
from v7_model_guided_masks import _boundary, _exclusion, _save_json, _save_mask, geometry_expansion
from v7_model_guided_masks import exposure_projection, project_initialization, projection_support, stereo_mask_agreement
from v7_source_inputs import NoOldObjectRead, SourceInputs, digest, own_path
from v7_stereo_pointcloud import StereoCloud, fit_cup
from v7_temporal_mask_repair import _InputFailure, _merge_predictions, _warp

SCHEMA = 'v7-model-temporal-mask-v1'
CONFIG = dict(suspect_two_sided_iou=.85, minimum_anchor_outer_iou=.85,
              minimum_past_future_iou=.80, minimum_current_iou=.85,
              minimum_replacement_improvement=.10, minimum_model_overlap=.60,
              max_gap_frames=6, max_gap_s=.4, minimum_pixels=80,
              minimum_stereo_row_overlap=.45, max_wall_seconds=180.,
              boundary_min_row_overlap=.75, boundary_min_width_agreement=.75)


def iou(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if a.shape != b.shape:
        raise ValueError('Mask comparison pixel grids differ')
    return float(np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b)))


def choose_mask(current, raw, consensus, *, raw_valid, risk, past_future_iou, positive, silhouette):
    if consensus is None or past_future_iou < CONFIG['minimum_past_future_iou']:
        return None, {'status': 'unknown', 'reason': 'two_sided_predictions_disagree'}
    if int(np.count_nonzero(consensus)) < CONFIG['minimum_pixels']:
        return None, {'status': 'unknown', 'reason': 'insufficient_two_sided_support'}
    current_iou = iou(current, consensus) if current is not None else None
    raw_iou = iou(raw, consensus) if raw is not None else None
    result = dict(current_to_consensus_iou=current_iou, raw_to_consensus_iou=raw_iou,
                  past_future_iou=float(past_future_iou), independent_ground_truth=False)
    if current is not None and (not risk or current_iou >= CONFIG['minimum_current_iou']):
        return current, dict(result, status='current_kept', reason=None, conditional=False)
    if raw_valid and raw is not None:
        x, y = positive
        area = int(np.count_nonzero(raw))
        model_region = cv2.dilate(silhouette.astype('uint8'), np.ones((13, 13), dtype='uint8')) > 0
        model_support = float(np.count_nonzero(raw & model_region) / max(1, area))
        result['raw_model_overlap'] = model_support
        if (0 <= y < raw.shape[0] and 0 <= x < raw.shape[1] and raw[y, x] and
                area >= CONFIG['minimum_pixels'] and model_support >= CONFIG['minimum_model_overlap'] and
                raw_iou >= CONFIG['minimum_current_iou'] and
                (current_iou is None or raw_iou - current_iou >= CONFIG['minimum_replacement_improvement'])):
            return raw, dict(result, status='current_source_temporally_selected', reason=None, conditional=True)
    return consensus, dict(result, status='two_sided_conditional_mask', reason=None, conditional=True)


def suspicion_reason(record, eye):
    item = record['eyes'][eye]
    if item.get('status') != 'candidate' or not record.get('eligible_for_v7'):
        return 'current_stereo_mask_unavailable'
    partner = record['eyes'][1 - eye]
    if geometry_expansion(item.get('model_projection_support') or {},
                          partner.get('model_projection_support'), record.get('stereo')):
        return 'model_or_stereo_indicates_excess_foreground'
    before = (item.get('previous_temporal_check') or {}).get('warped_mask_iou')
    after = (item.get('next_temporal_check') or {}).get('warped_mask_iou')
    if before is not None and after is not None and max(before, after) < CONFIG['suspect_two_sided_iou']:
        return 'disagrees_with_both_temporal_neighbors'
    return None


def suspicious(record, eye):
    return suspicion_reason(record, eye) is not None


def boundary_stereo_available(record):
    """Nominate a same-exposure pair for verification when time bracketing is impossible."""
    stereo = record['stereo']
    return (record.get('eligible_for_v7') is True and stereo.get('status') == 'supported' and
            bool(stereo.get('cloud')) and
            (stereo.get('rectified_row_overlap') or 0.) >= CONFIG['boundary_min_row_overlap'] and
            (stereo.get('rectified_width_agreement') or 0.) >= CONFIG['boundary_min_width_agreement'] and
            all(eye.get('status') == 'candidate' and not eye.get('uses_future_observations')
                for eye in record['eyes']))


def _bound_mask(binding, expected_dir, shape=None):
    if not isinstance(binding, dict):
        raise ValueError('Mask artifact binding missing')
    path = own_path(binding['path'])
    if not _data_root.within(path, expected_dir) or digest(path) != binding.get('sha256'):
        raise ValueError('Mask artifact changed or escaped its source run')
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None or (shape is not None and image.shape != shape):
        raise ValueError('Mask artifact is unreadable or mismatched')
    return image > 0


def _source_frame(src, index, eye, cache):
    if index not in cache:
        cache[index] = src.exposure(index)
    row, eyes = cache[index]
    item = eyes[eye]
    image = cv2.imread(item['source_image'], cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError('Temporal source image unavailable')
    return row, item, image, _exclusion(item, image.shape)


def _groups(indices):
    result = []
    for index in sorted(indices):
        if not result or index != result[-1][-1] + 1:
            result.append([index])
        else:
            result[-1].append(index)
    return result


def _anchors_supported(records, left, right, eye):
    for index, outer_key in ((left, 'previous_temporal_check'), (right, 'next_temporal_check')):
        row, item = records[index], records[index]['eyes'][eye]
        if not row.get('eligible_for_v7') or item.get('status') != 'candidate':
            return False
        value = (item.get(outer_key) or {}).get('warped_mask_iou')
        if value is not None and value < CONFIG['minimum_anchor_outer_iou']:
            return False
    return True


def _predict_interval(src, records, base_dir, left, right, eye, cache):
    if right - left - 1 > CONFIG['max_gap_frames'] or src.times[right] - src.times[left] > CONFIG['max_gap_s']:
        return {}, 'gap_exceeds_bounded_temporal_limits'
    if not _anchors_supported(records, left, right, eye):
        return {}, 'anchor_mask_not_supported'
    frames = {}
    for index in range(left, right + 1):
        row, source_eye, image, exclusion = _source_frame(src, index, eye, cache)
        frames[index] = dict(row=row, eye=source_eye, image=image, exclusion=exclusion)
    shape = frames[left]['image'].shape
    if any(value['image'].shape != shape for value in frames.values()):
        return {}, 'source_image_grid_changed'
    left_mask = _bound_mask(records[left]['eyes'][eye]['mask'], base_dir, shape)
    right_mask = _bound_mask(records[right]['eyes'][eye]['mask'], base_dir, shape)
    left_unknown = _bound_mask(records[left]['eyes'][eye]['unknown_cut_boundary'], base_dir, shape)
    right_unknown = _bound_mask(records[right]['eyes'][eye]['unknown_cut_boundary'], base_dir, shape)
    left_unknown |= frames[left]['exclusion'];right_unknown |= frames[right]['exclusion']
    yy, xx = np.indices(shape, dtype=np.float32);grid = (xx, yy)
    forward, backward = {}, {}
    current, unknown = left_mask, left_unknown
    for index in range(left + 1, right):
        current, unknown = _warp(current, unknown, frames[index - 1]['image'], frames[index]['image'], grid)
        forward[index] = (current, unknown)
    current, unknown = right_mask, right_unknown
    for index in range(right - 1, left, -1):
        current, unknown = _warp(current, unknown, frames[index + 1]['image'], frames[index]['image'], grid)
        backward[index] = (current, unknown)
    output = {}
    for index in range(left + 1, right):
        past, past_unknown = forward[index];future, future_unknown = backward[index]
        exclusion = frames[index]['exclusion']
        merged, metrics, reason = _merge_predictions(past, future, past_unknown, future_unknown,
                                                     exclusion, exclusion)
        if reason:
            output[index] = dict(mask=None, metrics=metrics, reason=reason)
        else:
            output[index] = dict(mask=merged[0], metrics=metrics, reason=None)
    return output, None


def _make_output_parent(value):
    target = Path(value)
    parent = target.parent.resolve(strict=True)
    if not _data_root.within(parent, ROOT.resolve()) or target.exists():
        raise ValueError('Temporal output must be a new project directory')
    target = parent / target.name
    target.mkdir()
    return target


def run(base_manifest, output_dir, *, diagnostic_indices=()):
    base_path = own_path(base_manifest)
    base = json.loads(base_path.read_text(encoding='utf8'))
    if base.get('schema') != 'v7-model-guided-mask-v1' or base.get('status') != 'complete':
        raise ValueError('A complete model-mask source run is required')
    output_dir = _make_output_parent(output_dir)
    if shutil.disk_usage(ROOT).free < 10 * 1024**3:
        raise ValueError('Active drive must retain 10 GiB')
    started = time.monotonic()
    cv2.setNumThreads(1)
    guard = NoOldObjectRead(output_dir)
    with guard:
        mode = base['targetSelection']['mode']
        src = SourceInputs(base['clip'], allow_target_mismatch=(mode == 'target-editor'))
        if (base.get('samplingIdentitySha256') != src.sampling_identity or
                base.get('sourceIndexSha256') != digest(src.index_path) or
                base.get('targetRevision') != src.revision or base.get('sourceTargetRevision') != src.source_revision or
                base.get('old_object_pose_inputs') is not False or
                base.get('requestedIndices') != list(range(len(src.rows)))):
            raise ValueError('Model-mask recording, target or scope differs')
        code = VIEWER / 'compute'
        for name, expected in base.get('codeHashes', {}).items():
            if Path(name).name != name or not (code / name).is_file() or digest(code / name) != expected:
                raise ValueError('Model-mask producer implementation changed')
        for binding in base['sourceBindings']:
            path = own_path(binding['path'])
            if digest(path) != binding['sha256']:
                raise ValueError('Model-mask source evidence changed')
            src.proof[str(path)] = binding['sha256']
        src.proof[str(base_path)] = digest(base_path)
        records = copy.deepcopy(base['records'])
        if len(records) != len(src.rows) or any(record['index'] != i for i, record in enumerate(records)):
            raise ValueError('Model-mask exposure indexing differs')
        base_dir = base_path.parent.resolve()
        for row in records:
            for eye in row['eyes']:
                if eye.get('status') == 'candidate':
                    for key in ('mask', 'visible_boundary', 'unknown_cut_boundary'):
                        _bound_mask(eye[key], base_dir)
            cloud = row['stereo'].get('cloud')
            if cloud:
                path = own_path(cloud['path'])
                if not _data_root.within(path, base_dir) or digest(path) != cloud['sha256']:
                    raise ValueError('Model-mask cloud changed')
        suspects = {eye: {} for eye in (0, 1)}
        for record in records:
            for eye in suspects:
                reason = suspicion_reason(record, eye)
                if reason:
                    suspects[eye][record['index']] = reason
                    record['eyes'][eye]['temporal_suspicion_reason'] = reason
        diagnostic = set(int(i) for i in diagnostic_indices)
        if any(i < 0 or i >= len(records) for i in diagnostic):
            raise ValueError('Diagnostic exposure index outside recording')
        cache, overrides, checks = {}, {}, []
        first, source_eyes = src.exposure(0)
        image = cv2.imread(source_eyes[0]['source_image'])
        model = CupModel(src.shape, src.calibration, image.shape[1])
        stereo = StereoCloud(model, (image.shape[1], image.shape[0]))
        for eye in (0, 1):
            for group in _groups(set(suspects[eye]) | diagnostic):
                if time.monotonic() - started > CONFIG['max_wall_seconds']:
                    raise TimeoutError('Finite temporal-mask wall-time cap exceeded')
                first_idx, last_idx = group[0], group[-1]
                left, right = first_idx - 1, last_idx + 1
                event = dict(eye=eye, indices=group, left_anchor=left, right_anchor=right,
                             uses_future_observations=True, independent_ground_truth=False,
                             suspicion_reasons={str(i):suspects[eye][i] for i in group if i in suspects[eye]})
                if left < 0 or right >= len(records):
                    nominated = []
                    for index in group:
                        if index not in suspects[eye]:
                            continue
                        record = records[index]
                        if boundary_stereo_available(record):
                            record['boundary_mask_requires_stereo'] = True
                            nominated.append(index)
                        else:
                            overrides[(index, eye)] = None
                    event.update(status='deferred_to_same_exposure_stereo' if nominated else 'unknown',
                                 reason='two_sided_anchors_unavailable', uses_future_observations=False,
                                 same_exposure_stereo_indices=nominated)
                    checks.append(event)
                    continue
                try:
                    predictions, reason = _predict_interval(src, records, base_dir, left, right, eye, cache)
                except (OSError, ValueError, TypeError, cv2.error, RuntimeError, _InputFailure) as exc:
                    predictions, reason = {}, 'temporal_prediction_failed:' + str(exc)
                if reason:
                    event.update(status='unknown', reason=reason)
                    checks.append(event)
                    for index in group:
                        if index in suspects[eye]: overrides[(index, eye)] = None
                    continue
                event.update(status='evaluated', per_frame=[])
                for index in group:
                    prediction = predictions[index]
                    row, source_eye, image, exclusion = _source_frame(src, index, eye, cache)
                    current_binding = records[index]['eyes'][eye].get('mask')
                    current = _bound_mask(current_binding, base_dir, image.shape) if current_binding else None
                    raw = cv2.imread(source_eye['mask_path'], cv2.IMREAD_GRAYSCALE) if source_eye.get('mask_path') else None
                    raw = (raw > 0) & ~exclusion if raw is not None else None
                    try:
                        _, stereo_eyes = src.exposure(index)
                        projection = exposure_projection(model, row, stereo_eyes, base['targetSelection'], index)
                        positive, silhouette, _ = project_initialization(model, projection, eye, image.shape)
                    except (ValueError, TypeError, cv2.error) as exc:
                        event['per_frame'].append(dict(index=index, eye=eye, status='unknown',
                                                       reason='model_check_unavailable:' + str(exc)))
                        if index in suspects[eye]: overrides[(index, eye)] = None
                        continue
                    consensus = prediction['mask']
                    diagnostic_conflict = (index in diagnostic and current is not None and consensus is not None and
                                           prediction['metrics']['past_future_iou'] >= CONFIG['minimum_past_future_iou'] and
                                           iou(current, consensus) < CONFIG['minimum_current_iou'])
                    reason = suspects[eye].get(index)
                    risk = index in suspects[eye] or diagnostic_conflict
                    selected, report = choose_mask(current, raw, consensus,
                        raw_valid=bool(source_eye.get('valid')), risk=risk,
                        past_future_iou=prediction['metrics']['past_future_iou'], positive=positive, silhouette=silhouette)
                    if (reason == 'model_or_stereo_indicates_excess_foreground' and
                            report['status'] == 'current_kept'):
                        # Agreement with adjacent masks cannot confirm the added region
                        # when geometry independently identifies excess foreground.
                        selected = None
                        report.update(status='unknown', reason='temporal_agreement_does_not_resolve_expansion')
                    report.update(index=index, eye=eye, anchor_indices=[left, right],
                                  new_human_observation=False, uses_future_observations=True,
                                  temporal_mask_is_ground_truth=False, diagnostic_conflict=diagnostic_conflict)
                    event['per_frame'].append(report)
                    if risk and report['status'] not in ('current_kept', 'unknown'):
                        visible, unknown = _boundary(selected, exclusion)
                        prefix = output_dir / f'{index:05d}-eye{eye}'
                        overrides[(index, eye)] = dict(mask=_save_mask(prefix.with_name(prefix.name + '-mask.png'), selected),
                            visible_boundary=_save_mask(prefix.with_name(prefix.name + '-visible.png'), visible),
                            unknown_cut_boundary=_save_mask(prefix.with_name(prefix.name + '-unknown-cut.png'), unknown),
                            temporal_recovery=report)
                    elif risk and report['status'] == 'unknown':
                        overrides[(index, eye)] = None
                checks.append(event)
        changed_indices = set()
        for (index, eye), value in overrides.items():
            if value is None:
                records[index]['eligible_for_v7'] = False
                records[index]['stereo'] = dict(status='unknown', reason='temporal_mask_recovery_unavailable')
                continue
            records[index]['eyes'][eye].update(value)
            records[index]['eyes'][eye]['mask_origin'] = value['temporal_recovery']['status']
            records[index]['eyes'][eye]['conditional'] = True
            records[index]['eyes'][eye]['uses_future_observations'] = True
            changed_indices.add(index)
        blocked_indices = {index for (index, _), value in overrides.items() if value is None}
        for index in sorted(changed_indices - blocked_indices):
            row, eyes = src.exposure(index)
            changed = records[index]
            device_delta_ms = abs(int(eyes[0]['device_ns'])-int(eyes[1]['device_ns']))/1e6
            if device_delta_ms > 5. or any(eye.get('status') != 'candidate' for eye in changed['eyes']):
                changed['eligible_for_v7'] = False
                changed['stereo'] = dict(status='unknown', reason='temporal_output_same_exposure_pair_unavailable',
                                         device_delta_ms=device_delta_ms)
                continue
            images = [cv2.imread(e['source_image']) for e in eyes]
            selected_masks = []
            for eye, image in enumerate(images):
                binding = changed['eyes'][eye]['mask']
                path = own_path(binding['path'])
                allowed = _data_root.within(path, base_dir) or _data_root.within(path, output_dir)
                if not allowed or digest(path) != binding['sha256']:
                    raise ValueError('Temporal output mask changed')
                mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                if mask is None or mask.shape != image.shape[:2]:
                    raise ValueError('Temporal output mask pixel grid differs')
                selected_masks.append(mask > 0)
            pair = stereo_mask_agreement(selected_masks, stereo.maps)
            row_overlap = pair.get('rectified_row_overlap')
            if row_overlap is None or row_overlap < CONFIG['minimum_stereo_row_overlap']:
                changed['eligible_for_v7'] = False
                changed['stereo'] = dict(status='unknown', reason='temporal_output_stereo_disagreement',
                                         rectified_row_overlap=row_overlap)
                continue
            try:
                projection = exposure_projection(model, row, eyes, base['targetSelection'], index)
                shape_support = [projection_support(mask, project_initialization(model, projection, eye, mask.shape)[1])
                                 for eye, mask in enumerate(selected_masks)]
            except (ValueError, TypeError, cv2.error):
                changed['eligible_for_v7'] = False
                changed['stereo'] = dict(pair, status='unknown', reason='temporal_output_model_projection_unavailable')
                continue
            for eye, support in enumerate(shape_support):
                changed['eyes'][eye]['model_projection_support'] = support
            if any(geometry_expansion(shape_support[eye], shape_support[1 - eye], pair) for eye in (0, 1)):
                changed['eligible_for_v7'] = False
                changed['stereo'] = dict(pair, status='unknown', reason='temporal_output_excess_foreground')
                continue
            corrected = [dict(e, mask_path=changed['eyes'][eye]['mask']['path'], valid=True)
                         for eye, e in enumerate(eyes)]
            cloud, cloud_report = stereo.reconstruct(corrected, row['camera'])
            report = dict(pair, status='supported',
                          device_delta_ms=device_delta_ms,
                          source_cloud=cloud_report, independent_ground_truth=False,
                          model_projection_is_ground_truth=False, temporal_mask_conditioned=True)
            if cloud is not None:
                try:
                    _, fit_report = fit_cup(cloud, model, (row['center_reference_m'], row['axis_reference']))
                except (ValueError, TypeError, np.linalg.LinAlgError, FloatingPointError) as exc:
                    fit_report = dict(reason='model_surface_check_unavailable', detail=str(exc), conditional=True)
                report['conditional_model_surface'] = fit_report
                cloud_path = output_dir / f'{index:05d}-stereo-cloud.npz'
                np.savez_compressed(cloud_path, points=cloud,
                                    report_json=np.array(json.dumps(cloud_report, allow_nan=False)))
                report['cloud'] = dict(path=str(cloud_path.resolve()), sha256=digest(cloud_path))
            changed['stereo'] = report
            changed['eligible_for_v7'] = True
        proof = src.final_check()
        receipt = dict(base, schema=SCHEMA, baseManifest=dict(path=str(base_path), sha256=digest(base_path)),
                       records=records, supportedExposureCount=sum(r['eligible_for_v7'] for r in records),
                       temporalConfig=CONFIG, temporalChecks=checks,
                       temporalCodeHashes={p.name: digest(p) for p in (Path(__file__),
                           VIEWER / 'compute' / 'v7_temporal_mask_repair.py')},
                       temporalRecoveryCount=sum(v is not None for v in overrides.values()),
                       temporalUnknownCount=sum(v is None for v in overrides.values()),
                       sourceBindings=proof['sourceBindings'], visualReview='not_yet_performed',
                       temporalRuntimeSeconds=time.monotonic() - started,
                       qualification='Current and temporally conditioned masks are estimates, not independent truth')
        path = output_dir / 'model-mask-joint-manifest.json'
        _save_json(path, receipt)
    return path, dict(suspected=sum(map(len, suspects.values())), recovered=receipt['temporalRecoveryCount'],
                      unknown=receipt['temporalUnknownCount'], supported=receipt['supportedExposureCount'],
                      runtime_seconds=time.monotonic() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--diagnostic-indices', type=int, nargs='*', default=[])
    args = parser.parse_args()
    path, summary = run(args.manifest, args.output_dir, diagnostic_indices=args.diagnostic_indices)
    print(json.dumps(dict(manifest=str(path), **summary), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
