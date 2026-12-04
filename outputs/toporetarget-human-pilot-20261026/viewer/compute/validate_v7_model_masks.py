"""Recheck target, mask, stereo and temporal evidence before an experimental V7 run."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

VIEWER = Path(__file__).resolve().parents[1]
ROOT = VIEWER.parents[2]
sys.path[:0] = [str(VIEWER / 'compute'), str(ROOT / 'code'), str(ROOT / 'scripts')]
from generic_cup_estimator import CupModel
from v7_model_guided_masks import CONFIG as MASK_CONFIG, _save_json, exposure_projection, project_initialization, rectified_row_overlap, temporal_mask_check
from v7_model_mask_binding import VALIDATION_SCHEMA, load_verified_masks
from v7_source_inputs import NoOldObjectRead, SourceInputs, digest, own_path
from v7_stereo_pointcloud import StereoCloud


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def decide(coverage, bad_seed, bad_model, bad_stereo, temporal_suspects, reviewed):
    failures = []
    if not coverage:
        failures.append('incomplete_bilateral_mask_coverage')
    if bad_seed:
        failures.append('selected_target_not_in_mask')
    if bad_model:
        failures.append('mask_model_projection_disagreement')
    if bad_stereo:
        failures.append('rectified_stereo_disagreement')
    if temporal_suspects:
        failures.append('two_sided_temporal_conflicts')
    if not reviewed:
        failures.append('insufficient_visual_sample_review')
    return ('needs_review' if failures else 'passed_for_v7_experiment'), failures


def run(manifest_path, review_path, output_path):
    manifest_path, review_path, output_path = map(Path, (manifest_path, review_path, output_path))
    if output_path.exists():
        raise FileExistsError(output_path)
    if output_path.parent.resolve() != manifest_path.parent.resolve():
        raise ValueError('Validation output must be alongside the model-mask manifest')
    started = time.monotonic()
    guard = NoOldObjectRead(output_path.parent)
    with guard:
        preliminary = _read(own_path(manifest_path))
        target_mode = preliminary['targetSelection']['mode']
        src = SourceInputs(preliminary['clip'], allow_target_mismatch=(target_mode == 'target-editor'))
        manifest, masks = load_verified_masks(src, manifest_path)
        review_file = own_path(review_path)
        review = _read(review_file)
        if (review.get('schema') != 'v7-model-mask-visual-review-v1' or
                review.get('status') != 'passed_sample_for_v7_experiment' or
                review.get('manifest_sha256') != digest(manifest_path) or
                review.get('reviewer') != 'assistant_visual_inspection_not_human_ground_truth'):
            raise ValueError('Visual review is not bound to this mask run')
        for artifact in review.get('reviewed_images', []):
            path = own_path(artifact['path'])
            if digest(path) != artifact.get('sha256'):
                raise ValueError('Visual-review image changed')
            src.proof[str(path)] = artifact['sha256']
        src.proof[str(review_file)] = digest(review_file)
        records = manifest['records']
        reviewed_indices = review.get('exposure_indices', [])
        reviewed = (len(set(reviewed_indices)) >= 10 and review.get('eyes_per_exposure') == 2 and
                    all(isinstance(i, int) and 0 <= i < len(records) for i in reviewed_indices) and
                    len(review.get('reviewed_images', [])) >= 2)
        row, source_eyes = src.exposure(0)
        image = cv2.imread(source_eyes[0]['source_image'])
        model = CupModel(src.shape, src.calibration, image.shape[1])
        stereo = StereoCloud(model, (image.shape[1], image.shape[0]))
        cv2.setNumThreads(1)
        bad_seed, bad_model, bad_stereo, overlaps, model_support, temporal = [], [], [], [], [], {}
        previous = {}
        for index, record in enumerate(records):
            row, eyes = src.exposure(index)
            images, pair = [], []
            projection = None
            for eye, source in enumerate(eyes):
                image = cv2.imread(source['source_image'])
                item = masks.get((index, eye))
                if image is None or item is None:
                    continue
                if projection is None:
                    projection = exposure_projection(model, row, eyes, manifest['targetSelection'], index)
                mask = item['mask'];pair.append(mask);images.append(image)
                _, silhouette, _ = project_initialization(model, projection, eye, image.shape[:2])
                x, y = record['eyes'][eye].get('positive', [-1, -1])
                if not (isinstance(x, int) and isinstance(y, int) and 0 <= x < mask.shape[1] and
                        0 <= y < mask.shape[0] and mask[y, x]):
                    bad_seed.append([index, eye])
                width = 2 * MASK_CONFIG['model_margin_px'] + 1
                region = cv2.dilate(silhouette.astype('uint8'), np.ones((width, width), dtype='uint8')) > 0
                support = float(np.count_nonzero(mask & region) / max(1, np.count_nonzero(mask)))
                model_support.append(support)
                if support < MASK_CONFIG['min_model_overlap']:
                    bad_model.append([index, eye])
                old = previous.get(eye)
                if old and index == old['index'] + 1 and 0 < row['time_s'] - old['time_s'] <= .2:
                    check = temporal_mask_check(old['image'], image, old['mask'], mask)
                    temporal[(index, eye)] = check
                previous[eye] = dict(index=index, time_s=row['time_s'], image=image, mask=mask)
            if len(pair) == 2:
                value = rectified_row_overlap(pair, stereo.maps)
                overlaps.append(value)
                if value is None or value < MASK_CONFIG['min_rectified_row_overlap']:
                    bad_stereo.append(index)
            else:
                bad_stereo.append(index)
        suspects = []
        for index in range(1, len(records) - 1):
            for eye in (0, 1):
                before = temporal.get((index, eye), {}).get('warped_mask_iou')
                after = temporal.get((index + 1, eye), {}).get('warped_mask_iou')
                if before is not None and after is not None and max(before, after) < .85:
                    suspects.append([index, eye])
        complete = (len(masks) == 2 * len(records) and all(r.get('eligible_for_v7') for r in records))
        status, failures = decide(complete, bad_seed, bad_model, bad_stereo, suspects, reviewed)
        fit_reasons = {}
        for record in records:
            reason = str((record.get('stereo', {}).get('conditional_model_surface') or {}).get('reason'))
            fit_reasons[reason] = fit_reasons.get(reason, 0) + 1
        evidence = src.final_check()
        result = dict(schema=VALIDATION_SCHEMA, status=status, failures=failures,
            manifestPath=str(manifest_path.resolve()), manifestSha256=digest(manifest_path),
            samplingIdentitySha256=src.sampling_identity, targetRevision=src.revision,
            sourceExposureCount=len(records), maskEyeCount=len(masks), bilateralCoverageComplete=complete,
            sourceProofCount=evidence['source_count'], selectedSeedFailures=bad_seed,
            modelProjectionFailures=bad_model, minModelOverlap=min(model_support, default=None),
            stereoFailures=bad_stereo, minRectifiedRowOverlap=min(overlaps, default=None),
            temporalChecks=len(temporal), temporalDoubleConflicts=suspects,
            temporalRecoveryCount=manifest.get('temporalRecoveryCount', 0),
            conditionalStereoSurfaceFitReasons=fit_reasons,
            visualReviewPath=str(review_file), visualReviewSha256=digest(review_file),
            visuallyReviewedExposureIndices=reviewed_indices,
            independentGroundTruth=False, calibratedProbability=False, retargetingQualified=False,
            noV6ObjectPoseInputs=True, noWebOrNode04Change=True,
            qualification='Mask evidence passed bounded checks for a V7 experiment; all checks share source imagery or model and do not certify true mask boundary or 3D accuracy.',
            validatorCodeSha256=digest(Path(__file__)),
            validationCodeHashes={p.name:digest(p) for p in (VIEWER/'compute'/'v7_model_mask_binding.py',
                VIEWER/'compute'/'v7_model_guided_masks.py',VIEWER/'compute'/'v7_source_inputs.py',
                VIEWER/'compute'/'v7_stereo_pointcloud.py',VIEWER/'compute'/'generic_cup_estimator.py')},
            runtimeSeconds=time.monotonic() - started)
        _save_json(output_path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--visual-review', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.manifest, args.visual_review, args.output)
    print(json.dumps({key: result[key] for key in ('status', 'failures', 'sourceExposureCount',
          'maskEyeCount', 'minRectifiedRowOverlap', 'temporalDoubleConflicts', 'runtimeSeconds')}), flush=True)
    if result['status'] != 'passed_for_v7_experiment':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
