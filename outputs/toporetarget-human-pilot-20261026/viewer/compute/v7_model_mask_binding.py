"""Verify V7 model-guided masks before using them as source observations."""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import json
from pathlib import Path
import cv2
import numpy as np

from v7_source_inputs import V, digest, own_path

SCHEMA = 'v7-model-temporal-mask-v1'
VALIDATION_SCHEMA = 'v7-model-mask-validation-v1'


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def _artifact(binding, directories, shape, src, *, mask=True):
    if not isinstance(binding, dict) or not binding.get('path') or not binding.get('sha256'):
        raise ValueError('Missing derived-mask artifact binding')
    path = own_path(binding['path'])
    if not any(_data_root.within(path, folder) for folder in directories) or digest(path) != binding['sha256']:
        raise ValueError('Derived-mask artifact changed or is outside its versions')
    src.proof[str(path)] = binding['sha256']
    if not mask:
        return path
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape != shape or not set(np.unique(image)).issubset({0, 255}):
        raise ValueError('Derived mask is not binary or does not match the source image')
    return image > 0


def load_verified_masks(src, manifest_path):
    path = own_path(manifest_path)
    manifest = _read(path)
    if (manifest.get('schema') != SCHEMA or manifest.get('status') != 'complete' or
            manifest.get('clip') != src.clip or manifest.get('old_object_pose_inputs') is not False or
            manifest.get('samplingIdentitySha256') != src.sampling_identity or
            manifest.get('sourceIndexSha256') != digest(src.index_path) or
            manifest.get('targetRevision') != src.revision or
            manifest.get('sourceTargetRevision') != src.source_revision or
            manifest.get('fixedDimensionsMeters') != src.shape or
            manifest.get('requestedIndices') != list(range(len(src.rows)))):
        raise ValueError('Model-mask clip, target, sampling, source or complete scope differs')
    base_binding = manifest.get('baseManifest') or {}
    base = own_path(base_binding.get('path', ''))
    if digest(base) != base_binding.get('sha256'):
        raise ValueError('Base model-mask manifest changed')
    directories = (path.parent.resolve(), base.parent.resolve())
    for group in ('codeHashes', 'temporalCodeHashes'):
        hashes = manifest.get(group)
        if not isinstance(hashes, dict) or not hashes:
            raise ValueError('Model-mask code provenance missing')
        for name, expected in hashes.items():
            code = V / 'compute' / name
            if Path(name).name != name or not code.is_file() or digest(code) != expected:
                raise ValueError('Model-mask producer code changed: ' + name)
    for item in manifest.get('sourceBindings', []):
        source = own_path(item['path'])
        if digest(source) != item['sha256']:
            raise ValueError('Model-mask source binding changed')
        src.proof[str(source)] = item['sha256']
    records = manifest.get('records')
    if not isinstance(records, list) or len(records) != len(src.rows):
        raise ValueError('Model-mask exposure count differs')
    verified = {}
    for index, record in enumerate(records):
        row, original = src.exposure(index)
        if (record.get('index') != index or abs(float(record['time_s']) - float(row['time_s'])) > 1e-6 or
                len(record.get('eyes', [])) != 2):
            raise ValueError('Model-mask exposure clock or eye count differs')
        for eye, (entry, source) in enumerate(zip(record['eyes'], original)):
            source_path = own_path(source['source_image'])
            if (entry.get('eye') != eye or str(source_path) != str(_data_root.resolve(entry.get('source_image', '')).resolve()) or
                    entry.get('source_image_sha256') != digest(source_path) or
                    int(entry.get('source_device_ns', -1)) != int(source['device_ns'])):
                raise ValueError('Model-mask source eye does not match recorded exposure')
            if source.get('mask_path'):
                old_mask = own_path(source['mask_path'])
                if (str(old_mask) != str(_data_root.resolve(entry.get('original_mask_path', '')).resolve()) or
                        digest(old_mask) != entry.get('original_mask_sha256')):
                    raise ValueError('Model-mask original source mask differs')
            if entry.get('status') != 'candidate':
                if record.get('eligible_for_v7'):
                    raise ValueError('A source eye without a candidate cannot be V7 eligible')
                continue
            image = cv2.imread(str(source_path))
            if image is None:
                raise ValueError('Model-mask source image is unreadable')
            mask = _artifact(entry.get('mask'), directories, image.shape[:2], src)
            visible = _artifact(entry.get('visible_boundary'), directories, image.shape[:2], src)
            unknown = _artifact(entry.get('unknown_cut_boundary'), directories, image.shape[:2], src)
            if not mask.any() or np.any(visible & ~mask) or np.any(visible & unknown):
                raise ValueError('Model-mask foreground or visibility contract failed')
            verified[(index, eye)] = dict(mask=mask, visible=visible, unknown=unknown)
        cloud_binding = (record.get('stereo') or {}).get('cloud')
        if cloud_binding:
            cloud_path = _artifact(cloud_binding, directories, None, src, mask=False)
            with np.load(cloud_path, allow_pickle=False) as z:
                if set(z.files) != {'points', 'report_json'}:
                    raise ValueError('Stereo cloud contains non-raw data')
                points = np.asarray(z['points'])
                report = json.loads(str(z['report_json'].item()))
                if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all() or
                        report.get('point_count') != len(points)):
                    raise ValueError('Stereo cloud data or count differs')
    src.proof[str(path)] = digest(path)
    src.proof[str(base)] = digest(base)
    return manifest, verified


def bind_model_masks(src, manifest_path, validation_path):
    manifest, verified = load_verified_masks(src, manifest_path)
    path = own_path(manifest_path)
    validation_file = own_path(validation_path)
    validation = _read(validation_file)
    if (validation.get('schema') != VALIDATION_SCHEMA or validation.get('status') != 'passed_for_v7_experiment' or
            validation.get('manifestSha256') != digest(path) or
            validation.get('samplingIdentitySha256') != src.sampling_identity or
            validation.get('targetRevision') != src.revision or
            validation.get('sourceExposureCount') != len(src.rows) or validation.get('maskEyeCount') != 2 * len(src.rows) or
            validation.get('bilateralCoverageComplete') is not True or validation.get('failures') != [] or
            any(validation.get(key) != [] for key in ('selectedSeedFailures', 'modelProjectionFailures',
                                                       'stereoFailures', 'temporalDoubleConflicts')) or
            validation.get('independentGroundTruth') is not False or
            validation.get('retargetingQualified') is not False):
        raise ValueError('Model-mask validation is missing, stale or not approved for this experiment')
    validator = V / 'compute' / 'validate_v7_model_masks.py'
    if not validator.is_file() or validation.get('validatorCodeSha256') != digest(validator):
        raise ValueError('Model-mask validation implementation changed')
    dependencies = validation.get('validationCodeHashes')
    required = {'v7_model_mask_binding.py','v7_model_guided_masks.py','v7_source_inputs.py',
                'v7_stereo_pointcloud.py','generic_cup_estimator.py'}
    if not isinstance(dependencies,dict) or set(dependencies)!=required:
        raise ValueError('Model-mask validation dependency provenance missing')
    for name,expected in dependencies.items():
        code=V/'compute'/name
        if not code.is_file() or digest(code)!=expected:
            raise ValueError('Model-mask validation dependency changed: '+name)
    review_file = own_path(validation.get('visualReviewPath', ''))
    review = _read(review_file)
    if (digest(review_file) != validation.get('visualReviewSha256') or
            review.get('schema') != 'v7-model-mask-visual-review-v1' or
            review.get('status') != 'passed_sample_for_v7_experiment' or
            review.get('manifest_sha256') != digest(path) or
            review.get('reviewer') != 'assistant_visual_inspection_not_human_ground_truth' or
            review.get('eyes_per_exposure') != 2 or len(review.get('reviewed_images', [])) < 2 or
            review.get('exposure_indices') != validation.get('visuallyReviewedExposureIndices') or
            len(set(review.get('exposure_indices', []))) < min(10, len(src.rows)) or
            any(not isinstance(i,int) or isinstance(i,bool) or not 0 <= i < len(src.rows)
                for i in review.get('exposure_indices', []))):
        raise ValueError('Model-mask visual review is missing or stale')
    for artifact in review.get('reviewed_images', []):
        image = own_path(artifact['path'])
        if digest(image) != artifact.get('sha256'):
            raise ValueError('Model-mask visual review image changed')
        src.proof[str(image)] = artifact['sha256']
    src.proof[str(review_file)] = digest(review_file)
    src.proof[str(validation_file)] = digest(validation_file)
    return {row['index']: row for row in manifest['records']}, dict(
        path=str(path), sha256=digest(path), validation_path=str(validation_file),
        validation_sha256=digest(validation_file), schema=manifest['schema'],
        supported_exposures=manifest['supportedExposureCount'],
        target_mode=manifest['targetSelection']['mode'], mask_observation='algorithm_generated_not_human_annotation',
        independent_ground_truth=False, retargeting_qualified=False, verified_eye_masks=len(verified))


def model_mask_eyes(eyes, record):
    result = []
    for original in sorted(eyes, key=lambda x: x['eye']):
        eye = dict(original)
        item = record['eyes'][eye['eye']]
        if not record.get('eligible_for_v7') or item.get('status') != 'candidate':
            eye.update(valid=False, identity_reason='validated_model_mask_unavailable', mask_path=None,
                       visible_boundary_path=None, unknown_cut_boundary_path=None, known_background_path=None)
        else:
            eye.update(mask_path=item['mask']['path'], mask_sha256=item['mask']['sha256'],
                       visible_boundary_path=item['visible_boundary']['path'],
                       unknown_cut_boundary_path=item['unknown_cut_boundary']['path'], known_background_path=None,
                       valid=True, identity_reason='current_image_model_guided_mask_candidate',
                       mask_origin=item.get('mask_origin', 'current_image_model_guided_sam2'),
                       mask_conditioned_on_model_initialization=True,
                       mask_uses_future_observations=bool(item.get('uses_future_observations', False)),
                       mask_is_human_annotation=False)
        result.append(eye)
    return result
