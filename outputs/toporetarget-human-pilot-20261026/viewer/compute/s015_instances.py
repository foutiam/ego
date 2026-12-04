"""Validation and read-side normalization of recording-local 1.5 object instances."""
import math
import re
from collections import Counter

from workflow_freshness import canonical_sha256

MODEL_ID = re.compile(r'[A-Za-z0-9_.-]{1,80}')
INSTANCE_ID = re.compile(r'[A-Za-z0-9_.-]{1,80}#[0-9]{1,3}')
OBJECT_ID = re.compile(r'[A-Za-z0-9_.-]{1,120}')
MODES = ('none', 'static', 'dynamic', 'auto')
FIELDS = frozenset({'trackMode', 'prompt', 'label', 'objectId'})
META = ('label', 'objectId')
REASONS = {
    'same_model_no_prompt': '同型号物体有多个实例，请标注这个实例。',
    'prompt_frame_out_of_range': '提示帧不在片段的 01 曝光范围内。',
    'prompt_frame_mismatch': '提示时间和曝光帧不一致，请重选提示帧。',
    'track_mode_auto': '自动模式暂不可用，请选固定或逐帧跟踪。',
    'prompt_out_of_image': '提示超出原始画面范围，请重新标注。',
}


def checked_id(value, model_id=None):
    if not isinstance(value, str) or not INSTANCE_ID.fullmatch(value):
        raise ValueError('实例编号应为 <modelId>#数字，数字应为 1 到 3 位')
    if model_id is not None and value.split('#', 1)[0] != model_id:
        raise ValueError('实例编号必须与模型编号对应')
    return value


def known_keys(body, fields):
    extra = set(body) - fields
    if extra:
        raise ValueError('未知字段：' + ', '.join(sorted(extra)))


def positive_number(value):
    return number(value) and value > 0


def number(value):
    return type(value) in (int, float) and abs(value) <= 1e12 and math.isfinite(value)


def coordinates(value, length):
    return isinstance(value, list) and len(value) == length and all(number(v) for v in value)


def clean_prompt(prompt):
    if prompt is None:
        return None
    if not isinstance(prompt, dict):
        raise ValueError('prompt 应为对象或 null')
    known_keys(prompt, {'frame', 'frameS', 'eye', 'imageSize', 'box', 'point'})
    required = {'frame', 'frameS', 'eye', 'imageSize'}
    shapes = {'box', 'point'}.intersection(prompt)
    if not required.issubset(prompt) or len(shapes) != 1:
        raise ValueError('提示应包含 frame、frameS、eye、imageSize，以及一个 box 或 point')
    if type(prompt['frame']) is not int or abs(prompt['frame']) >= 2**31 or not number(prompt['frameS']):
        raise ValueError('提示帧应为整数，提示时间应为有限数值')
    if prompt['eye'] not in ('left', 'right'):
        raise ValueError('提示视角应为 left 或 right')
    size = prompt['imageSize']
    if not isinstance(size, list) or len(size) != 2 or not all(type(n) is int and 0 < n <= 65535 for n in size):
        raise ValueError('imageSize 须为两个正整数')
    shape = shapes.pop()
    points = prompt[shape]
    if not coordinates(points, 4 if shape == 'box' else 2):
        raise ValueError(f'{shape} 坐标无效')
    if shape == 'box' and (points[0] >= points[2] or points[1] >= points[3]):
        raise ValueError('提示框应从左上角到右下角')
    return dict(prompt, imageSize=list(size), **{shape: list(points)})


def clean_fields(fields):
    known_keys(fields, FIELDS)
    result = dict(fields)
    if 'trackMode' in result and result['trackMode'] not in MODES:
        raise ValueError('跟踪模式应为 none、static、dynamic 或 auto')
    if 'prompt' in result:
        result['prompt'] = clean_prompt(result['prompt'])
    if 'label' in result and result['label'] is not None:
        if not isinstance(result['label'], str) or len(result['label']) > 120:
            raise ValueError('实例名称应为字符串，最多 120 字符')
        result['label'] = result['label'].strip() or None
    if 'objectId' in result and result['objectId'] is not None:
        if not isinstance(result['objectId'], str) or not OBJECT_ID.fullmatch(result['objectId']):
            raise ValueError('实物编号格式无效，最多 120 字符')
    return result


def edit_metadata(row, changes):
    row = dict(row)
    for key in META:
        if key in changes:
            if changes[key] is None:
                row.pop(key, None)
            else:
                row[key] = changes[key]
    return row


def expose_rows(delivery):
    sampling = (delivery or {}).get('sampling') or {}
    rows = sampling.get('frames')
    if isinstance(rows, list):
        return rows
    return [dict(time_s=t) for t in (sampling.get('frameGrid') or [])]


def validate_position(prompt, exposures):
    index = prompt['frame']
    if not 0 <= index < len(exposures) or not number(exposures[index].get('time_s')):
        return ['prompt_frame_out_of_range']
    current = exposures[index]['time_s']
    submitted = prompt['frameS']
    direction = 1 if submitted >= current else -1
    adjacent = index + direction
    if not 0 <= adjacent < len(exposures):
        adjacent = index - direction
    neighbor = exposures[adjacent].get('time_s') if 0 <= adjacent < len(exposures) else None
    tolerance = abs(neighbor - current) / 2 if number(neighbor) else 0
    return ['prompt_frame_mismatch'] if abs(submitted - current) > tolerance + 1e-9 else []


def inside_image(prompt):
    w, h = prompt['imageSize']
    if 'box' in prompt:
        x0, y0, x1, y1 = prompt['box']
        return 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h
    x, y = prompt['point']
    return 0 <= x < w and 0 <= y < h


def primary_id(doc, selection):
    if not selection:
        return None
    model = selection['modelId']
    if not MODEL_ID.fullmatch(model):
        return None
    current = doc.get('primaryInstanceId')
    if isinstance(current, str) and INSTANCE_ID.fullmatch(current) and current.split('#', 1)[0] == model:
        return current
    return f'{model}#1'


def base_rows(rows):
    """Give legacy selections stable IDs, while preserving their existing model pins."""
    by_id = {}
    for row in rows or []:
        key = row.get('instanceId') or f"{row['modelId']}#1"
        by_id[key] = dict(row, instanceId=key, trackMode=row.get('trackMode', 'none'),
                          prompt=row.get('prompt'))
    return list(by_id.values())


def _physics_missing(model_id):
    from ego_object_priors import physics
    try:
        prior = physics(model_id)
    except (OSError, ValueError, KeyError):
        return True
    return not prior.get('contactPairs') or not positive_number(prior.get('mass', {}).get('nominalKg'))


def describe(rows, primary, instances, delivery=None):
    from s02_object_model import model_hash

    rows = base_rows(rows)
    counts = Counter(row['modelId'] for row in rows)
    if primary:
        counts[primary['modelId']] += 1
    exposures = expose_rows(delivery)
    physics_missing = {}
    result = []
    for row in rows:
        key, model, mode, prompt = (row[k] for k in ('instanceId', 'modelId', 'trackMode', 'prompt'))
        metadata = instances.get(key)
        if metadata is not None:
            for name in META:
                row.pop(name, None)
            row.update({name: metadata[name] for name in META if name in metadata})
        model_hash_value = row.get('modelHash') or model_hash(row)
        reasons = ['same_model_no_prompt'] if counts[model] > 1 and prompt is None else []
        if prompt is not None:
            reasons.extend(validate_position(prompt, exposures))
        if mode == 'auto':
            reasons.append('track_mode_auto')
        if prompt is not None and not inside_image(prompt):
            reasons.append('prompt_out_of_image')
        if model.startswith(('rec-', 'imp-')) and model not in physics_missing:
            physics_missing[model] = _physics_missing(model)
        warnings = ['physics_missing'] if physics_missing.get(model) else []
        row.pop('reason', None)
        result.append(dict(row, modelHash=model_hash_value, instanceHash=canonical_sha256(
            dict(modelHash=model_hash_value, instanceId=key, trackMode=mode, prompt=prompt)),
            status='needs_input' if reasons else 'ready', reasonCode=reasons[0] if reasons else None,
            reasonCodes=reasons, reasonText=' '.join(REASONS[reason] for reason in reasons) if reasons else None,
            warnings=warnings))
    return result
