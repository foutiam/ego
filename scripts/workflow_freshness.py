"""Delivery freshness with the 02 object-model check for workbench callers."""
import json

import data_root as _data_root
import workflow_delivery_freshness as _delivery
from workflow_delivery_freshness import (
    CURRENT as CURRENT,
    REBINDABLE as REBINDABLE,
    LABELS as LABELS,
    canonical_sha256 as canonical_sha256,
    V1_FIELD as V1_FIELD,
    ANNOTATION_INPUTS as ANNOTATION_INPUTS,
    SIDED_ANNOTATIONS as SIDED_ANNOTATIONS,
    port_hash as port_hash,
    LEGACY_ROOTS as LEGACY_ROOTS,
    _HAND_V2_KEYS as _HAND_V2_KEYS,
    _session_prefix as _session_prefix,
    _rewrite as _rewrite,
    _recompute as _recompute,
    relocated_hashes as relocated_hashes,
    v1_hash as v1_hash,
    input_hashes as input_hashes,
    method_version_changed as method_version_changed,
    judge_delivery as judge_delivery,
    PAGE as PAGE,
    _file_sha256 as _file_sha256,
)


def _touch_fast_changed(row, clip):
    """Compare a 02 result's recorded touch-fast array SHA to the current 03 pointer."""
    if row.get('methodId') not in ('object_perception_base', 'object_contact_s4_touch_v3'):
        return False
    recorded = row.get('inputPortsSha256') or {}
    key = '03:hand03_touch_fast'
    if key in recorded:
        expected = recorded[key]
    else:
        touch = row.get('touch') or {}
        if touch.get('source') != 'hand03_touch_fast':
            return False
        expected = (touch.get('upstream') or {}).get('arraysSha256')
    if not expected:
        return True
    from workflow_02_seg import contact03_now
    try:
        return expected != contact03_now(clip)
    except (OSError, ValueError, AttributeError):
        # An unreadable, malformed or non-object current pointer cannot certify the binding.
        return True


def judge(row, manifest, *, clip, extra=None, static=False):
    """Check the delivery and, for a result with a model input, the current 02 model."""
    verdict = judge_delivery(row, manifest, clip=clip, extra=extra, static=static)
    if verdict['state'] in (CURRENT, REBINDABLE) and row:
        changed = method_version_changed(row)
        if changed:
            return dict(state='stale', reason=f'方法已更新，需重算（{changed[1]} → {changed[0]}）', changed=['methodVersion'])
        if _touch_fast_changed(row, clip):
            return dict(state='stale', reason='03 快速触觉版本已变更或缺失，需要重算', changed=['03:hand03_touch_fast'])
    if verdict['state'] not in (CURRENT, REBINDABLE) or not row or 'model' not in (row.get('inputPortsSha256') or {}):
        return verdict
    changed = object_model_changed(row, manifest)
    if changed:
        return dict(state='stale', reason='02 物体模型已更换（' + changed + '），需要重算', changed=['objectModel'])
    return verdict


OBJECT_MODEL_POINTER = 'manifest-015-object-model.json'     # 1.5 object model node, one per segment
OBJECT_MODEL_SCHEMA = 'ego-015-object-model-v1'


def segment_object_model(clip):
    """The 1.5 node's model for a seg- key from viewer/computed/<seg>/manifest-015-object-model.json
    (ego-015-object-model-v1 for that clip), as {modelHash, selection, status}:
      selected                 the selection and its modelHash;
      reconstructing / failed  the previousSelection (same shape, with its own modelHash): the model in force while a
                               new one is being made or after it failed; None without one (02's own selection applies);
      missing                  {modelHash: None, selection: None}: no model -- 02 results that read a model are stale
                               and 02 reports needs_input (no fallback to 02's own selection).
    None when there is no usable manifest (absent, unreadable, other schema / clip, unknown status): callers then fall
    back to 02's own selection (s02_object_model). 2026-12-01, semantics agreed with 02."""
    if not isinstance(clip, str) or not clip.startswith('seg-'):
        return None
    path = _data_root.viewer_data().parent / 'viewer/computed' / clip / OBJECT_MODEL_POINTER
    try:
        row = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if not isinstance(row, dict) or row.get('schema', OBJECT_MODEL_SCHEMA) != OBJECT_MODEL_SCHEMA or row.get('clip') != clip:
        return None
    status = row.get('status')
    if status == 'missing':
        return dict(modelHash=None, selection=None, status=status)
    if status == 'selected':
        sel, model_hash = row.get('selection'), row.get('modelHash')
    elif status in ('reconstructing', 'failed'):
        sel = row.get('previousSelection')
        model_hash = sel.get('modelHash') if isinstance(sel, dict) else None
    else:
        return None
    if not isinstance(sel, dict) or not sel.get('modelId') or not isinstance(model_hash, str):
        return None
    return dict(modelHash=model_hash, selection={k: v for k, v in sel.items() if k != 'modelHash'}, status=status)


def object_model_changed(row, manifest):
    """The newly selected model id when the result used another one, else None (also when 02's API is absent).
    2026-12-01: the segment's 1.5 node manifest (manifest-015-object-model.json, modelHash) decides when present;
    otherwise 02's own selection as before."""
    try:
        import sys
        compute = str(PAGE / 'viewer/compute')
        if compute not in sys.path:
            sys.path.append(compute)
        import s02_object_model as om
        node15 = segment_object_model((manifest or {}).get('clip'))
        if node15 is not None:
            if node15['modelHash'] is None:            # 1.5 says: no model for this segment
                return '无模型'
            if om.normalise_recorded(row, manifest) != node15['modelHash']:
                return node15['selection']['modelId']
            return None
        # 2026-12-01: the model 02 uses for THIS segment (its own override > recording default > 01 hint), not the
        # recording default only
        try:
            folder = om.recording_dir(manifest['recordingId'])
        except (ValueError, KeyError):
            folder = None
        selection = om.resolve(manifest, folder, segment=manifest.get('clip')) or {}
        if selection.get('source') == 'none' or not selection.get('modelId'):
            return None
        if om.normalise_recorded(row, manifest) != om.model_hash(selection):
            return selection['modelId']
    except Exception:          # 02's selection unavailable: keep the delivery verdict
        return None
    return None


def require_current(row, manifest, *, clip, what):
    verdict = judge(row, manifest, clip=clip)
    if verdict['state'] != CURRENT:
        raise ValueError(f"{what}：{verdict['reason']}")
    return verdict


def check_pointer(row, manifest, *, clip, static=False, root=None):
    return _delivery.check_pointer(row, manifest, clip=clip, static=static, root=root or PAGE, judge_result=judge)


def replace_pointer(path, row, manifest, *, clip, static=False, root=None):
    return _delivery.replace_pointer(path, row, manifest, clip=clip, static=static, root=root or PAGE, judge_result=judge)
