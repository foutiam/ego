"""Node 1.5 · object model (2026-12-01): the per-segment object model that 02 consumes.

Writes viewer/computed/<seg>/manifest-015-object-model.json (ego-015-object-model-v1):
  {schema, clip, recordingId, status: selected|missing|reconstructing|failed, error?, selection, modelHash,
   previousSelection? (reconstructing / failed: the model in force, with its own modelHash), resolvedAt}
selection = {modelId, modelSha256, source: library|reconstruction|recording_target,
             resolvedFrom: segment_override|recording_default|recording_target, descriptorUrl?, descriptorSha256?,
             migratedFrom?: {source, appliedAt}, reconstruction?: {...}}
modelHash = s02_object_model.model_hash(selection) (canonical sha256 of {modelId, modelSha256[, descriptorUrl,
descriptorSha256]}), the value 02 records as its 'model' input: an unchanged choice keeps every 02 result current.

The recording's choices live in data/ego/derived/<recording>/02-object-model.json (recording default + per-segment
overrides; written through s02_object_model, now owned by this node). Library models are the 07 objects
(viewer/objects07/<id>/<sha12>/descriptor.json); reconstructed models are written there too (modelId
rec-<recording>-<rangehash12>, pinned by descriptor).

CLI (called by the 8796 endpoints):
  s015_object_model.py resolve --seg S
  s015_object_model.py set --seg S (--model-id X | --clear) [--scope segment|recording]
  s015_object_model.py reconstruct --seg S --source-seg S2 --start A --end B [--prompt JSON]
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import argparse
import datetime
import hashlib
import json
import re
import sys
from pathlib import Path

VIEWER = Path(__file__).resolve().parents[1]
ROOT = VIEWER.parents[2]
for p in (str(ROOT / 'scripts'), str(ROOT / 'code'), str(VIEWER / 'compute')):
    if p not in sys.path:
        sys.path.append(p)

import s015_instances as instance_fields

SCHEMA = 'ego-015-object-model-v1'
POINTER = 'manifest-015-object-model.json'
SOURCE = {'02_manual': 'library', '07_mesh': 'library', 'recording_target': 'recording_target'}
SCOPES = ('segment', 'recording')


def model_sources():
    config = _data_root.code_root() / 'nodes' / '15' / 'node.json'
    return json.loads(config.read_text(encoding='utf-8'))['source']


def source_choice(requested=None):
    sources = model_sources()
    chosen = sources['default'] if requested is None else requested
    if chosen not in sources['options']:
        raise ValueError(f'unknown 1.5 model source: {chosen!r}')
    return chosen


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def pointer_path(seg):
    return _data_root.viewer_data() / 'computed' / seg / POINTER


def _read_pointer(seg):
    p = pointer_path(seg)
    try:
        row = json.loads(p.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return row if isinstance(row, dict) and row.get('schema') == SCHEMA and row.get('clip') == seg else None


def read(seg):
    doc = _read_pointer(seg)
    return instance_view(seg, doc)[0] if doc is not None else None


def _write(seg, doc):
    from workflow_capture_inputs import publish_json
    publish_json(pointer_path(seg), doc)
    return doc


def _segment(seg):
    from workflow_segments import Segments
    s = Segments().resolve(seg)
    if s.legacy:
        raise ValueError(f'{seg}: legacy segment (no 1.5 node)')
    return s


def _delivery(seg):
    p = _data_root.viewer_data() / 'computed' / seg / 'manifest-01-delivery.json'
    return json.loads(p.read_text(encoding='utf-8')) if p.is_file() else None


# Reconstructed models (source reconstruction) are pinned by a location-independent logical descriptor URL,
#   objects07://rec-<recording>-<key12>/<sha16>/descriptor.json
# that maps to the 06 library copy (viewer/objects07/<modelId>/<sha16>/descriptor.json) when imported, else to the
# segment-local copy (viewer/computed/<source_seg>/015-reconstruct/<key16>/model/<sha16>/descriptor.json). Both copies
# are byte-identical, so the descriptorSha256 and the modelHash do not change on import. Library and 07_mesh pins keep
# their physical URLs (unchanged hashes).
LOGICAL = 'objects07://'
# library models pinned by descriptor: reconstructions / completions (rec-) and imported meshes (imp-, 2026-12-01)
PINNED_PREFIXES = ('rec-', 'imp-')


def logical_url(model_id, sha16):
    return f'{LOGICAL}{model_id}/{sha16}/descriptor.json'


def descriptor_path(url):
    """Physical path of a descriptor URL: a logical objects07:// id (library first, then the segment-local cache) or a
    path relative to the outputs root."""
    if not str(url).startswith(LOGICAL):
        return (_data_root.join(VIEWER.parent, url)).resolve()
    parts = str(url)[len(LOGICAL):].split('/')
    if len(parts) != 3 or not parts[0].startswith(PINNED_PREFIXES) or parts[2] != 'descriptor.json' or '..' in parts:
        raise ValueError(f'not a 1.5 logical descriptor URL: {url}')
    model_id, sha16, name = parts
    if not re.fullmatch(r'(?:rec|imp)-[A-Za-z0-9_.-]+', model_id) or not re.fullmatch(r'[a-fA-F0-9]{12,64}', sha16):
        raise ValueError(f'not a 1.5 logical descriptor URL: {url}')
    data_viewer = _data_root.viewer_data()
    lib = data_viewer / 'objects07' / model_id / sha16 / name
    if lib.is_file():
        return lib
    key12 = model_id.rsplit('-', 1)[-1]
    reconstruction = data_viewer.glob(f'computed/*/015-reconstruct/{key12}*/model/{sha16}/{name}')
    refined = data_viewer.glob(f'computed/*/015-reconstruct/*/final-*/model/{sha16}/{name}')
    for candidate in (*sorted(reconstruction), *sorted(refined)):
        try:
            if json.loads(candidate.read_text(encoding='utf-8')).get('objectId') == model_id:
                return candidate
        except (OSError, ValueError, AttributeError):
            continue
    return lib


def location(url):
    """'library' | 'segment' | None for a descriptor URL."""
    try:
        p = descriptor_path(url)
    except ValueError:
        return None
    if not p.is_file():
        return None
    return 'library' if (_data_root.viewer_data() / 'objects07').resolve() in p.resolve().parents else 'segment'


def _descriptor_info(sel):
    """origin / reconstruction block of a pinned descriptor (None for an unpinned library model)."""
    if not sel.get('descriptorUrl'):
        return None
    try:
        p = descriptor_path(sel['descriptorUrl'])
        return json.loads(p.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def selection_row(sel):
    """s02_object_model.resolve() result -> the 1.5 selection block (same fields as scripts/migrate_node015)."""
    if not sel or not sel.get('modelId'):
        return None
    src = sel.get('source', '02_manual')
    out = dict(modelId=sel['modelId'], modelSha256=sel['modelSha256'], source=SOURCE.get(src, 'library'),
               resolvedFrom='segment_override' if sel.get('scope') == 'segment' else
               'recording_target' if src == 'recording_target' else 'recording_default',
               migratedFrom=dict(source=src, appliedAt=sel.get('appliedAt')))
    if sel.get('recommendedFrom'):                        # 01 hint replaced by the object's recommended version
        out['resolvedFrom'] = 'recommended'
        out['recommendedFrom'] = sel['recommendedFrom']
    for key in ('descriptorUrl', 'descriptorSha256'):
        if sel.get(key):
            out[key] = sel[key]
    desc = _descriptor_info(out)
    if desc and desc.get('origin') == 'reconstruction':
        out['source'] = 'reconstruction'
        out['location'] = location(out['descriptorUrl'])         # library (imported into 06) | segment (local only)
        if desc.get('label'):
            out['label'] = desc['label']
        if desc.get('reconstruction'):
            out['reconstruction'] = desc['reconstruction']
    return out


def resolved(seg):
    """(selection block, modelHash) from the recording's choices (override > recording default > 01 target)."""
    import s02_object_model as om
    s = _segment(seg)
    sel = om.resolve(_delivery(seg), s.session, segment=seg)
    if sel and sel.get('modelId') in (om.library_index()['raw'].get('removedCatalog') or []):
        sel = None
    row = selection_row(sel)
    return row, (om.model_hash(sel) if row else None), s


def _recording_choices(recording):
    import s02_object_model as om

    folder = om.recording_dir(recording)
    row = om.read_manual(folder) or dict(schema=om.SCHEMA)
    return om.selection_path(folder), dict(row, recording=recording)


def _register_display_instances(instances, doc):
    primary = _active_selection(doc)
    key = instance_fields.primary_id(doc, primary)
    if key:
        instances.setdefault(key, dict(modelId=primary['modelId']))
    for row in instance_fields.base_rows(doc.get('additionalSelections')):
        model = row['modelId']
        key = row['instanceId']
        instances.setdefault(key, dict(modelId=model, **{name: row[name] for name in instance_fields.META if row.get(name)}))


def _replace_recording_choices(writes, path, before, after):
    import shutil
    import s02_object_model as om

    if before == after:
        return
    if path.is_file():
        stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        backup = om.backup_dir(after['recording']) / f'{om.FILE}.bak-{stamp}'
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, backup)
    writes[path] = after


def _with_instances(doc, instances, seg, rows=None):
    primary = _active_selection(doc)
    result = dict(doc)
    key = instance_fields.primary_id(doc, primary)
    if key:
        result['primaryInstanceId'] = key
    else:
        result.pop('primaryInstanceId', None)
    rows = doc.get('additionalSelections') if rows is None else rows
    if rows or 'additionalSelections' in doc:
        uses_prompt = any(row.get('prompt') is not None for row in (rows or []))
        result['additionalSelections'] = instance_fields.describe(
            rows, primary, instances, _delivery(seg) if uses_prompt else None)
    return result


def instance_view(seg, doc):
    """Read-side instance defaults and current recording-wide names for the workbench."""
    try:
        recording = (doc or {}).get('recordingId') or _segment(seg).recording_id
        _, choices = _recording_choices(recording)
    except (LookupError, OSError, ValueError):
        choices = {}
    instances = dict(choices.get('instances') or {})
    if doc is not None:
        _register_display_instances(instances, doc)
        doc = _with_instances(doc, instances, seg)
    return doc, instances


def reconstruction_path(seg):
    return pointer_path(seg).with_name('manifest-015-reconstruction.json')


def reconstruction_output(seg):
    """Return a verified, completed output, including one predating package export."""
    try:
        doc = json.loads(reconstruction_path(seg).read_text(encoding='utf8'))
    except (OSError, ValueError):
        doc = read(seg)
    row = (doc or {}).get('selection') or {}
    if (doc or {}).get('clip') != seg or row.get('source') != 'reconstruction':
        return None
    if doc.get('sourceMode') != '15-output' and row.get('location') != 'segment':
        return None
    try:
        descriptor = descriptor_path(row['descriptorUrl'])
        if hashlib.sha256(descriptor.read_bytes()).hexdigest() != row['descriptorSha256']:
            return None
    except (KeyError, OSError, ValueError):
        return None
    return doc


def resolve(seg, keep_running=True, model_source=None, register_reconstruction=False):
    """Write the primary choice and register its instance without changing the primary selection."""
    import s02_object_model as om
    from gpu_budget import _locked

    with _locked(om.LIBRARY_INDEX):
        old = _read_pointer(seg)
        if keep_running and old and old.get('status') == 'reconstructing':
            return old
        row, model_hash, segment = resolved(seg)
        if model_source is None:
            model_source = (old or {}).get('sourceMode')
            if model_source is None and row and row.get('resolvedFrom') in ('segment_override', 'recording_default'):
                model_source = '15-output' if row.get('source') == 'reconstruction' and row.get('location') == 'segment' else '06-model'
        mode = source_choice(model_source)
        if mode == '15-output' and not register_reconstruction:
            recon = reconstruction_output(seg)
            if recon:
                row, model_hash = recon['selection'], recon['modelHash']
            elif not row or row.get('source') != 'reconstruction' or row.get('location') != 'segment':
                row, model_hash = None, None
        elif mode == '06-model' and row and row.get('location') == 'segment':
            row, model_hash = None, None
        recording = segment.recording_id
        path, choices = _recording_choices(recording)
        instances = dict(choices.get('instances') or {})
        others = (old or {}).get('additionalSelections')
        doc = dict(schema=SCHEMA, clip=seg, recordingId=recording, status='selected' if row else 'missing',
                   selection=row, modelHash=model_hash, sourceMode=mode, resolvedAt=_now())
        if row:
            doc['primaryInstanceId'] = _register_primary(row['modelId'], old or {}, others, instances)
        else:
            doc['error'] = '没有选择物体模型（1.5 未选、01 也没有录制目标提示）'
        if others:
            doc['additionalSelections'] = others
        doc = _with_instances(doc, instances, seg)
        writes = {}
        if register_reconstruction and row and row.get('source') == 'reconstruction':
            writes[reconstruction_path(seg)] = doc
        if instances:
            _replace_recording_choices(writes, path, choices, dict(choices, instances=instances))
        if writes:
            writes[pointer_path(seg)] = doc
            _publish_assignments(writes)
        else:
            _write(seg, doc)
        return doc


def target_groups(keys, anchor=None, source=None):
    from workflow_segments import Segments
    if not isinstance(keys, list) or not keys or not all(isinstance(k, str) for k in keys):
        raise ValueError('请选择至少一个已登记片段')
    available = {s.key: s for s in Segments().items() if not s.legacy}
    anchor = anchor or keys[0]
    if anchor not in available:
        raise ValueError(f'片段已移除或未登记：{anchor}')
    recording = available[anchor].recording_id
    for key in dict.fromkeys([*keys, *([source] if source is not None else [])]):
        if key not in available:
            raise ValueError(f'片段已移除或未登记：{key}')
        if available[key].recording_id != recording:
            raise ValueError('只能设置当前录制内的片段，重建来源也必须在当前录制内')
    return {recording: list(dict.fromkeys(keys))}


def assign_groups(groups, entry, additional=False):
    """Publish an explicitly reconstructed model in the target recording."""
    import s02_object_model as om
    from gpu_budget import _locked
    with _locked(om.LIBRARY_INDEX):
        return _assign_groups(groups, entry, additional, finishing_reconstruction=True)


def _next_instance_id(model_id, instances):
    for suffix in range(1, 1000):
        key = f'{model_id}#{suffix}'
        if key not in instances:
            return key
    raise ValueError('此模型在录制内的实例编号已满')


def _register_primary(model_id, existing, others, instances):
    if not instance_fields.MODEL_ID.fullmatch(model_id):
        return None
    primary = _active_selection(existing)
    key = instance_fields.primary_id(existing, primary) if primary and primary['modelId'] == model_id else f'{model_id}#1'
    if key in {row['instanceId'] for row in instance_fields.base_rows(others)}:
        key = _next_instance_id(model_id, instances)
    instances.setdefault(key, dict(modelId=model_id))
    return key


def _assign_groups(groups, entry, additional=False, instance_id=None, options=None, finishing_reconstruction=False):
    import s02_object_model as om

    model_id = entry['modelId']
    if additional and not instance_fields.MODEL_ID.fullmatch(model_id):
        raise ValueError('附加物体模型编号最多 80 字符')
    if instance_id is not None:
        instance_fields.checked_id(instance_id, model_id)
    options = instance_fields.clean_fields(options or {})
    selection = om._selection(entry, scope='segment')
    model_hash = om.model_hash(selection)
    chosen = selection_row(selection)
    writes = {}
    for recording, keys in groups.items():
        registry, choices = _recording_choices(recording)
        instances = dict(choices.get('instances') or {})
        if additional:
            # Legacy pointers reserve their IDs even if the recording has not acquired an instance table yet.
            for segment in om.recording_segments(recording):
                if not segment.legacy:
                    _register_display_instances(instances, _read_pointer(segment.key) or {})
            instance_id = instance_id or _next_instance_id(model_id, instances)
            metadata = instances.get(instance_id)
            if metadata is None:
                metadata = dict(modelId=model_id)
                if chosen.get('label'):
                    metadata['label'] = chosen['label']
            if metadata['modelId'] != model_id:
                raise ValueError('录制实例编号已绑定另一模型')
            instances[instance_id] = instance_fields.edit_metadata(metadata, options)
            for key in keys:
                old = _read_pointer(key) or {}
                primary = _active_selection(old)
                if not primary:
                    raise ValueError(f'请先为每个目标片段设置主物体：{key}')
                if old.get('status') == 'reconstructing' and not finishing_reconstruction:
                    raise ValueError('请等重建完成后再添加附加物体')
                primary_key = _register_primary(primary['modelId'], old, old.get('additionalSelections'), instances)
                if instance_id == primary_key:
                    raise ValueError('这个实例已作为目标片段的主物体')
                rows = {row['instanceId']: row for row in instance_fields.base_rows(old.get('additionalSelections'))}
                previous = rows.get(instance_id, {})
                rows[instance_id] = dict(chosen, modelHash=model_hash, instanceId=instance_id,
                                         trackMode=options.get('trackMode', previous.get('trackMode', 'none')),
                                         prompt=options.get('prompt', previous.get('prompt')))
                doc = dict(old, primaryInstanceId=primary_key)
                if old.get('status') == 'reconstructing':
                    doc = _selected_doc(key, recording, primary, primary.get('modelHash', old.get('modelHash')), [])
                    doc['primaryInstanceId'] = primary_key
                doc['additionalSelections'] = list(rows.values())
                writes[pointer_path(key)] = _with_instances(doc, instances, key)
        else:
            overrides = dict(choices.get('segments') or {})
            overrides.update(dict.fromkeys(keys, entry))
            choices_after = dict(choices, segments=overrides)
            for key in keys:
                old = _read_pointer(key) or {}
                others = old.get('additionalSelections', [])
                doc = _selected_doc(key, recording, chosen, model_hash, others)
                doc['primaryInstanceId'] = _register_primary(model_id, old, others, instances)
                writes[pointer_path(key)] = _with_instances(doc, instances, key)
            if instances:
                choices_after['instances'] = instances
        before = choices
        after = dict(choices, instances=instances) if additional else choices_after
        registry_writes = {}
        _replace_recording_choices(registry_writes, registry, before, after)
        writes = {**registry_writes, **writes}
    _publish_assignments(writes)
    result = dict(modelId=model_id, applied=sum(map(len, groups.values())))
    if additional:
        result['instanceId'] = instance_id
    return result


def _active_selection(doc):
    return doc.get('selection') or doc.get('previousSelection')


def _selected_doc(key, recording, primary, model_hash, others):
    return dict(schema=SCHEMA, clip=key, recordingId=recording, status='selected',
                selection={k: v for k, v in primary.items() if k != 'modelHash'},
                modelHash=model_hash, additionalSelections=others, resolvedAt=_now())


def _publish_assignments(writes):
    from workflow_capture_inputs import publish_json

    original = {path: json.loads(path.read_text(encoding='utf8')) if path.exists() else None for path in writes}
    committed = []
    try:
        for path, document in writes.items():
            publish_json(path, document)
            committed.append(path)
    except OSError:
        for path in reversed(committed):
            if original[path] is None:
                path.unlink(missing_ok=True)
            else:
                publish_json(path, original[path])
        raise


def edit_instance(seg, instance_id, *, remove=False, changes=None, legacy_model=None):
    import s02_object_model as om
    from gpu_budget import _locked

    groups = target_groups([seg], anchor=seg)
    recording = next(iter(groups))
    changes = instance_fields.clean_fields(changes or {})
    if legacy_model is None:
        instance_fields.checked_id(instance_id)
    with _locked(om.LIBRARY_INDEX):
        old = _read_pointer(seg) or {}
        if old.get('status') == 'reconstructing':
            raise ValueError('请等重建完成后再修改附加物体')
        rows = {row['instanceId']: row for row in instance_fields.base_rows(old.get('additionalSelections'))}
        if legacy_model is not None:
            found = [key for key, row in rows.items() if row['modelId'] == legacy_model]
            primary = _active_selection(old) or {}
            if found and len(found) + (primary.get('modelId') == legacy_model) > 1:
                raise ValueError('此模型在片段中有多个实例，请按实例编号移除')
            instance_id = found[0] if found else None
        if instance_id not in rows:
            if remove:
                return read(seg) or {}
            raise ValueError('本片段没有绑定这个附加实例')
        registry, choices = _recording_choices(recording)
        instances = dict(choices.get('instances') or {})
        _register_display_instances(instances, old)
        if remove:
            rows.pop(instance_id)
        else:
            rows[instance_id].update({k: changes[k] for k in ('trackMode', 'prompt') if k in changes})
            instances[instance_id] = instance_fields.edit_metadata(instances[instance_id], changes)
        doc = _with_instances(old, instances, seg, rows=list(rows.values()))
        writes = {}
        _replace_recording_choices(writes, registry, choices, dict(choices, instances=instances))
        writes[pointer_path(seg)] = doc
        _publish_assignments(writes)
        return doc


def remove_additional(seg, model_id):
    return edit_instance(seg, None, remove=True, legacy_model=model_id)


def require_primary(groups):
    for keys in groups.values():
        for key in keys:
            if not _active_selection(read(key) or {}):
                raise ValueError(f'请先为每个目标片段设置主物体：{key}')


def assign_library(keys, model_id, anchor=None, additional=False, instance_id=None, options=None):
    import s02_object_model as om
    groups = target_groups(keys, anchor=anchor)
    from gpu_budget import _locked
    with _locked(om.LIBRARY_INDEX):
        return _assign_library_locked(groups, model_id, additional, instance_id, options)


def _assign_library_locked(groups, model_id, additional=False, instance_id=None, options=None):
    import s02_object_model as om
    row = next((m for m in om.list_library() if m['modelId'] == model_id), None)
    if not row or row.get('pending') or row.get('archived'):
        raise ValueError('请选择已确认、未归档的库模型')
    if model_id.startswith(PINNED_PREFIXES):
        entry = pinned_entry(model_id)
    else:
        if not om.has_mesh(model_id):
            raise ValueError('所选模型缺少可用网格')
        entry = dict(modelId=model_id, modelSha256=om.model_sha256(model_id), source='02_manual', appliedAt=_now())
    return _assign_groups(groups, entry, additional, instance_id, options)


def set_model(seg, model_id=None, clear=False, scope='segment', model_source='06-model'):
    """Bind (or clear) a library model for the segment or its whole recording, then re-resolve every segment the
    change touches. Returns {seg: document}."""
    import s02_object_model as om
    if source_choice(model_source) != '06-model':
        raise ValueError('library selection requires source 06-model')
    def refresh(key):
        original = read(key) or {}
        preserve = original.get('sourceMode') == '15-output' and scope == 'recording' and key != seg
        return resolve(key, keep_running=True, model_source=None if preserve or clear else '06-model')

    if scope not in SCOPES:
        raise ValueError(f'scope must be one of {SCOPES}')
    if not clear and not model_id:
        raise ValueError('give --model-id or --clear')
    s = _segment(seg)
    if clear and scope == 'recording':
        raise ValueError('clearing the recording default is not supported; bind another model or clear segment overrides')
    if not clear and str(model_id).startswith(PINNED_PREFIXES):
        row = next((m for m in om.list_library() if m['modelId'] == model_id), None)
        if row and row.get('pending'):                  # owner 2026-12-01: 1.5 results wait for confirmation
            raise ValueError(f'{model_id} is waiting for confirmation: confirm it into the 06 library first')
        # 2026-12-01: a 1.5 model in the 06 library (reconstructed or box-completed) has no 07 catalog prior; it is
        # bound as a descriptor-pinned entry (07_mesh shape), for one segment or the whole recording
        from gpu_budget import _locked
        with _locked(om.LIBRARY_INDEX):
            _bind_pinned(s.recording_id, pinned_entry(model_id), segment=seg if scope == 'segment' else None)
        keys = [seg] if scope == 'segment' else [x.key for x in om.recording_segments(s.recording_id) if not x.legacy]
        return {k: refresh(k) for k in keys}
    try:
        om.apply(s.recording_id, None if clear else model_id, segment=seg if scope == 'segment' else None, clear=clear)
    except ValueError as e:
        if not (clear and 'has no override' in str(e)):
            raise                                   # clearing an absent override: nothing to change, just resolve
    keys = [seg] if scope == 'segment' else [x.key for x in om.recording_segments(s.recording_id) if not x.legacy]
    return {k: refresh(k) for k in keys}


def pinned_entry(model_id):
    """The descriptor-pinned choice entry of a 1.5 model in the 06 library (objects07/<rec-...>/<sha16>/)."""
    import hashlib
    found = sorted((_data_root.viewer_data() / 'objects07' / str(model_id)).glob('*/descriptor.json'))
    if not str(model_id).startswith(PINNED_PREFIXES) or len(found) != 1:
        raise ValueError(f'{model_id}: needs exactly one descriptor in the 06 library (found {len(found)}); import it first')
    p = found[0]
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    desc = json.loads(p.read_text(encoding='utf-8'))
    if desc.get('objectId') != model_id:
        raise ValueError(f'{p}: objectId {desc.get("objectId")!r} is not {model_id}')
    return dict(modelId=model_id, modelSha256=sha, descriptorUrl=logical_url(model_id, p.parent.name), descriptorSha256=sha,
                source='07_mesh', origin=desc.get('origin', 'reconstruction'), appliedAt=_now())


def _bind_pinned(recording, entry, segment=None):
    """Write a pinned entry as the recording default (segment None) or one segment's override (backup first)."""
    import shutil
    import s02_object_model as om
    folder = om.recording_dir(recording)
    target = om.selection_path(folder)
    target.parent.mkdir(parents=True, exist_ok=True)
    row = om.read_manual(folder) or dict(schema=om.SCHEMA, recording=recording)
    if segment is None:
        for k in ('modelId', 'modelSha256', 'descriptorUrl', 'descriptorSha256', 'source', 'origin', 'appliedAt'):
            row.pop(k, None)
        row.update(entry, schema=om.SCHEMA, recording=recording, appliesTo='recording')
    else:
        if segment not in [x.key for x in om.recording_segments(recording)]:
            raise ValueError(f'segment {segment!r} is not a segment of recording {recording}')
        row['segments'] = dict(row.get('segments') or {}, **{segment: entry})
    if target.is_file():
        b = om.backup_dir(recording) / f'{om.FILE}.bak-{datetime.datetime.now().strftime("%Y%m%d-%H%M%S")}'
        b.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(target, b)
    tmp = target.with_suffix('.tmp')
    tmp.write_text(json.dumps(row, ensure_ascii=False, indent=1), encoding='utf-8')
    tmp.replace(target)


def _source_descriptor(seg=None, descriptor=None):
    if descriptor:
        return Path(descriptor).resolve()
    row = read(seg) or {}
    sel = row.get('selection') if row.get('status') == 'selected' else row.get('previousSelection')
    if not sel or sel.get('source') != 'reconstruction' or not str(sel.get('descriptorUrl', '')).startswith(LOGICAL):
        raise ValueError(f'{seg}: its model is not a reconstructed (objects07://) model')
    return descriptor_path(sel['descriptorUrl'])


def complete_model(seg=None, descriptor=None, kind='auto'):
    """Closed version of a reconstructed model (2026-12-01, s015_complete): box / frustum / ellipsoid when the observed
    surface fits one, else the convex hull, accepted only if the ground-truth-free data and free-space checks pass. It
    is written to the 06 library as <modelId>-<kind> in the reconstruction's object frame (its poses still apply). The
    reconstruction is not changed and nothing is bound (use set). Raises ValueError when no candidate passes."""
    import hashlib
    import trimesh
    import s015_complete as C
    src = _source_descriptor(seg, descriptor)
    desc = json.loads(src.read_text(encoding='utf-8'))
    if desc.get('origin') != 'reconstruction' or not str(desc.get('objectId', '')).startswith('rec-'):
        raise ValueError(f'{src}: not a reconstructed model')
    rec = desc.get('reconstruction') or {}
    work = (_data_root.join(VIEWER.parent, rec['workDir'])) if rec.get('workDir') else None
    if work is not None and (rec.get('p2pProfile') or 'default') != 'default':
        work = None                       # free-space inputs of a non-default profile live elsewhere: not checked
    if work is not None and not (work / 'final.json').is_file():
        work = None
    if work is None:
        raise ValueError('the reconstruction work folder (depth, poses) is not available: the free-space check cannot run')
    mesh = trimesh.load(src.parent / desc['mesh_path'], force='mesh', process=False)
    chosen, cand, report = C.complete(mesh, work, kind)
    if chosen is None:
        raise ValueError('no closed candidate passes the checks: ' + json.dumps(report['tried'], ensure_ascii=False))
    lines = [f'# 1.5 {chosen} completion of a reconstructed model, metres, reconstruction object frame']
    lines += ['v %.7f %.7f %.7f' % tuple(v) for v in cand.vertices]
    lines += ['f %d %d %d' % tuple(f + 1) for f in cand.faces]
    data = ('\n'.join(lines) + '\n').encode()
    sha = hashlib.sha256(data).hexdigest()
    model_id = f"{desc['objectId']}-{chosen}"
    d = _data_root.viewer_data() / 'objects07' / model_id / sha[:16]
    d.mkdir(parents=True, exist_ok=True)
    (d / 'mesh.obj').write_bytes(data)
    names = dict(box='补全长方体', frustum='补全圆台', ellipsoid='补全椭球', hull='补全凸包')
    fit = (report['fits'].get(chosen) or {}) if chosen != 'hull' else {}
    out = dict(schema='ego-07-object-mesh-v1', owner='1.5', objectId=model_id,
               label=f"{desc.get('label', 'an object')}（{names[chosen]}）", detectionText=desc.get('detectionText'),
               mesh_path='mesh.obj', units='m', mesh_sha256=sha,
               origin='primitive_completion', originConvention='reconstruction object frame',
               symmetry=_completion_symmetry(chosen, fit), watertight=bool(cand.is_watertight), volume_m3=float(abs(cand.volume)),
               completion=dict(kind=chosen, dimsM=fit.get('dimsM'), checks=report['tried'][chosen],
                               tried=report['tried'], centreSource=report['centreSource'], rule=report['rule'],
                               code='s015_complete.complete'),
               sourceModel=dict(modelId=desc['objectId'], descriptorSha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                                source=desc.get('source')),
               semantics='closed model completed from the observed surface of a reconstruction and checked without '
                         'ground truth (observed surface inside it; ego frames did not see through it); unobserved '
                         'sides are bounded by those checks only; not a scan or a CAD model')
    p = d / 'descriptor.json'
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8')
    dsha = hashlib.sha256(p.read_bytes()).hexdigest()
    return dict(modelId=model_id, kind=chosen, descriptorUrl=logical_url(model_id, sha[:16]), descriptorSha256=dsha,
                dimsM=fit.get('dimsM'), checks=report['tried'][chosen], volumeMl=round(out['volume_m3'] * 1e6, 1),
                library=str(d))


def _completion_symmetry(kind, fit):
    from s015_primitive import symmetry_block
    if kind == 'frustum':
        return symmetry_block('continuous_axis', axis=fit['axis'])
    if kind in ('box', 'ellipsoid'):
        import numpy as np
        ax = np.asarray(fit['axes'], float)
        if np.linalg.det(ax) < 0:
            ax[2] *= -1
        return symmetry_block('discrete', axes=ax)
    return symmetry_block('none', source='primitive_fit')


def complete_box(seg=None, descriptor=None):
    return complete_model(seg, descriptor, 'box')


def library_edit(model_id, label=None, object_key=None, object_label=None, recommend=False, archive=None, confirm=False):
    """Edit the 06 library index (objects07/library.json): a model's version name, its physical object (and that
    object's name), the object's recommended version, archived (hidden in the lists; files and selections kept).
    Never changes a model, its hash or any selection. Returns the model's new index entry."""
    from gpu_budget import _locked
    import s02_object_model as om
    with _locked(om.LIBRARY_INDEX):
        return _library_edit_locked(om, model_id, label, object_key, object_label, recommend, archive, confirm)


def _library_edit_locked(om, model_id, label, object_key, object_label, recommend, archive, confirm):
    import re
    ids = {m['modelId'] for m in om.list_library()}
    if model_id not in ids:
        raise ValueError(f'{model_id} is not in the 06 library')
    idx = om.library_index()
    raw = dict(idx['raw'] or dict(schema='ego-06-library-index-v1'))
    objects, models = idx['objects'], idx['models']
    entry = dict(models.get(model_id) or {})
    if object_key is not None:
        if not re.fullmatch(r'[A-Za-z0-9_.-]{1,80}', object_key):
            raise ValueError('object key: letters, digits, _ . - only')
        entry['object'] = object_key
    key = entry.get('object') or model_id
    entry.setdefault('object', key)
    obj = dict(objects.get(key) or {})
    if object_label is not None:
        obj['label'] = str(object_label)[:80]
    if label is not None:
        if str(label).strip():
            entry['label'] = str(label).strip()[:80]
        else:
            entry.pop('label', None)
    if confirm:                                           # 1.5 results wait for the owner's OK (2026-12-01)
        entry.pop('pending', None)
    if recommend:
        if entry.get('pending'):
            raise ValueError('confirm the model into the library first')
        obj['recommended'] = model_id
        entry.pop('archived', None)
    if archive is not None:
        if archive and obj.get('recommended') == model_id:
            raise ValueError('the recommended version cannot be archived; recommend another version first')
        if archive:
            entry['archived'] = True
        else:
            entry.pop('archived', None)
    obj.setdefault('label', obj.get('label') or key)
    objects[key], models[model_id] = obj, entry
    _save_index(raw, objects, models)
    return dict(modelId=model_id, entry=entry, object=dict(obj, key=key))


def _save_index(raw, objects, models):
    """Write the 06 library index (backup first, atomic replace)."""
    import shutil
    import s02_object_model as om
    raw = dict(raw or dict(schema='ego-06-library-index-v1'))
    raw.update(objects=objects, models=models)
    p = om.LIBRARY_INDEX
    if p.is_file():
        import data_root
        b = data_root.layer('backups') / '06-library-index' / f'library.json.bak-{datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")}'
        b.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, b)
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding='utf-8')
    tmp.replace(p)


def library_rows():
    import s02_object_model as om

    models = om.list_library()
    by_id = {m['modelId']: m for m in models}
    for path in (_data_root.viewer_data() / 'computed').glob(f'seg-*/{POINTER}'):
        manifest = _read_pointer(path.parent.name) or {}
        for selection in manifest.get('additionalSelections', []):
            model = by_id.get(selection['modelId'])
            if model is not None:
                info = dict(recording=manifest['recordingId'], segment=manifest['clip'], scope='segment')
                usage = model.setdefault('usedBy', [])
                if info not in usage:
                    usage.append(info)
    return models


def library_delete_many(ids):
    """Preflight the whole selection. Publish one index; recover user meshes by moving them back."""
    import re
    import uuid
    import s02_object_model as om
    from gpu_budget import _locked
    if not isinstance(ids, list) or not ids or any(not isinstance(i, str) or
            not re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9_.-]{0,119}', i) for i in ids):
        raise ValueError('请选择要删除的模型')
    ids = list(dict.fromkeys(ids))
    with _locked(om.LIBRARY_INDEX):
        rows = {m['modelId']: m for m in library_rows()}
        unavailable = [i for i in ids if i not in rows or rows[i].get('usedBy')]
        if unavailable:
            raise ValueError('模型正在使用或已不在库中：' + '、'.join(unavailable))
        index = om.library_index()
        raw, objects, models = index['raw'], index['objects'], index['models']
        catalog_removed = set(raw.get('removedCatalog') or [])
        history = list(raw.get('deleted') or [])
        lib = om.LIBRARY_INDEX.resolve().parent
        recycle = _data_root.layer('backups').resolve() / '06-library-deleted' / uuid.uuid4().hex
        recycle.mkdir(parents=True)
        if recycle.resolve() != recycle:
            raise ValueError('模型回收目录路径无效')
        # Store the original index even for a built-in model whose shared mesh stays in place.
        (recycle / 'before-delete.json').write_text(json.dumps(
            dict(modelIds=ids, index=raw, indexPath=str(om.LIBRARY_INDEX)), indent=2, ensure_ascii=False), encoding='utf8')
        moved = []
        try:
            for model in ids:
                if model.startswith(PINNED_PREFIXES):
                    src, dst = lib/model, recycle/model
                    if src.resolve() != src or not src.is_dir() or dst.resolve().parent != recycle:
                        raise ValueError('无效的模型存储路径：'+model)
                    src.rename(dst)
                    moved.append((src, dst))
                else:
                    # Built-in resources also serve historical results. Remove their live library entry.
                    catalog_removed.add(model)
                entry = models.pop(model, {})
                key = entry.get('object') or model
                if objects.get(key, {}).get('recommended') == model:
                    objects[key].pop('recommended', None)
                if key in objects and not any(m.get('object') == key for m in models.values()):
                    objects.pop(key)
                history.append(dict(modelId=model, at=_now(), movedTo=str(recycle/model) if model.startswith(PINNED_PREFIXES) else None))
            _save_index(dict(raw, removedCatalog=sorted(catalog_removed), deleted=history), objects, models)
        except Exception:
            for src, dst in reversed(moved):
                dst.rename(src)
            raise
    return dict(removed=ids, movedTo=str(recycle))


def library_delete(model_id):
    result = library_delete_many([model_id])
    return dict(modelId=model_id, movedTo=str(Path(result['movedTo']) / model_id) if model_id.startswith(PINNED_PREFIXES) else result['movedTo'])

def library_import(src, units, label, object_key=None, object_label=None, source_name=None):
    """Import an external mesh (CAD export or any model; OBJ / STL / PLY / GLB / GLTF / OFF) into the 06 library:
    s015_library_import.py in the fpose env converts it (units -> metres, centred); the index gets a confirmed entry
    (the owner chose to import it). Returns {modelId, ...}."""
    import re
    import subprocess
    import data_root
    import s02_object_model as om
    src = Path(src)
    if not src.is_file():
        raise ValueError(f'no such file: {src}')
    py = data_root.env_python('fpose-gpu')
    out = subprocess.run([str(py), '-u', str(Path(__file__).resolve().parent / 's015_library_import.py'), '--src', str(src),
                          '--units', units, '--label', label] + (['--source-name', source_name] if source_name else []), capture_output=True, text=True, encoding='utf-8',
                         errors='replace', env=data_root.child_env(), timeout=600)
    lines = [l for l in out.stdout.splitlines() if l.startswith('{')]
    if out.returncode or not lines:
        raise ValueError(((out.stderr or out.stdout).strip().splitlines() or ['import failed'])[-1])
    res = json.loads(lines[-1])
    model_id = res['modelId']
    key = object_key or re.sub(r'[^A-Za-z0-9_.-]+', '_', model_id)[:80]
    idx = om.library_index()
    objects, models = idx['objects'], idx['models']
    obj = dict(objects.get(key) or {})
    obj['label'] = str(object_label or obj.get('label') or label)[:80]
    obj.setdefault('recommended', model_id)
    objects[key] = obj
    models[model_id] = dict(object=key, label=str(label).strip()[:60] or '导入的模型')   # the given name is the version name
    _save_index(idx['raw'], objects, models)
    return dict(res, object=key)


def import_model(seg=None, descriptor=None):
    """Copy a segment-local reconstruction into the 06 library (objects07/<modelId>/<sha16>/, byte-identical files, an
    import.json sidecar beside it) and re-resolve every segment pinned to it; the logical URL, descriptorSha256 and
    modelHash stay the same. seg: import the segment's current reconstructed model; descriptor: a descriptor path."""
    import hashlib
    import shutil
    if descriptor:
        src = Path(descriptor).resolve()
        desc = json.loads(src.read_text(encoding='utf-8'))
        model_id, sha16 = desc['objectId'], src.parent.name
    else:
        row = read(seg) or {}
        sel = row.get('selection') if row.get('status') == 'selected' else row.get('previousSelection')
        if not sel or sel.get('source') != 'reconstruction' or not str(sel.get('descriptorUrl', '')).startswith(LOGICAL):
            raise ValueError(f'{seg}: its model is not a reconstructed (objects07://) model')
        src = descriptor_path(sel['descriptorUrl'])
        model_id, sha16 = str(sel['descriptorUrl'])[len(LOGICAL):].split('/')[:2]
    if not model_id.startswith('rec-') or not src.is_file():
        raise ValueError(f'not a reconstructed model descriptor: {src}')
    url = logical_url(model_id, sha16)
    dst = _data_root.viewer_data() / 'objects07' / model_id / sha16
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    if src.resolve() != (dst / 'descriptor.json').resolve():
        dst.mkdir(parents=True, exist_ok=True)
        for f in src.parent.iterdir():
            if f.is_file() and f.name != 'import.json':
                shutil.copy2(f, dst / f.name)
        if hashlib.sha256((dst / 'descriptor.json').read_bytes()).hexdigest() != sha:
            raise ValueError('library copy differs from the segment-local descriptor')
        side = {'importedAt': _now(), 'descriptorUrl': url, 'descriptorSha256': sha,
                'from': _data_root.rel(src.parent, VIEWER.parent).as_posix()}
        (dst / 'import.json').write_text(json.dumps(side, indent=1), encoding='utf-8')
    users = []
    for m in sorted((_data_root.viewer_data() / 'computed').glob(f'seg-*/{POINTER}')):
        try:
            row = json.loads(m.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        sel = row.get('selection') or row.get('previousSelection') or {}
        if sel.get('descriptorUrl') == url:
            users.append(m.parent.name)
    if seg and seg not in users:
        users.append(seg)
    docs = {k: resolve(k) for k in users}
    return dict(modelId=model_id, descriptorUrl=url, descriptorSha256=sha, library=str(dst), resolved=docs)


def reconstruct(seg, source_seg, start, end, prompt=None, stride=2, label='an object', detection_text=None, library=False,
                resolution=960, profile='default', targets=None, additional=False):
    """Point2Pose reconstruction of the object in [start, end] s of source_seg -> a pinned rec- model for seg."""
    try:
        import s015_reconstruct as R
    except ImportError:
        raise NotReady('reconstruct_not_ready')
    return R.run(seg, source_seg, float(start), float(end), prompt or dict(type='auto_wrist'), stride=int(stride),
                 label=label, detection_text=detection_text, library=library,
                 resolution=int(resolution), profile=profile, targets=targets, additional=additional)


class NotReady(RuntimeError):
    pass


def _instance_options(parser):
    parser.add_argument('--track-mode', choices=instance_fields.MODES)
    parser.add_argument('--prompt-json')
    parser.add_argument('--label')
    parser.add_argument('--object-id')


def _instance_values(args):
    values = {field: value for field, value in (
        ('trackMode', args.track_mode), ('label', args.label), ('objectId', args.object_id)) if value is not None}
    if values.get('objectId') == '':
        values['objectId'] = None
    if args.prompt_json is not None:
        values['prompt'] = json.loads(args.prompt_json)
    return values


def main(argv=None):
    ap = argparse.ArgumentParser(description='Node 1.5 object model: resolve | set | reconstruct | import')
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('resolve', help='write manifest-015 from the current choices (CPU)')
    r.add_argument('--seg', required=True)
    r.add_argument('--source', choices=('06-model', '15-output'))
    s = sub.add_parser('set', help='bind / clear a library model for the segment or recording, then resolve')
    s.add_argument('--seg', required=True)
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument('--model-id')
    g.add_argument('--clear', action='store_true')
    g.add_argument('--remove-additional')
    s.add_argument('--add-object', action='store_true', help='compatibility alias for --role additional')
    s.add_argument('--role', choices=('primary', 'additional'), default='primary')
    s.add_argument('--instance-id')
    _instance_options(s)
    s.add_argument('--scope', choices=SCOPES, default='segment')
    s.add_argument('--targets-stdin', action='store_true')
    s.add_argument('--source', choices=('06-model',), default='06-model')
    inst = sub.add_parser('instance', help='modify or remove an additional-instance binding')
    inst.add_argument('--seg', required=True)
    inst.add_argument('--instance-id', required=True)
    inst.add_argument('--remove', action='store_true')
    _instance_options(inst)
    c = sub.add_parser('reconstruct', help='Point2Pose reconstruction from a time range of a segment (GPU)')
    c.add_argument('--seg', required=True)
    c.add_argument('--targets-stdin', action='store_true')
    c.add_argument('--add-object', action='store_true')
    c.add_argument('--source-seg', required=True)
    c.add_argument('--source', choices=('15-output',))
    c.add_argument('--start', type=float, required=True)
    c.add_argument('--end', type=float, required=True)
    c.add_argument('--prompt', '--prompt-json', dest='prompt', default='{"type":"auto_wrist"}')
    c.add_argument('--stride', type=int, default=2, help='use every n-th exposure of the range (default 2)')
    c.add_argument('--label', default='an object', help='model name shown in the picker (any language)')
    c.add_argument('--detection-text', help='English detection text (default: the label if ASCII, else "an object")')
    c.add_argument('--resolution', type=int, choices=(960, 1920), default=960,
                   help='frame width for segmentation / depth / tracking (1920 = sensor size, slower)')
    c.add_argument('--p2p-profile', choices=('default', 'fine'), default='default',
                   help='Point2Pose settings: default (paper) or fine (2.5 mm TSDF, more keyframes, local graph)')
    c.add_argument('--library', choices=('yes', 'no'), default='no',
                   help='yes: write the model into the 06 library (objects07); no (default): keep it with the segment')
    b = sub.add_parser('complete', help='closed version of a reconstructed model, GT-free checked (06 library, <modelId>-<kind>)')
    gb = b.add_mutually_exclusive_group(required=True)
    gb.add_argument('--seg')
    gb.add_argument('--descriptor')
    b.add_argument('--kind', choices=('auto', 'box', 'frustum', 'ellipsoid', 'hull'), default='auto')
    lb = sub.add_parser('library', help='edit the 06 library index: version name, object, recommended, archived')
    group = lb.add_mutually_exclusive_group(required=True)
    group.add_argument('--model-id')
    group.add_argument('--delete-stdin', action='store_true')
    lb.add_argument('--label')
    lb.add_argument('--object')
    lb.add_argument('--object-label')
    lb.add_argument('--recommend', action='store_true')
    lb.add_argument('--archive', choices=('yes', 'no'))
    lb.add_argument('--confirm', action='store_true', help='accept a 1.5 result waiting for confirmation')
    lb.add_argument('--delete', action='store_true', help='move the model out of the library (to the backups layer)')
    li = sub.add_parser('library-import', help='import an external mesh (OBJ/STL/PLY/GLB/GLTF/OFF) into the 06 library')
    li.add_argument('--file', required=True)
    li.add_argument('--units', required=True, choices=('mm', 'cm', 'm', 'in'))
    li.add_argument('--label', required=True)
    li.add_argument('--object')
    li.add_argument('--object-label')
    li.add_argument('--source-name')
    i = sub.add_parser('import', help='copy a segment-local reconstructed model into the 06 library (same modelHash)')
    gi = i.add_mutually_exclusive_group(required=True)
    gi.add_argument('--seg')
    gi.add_argument('--descriptor')
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding='utf-8')
    targets = json.load(sys.stdin) if getattr(a, 'targets_stdin', False) else None
    if a.cmd == 'resolve':
        out = resolve(a.seg, model_source=a.source)
    elif a.cmd == 'set':
        additional = a.add_object or a.role == 'additional'
        options = _instance_values(a)
        if (a.instance_id or options) and not additional:
            ap.error('instance fields require --role additional')
        if a.remove_additional:
            if targets is not None or additional or a.scope != 'segment':
                ap.error('removing an additional model requires one segment')
            out = remove_additional(a.seg, a.remove_additional)
        elif targets is not None or additional:
            if not a.model_id or a.scope != 'segment':
                ap.error('specify a model and explicit targets within the current recording')
            out = assign_library(targets if targets is not None else [a.seg], a.model_id, a.seg, additional,
                                 a.instance_id, options)
        else:
            out = set_model(a.seg, a.model_id, a.clear, a.scope, a.source)
    elif a.cmd == 'instance':
        changes = _instance_values(a)
        if a.remove and changes:
            ap.error('--remove cannot be used with instance fields')
        out = edit_instance(a.seg, a.instance_id, remove=a.remove, changes=changes)
    elif a.cmd == 'import':
        out = import_model(a.seg, a.descriptor)
    elif a.cmd == 'library':
        out = (library_delete_many(json.load(sys.stdin)) if a.delete_stdin else library_delete(a.model_id) if a.delete else
               library_edit(a.model_id, a.label, a.object, a.object_label, a.recommend,
                            None if a.archive is None else a.archive == 'yes', a.confirm))
    elif a.cmd == 'library-import':
        out = library_import(a.file, a.units, a.label, a.object, a.object_label, a.source_name)
    elif a.cmd == 'complete':
        out = complete_model(a.seg, a.descriptor, a.kind)
    else:
        if source_choice(a.source) != '15-output':
            ap.error('reconstruction requires --source 15-output')
        try:
            out = reconstruct(a.seg, a.source_seg, a.start, a.end, json.loads(a.prompt), a.stride, a.label, a.detection_text,
                              a.library == 'yes', a.resolution, a.p2p_profile, targets, a.add_object)
        except NotReady as e:
            print(json.dumps(dict(error=str(e))))
            return 3
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
