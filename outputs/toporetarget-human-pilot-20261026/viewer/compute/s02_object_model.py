"""02 object model selection: which 07 library model 02 tracks, chosen per RECORDING (not per segment).

Priority (resolve()):
  1. 02_manual        <recording>/02-object-model.json written by apply() (a person picked it in 02);
  2. recording_target the 01 model port, when the recording metadata names the target object (a default hint);
  3. none             nothing -> the 02 base reports needs_input.
The selection is identified by modelId + modelSha256 only (the 07 per-object profile fingerprint, the same value the
01 model port carries as sha256); its source is provenance (objectModelSource) and never enters the input hash, so
the same model reached by another source does not trigger a recompute.

API (read by the 8796 service, page and workflow_02_seg):
  list_library() -> [{modelId, label, modelSha256, material, massKg, geometryMeters, mesh, thumbnail}]
  get(recording) -> {recording, selection: {modelId, modelSha256, source, appliedAt?} | None, manual, recordingHint}
  apply(recording, modelId) -> {recording, written, backup, selection, staleSegments: [segment keys]}  (no compute)
  resolve(manifest, recording) -> {modelId, modelSha256, source} | None
  model_hash(selection) -> sha256 of {modelId, modelSha256} (the 02 'model' input hash)
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import datetime
import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VIEWER = HERE.parent
ROOT = HERE.parents[3]
for _p in (str(ROOT / 'scripts'), str(ROOT / 'code')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

FILE = '02-object-model.json'
# 2026-12-01 (one-way rule: downstream never writes upstream): the selection file lives in 02's derived area,
# <DERIVED>/<recording>/02-object-model.json (next to the recording's segments.json), not in the capture session folder.
# A legacy copy in the session folder is still read when the derived one does not exist; the derived one always wins.
DERIVED = _data_root.data_workspace() / 'data' / 'ego' / 'derived'


def selection_path(folder_or_recording):
    """The canonical 02 selection file of a recording (recording id, or its capture session folder, whose name is
    the recording id)."""
    return DERIVED / Path(str(folder_or_recording)).name / FILE


# backups of a replaced selection file live outside the recording folder (2026-12-01): <BACKUP_ROOT>/<recording>/
# 2026-12-01 13:30: new backups go to the data root's backups layer (scripts/data_root.py); the older ones stay in
# <project>/backup/02-object-model
try:
    import data_root as _data_root
    BACKUP_ROOT = _data_root.layer('backups') / '02-object-model'
except ImportError:
    BACKUP_ROOT = ROOT / 'backup' / '02-object-model'


def backup_dir(recording):
    return BACKUP_ROOT / str(recording)


SCHEMA = 'ego-02-object-model-v1'
SOURCES = ('02_manual', '07_mesh', 'recording_target', 'none')
MANUAL_SOURCES = ('02_manual', '07_mesh')          # the sources apply() writes into FILE
MODEL_PRIOR_SCHEMAS = ('ego-07-object-prior',)
# '07_mesh' (opt-in, 2026-11-30): the selection also pins the exact 07 mesh descriptor that 07 published for the
# recording's segments (viewer/computed/<seg>/manifest-07-mesh.json); its descriptorUrl + descriptorSha256 enter
# model_hash and ObjectModel loads exactly that descriptor (verified by sha). Other sources hash and load as before.
MESH_MANIFEST = 'manifest-07-mesh.json'
MESH_SCHEMA = 'ego-07-mesh-index-v1'
PIN_FIELDS = ('descriptorUrl', 'descriptorSha256')


def _catalog():
    from ego_object_priors import CATALOG
    content = CATALOG.read_text(encoding='utf-8')
    prefix = 'window.EGO_OBJECT_PRIORS = '
    if not content.startswith(prefix):
        raise ValueError('Invalid stage 07 object catalog')
    return json.loads(content[len(prefix):].split(';\n', 1)[0].strip())


def _file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_sha256(model_id):
    """The 07 per-object profile fingerprint (equal to the 01 model port sha256 for the same object)."""
    from ego_object_priors import resolve as prior
    return prior(model_id)['sha256']


def list_library():
    out = []
    for model_id, row in _catalog().items():
        try:
            sha = model_sha256(model_id)
        except (ValueError, KeyError, TypeError):
            continue                      # not a usable physical prior (no mass): not selectable
        mesh = None
        desc = sorted((_data_root.viewer_data() / 'objects07' / model_id).glob('*/descriptor.json'))
        if desc:
            d = json.loads(desc[-1].read_text(encoding='utf8'))
            m = desc[-1].parent / d.get('mesh_path', '')
            mesh = dict(path=_data_root.rel(m, ROOT).as_posix(), sha256=d.get('mesh_sha256') or (_file_sha(m) if m.is_file() else None),
                        descriptor=_data_root.rel(desc[-1], ROOT).as_posix(), semantics=d.get('semantics'))
        thumbs = sorted(p for q in ('thumbnail.*', '*/thumbnail.*') for p in (_data_root.viewer_data() / 'objects07' / model_id).glob(q))
        out.append(dict(modelId=model_id, label=row.get('label') or model_id, modelSha256=sha, material=row.get('material'),
                        massKg=row.get('massKg'), geometryMeters=row.get('geometryMeters') or {}, mesh=mesh,
                        thumbnail=_data_root.rel(thumbs[0], ROOT).as_posix() if thumbs else None))
    out += _node015_library()
    # 2026-12-01 (06 view): what each model is, read from its descriptor, and which recordings use it
    used = _model_usage()
    for row in out:
        desc = (row.get('mesh') or {}).get('descriptor')
        d = {}
        if desc:
            try:
                # an absolute path from an older workspace goes through data_root.resolve; the relative
                # form list_library writes is joined with the root (mirror layout)
                path = _data_root.resolve(desc) if Path(str(desc)).is_absolute() else _data_root.join(ROOT, desc)
                d = json.loads(Path(path).read_text(encoding='utf8'))
            except (OSError, ValueError):
                d = {}
        sym = d.get('symmetry') or {}
        row.setdefault('origin', d.get('origin') if d.get('origin') in ('reconstruction', 'primitive_completion', 'import', 'scan') else 'parametric')   # descriptor origin can also be a frame convention (geometric_centre)
        row['symmetry'] = sym.get('kind') or ('continuous_axis' if sym.get('axisymmetric') else None)
        row['watertight'] = d.get('watertight')
        if isinstance(d.get('source'), dict):
            row['source'] = d['source']
        if isinstance(d.get('sourceModel'), dict):
            row['sourceModel'] = d['sourceModel'].get('modelId')
        q = ((d.get('reconstruction') or {}).get('quality') or {})
        if q:
            row['quality'] = {k: q.get(k) for k in ('frames', 'trackedFraction', 'fittedExtentM', 'scaleRatio') if q.get(k) is not None}
        comp = d.get('completion') or {}
        if comp:
            row['completion'] = dict(kind=comp.get('kind'), checks=comp.get('checks'))
        row['usedBy'] = used.get(row['modelId'], [])
    # 06 library index (objects07/library.json, 1.5 owner): physical object, version name, recommended, archived
    idx = library_index()
    for row in out:
        meta = idx['models'].get(row['modelId']) or {}
        key = meta.get('object') or row['modelId']
        obj = idx['objects'].get(key) or {}
        row['catalogLabel'] = row['label']
        row.update(objectKey=key, objectLabel=obj.get('label') or row['label'], versionLabel=meta.get('label'),
                   recommended=obj.get('recommended') == row['modelId'], archived=bool(meta.get('archived')),
                   # 1.5 results (rec-) not yet in the index wait for the owner's confirmation (2026-12-01)
                   pending=bool(meta.get('pending')) or (row['modelId'].startswith('rec-') and row['modelId'] not in idx['models']))
        if meta.get('label'):
            row['label'] = f"{row['objectLabel']} · {meta['label']}"
    removed = set(idx['raw'].get('removedCatalog') or [])
    return [row for row in out if row['modelId'] not in removed]


LIBRARY_INDEX = _data_root.viewer_data() / 'objects07' / 'library.json'


def library_index():
    """{objects: {key: {label, recommended?, note?}}, models: {modelId: {object, label?, archived?}}} (empty when absent)."""
    try:
        d = json.loads(LIBRARY_INDEX.read_text(encoding='utf8'))
    except (OSError, ValueError):
        d = {}
    return dict(objects=dict(d.get('objects') or {}), models=dict(d.get('models') or {}), raw=d)


def _model_usage():
    """{modelId: [{recording, scope: recording|segment, segment?}]} from every recording's 02-object-model.json."""
    used = {}
    for p in sorted(DERIVED.glob(f'*/{FILE}')):
        try:
            row = json.loads(p.read_text(encoding='utf8'))
        except (OSError, ValueError):
            continue
        rec = row.get('recording') or p.parent.name
        if row.get('modelId'):
            used.setdefault(row['modelId'], []).append(dict(recording=rec, scope='recording'))
        for seg, e in (row.get('segments') or {}).items():
            if isinstance(e, dict) and e.get('modelId'):
                used.setdefault(e['modelId'], []).append(dict(recording=rec, scope='segment', segment=seg))
    # Include effective 1.5 pointers (including an inherited model or a previous model during a failed rebuild).
    for path in (_data_root.viewer_data() / 'computed').glob('seg-*/manifest-015-object-model.json'):
        try:
            doc = json.loads(path.read_text(encoding='utf8'))
        except (OSError, ValueError):
            continue
        selection = doc.get('selection') or doc.get('previousSelection') or {}
        model = selection.get('modelId') or (selection.get('selection') or {}).get('modelId')
        if model:
            ref = dict(recording=doc.get('recordingId') or '', scope='segment', segment=path.parent.name)
            refs = used.setdefault(model, [])
            if ref not in refs:
                refs.append(ref)
    return used


def _node015_library():
    """2026-12-01 (1.5): reconstructed (rec-...) and completed (rec-...-box / -hull / ...) models in the 06 library.
    They have no 07 catalog prior; they are pinned by descriptor (modelSha256 = descriptor sha256, the value s015 set
    binds). Only folders holding exactly one descriptor are listed (the rule s015 pinned_entry enforces)."""
    rows = []
    for folder in sorted(f for pre in ('rec-*', 'imp-*') for f in (_data_root.viewer_data() / 'objects07').glob(pre)):
        desc = sorted(folder.glob('*/descriptor.json'))
        if len(desc) != 1:
            continue
        try:
            d = json.loads(desc[0].read_text(encoding='utf8'))
        except (OSError, ValueError):
            continue
        if d.get('objectId') != folder.name:
            continue
        m = desc[0].parent / d.get('mesh_path', '')
        g = {}
        dims = (d.get('completion') or {}).get('dimsM')
        if d.get('completion', {}).get('kind') == 'box' and dims and len(dims) == 3:
            h, w, t = dims                                  # sorted long -> short
            g = dict(width_m=w, depth_m=t, height_m=h)
        else:
            q = ((d.get('reconstruction') or {}).get('quality') or {})
            ext = q.get('fittedExtentM') or (d.get('geometryMeters') or {}).get('extentsM')   # imported meshes                    # the old principal-axis extentM is skewed on open meshes
            if ext and len(ext) == 3:
                e = sorted(ext, reverse=True)
                g = dict(width_m=e[1], depth_m=e[2], height_m=e[0])
        rec = (d.get('source') or {}).get('recordingId') or '-'.join(folder.name.split('-')[1:4])
        rows.append(dict(modelId=folder.name, label=f"{d.get('label') or folder.name} · 录制 {rec}", modelSha256=_file_sha(desc[0]),
                         material=None, massKg=None, geometryMeters=g, origin=d.get('origin'),
                         mesh=dict(path=_data_root.rel(m, ROOT).as_posix(), sha256=d.get('mesh_sha256'),
                                   descriptor=_data_root.rel(desc[0], ROOT).as_posix(), semantics=d.get('semantics')),
                         thumbnail=None))
    return rows


def recording_segments(recording):
    from workflow_segments import Segments, identifier
    identifier(recording)
    return [s for s in Segments().items() if s.recording_id == recording]


def recording_dir(recording, segments=None):
    segs = recording_segments(recording) if segments is None else segments
    if not segs:
        raise ValueError(f'unknown or unpublished recording {recording!r}')
    return segs[0].session


def read_manual(folder):
    """The recording's 02 selection: the derived file (canonical), else a legacy copy in the session folder."""
    p = selection_path(folder)
    if not p.is_file():
        p = Path(folder) / FILE
    if not p.is_file():
        return None
    row = json.loads(p.read_text(encoding='utf8'))
    instances = row.get('instances', {})
    if not isinstance(instances, dict):
        raise ValueError(f'{p}: instances must be an object')
    if row.get('schema') == SCHEMA and row.get('cleared'):
        return dict(schema=SCHEMA, recording=row.get('recording'), instances=instances) if instances else None
    segs = row.get('segments') or {}
    if row.get('schema') != SCHEMA or not isinstance(segs, dict) or \
            (not segs and not row.get('modelId') and not instances) or (row.get('modelId') and not row.get('modelSha256')):
        raise ValueError(f'{p}: not a valid {SCHEMA} file')
    for where, entry in ([('recording', row)] if row.get('modelId') else []) + list(segs.items()):
        if not entry.get('modelId') or not entry.get('modelSha256'):
            raise ValueError(f'{p}: {where}: needs modelId and modelSha256')
        if entry.get('source', '02_manual') not in MANUAL_SOURCES:
            raise ValueError(f"{p}: {where}: unknown source {entry.get('source')!r}")
        if entry.get('source') == '07_mesh' and not all(entry.get(k) for k in PIN_FIELDS):
            raise ValueError(f'{p}: {where}: source 07_mesh needs descriptorUrl and descriptorSha256')
    return row


def _selection(entry, **extra):
    src = entry.get('source') or '02_manual'
    ids = hashed_fields(entry) if src == '07_mesh' else dict(modelId=entry['modelId'], modelSha256=entry['modelSha256'])
    return dict(ids, source=src, appliedAt=entry.get('appliedAt'), **extra)


def mesh_pin(model_id, segments):
    """{descriptorUrl, descriptorSha256} from 07's manifest-07-mesh.json of the recording's segments. Every segment
    that has one must name the same descriptor, inside objects07/<model_id>, with matching bytes. Raises ValueError
    with the reason otherwise (no manifest, disagreement, other object, missing or changed file)."""
    pins, seen = {}, []
    for s in segments:
        key = getattr(s, 'key', s)
        p = _data_root.viewer_data() / 'computed' / key / MESH_MANIFEST
        if not p.is_file():
            continue
        row = json.loads(p.read_text(encoding='utf8'))
        seen.append(key)
        if row.get('schema') != MESH_SCHEMA or row.get('status') != 'complete' or not all(row.get(k) for k in PIN_FIELDS):
            raise ValueError(f'{key}: {MESH_MANIFEST} is not a complete {MESH_SCHEMA} with descriptorUrl/descriptorSha256')
        pins.setdefault((row['descriptorUrl'], row['descriptorSha256']), []).append(key)
    if not pins:
        raise ValueError(f'07 mesh: no {MESH_MANIFEST} for any segment of this recording; publish the 07 mesh first')
    if len(pins) > 1:
        raise ValueError(f'07 mesh: segments name different descriptors: '
                         + '; '.join(f'{u} ({len(k)} segments)' for (u, _), k in pins.items()))
    (url, sha), = pins
    path = (_data_root.join(VIEWER.parent, url)).resolve()
    if (_data_root.viewer_data() / 'objects07' / model_id).resolve() not in path.parents:
        raise ValueError(f'07 mesh descriptor {url} is not a {model_id} model')
    if not path.is_file():
        raise ValueError(f'07 mesh descriptor missing: {url}')
    if _file_sha(path) != sha:
        raise ValueError(f'07 mesh descriptor {url} changed since 07 published it (sha256 mismatch)')
    return dict(descriptorUrl=url, descriptorSha256=sha)


def hashed_fields(selection):
    """The selection fields that identify the model (and are stamped into 02 pointers as objectModel):
    {modelId, modelSha256} plus the descriptor pin for '07_mesh'."""
    out = dict(modelId=selection['modelId'], modelSha256=selection['modelSha256'])
    if selection.get('descriptorSha256'):
        out.update({k: selection[k] for k in PIN_FIELDS})
    return out


def _hint(manifest):
    port = ((manifest or {}).get('ports') or {}).get('model') or {}
    if port.get('status') == 'ready' and port.get('schema') in MODEL_PRIOR_SCHEMAS and port.get('objectId') and port.get('sha256'):
        return dict(modelId=port['objectId'], modelSha256=port['sha256'], source='recording_target')
    return None


def resolve(manifest, folder, segment=None):
    """The model 02 uses for a segment: the segment's own override in the recording file (2026-11-30) > the manual
    recording binding > 01 recording target hint > None (needs_input).
    folder: the recording directory (None when unknown -> only the 01 hint is considered); segment: the seg- key
    (default: the manifest's clip). A segment without an override resolves exactly as before."""
    manual = read_manual(folder) if folder else None
    segment = segment or (manifest or {}).get('clip')
    if manual and segment and (manual.get('segments') or {}).get(segment):
        return _selection(manual['segments'][segment], scope='segment')
    if manual and manual.get('modelId'):
        return _selection(manual)
    return recommended_for(_hint(manifest))


def recommended_for(selection):
    """2026-12-01 (owner): a recording without its own choice uses the RECOMMENDED version of the object the 01 hint
    names (06 library index objects07/library.json, settings.defaultToRecommended, default on). The hint itself is
    kept as recommendedFrom; a model chosen by a person (segment override / recording default) is never replaced."""
    if not selection or not selection.get('modelId'):
        return selection
    idx = library_index()
    if (idx['raw'].get('settings') or {}).get('defaultToRecommended', True) is False:
        return selection
    hint = selection['modelId']
    key = (idx['models'].get(hint) or {}).get('object')
    rec = (idx['objects'].get(key) or {}).get('recommended') if key else None
    if not rec or rec == hint or (idx['models'].get(rec) or {}).get('pending') or (idx['models'].get(rec) or {}).get('archived'):
        return selection
    try:
        if str(rec).startswith(('rec-', 'imp-')):
            import s015_object_model as N
            e = N.pinned_entry(rec)
            out = dict(modelId=rec, modelSha256=e['modelSha256'], descriptorUrl=e['descriptorUrl'],
                       descriptorSha256=e['descriptorSha256'])
        else:
            out = dict(modelId=rec, modelSha256=model_sha256(rec))
            if not has_mesh(rec):
                return selection
    except (ValueError, KeyError, TypeError):
        return selection                                  # recommended version unusable: keep the hint
    return dict(out, source=selection.get('source', 'recording_target'), recommendedFrom=hint)


def model_hash(selection):
    """sha256 of {modelId, modelSha256} (+ descriptorUrl/descriptorSha256 for a '07_mesh' pin); source never enters."""
    from workflow_freshness import canonical_sha256
    return canonical_sha256(hashed_fields(selection)) if selection else None


def _segment_manifest(seg_key):
    p = _data_root.viewer_data() / 'computed' / seg_key / 'manifest-01-delivery.json'
    return json.loads(p.read_text(encoding='utf8')) if p.is_file() else None


def get(recording):
    segs = recording_segments(recording)
    folder = recording_dir(recording, segs)
    hint = None
    for s in segs:
        hint = _hint(_segment_manifest(s.key))
        if hint:
            break
    manual = read_manual(folder)
    sel = resolve(None, folder, segment='-') if manual and manual.get('modelId') else hint
    overrides = {k: _selection(v, scope='segment') for k, v in ((manual or {}).get('segments') or {}).items()}
    return dict(recording=recording, selection=sel or dict(source='none'), manual=manual, recordingHint=hint,
                segments=[s.key for s in segs], segmentOverrides=overrides)


def has_mesh(model_id):
    """The model has a mesh in the objects07 library (02 S4 cannot track a model without one)."""
    return bool(sorted((_data_root.viewer_data() / 'objects07' / str(model_id)).glob('*/descriptor.json')))


def apply(recording, model_id, source=None, segment=None, clear=False):
    """Bind a 07 model. Without segment: the recording default (every segment without its own override).
    With segment (a seg- key of this recording): that segment's override only; clear=True removes it (model_id
    unused). source '02_manual' (default) or '07_mesh' (pins the descriptor 07 published for the segment(s) in
    manifest-07-mesh.json; ValueError when missing / inconsistent, nothing written). Backs up an earlier file;
    computes nothing. staleSegments: segments whose resolved model hash differs from the one their 02 base used."""
    from gpu_budget import _locked
    with _locked(LIBRARY_INDEX):
        return _apply(recording, model_id, source, segment, clear)


def _apply(recording, model_id, source, segment, clear):
    source = source or '02_manual'
    if source not in MANUAL_SOURCES:
        raise ValueError(f'source must be one of {MANUAL_SOURCES}, not {source!r}')
    segs = recording_segments(recording)
    folder = recording_dir(recording, segs)
    keys = [s.key for s in segs]
    if segment is not None and segment not in keys:
        raise ValueError(f'segment {segment!r} is not a segment of recording {recording}')
    target = selection_path(folder)                 # 02-owned derived area; the session folder is never written
    target.parent.mkdir(parents=True, exist_ok=True)
    row = read_manual(folder) or dict(schema=SCHEMA, recording=recording)
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
    if clear:
        if segment is None:
            raise ValueError('clear needs a segment')
        if segment not in (row.get('segments') or {}):
            raise ValueError(f'segment {segment} has no override')
        entry = None
    else:
        sha = model_sha256(model_id)                # raises for a model 07 does not provide
        if not has_mesh(model_id):
            raise ValueError(f'{model_id} has no mesh in the objects07 library')
        pin = mesh_pin(model_id, [segment] if segment else segs) if source == '07_mesh' else {}
        entry = dict(modelId=model_id, modelSha256=sha, **pin, source=source, appliedAt=now)
    if segment is None:
        row.update(entry, schema=SCHEMA, recording=recording, appliesTo='recording')
        for k in PIN_FIELDS:
            if k not in entry:
                row.pop(k, None)
    else:
        overrides = dict(row.get('segments') or {})
        if entry is None:
            overrides.pop(segment)
        else:
            overrides[segment] = entry
        if overrides:
            row['segments'] = overrides
        else:
            row.pop('segments', None)
    backup = None
    legacy = Path(folder) / FILE
    current = target if target.is_file() else (legacy if legacy.is_file() else None)
    if current is not None:
        stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
        backup = backup_dir(recording) / f'{FILE}.bak-{stamp}'
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(current, backup)
    tmp = target.with_suffix('.tmp')
    if not row.get('modelId') and not row.get('segments') and not row.get('instances'):
        if legacy.is_file():
            # a legacy session-folder file still exists (02 never deletes it): record 'cleared' so it is not read again
            tmp.write_text(json.dumps(dict(schema=SCHEMA, recording=recording, cleared=True, clearedAt=now)), encoding='utf8')
            tmp.replace(target)
        else:
            target.unlink(missing_ok=True)          # last override cleared and no recording default: no file
        written = None
    else:
        tmp.write_text(json.dumps(row, ensure_ascii=False, indent=1), encoding='utf8')
        tmp.replace(target)
        written = str(target)
    stale = []
    for k in ([segment] if segment else keys):
        sel = resolve(_segment_manifest(k), folder, segment=k)
        used = used_model_hash(k)
        if used is not None and used != model_hash(sel):
            stale.append(k)
    sel = resolve(_segment_manifest(segment), folder, segment=segment) if segment else (
        dict(entry, source=source) if entry else None)
    return dict(recording=recording, segment=segment, cleared=bool(clear), written=written,
                backup=str(backup) if backup else None, selection=sel, staleSegments=stale)


def apply_request(recording, body):
    """The 8796 POST /api/recordings/<recording>/object-model body: {modelId, source?, segment?} or
    {segment, clear: true}. Validates the shape and calls apply()."""
    body = body or {}
    segment, clear = body.get('segment'), bool(body.get('clear'))
    if segment is not None and (not isinstance(segment, str) or not segment.startswith('seg-') or len(segment) > 80):
        raise ValueError('segment must be a seg- key')
    model_id = body.get('modelId')
    if not clear and (not isinstance(model_id, str) or not model_id or len(model_id) > 120):
        raise ValueError('modelId required')
    return apply(recording, model_id, source=body.get('source'), segment=segment, clear=clear)


def used_model_hash(seg_key):
    """The 'model' input hash the segment's 02 base was computed with (normalised to model_hash), None if no base."""
    p = _data_root.viewer_data() / 'computed' / seg_key / 'manifest-02-base-30hz.json'
    if not p.is_file():
        return None
    row = json.loads(p.read_text(encoding='utf8'))
    return normalise_recorded(row, _segment_manifest(seg_key))


def normalise_recorded(row, manifest):
    """A result's recorded 'model' input as model_hash. Results stamped before 2026-11-29 recorded the 01 model port
    hash; when that equals the current 01 port hash, the model they used is the 01 recording target."""
    rec = (row.get('inputPortsSha256') or {}).get('model')
    om = row.get('objectModel')
    if isinstance(om, dict) and om.get('modelId') and om.get('modelSha256'):
        return model_hash(om)
    if rec is None or manifest is None:
        return rec
    from workflow_freshness import port_hash
    hint = _hint(manifest)
    if hint and rec == port_hash(manifest, 'model'):
        return model_hash(hint)
    return rec
