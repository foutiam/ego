"""06 model library packages (2026-12-01, 1.5 owner): export chosen models (or the whole library) to one zip, and import
such a zip into another workbench. Pure standard library (runs in any env).

Package (ego-06-library-package-v1):
  manifest.json  {schema, exportedAt, models: {id: {index entry, descriptor: relative path, descriptorSha256}},
                  objects: {key: index object}, catalog: {id: 07 catalog profile} (parametric models only)}
  objects07/<id>/<sha16>/...   the model files exactly as in the library (relative paths only)

Import rules: a model already present with the same descriptor bytes is skipped; a model id present with different
bytes is refused (never overwritten); a catalog model missing from the 07 catalog gets its profile appended (its
fingerprint is the profile's own sha, so it is identical on both machines). Imported models are confirmed (the owner
chose to import them); index objects are merged without replacing a recommended version already set.

  python s015_library_package.py export --out <zip> (--all | --model-id ID ...)
  python s015_library_package.py import --file <zip>
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import argparse
import datetime
import hashlib
import json
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
VIEWER = HERE.parent
ROOT = VIEWER.parents[2]
for p in (str(ROOT / 'scripts'), str(ROOT / 'code'), str(HERE)):
    if p not in sys.path:
        sys.path.append(p)
SCHEMA = 'ego-06-library-package-v1'
ID = re.compile(r'[A-Za-z0-9_.-]{1,120}')
PREFIX = 'window.EGO_OBJECT_PRIORS = '


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def _catalog_text():
    from ego_object_priors import CATALOG
    return CATALOG, CATALOG.read_text(encoding='utf-8')


def _catalog():
    _, text = _catalog_text()
    return json.loads(text[len(PREFIX):].split(';\n', 1)[0].strip())


def export(out, model_ids=None):
    import s02_object_model as om
    rows = {m['modelId']: m for m in om.list_library()}
    ids = sorted(rows) if not model_ids else list(dict.fromkeys(model_ids))
    missing = [i for i in ids if i not in rows]
    if missing:
        raise ValueError('not in the library: ' + ', '.join(missing))
    idx = om.library_index()
    cat = _catalog()
    lib = _data_root.viewer_data() / 'objects07'
    manifest = dict(schema=SCHEMA, exportedAt=_now(), models={}, objects={}, catalog={})
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(out.suffix + '.part')
    with zipfile.ZipFile(part, 'w', zipfile.ZIP_DEFLATED) as z:
        for mid in ids:
            descs = sorted((lib / mid).glob('*/descriptor.json'))
            entry = dict(idx['models'].get(mid) or {})
            entry.pop('pending', None)
            if descs:
                folder = descs[-1].parent
                for f in sorted(folder.iterdir()):
                    if f.is_file() and f.name != 'import.json':
                        z.write(f, f'objects07/{mid}/{folder.name}/{f.name}')
                entry.update(descriptor=f'objects07/{mid}/{folder.name}/descriptor.json',
                             descriptorSha256=_sha(descs[-1].read_bytes()))
            elif mid not in cat:
                raise ValueError(f'{mid} has no mesh in the library')
            manifest['models'][mid] = entry          # a catalog model without a mesh travels as its catalog profile
            key = entry.get('object')
            if key and key in idx['objects']:
                manifest['objects'][key] = idx['objects'][key]
            if mid in cat:
                manifest['catalog'][mid] = cat[mid]
        z.writestr('manifest.json', json.dumps(manifest, ensure_ascii=False, indent=1))
    part.replace(out)
    return dict(file=str(out), models=ids, bytes=out.stat().st_size)


MAX_ENTRIES, MAX_UNPACKED = 5000, 1 << 30
PROFILE_KEYS = {'id', 'label', 'massKg', 'massProvenance', 'material', 'geometryMeters', 'geometryProvenance',
                'detectionText', 'simulationAssumptions', 'model_descriptor_path'}


def _text(v, n=120):
    return v.strip()[:n] if isinstance(v, str) and v.strip() else None


def _clean_entry(entry):
    """A model's index entry from a package: object (id pattern), label (<= 120 chars), archived (bool) only."""
    out = {}
    if isinstance(entry.get('object'), str) and ID.fullmatch(entry['object']):
        out['object'] = entry['object']
    if _text(entry.get('label')):
        out['label'] = _text(entry.get('label'))
    if entry.get('archived') is True:
        out['archived'] = True
    return out


def _clean_object(obj):
    """An index object from a package: label / note (bounded strings), recommended (id pattern) only."""
    out = {}
    for k, n in (('label', 120), ('note', 300)):
        if _text(obj.get(k), n):
            out[k] = _text(obj.get(k), n)
    if isinstance(obj.get('recommended'), str) and ID.fullmatch(obj['recommended']):
        out['recommended'] = obj['recommended']
    return out


def _valid_profile(key, prof):
    """A 07 catalog profile from a package: known keys only, matching id, a positive finite mass, numeric geometry."""
    import math
    if not isinstance(prof, dict) or set(prof) - PROFILE_KEYS or prof.get('id') != key or not ID.fullmatch(key):
        return False
    m = prof.get('massKg')
    if type(m) not in (int, float) or not math.isfinite(m) or m <= 0:
        return False
    g = prof.get('geometryMeters')
    if (not isinstance(g, dict) or len(g) > 12 or any(not ID.fullmatch(str(k)) for k in g)
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in g.values())):
        return False
    sim = prof.get('simulationAssumptions')
    if sim is not None:                                   # small numeric settings only
        if not isinstance(sim, dict) or len(sim) > 12 or len(json.dumps(sim)) > 2000:
            return False
        for v in sim.values():
            vals = v if isinstance(v, list) else [v]
            if len(vals) > 8 or any(type(x) not in (int, float) or not math.isfinite(x) for x in vals):
                return False
    mdp = prof.get('model_descriptor_path')
    if mdp is not None and not (isinstance(mdp, str) and len(mdp) <= 200 and not mdp.startswith(('/', '\\'))
                                and ':' not in mdp and '..' not in mdp.replace('\\', '/').split('/')):
        return False
    return all(isinstance(prof.get(k), str) and len(prof[k]) <= 200 for k in ('label', 'material', 'detectionText',
                                                                           'massProvenance', 'geometryProvenance') if k in prof)


def _append_catalog(profiles):
    """Append missing 07 catalog profiles (existing ones are never touched; their bytes keep their fingerprints)."""
    if not profiles:
        return []
    path, text = _catalog_text()
    head, rest = text[len(PREFIX):].split(';\n', 1)
    cat = json.loads(head.strip())
    bad = [k for k in profiles if not _valid_profile(k, profiles[k])]
    if bad:
        raise ValueError('package catalog profile refused (unexpected fields or values): ' + ', '.join(bad))
    added = [k for k in profiles if k not in cat]
    if not added:
        return []
    anchor = '\n};\nwindow.EgoObjectPriorMatches'
    if text.count(anchor) != 1:
        raise ValueError('unexpected 07 catalog layout: add the catalog model by hand')
    import data_root
    backup = data_root.layer('backups') / '07-catalog' / f'object-priors.js.bak-{datetime.datetime.now().strftime("%Y%m%d-%H%M%S")}'
    backup.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, backup)
    add = ''.join(',\n  ' + json.dumps(k) + ': ' + json.dumps(profiles[k], ensure_ascii=False, indent=2).replace('\n', '\n  ')
                  for k in added)
    path.write_text(text.replace(anchor, add + anchor), encoding='utf-8', newline='\n')
    return added


def import_package(file):
    import s02_object_model as om
    from gpu_budget import _locked
    with _locked(om.LIBRARY_INDEX):
        return _import_package(file, om)


def _import_package(file, om):
    from s015_object_model import _save_index
    file = Path(file)
    lib = _data_root.viewer_data() / 'objects07'
    out = dict(added=[], skipped=[], refused=[], catalogAdded=[])
    with zipfile.ZipFile(file) as z, tempfile.TemporaryDirectory(dir=_tmp()) as tmp:
        names = z.namelist()
        infos = z.infolist()
        if len(infos) > MAX_ENTRIES or sum(i.file_size for i in infos) > MAX_UNPACKED:
            raise ValueError(f'package too large (> {MAX_ENTRIES} files or > {MAX_UNPACKED >> 20} MB unpacked)')
        if any(i.file_size > 100 * max(i.compress_size, 1) and i.file_size > (8 << 20) for i in infos):
            raise ValueError('package refused: a member expands more than 100x (zip bomb guard)')
        if 'manifest.json' not in names:
            raise ValueError('not a 06 library package (no manifest.json)')
        for n in names:
            parts = Path(n).parts
            if (n.startswith(('/', '\\')) or ':' in n or '..' in parts or '\\' in n
                    or not (n == 'manifest.json' or (n.startswith('objects07/') and len(parts) <= 4))):
                raise ValueError(f'unsafe path in the package: {n}')
        manifest = json.loads(z.read('manifest.json').decode('utf-8'))
        if manifest.get('schema') != SCHEMA:
            raise ValueError('unknown package schema')
        bad = [k for k, v in (manifest.get('catalog') or {}).items() if not _valid_profile(k, v)]
        if bad:                                           # checked before anything is copied
            raise ValueError('package catalog profile refused (unexpected fields or values): ' + ', '.join(bad))
        z.extractall(tmp)
        tmp = Path(tmp)
        idx = om.library_index()
        objects, models = idx['objects'], idx['models']
        cat = manifest.get('catalog') or {}
        removed = set(idx['raw'].get('removedCatalog') or [])
        for mid, entry in (manifest.get('models') or {}).items():
            if not ID.fullmatch(mid):
                out['refused'].append(dict(modelId=mid, reason='invalid id'))
                continue
            if not entry.get('descriptor'):                  # catalog-only model: its profile is all there is
                if mid in cat and (mid not in _catalog() or (mid in removed and cat[mid] == _catalog().get(mid))):
                    models.setdefault(mid, _clean_entry(entry))
                    out['added'].append(mid)
                else:
                    out['skipped'].append(mid)
                continue
            if not re.fullmatch(rf'objects07/{re.escape(mid)}/[0-9a-f]{{16}}/descriptor\.json', str(entry['descriptor'])):
                out['refused'].append(dict(modelId=mid, reason='descriptor path does not belong to this model'))
                continue
            src_desc = tmp / entry['descriptor']
            if not src_desc.is_file() or _sha(src_desc.read_bytes()) != entry.get('descriptorSha256'):
                out['refused'].append(dict(modelId=mid, reason='descriptor missing or changed in the package'))
                continue
            have = sorted((lib / mid).glob('*/descriptor.json'))
            if have:
                if any(_sha(h.read_bytes()) == entry['descriptorSha256'] for h in have):
                    if mid in removed:
                        models[mid] = _clean_entry(entry)
                        out['added'].append(mid)
                    else:
                        out['skipped'].append(mid)
                else:
                    out['refused'].append(dict(modelId=mid, reason='a different model with this id is already in the library'))
                continue
            shutil.copytree(src_desc.parent, lib / mid / src_desc.parent.name)
            meta = _clean_entry(entry)
            models[mid] = meta
            out['added'].append(mid)
        for key, obj in (manifest.get('objects') or {}).items():
            if not ID.fullmatch(str(key)) or not isinstance(obj, dict):
                continue
            cur = dict(objects.get(key) or {})
            for k, v in _clean_object(obj).items():
                cur.setdefault(k, v)                       # never replaces a name or recommended version already set
            objects[key] = cur
        out['catalogAdded'] = _append_catalog({k: v for k, v in cat.items() if k in out['added']})
        if out['added']:                                  # nothing new: the index is not rewritten
            raw = dict(idx['raw'])
            if removed:
                raw['removedCatalog'] = sorted(removed.difference(out['added']))
            _save_index(raw, objects, models)
    return out


def _tmp():
    import data_root
    return data_root.layer('tmp')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('export')
    e.add_argument('--out', required=True)
    g = e.add_mutually_exclusive_group(required=True)
    g.add_argument('--all', action='store_true')
    g.add_argument('--model-id', nargs='+')
    i = sub.add_parser('import')
    i.add_argument('--file', required=True)
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding='utf-8')
    res = export(a.out, None if a.all else a.model_id) if a.cmd == 'export' else import_package(a.file)
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
