"""Resolve explicitly imported E-project inputs and compatible selected components."""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]
IMPORT=_data_root.data_workspace()/'data/ego/source-workflow-import.json'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

_import_stamp=None
_import_paths={}

def active_input(path):
    import os
    global _import_stamp,_import_paths
    value=Path(os.path.abspath(str(_data_root.join(ROOT, Path(path)))))
    if _data_root.within(value, ROOT):
        value=value.resolve()
        if _data_root.within(value, ROOT) and value.is_file():return value
    elif IMPORT.is_file():
        stat=IMPORT.stat();stamp=(stat.st_mtime_ns,stat.st_size)
        if stamp!=_import_stamp:
            record=json.loads(IMPORT.read_text(encoding='utf-8'))
            _import_paths={os.path.normcase(os.path.abspath(row['original'])):row for row in record['files']}
            _import_stamp=stamp
        row=_import_paths.get(os.path.normcase(str(value)))
        if row:
            destination=(_data_root.join(ROOT, row['destination'])).resolve()
            if _data_root.within(destination, ROOT) and destination.is_file() and sha(destination)==row['sha256']:return destination
            raise ValueError('An explicitly imported project input changed: '+str(destination))
    raise ValueError('Source input is not present in the active E project or its explicit import manifest: '+str(value))

def tracking_component(clip,current):
    view=ROOT/'outputs/toporetarget-human-pilot-20261026'
    path=view/current['resultBundleUrl'];manifest=current;manifest_path=path.parent/'manifest.json'
    if 'object_contact_v6_fused' not in current.get('computedMethodIds',[]) or not (path.parent/'contact-v6-fused.json').is_file():
        high=_data_root.data_dir(view)/'viewer/computed'/clip/'manifest-30hz.json'
        pair=json.loads(high.read_text('utf8')) if high.is_file() else {}
        if pair.get('handBundleUrl')==current['resultBundleUrl'] and pair.get('outputHz')==30:
            manifest_path=active_input(view/pair['objectManifestUrl'])
            if sha(active_input(view/pair['objectBundleUrl']))!=pair['objectBundleSha256']:
                raise ValueError('Selected 30 Hz V6 bundle changed')
        else:
            registry=json.loads((ROOT/'configs/source-workflow-components.json').read_text(encoding='utf-8'))
            selected=registry['clips'][clip];manifest_path=active_input(selected['trackingManifest'])
            if sha(manifest_path)!=selected['trackingManifestSha256']:raise ValueError('Selected V6 component manifest changed')
        manifest=json.loads(manifest_path.read_text(encoding='utf-8'));path=view/manifest['resultBundleUrl']
    for key in ['clip','targetRevision','samplingIdentitySha256','fixedDimensionsMeters']:
        if manifest.get(key)!=current.get(key):raise ValueError('Selected V6 and hand components disagree: '+key)
    if sha(active_input(manifest['rawPreparation']['geometry']))!=sha(active_input(current['rawPreparation']['geometry'])):raise ValueError('Selected V6 and hand components use different raw geometry')
    track=active_input(path.parent/'contact-v6-fused.json');digest=sha(track)
    if not any(_data_root.resolve(row['path']).name==track.name and row['sha256']==digest for row in manifest['source_bindings']):raise ValueError('Selected V6 output is not bound by its own component manifest')
    return dict(path=track,manifest=manifest,manifestPath=manifest_path,binding=dict(sourceBundle=manifest['resultBundleUrl'],manifestSha256=sha(manifest_path),trajectorySha256=digest,samplingIdentitySha256=manifest['samplingIdentitySha256']))
