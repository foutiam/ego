"""Input bindings and staleness for the registered upstream perception outputs.

Each pointer (07 mesh, 08 camera smoothing) carries
inputBindings{...}: hashes of the upstream artifacts it actually read plus
sampling identity, target revision and producer code hashes. status(clip)
recomputes the same bindings from the current upstream pointers and reports a
pointer as stale when any bound value differs (so the owner node recomputes).
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import hashlib
import json
import os
from pathlib import Path
import sys

VIEWER = Path(__file__).resolve().parents[1]
ROOT = VIEWER.parents[2]
PAGE = VIEWER.parent
sys.path[:0] = [str(VIEWER / 'compute'), str(ROOT / 'scripts')]
POINTERS = {
    'object_mesh_s7_parametric': 'manifest-07-mesh.json',
    'scene_camera_smoothing_s3': 'manifest-08-camera-smoothing.json',
}
CODE = {
    'object_mesh_s7_parametric': ('s7_cup_mesh.py', 'upstream_perception_job.py'),
    'scene_camera_smoothing_s3': ('s3_camera_smoothing.py', 'upstream_perception_job.py'),
}


def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def _profile_sha(clip):
    from ego_object_priors import resolve
    from v7_source_inputs import SourceInputs
    return resolve(SourceInputs(clip, allow_target_mismatch=True).shape['object_id'])['sha256']


def bindings(clip, method, pointer_row=None):
    parent = _data_root.viewer_data() / 'computed' / clip
    base = _read(parent / 'manifest-30hz.json')
    out = {'samplingIdentitySha256': base['samplingIdentitySha256'], 'targetRevision': base['targetRevision'],
           'code': {n: _sha(VIEWER / 'compute' / n) for n in CODE[method]}}
    if method == 'object_mesh_s7_parametric':
        out['07.profileSha256'] = _profile_sha(clip)
    elif method == 'scene_camera_smoothing_s3':
        out['shared.baseManifestSha256'] = base['sharedBaseManifestSha256']
    return out


def stamp(clip, method):
    """Write inputBindings into the pointer (and keep everything else)."""
    path = _data_root.viewer_data() / 'computed' / clip / POINTERS[method]
    row = _read(path)
    row['inputBindings'] = bindings(clip, method, row)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(row, ensure_ascii=False), encoding='utf8')
    os.replace(tmp, path)
    return row['inputBindings']


def status(clip):
    parent = _data_root.viewer_data() / 'computed' / clip
    result = {}
    for method, name in POINTERS.items():
        path = parent / name
        if not path.is_file():
            continue
        row = _read(path)
        saved = row.get('inputBindings')
        if not saved:
            result[method] = dict(stale=None, reason='no_input_bindings')
            continue
        try:
            current = bindings(clip, method, row)
        except (OSError, KeyError, ValueError) as exc:
            result[method] = dict(stale=True, reason='upstream_unavailable:' + str(exc)[:120])
            continue
        changed = sorted(k for k in set(saved) | set(current) if saved.get(k) != current.get(k))
        result[method] = dict(stale=bool(changed), changed=changed, jobId=row.get('jobId'))
    return dict(clip=clip, methods=result)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clip', nargs='+', required=True)
    p.add_argument('--stamp', action='store_true')
    a = p.parse_args()
    for c in a.clip:
        if a.stamp:
            for m, n in POINTERS.items():
                if (_data_root.viewer_data() / 'computed' / c / n).is_file():
                    stamp(c, m)
        print(json.dumps(status(c), ensure_ascii=False))
