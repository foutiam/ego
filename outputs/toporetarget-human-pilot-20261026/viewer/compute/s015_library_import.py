"""Node 1.5 / 06 library: import an external mesh (CAD export or any model) into the 06 library (2026-12-01).

Runs in the fpose env (trimesh). Reads OBJ / STL / PLY / GLB / GLTF / OFF (a CAD file must be exported to one of these
first; STEP / IGES are not read), merges all parts, converts to metres (--units), centres it on its bounding-box centre,
writes objects07/imp-<slug>-<sha8>/<sha16>/mesh.obj + descriptor.json (ego-07-object-mesh-v1, origin import) and
prints {modelId, descriptorPath, extentsM, watertight, faces}. Axes are kept as in the file. A descriptor only holds
relative paths. Never overwrites another model.

  python s015_library_import.py --src <file> --units mm|cm|m|in --label <name> [--library <objects07 dir>]
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VIEWER = HERE.parent
UNITS = dict(mm=0.001, cm=0.01, m=1.0, inch=0.0254, **{'in': 0.0254})
FORMATS = ('.obj', '.stl', '.ply', '.glb', '.gltf', '.off')
MAX_FACES = 2_000_000


def slug(text):
    s = re.sub(r'[^A-Za-z0-9]+', '-', str(text)).strip('-').lower()
    return (s or 'model')[:32]


def load(src):
    import trimesh
    obj = trimesh.load(src, force='scene', process=False)
    meshes = [g for g in (obj.dump() if hasattr(obj, 'dump') else [obj]) if isinstance(g, trimesh.Trimesh) and len(g.faces)]
    if not meshes:
        raise ValueError('the file holds no triangle mesh')
    m = trimesh.util.concatenate(meshes) if len(meshes) > 1 else meshes[0]
    m.merge_vertices()                                   # STL / split exports repeat vertices per face
    if len(m.faces) > MAX_FACES:
        raise ValueError(f'too many faces ({len(m.faces)} > {MAX_FACES}); simplify the model first')
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--src', required=True, type=Path)
    ap.add_argument('--units', required=True, choices=sorted(UNITS))
    ap.add_argument('--label', required=True)
    ap.add_argument('--library', type=Path, default=_data_root.viewer_data() / 'objects07')
    ap.add_argument('--source-name', help='original file name (an upload is saved under a temporary name)')
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding='utf-8')
    if a.src.suffix.lower() not in FORMATS:
        raise SystemExit(f'unsupported format {a.src.suffix}: export the model as {"/".join(f[1:].upper() for f in FORMATS)}')
    import trimesh
    src_bytes = a.src.read_bytes()
    m = load(a.src)
    V = np.asarray(m.vertices, float) * UNITS[a.units]
    V -= (V.min(0) + V.max(0)) / 2
    ext = V.max(0) - V.min(0)
    if not np.isfinite(V).all() or ext.max() <= 0:
        raise ValueError('degenerate geometry')
    if ext.max() > 2.0 or ext.max() < 0.005:
        raise ValueError(f'size {np.round(ext * 1000, 1).tolist()} mm is outside 5 mm .. 2 m: check --units')
    F = np.asarray(m.faces, int)
    lines = [f'# 06 library import of {a.source_name or a.src.name}, metres, centred on the bounding-box centre, file axes kept']
    lines += ['v %.7f %.7f %.7f' % tuple(v) for v in V]
    lines += ['f %d %d %d' % tuple(f + 1) for f in F]
    data = ('\n'.join(lines) + '\n').encode()
    sha = hashlib.sha256(data).hexdigest()
    name = Path(a.source_name).name if a.source_name else a.src.name
    stem = Path(name).stem if Path(name).suffix.lower() in FORMATS else Path(name).name   # 'my.cup.v1' stays whole
    model_id = f'imp-{slug(stem)}-{hashlib.sha256(src_bytes).hexdigest()[:8]}'
    folder = a.library / model_id / sha[:16]
    if (a.library / model_id).exists():
        raise ValueError(f'{model_id} is already in the library (same file)')
    folder.mkdir(parents=True)
    (folder / 'mesh.obj').write_bytes(data)
    tm = trimesh.Trimesh(V, F, process=False)
    sym = dict(axisymmetric=False, kind='none', source='declared', visual='plain')
    try:                                                  # a plain primitive keeps its symmetry (02 reads it)
        sys.path.insert(0, str(HERE))
        from s015_primitive import fit_primitives, symmetry_block
        fit = fit_primitives(tm)
        best = fit.get('best')
        # declare a symmetry only when the primitive explains the surface closely for this size (<= 0.5 % of it)
        if best and fit[best]['residualMedianMm'] > 5.0 * float(ext.max()):
            best = None
        if best == 'box':
            sym = symmetry_block('discrete', axes=fit['box']['axes'])
        elif best == 'frustum':
            sym = symmetry_block('continuous_axis', axis=fit['frustum']['axis'])
    except Exception:
        pass
    desc = dict(schema='ego-07-object-mesh-v1', owner='06', objectId=model_id, label=a.label, mesh_path='mesh.obj',
                units='m', mesh_sha256=sha, origin='import', originConvention='bounding-box centre, file axes',
                symmetry=sym, watertight=bool(tm.is_watertight),
                volume_m3=float(abs(tm.volume)) if tm.is_watertight else None,
                geometryMeters=dict(extentsM=[round(float(x), 5) for x in ext]),
                source=dict(file=name, fileSha256=hashlib.sha256(src_bytes).hexdigest(), units=a.units,
                            scaleToMetres=UNITS[a.units]),
                semantics='imported mesh (CAD export or other model) as given by the user; not checked against a recording')
    (folder / 'descriptor.json').write_text(json.dumps(desc, indent=1, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(dict(modelId=model_id, descriptorPath=str(folder / 'descriptor.json'),
                          extentsM=desc['geometryMeters']['extentsM'], watertight=desc['watertight'], faces=int(len(F)),
                          symmetry=sym.get('kind')), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
