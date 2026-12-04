"""06/07 library artifact: fixed-scale rectangular box mesh from declared dimensions (2026-12-01, node 1.5).

Used for packaged objects such as a 250 ml drink carton. Origin = geometric centre, metres, +x = width,
+y = depth, +z = height (long axis). The six faces are tessellated on a regular lattice (shared edge vertices,
watertight, outward normals) so 02 projections have enough surface points; an 8-vertex box would not.
No continuous symmetry is declared (a box only has discrete 180-degree symmetries).
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

from s015_primitive import symmetry_block

VIEWER = Path(__file__).resolve().parents[1]
ROOT = VIEWER.parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
OUT = _data_root.viewer_data() / 'objects07'


def box_mesh(width, depth, height, spacing=0.004):
    size = np.array([width, depth, height], float)
    n = [max(1, math.ceil(s / spacing)) for s in size]
    index, verts, faces = {}, [], []

    def vid(i, j, k):
        key = (i, j, k)
        if key not in index:
            index[key] = len(verts)
            verts.append([(i / n[0] - .5) * size[0], (j / n[1] - .5) * size[1], (k / n[2] - .5) * size[2]])
        return index[key]

    for axis in range(3):
        u, v = [a for a in range(3) if a != axis]
        for side in (0, n[axis]):
            outward = np.zeros(3)
            outward[axis] = 1. if side else -1.
            for a in range(n[u]):
                for b in range(n[v]):
                    def p(da, db):
                        c = [0, 0, 0]
                        c[axis], c[u], c[v] = side, a + da, b + db
                        return vid(*c)
                    q = [p(0, 0), p(1, 0), p(1, 1), p(0, 1)]
                    for tri in ([q[0], q[1], q[2]], [q[0], q[2], q[3]]):
                        P = np.asarray([verts[t] for t in tri])
                        if np.dot(np.cross(P[1] - P[0], P[2] - P[0]), outward) < 0:
                            tri = [tri[0], tri[2], tri[1]]
                        faces.append(tri)
    return np.asarray(verts, float), np.asarray(faces, int)


def write_mesh(object_id, width, depth, height, spacing=0.004, label=None, detection_text=None):
    """Write (or reuse) the content-addressed mesh + descriptor in objects07/<id>/<sha16>/; returns the descriptor path."""
    verts, faces = box_mesh(width, depth, height, spacing)
    lines = ['# parametric box mesh, metres, origin = geometric centre, +z = height axis']
    lines += ['v %.7f %.7f %.7f' % tuple(v) for v in verts]
    lines += ['f %d %d %d' % tuple(f + 1) for f in faces]
    data = ('\n'.join(lines) + '\n').encode()
    digest = hashlib.sha256(data).hexdigest()
    folder = OUT / object_id / digest[:16]
    folder.mkdir(parents=True, exist_ok=True)
    mesh = folder / 'box.obj'
    if not mesh.exists():
        mesh.write_bytes(data)
    # watertightness: every undirected edge is shared by exactly two faces with opposite directions
    edges = {}
    for f in faces:
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            edges[(a, b)] = edges.get((a, b), 0) + 1
    watertight = all(c == 1 and edges.get((b, a)) == 1 for (a, b), c in edges.items())
    tri = verts[faces]
    volume = float(np.einsum('ij,ij->i', tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.)
    g = dict(width_m=width, depth_m=depth, height_m=height)
    descriptor = dict(schema='ego-07-object-mesh-v1', owner='1.5', objectId=object_id, mesh_path='box.obj', units='m',
                      mesh_sha256=digest, geometryMeters=g,
                      symmetry=symmetry_block('discrete', source='declared', visual='plain'),
                      origin='geometric_centre', watertight=watertight, volume_m3=volume,
                      vertices=len(verts), faces=len(faces),
                      generator=dict(code='s7_box_mesh.py', spacing_m=spacing),
                      consumers=['02 S2/S4 tracking (read only)', '04 (recommended instead of rebuilding)'],
                      semantics='derived from declared dimensions (ground truth box); not a scan of the physical object')
    if label:
        descriptor['label'] = label
    if detection_text:
        descriptor['detectionText'] = detection_text
    (folder / 'descriptor.json').write_text(json.dumps(descriptor, indent=1, ensure_ascii=False), encoding='utf8')
    return folder / 'descriptor.json'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--object-id', required=True)
    ap.add_argument('--width', type=float, required=True, help='x extent, m')
    ap.add_argument('--depth', type=float, required=True, help='y extent, m')
    ap.add_argument('--height', type=float, required=True, help='z extent (long axis), m')
    ap.add_argument('--spacing', type=float, default=0.004)
    ap.add_argument('--label')
    ap.add_argument('--detection-text')
    a = ap.parse_args()
    p = write_mesh(a.object_id, a.width, a.depth, a.height, a.spacing, a.label, a.detection_text)
    d = json.loads(p.read_text(encoding='utf8'))
    print(json.dumps(dict(descriptor=str(p), watertight=d['watertight'], volume_m3=d['volume_m3'],
                          vertices=d['vertices'], faces=d['faces']), ensure_ascii=False))


if __name__ == '__main__':
    main()
