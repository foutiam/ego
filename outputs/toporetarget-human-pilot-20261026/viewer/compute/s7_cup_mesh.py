"""07 artifact: fixed-scale axisymmetric cup mesh from a node07 dimensional profile.

Owner: node 07. Consumers read it (02 S2 FoundationPose; 04 may use it instead
of rebuilding the cup). Origin = geometric centre, +z = cup axis towards the
rim, metres. Open-top hollow cup with outer wall, inner wall, rim and a solid
bottom of wall thickness; watertight. Yaw about +z is unobservable by symmetry.
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

VIEWER = Path(__file__).resolve().parents[1]
ROOT = VIEWER.parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
OUT = _data_root.viewer_data() / 'objects07'


def cup_mesh(height, rim_d, bottom_d, wall, segments=64):
    h2 = height / 2
    ro_b, ro_t = bottom_d / 2, rim_d / 2
    ri_b, ri_t = ro_b - wall, ro_t - wall
    # Profile loop (r, z), counter-clockwise around the solid cross-section.
    profile = [(0., -h2), (ro_b, -h2), (ro_t, h2), (ri_t, h2), (ri_b, -h2 + wall), (0., -h2 + wall)]
    ang = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    verts, faces = [], []
    ring = {}
    for k, (r, z) in enumerate(profile):
        if r == 0.:
            ring[k] = [len(verts)]
            verts.append([0., 0., z])
        else:
            ring[k] = list(range(len(verts), len(verts) + segments))
            verts += [[r * np.cos(a), r * np.sin(a), z] for a in ang]
    for k in range(len(profile)):
        a, b = ring[k], ring[(k + 1) % len(profile)]
        for j in range(segments):
            j1 = (j + 1) % segments
            if len(a) == 1 and len(b) == 1:
                continue
            if len(a) == 1:
                faces.append([a[0], b[j], b[j1]])
            elif len(b) == 1:
                faces.append([a[j], b[0], a[j1]])
            else:
                faces.append([a[j], b[j], b[j1]])
                faces.append([a[j], b[j1], a[j1]])
    return np.asarray(verts, float), np.asarray(faces, int)


def write_mesh(object_id='white_cup_2', segments=64):
    """Write (or reuse) the content-addressed 07 mesh; returns the descriptor path."""
    from ego_object_priors import resolve
    args = argparse.Namespace(object_id=object_id, segments=segments)
    profile = resolve(args.object_id)
    g = profile['geometryMeters']
    verts, faces = cup_mesh(g['height_m'], g['rim_diameter_m'], g['bottom_diameter_m'], g['wall_thickness_m'], args.segments)
    lines = ['# 07 parametric cup mesh, metres, origin = geometric centre, +z = axis to rim']
    lines += ['v %.7f %.7f %.7f' % tuple(v) for v in verts]
    lines += ['f %d %d %d' % tuple(f + 1) for f in faces]
    data = ('\n'.join(lines) + '\n').encode()
    digest = hashlib.sha256(data).hexdigest()
    folder = OUT / args.object_id / digest[:16]
    folder.mkdir(parents=True, exist_ok=True)
    mesh = folder / 'cup.obj'
    if not mesh.exists():
        mesh.write_bytes(data)
    import trimesh
    tm = trimesh.Trimesh(verts, faces, process=False)
    descriptor = dict(schema='ego-07-object-mesh-v1', owner='07', objectId=args.object_id,
                      mesh_path='cup.obj', units='m', mesh_sha256=digest,
                      node07_profile_sha256=profile['sha256'], geometryMeters=g,
                      symmetry=dict(axisymmetric=True, local_axis=[0, 0, 1]),
                      origin='geometric_centre', watertight=bool(tm.is_watertight), volume_m3=float(abs(tm.volume)),
                      generator=dict(code='s7_cup_mesh.py', segments=args.segments),
                      consumers=['02 S2 FoundationPose (read only)', '04 (recommended instead of rebuilding)'],
                      semantics='derived from declared dimensions; not a scan of the physical cup')
    (folder / 'descriptor.json').write_text(json.dumps(descriptor, indent=1), encoding='utf8')
    return folder / 'descriptor.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--object-id', default='white_cup_2')
    parser.add_argument('--segments', type=int, default=64)
    args = parser.parse_args()
    path = write_mesh(args.object_id, args.segments)
    print(json.dumps(dict(descriptor=str(path), watertight=json.loads(path.read_text(encoding='utf8'))['watertight'])))


if __name__ == '__main__':
    main()
