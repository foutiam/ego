"""The interaction-object model for 02 S4: every object-specific parameter, read from 07 in one place.

Nothing here is cup specific. From 07 (object prior via ego_object_priors.resolve and the 07 mesh descriptor
viewer/objects07/<id>/*/descriptor.json) it reads:
  * detection text: prior/descriptor 'detectionText', else a noun from the 07 model kind (cup, bottle, box,
    sphere, ...) plus the prior's colour word when it declares one; source recorded in `provenance`;
  * the mesh (OBJ, metres, origin as declared by the descriptor), its bounding extents and diameter;
  * symmetry: the descriptor's declaration ('axisymmetric' + local_axis), else measured from the mesh (rotations
    about each principal axis that map the vertex set onto itself within 1 % of the diameter);
  * stable resting poses: faces of the convex hull whose centroid projects inside the face (static stability),
    each with its outward normal and support height (the hull's lowest point along that normal);
Generic camera model (fisheye stereo from the recording calibration) for projecting the mesh.

Pose convention: (c, R) = object origin in the world and rotation world<-object. For a symmetric object the
symmetry axis is the object z after `align` (R_align), so a caller may pass only the axis (3,) instead of R.
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
VIEWER = HERE.parent
ROOT = VIEWER.parents[2]
for p in (str(ROOT / 'code'), str(ROOT / 'scripts'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

MODEL_NOUN = {'axisymmetric_cup_frustum': 'cup', 'cup': 'cup', 'mug': 'mug', 'bottle': 'bottle', 'box': 'box',
              'cylinder': 'cylinder', 'sphere': 'ball', 'can': 'can', 'bowl': 'bowl'}
COLOURS = {'白': 'white', '黑': 'black', '红': 'red', '蓝': 'blue', '绿': 'green', '黄': 'yellow', '灰': 'grey',
           'white': 'white', 'black': 'black', 'red': 'red', 'blue': 'blue', 'green': 'green', 'yellow': 'yellow'}


def _load_obj(path):
    v, f = [], []
    for line in Path(path).read_text(encoding='utf8', errors='replace').splitlines():
        if line.startswith('v '):
            v.append([float(x) for x in line.split()[1:4]])
        elif line.startswith('f '):
            idx = [int(x.split('/')[0]) - 1 for x in line.split()[1:]]
            for k in range(1, len(idx) - 1):
                f.append([idx[0], idx[k], idx[k + 1]])
    return np.asarray(v, float), np.asarray(f, int)


def fill_triangles(uv, F, shape):
    """Union of the projected triangles (uint8 0/1). 2026-12-01: one cv2.fillPoly call with many polygons fills by
    even-odd parity, so overlapping triangles (front + back of a closed mesh) cancelled; each triangle is filled on
    its own (same cost)."""
    import cv2
    m = np.zeros(shape, np.uint8)
    for tri in np.round(np.asarray(uv)[np.asarray(F)]).astype(np.int32):
        cv2.fillConvexPoly(m, tri, 1)
    return m


def _rot_about(axis, ang):
    a = axis / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def _align_z(axis):
    """Rotation R_align (object <- aligned) whose z column is `axis`."""
    z = np.asarray(axis, float) / np.linalg.norm(axis)
    x = np.cross([0, 1., 0], z) if abs(z[1]) < .9 else np.cross([1., 0, 0], z)
    x /= np.linalg.norm(x)
    return np.c_[x, np.cross(z, x), z]


def measure_symmetry(V, tol_frac=.01, steps=12):
    """Continuous rotational symmetry axis of a vertex set (object frame) or None."""
    from scipy.spatial import cKDTree
    c = V.mean(0)
    X = V - c
    diam = float(np.linalg.norm(V.max(0) - V.min(0)))
    tree = cKDTree(X)
    axes = np.linalg.svd(X, full_matrices=False)[2]
    for ax in axes:
        ok = True
        for k in range(1, steps):
            Y = X @ _rot_about(ax, 2 * np.pi * k / steps).T
            if np.percentile(tree.query(Y)[0], 95) > tol_frac * diam:
                ok = False
                break
        if ok:
            return ax
    return None


def _rot_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def measure_discrete(V, tol_frac=.01):
    """(2026-12-01) 180 deg rotations about the principal axes that map the vertex set onto itself within tol_frac of
    the diameter (95th percentile), as rotations about the object origin; [] when none (or the origin is not the
    vertex centre). Only for a model WITHOUT a declaration: geometry only, its texture is unchecked."""
    from scipy.spatial import cKDTree
    diam = float(np.linalg.norm(V.max(0) - V.min(0)))
    c = V.mean(0)
    if np.linalg.norm(c) > tol_frac * diam:
        return []
    X = V - c
    tree = cKDTree(X)
    out = []
    for ax in np.linalg.svd(X, full_matrices=False)[2]:
        R = 2 * np.outer(ax, ax) - np.eye(3)
        if np.percentile(tree.query(X @ R.T)[0], 95) <= tol_frac * diam:
            out.append(R)
    return out


class SymmetryGroup:
    """(2026-12-01) The object's rotational symmetry: one object-independent interface for every 02 consumer.

    kind 'continuous_axis' (axis, object frame), 'discrete' (rotations S, object frame, identity first: poses R and
    R S look the same) or 'none'. Source order: the descriptor's `symmetry.kind` (1.5 / 07), else the legacy
    axisymmetric + local_axis declaration, else measured from the mesh (continuous axis as before; otherwise 180 deg
    turns about the principal axes, visual 'unchecked'), else none. `visual` 'plain': the model looks the same under
    the group (FoundationPose may merge its hypotheses); 'textured' / 'unchecked': geometry only. Pose continuity and
    the physical checks use the geometric group in every case: a real 180 deg turn between two exposures is not
    possible, so the nearest equivalent is the continuous reading."""

    def __init__(self, kind='none', axis=None, rotations=None, source='none', visual='plain'):
        if kind not in ('continuous_axis', 'discrete', 'none'):
            raise ValueError(f'unknown symmetry kind {kind!r}')
        self.kind, self.source, self.visual = kind, source, visual
        self.axis = None
        if kind == 'continuous_axis':
            a = np.asarray(axis, float)
            self.axis = a / np.linalg.norm(a)
        rots = [np.eye(3)]
        if kind == 'discrete':
            for R in rotations or []:
                R = np.asarray(R, float).reshape(3, 3)
                if not (np.allclose(R @ R.T, np.eye(3), atol=1e-6) and np.linalg.det(R) > 0):
                    raise ValueError('symmetry rotation is not a proper rotation')
                if not any(np.allclose(R, Q, atol=1e-6) for Q in rots):
                    rots.append(R)
            if len(rots) == 1:
                self.kind = 'none'
        self.rotations = np.stack(rots)

    @classmethod
    def from_descriptor(cls, sym, V=None):
        sym = sym or {}
        kind = sym.get('kind') or (sym.get('type') if sym.get('type') in ('none', 'discrete', 'continuous_axis') else None)
        src = sym.get('source')
        if kind == 'continuous_axis':
            return cls('continuous_axis', axis=sym.get('axis') or sym.get('local_axis') or [0, 0, 1.],
                       source='07 descriptor' if src in (None, 'declared') else f'descriptor ({src})',
                       visual=sym.get('visual', 'plain'))
        if kind == 'discrete':
            return cls('discrete', rotations=sym.get('rotations'), source=f"descriptor ({src or 'declared'})",
                       visual=sym.get('visual', 'unchecked'))
        if kind == 'none':
            return cls('none', source=f"descriptor ({src or 'declared'})", visual=sym.get('visual', 'unchecked'))
        if sym.get('axisymmetric') and sym.get('local_axis'):
            return cls('continuous_axis', axis=sym['local_axis'], source='07 descriptor')
        if V is None:
            return cls('none', source='none (no declaration)')
        axis = measure_symmetry(V)
        if axis is not None:
            return cls('continuous_axis', axis=axis, source='measured from the 07 mesh')
        rots = measure_discrete(V)
        if rots:
            return cls('discrete', rotations=rots, source='measured from the 07 mesh', visual='unchecked')
        return cls('none', source='none (measured)')

    @property
    def appearance_symmetric(self):
        """The model's appearance is invariant under the group (FoundationPose may merge hypotheses)."""
        return self.kind != 'none' and self.visual == 'plain'

    def equivalents(self, R):
        """R S for every group element (discrete; none -> [R])."""
        return np.asarray(R, float) @ self.rotations

    def canonical(self, R, ref):
        """The equivalent of rotation R (world<-object) nearest to ref (continuous / none / no ref: R unchanged)."""
        R = np.asarray(R, float)
        if self.kind != 'discrete' or ref is None:
            return R
        ref = np.asarray(ref, float)
        cands = self.equivalents(R)
        return cands[int(np.argmin([_rot_deg(ref.T @ C) for C in cands]))]

    def rot_distance(self, A, B):
        """Smallest angle (deg) between two orientations modulo the group: rotations (3, 3), or for a continuous
        group also axes (3,) (the angle between the signed axes)."""
        A, B = np.asarray(A, float), np.asarray(B, float)
        if self.kind == 'continuous_axis':
            a = A @ self.axis if A.ndim == 2 else A
            b = B @ self.axis if B.ndim == 2 else B
            return float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))
        return min(_rot_deg(B.T @ C) for C in self.equivalents(A))

    def symmetry_tfs(self):
        """4x4 FoundationPose symmetry transforms of a discrete / no group (identity unless appearance-symmetric);
        the continuous axis keeps its own angle sampling in s4_track."""
        rots = self.rotations if self.appearance_symmetric else np.eye(3)[None]
        out = np.tile(np.eye(4), (len(rots), 1, 1))
        out[:, :3, :3] = rots
        return out

    def describe(self):
        return dict(kind=self.kind, source=self.source, visual=self.visual,
                    axis=None if self.axis is None else [round(float(x), 6) for x in self.axis],
                    rotations=[np.round(R, 6).tolist() for R in self.rotations] if self.kind == 'discrete' else None)

    def sha256(self):
        """Hash of what changes results: kind, axis, rotations, visual (not the source wording)."""
        import hashlib
        d = self.describe()
        d.pop('source')
        return hashlib.sha256(json.dumps(d, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def stable_poses(V, min_prob=.02):
    """Statically stable resting faces of the convex hull: [(normal_obj (outward), height_m, probability)]."""
    from scipy.spatial import ConvexHull
    hull = ConvexHull(V)
    com = V.mean(0)
    out = {}
    for eq, simplex in zip(hull.equations, hull.simplices):
        n, d = eq[:3], eq[3]                  # n . x + d <= 0 inside, n outward
        key = tuple(np.round(n, 3))
        P = V[simplex]
        # the centroid must project inside the (merged coplanar) face: test against this facet's support polygon
        out.setdefault(key, dict(normal=n, d=d, pts=[]))['pts'].append(P)
    res = []
    for key, f in out.items():
        n, d = f['normal'], f['d']
        pts = np.concatenate(f['pts'])
        proj = com - (n @ com + d) * n
        u = _align_z(n)
        q = (pts - proj) @ u[:, :2]
        from scipy.spatial import ConvexHull as CH, Delaunay
        try:
            inside = Delaunay(q[CH(q).vertices]).find_simplex(np.zeros(2)) >= 0
        except Exception:
            inside = False
        if inside:
            area = float(CH(q).volume) if len(q) >= 3 else 0.
            res.append(dict(normal=(-n).tolist(), height=float(-(n @ com + d)), area=area))
    tot = sum(r['area'] for r in res) or 1.
    res = [dict(r, probability=r['area'] / tot) for r in res]
    return sorted([r for r in res if r['probability'] >= min_prob], key=lambda r: -r['probability'])


def descriptor_for(object_id, selection=None):
    """(descriptor path, pinned sha256 | None). A selection carrying descriptorUrl + descriptorSha256 (02 source
    '07_mesh') pins that exact descriptor and verifies its bytes; otherwise the newest objects07/<id>/*/descriptor.json
    (the behaviour every result before 2026-11-30 used)."""
    sel = selection or {}
    if sel.get('descriptorUrl'):
        import hashlib
        if sel.get('modelId') not in (None, object_id):
            raise ValueError(f"pinned 07 descriptor is for {sel.get('modelId')!r}, not {object_id!r}")
        if str(sel['descriptorUrl']).startswith('objects07://'):
            # 1.5 reconstructed model (logical URL): the 06 library copy, else the segment-local cache
            import s015_object_model as N
            p = N.descriptor_path(sel['descriptorUrl']).resolve()
            if not str(sel['descriptorUrl'])[len('objects07://'):].startswith(f'{object_id}/') or p.name != 'descriptor.json' \
                    or not any(r.resolve() in p.parents for r in (_data_root.viewer_data() / 'objects07' / str(object_id), _data_root.viewer_data() / 'computed')):
                raise ValueError(f"pinned descriptor {sel['descriptorUrl']!r} is not a {object_id} model")
        else:
            p = (_data_root.join(VIEWER.parent, sel['descriptorUrl'])).resolve()
            lib = (_data_root.viewer_data() / 'objects07' / str(object_id)).resolve()
            if lib not in p.parents or p.name != 'descriptor.json':
                raise ValueError(f"pinned 07 descriptor {sel['descriptorUrl']!r} is not in objects07/{object_id}")
        if not p.is_file():
            raise ValueError(f"pinned 07 descriptor missing: {sel['descriptorUrl']}")
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if sha != sel.get('descriptorSha256'):
            raise ValueError(f"pinned 07 descriptor changed: {sel['descriptorUrl']} sha256 {sha} != {sel.get('descriptorSha256')}")
        return p, sha
    desc_path = sorted((_data_root.viewer_data() / 'objects07' / str(object_id)).glob('*/descriptor.json'))
    if not desc_path:
        raise ValueError(f'07 has no mesh for {object_id} (run object_mesh_s7_parametric or provide a 07 mesh)')
    return desc_path[-1], None


class ObjectModel:
    def __init__(self, object_id, calibration, image_width, selection=None):
        from ego_capture import hand_openxr_tracking as projection
        from ego_object_priors import resolve
        self.projection = projection
        self.object_id = object_id
        self.descriptor_path, self.descriptor_sha256 = descriptor_for(object_id, selection)
        try:
            prior = resolve(object_id)
        except Exception:
            # 2026-12-01 (node 1.5): a pinned reconstructed model (objects07/rec-...) has no 07 catalog prior; its
            # descriptor carries the label / detectionText. Unpinned objects still need the catalog.
            if not self.descriptor_sha256:
                raise
            prior = {}
        desc = json.loads(self.descriptor_path.read_text(encoding='utf8'))
        self.V, self.F = _load_obj(self.descriptor_path.parent / desc['mesh_path'])
        self.extents = (self.V.max(0) - self.V.min(0)).tolist()
        self.diameter = float(np.linalg.norm(self.V.max(0) - self.V.min(0)))
        # 2026-12-01: one symmetry group (descriptor `symmetry.kind` first); symmetry_axis stays the continuous axis
        # only, so every axisymmetric (cup) path is unchanged
        self.symmetry = SymmetryGroup.from_descriptor(desc.get('symmetry'), self.V)
        sym_source = self.symmetry.source
        self.symmetry_axis = self.symmetry.axis
        self.R_align = _align_z(self.symmetry_axis) if self.symmetry_axis is not None else np.eye(3)
        self.stable = stable_poses(self.V)
        snapshot_kind = None
        try:
            from object_profiles import profile_snapshot
            snapshot_kind = profile_snapshot(object_id).get('model_kind')
        except Exception:
            pass
        text = prior.get('detectionText') or desc.get('detectionText')
        if text:
            text_source = '07 detectionText'
        else:
            noun = MODEL_NOUN.get(snapshot_kind or '', 'object')
            colour = next((v for k, v in COLOURS.items() if k in str(prior.get('label', '')) + ' ' + str(prior.get('id', ''))), None)
            text = f"a {colour + ' ' if colour else ''}{noun}."
            text_source = f'07 model kind {snapshot_kind!r} + label colour'
        self.detection_text = text
        noun = MODEL_NOUN.get(snapshot_kind or '', 'object')
        # competitors: other objects of the same kind plus the hand (object independent rule)
        self.competitor_text = f'a {noun}. a hand. a glove.'
        intr = calibration['reported']
        base = projection.FisheyeCamera.from_intrinsics('0', intr['/ego/camera/0/intrinsics'])
        scale = float(image_width) / getattr(base, 'width', 1920)
        self.cams = [projection.FisheyeCamera.from_intrinsics(str(i), intr[f'/ego/camera/{i}/intrinsics'], scale=scale) for i in (0, 1)]
        stereo = projection.StereoGeometry.from_device_transform(*self.cams, calibration['reported_transforms']['/ego/camera/1/extrinsics'])
        self.r10 = stereo.rotation.T
        self.t10 = -self.r10 @ stereo.translation
        # a light vertex subset for projections
        step = max(1, len(self.V) // 600)
        self.Vs = self.V[::step]
        self.provenance = dict(objectId=object_id, descriptor=str(self.descriptor_path), meshSha256=desc.get('mesh_sha256'),
                               detectionText=text, detectionTextSource=text_source, competitorText=f'a {MODEL_NOUN.get(snapshot_kind or "", "object")}. a hand. a glove.', extentsM=self.extents,
                               symmetryAxisObject=None if self.symmetry_axis is None else self.symmetry_axis.tolist(),
                               symmetrySource=sym_source, stablePoses=len(self.stable), origin=desc.get('origin'),
                               genericDefaults='projection, support and grip rules are object independent')
        if self.symmetry.kind != 'continuous_axis':   # 2026-12-01: cup provenance stays byte-identical
            self.provenance.update(symmetry=self.symmetry.describe(), symmetrySha256=self.symmetry.sha256())
        if self.descriptor_sha256:      # pinned (02 source '07_mesh') only: unpinned provenance stays byte-identical
            self.provenance.update(descriptorSha256=self.descriptor_sha256, descriptorPinned=True)

    # ---- pose helpers ----
    def rotation(self, R_or_axis):
        """World<-object rotation from a full R or, for a symmetric object, from the symmetry axis (world)."""
        a = np.asarray(R_or_axis, float)
        if a.shape == (3, 3):
            return a
        if self.symmetry_axis is None:
            raise ValueError('a full rotation is required for an object without a symmetry axis')
        return _align_z(a / np.linalg.norm(a)) @ self.R_align.T

    def axis_world(self, R):
        return None if self.symmetry_axis is None else np.asarray(R) @ self.symmetry_axis

    def camera_points(self, c, R_or_axis, feature, dense=False):
        R = self.rotation(R_or_axis)
        P = (self.V if dense else self.Vs) @ R.T + np.asarray(c, float)
        xyz = P @ feature['R'].T + feature['t']
        if feature['eye']:
            xyz = xyz @ self.r10.T + self.t10
        return xyz

    def polygon(self, c, R_or_axis, feature):
        """Convex outline of the projected mesh (pixels) -- CupModel.polygon compatible."""
        import cv2
        xyz = self.camera_points(c, R_or_axis, feature)
        if (xyz[:, 2] <= .05).any():
            raise ValueError('object behind the camera')
        uv = self.projection.project_points(xyz, self.cams[feature['eye']])
        return uv[cv2.convexHull(uv.astype(np.float32), returnPoints=False).ravel()]

    def silhouette(self, c, R_or_axis, feature, shape):
        """Filled projection of the mesh faces (exact for concave objects)."""
        import cv2
        xyz = self.camera_points(c, R_or_axis, feature, dense=True)
        if (xyz[:, 2] <= .05).any():
            return None
        uv = self.projection.project_points(xyz, self.cams[feature['eye']])
        m = fill_triangles(uv, self.F, shape)
        # thin projected triangles leave pinholes after rounding: close them (does not change the outline)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        return m > 0

    def lowest_height(self, c, R_or_axis, n, off):
        """Height of the object's lowest point above the plane n.x + off = 0 (n up)."""
        R = self.rotation(R_or_axis)
        return float(np.min((self.V @ R.T + np.asarray(c)) @ n) + off)
