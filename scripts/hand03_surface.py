"""03 hand surface: fixed 1024-point sampling of the 03 capsule hand (owner: 03).

The surface model: one capsule per finger bone along the SDK 25-joint chains (12 sectors x 3 rings, tip
cap, thumb base cap) and a palm slab (8 x 6 faces per side plus rims). Parameters live in
viewer/hand03-surface-model.json. (The touch-map editor now paints MANO LEFT faces instead; those integer
MANO face ids are not capsule ids and are ignored here, so sites use the default pad.) Sample i always lies on the same face at the same local weights,
so the topology (surface_face_id, surface_bone, surface_sensor_site) is fixed for a whole segment and
its sha256 (topologySha256) identifies it. Points are computed per frame from the 03 world joints
(recording_world); frames without a valid hand (no wrist) have surface_valid False everywhere.

Touch sites (v2, 2026-11-30): the map-derived blocks of hand03_contact.layout. A finger block lands on its capsule bone
(finger proximal / middle / distal -> bone 0 / 1 / 2; thumb metacarpal / proximal / distal -> 0 / 1 / 2), on the rings
its along-bone range covers (tip cap for the distal bone when it reaches 0.8) and on the 3 sectors around its around-bone
angle (sector 6 faces the palm, +30 deg per sector towards the little side). A palm block takes the palm-side slab faces
of its quarter (radial / ulnar x proximal / distal); a finger root block takes the distal-row palm faces under that
finger (thumb root: the palmar sectors of thumb bone 0). surface_sensor_site holds the block of each sample (-1: none);
anchors (S, K=32) sample each block's faces (anchorSource 'block').
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / 'outputs/toporetarget-human-pilot-20261026/viewer/hand03-surface-model.json'
SCHEMA = 'ego-03-hand-surface-30hz-v2'   # v2: touch sites = map-derived blocks (hand03_contact.layout)
ANCHOR_K = 32


def load_model(path=MODEL_PATH):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _norm(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > 0, n, 1.)


def faces(model, p):
    """[(face_id, finger_index or -1, bone_global, vertices (m,3), outward normal)] for one pose, JS order."""
    p = np.asarray(p, float)
    across = p[6] - p[21]
    up = (p[6] + p[11] + p[16] + p[21]) / 4 - (p[5] + p[10] + p[15] + p[20]) / 4
    n = _norm(np.cross(across, up))
    y = _norm(up - n * np.dot(up, n))
    R, L = model['ringSectors'], model['ringSegments']
    out = []
    for f, chain in enumerate(model['chains']):
        finger = model['fingers'][f]
        first = model['firstBoneChainIndex'][f]
        bones = [(chain[i], chain[i + 1]) for i in range(first, len(chain) - 1)]
        for b, (ia, ib) in enumerate(bones):
            a, c = p[ia], p[ib]
            d = _norm(c - a)
            ref = n - d * np.dot(n, d)
            if np.linalg.norm(ref) < 1e-6:
                ref = np.cross(d, [1., 0., 0.])
            ref = _norm(ref); e2 = np.cross(d, ref)
            r = model['radiusM'][f][min(b, 2)]
            bone = f * 3 + b

            def direction(k):
                t = 2 * np.pi * k / R
                return ref * np.cos(t) + e2 * np.sin(t)

            def ring(l, k):
                return a + (c - a) * (l / L) + direction(k) * r
            for l in range(L):
                for k in range(R):
                    out.append((f'{finger}.{b}.{l}.{k}', f, bone,
                                np.array([ring(l, k), ring(l + 1, k), ring(l + 1, k + 1), ring(l, k + 1)]), direction(k + .5)))
            if b == len(bones) - 1:
                apex = c + d * r
                for k in range(R):
                    out.append((f'{finger}.{b}.cap.{k}', f, bone, np.array([ring(L, k), apex, ring(L, k + 1)]),
                                _norm(direction(k + .5) + d)))
            if b == 0 and f == 0:
                apex = a - d * r
                for k in range(R):
                    out.append((f'{finger}.0.base.{k}', f, bone, np.array([ring(0, k + 1), apex, ring(0, k)]),
                                _norm(direction(k + .5) - d)))
    palm = model['palm']
    bottom = p[palm['bottomJoints']]; top = p[palm['topJoints']]
    U, V, h = palm['segmentsAcross'], palm['segmentsAlong'], palm['halfThicknessM']

    def polyline(points, u):
        s = u * (len(points) - 1); i = min(len(points) - 2, int(np.floor(s)))
        return points[i] + (points[i + 1] - points[i]) * (s - i)

    def P(u, v):
        lo, hi = polyline(bottom, u / U), polyline(top, u / U)
        return lo + (hi - lo) * (v / V)
    bone = 15
    for side in ('a', 'b'):
        off = n * (h if side == 'a' else -h)
        for i in range(U):
            for j in range(V):
                q = [P(i, j) + off, P(i + 1, j) + off, P(i + 1, j + 1) + off, P(i, j + 1) + off]
                out.append((f'palm.{side}.{i}.{j}', -1, bone, np.array(q if side == 'a' else q[::-1]), n if side == 'a' else -n))

    def rim(a, b, face_id, outward):
        out.append((face_id, -1, bone, np.array([a + n * h, b + n * h, b - n * h, a - n * h]), _norm(outward)))
    for j in range(V):
        rim(P(0, j), P(0, j + 1), f'palm.e.index.{j}', P(0, j) - P(U, j))
        rim(P(U, j), P(U, j + 1), f'palm.e.little.{j}', P(U, j) - P(0, j))
    for i in range(U):
        rim(P(i, 0), P(i + 1, 0), f'palm.e.wrist.{i}', -y)
    return out


def _quad_weights(points):
    """Bilinear weights of (u, v) points on a quad [p00, p10, p11, p01]."""
    return [np.array([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v]) for u, v in points]


def topology(model=None, blocks=None):
    """Fixed sampling: per sample (face index, vertex weights, bone, site) and the face table.

    blocks: hand03_contact.layout()['blocks'] (None: no touch sites)."""
    model = model or load_model()
    probe = faces(model, _rest_pose())
    face_ids = [fid for fid, *_ in probe]
    spec = model['samples']
    sample_face, sample_w = [], []
    extra = spec['extraWristRim']
    for index, (fid, finger, bone, verts, _) in enumerate(probe):
        if fid.startswith('palm.e.'):
            pts = [(.5, .5)]
            if fid.startswith('palm.e.wrist.') and extra > 0:
                pts = [(.3, .5), (.7, .5)]; extra -= 1
        elif fid.startswith('palm.'):
            pts = [(.25, .25), (.75, .25), (.25, .75), (.75, .75)]
        elif len(verts) == 4:
            pts = [(.5, .5)]
        else:
            pts = None
        for w in (_quad_weights(pts) if pts else [np.full(3, 1 / 3)]):
            sample_face.append(index); sample_w.append(np.pad(w, (0, 4 - len(w))))
    if len(sample_face) != spec['total']:
        raise ValueError(f'surface sampling gives {len(sample_face)} points, expected {spec["total"]}')
    face_bone = np.array([bone for _, _, bone, _, _ in probe], np.int8)
    face_finger = np.array([finger for _, finger, _, _, _ in probe], np.int8)
    sample_face = np.array(sample_face, np.int32)
    blocks = list(blocks or [])
    site_of_face = np.full(len(face_ids), -1, np.int16)
    chosen = _block_faces(probe, blocks) if blocks else []
    for k, idx in enumerate(chosen):
        free = [i for i in idx if site_of_face[i] == -1]
        site_of_face[free] = k
    S = len(blocks)
    anchor_index = np.full((S, ANCHOR_K), -1, np.int32); anchor_weight = np.zeros((S, ANCHOR_K), np.float32)
    source = []
    for k in range(S):
        idx = np.flatnonzero(np.isin(sample_face, chosen[k]))
        source.append('block' if len(idx) else 'none')
        if len(idx) > ANCHOR_K:
            idx = idx[np.round(np.linspace(0, len(idx) - 1, ANCHOR_K)).astype(int)]
        anchor_index[k, :len(idx)] = idx; anchor_weight[k, :len(idx)] = 1. / max(len(idx), 1)
    site_ids = [b['id'] for b in blocks]
    topo = dict(face_ids=face_ids, sample_face=sample_face, sample_weights=np.array(sample_w, np.float32),
                surface_face_id=sample_face, surface_bone=face_bone[sample_face],
                surface_finger=face_finger[sample_face], surface_sensor_site=site_of_face[sample_face],
                touch_site_anchor_index=anchor_index, touch_site_anchor_weight=anchor_weight, anchor_source=source,
                site_ids=site_ids)
    canon = dict(model=model, faceIds=face_ids, sampleFace=sample_face.tolist(),
                 sampleWeights=np.round(topo['sample_weights'], 6).tolist(), bone=topo['surface_bone'].tolist(),
                 sensorSite=topo['surface_sensor_site'].tolist(), anchorIndex=anchor_index.tolist(),
                 anchorWeight=np.round(anchor_weight, 6).tolist(), anchorSource=source, siteIds=site_ids)
    topo['topologySha256'] = hashlib.sha256(json.dumps(canon, sort_keys=True, separators=(',', ':'),
                                                       ensure_ascii=False).encode('utf-8')).hexdigest()
    return topo


CAPSULE_BONE = dict(finger=dict(proximal=0, middle=1, distal=2), thumb=dict(metacarpal=0, proximal=1, distal=2))
CAPSULE_FINGER = dict(thumb='thumb', index='index', middle='middle', ring='ring', little='pinky')


def _block_faces(probe, blocks):
    """Capsule face indices of each block (see the module doc), in the rest pose."""
    J = _rest_pose()
    across = J[20] - J[5]; across /= np.linalg.norm(across)
    up = (J[6] + J[21]) / 2 - (J[5] + J[20]) / 2; up /= np.linalg.norm(up)
    palm = [(i, np.mean(v[:4] if len(v) >= 4 else v, 0)) for i, (fid, _, _, v, _) in enumerate(probe) if fid.startswith('palm.b.')]
    pu = np.array([c @ across for _, c in palm]); pv = np.array([c @ up for _, c in palm])
    pu = (pu - pu.min()) / max(np.ptp(pu), 1e-9); pv = (pv - pv.min()) / max(np.ptp(pv), 1e-9)
    root_col = dict(index=(0., .25), middle=(.25, .5), ring=(.5, .75), little=(.75, 1.01))
    out = []
    for b in blocks:
        if b['finger'] == 'palm' or b['segment'] == 'root' and b['finger'] != 'thumb':
            if b['segment'] == 'root':
                lo, hi = root_col[b['finger']]
                idx = [i for (i, _), u, v in zip(palm, pu, pv) if v >= 5 / 6 - 1e-9 and lo <= u < hi]
            else:
                radial = b['face'] == 'radial'; proximal = b['segment'] == 'proximal'
                idx = [i for (i, _), u, v in zip(palm, pu, pv) if v < 5 / 6 - 1e-9 and (u < .5) == radial and (v < .5) == proximal]
            out.append(idx); continue
        cf = CAPSULE_FINGER[b['finger']]
        seg = 'metacarpal' if b['segment'] == 'root' else b['segment']
        bone = CAPSULE_BONE['thumb' if b['finger'] == 'thumb' else 'finger'].get(seg)
        lo, hi = b.get('alongRange') or [0., 1.]
        rings = [r for r in range(3) if r / 3 < hi + 1e-9 and (r + 1) / 3 > lo - 1e-9] or [0, 1, 2]
        centre = 6 + (0. if b.get('aroundDeg') is None or b['segment'] == 'root' else b['aroundDeg']) / 30.
        sectors = {int(round(centre + d)) % 12 for d in (-1, 0, 1)}
        idx = []
        for i, (fid, _, _, _, _) in enumerate(probe):
            parts = fid.split('.')
            if parts[0] != cf or parts[1] != str(bone):
                continue
            if parts[2] == 'cap':
                if bone == 2 and hi >= .8 and int(parts[3]) in sectors:
                    idx.append(i)
            elif parts[2] != 'base' and int(parts[2]) in rings and int(parts[3]) in sectors:
                idx.append(i)
        out.append(idx)
    return out


def _rest_pose():
    # Any non-degenerate left-hand pose gives the same face list (face ids do not depend on the pose).
    return np.array([[0, 0, 0], [-.0179, .0292, .0253], [-.0228, .0523, .058], [-.0344, .0536, .0884], [-.0456, .0535, .1167],
                     [-.0016, .0211, .0148], [.011, .0374, .0856], [.0003, .0359, .1275], [-.0169, .0329, .1498], [-.0355, .0292, .1625],
                     [.0022, .0071, .0163], [.0164, .0095, .0857], [.0108, .0064, .1284], [.0054, .0037, .1611], [-.0033, .0014, .1854],
                     [.0005, -.0065, .0163], [.0059, -.0131, .0818], [.0017, -.0218, .1209], [.0029, -.0278, .1487], [.0016, -.0327, .1706],
                     [-.0025, -.019, .0152], [-.0013, -.0378, .0752], [-.0014, -.0429, .1046], [-.0015, -.0463, .1223], [-.0085, -.048, .1388]])


def surface(joints, valid, topo, model=None):
    """(points (n,1024,3), normals (n,1024,3), valid (n,1024)) from world joints (n,25,3)."""
    model = model or load_model()
    joints = np.asarray(joints, float); valid = np.asarray(valid, bool)
    n, S = len(joints), len(topo['sample_face'])
    points = np.full((n, S, 3), np.nan, np.float32); normals = np.full((n, S, 3), np.nan, np.float32)
    ok = valid & np.isfinite(joints).all(axis=(1, 2))
    w = topo['sample_weights']
    for t in np.flatnonzero(ok):
        fs = faces(model, joints[t])
        verts = np.zeros((len(fs), 4, 3)); nrm = np.zeros((len(fs), 3))
        for i, (_, _, _, v, nn) in enumerate(fs):
            verts[i, :len(v)] = v; nrm[i] = nn
        verts = verts[topo['sample_face']]
        points[t] = np.einsum('sk,skj->sj', w, verts)
        normals[t] = nrm[topo['sample_face']]
    return points, normals, np.repeat(ok[:, None], S, axis=1)


def contact_state(site_contact, tactile_valid):
    """(n, S) int8: 1 contact, 0 no contact, -1 unknown (no valid tactile sample for the frame)."""
    c = np.asarray(site_contact, bool); v = np.asarray(tactile_valid, bool)
    return np.where(v[:, None], c.astype(np.int8), np.int8(-1)).astype(np.int8)


def surface_npz(times, joints, valid, blocks=None, confidence=None, joint_sigma=None, model=None):
    """(npz bytes, receipt block) for hand-surface-30hz.npz."""
    model = model or load_model()
    topo = topology(model, blocks)
    points, normals, ok = surface(joints, valid, topo, model)
    arrays = dict(source_times_s=np.asarray(times, float), surface_points_m=points, surface_normals=normals, surface_valid=ok,
                  surface_face_id=topo['surface_face_id'], surface_bone=topo['surface_bone'], surface_finger=topo['surface_finger'],
                  surface_sensor_site=topo['surface_sensor_site'], surface_face_names=np.array(topo['face_ids']),
                  touch_site_ids=np.array(topo['site_ids'], dtype='<U32'), touch_site_anchor_index=topo['touch_site_anchor_index'],
                  touch_site_anchor_weight=topo['touch_site_anchor_weight'])
    notes = {}
    if confidence is not None:
        arrays['surface_confidence'] = np.where(ok[:, 0], np.asarray(confidence, float), 0.).astype(np.float32)
    else:
        notes['surface_confidence'] = 'not provided by this method'
    if joint_sigma is not None:
        arrays['joint_uncertainty_m'] = np.asarray(joint_sigma, np.float32)
    else:
        notes['joint_uncertainty_m'] = 'not provided by this method'
    buf = io.BytesIO(); np.savez_compressed(buf, **arrays)
    receipt = dict(schema=SCHEMA, model=model['model'], modelFile='viewer/hand03-surface-model.json',
                   topologySha256=topo['topologySha256'], points=int(len(topo['sample_face'])), faces=len(topo['face_ids']),
                   frame='recording_world', units='m', validFrames=int(ok[:, 0].sum()),
                   anchorK=ANCHOR_K, anchorSource=dict(zip(topo['site_ids'], topo['anchor_source'])),
                   sensorSiteSource='operator touch map surface.faces; -1 where no mapped site covers the sample',
                   missingFields=notes, normals='outward face normal of the capsule/palm face holding the sample')
    return buf.getvalue(), receipt, topo
