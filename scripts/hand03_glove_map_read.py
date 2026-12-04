"""03 reader of the 01 glove touch map (code/ego_hand/glove_touch_maps.py, schema glove-touch-map-v2). Owner: 03.

01 (设备与标定 → 手套触觉映射) owns the map: six hand regions (thumb, index, middle, ring, little, palm), each with a
kind (pressure | bend), its 23 x 20 glove cells, two grid directions (proximalToDistal, radialToUlnar, each +row/-row/
+col/-col) and the MANO LEFT faces painted for it. 03 never writes it; it reads resolve(recordingId) and records the
map's sha256 as inputPortsSha256.touchMap. A recording without a bound map uses the in-memory legacy map built from
its calibration touch sites (glove_touch_maps.legacy_map; sha256 null).

Where each cell lands on the hand comes from 01's glove cell -> MANO surface weights W
(code/ego_hand/glove_surface_weights.weights: each painted region unfolded to the unit square, u thumb -> little,
v proximal -> distal, cells as bilinear tents, W faces x cells with every column summing to 1; bend cells inside a
pressure region's grid follow its unfolding). 03 records both the map sha256 (touchMap) and W's weightsSha256
(touchWeights). map_cells (v1: 03's own nearest-face placement) is kept only for comparison.

Binding kinds (glove_touch_maps.resolve): 'station_latest' (no explicit binding: the latest version of the station
档案, so a new version changes touchMap and marks 03 results stale) and 'pinned' (an explicit binding to one version;
glove_touch_maps calls it 'explicit'). 'legacy_unbound' = no map at all, the calibration-site legacy map in memory.
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'code') not in sys.path:
    sys.path.insert(0, str(ROOT / 'code'))
# The MANO hand mesh is 01's calibration asset (dependency direction 01 -> 03 -> 04): 03 reads it where 01's
# glove_surface_weights says it is (01's outputs/capture-station/calibration/hand-mesh/, ego_capture.hand_mesh) and never
# writes it.
from ego_hand.glove_surface_weights import MANO_SURFACE   # noqa: E402
REGIONS = ('thumb', 'index', 'middle', 'ring', 'little', 'palm')      # glove-touch-map-v2 order
FINGER_REGIONS = REGIONS[:5]                                          # = 03 finger order thumb, index, middle, ring, pinky
COLS = 20


def load_mano():
    return json.loads(MANO_SURFACE.read_text(encoding='utf8'))


BINDING_KINDS = {'station_latest': 'station_latest', 'explicit': 'pinned', 'pinned': 'pinned'}


class MapUnavailable(LookupError):
    """The recording has no glove map at all (01 resolve gives None); workflow_03_seg reports 01's reason."""


def resolve(recording_id, calibration=None, *, side=None):
    """(map body, info{status, bindingKind, id, version, sha256, path, binding, source, hand, weights...}) of the map
    01 binds to the recording (glove_touch_maps.resolve as delivered; owner 2026-11-30: no hand check, no refusal).
    No legacy fallback: a recording without any map raises MapUnavailable with 01's reason. `calibration` and `side`
    are ignored (kept for old callers); info records the map's hand, the binding source and the sha256 / W hashes."""
    from ego_hand import glove_touch_maps as gtm
    got = gtm.resolve(recording_id)
    if got is None:
        raise MapUnavailable(f'录制 {recording_id} 没有手套触觉映射：{gtm.resolve_reason(recording_id)}')
    if got is not None:
        path = _data_root.resolve(got['path'])
        kind = BINDING_KINDS.get((got.get('binding') or {}).get('kind'), (got.get('binding') or {}).get('kind'))
        body = got['map']
        info = dict(status=kind, bindingKind=kind, id=got['id'], version=got['version'], sha256=got['sha256'],
                    path=_data_root.rel(path, ROOT).as_posix() if _data_root.within(path, ROOT) else str(path),
                    binding=got['binding'], source=(got.get('binding') or {}).get('source'), profileId=body.get('profileId'),
                    name=body.get('name'), hand=body.get('hand'),
                    surfaceModel=body.get('surfaceModel'), mirroredFrom=body.get('mirroredFrom'),
                    schema=body.get('schema'), mapStatus=body.get('status'))
        entry = dict(map=body, sha256=got['sha256'], id=got['id'])
    else:
        if calibration is None:
            raise LookupError(f'录制 {recording_id} 没有手套触觉映射，也没有给出录制标定')
        body = gtm.legacy_map(calibration['touch_sites'], source='03 in-memory legacy map (no bound glove map)', mano_doc=load_mano())
        info = dict(status='legacy_unbound', bindingKind='legacy_unbound', id=None, version=None, sha256=None, path=None,
                    binding=None, schema=body.get('schema'), mapStatus=body.get('status'))
        entry = dict(map=body, sha256=None, id=None)
    W = weights_of(entry)
    info.update(weightsSha256=W['weightsSha256'], weightsAlgorithm=W['algorithmVersion'],
                manoSurfaceSha256=W['manoSurfaceSha256'],
                weightRegions=[dict(region=r['region'], kind=r['kind'], status=r['status'], grade=r.get('grade'),
                                    error=r.get('error'), followsRegion=r.get('followsRegion')) for r in W['regions']])
    body = dict(body, _weights=W)
    return body, info


def weights_of(entry):
    """W (glove_surface_weights.weights; cached per mapId by 01; an unbound legacy map is computed in memory)."""
    from ego_hand import glove_surface_weights as gsw
    if entry.get('sha256'):
        return gsw.weights(entry)
    return gsw.compute(entry['map'], None)


def cell_table(W):
    """[{region, kind, r, c, byte, faces [[face, weight]], u [u0, u1], v [v0, v1]}] in W.cells order: the faces of each
    cell from its W column (weights sum to 1) and its rectangle on the region's unit square (u thumb -> little,
    v proximal -> distal)."""
    cells = W['cells']; n = len(cells)
    cols = [[] for _ in range(n)]
    for f, k, w in zip(W['W']['faces'], W['W']['cells'], W['W']['weights']):
        cols[int(k)].append((int(f), float(w)))
    uv = [None] * n
    for reg in W['regions']:
        if reg.get('status') != 'ok' or not reg.get('cellRange') or not reg.get('cellUV'):
            continue
        a, b = reg['cellRange']; c = reg['cellUV']
        for k in range(a, b):
            u, v = c['u'][k - a], c['v'][k - a]
            uv[k] = ([round(u - c['du'] / 2, 4), round(u + c['du'] / 2, 4)], [round(v - c['dv'] / 2, 4), round(v + c['dv'] / 2, 4)])
    out = []
    for k, cell in enumerate(cells):
        u, v = uv[k] if uv[k] else (None, None)
        out.append(dict(region=cell['region'], kind=cell['kind'], r=cell['r'], c=cell['c'], byte=6 + COLS * cell['r'] + cell['c'],
                        faces=[[f, round(w, 5)] for f, w in sorted(cols[k], key=lambda x: -x[1])], u=u, v=v))
    return out


def regions_of(body):
    """{(region, kind): {cells [(r, c)], bytes [...], direction {..}, faces [...]}} of a glove-touch-map-v2 body."""
    out = {}
    for row in body['regions']:
        cells = [tuple(int(v) for v in c) for c in row.get('cells') or []]
        out[(row['region'], row.get('kind', 'pressure'))] = dict(
            cells=cells, bytes=[6 + COLS * r + c for r, c in cells], direction=row.get('direction'),
            faces=[int(f) for f in row.get('surfaceFaces') or []])
    return out


def finger_bytes(body):
    """5 byte lists (thumb..little pressure regions) for the per-finger signal."""
    regs = regions_of(body)
    return [regs.get((name, 'pressure'), {}).get('bytes', []) for name in FINGER_REGIONS]


def _grid(cells, direction):
    a = np.asarray(cells, float).reshape(-1, 2)
    coord = {'row': a[:, 0], 'col': a[:, 1]}
    along = (1 if direction['proximalToDistal'][0] == '+' else -1) * coord[direction['proximalToDistal'][1:]]
    across = (1 if direction['radialToUlnar'][0] == '+' else -1) * coord[direction['radialToUlnar'][1:]]
    return along - along.min(), across - across.min()


def map_cells(body, mano=None):
    """{(region, kind): [{r, c, faces, along [a0, a1], across [b0, b1], sharedNearestFace}]} for regions with cells,
    a direction and painted faces."""
    mano = mano or load_mano()
    v = np.asarray(mano['vertices'], float); F = np.asarray(mano['faces'], int); centre = v[F].mean(axis=1)
    up = np.asarray(mano['frame']['up'], float); across_hand = np.asarray(mano['frame']['across'], float)
    out = {}
    for key, reg in regions_of(body).items():
        cells, faces = reg['cells'], np.asarray(reg['faces'], int)
        if not cells or not len(faces) or not reg['direction']:
            out[key] = [dict(r=r, c=c, faces=[], along=None, across=None, sharedNearestFace=False) for r, c in cells]
            continue
        X = centre[faces]
        if key[0] == 'palm':
            ax_a, ax_b = up, across_hand
        else:
            ax_a = np.linalg.svd(X - X.mean(0), full_matrices=False)[2][0]
            if ax_a @ up < 0:
                ax_a = -ax_a
            ax_b = across_hand - ax_a * (across_hand @ ax_a); ax_b /= max(np.linalg.norm(ax_b), 1e-12)
        def frac(x):
            lo, hi = np.quantile(x, .02), np.quantile(x, .98)
            return np.clip((x - lo) / max(hi - lo, 1e-9), 0, 1)
        fa, fb = frac(X @ ax_a), frac(X @ ax_b)
        ga, gb = _grid(cells, reg['direction']); na, nb = ga.max() + 1, gb.max() + 1
        ca, cb = (ga + .5) / na, (gb + .5) / nb
        d = ((fa[:, None] - ca[None]) * na) ** 2 + ((fb[:, None] - cb[None]) * nb) ** 2
        owner = d.argmin(axis=1)
        rows = []
        for k, (r, c) in enumerate(cells):
            mine = faces[owner == k]; shared = not len(mine)
            if shared:
                mine = faces[[int(d[:, k].argmin())]]
            rows.append(dict(r=int(r), c=int(c), faces=[int(f) for f in mine], sharedNearestFace=shared,
                             along=[round(float(ga[k] / na), 4), round(float((ga[k] + 1) / na), 4)],
                             across=[round(float(gb[k] / nb), 4), round(float((gb[k] + 1) / nb), 4)]))
        out[key] = rows
    return out


def delivery_side(segment):
    """The hand of the segment's 01 delivery (handSamples.side), or None without a delivery."""
    try:
        from workflow_03_seg import delivery
        d = delivery(segment)
    except Exception:
        return None
    return str((((d or {}).get('manifest') or {}).get('ports') or {}).get('handSamples', {}).get('side') or '').lower() or None


def for_segment(segment, side=None):
    """(body, info) of the map 01 binds to the segment's recording (MapUnavailable when there is none)."""
    return resolve(segment.recording_id)
