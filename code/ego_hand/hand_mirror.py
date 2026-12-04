"""Mirror a glove touch map and its MANO surface weights W to the other hand (01 设备与标定; read by 03 / 04).

Rule (from the official MANO v1.2 models, scripts/export_mano_right_surface.py, user-approved 2026-11-30):
  * vertices: right vertex i = left vertex i with x negated in the MANO model frame (max error 0.0 m); kintree and skin
    weights are identical, so a MANO vertex id means the same anatomical point on both hands (corners stay as they are);
  * faces: the official right face faceFromLeft[i] has the same three vertices as left face i with the winding
    reversed; 984 of the 1538 faces are numbered differently (adjacent pairs swapped), so face ids are re-numbered
    through faceFromLeft (left -> right) or its inverse (right -> left);
  * W: the weights are face-area integrals, unchanged by a reflection, so the numbers stay and only the face ids move;
  * glove cells: (row, col) unchanged - the right glove is ASSUMED to have the same cell layout as the left one
    (rightGloveLayout 'same_as_left', status assumed_unverified; nobody has measured a right glove yet). If a right
    glove turns out to be column-mirrored, set the profile's rightGloveLayout to 'columns_mirrored' and the mirror maps
    column c to 19 - c (and flips +col / -col in every region direction);
  * region directions (proximalToDistal, radialToUlnar) keep their anatomical meaning, so with the same cell layout
    they stay as they are.
A mirrored map / W is derived, never stored as a profile version: its id is <mapId>-mirror-<hand> and its sha256
is fixed by (source sha256, MIRROR_VERSION, faceFromLeft sha256), so it changes when the source version changes.
"""
from __future__ import annotations

import copy
import hashlib
import json
from functools import lru_cache
from pathlib import Path

MIRROR_VERSION = 'hand-mirror-v1'
RIGHT_TEMPLATE = (Path(__file__).resolve().parents[2]
                  / 'outputs/toporetarget-human-pilot-20261026/viewer/hand03-mano-right-template.json')
MODELS = {'left': 'mano-left-v1.2', 'right': 'mano-right-v1.2'}
LAYOUTS = ('same_as_left', 'columns_mirrored')
DEFAULT_LAYOUT = dict(rightGloveLayout='same_as_left', rightGloveLayoutStatus='assumed_unverified')
COLS = 20


def canonical_sha256(value) -> str:
    data = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return hashlib.sha256(data.encode('utf-8')).hexdigest()


@lru_cache(maxsize=2)
def _template(path=str(RIGHT_TEMPLATE)):
    doc = json.loads(Path(path).read_text(encoding='utf-8'))
    perm = doc['faceFromLeft']
    sha = hashlib.sha256(json.dumps(perm, separators=(',', ':')).encode()).hexdigest()
    if sha != doc['faceFromLeftSha256'] or sorted(perm) != list(range(len(perm))):
        raise ValueError('hand03-mano-right-template.json: faceFromLeft does not match its sha256')
    inverse = [0] * len(perm)
    for i, j in enumerate(perm):
        inverse[j] = i
    return tuple(perm), tuple(inverse), sha


def face_map(to_hand):
    """Function face id -> face id on to_hand's official MANO mesh, and the faceFromLeft sha256."""
    perm, inverse, sha = _template()
    table = perm if to_hand == 'right' else inverse
    return (lambda f: table[int(f)]), sha


def _cell(rc, layout):
    r, c = rc
    return [r, COLS - 1 - c] if layout == 'columns_mirrored' else [r, c]


def _direction(d, layout):
    if layout != 'columns_mirrored' or not d:
        return d
    flip = {'+col': '-col', '-col': '+col'}
    return {k: flip.get(v, v) for k, v in d.items()}


def layout_of(body):
    layout = body.get('rightGloveLayout', DEFAULT_LAYOUT['rightGloveLayout'])
    if layout not in LAYOUTS:
        raise ValueError(f'rightGloveLayout 只能是 {LAYOUTS}')
    return layout


def mirror_map(entry, to_hand):
    """{map, sha256, id} of the map entry {map, sha256, id?} mirrored to to_hand (left | right)."""
    body = entry['map']
    if body.get('hand') == to_hand:
        raise ValueError('映射已是这只手')
    move, perm_sha = face_map(to_hand)
    layout = layout_of(body)
    out = copy.deepcopy(body)
    for row in out.get('regions') or []:
        row['surfaceFaces'] = [move(f) for f in row.get('surfaceFaces') or []]
        row['cells'] = [_cell(rc, layout) for rc in row.get('cells') or []]
        if row.get('direction'):
            row['direction'] = _direction(row['direction'], layout)
    out['reserved'] = [_cell(rc, layout) for rc in out.get('reserved') or []]
    source_id = body.get('mapId') or entry.get('id')
    out.update(mapId=f'{source_id}-mirror-{to_hand}', hand=to_hand, surfaceModel=MODELS[to_hand],
               mirroredFrom=dict(hand=body.get('hand'), mapId=source_id, sha256=entry['sha256']),
               mirrorAlgorithm=MIRROR_VERSION, faceFromLeftSha256=perm_sha,
               rightGloveLayout=layout, rightGloveLayoutStatus=body.get('rightGloveLayoutStatus',
                                                                       DEFAULT_LAYOUT['rightGloveLayoutStatus']))
    sha = canonical_sha256(dict(source=entry['sha256'], algorithm=MIRROR_VERSION, faceFromLeft=perm_sha, layout=layout))
    return dict(map=out, sha256=sha, id=out['mapId'])


def mirror_weights(W, to_hand, *, map_entry):
    """W of the source map mirrored to to_hand: face ids re-numbered, the weights unchanged."""
    move, perm_sha = face_map(to_hand)
    layout = layout_of(map_entry['map'])
    out = copy.deepcopy(W)
    if layout == 'columns_mirrored':
        for cell in out.get('cells') or []:
            cell['c'] = COLS - 1 - int(cell['c'])
    if 'W' in out:
        out['W'] = dict(out['W'], faces=[move(f) for f in out['W']['faces']])
    for region in out.get('regions') or []:
        if region.get('faces'):
            region['faces'] = [move(f) for f in region['faces']]
    out.update(mapId=map_entry['id'], mapSha256=map_entry['sha256'], manoModel=MODELS[to_hand], hand=to_hand,
               mirroredFrom=dict(mapId=W.get('mapId'), weightsSha256=W['weightsSha256'], hand=W.get('hand')),
               mirrorAlgorithm=MIRROR_VERSION, faceFromLeftSha256=perm_sha)
    out['weightsSha256'] = canonical_sha256(dict(source=W['weightsSha256'], algorithm=MIRROR_VERSION,
                                                 faceFromLeft=perm_sha, map=map_entry['sha256']))
    return out
