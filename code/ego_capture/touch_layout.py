"""01 tactile layout of a recording (code/ego_capture/touch_layout.py; owner: 01 设备与标定, read by 03) ("设备与标定 → 触觉布局"): six hand regions (five fingers + palm) of the LEFT glove.

Each region has
  * cells        the 23 x 20 glove cells that belong to it (row, col; packet byte = 6 + 20 r + c);
  * orientation  which grid direction points to the fingertip ('tip': '+r' | '-r' | '+c' | '-c', for the palm: towards
                 the fingers) and whether the across direction is mirrored ('mirror'); across runs thumb -> pinky side;
  * faces        the MANO LEFT faces of the region on the hand (drawn by the operator; default = the 04 Part A/B atlas
                 faces of that part on the palmar side).
Auto mapping (map_layout): inside a region every face centroid (04 reference pose) gets (along, across) fractions on
the region's own axes (finger: principal axis oriented to the hand's up; palm: the hand's up / across), and every
selected cell gets a rectangle in the same fractions from its grid position under the orientation; each face goes
to the cell whose rectangle holds it (nearest otherwise). So a cell's faces follow the drawn area and the direction.

The layout is an operator correspondence, not a metric sensor-to-skin calibration.
Stored in the 01 glove touch map archive (code/ego_capture/glove_touch_maps.py): reading = resolve(recordingId),
saving = save_version (a new immutable version bound to the recording; parentSha256 = the map it uses now).
Without a bound map the default layout (documented strips / palm block, rows towards the tip) is shown.
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[2] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[2] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import hashlib
import json
import os
import re
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STORE = _data_root.data_workspace() / 'outputs/capture-station/calibration/touch-layouts'
from ego_hand import hand_mesh   # the MANO surface is a 01 calibration asset (2026-11-30)
from ego_hand.glove_surface_weights import MANO_SURFACE   # the current 01 asset file (one definition)
SCHEMA = 'ego-01-touch-layout-v1'
MAP_SCHEMA = 'ego-01-touch-layout-mapping-v1'
ROWS, COLS = 23, 20
REGIONS = ('thumb', 'index', 'middle', 'ring', 'pinky', 'palm')
REGION_LABEL = dict(thumb='拇指', index='食指', middle='中指', ring='无名指', pinky='小指', palm='掌面')
MANO_PART = dict(thumb=0, index=1, middle=2, ring=3, pinky=4, palm=5)      # hand03-mano-surface facePart / parts
LEFT_COLUMNS = {'thumb': (0, 3), 'index': (4, 7), 'middle': (8, 11), 'ring': (12, 15), 'pinky': (16, 19)}
TIPS = ('+r', '-r', '+c', '-c')
RECORDING_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}')
_lock = threading.Lock()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def bend_cells(calibration):
    return sorted({divmod(int(b) - 6, COLS) for s in calibration.get('touch_sites') or [] if s.get('role') == 'bend'
                   for b in s['bytes']})


def default_layout(recording_id, calibration, mano):
    """Documented regions (device PDF p.2, LEFT): finger strips rows 17-22 x 4 columns, palm rows 0-14 x cols 4-19;
    rows run towards the fingertip / fingers; faces = 04 atlas faces of the part that carry glove cells."""
    bend = set(map(tuple, bend_cells(calibration)))
    regions = {}
    for name in REGIONS:
        if name == 'palm':
            cells = [[r, c] for r in range(15) for c in range(4, 20)]
        else:
            c0, c1 = LEFT_COLUMNS[name]
            cells = [[r, c] for r in range(17, 23) for c in range(c0, c1 + 1) if (r, c) not in bend]
        faces = [i for i, (p, fc) in enumerate(zip(mano['facePart'], mano['faceCells'])) if p == MANO_PART[name] and fc]
        regions[name] = dict(cells=cells, orientation=dict(tip='+r', mirror=False), faces=faces)
    return dict(schema=SCHEMA, recordingId=recording_id, version=0, status='default', handedness='left', regions=regions,
                note='默认：说明书第 2 页的彩色区域；手指第 17 行在指根、行号朝指尖；掌面第 0 行在腕侧。')


def validate(layout, recording_id, mano):
    """Raises ValueError on an unusable layout; returns it normalised."""
    if not isinstance(layout, dict) or layout.get('schema') != SCHEMA:
        raise ValueError(f'schema 必须是 {SCHEMA}')
    if layout.get('recordingId') not in (None, recording_id):
        raise ValueError('布局属于另一条录制')
    regions = layout.get('regions')
    if not isinstance(regions, dict) or set(regions) - set(REGIONS):
        raise ValueError('regions 只能是 ' + '、'.join(REGIONS))
    nfaces = len(mano['faces']); used = {}; out = {}
    for name in REGIONS:
        reg = regions.get(name) or {}
        cells = reg.get('cells') or []
        clean = []
        for cell in cells:
            if (not isinstance(cell, (list, tuple)) or len(cell) != 2 or not all(isinstance(v, int) and not isinstance(v, bool) for v in cell)
                    or not (0 <= cell[0] < ROWS and 0 <= cell[1] < COLS)):
                raise ValueError(f'{name}: 格子 {cell!r} 无效')
            if tuple(cell) in used:
                raise ValueError(f'格子 {list(cell)} 同时属于 {used[tuple(cell)]} 和 {name}')
            used[tuple(cell)] = name; clean.append([int(cell[0]), int(cell[1])])
        o = reg.get('orientation') or {}
        if o.get('tip', '+r') not in TIPS or not isinstance(o.get('mirror', False), bool):
            raise ValueError(f'{name}: 方向只能是 {TIPS}，mirror 为 true/false')
        faces = reg.get('faces') or []
        if not all(isinstance(f, int) and not isinstance(f, bool) and 0 <= f < nfaces for f in faces):
            raise ValueError(f'{name}: MANO 面编号无效')
        out[name] = dict(cells=sorted(clean), orientation=dict(tip=o.get('tip', '+r'), mirror=bool(o.get('mirror', False))),
                         faces=sorted(set(int(f) for f in faces)))
        corners = reg.get('corners')
        if corners:
            if (not isinstance(corners, list) or len(corners) != 4 or len(set(corners)) != 4
                    or not all(isinstance(v, int) and not isinstance(v, bool) for v in corners)):
                raise ValueError(f'{name}: 四角必须是 4 个不同的 MANO 顶点')
            out[name]['corners'] = [int(v) for v in corners]
    dup = {}
    for name, reg in out.items():
        for f in reg['faces']:
            if f in dup:
                raise ValueError(f'MANO 面 {f} 同时属于 {dup[f]} 和 {name}')
            dup[f] = name
    return dict(layout, regions=out)


def _grid_coords(cells, orientation):
    """(along, across) integer grid coordinates of the cells under the orientation, and their extents."""
    a = np.asarray(cells, float).reshape(-1, 2)
    r, c = a[:, 0], a[:, 1]
    tip = orientation['tip']
    along = {'+r': r, '-r': -r, '+c': c, '-c': -c}[tip]
    # across: the grid axis perpendicular to `along`, increasing with the other index (thumb -> pinky by default)
    across = c if tip in ('+r', '-r') else r
    if orientation.get('mirror'):
        across = -across
    return along - along.min(), across - across.min()


def map_layout(layout, mano):
    """{region: {'cells': [{r, c, faces, along:[a0,a1], across:[b0,b1]}], 'faces': n, 'axes': ...}} auto mapping."""
    v = np.asarray(mano['vertices'], float); F = np.asarray(mano['faces'], int)
    centre = v[F].mean(axis=1)
    up = np.asarray(mano['frame']['up'], float); across_hand = np.asarray(mano['frame']['across'], float)
    out = {}
    for name in REGIONS:
        reg = layout['regions'][name]; faces = np.asarray(reg['faces'], int); cells = reg['cells']
        row = dict(cells=[], faceCount=int(len(faces)), cellCount=len(cells))
        if not len(faces) or not cells:
            out[name] = row; continue
        X = centre[faces]
        if name == 'palm':
            ax_along, ax_across = up, across_hand
        else:
            Xc = X - X.mean(0)
            ax_along = np.linalg.svd(Xc, full_matrices=False)[2][0]
            if ax_along @ up < 0:
                ax_along = -ax_along
            ax_across = across_hand - ax_along * (across_hand @ ax_along)
            ax_across /= max(np.linalg.norm(ax_across), 1e-12)
        a = X @ ax_along; b = X @ ax_across
        def norm(x):
            lo, hi = np.quantile(x, .02), np.quantile(x, .98)
            return np.clip((x - lo) / max(hi - lo, 1e-9), 0, 1)
        fa, fb = norm(a), norm(b)
        ga, gb = _grid_coords(cells, reg['orientation'])
        na, nb = ga.max() + 1, gb.max() + 1
        ca = (ga + .5) / na; cb = (gb + .5) / nb
        # each face -> the cell whose rectangle holds it, else the nearest cell centre (scaled by the cell size)
        d = ((fa[:, None] - ca[None]) * na) ** 2 + ((fb[:, None] - cb[None]) * nb) ** 2
        owner = d.argmin(axis=1)
        for k, (r, c) in enumerate(cells):
            mine = faces[owner == k]
            nearest = not len(mine)
            if nearest:   # MANO faces are larger than glove cells on the palm: the face under the cell centre
                mine = faces[[int(d[:, k].argmin())]]
            row['cells'].append(dict(r=int(r), c=int(c), faces=[int(f) for f in mine], sharedNearestFace=nearest,
                                     along=[round(float(ga[k] / na), 4), round(float((ga[k] + 1) / na), 4)],
                                     across=[round(float(gb[k] / nb), 4), round(float((gb[k] + 1) / nb), 4)]))
        row['axes'] = dict(along=np.round(ax_along, 4).tolist(), across=np.round(ax_across, 4).tolist())
        row['cellsOnSharedFace'] = int(sum(x['sharedNearestFace'] for x in row['cells']))
        out[name] = row
    return dict(schema=MAP_SCHEMA, regions=out,
                rule='per region: face centroids -> (along, across) fractions on the region axes; cells -> rectangles from '
                     'their grid position under the orientation; face -> containing / nearest cell')


# ----------------------------------------------------------------------------- store (compare-and-swap)
def layout_path(recording_id, known=None):
    if not isinstance(recording_id, str) or not RECORDING_ID.fullmatch(recording_id):
        raise ValueError('录制编号无效')
    if known is not None and recording_id not in known:
        raise LookupError('未登记的录制')
    path = (STORE / f'{recording_id}.json').resolve()
    if path.parent != STORE.resolve():
        raise ValueError('路径越界')
    return path


def load_mano():
    return hand_mesh.load('left')          # verified against the 01 asset index; raises when it is missing


def calibration_of(recording_id):
    for path in (_data_root.data_workspace() / 'data/ego/raw/sessions' / recording_id / 'calibration.json',
                 _data_root.data_workspace() / 'outputs/capture-station/sessions' / recording_id / 'calibration.json'):
        if path.is_file():
            return json.loads(path.read_text(encoding='utf-8-sig'))
    return {}


GLOVE_ROOT = None   # station root for glove_touch_maps (None = outputs/capture-station); tests point it elsewhere


def _gtm():
    from ego_hand import glove_touch_maps
    return glove_touch_maps


def _glove_name(name):
    return 'little' if name == 'pinky' else name


def _layout_name(name):
    return 'pinky' if name == 'little' else name


def _to_direction(o):
    tip = o['tip']
    along = {'+r': '+row', '-r': '-row', '+c': '+col', '-c': '-col'}[tip]
    across = ('-' if o.get('mirror') else '+') + ('col' if tip in ('+r', '-r') else 'row')
    return dict(proximalToDistal=along, radialToUlnar=across)


def _to_orientation(d):
    if not d:
        return dict(tip='+r', mirror=False)
    return dict(tip={'+row': '+r', '-row': '-r', '+col': '+c', '-col': '-c'}[d['proximalToDistal']],
                mirror=d['radialToUlnar'].startswith('-'))


def from_glove(body, recording_id):
    """Layout (this editor's format) of a glove-touch-map-v2 body; bend regions are kept aside in 'bend'."""
    regions = {name: dict(cells=[], orientation=dict(tip='+r', mirror=False), faces=[]) for name in REGIONS}
    bend = []
    for row in body['regions']:
        if row.get('kind', 'pressure') == 'bend':
            bend.append(row); continue
        regions[_layout_name(row['region'])] = dict(cells=sorted([list(c) for c in row.get('cells') or []]),
                                                    orientation=_to_orientation(row.get('direction')),
                                                    faces=sorted(int(f) for f in row.get('surfaceFaces') or []))
        if row.get('corners'):
            regions[_layout_name(row['region'])]['corners'] = [int(v) for v in row['corners']]
    return dict(schema=SCHEMA, recordingId=recording_id, status=body.get('status'), handedness=body.get('hand', 'left'),
                regions=regions, bend=bend, glove=dict(mapId=body.get('mapId'), version=body.get('version')))


def to_glove_regions(layout, bend_rows):
    """glove-touch-map-v2 regions of a layout (+ the bend rows, minus faces a pressure region now holds)."""
    rows, taken = [], set()
    for name in REGIONS:
        reg = layout['regions'][name]
        if not reg['cells'] and not reg['faces']:
            continue
        rows.append(dict(region=_glove_name(name), kind='pressure', cells=[list(c) for c in reg['cells']],
                         direction=_to_direction(reg['orientation']), surfaceFaces=list(reg['faces'])))
        if reg.get('corners'):
            rows[-1]['corners'] = list(reg['corners'])
        taken |= set(reg['faces'])
    for b in bend_rows:
        faces = [f for f in b.get('surfaceFaces') or [] if f not in taken]
        rows.append(dict(region=b['region'], kind='bend', cells=[list(c) for c in b.get('cells') or []],
                         direction=b.get('direction'), surfaceFaces=faces))
        if b.get('corners') and len(faces) == len(b.get('surfaceFaces') or []):   # bend area unchanged: keep its corners
            rows[-1]['corners'] = list(b['corners'])
        if b.get('note'):
            rows[-1]['note'] = b['note']
    return rows


def recordings(known):
    """[{id, exists, sha256, status}] of the given recording ids: the glove touch map each one uses."""
    gtm = _gtm(); out = []
    for rid in known:
        try:
            got = gtm.resolve(rid, GLOVE_ROOT)
        except (OSError, ValueError, KeyError):
            got = None
        out.append(dict(id=rid, exists=got is not None, sha256=got and got['sha256'],
                        status=got['map'].get('status') if got else 'default', mapId=got and got['id']))
    return out


def read(recording_id, known=None):
    """{exists, sha256, layout, mapping, ...} of the glove touch map the recording uses (glove_touch_maps.resolve);
    without a bound map the default layout. sha256 is the bound map's, the parent of the next save."""
    layout_path(recording_id, known)          # id check
    mano = load_mano(); gtm = _gtm()
    got = gtm.resolve(recording_id, GLOVE_ROOT)
    default = default_layout(recording_id, calibration_of(recording_id), mano)
    if got is not None:
        layout = from_glove(got['map'], recording_id)
        info = dict(exists=True, sha256=got['sha256'], mapId=got['id'], version=got['version'])
    else:
        layout = default; info = dict(exists=False, sha256=None, mapId=None, version=None)
    return dict(info, layout=layout, mapping=map_layout(layout, mano), defaultLayout=default,
                manoUrl=hand_mesh.url('left'),
                regionLabels=REGION_LABEL, bendCells=[list(x) for x in bend_cells(calibration_of(recording_id))],
                store='glove_touch_maps (outputs/capture-station/calibration/glove-touch-maps)')


def write(recording_id, body, known=None):
    """Save {parentSha256, layout} as a new glove touch map version bound to the recording
    (glove_touch_maps.save_version; parentSha256 = the map it uses now, else FileExistsError(current sha))."""
    if not isinstance(body, dict) or set(body) - {'parentSha256', 'layout'} or 'layout' not in body or 'parentSha256' not in body:
        raise ValueError('需要 {parentSha256, layout}')
    parent = body['parentSha256']
    if parent is not None and (not isinstance(parent, str) or not re.fullmatch(r'[0-9a-f]{64}', parent)):
        raise ValueError('parentSha256 无效')
    layout_path(recording_id, known)
    mano = load_mano(); gtm = _gtm()
    layout = validate(dict(body['layout'], recordingId=recording_id), recording_id, mano)
    # The bend channel is not a pressure cell of any region (the page greys it out; refused here too).
    cal = calibration_of(recording_id)
    bend = set(map(tuple, bend_cells(cal)))
    for name, reg in layout['regions'].items():
        hit = sorted(bend & set(map(tuple, reg['cells'])))
        if hit:
            raise ValueError(f'{name}: 格子 {[list(x) for x in hit]} 是弯曲通道，不能归入压力区域')
    current = gtm.resolve(recording_id, GLOVE_ROOT)
    if current is not None:
        bend_rows = [r for r in current['map']['regions'] if r.get('kind') == 'bend']
    else:
        bend_rows = [dict(region='index', kind='bend', cells=[list(c) for c in sorted(bend)],
                          direction=dict(proximalToDistal='+row', radialToUlnar='+col'), surfaceFaces=[])] if bend else []
    try:
        # The 档案's own main hand (a mirrored map is edited as its source hand); a new 档案 starts left.
        hand = ((current['map'].get('mirroredFrom') or {}).get('hand') or current['map']['hand']) if current else 'left'
        stored = gtm.save_version(recording_id, parent, dict(regions=to_glove_regions(layout, bend_rows), hand=hand,
                                                             note='触觉布局卡片保存（设备与标定）'), GLOVE_ROOT)
    except gtm.Conflict as conflict:
        raise FileExistsError((conflict.current or {}).get('sha256') or '') from conflict
    return dict(exists=True, sha256=stored['sha256'], parentSha256=parent, mapId=stored['id'])


def effective(recording_id):
    """(layout, mapping, sha256 or None): the glove touch map the recording uses, else the default layout."""
    got = read(recording_id)
    return got['layout'], got['mapping'], got['sha256']


# ----------------------------------------------------------------------------- profiles (设定档案): recordings pick one
# The 档案 store itself is glove_touch_maps (profiles / head_of / save_profile / bind); this card only converts between
# its glove-touch-map-v2 bodies and the editor's layout.
def profiles(known):
    """Card state around the one station 档案 (触觉映射设定档): its versions, and per recording the version it uses
    (following the latest, or pinned in 高级). Other 档案 are listed as inactive (已停用)."""
    gtm = _gtm(); maps = gtm.maps(GLOVE_ROOT); binds = gtm.bindings(GLOVE_ROOT)['recordings']
    station = gtm.station(GLOVE_ROOT)
    rows = gtm.profiles(GLOVE_ROOT)
    active = next((p for p in rows if p['station']), None)
    recs = []
    for rid in known:
        # Every recording reads only its own binding (written at capture / post-processing, 2026-11-30).
        b = binds.get(rid) or {}
        body = (maps.get(b.get('mapId')) or {}).get('map')
        hand = gtm.recording_hand(rid, GLOVE_ROOT)
        if body is not None:
            recs.append(dict(id=rid, mode='pinned', mapId=b['mapId'], profileId=gtm.lineage(body), version=body['version'],
                             reason=b.get('reason'), source=b.get('source') or 'operator', boundAt=b.get('boundAt'),
                             hand=hand, mapHand=body['hand'], otherHand=body.get('otherHand', 'mirror')))
        else:
            recs.append(dict(id=rid, mode='none', mapId=None, profileId=None, version=None, hand=hand,
                             reason='没有绑定（采集开始或录制后整理时写入）'))
    profile = None
    if active is not None:
        head_map = maps[active['head']['id']]['map']
        profile = dict(id=active['profileId'], label=active['name'], version=active['head']['version'],
                       sha256=active['head']['sha256'], headMapId=active['head']['id'],
                       hand=head_map['hand'], otherHand=head_map.get('otherHand', 'mirror'),
                       rightGloveLayout=head_map.get('rightGloveLayout', 'same_as_left'),
                       rightGloveLayoutStatus=head_map.get('rightGloveLayoutStatus', 'assumed_unverified'),
                       versions=[dict(v, pinned=[r['id'] for r in recs if r['mode'] == 'pinned' and r['mapId'] == v['id']])
                                 for v in reversed(active['versions'])],
                       recordings=sum(r['profileId'] == active['profileId'] for r in recs))
    inactive = [dict(id=p['profileId'], label=p['name'], version=p['head']['version'], sha256=p['head']['sha256'],
                     status=p['status'], pinnedBy=[u['recordingId'] for u in p['usedBy']])
                for p in rows if not p['station']]
    return dict(profile=profile, station=station, recordings=recs, inactive=inactive, problems=gtm.problems(GLOVE_ROOT))


def _bend_of(body):
    return sorted({tuple(c) for r in body['regions'] if r.get('kind') == 'bend' for c in r.get('cells') or []})


def read_profile(profile_id=None, default_for=None, map_id=None):
    """One version (map_id), the head of a 档案 (profile_id; default = the station 档案) as an editable layout
    (+ the auto mapping); default_for=<recording> with no 档案 at all gives the documented default layout."""
    mano = load_mano(); gtm = _gtm()
    if not profile_id and not map_id and default_for is None:
        profile_id = (gtm.station(GLOVE_ROOT) or {}).get('profileId')
    if map_id or profile_id:
        if map_id:
            entry = gtm.maps(GLOVE_ROOT).get(map_id)
            if entry is None:
                raise LookupError(f'没有映射 {map_id}')
            head = dict(id=map_id, version=entry['map']['version'], sha256=entry['sha256'], map=entry['map'])
            profile_id = gtm.lineage(entry['map'])
        else:
            head = gtm.head_of(profile_id, GLOVE_ROOT)
            if head is None:
                raise LookupError(f'没有设定档案 {profile_id}')
        body = head['map']; layout = from_glove(body, None)
        latest = gtm.head_of(profile_id, GLOVE_ROOT)
        info = dict(profileId=profile_id, mapId=head['id'], label=gtm.display_name(body), version=head['version'],
                    sha256=head['sha256'], status=body['status'], onlyFor=body.get('recordingIds'),
                    isLatest=latest is not None and latest['id'] == head['id'])
        bend = _bend_of(body) or bend_cells(calibration_of((body.get('recordingIds') or [default_for or ''])[0]))
    else:
        rid = default_for or ''
        layout = default_layout(rid, calibration_of(rid), mano)
        info = dict(profileId=None, mapId=None, label='', version=0, sha256=None, status='default', onlyFor=None, isLatest=False)
        bend = bend_cells(calibration_of(rid)) if rid else []
    return dict(info, layout=layout, mapping=map_layout(layout, mano),
                manoUrl=hand_mesh.url('left'), regionLabels=REGION_LABEL,
                bendCells=[list(x) for x in bend])


def profile_settings(body, head):
    """The 档案's hand settings for a new version: hand (main hand), otherHand (mirror | none) - from the request
    when given, else kept from the head version, else left / mirror."""
    old = (head or {}).get('map') or {}
    hand = body.get('hand') or old.get('hand') or 'left'
    other = body.get('otherHand') or old.get('otherHand') or 'mirror'
    if hand not in ('left', 'right') or other not in ('mirror', 'none'):
        raise ValueError('hand 只能是 left / right，otherHand 只能是 mirror / none')
    return dict(hand=hand, otherHand=other)


def save_profile(body, known):
    """{parentSha256, layout, label?, bendFrom?} -> a new version of the station 档案 (parent must be its latest
    version, else FileExistsError). Recordings that follow the latest version use it at once; pinned ones stay.
    Without a station 档案 yet, the first save creates it (label required) and makes it the station 档案."""
    gtm = _gtm(); mano = load_mano()
    if not isinstance(body, dict) or not isinstance(body.get('layout'), dict):
        raise ValueError('需要 {parentSha256, layout}')
    label = str(body.get('label') or '').strip()[:80]
    pid = (gtm.station(GLOVE_ROOT) or {}).get('profileId')
    head = gtm.head_of(pid, GLOVE_ROOT) if pid else None
    if not pid and not label:
        raise ValueError('请给触觉映射设定档起个名字')
    layout = validate(dict(body['layout'], recordingId=None), None, mano)
    if head is not None and _bend_of(head['map']):
        bend = set(_bend_of(head['map']))
        bend_rows = [r for r in head['map']['regions'] if r.get('kind') == 'bend']
    else:
        bend = set(map(tuple, bend_cells(calibration_of(body.get('bendFrom'))))) if body.get('bendFrom') else set()
        bend_rows = [dict(region='index', kind='bend', cells=[list(c) for c in sorted(bend)],
                          direction=dict(proximalToDistal='+row', radialToUlnar='+col'), surfaceFaces=[])] if bend else []
    for name, reg in layout['regions'].items():
        hit = sorted(bend & set(map(tuple, reg['cells'])))
        if hit:
            raise ValueError(f'{name}: 格子 {[list(x) for x in hit]} 是弯曲通道，不能归入压力区域')
    try:
        settings = profile_settings(body, head)
        stored = gtm.save_profile(pid, body.get('parentSha256'), dict(regions=to_glove_regions(layout, bend_rows),
                                                                     note='设备与标定 → 手套触觉布局', **settings),
                                  name=label or None, root=GLOVE_ROOT)
    except gtm.Conflict as conflict:
        raise FileExistsError((conflict.current or {}).get('sha256') or '') from conflict
    if not pid:
        gtm.set_station(stored['profileId'], reason='设备与标定：首个触觉映射设定档', root=GLOVE_ROOT)
    return dict(profileId=stored['profileId'], mapId=stored['id'], sha256=stored['sha256'], version=stored['version'],
                name=stored['name'], rebound=[])


def save_settings(body):
    """{parentSha256, hand, otherHand} -> a new version of the station 档案 with the same layout and the new hand
    settings. A changed main hand moves the painted MANO faces to that hand's official mesh (ego_capture.hand_mirror)."""
    gtm = _gtm()
    pid = (gtm.station(GLOVE_ROOT) or {}).get('profileId')
    head = gtm.head_of(pid, GLOVE_ROOT) if pid else None
    if head is None:
        raise LookupError('还没有触觉映射设定档')
    settings = profile_settings(body, head)
    regions, reserved = head['map']['regions'], head['map'].get('reserved')
    if settings['hand'] != head['map']['hand']:
        from ego_hand.hand_mirror import mirror_map
        moved = mirror_map(dict(head, id=head['id']), settings['hand'])['map']
        regions, reserved = moved['regions'], moved['reserved']
    try:
        return gtm.save_profile(pid, body.get('parentSha256'), dict(regions=regions, reserved=reserved,
                                                                    note='设备与标定 → 标定档设置（主手 / 另一只手）',
                                                                    **settings), root=GLOVE_ROOT)
    except gtm.Conflict as conflict:
        raise FileExistsError((conflict.current or {}).get('sha256') or '') from conflict


def bind_profile(recording_id, map_id, known):
    """高级: bind a recording to one version of the station 档案 (map_id), or map_id None = its latest version now."""
    if recording_id not in known:
        raise LookupError('未登记的录制')
    gtm = _gtm()
    if not map_id:
        pid = (gtm.station(GLOVE_ROOT) or {}).get('profileId')
        head = gtm.head_of(pid, GLOVE_ROOT) if pid else None
        if head is None:
            raise LookupError('还没有触觉映射设定档')
        return gtm.bind(recording_id, head['id'], reason='设备与标定：改用当前最新版本', root=GLOVE_ROOT)
    entry = gtm.maps(GLOVE_ROOT).get(map_id)
    pid = (gtm.station(GLOVE_ROOT) or {}).get('profileId')
    if entry is None or gtm.lineage(entry['map']) != pid:
        raise LookupError(f'{map_id} 不是当前触觉映射设定档的版本')
    return gtm.bind(recording_id, map_id, reason='设备与标定：固定在旧版本', root=GLOVE_ROOT)


def make_single_station_profile(recordings, *, source_map_id, name='手套触觉映射', root=None):
    """One-off: create the station 档案 from source_map_id's content (identical legacy maps) and let every listed
    recording follow it (their explicit legacy bindings are removed; the legacy files stay, inactive)."""
    gtm = _gtm(); root = root if root is not None else GLOVE_ROOT
    source = gtm.maps(root)[source_map_id]['map']
    stored = gtm.save_profile(None, None, dict(regions=source['regions'], reserved=source['reserved'], hand=source['hand'],
                                               note=f'由迁移的旧布局 {source_map_id} 建立（3 份旧布局内容相同）'),
                              name=name, copy_of=source_map_id, root=root)
    gtm.set_station(stored['profileId'], reason='只保留一个触觉映射设定档', root=root)
    for rid in recordings:
        # Recordings read only their own binding (2026-11-30): bind them to the new 档案's first version.
        gtm.bind(rid, stored['id'], reason='改用工作站档案', source='operator', root=root)
    return stored


def weights_preview(body):
    """Read-only: glove surface weights W (glove_surface_weights) of an unsaved layout {layout}, with the bend rows of
    the station 档案's latest version, for the card's gradient / (u, v) preview. Nothing is stored."""
    from ego_hand import glove_surface_weights as gsw
    gtm = _gtm(); mano = load_mano()
    if not isinstance(body, dict) or not isinstance(body.get('layout'), dict):
        raise ValueError('需要 {layout}')
    layout = validate(dict(body['layout'], recordingId=None), None, mano)
    pid = (gtm.station(GLOVE_ROOT) or {}).get('profileId')
    head = gtm.head_of(pid, GLOVE_ROOT) if pid else None
    bend_rows = [r for r in head['map']['regions'] if r.get('kind') == 'bend'] if head else []
    regions = to_glove_regions(layout, bend_rows)
    return gsw.compute(dict(mapId=None, regions=regions), None)


def weights_of_recording(recording_id):
    """Read-only W of the map a recording uses (cached per map version)."""
    from ego_hand import glove_surface_weights as gsw
    return gsw.weights(recording_id, GLOVE_ROOT)
