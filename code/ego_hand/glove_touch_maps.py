"""Glove touch maps (手套触觉映射): which glove cells belong to which hand region, versioned per recording.

Stored like the wrist tag archive (wrist_profiles.py): every map is one immutable JSON file
<station>/calibration/glove-touch-maps/<mapId>.json, identified by its canonical sha256, with an imported copy in
.last-good/ (a changed or broken file falls back to that copy) and explicit per-recording bindings in
bindings.json. Schema glove-touch-map-v2:

  schema, mapId, version, hand (left | right), status, grid {rows 23, cols 20},
  regions[{region thumb|index|middle|ring|little|palm, kind pressure|bend, cells [[r, c]],
           direction {proximalToDistal, radialToUlnar} (each +row | -row | +col | -col, one row axis and one column
           axis), surfaceFaces [MANO LEFT face ids painted for the region]}],
  surfaceModel (mano-left-v1.2), reserved [[r, c]] (cells that belong to no region), recordingIds?, parentSha256,
  note, createdAt, source, provenance?, profileId? (the 档案 this version belongs to; default = mapId), name?
  (档案名称), copiedFrom? (mapId a new 档案 was copied from)

A 档案 (profile) is the chain of versions sharing a profileId; its head is the highest version. Every save is a new
immutable version (save_profile: parentSha256 must be the head, else Conflict); a rename is a new version with the
same regions and a new name. Recordings choose a version with bind(); profiles() lists every 档案 with the
recordings that use each of its versions.

Station 档案 (station.json, schema glove-touch-map-station-v1 {profileId}): the 触觉映射设定档 a new recording is bound
to when capture starts (its latest version, unless the operator picks another one in the live hand card). Since
2026-11-30 every recording carries its own binding, written at capture / post-processing (bind(..., source='capture'));
a recording without one has no map (resolve -> None) - there is no station_latest fallback any more. Recordings that
used station_latest before were migrated to an explicit binding of the version they resolved to
(source 'migrated_from_station_latest').

Hands (2026-11-30): hand is the 档案's main hand; otherHand (mirror | none, default mirror) says what the other hand
uses: 'mirror' derives the other hand's map from this one (ego_capture.hand_mirror; MANO face ids re-numbered to the
official other-hand mesh, glove cells as the right glove layout assumption says). resolve(recording) returns the map
of the recording's own hand (metadata hand / glove side): the native map, the mirror, or None when otherHand is none.

A whole finger is one region; where a cell lands on the hand follows from the region's direction (computed by 03,
not here). Every one of the 23 x 20 cells is in exactly one region or in reserved, a cell or a MANO face never
belongs to two regions, and a pressure region with cells must have a direction. The capture station editor saves a
new version (parentSha256 = the map the recording used, else refused) and binds it to that recording; 03 reads
resolve(recordingId) and never writes here.
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[2] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[2] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import hashlib
import json
import os
import re
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = 'glove-touch-map-v2'
BINDINGS_SCHEMA = 'glove-touch-map-bindings-v1'
STATION_SCHEMA = 'glove-touch-map-station-v1'
ROWS, COLS = 23, 20
REGIONS = ('thumb', 'index', 'middle', 'ring', 'little', 'palm')
KINDS = ('pressure', 'bend')
AXES = ('+row', '-row', '+col', '-col')
STATUSES = ('operator_confirmed', 'legacy', 'draft', 'archived')
SURFACE_MODEL = 'mano-left-v1.2'
OTHER_HAND = ('mirror', 'none')
SURFACE_MODELS = {'left': 'mano-left-v1.2', 'right': 'mano-right-v1.2'}
MANO_FACES = 1538
MANO_VERTICES = 778
ID_PATTERN = re.compile(r'^[a-z0-9][a-z0-9._-]{0,95}$')
RECORDING_PATTERN = re.compile(r'^[0-9A-Za-z][0-9A-Za-z_.-]{0,79}$')
SHA_PATTERN = re.compile(r'^[0-9a-f]{64}$')
STATION = _data_root.data_workspace() / 'outputs/capture-station'
_lock = threading.RLock()


class Conflict(ValueError):
    """The recording's map changed since the editor read it (parentSha256 differs)."""

    def __init__(self, current):
        super().__init__('这条录制的手套映射已被修改，请重新读取后再保存')
        self.current = current


def store(root=None) -> Path:
    return Path(root or STATION) / 'calibration' / 'glove-touch-maps'


def canonical_sha256(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode('utf-8')).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def _recording(recording_id):
    rid = str(recording_id or '')
    if not RECORDING_PATTERN.match(rid) or '..' in rid:
        raise ValueError('录制编号无效')
    return rid


def _cell(value, where):
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) for v in value)):
        raise ValueError(f'{where}：格子必须是 [行, 列] 整数')
    r, c = value
    if not (0 <= r < ROWS and 0 <= c < COLS):
        raise ValueError(f'{where}：格子 [{r}, {c}] 不在 {ROWS}×{COLS} 网格内')
    return r, c


def _direction(value, where):
    if not isinstance(value, dict) or set(value) != {'proximalToDistal', 'radialToUlnar'}:
        raise ValueError(f'{where}：方向需要 proximalToDistal 和 radialToUlnar')
    a, b = value['proximalToDistal'], value['radialToUlnar']
    if a not in AXES or b not in AXES:
        raise ValueError(f'{where}：方向只能取 {", ".join(AXES)}')
    if a[1:] == b[1:]:
        raise ValueError(f'{where}：两个方向必须一个沿行、一个沿列')


def _corners(row, name, model):
    """Optional region.corners: four distinct MANO vertex ids (指根拇指侧, 指根小指侧, 指尖小指侧, 指尖拇指侧) on the
    boundary of the region's painted faces (glove_surface_weights)."""
    corners = row['corners']
    if (not isinstance(corners, list) or len(corners) != 4
            or any(isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < MANO_VERTICES for v in corners)):
        raise ValueError(f'{name}：corners 必须是 4 个 MANO 顶点编号')
    if len(set(corners)) != 4:
        raise ValueError(f'{name}：四个角必须是不同的顶点')
    if model not in (None, *SURFACE_MODELS.values()):
        return
    from . import glove_surface_weights as gsw
    mano = gsw.load_mano()
    try:
        edge = set(int(v) for v in gsw.boundary_vertices(mano['vertices'], mano['faces'], row.get('surfaceFaces') or []))
    except gsw.PatchError as error:
        raise ValueError(f'{name}：设了四角，但{error}')
    off = [v for v in corners if v not in edge]
    if off:
        raise ValueError(f'{name}：四角 {off} 不在涂色区域的边界上')


def validate(body) -> dict:
    """Check a map document; the body itself is stored unchanged."""
    if not isinstance(body, dict) or body.get('schema') != SCHEMA:
        raise ValueError(f'映射 schema 必须是 {SCHEMA}')
    if not ID_PATTERN.match(str(body.get('mapId') or '')):
        raise ValueError('mapId 只能用小写字母、数字和 ._-')
    version = body.get('version')
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError('version 必须是正整数')
    if body.get('hand') not in ('left', 'right'):
        raise ValueError('hand 只能是 left 或 right')
    if body.get('status') not in STATUSES:
        raise ValueError(f'status 只能是 {STATUSES}')
    if body.get('grid') != dict(rows=ROWS, cols=COLS):
        raise ValueError(f'grid 必须是 rows {ROWS}、cols {COLS}')
    if body.get('surfaceModel') not in (None, SURFACE_MODELS.get(body.get('hand'), SURFACE_MODEL)):
        raise ValueError(f"surfaceModel 应为 {SURFACE_MODELS.get(body.get('hand'), SURFACE_MODEL)}")
    parent = body.get('parentSha256')
    if parent is not None and not (isinstance(parent, str) and SHA_PATTERN.match(parent)):
        raise ValueError('parentSha256 必须是 64 位十六进制或 null')
    regions = body.get('regions')
    if not isinstance(regions, list) or not regions:
        raise ValueError('映射至少要有一个区域')
    owner, faces, names = {}, {}, set()
    for row in regions:
        if not isinstance(row, dict):
            raise ValueError('区域必须是对象')
        unknown = set(row) - {'region', 'kind', 'cells', 'direction', 'surfaceFaces', 'corners', 'note'}
        if unknown:
            raise ValueError(f'区域含未知字段 {sorted(unknown)}')
        region, kind = row.get('region'), row.get('kind', 'pressure')
        if region not in REGIONS:
            raise ValueError(f'区域只能是 {", ".join(REGIONS)}（得到 {region!r}）')
        if kind not in KINDS:
            raise ValueError(f'{region}：kind 只能是 pressure 或 bend')
        name = f'{region}/{kind}'
        if name in names:
            raise ValueError(f'区域 {name} 出现两次')
        names.add(name)
        cells = row.get('cells')
        if not isinstance(cells, list):
            raise ValueError(f'{name}：cells 必须是列表')
        for value in cells:
            rc = _cell(value, name)
            if rc in owner:
                raise ValueError(f'格子 {list(rc)} 同时属于 {owner[rc]} 和 {name}')
            owner[rc] = name
        if row.get('direction') is not None:
            _direction(row['direction'], name)
        elif cells and kind == 'pressure':
            raise ValueError(f'{name} 有格子但没有设置方向')
        for face in row.get('surfaceFaces') or []:
            if isinstance(face, bool) or not isinstance(face, int) or not 0 <= face < MANO_FACES:
                raise ValueError(f'{name}：面片编号 {face!r} 无效')
            if face in faces:
                raise ValueError(f'面片 {face} 同时属于 {faces[face]} 和 {name}')
            faces[face] = name
        if not isinstance(row.get('surfaceFaces', []), list):
            raise ValueError(f'{name}：surfaceFaces 必须是列表')
        if row.get('corners') is not None:
            _corners(row, name, body.get('surfaceModel'))
    for value in body.get('reserved') or []:
        rc = _cell(value, 'reserved')
        if rc in owner:
            raise ValueError(f'格子 {list(rc)} 同时属于 {owner[rc]} 和 reserved')
        owner[rc] = 'reserved'
    if len(owner) != ROWS * COLS:
        missing = [[r, c] for r in range(ROWS) for c in range(COLS) if (r, c) not in owner]
        raise ValueError(f'{len(missing)} 个格子既不在区域里也不在 reserved 里（例如 {missing[:3]}）')
    for rid in body.get('recordingIds') or []:
        _recording(rid)
    if body.get('profileId') is not None and not ID_PATTERN.match(str(body['profileId'])):
        raise ValueError('profileId 只能用小写字母、数字和 ._-')
    if body.get('name') is not None and (not isinstance(body['name'], str) or not body['name'].strip() or len(body['name']) > 80):
        raise ValueError('档案名称需为 1–80 个字符')
    if body.get('otherHand', 'mirror') not in OTHER_HAND:
        raise ValueError(f'otherHand 只能是 {OTHER_HAND}')
    if body.get('rightGloveLayout', 'same_as_left') not in ('same_as_left', 'columns_mirrored'):
        raise ValueError('rightGloveLayout 只能是 same_as_left 或 columns_mirrored')
    return body


# ----------------------------------------------------------------------------- archive
_PROBLEMS = {}


def _note(root, key, problem=None):
    bucket = _PROBLEMS.setdefault(str(store(root)), {})
    if problem is None:
        bucket.pop(key, None)
    else:
        bucket[key] = problem


def problems(root=None) -> list:
    maps(root)
    bindings(root)
    station(root)
    return list(_PROBLEMS.get(str(store(root)), {}).values())


def _remember(root, name, value):
    path = store(root) / '.last-good' / name
    if not path.is_file() or canonical_sha256(_read(path)) != canonical_sha256(value):
        _write(path, value)


def maps(root=None) -> dict:
    """All maps, each checked on read. A file that is unreadable, fails validate() or differs from what was saved
    (maps are immutable) is not used: its saved copy (.last-good/<id>.json) is."""
    folder, kept = store(root), store(root) / '.last-good'
    names = {p.stem for p in folder.glob('*.json') if p.name not in ('bindings.json', 'station.json')} if folder.is_dir() else set()
    names |= {p.stem for p in kept.glob('*.json') if p.name not in ('bindings.json', 'station.json')} if kept.is_dir() else set()
    out = {}
    for name in sorted(names):
        path, copy = folder / f'{name}.json', kept / f'{name}.json'
        reference = _read(copy) if copy.is_file() else None
        try:
            body = validate(_read(path))
            if body['mapId'] != name:
                raise ValueError('文件名与 mapId 不一致')
            if reference is not None and canonical_sha256(body) != canonical_sha256(reference):
                raise ValueError('映射内容与保存时不同（映射不可修改，修改请保存新版本）')
            if reference is None:
                _remember(root, f'{name}.json', body)
            _note(root, f'map:{name}')
        except (OSError, ValueError, KeyError, TypeError) as error:
            if reference is None:
                _note(root, f'map:{name}', dict(file=f'{name}.json', problem=str(error), using='excluded'))
                continue
            body = reference
            _note(root, f'map:{name}', dict(file=f'{name}.json', problem=str(error), using='saved_copy'))
        out[body['mapId']] = dict(map=body, sha256=canonical_sha256(body), path=path if path.is_file() else copy)
    return out


def store_map(body, root=None) -> dict:
    """Check first, then store the map verbatim. The same mapId with different content is refused."""
    validate(body)
    with _lock:
        known = maps(root)
        if body['mapId'] in known:
            if known[body['mapId']]['sha256'] != canonical_sha256(body):
                raise ValueError(f"映射 {body['mapId']} 已存在且内容不同")
        else:
            _write(store(root) / f"{body['mapId']}.json", body)
        _remember(root, f"{body['mapId']}.json", body)
    return dict(id=body['mapId'], version=body['version'], sha256=canonical_sha256(body),
                path=store(root) / f"{body['mapId']}.json")


def _check_bindings(value, known):
    if not isinstance(value, dict) or value.get('schema') != BINDINGS_SCHEMA or not isinstance(value.get('recordings'), dict):
        raise ValueError(f'绑定文件格式不对（需要 schema {BINDINGS_SCHEMA} 与 recordings）')
    for rid, row in value['recordings'].items():
        _recording(rid)
        entry = known.get((row or {}).get('mapId'))
        if entry is None:
            raise ValueError(f'{rid} 绑定的映射 {(row or {}).get("mapId")} 不存在')
        if row.get('sha256') != entry['sha256']:
            raise ValueError(f'{rid} 绑定时的映射 sha256 与现有映射不符')
        allowed = entry['map'].get('recordingIds')
        if allowed and rid not in allowed:
            raise ValueError(f'{rid} 不在映射 {row["mapId"]} 的适用录制中')
    return value


def bindings(root=None) -> dict:
    path = store(root) / 'bindings.json'
    if not path.is_file():
        return dict(schema=BINDINGS_SCHEMA, recordings={})
    try:
        value = _check_bindings(_read(path), maps(root))
        _remember(root, 'bindings.json', value)
        _note(root, 'bindings')
        return value
    except (OSError, ValueError, TypeError) as error:
        copy = store(root) / '.last-good' / 'bindings.json'
        if not copy.is_file():
            raise ValueError(f'绑定文件未通过检查且没有上一版：{error}')
        _note(root, 'bindings', dict(file='bindings.json', problem=str(error), using='last_good'))
        return _read(copy)


def bind(recording_id, map_id, *, reason, source='operator', root=None) -> dict:
    """Bind one recording to a map; no map_id removes the binding. source: capture | operator |
    migrated_from_station_latest."""
    rid = _recording(recording_id)
    with _lock:
        known = maps(root)
        value = bindings(root)
        if not map_id:
            removed = value['recordings'].pop(rid, None)
        else:
            if map_id not in known:
                raise ValueError(f'没有映射 {map_id}')
            allowed = known[map_id]['map'].get('recordingIds')
            if allowed and rid not in allowed:
                raise ValueError(f'映射 {map_id} 只适用于 {allowed}')
            value['recordings'][rid] = dict(mapId=map_id, sha256=known[map_id]['sha256'], reason=str(reason)[:300],
                                            source=str(source)[:40], boundAt=datetime.now(timezone.utc).isoformat())
        _check_bindings(value, known)
        _write(store(root) / 'bindings.json', value)
        _remember(root, 'bindings.json', value)
    return value['recordings'].get(rid) if map_id else dict(removed=removed)


def station(root=None) -> dict | None:
    """station.json ({schema, profileId, setAt, reason}), checked on read: the 档案 must exist; a bad file falls back
    to the last version that passed (reported by problems())."""
    path = store(root) / 'station.json'
    if not path.is_file():
        return None
    try:
        value = _read(path)
        if not isinstance(value, dict) or value.get('schema') != STATION_SCHEMA or head_of(value.get('profileId'), root) is None:
            raise ValueError(f'station.json 需要 schema {STATION_SCHEMA} 和一个存在的 profileId')
        _remember(root, 'station.json', value)
        _note(root, 'station')
        return value
    except (OSError, ValueError, TypeError) as error:
        copy = store(root) / '.last-good' / 'station.json'
        _note(root, 'station', dict(file='station.json', problem=str(error), using='last_good' if copy.is_file() else 'none'))
        return _read(copy) if copy.is_file() else None


def set_station(profile_id, *, reason, root=None) -> dict:
    """Make profile_id the station 档案 (check first, then replace station.json)."""
    with _lock:
        if head_of(profile_id, root) is None:
            raise ValueError(f'没有档案 {profile_id}')
        if head_of(profile_id, root)['map'].get('recordingIds'):
            raise ValueError('限定录制的档案不能作为工作站档案')
        value = dict(schema=STATION_SCHEMA, profileId=profile_id, reason=str(reason)[:300],
                     setAt=datetime.now(timezone.utc).isoformat())
        _write(store(root) / 'station.json', value)
        _remember(root, 'station.json', value)
    return value


def recording_hand(recording_id, root=None):
    """The recorded glove hand (metadata hand, else glove_sides[0]), or None when the session is not on disk."""
    path = Path(root or STATION) / 'sessions' / recording_id / 'metadata.json'
    try:
        meta = _read(path)
    except (OSError, ValueError):
        return None
    hand = str(meta.get('hand') or (meta.get('glove_sides') or [None])[0] or '').lower()
    return hand if hand in ('left', 'right') else None


def resolve(recording_id, root=None, *, hand=None) -> dict | None:
    """The map a recording uses: {id, version, sha256, path, map, binding} or None when it has none.
    Only the recording's own binding counts (written at capture; no station_latest fallback). hand (default: the
    recording's glove hand): when it differs from the bound 档案's hand, the 档案's otherHand decides - 'mirror'
    returns the derived mirror map (ego_capture.hand_mirror), 'none' returns None (resolve_reason says why)."""
    rid = _recording(recording_id)
    row = bindings(root)['recordings'].get(rid)
    if not row:
        return None
    entry = maps(root).get(row['mapId'])
    if entry is None:
        raise ValueError(f"录制 {rid} 绑定的映射 {row['mapId']} 不存在")
    binding = dict(kind='explicit', reason=row.get('reason'), boundAt=row.get('boundAt'),
                   source=row.get('source') or 'operator')
    out = dict(id=row['mapId'], version=entry['map']['version'], sha256=entry['sha256'], path=entry['path'],
               map=entry['map'], binding=binding)
    hand = hand or recording_hand(rid, root)
    if hand is None or hand == entry['map']['hand']:
        return out
    if entry['map'].get('otherHand', 'mirror') != 'mirror':
        return None
    from .hand_mirror import mirror_map
    got = mirror_map(dict(entry, id=row['mapId']), hand)
    return dict(id=got['id'], version=entry['map']['version'], sha256=got['sha256'], path=entry['path'],
                map=got['map'], binding=dict(binding, mirroredFrom=got['map']['mirroredFrom']))


def resolve_reason(recording_id, root=None, *, hand=None):
    """Why resolve() gives None for a recording (or None when it gives a map)."""
    rid = _recording(recording_id)
    row = bindings(root)['recordings'].get(rid)
    if not row:
        return '录制没有绑定触觉映射标定档（绑定在采集开始或录制后整理时写入）'
    entry = maps(root).get(row['mapId'])
    hand = hand or recording_hand(rid, root)
    if entry and hand and hand != entry['map']['hand'] and entry['map'].get('otherHand', 'mirror') != 'mirror':
        return f"标定档 {row['mapId']} 是{entry['map']['hand']}手，otherHand 为 none，没有{hand}手的映射"
    return None if resolve(rid, root, hand=hand) else '未知'


def capture_binding(recording_id, map_id=None, root=None, *, source='capture') -> dict:
    """Write the binding of a new recording when capture starts: the chosen map version, else the latest version of
    the station 档案. Returns the binding row (or {} when the station has no 档案)."""
    if not map_id:
        current = station(root)
        head = head_of(current['profileId'], root) if current else None
        if head is None:
            return {}
        map_id = head['id']
    reason = '采集开始时绑定' if source == 'capture' else '录制后整理时补写绑定（录制时没有写入）'
    return bind(recording_id, map_id, reason=reason, source=source, root=root)


def lineage(body) -> str:
    """The 档案 (profile) a map version belongs to."""
    return body.get('profileId') or body['mapId']


def display_name(body) -> str:
    if body.get('name'):
        return body['name']
    scoped = body.get('recordingIds') or []
    return ('旧布局 · ' + scoped[0]) if body.get('status') == 'legacy' and scoped else lineage(body)


def profiles(root=None) -> list:
    """Every 档案: {profileId, name, head{id, version, sha256}, versions[...], recordingIds (scope of the head),
    usedBy[{recordingId, mapId, version, isHead}]}, newest first."""
    known = maps(root)
    groups = {}
    for key, entry in known.items():
        groups.setdefault(lineage(entry['map']), []).append((key, entry))
    used = bindings(root)['recordings']
    active = (station(root) or {}).get('profileId')
    out = []
    for pid, rows in groups.items():
        rows.sort(key=lambda kv: kv[1]['map']['version'])
        head_id, head = rows[-1]
        ids = {k for k, _ in rows}
        out.append(dict(
            profileId=pid, name=display_name(head['map']), status=head['map']['status'], station=pid == active,
            head=dict(id=head_id, version=head['map']['version'], sha256=head['sha256']),
            recordingIds=head['map'].get('recordingIds'), createdAt=head['map'].get('createdAt'),
            versions=[dict(id=k, version=e['map']['version'], sha256=e['sha256'], name=display_name(e['map']),
                           createdAt=e['map'].get('createdAt'), parentSha256=e['map'].get('parentSha256')) for k, e in rows],
            usedBy=sorted((dict(recordingId=rid, mapId=row['mapId'], version=known[row['mapId']]['map']['version'],
                                isHead=row['mapId'] == head_id)
                           for rid, row in used.items() if row.get('mapId') in ids), key=lambda r: r['recordingId'])))
    out.sort(key=lambda p: (p['createdAt'] or '', p['profileId']), reverse=True)
    return out


def head_of(profile_id, root=None):
    if not profile_id:
        return None
    rows = [(k, e) for k, e in maps(root).items() if lineage(e['map']) == profile_id]
    if not rows:
        return None
    key, entry = max(rows, key=lambda kv: kv[1]['map']['version'])
    return dict(id=key, version=entry['map']['version'], sha256=entry['sha256'], map=entry['map'], path=entry['path'])


def _body(profile_id, version, edit, *, name, parent, scope, hand, extra=None):
    regions = edit.get('regions')
    held = {tuple(c) for r in regions or [] if isinstance(r, dict) for c in r.get('cells') or []
            if isinstance(c, (list, tuple))}
    reserved = edit.get('reserved')
    if reserved is None:
        reserved = [[r, c] for r in range(ROWS) for c in range(COLS) if (r, c) not in held]
    main = edit.get('hand') or hand
    body = dict(schema=SCHEMA, mapId=f'{profile_id}-v{version}', profileId=profile_id, name=name, version=version,
                hand=main, status='operator_confirmed', grid=dict(rows=ROWS, cols=COLS),
                surfaceModel=SURFACE_MODELS.get(main, SURFACE_MODEL), regions=regions, reserved=reserved, parentSha256=parent,
                note=str(edit.get('note') or '')[:2000], createdAt=datetime.now(timezone.utc).isoformat(),
                source='capture-station 手套触觉布局')
    if scope:
        body['recordingIds'] = list(scope)
    # Other-hand settings (2026-11-30): written on every new version; older versions without them read as mirror.
    body['otherHand'] = edit.get('otherHand') or (extra or {}).pop('otherHand', None) or 'mirror'
    body.update(extra or {})
    return body


def save_profile(profile_id, parent_sha256, edit, *, name=None, copy_of=None, rebind=(), root=None) -> dict:
    """Save a 档案 version. profile_id None creates a new 档案 (version 1; copy_of = the mapId it was copied from,
    recorded as copiedFrom and parentSha256). Otherwise parent_sha256 must be the 档案's head, else Conflict(head),
    and the new version keeps the head's recording scope and (unless name is given) its name. rebind: recordings that
    switch to the new version (bind)."""
    if not isinstance(edit, dict):
        raise ValueError('需要 map 对象')
    rebind = [_recording(rid) for rid in rebind or ()]
    with _lock:
        if profile_id is None:
            source = maps(root).get(copy_of) if copy_of else None
            if copy_of and source is None:
                raise ValueError(f'没有映射 {copy_of}')
            new_id = 'p-' + secrets.token_hex(4)
            label = str(name or '').strip() or ((display_name(source['map']) + ' 副本') if source else '新档案')
            body = _body(new_id, 1, edit, name=label, parent=source['sha256'] if source else None, scope=None,
                         hand=source['map']['hand'] if source else 'left',
                         extra=dict(copiedFrom=copy_of) if source else None)
        else:
            head = head_of(profile_id, root)
            if head is None:
                raise ValueError(f'没有档案 {profile_id}')
            if head['sha256'] != parent_sha256:
                raise Conflict(head)
            label = str(name).strip() if name is not None and str(name).strip() else display_name(head['map'])
            body = _body(profile_id, head['version'] + 1, edit, name=label, parent=head['sha256'],
                         scope=head['map'].get('recordingIds'), hand=head['map']['hand'],
                         extra=dict(otherHand=head['map'].get('otherHand', 'mirror')))
            if body['mapId'] in maps(root):
                body['mapId'] = f"{profile_id}-v{body['version']}-{secrets.token_hex(2)}"
        stored = store_map(body, root)
        for rid in rebind:
            bind(rid, body['mapId'], reason='保存档案时改用新版本', root=root)
    return dict(stored, profileId=body['profileId'], name=body['name'], rebound=rebind)


def save_version(recording_id, parent_sha256, edit, root=None) -> dict:
    """Per-recording save (the older touch-layout endpoint): parent_sha256 must be the map the recording uses now
    (None when it has none), else Conflict. When that map is its 档案's head, the 档案 gets a new version; otherwise
    (no map, or an older version) a new 档案 is created. Only this recording switches to the new version."""
    rid = _recording(recording_id)
    with _lock:
        current = resolve(rid, root)
        if (current['sha256'] if current else None) != parent_sha256:
            raise Conflict(current)
        if current is not None:
            pid = lineage(current['map'])
            head = head_of(pid, root)
            if head and head['sha256'] == current['sha256']:
                return dict(save_profile(pid, head['sha256'], edit, rebind=[rid], root=root), binding='explicit')
            return dict(save_profile(None, None, edit, copy_of=current['id'], rebind=[rid], root=root), binding='explicit')
        return dict(save_profile(None, None, edit, name=f'{rid} 布局', rebind=[rid], root=root), binding='explicit')


# ----------------------------------------------------------------------------- legacy migration
# 03 atlas layout (scripts/hand03_touch_atlas.py, LEFT glove): palm rows 0-14 x columns 4-19, finger strips rows
# 17-22 x 4 columns; row 17 at the knuckle (proximal -> distal = +row), columns increase from the thumb side
# (radial -> ulnar = +col), the same for the palm (row 0 at the wrist, column 4 on the thumb side).
LEGACY_FINGER_COLUMNS = {'thumb': (0, 3), 'index': (4, 7), 'middle': (8, 11), 'ring': (12, 15), 'little': (16, 19)}
LEGACY_PALM = ((0, 14), (4, 19))
LEGACY_STRIP_ROWS = (17, 22)
LEGACY_DIRECTION = dict(proximalToDistal='+row', radialToUlnar='+col')
SITE_FINGER = {'thumb': 'thumb', 'index': 'index', 'middle': 'middle', 'ring': 'ring', 'pinky': 'little', 'little': 'little'}


def _layout_region(r, c):
    (r0, r1), (c0, c1) = LEGACY_PALM
    if r0 <= r <= r1 and c0 <= c <= c1:
        return 'palm'
    if LEGACY_STRIP_ROWS[0] <= r <= LEGACY_STRIP_ROWS[1]:
        for finger, (a, b) in LEGACY_FINGER_COLUMNS.items():
            if a <= c <= b:
                return finger
    return None


def _site_cells(site):
    if site.get('cells') is not None:
        return [tuple(int(v) for v in x) for x in site['cells']]
    return [divmod(int(b) - 6, COLS) for b in site.get('bytes') or []]


def legacy_regions(sites):
    """{(region, kind): set(cells)} from 03 touch sites (operator map or calibration touch_sites) and the atlas layout:
    a site's cells go to its finger (role bend -> kind bend), every other cell to its layout region, and cells of
    no region (wrist strap rows, dorsal / uncoloured cells) are left for reserved."""
    out, taken = {}, set()
    for site in sites or []:
        finger = SITE_FINGER.get(str(site.get('finger') or str(site.get('id', '')).split('_')[0]))
        if finger is None:
            continue
        kind = 'bend' if site.get('role') == 'bend' else 'pressure'
        for rc in _site_cells(site):
            if rc in taken:
                raise ValueError(f'旧映射里格子 {list(rc)} 属于两个位点')
            taken.add(rc)
            out.setdefault((finger, kind), set()).add(rc)
    for r in range(ROWS):
        for c in range(COLS):
            region = _layout_region(r, c)
            if region and (r, c) not in taken:
                out.setdefault((region, 'pressure'), set()).add((r, c))
    return out


def legacy_surface_faces(groups, mano_doc):
    """Initial surfaceFaces from the 01 hand-mesh asset's faceCells (ego_capture.hand_mesh; frozen 04 ABC Part A/B atlas,
    device = 20 r + c):
    a face goes to the region holding the largest share of its cells when that beats both instrumented cells of
    no region and uninstrumented skin (the rule of the 03 editor's atlasFaces)."""
    own = {r * COLS + c: key for key, cells in groups.items() for r, c in cells}
    out = {}
    for face, rows in enumerate(mano_doc['faceCells']):
        score, inst, other = {}, 0.0, 0.0
        for device, share in rows:
            inst += share
            key = own.get(int(device))
            if key:
                score[key] = score.get(key, 0) + share
            else:
                other += share
        best, weight = None, max(other, 1 - inst)
        for key, w in score.items():
            if w > weight:
                best, weight = key, w
        if best:
            out.setdefault(best, []).append(face)
    return out


def legacy_map(sites, *, source, mano_doc=None, note=''):
    groups = legacy_regions(sites)
    faces = legacy_surface_faces(groups, mano_doc) if mano_doc else {}
    order = {name: i for i, name in enumerate(REGIONS)}
    regions = [dict(region=region, kind=kind, cells=sorted([list(x) for x in cells]), direction=dict(LEGACY_DIRECTION),
                    surfaceFaces=sorted(faces.get((region, kind), [])))
               for (region, kind), cells in sorted(groups.items(), key=lambda kv: (order[kv[0][0]], kv[0][1] != 'pressure'))]
    held = {rc for cells in groups.values() for rc in cells}
    body = dict(schema=SCHEMA, mapId='pending', version=1, hand='left', status='legacy', grid=dict(rows=ROWS, cols=COLS),
                surfaceModel=SURFACE_MODEL, regions=regions,
                reserved=[[r, c] for r in range(ROWS) for c in range(COLS) if (r, c) not in held],
                parentSha256=None, note=note, source=source,
                provenance=dict(layout='scripts/hand03_touch_atlas.py (palm rows 0-14 x cols 4-19, finger strips rows 17-22)',
                                direction='atlas skeleton rule: row 17 at the knuckle (+row distal), columns from the thumb side (+col ulnar)',
                                surfaceFaces='01 hand-mesh asset faceCells (ego_capture.hand_mesh: '
                                             + hand_mesh_name() + '), majority share'
                                if mano_doc else 'empty'))
    return body


def hand_mesh_name():
    from . import hand_mesh
    try:
        return hand_mesh.entry('left')['file']
    except hand_mesh.HandMeshMissing:
        return 'missing'


def migrate(recordings, *, root=None, mano_doc=None):
    """Convert each recording's old 03 map (viewer/hand03-touch-map/<rid>.json, ego-03-touch-map-v1) or, when it has
    none, its calibration touch_sites into a legacy map bound to that recording. Old files are only read. Recordings
    that already have a binding are left alone. recordings = {rid: {'touchMap': path|None, 'calibration': path|None}}.
    Returns one row per recording."""
    if mano_doc is None:            # initialise from the 01 hand-mesh asset (raises when it is missing)
        from . import hand_mesh
        mano_doc = hand_mesh.load('left')
    rows = []
    for rid, src in sorted(recordings.items()):
        rid = _recording(rid)
        if resolve(rid, root):
            rows.append(dict(recordingId=rid, status='already_bound'))
            continue
        old, kind, path = None, None, None
        if src.get('touchMap') and Path(src['touchMap']).is_file():
            path = Path(src['touchMap'])
            old = _read(path)
            if old.get('schema') != 'ego-03-touch-map-v1' or old.get('recordingId') not in (None, rid):
                raise ValueError(f'{path} 不是这条录制的 ego-03-touch-map-v1')
            sites, kind = old['sites'], 'operator_touch_map'
        elif src.get('calibration') and _data_root.resolve(src['calibration']).is_file():
            path = _data_root.resolve(src['calibration'])
            sites, kind = _read(path).get('touch_sites') or [], 'calibration_touch_sites'
        else:
            rows.append(dict(recordingId=rid, status='no_source'))
            continue
        body = legacy_map(sites, source=f'migrated from {kind}', mano_doc=mano_doc,
                          note=f'Legacy conversion of {path.name} ({kind}, sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}).')
        body['recordingIds'] = [rid]
        if old is not None and (old.get('surface') or {}).get('source') == 'operator_painted' \
                and (old.get('surface') or {}).get('model') == SURFACE_MODEL:
            painted = {}
            for site_id, ids in (old['surface'].get('faces') or {}).items():
                site = next((s for s in sites if s.get('id') == site_id), {})
                key = (SITE_FINGER.get(str(site.get('finger') or site_id.split('_')[0])),
                       'bend' if site.get('role') == 'bend' else 'pressure')
                painted.setdefault(key, set()).update(int(i) for i in ids)
            seen = set()
            for region in body['regions']:
                mine = painted.get((region['region'], region['kind']), set()) - seen
                region['surfaceFaces'] = sorted(mine)
                seen |= mine
            body['provenance']['surfaceFaces'] = 'operator-painted faces of the old 03 map'
        body['mapId'] = f'legacy-{rid.lower()}-{canonical_sha256(body)[:8]}'
        stored = store_map(body, root)
        bind(rid, body['mapId'], reason=f'迁移自 {kind}', root=root)
        rows.append(dict(recordingId=rid, status='migrated', source=kind, sourcePath=str(path), mapId=body['mapId'],
                         sha256=stored['sha256'], reservedCells=len(body['reserved']),
                         regions={f"{r['region']}/{r['kind']}": len(r['cells']) for r in body['regions']},
                         surfaceFaces=sum(len(r['surfaceFaces']) for r in body['regions'])))
    return rows


def summary(root=None) -> dict:
    """Page state: maps (newest first) and the problems found while reading."""
    rows = []
    for key, entry in maps(root).items():
        body = entry['map']
        rows.append(dict(id=key, version=body['version'], status=body['status'], hand=body['hand'],
                         recordingIds=body.get('recordingIds'), parentSha256=body.get('parentSha256'),
                         sha256=entry['sha256'], createdAt=body.get('createdAt'), source=body.get('source'),
                         note=body.get('note'), reservedCells=len(body.get('reserved') or []),
                         regions=[dict(region=r['region'], kind=r.get('kind', 'pressure'), cells=len(r['cells']),
                                       faces=len(r.get('surfaceFaces') or []), direction=r.get('direction'))
                                  for r in body['regions']]))
    rows.sort(key=lambda r: (r['createdAt'] or '', r['id']), reverse=True)
    return dict(schema=SCHEMA, grid=dict(rows=ROWS, cols=COLS), regions=list(REGIONS), kinds=list(KINDS), axes=list(AXES),
                maps=rows, problems=problems(root))
