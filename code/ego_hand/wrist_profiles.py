"""Wrist tag calibration archive (标定档案): versioned wrist_from_marker install poses of the wrist tags.

Only the wrist tags are archived. Every profile is stored verbatim as an immutable JSON file
<station>/calibration/wrist-tag-profiles/profiles/<profileId>.json in the 01/03 contract schema
ego-01-calibration-profile-v1:

  profileId, version, status (validated | draft | archived), source, label, recordingIds?, parentSha256?,
  markers[{idx, side, sizeMm, wrist_from_marker{rotation 3x3, quaternion_xyzw?, translationM}}],
  cameraExtrinsics?, provenance{...}, notes, and for station-wide versions effectiveFrom (ISO-8601 with zone).

Its identity is the canonical sha256 (sorted keys, compact JSON). A recording uses (resolve):
  1. its explicit binding in bindings.json (operator choice, e.g. a profile fitted on that recording), else
  2. the non-draft station version in effect when it was recorded: latest effectiveFrom <= metadata created_at.

01 aligns with the resolved profile (layouts()), the delivery names it (handSamples.calibrationProfile) and 03
reads the same resolution per recording. A profile never changes after import; a correction is a new profile.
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
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

SCHEMA = 'ego-01-calibration-profile-v1'
BINDINGS_SCHEMA = 'ego-wrist-tag-bindings-v1'
STATUSES = ('validated', 'operator_adjusted', 'draft', 'archived')
ID_PATTERN = re.compile(r'^[a-z0-9][a-z0-9._-]{0,63}$')
RECORDING_PATTERN = re.compile(r'^[0-9A-Za-z][0-9A-Za-z_.-]{0,79}$')
STATION = _data_root.data_workspace() / 'outputs/capture-station'
_lock = threading.Lock()


def store(root=None) -> Path:
    return Path(root or STATION) / 'calibration' / 'wrist-tag-profiles'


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
    rid = str(recording_id)
    if not RECORDING_PATTERN.match(rid) or '..' in rid:
        raise ValueError('录制编号无效')
    return rid


def _when(value):
    stamp = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    if stamp.tzinfo is None:
        raise ValueError('effectiveFrom 必须带时区')
    return stamp.astimezone(timezone.utc)


def _check_marker(row):
    idx = row.get('idx')
    if isinstance(idx, bool) or not isinstance(idx, int) or not 0 <= idx <= 999:
        raise ValueError(f'标签编号无效：{idx!r}')
    if row.get('side', 'left') not in ('left', 'right'):
        raise ValueError(f'ID{idx} 手别无效')
    size = row.get('sizeMm')
    if not isinstance(size, (int, float)) or not 5 <= size <= 500:
        raise ValueError(f'ID{idx} 边长 sizeMm 无效')
    w = row.get('wrist_from_marker') or {}
    rotation = np.asarray(w.get('rotation'), float)
    translation = np.asarray(w.get('translationM'), float)
    if rotation.shape != (3, 3) or translation.shape != (3,):
        raise ValueError(f'ID{idx} 缺少 wrist_from_marker 的 rotation 3x3 / translationM')
    if not (np.isfinite(rotation).all() and np.isfinite(translation).all()):
        raise ValueError(f'ID{idx} 安装位姿含非数值')
    if np.abs(rotation.T @ rotation - np.eye(3)).max() > 1e-5 or abs(np.linalg.det(rotation) - 1) > 1e-5:
        raise ValueError(f'ID{idx} 的旋转不是正交矩阵')
    if np.abs(translation).max() > 0.5:
        raise ValueError(f'ID{idx} 的位置超过 0.5 m，请检查单位（米）')


def validate(body) -> dict:
    """Check a profile in the contract schema; the body itself is stored unchanged."""
    if not isinstance(body, dict) or body.get('schema') != SCHEMA:
        raise ValueError(f'档案 schema 必须是 {SCHEMA}')
    if not ID_PATTERN.match(str(body.get('profileId') or '')):
        raise ValueError('profileId 只能用小写字母、数字和 ._-')
    version = body.get('version')
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError('version 必须是正整数')
    if body.get('status') not in STATUSES:
        raise ValueError(f'status 只能是 {STATUSES}')
    markers = body.get('markers') or []
    if not markers:
        raise ValueError('档案至少要有一个标签')
    for row in markers:
        _check_marker(row)
    if len({(m.get('side', 'left'), m['idx']) for m in markers}) != len(markers):
        raise ValueError('同一标签编号出现两次')
    if len({m.get('side', 'left') for m in markers}) != 1:
        raise ValueError('一份档案只描述一只手')
    if body.get('hand') is not None and body['hand'] != markers[0].get('side', 'left'):
        raise ValueError('顶层 hand 与标签的 side 不一致')
    if body.get('effectiveFrom') is not None:
        _when(body['effectiveFrom'])
    for rid in body.get('recordingIds') or []:
        _recording(rid)
    return body


def _last_good(root, name):
    return store(root) / '.last-good' / name


def _remember(root, name, value):
    """Keep a copy of a version that passed the check (profiles: the imported body; bindings: the last valid file)."""
    path = _last_good(root, name)
    if not path.is_file() or canonical_sha256(_read(path)) != canonical_sha256(value):
        _write(path, value)


def problems(root=None) -> list:
    """Archive files that failed the check on the last read and the version used instead."""
    profiles(root)
    bindings(root)
    return list(_PROBLEMS.get(str(store(root)), {}).values())


_PROBLEMS = {}


def _note(root, key, problem=None):
    bucket = _PROBLEMS.setdefault(str(store(root)), {})
    if problem is None:
        bucket.pop(key, None)
    else:
        bucket[key] = problem


def profiles(root=None) -> dict:
    """Imported profiles, each checked on read. A file that is unreadable, fails validate() or differs from what
    was imported (profiles are immutable) is not used: its imported copy (.last-good/profiles/<id>.json) is."""
    folder = store(root) / 'profiles'
    out = {}
    names = {p.stem for p in folder.glob('*.json')} if folder.is_dir() else set()
    kept = store(root) / '.last-good' / 'profiles'
    names |= {p.stem for p in kept.glob('*.json')} if kept.is_dir() else set()
    for name in sorted(names):
        path, copy = folder / f'{name}.json', kept / f'{name}.json'
        reference = _read(copy) if copy.is_file() else None
        try:
            body = validate(_read(path))
            if body['profileId'] != name:
                raise ValueError('文件名与 profileId 不一致')
            if reference is not None and canonical_sha256(body) != canonical_sha256(reference):
                raise ValueError('档案内容与导入时不同（档案不可修改，请用新的 profileId 导入）')
            if reference is None:
                _remember(root, f'profiles/{name}.json', body)
            _note(root, f'profile:{name}')
        except (OSError, ValueError, KeyError, TypeError) as error:
            if reference is None:
                _note(root, f'profile:{name}', dict(file=f'profiles/{name}.json', problem=str(error), using='excluded'))
                continue
            body = reference
            _note(root, f'profile:{name}', dict(file=f'profiles/{name}.json', problem=str(error), using='imported_copy'))
        out[body['profileId']] = dict(profile=body, sha256=canonical_sha256(body), path=path if path.is_file() else copy)
    return out


DISPLAY_SCHEMA = 'ego-wrist-tag-display-v1'


def hidden_profiles(root=None) -> set:
    """Profile ids hidden from the 标定档案 list (display only: profiles stay immutable and resolvable)."""
    path = store(root) / 'display.json'
    if not path.is_file():
        return set()
    value = _read(path)
    return set(value.get('hidden') or []) if value.get('schema') == DISPLAY_SCHEMA else set()


def set_hidden(ids, *, reason, root=None) -> dict:
    known = profiles(root)
    unknown = [i for i in ids if i not in known]
    if unknown:
        raise ValueError('没有这些档案：' + '、'.join(unknown))
    value = dict(schema=DISPLAY_SCHEMA, hidden=sorted(set(ids)), reason=reason,
                 updatedAt=datetime.now(timezone.utc).isoformat())
    _write(store(root) / 'display.json', value)
    return value


def import_profile(body, root=None) -> dict:
    """Check first, then store the profile verbatim (and its imported copy). The same profileId with different
    content is refused: profiles are immutable. A new profile without a top-level hand gets the one its markers give
    (2026-11-30: every new profile carries hand at the top level; older stored profiles stay as they are)."""
    validate(body)
    plain = body
    if body.get('hand') is None:
        body = dict(body, hand=profile_hand(body)[0])
    path = store(root) / 'profiles' / f"{body['profileId']}.json"
    with _lock:
        known = profiles(root)
        if body['profileId'] in known:
            if known[body['profileId']]['sha256'] not in (canonical_sha256(body), canonical_sha256(plain)):
                raise ValueError(f"档案 {body['profileId']} 已存在且内容不同；修改请用新的 profileId 导入")
        else:
            _write(path, body)
        _remember(root, f"profiles/{body['profileId']}.json", body)
    return dict(profileId=body['profileId'], version=body['version'], sha256=canonical_sha256(body), path=path)


def _check_bindings(value, known):
    if not isinstance(value, dict) or value.get('schema') != BINDINGS_SCHEMA or not isinstance(value.get('recordings'), dict):
        raise ValueError(f'绑定文件格式不对（需要 schema {BINDINGS_SCHEMA} 与 recordings）')
    for rid, row in value['recordings'].items():
        _recording(rid)
        entry = known.get((row or {}).get('profileId'))
        if entry is None:
            raise ValueError(f'{rid} 绑定的档案 {(row or {}).get("profileId")} 不存在')
        if row.get('sha256') != entry['sha256']:
            raise ValueError(f'{rid} 绑定时的档案 sha256 与现有档案不符')
        allowed = entry['profile'].get('recordingIds')
        if allowed and rid not in allowed:
            raise ValueError(f'{rid} 不在档案 {row["profileId"]} 的适用录制中')
    return value


def bindings(root=None) -> dict:
    """bindings.json, checked on read; when it fails, the last version that passed is used and reported."""
    path = store(root) / 'bindings.json'
    if not path.is_file():
        return dict(schema=BINDINGS_SCHEMA, recordings={})
    known = profiles(root)
    try:
        value = _check_bindings(_read(path), known)
        _remember(root, 'bindings.json', value)
        _note(root, 'bindings')
        return value
    except (OSError, ValueError, TypeError) as error:
        copy = _last_good(root, 'bindings.json')
        if not copy.is_file():
            raise ValueError(f'绑定文件未通过检查且没有上一版：{error}')
        _note(root, 'bindings', dict(file='bindings.json', problem=str(error), using='last_good'))
        return _read(copy)


def _replace_bindings(root, value):
    """Check first, then replace bindings.json atomically."""
    _check_bindings(value, profiles(root))
    _write(store(root) / 'bindings.json', value)
    _remember(root, 'bindings.json', value)


def profile_hand(body):
    """(hand, problem): the profile's top-level hand; an older profile without one is read from markers[].side when
    every marker agrees (problem names a disagreement). Profiles are immutable, so nothing is written back."""
    if body.get('hand') in ('left', 'right'):
        return body['hand'], None
    sides = {str(m.get('side') or 'left').lower() for m in body.get('markers') or []}
    if len(sides) == 1 and sides <= {'left', 'right'}:
        return sides.pop(), None
    return None, f"标签的 side 不一致（{sorted(sides)}），无法推断手别"


def capture_binding(recording_id, when=None, root=None) -> dict:
    """Bind a new recording, when capture starts, to the profile in effect then (the by-recording-time rule)."""
    when = when or datetime.now(timezone.utc)
    got = station_profile_at(profiles(root), when)
    if got is None:
        return {}
    return bind(recording_id, got['activeProfileId'], reason='采集开始时绑定（当时生效的档案）', root=root)


def bind(recording_id, profile_id, *, reason, root=None) -> dict:
    """Explicitly bind one recording to a profile (overrides the by-time default); no profile_id unbinds."""
    recording_id = _recording(recording_id)
    if not profile_id:
        # Back to the by-recording-time default.
        with _lock:
            value = bindings(root)
            removed = value['recordings'].pop(recording_id, None)
            _replace_bindings(root, value)
        return dict(removed=removed)
    known = profiles(root)
    if profile_id not in known:
        raise ValueError(f'没有档案 {profile_id}')
    allowed = known[profile_id]['profile'].get('recordingIds')
    if allowed and recording_id not in allowed:
        raise ValueError(f'档案 {profile_id} 只适用于 {allowed}')
    with _lock:
        value = bindings(root)
        value['recordings'][recording_id] = dict(profileId=profile_id, sha256=known[profile_id]['sha256'],
                                                 reason=str(reason)[:300], boundAt=datetime.now(timezone.utc).isoformat())
        _replace_bindings(root, value)
    return value['recordings'][recording_id]


def recorded_at(session) -> datetime | None:
    """When the recording started (metadata created_at, else the session folder name in UTC+8 station time)."""
    meta_path = Path(session) / 'metadata.json'
    meta = _read(meta_path) if meta_path.is_file() else {}
    if meta.get('created_at'):
        return _when(meta['created_at'])
    if meta.get('start_host_ns'):
        return datetime.fromtimestamp(int(meta['start_host_ns']) / 1e9, timezone.utc)
    found = re.match(r'(\d{8})-(\d{6})', Path(session).name)
    if found:
        local = datetime.strptime(found.group(1) + found.group(2), '%Y%m%d%H%M%S')
        return (local - timedelta(hours=8)).replace(tzinfo=timezone.utc)
    return None


def resolve(session, root=None) -> dict | None:
    """The profile this recording uses: {activeProfileId, version, sha256, path, binding, profile} or None."""
    session = Path(session)
    if root is None and session.parent.name == 'sessions':
        root = session.parent.parent
    known = profiles(root)
    if not known:
        return None
    rid = session.name
    explicit = bindings(root)['recordings'].get(rid)
    if explicit:
        entry = known.get(explicit['profileId'])
        if entry is None:
            raise ValueError(f"录制 {rid} 绑定的档案 {explicit['profileId']} 不存在")
        binding = dict(kind='explicit', reason=explicit.get('reason'), boundAt=explicit.get('boundAt'))
    else:
        return station_profile_at(known, recorded_at(session))
    return resolved_profile(entry, binding)


def resolved_profile(entry, binding):
    body = entry['profile']
    return dict(activeProfileId=body['profileId'], version=body['version'], sha256=entry['sha256'],
                path=entry['path'], binding=binding, profile=body)


def station_profile_at(known, when):
    if when is None:
        return None
    timed = [entry for entry in known.values() if entry['profile'].get('effectiveFrom')
             and entry['profile']['status'] != 'draft' and not entry['profile'].get('recordingIds')
             and _when(entry['profile']['effectiveFrom']) <= when]
    if not timed:
        return None
    entry = max(timed, key=lambda e: (_when(e['profile']['effectiveFrom']), e['profile']['version']))
    return resolved_profile(entry, dict(kind='by_recording_time', recordedAt=when.isoformat()))


def can_activate(profile):
    """Station-wide profiles can be selected without reinterpreting recording-scoped evidence."""
    return bool(profile and not profile.get('recordingIds') and (
        profile['status'] in ('validated', 'operator_adjusted')
        or (profile['status'] == 'archived' and profile.get('effectiveFrom'))))


def current(root=None):
    """The one station profile effective now, using the recording-time rule."""
    return station_profile_at(profiles(root), datetime.now(timezone.utc))


def station_layouts(root=None):
    """Resolve each glove independently at the same instant, including shared profiles."""
    known = profiles(root)
    when = datetime.now(timezone.utc)
    result = {}
    for side in ('left', 'right'):
        candidates = {key: entry for key, entry in known.items()
                      if any(marker.get('side', 'left') == side for marker in entry['profile']['markers'])}
        profile = station_profile_at(candidates, when)
        if profile:
            result[side] = layouts(profile)[side]
    return result


def layouts(resolved) -> dict:
    """The resolved profile as the world_frame / marker_layout layout ({side: {frame, markers}})."""
    from scipy.spatial.transform import Rotation
    out = {}
    for m in resolved['profile']['markers']:
        rotation = np.asarray(m['wrist_from_marker']['rotation'], float)
        out.setdefault(m.get('side', 'left'), dict(frame='wrist_local', markers=[]))['markers'].append(dict(
            idx=m['idx'], side_m=m['sizeMm'] / 1000, position_m=[float(v) for v in m['wrist_from_marker']['translationM']],
            quaternion_xyzw=[float(v) for v in Rotation.from_matrix(rotation).as_quat()],
            rotation=[float(v) for v in rotation.reshape(-1)], note=f"profile {resolved['activeProfileId']}"))
    return out


def identity(resolved, root_dir=None) -> dict:
    """Small reference to the profile for world-frame inputs and the 01 delivery."""
    base = Path(root_dir) if root_dir else STATION.parents[1]
    path = _data_root.resolve(resolved['path'])
    try:
        shown = _data_root.rel(path.resolve(), base.resolve()).as_posix()
    except ValueError:
        shown = path.as_posix()
    return dict(id=resolved['activeProfileId'], version=resolved['version'], sha256=resolved['sha256'], path=shown,
                status=resolved['profile']['status'], binding=resolved['binding']['kind'])


def add_issue(recording_id, issue, root=None) -> dict:
    recording_id = _recording(recording_id)
    if not isinstance(issue, dict):
        raise ValueError('issue 必须是对象')
    if len(json.dumps(issue, ensure_ascii=False)) > 16_000:
        raise ValueError('issue 过大')
    row = dict(id=f'issue-{int(time.time() * 1000)}', recordingId=recording_id,
               receivedAt=datetime.now(timezone.utc).isoformat(), issue=issue)
    path = store(root) / 'issues' / f'{recording_id}.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock, path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    return row
