"""视触对时标定 profiles (00 设备与标定, 2026-12-01; owner: 「和标定板一样道理的参数」): the glove -> video time offset of a
station, measured by tapping the iPad board with the gloved finger (ego_capture.tap_sync), kept as versioned profiles and
bound to a recording at capture start -- the same pattern as head_stereo_profiles.

Layout under <station>/calibration/visuotactile-clock/:
    <device>/v<N>.json     immutable profile (schema ego-visuotactile-clock-profile-v1), identified by sha256
    <device>/latest.json   pointer {schema, device, version, sha256}
    bindings.json          {schema, recordings: {recordingId: {device, version, sha256, source, reason, boundAt}}}
    .last-good/bindings.json   last checked bindings (a broken bindings.json falls back to it)
<device> is the glove identity (e.g. 'glove-left-<serial>') or 'station'.

Profile body: device, version, createdAt, offsetMs (time-model convention: video time = glove receipt time + offsetMs;
= -gloveLagMs), gloveLagMs (glove onset - tap), rmsMs,
taps {total, accepted}, ipadTouchLatencyMs (+ 'uncorrected'), rttMs {median, max}, calibrationRecording, identity
{glove, camera, station}, sourceDetail.
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[2] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[2] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = 'ego-visuotactile-clock-profile-v1'
LATEST_SCHEMA = 'ego-visuotactile-clock-latest-v1'
BINDINGS_SCHEMA = 'ego-visuotactile-clock-bindings-v1'
STATION = _data_root.data_workspace() / 'outputs/capture-station'
BIND_SOURCES = ('capture_start', 'operator', 'import')
DEVICE_PATTERN = re.compile(r'^[0-9A-Za-z_.-]{1,80}$')
RECORDING_PATTERN = re.compile(r'^[0-9A-Za-z_.-]{1,96}$')
BINDINGS_WARNINGS = []


def store(root=None) -> Path:
    return Path(root or STATION) / 'calibration' / 'visuotactile-clock'


def canonical_sha256(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode('utf-8')).hexdigest()


def _now(now=None):
    return now or datetime.now(timezone.utc).isoformat(timespec='seconds')


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding='utf-8')
    os.replace(tmp, path)


def _device(value):
    if not isinstance(value, str) or not DEVICE_PATTERN.fullmatch(value):
        raise ValueError('视触对时标定的设备名无效')
    return value


def _recording(value):
    if not isinstance(value, str) or not RECORDING_PATTERN.fullmatch(value):
        raise ValueError('录制编号无效')
    return value


def validate(body) -> dict:
    if not isinstance(body, dict):
        raise ValueError('视触对时标定格式无效')
    _device(body.get('device'))
    for key in ('offsetMs', 'rmsMs'):
        v = body.get(key)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not -1000 <= v <= 1000:
            raise ValueError(f'{key} 需在 -1000..1000 ms')
    if body.get('origin') == 'manual':          # 00 card 「手动填写」 (2026-12-01): no taps, a reason instead
        if not str(body.get('reason') or '').strip():
            raise ValueError('手动填写需要写明原因')
        return dict(body)
    taps = body.get('taps') or {}
    if not isinstance(taps.get('accepted'), int) or taps['accepted'] < 1:
        raise ValueError('至少需要一处被采纳的点按')
    return dict(body)


def origin(body) -> str:
    """'tap' (iPad 点按), 'manual' (手动填写) or 'imported' (another measurement, e.g. v1 from 009)."""
    if body.get('origin') in ('manual', 'imported', 'tap'):
        return body['origin']
    method = (body.get('measurement') or {}).get('method')
    return 'imported' if method and method != 'tap_sync' else 'tap'


def set_latest(device, version, root=None) -> dict:
    """「设为当前」: new recordings bind this version from now on; bound recordings are not touched."""
    body = load(device, version, root)
    _write(store(root) / device / 'latest.json', dict(schema=LATEST_SCHEMA, device=device, version=body['version'],
                                                      sha256=body['sha256']))
    return body


def path_of(device, version, root=None) -> Path:
    return store(root) / _device(device) / f'v{int(version)}.json'


def versions(device, root=None) -> list:
    folder = store(root) / _device(device)
    found = []
    for p in folder.glob('v*.json') if folder.is_dir() else ():
        m = re.fullmatch(r'v(\d+)\.json', p.name)
        if m:
            found.append(int(m[1]))
    return sorted(found)


def load(device, version, root=None) -> dict:
    body = _read(path_of(device, version, root))
    if body.get('schema') != SCHEMA or body.get('sha256') != canonical_sha256({k: v for k, v in body.items() if k != 'sha256'}):
        raise ValueError(f'视触对时标定 {device} v{version} 校验失败')
    return body


def latest(device, root=None) -> dict | None:
    path = store(root) / _device(device) / 'latest.json'
    if not path.is_file():
        return None
    row = _read(path)
    body = load(device, row['version'], root)
    if body['sha256'] != row.get('sha256'):
        raise ValueError(f'视触对时标定 {device} latest 指针与档案不符')
    return body


def save(body, *, root=None, now=None) -> dict:
    body = validate(body)
    device = body['device']
    version = (versions(device, root) or [0])[-1] + 1
    stored = {k: v for k, v in body.items() if k not in ('version', 'createdAt', 'schema', 'sha256')}
    stored.update(schema=SCHEMA, version=version, createdAt=_now(now))
    stored['sha256'] = canonical_sha256(stored)
    _write(path_of(device, version, root), stored)
    _write(store(root) / device / 'latest.json', dict(schema=LATEST_SCHEMA, device=device, version=version,
                                                      sha256=stored['sha256']))
    return stored


def _check_bindings(value):
    if not isinstance(value, dict) or value.get('schema') != BINDINGS_SCHEMA or not isinstance(value.get('recordings'), dict):
        raise ValueError('视触对时标定绑定表格式无效')
    for rec, row in value['recordings'].items():
        _recording(rec)
        _device(row.get('device'))
        if not isinstance(row.get('version'), int) or row.get('source') not in BIND_SOURCES:
            raise ValueError(f'视触对时标定绑定 {rec} 无效')
    return value


def bindings(root=None) -> dict:
    path = store(root) / 'bindings.json'
    try:
        return _check_bindings(_read(path)) if path.is_file() else dict(schema=BINDINGS_SCHEMA, recordings={})
    except (OSError, ValueError) as error:
        BINDINGS_WARNINGS.append(f'bindings.json 无法读取，使用 .last-good：{error}')
        good = store(root) / '.last-good' / 'bindings.json'
        return _check_bindings(_read(good)) if good.is_file() else dict(schema=BINDINGS_SCHEMA, recordings={})


def _write_bindings(value, root=None):
    _check_bindings(value)
    _write(store(root) / 'bindings.json', value)
    _write(store(root) / '.last-good' / 'bindings.json', value)


def bind(recording_id, device, version, *, source, reason='', root=None, now=None) -> dict:
    rec = _recording(recording_id)
    if source not in BIND_SOURCES:
        raise ValueError('绑定来源无效')
    body = load(device, version, root)
    value = bindings(root)
    row = dict(device=device, version=int(version), sha256=body['sha256'], source=source, reason=str(reason)[:200],
               boundAt=_now(now))
    value['recordings'][rec] = row
    _write_bindings(value, root)
    return row


def devices(root=None) -> list:
    folder = store(root)
    return sorted(p.name for p in folder.iterdir() if p.is_dir() and not p.name.startswith('.')) if folder.is_dir() else []


def capture_binding(recording_id, device=None, *, root=None) -> dict | None:
    """Capture start: bind the latest profile (of `device`, else the only / most recent device) to the recording.
    None when no profile exists yet (the recording then uses the time model's other sources)."""
    names = [device] if device else devices(root)
    best = None
    for name in names:
        body = latest(name, root)
        if body and (best is None or body['createdAt'] > best['createdAt']):
            best = body
    if best is None:
        return None
    return bind(recording_id, best['device'], best['version'], source='capture_start', reason='录制开始时绑定最新对时标定',
                root=root)


def resolve(recording_id, root=None) -> dict | None:
    """{body, binding} of the profile bound to a recording, or None (unbound)."""
    try:
        rec = _recording(recording_id)
    except ValueError:
        return None
    row = bindings(root)['recordings'].get(rec)
    if not row:
        return None
    body = load(row['device'], row['version'], root)
    if body['sha256'] != row['sha256']:
        raise ValueError(f'{rec} 绑定的视触对时标定 sha256 已变化')
    return dict(body=body, binding=row)
