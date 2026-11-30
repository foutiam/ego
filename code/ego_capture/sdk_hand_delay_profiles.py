"""SDK 手形延迟 profiles (00 设备与标定, 2026-12-01; user: 「00 能够完成这两个的值的调整」): how much later the glove
SDK hand shape (openxr_skeleton.jsonl, bridge_timestamp_sec basis) is than the glove receipt clock (pressure / EMF share
that stamp). Same pattern as visuotactile_clock_profiles: versioned immutable profiles, a latest pointer, bound to a
recording at capture start (latest by default), never backfilled. An unbound recording keeps the station value in
glove-clock-station.json (sdkHandShape) -- byte-identical to before for every existing recording.

Layout under <station>/calibration/sdk-hand-delay/:
    <device>/v<N>.json     immutable profile (schema ego-sdk-hand-delay-profile-v1), identified by sha256
    <device>/latest.json   pointer {schema, device, version, sha256} (moved by save and by 「设为当前」)
    bindings.json          {schema, recordings: {recordingId: {device, version, sha256, source, reason, boundAt}}}
    .last-good/bindings.json

Profile body: device, offsetMs (glove_clock convention: shape time on the receipt clock = bridge time + offsetMs; the
SDK filter lag is -offsetMs), sigmaMs, basis 'bridge_timestamp_sec', origin ('measured' | 'manual' | 'imported'),
state ('pending' | 'confirmed'), reason, measurement {recording, windows, medianLagMs, madSigmaMs, semMs, lagsMs} when
measured. A profile is never edited: confirming a pending value stores a new version with state 'confirmed'.
"""
from __future__ import annotations

import re
from pathlib import Path

from ego_capture.visuotactile_clock_profiles import (STATION, _device, _now, _read, _recording, _write,
                                                     canonical_sha256)

SCHEMA = 'ego-sdk-hand-delay-profile-v1'
LATEST_SCHEMA = 'ego-sdk-hand-delay-latest-v1'
BINDINGS_SCHEMA = 'ego-sdk-hand-delay-bindings-v1'
BASIS = 'bridge_timestamp_sec'
ORIGINS = ('measured', 'manual', 'imported')
STATES = ('pending', 'confirmed')
BIND_SOURCES = ('capture_start', 'operator')
DEVICE = 'station'
BINDINGS_WARNINGS = []


def store(root=None) -> Path:
    return Path(root or STATION) / 'calibration' / 'sdk-hand-delay'


def validate(body) -> dict:
    if not isinstance(body, dict):
        raise ValueError('SDK 手形延迟格式无效')
    _device(body.get('device'))
    v = body.get('offsetMs')
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not -500 <= v <= 500:
        raise ValueError('SDK 手形延迟需在 -500..500 ms')
    s = body.get('sigmaMs')
    if s is not None and (isinstance(s, bool) or not isinstance(s, (int, float)) or not 0 <= s <= 500):
        raise ValueError('sigmaMs 需在 0..500 ms')
    if body.get('basis') != BASIS:
        raise ValueError('SDK 手形延迟的时间基准必须是 bridge_timestamp_sec')
    if body.get('origin') not in ORIGINS or body.get('state') not in STATES:
        raise ValueError('SDK 手形延迟的来源或状态无效')
    if body['origin'] != 'measured' and not str(body.get('reason') or '').strip():
        raise ValueError('手动填写或导入的值需要写明原因')
    return dict(body)


def path_of(device, version, root=None) -> Path:
    return store(root) / _device(device) / f'v{int(version)}.json'


def versions(device=DEVICE, root=None) -> list:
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
        raise ValueError(f'SDK 手形延迟 {device} v{version} 校验失败')
    return body


def latest(device=DEVICE, root=None) -> dict | None:
    path = store(root) / _device(device) / 'latest.json'
    if not path.is_file():
        return None
    row = _read(path)
    body = load(device, row['version'], root)
    if body['sha256'] != row.get('sha256'):
        raise ValueError(f'SDK 手形延迟 {device} latest 指针与档案不符')
    return body


def _point(device, body, root=None):
    _write(store(root) / device / 'latest.json', dict(schema=LATEST_SCHEMA, device=device, version=body['version'],
                                                      sha256=body['sha256']))


def save(body, *, root=None, now=None) -> dict:
    """Store a new immutable version and make it current (latest)."""
    body = validate(body)
    device = body['device']
    version = (versions(device, root) or [0])[-1] + 1
    stored = {k: v for k, v in body.items() if k not in ('version', 'createdAt', 'schema', 'sha256')}
    stored.update(schema=SCHEMA, version=version, createdAt=_now(now))
    stored['sha256'] = canonical_sha256(stored)
    _write(path_of(device, version, root), stored)
    _point(device, stored, root)
    return stored


def set_latest(device, version, root=None) -> dict:
    """「设为当前」: new recordings bind this version from now on; bound recordings are not touched."""
    body = load(device, version, root)
    _point(device, body, root)
    return body


def confirm(device, version, *, reason, root=None, now=None) -> dict:
    """A pending value confirmed by the user: a new version (same value, state confirmed) that becomes current."""
    body = load(device, version, root)
    if body.get('state') == 'confirmed':
        raise ValueError(f'v{version} 已经是已确认状态')
    if not str(reason or '').strip():
        raise ValueError('确认需要写明原因')
    new = {k: v for k, v in body.items() if k not in ('version', 'createdAt', 'schema', 'sha256')}
    new.update(state='confirmed', reason=str(reason)[:300], confirmsVersion=int(version))
    return save(new, root=root, now=now)


def _check_bindings(value):
    if not isinstance(value, dict) or value.get('schema') != BINDINGS_SCHEMA or not isinstance(value.get('recordings'), dict):
        raise ValueError('SDK 手形延迟绑定表格式无效')
    for rec, row in value['recordings'].items():
        _recording(rec)
        _device(row.get('device'))
        if not isinstance(row.get('version'), int) or row.get('source') not in BIND_SOURCES:
            raise ValueError(f'SDK 手形延迟绑定 {rec} 无效')
    return value


def bindings(root=None) -> dict:
    path = store(root) / 'bindings.json'
    try:
        return _check_bindings(_read(path)) if path.is_file() else dict(schema=BINDINGS_SCHEMA, recordings={})
    except (OSError, ValueError) as error:
        BINDINGS_WARNINGS.append(f'bindings.json 无法读取，使用 .last-good：{error}')
        good = store(root) / '.last-good' / 'bindings.json'
        return _check_bindings(_read(good)) if good.is_file() else dict(schema=BINDINGS_SCHEMA, recordings={})


def bindings_path(root=None) -> Path:
    return store(root) / 'bindings.json'


def bind(recording_id, device, version, *, source, reason='', root=None, now=None) -> dict:
    rec = _recording(recording_id)
    if source not in BIND_SOURCES:
        raise ValueError('绑定来源无效')
    body = load(device, version, root)
    value = bindings(root)
    row = dict(device=device, version=int(version), sha256=body['sha256'], source=source, reason=str(reason)[:200],
               boundAt=_now(now))
    value['recordings'][rec] = row
    _check_bindings(value)
    _write(store(root) / 'bindings.json', value)
    _write(store(root) / '.last-good' / 'bindings.json', value)
    return row


def capture_binding(recording_id, device=DEVICE, *, root=None) -> dict | None:
    """Capture start: bind the current (latest) profile; None when there is none (the station value then applies)."""
    body = latest(device, root)
    if body is None:
        return None
    return bind(recording_id, device, body['version'], source='capture_start', reason='录制开始时绑定当前 SDK 手形延迟',
                root=root)


def resolve(recording_id, root=None) -> dict | None:
    """{body, binding} of the profile bound to a recording, or None (unbound: station value)."""
    try:
        rec = _recording(recording_id)
    except ValueError:
        return None
    row = bindings(root)['recordings'].get(rec)
    if not row:
        return None
    body = load(row['device'], row['version'], root)
    if body['sha256'] != row['sha256']:
        raise ValueError(f'{rec} 绑定的 SDK 手形延迟 sha256 已变化')
    return dict(body=body, binding=row)


# ---- measurement: SDK thumb-index distance vs glove EMF thumb-index distance (same receipt clock as pressure) -------
# The 2026-11-30 method (tmp/glove-clock-check/scripts/sdklag2.py) that gave the station -44 ms: 10 s windows, the
# speed of both distances cross-correlated over lags -100..200 ms, a window counts when the peak r > 0.6 and the EMF
# moves (> 100 mm/s peak); the median lag over windows is the SDK filter lag (offsetMs = -lag).
MIN_WINDOWS = 4
MAX_MAD_SIGMA_MS = 25.0


def measure(session) -> dict:
    """{state: measured | insufficient, offsetMs, sigmaMs, windows, medianLagMs, madSigmaMs, semMs, lagsMs, reason?}."""
    import json
    import numpy as np
    from ego_capture.glove_clock import bridge_mono_ns, wall_to_mono
    session = Path(session)
    meta = json.loads((session / 'metadata.json').read_text(encoding='utf-8'))
    start = int(meta['start_mono_ns'])
    mapping = wall_to_mono(session)
    if mapping is None:
        return dict(state='insufficient', reason='缺少 glove-reads.csv（无法把 SDK 时间换到主机时钟）')
    cells = session / 'derived/glove_cells.npz'
    skeleton = session / 'openxr_skeleton.jsonl'
    if not skeleton.is_file():
        return dict(state='insufficient', reason='缺少 openxr_skeleton.jsonl（录制时 SDK 手形没有输出）')
    if cells.is_file():
        z = np.load(cells)
        te, emf, ok = z['time_s'], z['emf'], z['emf_valid']
    else:                       # a fresh calibration recording (no QC yet): decode glove.bin here, nothing is written
        from ego_capture.glove_cells import decode, emf_arrays
        got = decode(session, with_emf=True)
        te = np.asarray(got[0], float)
        emf, _q, ok = emf_arrays(got[3])[:3]
    valid = ok.all(1)
    te, emf = te[valid], emf[valid]
    keep = np.r_[np.flatnonzero(np.diff(te) > 0), len(te) - 1] if len(te) else np.array([], int)
    te, emf = te[keep], emf[keep]
    ts, dist = [], []
    with skeleton.open(encoding='utf-8') as stream:
        for line in stream:
            r = json.loads(line)
            if r.get('bridge_timestamp_sec') is None or 'positions_local' not in r:
                continue
            names = r['names']
            p = r['positions_local']
            a, b = np.asarray(p[names.index('thumb_tip')]), np.asarray(p[names.index('index_tip')])
            ts.append((bridge_mono_ns(r['bridge_timestamp_sec'], mapping) - start) / 1e9)
            dist.append(float(np.linalg.norm(a - b)) * 1000)
    if len(te) < 100 or len(ts) < 100:
        return dict(state='insufficient', reason='EMF 或 SDK 手形样本太少')
    order = np.argsort(ts)
    ts, dist = np.asarray(ts)[order], np.asarray(dist)[order]
    e = np.linalg.norm(emf[:, 0] - emf[:, 1], axis=1)
    lags = np.arange(-0.1, 0.2, 0.002)
    found = []
    win = 10.0
    for a0 in np.arange(max(te[0], ts[0]) + 1, min(te[-1], ts[-1]) - win, win):
        g = np.arange(a0, a0 + win, 0.005)
        A = np.gradient(np.interp(g, te, e))
        if np.abs(A).max() < 0.5 * 0.005 * 100 or A.std() == 0:
            continue
        A = (A - A.mean()) / A.std()
        cs = []
        for L in lags:
            B = np.gradient(np.interp(g + L, ts, dist))
            cs.append(np.mean(A * (B - B.mean()) / (B.std() + 1e-12)))
        cs = np.asarray(cs)
        i = int(np.argmax(cs))
        if cs[i] > 0.6 and 0 < i < len(lags) - 1:
            y0, y1, y2 = cs[i - 1:i + 2]
            found.append(lags[i] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * (lags[1] - lags[0]))
    lag = np.asarray(found) * 1000
    out = dict(windows=int(len(lag)), lagsMs=[round(float(x), 1) for x in lag], recording=session.name,
               method='sdk thumb-index distance vs glove EMF thumb-index distance, 10 s windows xcorr (sdklag2)')
    if len(lag) < MIN_WINDOWS:
        return dict(out, state='insufficient', reason=f'有效窗口 {len(lag)} 个，至少需要 {MIN_WINDOWS} 个：录制时反复捏合拇指和食指')
    median = float(np.median(lag))
    mad = float(1.4826 * np.median(np.abs(lag - median)))
    out.update(medianLagMs=round(median, 1), madSigmaMs=round(mad, 1), semMs=round(float(np.std(lag) / np.sqrt(len(lag))), 1),
               offsetMs=round(-median, 1), sigmaMs=round(mad, 1))
    if mad > MAX_MAD_SIGMA_MS:
        return dict(out, state='insufficient', reason=f'窗口之间离散太大（MAD-σ {mad:.1f} ms > {MAX_MAD_SIGMA_MS} ms）')
    return dict(out, state='measured')
