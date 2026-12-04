"""03 reader of the unified 01 glove ports (touch v2 / handSamples v2, scripts/workflow_delivery.glove_frames_ports).

03 never opens glove.bin. Everything tactile or EMF comes from the segment's 01 delivery:
  * touch.cells          every glove receipt's full 23 x 20 cell grid (glove_cells.npz 'cells', 'valid', 'time_s');
  * touch.cells30        01's 30 Hz pick of those cells on the delivery grid (cross-check only);
  * touch.legacyChannels the 54 probe channels of glove_signals.npz (byte_offsets / raw_values), same receipts;
  * handSamples.emf      the same receipts' EMF (glove_cells.npz 'emf' mm (n, 5, 3), 'emf_valid', 'emf_hand_side').
Each entry is sha256-checked against its file. Field keys ('touch.cells', ...) are what 03 records in consumes and
inputPortsSha256; workflow_freshness.port_hash resolves them through fieldSha256.
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import hashlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MAX_AGE_S = .1


class MissingField(ValueError):
    pass


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def field(manifest, key):
    """The delivery entry of a field key ('touch.cells', 'touch.cells30', 'touch.legacyChannels', 'handSamples.emf');
    a v1 touch port is its own legacyChannels."""
    port, name = key.split('.', 1)
    block = (manifest.get('ports') or {}).get(port) or {}
    entry = block.get(name)
    if block.get('status') != 'ready':
        # Raw per-glove EMF has its own 01 fingerprint, independently of the unavailable wrist pose.
        from workflow_delivery_contract import field_sha256
        if (block.get('status') != 'missing' or key not in ('handSamples.emf', 'handSamplesRight.emf')
                or not isinstance(entry, dict) or not entry.get('contentSha256')
                or (block.get('fieldSha256') or {}).get(name) != field_sha256(entry)):
            raise MissingField(f'01 交付的 {port} 端口未就绪')
    if entry is None and port == 'touch' and name == 'legacyChannels' and block.get('path'):
        entry = block                                  # v1 touch port = its legacy channels
    if not entry:
        raise MissingField(f'01 交付没有 {key}' + (f"（{block.get('cellsMissing') or block.get('cells30Missing')}）"
                                                   if block.get('cellsMissing') or block.get('cells30Missing') else ''))
    return entry


def has(manifest, key):
    try:
        field(manifest, key)
        return True
    except MissingField:
        return False


def _checked(entry, key):
    path = _data_root.join(ROOT, entry['path'])
    if not path.is_file() or _sha(path) != entry.get('sha256'):
        raise ValueError(f'{key} 的文件与 01 交付指纹不一致：{entry.get("path")}')
    if entry.get('clock') not in (None, 'recording_raw_time_s'):
        raise ValueError(f'{key} 的时钟不是录制时钟：{entry.get("clock")}')
    return path


def cells(manifest, start, end):
    """touch.cells in [start, end]: (time_s (n,), cells (n, 460) uint8 = packet bytes 6..465, valid (n,) bool, entry)."""
    entry = field(manifest, 'touch.cells'); path = _checked(entry, 'touch.cells')
    with np.load(path, allow_pickle=False) as z:
        t = np.asarray(z[entry.get('timeField', 'time_s')], float)
        lo, hi = np.searchsorted(t, start, 'left'), np.searchsorted(t, end, 'right')
        c = np.asarray(z[entry.get('field', 'cells')][lo:hi], np.uint8).reshape(-1, 460)
        vf = entry.get('validField')
        v = np.asarray(z[vf][lo:hi], bool) if vf and vf in z.files else np.ones(hi - lo, bool)
    return t[lo:hi], c, v, entry


def cells30(manifest):
    """touch.cells30: (cells30 (frames, 460) int16, valid30 (frames,) bool, entry) or None when 01 has none."""
    try:
        entry = field(manifest, 'touch.cells30')
    except MissingField:
        return None
    path = _checked(entry, 'touch.cells30')
    with np.load(path, allow_pickle=False) as z:
        return (np.asarray(z[entry.get('field', 'cells30')], np.int16).reshape(-1, 460),
                np.asarray(z[entry.get('validField', 'valid30')], bool), entry)


def legacy_channels(manifest, start, end):
    """touch.legacyChannels in [start, end]: (time_s, raw_values (n, C) uint8, byte_offsets (C,), entry)."""
    entry = field(manifest, 'touch.legacyChannels'); path = _checked(entry, 'touch.legacyChannels')
    with np.load(path, allow_pickle=False) as z:
        t = np.asarray(z['time_s'], float)
        lo, hi = np.searchsorted(t, start, 'left'), np.searchsorted(t, end, 'right')
        return t[lo:hi], np.asarray(z['raw_values'][lo:hi], np.uint8), [int(o) for o in z['byte_offsets']], entry


def emf(manifest, start, end):
    """handSamples.emf in [start, end]: (time_s, positions m (n, 5, 3) with NaN for invalid sensors, hand_side (n,) or
    None, entry)."""
    entry = field(manifest, 'handSamples.emf'); path = _checked(entry, 'handSamples.emf')
    with np.load(path, allow_pickle=False) as z:
        t = np.asarray(z[entry.get('timeField', 'time_s')], float)
        lo, hi = np.searchsorted(t, start, 'left'), np.searchsorted(t, end, 'right')
        p = np.asarray(z[entry.get('field', 'emf')][lo:hi], float).reshape(-1, 5, 3)
        scale = .001 if entry.get('unit', 'mm') == 'mm' else 1.
        vf = entry.get('validField')
        if vf and vf in z.files:
            v = np.asarray(z[vf][lo:hi], bool)
            v = v.reshape(len(p), -1) if v.ndim > 1 else np.repeat(v[:, None], 5, axis=1)
        else:
            v = np.isfinite(p).all(axis=2)
        side_f = entry.get('handSideField')
        side = np.asarray(z[side_f][lo:hi]) if side_f and side_f in z.files else None
    p = np.where(v[..., None], p * scale, np.nan)
    return t[lo:hi], p, side, entry


def emf_records(manifest, start, end):
    """handSamples.emf receipts in [start, end] as stored by 01 (raw mm even for invalid sensors):
    dict(time_s, emf_mm (n, 5, 3), quaternion_wxyz (n, 5, 4) or None, valid (n, 5), hand_side (n,) or None,
    stream_sequence / frame_sequence (n,) or None), entry."""
    entry = field(manifest, 'handSamples.emf'); path = _checked(entry, 'handSamples.emf')
    seq = list(entry.get('sequenceFields') or [])
    with np.load(path, allow_pickle=False) as z:
        t = np.asarray(z[entry.get('timeField', 'time_s')], float)
        lo, hi = np.searchsorted(t, start, 'left'), np.searchsorted(t, end, 'right')
        get = lambda name: np.asarray(z[name][lo:hi]) if name and name in z.files else None
        p = np.asarray(z[entry.get('field', 'emf')][lo:hi], float).reshape(-1, 5, 3)
        v = get(entry.get('validField'))
        v = np.isfinite(p).all(axis=2) if v is None else (v.astype(bool).reshape(len(p), -1) if v.ndim > 1 else np.repeat(v.astype(bool)[:, None], 5, 1))
        out = dict(time_s=t[lo:hi], emf_mm=p * (1000. if entry.get('unit', 'mm') == 'm' else 1.), valid=v,
                   quaternion_wxyz=get(entry.get('quaternionField')), hand_side=get(entry.get('handSideField')),
                   stream_sequence=get(next((f for f in seq if 'stream' in f), None)),
                   frame_sequence=get(next((f for f in seq if 'frame' in f), None)))
    return out, entry


def glove_clock(manifest, fallback=None, window=None):
    """The glove clock 03 uses, the same for touch.cells, touch.legacyChannels and handSamples.emf:
    01's delivered touch.clockAlignment when present (applied / post_hoc: map_touch_time; station_default: a constant
    offset; else none), otherwise `fallback` (the interval's tactileClock, the old behaviour; None = host receipt time).
    Returns dict(timing, mode 'map' | 'offset' | 'identity', offsetS, entry (the delivered field or None), status)."""
    delivered = ((manifest.get('ports') or {}).get('touch') or {}).get('clockAlignment')
    if delivered:
        status = delivered.get('status')
        if status in ('applied', 'post_hoc'):
            timing = dict(delivered, status='applied')
            if window is not None:
                timing.setdefault('taskRangeS', [window[0] - 5., window[1] + 5.])
            return dict(timing=timing, mode='map', offsetS=0., entry=delivered, status=status)
        if status == 'station_default':
            off = float(delivered.get('offsetMs') or 0.) / 1000
            return dict(timing=dict(delivered, status='station_default'), mode='offset', offsetS=off, entry=delivered,
                        status=status)
        return dict(timing=dict(delivered, status='not_requested'), mode='identity', offsetS=0., entry=delivered,
                    status=status or 'not_requested')
    timing = fallback or {}
    applied = timing.get('status') == 'applied'
    return dict(timing=timing, mode='map' if applied else 'identity', offsetS=0., entry=None,
                status=timing.get('status', 'not_requested'))


def clock_shift(manifest):
    """sha256 of the delivered touch.clockAlignment when it moves glove times (a mapping or a non-zero offset), else
    None. A 03 result computed without it is then stale (recorded as the 'gloveClock' input), not rebindable."""
    clock = glove_clock(manifest)
    if clock['entry'] is None or (clock['mode'] == 'offset' and clock['offsetS'] == 0.) or clock['mode'] == 'identity':
        return None
    return clock['entry'].get('sha256') or 'unhashed'


def align_times(t, clock):
    """Glove receipt times (recording raw clock) on the recording's visual clock under `clock` (glove_clock)."""
    t = np.asarray(t, float)
    if clock['mode'] == 'map':
        import sys
        if str(ROOT / 'code') not in sys.path:
            sys.path.insert(0, str(ROOT / 'code'))
        from ego_hand.clock import map_touch_time
        return np.asarray(map_touch_time(t, clock['timing']), float)
    return t + clock['offsetS']


def raw_window(start, end, clock, margin=0.):
    """Raw receipt-time window that covers [start, end] on the aligned clock (plus margin)."""
    if clock['mode'] == 'map' and clock['timing'].get('taskRangeS'):
        lo, hi = clock['timing']['taskRangeS']
        return float(lo), float(hi)
    pad = 5. if clock['mode'] == 'map' else 0.
    return start - margin - pad - clock['offsetS'], end + margin + pad - clock['offsetS']


def emf_packets(manifest, frame_times, max_age_s=MAX_AGE_S):
    """Per frame the latest handSamples.emf receipt at or before its time (at most max_age_s old), as the tuple
    03's EMF fit used from a decoded glove.bin frame: (receipt time, None (no glove.bin byte offset), decode_emf-shaped
    dict {stream_sequence, frame_sequence, valid_mask, hand_side, fingers: [{position_mm, quaternion, valid}]}, None);
    None without a receipt."""
    q = np.asarray(frame_times, float)
    if not len(q):
        return []
    clock = glove_clock(manifest, window=(q.min(), q.max()))       # same glove clock as the 03 tactile methods
    lo, hi = raw_window(q.min() - 1., q.max() + .2, clock)
    r, _ = emf_records(manifest, lo, hi)
    t = align_times(r['time_s'], clock)
    out = []
    for x in q:
        i = int(np.searchsorted(t, x, side='right')) - 1
        if i < 0 or x - t[i] > max_age_s:
            out.append(None); continue
        fingers = []
        for f in range(5):
            finger = dict(position_mm=dict(zip('xyz', (float(c) for c in r['emf_mm'][i, f]))))
            if r['quaternion_wxyz'] is not None:
                finger['quaternion'] = dict(zip('wxyz', (float(c) for c in r['quaternion_wxyz'][i, f])))
            finger['valid'] = bool(r['valid'][i, f])
            fingers.append(finger)
        mask = int(sum(1 << f for f in range(5) if r['valid'][i, f]))
        seq = lambda k: None if r[k] is None else int(r[k][i])
        out.append((float(t[i]), None, dict(stream_sequence=seq('stream_sequence'), frame_sequence=seq('frame_sequence'),
                                            valid_mask=mask, hand_side=seq('hand_side'), fingers=fingers), None))
    return out
