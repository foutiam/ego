"""Evaluate calibration clicks on the host clock using recorded pressure and hand shape."""
import json
from pathlib import Path

import numpy as np

from ego_capture import glove_cells, glove_clock

METHOD = 'tap-pressure-and-relative-finger-motion-v1'
TAPS_FILE = 'tap-sync.jsonl'
SETTLE_S = .58
PRESSURE_LIMIT_MS = 20.0
SDK_LIMIT_MS = 25.0
TIPS = ('thumb_tip', 'index_tip', 'middle_tip', 'ring_tip', 'little_tip')
PAIR_A, PAIR_B = np.triu_indices(len(TIPS), 1)


def clicks(session, origin, *, target_only=False):
    path = Path(session) / TAPS_FILE
    if not path.is_file():
        return []
    events, seen = [], set()
    with path.open(encoding='utf-8') as file:
        for line in file:
            try:
                row = json.loads(line)
                t = (float(row['hostMonoMs']) * 1e6 - origin) / 1e9
                rtt = float(row.get('rttMs') or 0)
            except (KeyError, ValueError, TypeError):
                continue
            if (not np.isfinite(t) or t < 0 or not 0 <= rtt <= 120
                    or (target_only and row.get('mode') != 'tap')):
                continue
            page = row.get('pageId')
            key = (page, row.get('seq')) if isinstance(page, str) else None
            if key is not None:
                if key in seen:
                    continue
                seen.add(key)
            events.append(dict(t=t, rttMs=rtt, phase=row.get('phase')))
    return sorted(events, key=lambda row: row['t'])


def _unique(t, *series):
    t = np.asarray(t, float)
    order = np.argsort(t, kind='stable')
    ordered = t[order]
    keep = order[np.r_[np.diff(ordered) > 0, True]] if len(ordered) else order
    return (t[keep], *(np.asarray(values)[keep] for values in series))


def _pressure_event(t, cells, anchor, previous, following):
    left = max(anchor - .40, (previous + anchor) / 2)
    right = min(anchor + .38, (following + anchor) / 2)
    quiet = (t >= left - .28) & (t < left)
    if np.count_nonzero(quiet) < 4:
        return None, []
    begin, end = np.searchsorted(t, (left, right))
    if end - begin < 4:
        return None, []
    quiet_cells = cells[quiet]
    baseline = np.median(quiet_cells, axis=0)
    noise = np.percentile(np.maximum(0, quiet_cells - baseline), 90, axis=0)

    def score(x):
        excess = np.maximum(0, x - baseline - noise)
        return np.partition(excess, -3, axis=1)[:, -3:].sum(axis=1)

    stamps = t[begin:end]
    pressure = score(cells[begin:end])
    threshold = max(8., float(np.percentile(score(quiet_cells), 95)) + 6.)
    edges = np.flatnonzero(np.diff(np.r_[False, pressure >= threshold, False]))
    pulses = [(float(pressure[a:b].max()), float(stamps[a])) for a, b in edges.reshape(-1, 2)
              if a > 0 and stamps[b-1] - stamps[a] >= .011]
    return (max(pulses) if pulses else None), _points(stamps, pressure)


def _points(t, x):
    return [[round(float(a), 5), round(float(b), 2)] for a, b in zip(t, x) if np.isfinite(b)]


def _sdk_track(session, origin, side, mapping, limit):
    path = session / 'openxr_skeleton.jsonl'
    if mapping is None or not path.is_file():
        return np.array([]), np.empty((0, len(PAIR_A)))
    t, x = [], []
    with path.open('rb') as file:
        for line in file.read(-1 if limit is None else limit).splitlines():
            try:
                row = json.loads(line)
                if (row.get('hand_side') != side or row.get('coordinate_frame') != 'wrist_local'
                        or row.get('position_unit') != 'm' or row.get('bridge_timestamp_sec') is None):
                    continue
                points = np.asarray(row['positions_local'], float)[[row['names'].index(name) for name in TIPS]]
                stamp = (glove_clock.bridge_mono_ns(row['bridge_timestamp_sec'], mapping) - origin) / 1e9
                if points.shape == (len(TIPS), 3) and np.isfinite(points).all():
                    t.append(stamp)
                    x.append(np.linalg.norm(points[PAIR_A] - points[PAIR_B], axis=1) * 1000.)
            except (ValueError, TypeError, KeyError, IndexError, OverflowError):
                continue
    return _unique(t, np.asarray(x).reshape(-1, len(PAIR_A)))


def _shape_event(t, emf, ts, sdk, center):
    # Relative fingertip distances let any single finger supply motion despite the two models' axes.
    lags = np.arange(-.100, .201, .004)
    grid = np.arange(center - .21, center + .27, .006)
    query = grid[None, :] + lags[:, None]
    peaks, fallback = [], []
    t_sel, s_sel = np.abs(t - center) <= .48, np.abs(ts - center) <= .53
    for k in range(emf.shape[1]):
        u, v = np.isfinite(emf[:, k]), np.isfinite(sdk[:, k])
        if np.count_nonzero(u & t_sel) >= 2 and np.count_nonzero(v & s_sel) >= 2:
            fallback.append((float(np.ptp(emf[u & t_sel, k])), k))
        tt, st = t[u], ts[v]
        if (len(tt) < 8 or len(st) < 8 or tt[0] > grid[0] or tt[-1] < grid[-1]
                or st[0] > query.min() or st[-1] < query.max()):
            continue
        i = np.searchsorted(tt, (grid[0], grid[-1]))
        j = np.searchsorted(st, (query.min(), query.max()))
        if (np.diff(tt[max(i[0]-1, 0):i[1]+1]).max(initial=0.) > .09
                or np.diff(st[max(j[0]-1, 0):j[1]+1]).max(initial=0.) > .13):
            continue
        a = np.interp(grid, tt, emf[u, k])
        if np.ptp(a) < 2.5:
            continue
        b = np.interp(query.ravel(), st, sdk[v, k]).reshape(query.shape)
        x, y = np.diff(a), np.diff(b, axis=1)
        x -= x.mean()
        y -= y.mean(axis=1, keepdims=True)
        norm = np.linalg.norm(y, axis=1) * np.linalg.norm(x)
        corr = np.divide(y @ x, norm, out=np.full(len(lags), -1.), where=norm > 1e-8)
        i = int(corr.argmax())
        if not 0 < i < len(lags)-1 or corr[i] < .64:
            continue
        alternate = corr[np.abs(lags - lags[i]) >= .045].max(initial=-1.)
        if corr[i] - alternate < .075:
            continue
        curvature = corr[i-1] - 2*corr[i] + corr[i+1]
        fraction = .5*(corr[i-1]-corr[i+1])/curvature if curvature < -1e-8 else 0.
        lag_ms = float((lags[i] + fraction * .004) * 1000.)
        peaks.append((float(corr[i]), float(np.ptp(a)), k, lag_ms))
    if peaks:
        # Use the most correlated pair as the display trace. Only agreeing pairs refine the lag.
        correlation, _, pair, estimate = max(peaks)
        corroborating = [delta for corr, _, _, delta in peaks if corr >= correlation - .12 and abs(delta - estimate) <= 24.]
        result = (float(np.median(corroborating)), correlation)
    elif fallback:
        _, pair = max(fallback)
        result = None
    else:
        return None, [[], []]
    return result, [_points(t[t_sel], emf[t_sel, pair]), _points(ts[s_sel], sdk[s_sel, pair])]


def _estimate(rows, values, floor, limit):
    valid = [(i, v) for i, v in enumerate(values) if v is not None]
    missing = dict(offsetMs=None, uncertaintyMs=None, accepted=0, ready=False)
    if not valid:
        return missing
    median = float(np.median([v for _, v in valid]))
    used = [(i, v) for i, v in valid if abs(v - median) <= 2*limit]
    if not used:
        return missing
    middle = float(np.mean([v for _, v in used]))
    # One sample cannot estimate repeatability. Otherwise use observed scatter plus the clock/sampling floor.
    sigma = float(np.hypot(np.std([v for _, v in used], ddof=1), floor)) if len(used) > 1 else None
    for i, value in used:
        rows[i]['offsetMs'] = round(value, 2)
        rows[i]['residualMs'] = round(value - middle, 2)
    return dict(offsetMs=round(middle, 2), uncertaintyMs=round(sigma, 2) if sigma is not None else None,
                accepted=len(used), ready=sigma is not None and sigma <= limit)


def _half_period_ms(times):
    return float(np.median(np.diff(times)) * 500.) if len(times) > 1 else 0.


def _side(session, side, events, meta, limits):
    stream = 'glove_right' if side == 'right' else 'glove'
    end = limits.get(stream) if limits is not None else None
    t, cells, _, raw_emf = glove_cells.decode(session, with_emf=True, side=side, index_bytes=end)
    positions, _, valid, *_ = glove_cells.emf_arrays(raw_emf)
    emf = np.linalg.norm(positions[:, PAIR_A] - positions[:, PAIR_B], axis=2)
    emf[~(valid[:, PAIR_A] & valid[:, PAIR_B])] = np.nan
    t, cells, emf = _unique(t, cells.reshape(-1, 460), emf)
    mapping = glove_clock.wall_to_mono(session, stream=stream, index_bytes=end) if len(t) > 1 else None
    ts, sdk = _sdk_track(session, int(meta['start_mono_ns']), side, mapping,
                         limits.get('skeleton') if limits is not None else None)
    pressure_rows, sdk_rows, touch_offsets, sdk_offsets = [], [], [], []
    anchors = [event['t'] for event in events]
    for i, anchor in enumerate(anchors):
        previous = anchors[i-1] if i else -np.inf
        following = anchors[i+1] if i+1 < len(anchors) else np.inf
        pulse, plot = _pressure_event(t, cells, anchor, previous, following)
        onset = pulse[1] if pulse else None
        shape, curves = _shape_event(t, emf, ts, sdk, onset if onset is not None else anchor)
        pressure_rows.append(dict(t=round(anchor, 5), onsetT=onset, series=[plot]))
        sdk_rows.append(dict(t=round(anchor, 5), correlation=round(shape[1], 2) if shape else None, series=curves))
        touch_offsets.append((anchor-onset)*1000 if pulse else None)
        sdk_offsets.append(-shape[0] if shape else None)
    network = float(np.median([row['rttMs'] for row in events])) / 2 if events else 0.
    touch = _estimate(pressure_rows, touch_offsets, np.hypot(_half_period_ms(t), network), PRESSURE_LIMIT_MS)
    shape = _estimate(sdk_rows, sdk_offsets, np.hypot(_half_period_ms(t), _half_period_ms(ts)), SDK_LIMIT_MS)
    return dict(side=side, pressureToVideo=dict(touch, rows=pressure_rows, samples=len(t)),
                sdkToPressure=dict(shape, rows=sdk_rows, samples=len(ts)))


def evaluate(session, *, limits=None, target_only=False, cutoff=None, events=None, side=None):
    session = Path(session)
    meta = json.loads((session / 'metadata.json').read_text(encoding='utf-8-sig'))
    if events is None:
        events = clicks(session, int(meta['start_mono_ns']), target_only=target_only)
    mature = [event for event in events if cutoff is None or event['t'] <= cutoff]
    results = []
    if mature:
        for hand in meta.get('glove_sides') or ['left']:
            stream = 'glove_right' if hand == 'right' else 'glove'
            if (hand in ('left', 'right') and (side is None or side == hand)
                    and (limits is None or stream in limits)
                    and all((session / f'{stream}{suffix}').is_file() for suffix in ('.bin', '-reads.csv'))):
                results.append(_side(session, hand, mature, meta, limits))
    if results:
        def rank(row):
            touch, sdk = (row[key] for key in ('pressureToVideo', 'sdkToPressure'))
            return (int(touch['ready']) + int(sdk['ready']), touch['accepted'] + sdk['accepted'])
        best = max(results, key=rank)
    else:
        empty = dict(offsetMs=None, uncertaintyMs=None, accepted=0, ready=False, samples=0, rows=[])
        best = dict(side=None, pressureToVideo=empty, sdkToPressure=empty)
    touch, sdk = best['pressureToVideo'], best['sdkToPressure']
    return dict(best, ready=touch['ready'] and sdk['ready'], total=len(events), evaluated=len(mature), recordingId=session.name)
