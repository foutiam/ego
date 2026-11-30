"""iPad tap sync (视触对时, 2026-12-01): glove pressure onsets paired with finger taps timed on the iPad QR page.

Both sides are on the capture computer's monotonic clock: a tap is performance.now() + the page's /qr-clock offset
(qr_display.record_taps -> <recording>/tap-sync.jsonl), a glove frame is its host receipt time (glove-reads.csv via
transparent_capture.glove_stream.pressure_series). The camera is on the same clock through the QR timecode, so
offset = glove onset - tap is the glove -> video correction (glove receipt lag + pressure build-up - iPad touch latency).

fit() pairs taps with onsets by the offset that explains the most taps (search +-SEARCH_MS), then refines it as the
median of the matched residuals, rejects outliers (> OUTLIER_MS from the median) and reports per-tap residuals and RMS.
Offset only (rate 1): both streams are received by the same host clock.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

TAP_FILE = 'tap-sync.jsonl'
SEARCH_MS = 400.0          # offsets considered (glove onset - tap)
MATCH_MS = 60.0            # a tap matches an onset within this of the offset
OUTLIER_MS = 40.0          # matched taps farther than this from the median offset are rejected
QUIET_S = 0.15             # an onset needs this much quiet glove signal before it
ONSET_COUNTS = 8           # summed positive delta (raw counts above each cell's baseline) that starts a contact
MIN_TAPS = 4               # a fit needs at least this many accepted taps
MAX_RMS_MS = 20.0          # ... and a residual RMS below this to be 'confirmed'
IPAD_TOUCH_LATENCY_MS = 0.0   # iPad touch -> event latency; not measured yet, recorded as uncorrected


def read_taps(session, start_mono_ns):
    """Tap times (s, on the recording clock: host mono - start) from <session>/tap-sync.jsonl, in order."""
    path = Path(session) / TAP_FILE
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding='utf-8').splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row.get('hostMonoMs'), (int, float)):
            out.append(dict(t=(row['hostMonoMs'] * 1e6 - start_mono_ns) / 1e9, rttMs=row.get('rttMs')))
    return sorted(out, key=lambda r: r['t'])


def glove_onsets(times_s, grids, *, baseline_frames=50, counts=ONSET_COUNTS, quiet_s=QUIET_S):
    """Contact starts (s) in a glove pressure series: the summed positive delta above each cell's baseline (minimum of
    the first frames) crossing `counts` after at least quiet_s below it. Returns [(time_s, peak_counts)]."""
    t = np.asarray(times_s, float)
    g = np.asarray(grids, np.int32).reshape(len(t), -1)
    if len(t) == 0:
        return []
    base = g[:min(baseline_frames, len(g))].min(axis=0)
    total = np.clip(g - base, 0, None).sum(axis=1)
    above = total >= counts
    out = []
    for i in range(len(t)):
        if not above[i]:
            continue
        if i and above[i - 1]:
            continue
        quiet_since = _quiet_since(t, above, i)
        if quiet_since is not None and t[i] - quiet_since >= quiet_s:
            j = i
            while j + 1 < len(t) and above[j + 1] and t[j + 1] - t[i] < 0.3:
                j += 1
            out.append((float(t[i]), int(total[i:j + 1].max())))
    return out


def _quiet_since(t, above, i):
    """Start time of the below-threshold run that ends right before frame i (None when there is none)."""
    k = i - 1
    if k < 0 or above[k]:
        return None
    while k > 0 and not above[k - 1]:
        k -= 1
    return t[k]


def session_onsets(session):
    """Glove contact onsets (s on the recording clock) of a recorded session (both hands' streams when present)."""
    from transparent_capture.glove_stream import pressure_series
    session = Path(session)
    meta = json.loads((session / 'metadata.json').read_text(encoding='utf-8-sig'))
    start = int(meta['start_mono_ns'])
    out = []
    for name in ('glove.bin', 'glove_right.bin'):
        if not (session / name).is_file():
            continue
        series = pressure_series(session, bin_name=name)
        keep = [i for i, v in enumerate(series.host_mono_ns) if v is not None]
        if not keep:
            continue
        times = [(series.host_mono_ns[i] - start) / 1e9 for i in keep]
        out += [dict(t=t, peak=p, stream=name) for t, p in glove_onsets(times, np.asarray(series.grids)[keep])]
    return sorted(out, key=lambda r: r['t'])


def fit(taps, onsets, *, search_ms=SEARCH_MS, match_ms=MATCH_MS, outlier_ms=OUTLIER_MS,
        min_taps=MIN_TAPS, max_rms_ms=MAX_RMS_MS, ipad_latency_ms=IPAD_TOUCH_LATENCY_MS):
    """{state: confirmed|pending|none, gloveLagMs (glove onset - tap), offsetMs (= -gloveLagMs: video time = glove time
    + offsetMs, the time-model convention), rmsMs, taps: [{t, onsetT, residualMs, accepted}], accepted, total, ...}."""
    tt = np.asarray([r['t'] for r in taps], float)
    oo = np.asarray([r['t'] for r in onsets], float)
    base = dict(total=int(len(tt)), onsets=int(len(oo)), ipadTouchLatencyMs=ipad_latency_ms,
                ipadTouchLatency='uncorrected' if ipad_latency_ms == 0 else 'subtracted',
                rule=dict(searchMs=search_ms, matchMs=match_ms, outlierMs=outlier_ms, minTaps=min_taps, maxRmsMs=max_rms_ms))
    if len(tt) == 0:
        return dict(base, state='none', reason='no taps', taps=[])
    if len(oo) == 0:
        return dict(base, state='pending', reason='no glove onsets', taps=[dict(t=float(x), onsetT=None, residualMs=None, accepted=False) for x in tt])
    cands = [(o - t) * 1000 for t in tt for o in oo if abs((o - t) * 1000) <= search_ms]
    if not cands:
        return dict(base, state='pending', reason=f'no glove onset within {search_ms:.0f} ms of any tap',
                    taps=[dict(t=float(x), onsetT=None, residualMs=None, accepted=False) for x in tt])

    def matches(d):
        rows = []
        for t in tt:
            k = int(np.argmin(np.abs(oo - (t + d / 1000))))
            r = (oo[k] - t) * 1000 - d
            rows.append((t, oo[k], r) if abs(r) <= match_ms else (t, None, None))
        return rows

    best = max(cands, key=lambda d: (sum(r[1] is not None for r in matches(d)),
                                     -np.sum([abs(r[2]) for r in matches(d) if r[1] is not None])))
    rows = matches(best)
    deltas = np.asarray([(o - t) * 1000 for t, o, _ in rows if o is not None], float)
    offset = float(np.median(deltas))
    out_rows = []
    for t, o, _ in rows:
        if o is None:
            out_rows.append(dict(t=float(t), onsetT=None, residualMs=None, accepted=False))
            continue
        res = (o - t) * 1000 - offset
        out_rows.append(dict(t=float(t), onsetT=float(o), residualMs=round(float(res), 2), accepted=abs(res) <= outlier_ms))
    ok = [r for r in out_rows if r['accepted']]
    if ok:
        offset = float(np.mean([(r['onsetT'] - r['t']) * 1000 for r in ok]))
        for r in out_rows:
            if r['onsetT'] is not None:
                r['residualMs'] = round((r['onsetT'] - r['t']) * 1000 - offset, 2)
                r['accepted'] = abs(r['residualMs']) <= outlier_ms
        ok = [r for r in out_rows if r['accepted']]
    rms = float(np.sqrt(np.mean([r['residualMs'] ** 2 for r in ok]))) if ok else None
    confirmed = len(ok) >= min_taps and rms is not None and rms < max_rms_ms
    return dict(base, state='confirmed' if confirmed else 'pending',
                reason=None if confirmed else f'{len(ok)} taps matched (need {min_taps}), RMS {rms if rms is None else round(rms, 1)} ms (need < {max_rms_ms:.0f})',
                # gloveLagMs: glove onset - tap (how late the glove receipt is); offsetMs: the glove -> video mapping offset
                # in the time-model convention (video time = glove time + offsetMs) = -gloveLagMs
                gloveLagMs=round(offset + ipad_latency_ms, 2) if ok else None,
                offsetMs=round(-(offset + ipad_latency_ms), 2) if ok else None,
                rmsMs=round(rms, 2) if rms is not None else None,
                accepted=len(ok), taps=out_rows)


def session_fit(session):
    """fit() for a recorded session with its own tap-sync.jsonl (calibration capture or a recording's start/end taps)."""
    session = Path(session)
    meta = json.loads((session / 'metadata.json').read_text(encoding='utf-8-sig'))
    taps = read_taps(session, int(meta['start_mono_ns']))
    if not taps:
        return dict(state='none', reason='no taps in this recording', taps=[], total=0)
    return fit(taps, session_onsets(session))
