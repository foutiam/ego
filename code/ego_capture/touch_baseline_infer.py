"""Inferred resting touch baseline for a recording whose calibration has none (the rest step was skipped).

infer(session, segments) -> dict written to <session>/derived/touch-baseline-inferred.json
(schema ego-touch-baseline-inferred-v1, provenance 'inferred'), or a {'status': ..., 'reason': ...} without writing.

Method 'quiet_fraction_median' over the whole recording's glove cells (every valid receipt):
  1. 50 ms bins, per-cell bin median, then a 0.5 s centred rolling median per cell (spikes removed);
  2. glove activity per bin = sum over cells of the level above that cell's 5th percentile;
  3. rest grid = per-cell median over the quietest 10 % of the bins.
The 54-channel legacy baseline is the per-channel median of glove_signals.npz raw_values over the receipts of the same
quiet bins (the two files share their clock one to one).
Chosen on recording recorded validation session (which has a real rest grid), with 03 touch_fast's contact on normal-1..10:
this method differs from the real-grid contact on 164 / 2070 frames (mean |grid diff| 0.42 counts), against 251
frames (0.47) for the most stable 1 s window. Raw counts, no unit; not a pressure and not a contact decision.
"""
from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path

import numpy as np

SCHEMA = 'ego-touch-baseline-inferred-v1'
FILE = 'derived/touch-baseline-inferred.json'
METHOD = 'quiet_fraction_median'
QUIET_FRACTION = .10
BIN_S, SMOOTH_BINS = .05, 10
MIN_RECEIPTS = 100
VALIDATION = dict(recording='recorded validation session', segments='normal-1..10', frames=2070,
                  contactDiffFrames=164, meanAbsGridDiff=0.42, stableWindowContactDiffFrames=251,
                  stableWindowMeanAbsGridDiff=0.47, reference='03 hand03_touch_fast region contact with the real grid')


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def calibration_has_baseline(calibration):
    grid = (calibration.get('touch_pressure_baseline') or {}).get('grid') if isinstance(calibration, dict) else None
    return grid is not None and np.asarray(grid).shape == (23, 20)


def quiet_bins(times, cells):
    """(smoothed bin levels (B, 460), quiet bin mask (B,), receipt -> bin index (n,))."""
    from scipy.ndimage import median_filter
    b = np.floor((times - times[0]) / BIN_S).astype(int)
    order = np.argsort(b, kind='stable')
    edges = np.r_[0, np.flatnonzero(np.diff(b[order])) + 1, len(b)]
    flat = cells.reshape(len(cells), -1)
    bins = np.array([np.median(flat[order[edges[k]:edges[k + 1]]], axis=0) for k in range(len(edges) - 1)])
    receipt_bin = np.empty(len(b), int)
    for k in range(len(edges) - 1):
        receipt_bin[order[edges[k]:edges[k + 1]]] = k
    smooth = median_filter(bins, size=(SMOOTH_BINS, 1), mode='nearest')
    activity = (smooth - np.percentile(smooth, 5, axis=0)).clip(0).sum(1)
    return smooth, activity <= np.percentile(activity, 100 * QUIET_FRACTION), receipt_bin, activity


def infer(session, segments=(), *, write=True):
    session = Path(session)
    cells_path, signals_path = session / 'derived/glove_cells.npz', session / 'derived/glove_signals.npz'
    if not cells_path.is_file() or not signals_path.is_file():
        return dict(status='no_glove_frames', reason='derived/glove_cells.npz or glove_signals.npz missing')
    with np.load(cells_path, allow_pickle=False) as z:
        times, cells = np.asarray(z['time_s'], float), np.asarray(z['cells'], float)
        valid = np.asarray(z['valid'], bool) if 'valid' in z.files else np.ones(len(times), bool)
    with np.load(signals_path, allow_pickle=False) as z:
        signal_times, legacy = np.asarray(z['time_s'], float), np.asarray(z['raw_values'], float)
    if len(signal_times) != len(times) or not np.array_equal(signal_times, times):
        return dict(status='clock_mismatch', reason='glove_cells and glove_signals are not one to one')
    times, cells, legacy = times[valid], cells[valid], legacy[valid]
    if len(times) < MIN_RECEIPTS:
        return dict(status='too_few_receipts', reason=f'{len(times)} valid glove receipts (< {MIN_RECEIPTS})')
    smooth, quiet, receipt_bin, activity = quiet_bins(times, cells)
    grid = np.median(smooth[quiet], axis=0).reshape(23, 20)
    in_quiet = quiet[receipt_bin]
    task = np.zeros(len(times), bool)
    for s in segments:
        task |= (times >= float(s['start_s'])) & (times <= float(s['end_s']))
    quiet_times = times[in_quiet]
    out = dict(
        schema=SCHEMA, recordingId=session.name, source=METHOD, method=METHOD, provenance='inferred',
        createdAt=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
        reason='recording calibration has no touch_pressure_baseline (rest step not recorded)',
        window=dict(kind='quiet_bins', quietFraction=QUIET_FRACTION, binS=BIN_S, smoothS=BIN_S * SMOOTH_BINS,
                    quietBins=int(quiet.sum()), bins=int(len(quiet)), quietReceipts=int(in_quiet.sum()),
                    quietSpanS=[round(float(quiet_times.min()), 3), round(float(quiet_times.max()), 3)],
                    quietInTaskFraction=round(float((in_quiet & task).sum() / max(1, in_quiet.sum())), 3)),
        inputs=dict(gloveCellsSha256=_sha(cells_path), gloveSignalsSha256=_sha(signals_path)),
        touch_pressure_baseline=dict(
            source=METHOD, provenance='inferred', grid=grid.astype(float).tolist(), shape=[23, 20],
            max=float(grid.max()), mean=round(float(grid.mean()), 2),
            cells_at_least_2=int((grid >= 2).sum()), cells_at_least_3=int((grid >= 3).sum()),
            note='最安静 10% 时段的逐格中位数（原始计数），从录制本身推断；录制时未做触觉基线。不是压力，也不是接触判定'),
        touch_baseline=np.median(legacy[in_quiet], 0).tolist(), touch_baseline_channels=int(legacy.shape[1]),
        stats=dict(quietActivityMax=round(float(activity[quiet].max()), 2),
                   medianActivity=round(float(np.median(activity)), 2), receipts=int(len(times))),
        validation=VALIDATION)
    if write:
        path = session / FILE
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
        tmp.replace(path)
    return dict(out, status='written' if write else 'computed')
