"""03 fast tactile method `hand03_touch_fast` (owner: 03): contact from the 01 glove port and the 03 touch map only.

No hand fit, no EMF, no SDK joints and no 02 result are read, so it can run and be published on its own.

Inputs
  * 01 delivery touch port (ports.touch: derived/glove_signals.npz, sha256-checked): raw glove bytes of the
    instrumented channels (byte_offsets) on the recording clock.
  * 03 touch map: the operator map viewer/hand03-touch-map/<recordingId>.json when it validates, else the recording
    calibration touch_sites (hand03_touch.apply_touch_map). Only the site -> byte assignment is used.
  * 01 delivery sampling.frames: the 30 Hz output grid.

Per frame and site (15 touch sites, TOUCH_IDS order) and per finger (5): contact state 1 (contact), 0 (no contact),
-1 (unknown: no glove receipt within FRAME_MAX_AGE_S, a receipt gap, or the site has no byte in the 01 port).

Rules (all in the receipt's ruleSet)
  * Same-receipt packets -> last one. Window = delivery [startS, endS] plus PRE_ROLL_S before for filtering.
  * Baseline per byte = max(rest grid of the touch-map calibration, segment floor), segment floor = lowest sustained
    level in the window (min of the BASELINE_S centred rolling median). The floor lifts the baseline when this
    segment's glove offset sits above the calibration rest (the offset drifts between takes).
  * Site count = max over its bytes of max(byte - baseline, 0); 80 ms CENTRED median (offline, so no filter lag).
    Finger count = max of its three touch sites. index_bend is a bend channel, never contact.
  * Per finger: P95 of its count over the delivery interval; enter = max(ENTER_MIN, ENTER_FRAC * P95);
    exit = max(EXIT_MIN, EXIT_FRAC * P95, RELEASE_FRAC * peak of the current contact). The peak-relative exit ends a
    contact when the squeeze is released even if the glove does not return to its pre-contact level. Entry needs a
    rise of `enter` counts above the lowest level since the data start, the last release or the last gap, so an
    offset that is already high at the start is not contact (normal-7).
    Both changes need DWELL_S of agreement; a receipt gap > GAP_S resets to unknown.
  * Sites use the thresholds of their finger and their own contact peak.
  * Frame association: latest receipt at or before the frame time, at most FRAME_MAX_AGE_S old.
Counts are relative raw glove counts above the segment baseline, never newtons.
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import hashlib
import json
import os
import re
import secrets
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VIEW = ROOT / 'outputs/toporetarget-human-pilot-20261026'
METHOD_ID = 'hand03_touch_fast'
VERSION = 'hand03-touch-fast-v9'   # v9 (2026-12-01): fold (glove crease) flags per finger link, site and cell   # v7: recording rest, segment-bounded onset, SNR confidence, map-derived blocks (hand03_contact)
#  v6: v6: onset at the rising edge (local floor of the backtracked run)
#   v5: contact onset backtracked to the first low-threshold crossing
# v4: 30 Hz per-cell cell_counts in W.cells order   # v3: six 01 glove-map regions (5 fingers + palm), bend channels apart
POINTER = f'manifest-03-{METHOD_ID}-30hz.json'
INDEX_SCHEMA = 'ego-03-touch-fast-index-v4'
SCHEMA = 'ego-03-touch-fast-30hz-v4'
TRACE_STEM = 'touch-contact-30hz'   # sidecar for the 03 read-only contact view
STEM = 'touch-fast-30hz'
FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')
TOUCH_IDS = tuple(f'{f}_{k}' for f in FINGERS for k in (1, 2, 3))
REGIONS = ('thumb', 'index', 'middle', 'ring', 'little', 'palm')   # 01 glove-touch-map-v2 region names
# Fold (glove crease / false pressure) flags, rule fold-link-v1 (2026-12-01, plan: mask these cells in the tactile
# likelihood): per finger link (finger + phalanx), the summed block counts on the segment frames where that finger is in
# no contact (finger_contact_state == 0). A link that still reads >= FOLD_FREE_P90 counts (p90) there is pressed by the
# glove itself (crease, strap, fold), not by an object: fold 1; else 0; -1 with fewer than FOLD_MIN_FREE_FRAMES such
# frames or for the palm. Cells of kind 'bend' are always 1; a cell takes its block's (link's) flag.
FOLD_FREE_P90, FOLD_MIN_FREE_FRAMES = 12., 30
PRE_ROLL_S = 1.0
BASELINE_S = .25
MEDIAN_S = .080
ENTER_MIN, ENTER_FRAC = 8., .12
EXIT_MIN, EXIT_FRAC = 4., .06
RELEASE_FRAC = .25
# Onset (owner 2026-11-30): a confirmed contact starts at the first sample of the run, ending at the confirmation, in
# which the signal is at least floor + max(ONSET_NOISE_K x quiet noise, ONSET_PEAK_FRAC x (contact peak - floor)).
# Entry and exit decisions are unchanged; only the start of a contact moves earlier.
ONSET_NOISE_K, ONSET_PEAK_FRAC = 4., .03
EDGE_TIES = 2   # equal samples allowed while walking down the rising edge
PALM_MIN_CELLS = 3          # palm contact: at least this many palm cells at the same time ...
# Per palm cell threshold (above the segment floor) = max(PALM_MIN_THRESHOLD, PALM_NOISE_K x its quiet noise), quiet
# noise = 1.4826 x MAD of the cell's filtered counts over the quiet receipts of the delivery interval (no finger in
# contact; the whole interval when there is none). Enter and exit use the same per-cell threshold (owner 2026-11-29).
PALM_NOISE_K = 4.
PALM_MIN_THRESHOLD = 20.   # 15 let normal-3 / 4 / 9 noise through (operator-checked 2026-11-29)
DWELL_S = .100
GAP_S = .200
FRAME_MAX_AGE_S = .100


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def centred_median(t, x, window_s):
    """Centred rolling median over +-window/2 along axis 0 (x: (n, ...)). Vectorised in row chunks (2026-12-01): each
    window gathered into a padded block and reduced with nanmedian; identical to the per-row np.median when x has no
    NaN (with NaN the former per-row loop is kept, since np.median propagates NaN)."""
    x = np.asarray(x, float); out = np.empty_like(x); half = window_s / 2
    t = np.asarray(t, float); n = len(t)
    lo = np.searchsorted(t, t - half, side='left'); hi = np.searchsorted(t, t + half, side='right')
    if n == 0:
        return out
    if np.isnan(x).any():
        for i in range(n):
            out[i] = np.median(x[lo[i]:hi[i]], axis=0)
        return out
    L = int((hi - lo).max())
    flat = x.reshape(n, -1)
    res = out.reshape(n, -1)
    step = max(1, int(4_000_000 // max(1, L * flat.shape[1])))      # ~32 MB per chunk
    off = np.arange(L)
    for a0 in range(0, n, step):
        a1 = min(n, a0 + step)
        idx = lo[a0:a1, None] + off[None, :]
        pad = idx >= hi[a0:a1, None]
        blk = flat[np.minimum(idx, n - 1)]                           # (rows, L, m)
        blk[pad] = np.nan
        res[a0:a1] = np.nanmedian(blk, axis=1)
    return out


def hysteresis(t, signal, known, enter, exit_floor, *, release_frac=RELEASE_FRAC, dwell=DWELL_S, gap=GAP_S,
               backtrack=True):
    """int8 state per receipt: 1/0, -1 where unknown.

    Exit threshold = max(exit_floor, release_frac * peak of the current contact). Entry needs a RISE: enter counts
    above the lowest level since the start of the data (or since the last release / gap). A glove offset that is
    already high when the recording starts (normal-7 thumb, 12-13 counts with the hand 34 cm from the cup) or that
    stays high after a release is therefore not contact. Consequence: a contact that is already on before the first
    sample (including the pre-roll) is not detected until it rises further.

    backtrack: the start of each confirmed contact moves back to the first sample of the contiguous run (not before
    the last release / gap) whose signal is >= floor + max(ONSET_NOISE_K x noise, ONSET_PEAK_FRAC x (peak - floor)),
    floor = the entry reference level, peak = the contact's peak, noise = 1.4826 x MAD of the signal over the
    no-contact samples. Entry and exit decisions are unchanged."""
    state = np.full(len(t), -1, np.int8); active = False; pending = None; peak = 0.; floor = None
    entries = []; boundary = 0
    for i in range(len(t)):
        if not known[i] or (i and t[i] - t[i - 1] > gap):
            active = False; pending = None; peak = 0.; floor = None; boundary = i + (0 if known[i] else 1)
            if not known[i]:
                continue
        v = float(signal[i])
        if floor is None:
            floor = v
        if active:
            peak = max(peak, v)
            change = v <= max(exit_floor, release_frac * peak)
        else:
            floor = min(floor, v)
            change = v >= floor + enter
        if change:
            pending = t[i] if pending is None else pending
            if t[i] - pending >= dwell:
                active = not active; pending = None
                if active:
                    entries.append((i, floor, boundary))
                else:
                    boundary = i
                peak, floor = (v, 0.) if active else (0., v)
        else:
            pending = None
        state[i] = 1 if active else 0
    if backtrack and entries:
        state = backtrack_onsets(signal, state, entries)
    return state


def backtrack_onsets(signal, state, entries, noise_k=ONSET_NOISE_K, peak_frac=ONSET_PEAK_FRAC):
    """Move each confirmed contact start (index e, entry floor, earliest allowed index) back to the rising edge.
    1) run: the contiguous samples ending at e with signal >= floor + max(noise_k x noise, peak_frac x (peak - floor));
    2) edge: the foot of the final rise (walk back from e while the signal keeps falling, up to EDGE_TIES equal
       samples); m = the lowest signal from the foot to e; the start is the sample after the last one at or below
       m + max(noise_k x noise, peak_frac x (peak - m)) when the confirmation sample is above that level. A flat or
       slowly drifting pre-load plateau (normal-9 thumb, 12 -> 20 counts over 2 s, then 21 -> 31 -> 84) stays before
       the start, which lands on the rising edge (837.984 s)."""
    x = np.asarray(signal, float); out = state.copy()
    quiet = x[state == 0]
    noise = 1.4826 * float(np.median(np.abs(quiet - np.median(quiet)))) if len(quiet) >= 10 else 0.
    n = len(x)
    for e, floor, lo in entries:
        end = e
        while end < n and state[end] == 1:
            end += 1
        peak = float(x[e:end].max()) if end > e else float(x[e])
        low = floor + max(noise_k * noise, peak_frac * (peak - floor))
        j = e
        while j - 1 >= lo and out[j - 1] == 0 and x[j - 1] >= low:
            j -= 1
        if j < e:
            # foot of the final rise: walk back from e while the signal keeps falling (up to EDGE_TIES equal samples,
            # the 80 ms median holds quantised counts), not before the run start j
            b, ties = e, 0
            while b - 1 >= j:
                if x[b - 1] < x[b]:
                    b -= 1; ties = 0
                elif x[b - 1] == x[b] and ties < EDGE_TIES:
                    b -= 1; ties += 1
                else:
                    break
            m = float(x[b:e + 1].min())
            edge = m + max(noise_k * noise, peak_frac * (peak - m))
            if x[e] > edge:                       # start after the last sample still at the foot level
                flat = np.flatnonzero(x[b:e + 1] <= edge)
                j = max(j, b + int(flat[-1]) + 1)
        out[j:e] = 1
    return out


def count_hysteresis(t, enter_ok, stay_ok, dwell=DWELL_S, gap=GAP_S):
    """int8 1/0 state: on after enter_ok holds for dwell, off after stay_ok fails for dwell; a gap resets to off."""
    state = np.zeros(len(t), np.int8); active = False; pending = None
    for i in range(len(t)):
        if i and t[i] - t[i - 1] > gap:
            active = False; pending = None
        change = (not stay_ok[i]) if active else bool(enter_ok[i])
        if change:
            pending = t[i] if pending is None else pending
            if t[i] - pending >= dwell:
                active = not active; pending = None
        else:
            pending = None
        state[i] = 1 if active else 0
    return state


def _clip_spans(spans, end):
    """Contact spans reported within the segment (2026-12-01). With a mapped glove clock (01 touch.clockAlignment
    'map') the receipts are read over the clock's task range, a few seconds past the segment end, so detection can
    see the release; spans are then reported only up to the segment end: a span starting at / after it is dropped,
    one running past it ends at the segment end with endClipped. Recordings read only up to the segment end (offset
    clock) never had such spans, so their results are unchanged."""
    out = []
    for k, sp in spans:
        if sp['onsetS'] >= end:
            continue
        if sp['endS'] > end:
            sp = dict(sp, endS=end, endEarliestS=min(sp['endEarliestS'], end), endLatestS=end, endClipped=True,
                      durationS=round(end - sp['onsetS'], 3))
        elif sp.get('endLatestS', -np.inf) > end:
            # 2026-12-01 (016 auto-08): an uncertain span can end inside the segment while its end window's latest
            # release lies past the segment end (data read over the task range); the window stops at the segment end.
            sp = dict(sp, endEarliestS=min(sp['endEarliestS'], end), endLatestS=end, endWindowClipped=True)
        if max(sp.get('confirmS', -np.inf), sp.get('onsetLatestS', -np.inf)) > end:
            # (016 auto-10) onset inside the segment, confirmed only after it: the confirm / onset window stops at the
            # segment end (not confirmed within the segment).
            sp = dict(sp, confirmS=min(sp['confirmS'], end), onsetLatestS=min(sp['onsetLatestS'], end),
                      confirmClipped=True)
        out.append((k, sp))
    return out


def fold_links(arrays):
    """Rule fold-link-v1 (see FOLD_FREE_P90): (link names, flag, p90 counts on no-contact frames, no-contact frames)."""
    state = arrays['finger_contact_state']; counts = arrays['site_counts']
    finger_of = {f: k for k, f in enumerate(FINGERS)}; finger_of['little'] = finger_of['pinky']
    names, flags, p90s, frees = [], [], [], []
    for f, g in dict.fromkeys(zip(arrays['site_finger'], arrays['site_segment'])):
        f, g = str(f), str(g)
        names.append(f'{f}.{g}')
        if f not in finger_of:
            flags.append(-1); p90s.append(np.nan); frees.append(0); continue
        sel = (arrays['site_finger'] == f) & (arrays['site_segment'] == g)
        free = state[:, finger_of[f]] == 0
        x = np.nan_to_num(counts[free][:, sel].sum(axis=1))
        frees.append(int(free.sum()))
        if free.sum() < FOLD_MIN_FREE_FRAMES:
            flags.append(-1); p90s.append(float(np.percentile(x, 90)) if len(x) else np.nan); continue
        p90 = float(np.percentile(x, 90)); p90s.append(p90); flags.append(int(p90 >= FOLD_FREE_P90))
    return names, flags, p90s, frees


def compute(times, raw, offsets, frame_times, interval, rest, lay, bends=None, cells=None, method=None, hand=None, bend=None):
    """Pure computation (hand03_contact): times (n,) aligned receipt times, raw (n, C) bytes of `offsets`, frame_times
    (m,), interval (start, end), rest = hand03_contact.recording_rest, lay = hand03_contact.layout. bends: [(name,
    byte list)] (never contact); cells: [(region, kind, r, c)] in W.cells order -> cell_counts. Returns (arrays, summary)."""
    import hand03_contact as hc
    method = method or hc.DEFAULT_METHOD
    extra = dict(bend or {}) if isinstance(bend, dict) and 'bend' in (bend or {}) else dict(bend=bend)
    core = hc.contact(method, times, raw, offsets, rest, lay, interval, hand=hand, **extra)
    t = core['t']; R = core['region']; B = core['block']
    safe, valid = hc.at_frames(t, frame_times, FRAME_MAX_AGE_S)
    q = np.asarray(frame_times, float)

    def pf(a, fill, dtype):
        out = np.asarray(a)[safe].astype(dtype); out[~valid] = fill; return out
    nf = len(q)
    reg = [R.get(r, dict(has=False)) for r in REGIONS]
    zeros = np.zeros(len(t))
    region_state = np.column_stack([pf(x['state'], -1, np.int8) if x['has'] else np.full(nf, -1, np.int8) for x in reg])
    region_counts = np.column_stack([pf(x['amp'], np.nan, np.float32) if x['has'] else np.full(nf, np.nan, np.float32) for x in reg])
    region_p = np.column_stack([pf(x['p'], 0., np.float32) if x['has'] else np.zeros(nf, np.float32) for x in reg])
    region_sat = np.column_stack([pf(x['sat'], False, bool) if x['has'] else np.zeros(nf, bool) for x in reg])
    region_over = np.column_stack([pf(x['cellsOver'], -1, np.int16) if x['has'] else np.full(nf, -1, np.int16) for x in reg])
    has = np.array([x['has'] for x in reg])
    enter = np.array([x.get('enter', np.nan) for x in reg], np.float32); exitf = np.array([x.get('exit', np.nan) for x in reg], np.float32)
    p95 = np.array([x.get('p95', np.nan) for x in reg], np.float32); sigma = np.array([x.get('sigma', np.nan) for x in reg], np.float32)
    verdict_code = {None: -1, 'none': 0, 'suspicious': 1, 'contact': 2}
    start_verdict = np.array([verdict_code[(x.get('verdict') or {}).get('result')] for x in reg[:5]], np.int8)
    spans = [(k, sp) for k, x in enumerate(reg) if x['has'] for sp in x['spans']]
    spans = _clip_spans(spans, float(interval[1]))
    blocks = lay['blocks']; S = len(blocks)
    bs = [B[b['id']] for b in blocks]
    site_state = np.column_stack([pf(x['state'], -1, np.int8) if x['has'] else np.full(nf, -1, np.int8) for x in bs]) if S else np.zeros((nf, 0), np.int8)
    site_counts = np.column_stack([pf(x['amp'], np.nan, np.float32) if x['has'] else np.full(nf, np.nan, np.float32) for x in bs]) if S else np.zeros((nf, 0), np.float32)
    site_p = np.column_stack([pf(x['p'], 0., np.float32) if x['has'] else np.zeros(nf, np.float32) for x in bs]) if S else np.zeros((nf, 0), np.float32)
    site_sat = np.column_stack([pf(x['sat'], False, bool) if x['has'] else np.zeros(nf, bool) for x in bs]) if S else np.zeros((nf, 0), bool)
    K = max([len(b['manoFaces']) for b in blocks] + [1])
    mano_i = np.full((S, K), -1, np.int32); mano_w = np.zeros((S, K), np.float32)
    for j, b in enumerate(blocks):
        mano_i[j, :len(b['manoFaces'])] = [f for f, _ in b['manoFaces']]; mano_w[j, :len(b['manoFaces'])] = [w for _, w in b['manoFaces']]
    # bends and per-cell counts (above the recording rest)
    col = {int(o): i for i, o in enumerate(offsets)}
    tt = np.asarray(times, float); keep = np.r_[np.flatnonzero(np.diff(tt) != 0), len(tt) - 1]
    tt = tt[keep]; rr = np.asarray(raw, float)[keep]
    rr = rr[max(int(np.searchsorted(tt, interval[0] + 1e-9, side='right')) - 1, 0):]
    above = rr - rest['q'][np.asarray(offsets, int)][None, :]
    bends = list(bends or [])
    bend = np.column_stack([centred_median(t, np.maximum(above[:, [col[b] for b in bb if b in col]], 0).max(1), MEDIAN_S)
                            if any(b in col for b in bb) else np.full(len(t), np.nan) for _, bb in bends]) if bends else np.zeros((len(t), 0))
    cells = list(cells or [])
    cell_col = [col.get(6 + 20 * int(r) + int(c)) for _, _, r, c in cells]
    cell_has = np.array([k is not None for k in cell_col], bool)
    cell_sig = np.full((len(t), len(cells)), np.nan)
    if cell_has.any():
        cell_sig[:, cell_has] = centred_median(t, above[:, [k for k in cell_col if k is not None]], MEDIAN_S)
    arrays = dict(
        source_times_s=q, receipt_time_s=np.where(valid, t[safe], np.nan), tactile_valid=valid,
        region_names=np.array(REGIONS), region_contact_state=region_state, region_counts=region_counts,
        region_contact_confidence=region_p, region_near_saturation=region_sat, region_cells_over_noise=region_over,
        region_has_channel=has, region_enter_counts=enter, region_exit_floor_counts=exitf, region_p95_counts=p95,
        region_rest_noise_counts=sigma,
        finger_names=np.array(FINGERS), finger_contact_state=region_state[:, :5], finger_counts=region_counts[:, :5],
        finger_contact_confidence=region_p[:, :5], finger_near_saturation=region_sat[:, :5],
        finger_enter_counts=enter[:5], finger_exit_floor_counts=exitf[:5], finger_p95_counts=p95[:5],
        finger_start_verdict=start_verdict,
        contact_span_region=np.array([k for k, _ in spans], np.int8),
        contact_span_onset_s=np.array([sp['onsetS'] for _, sp in spans], float),
        contact_span_confirm_s=np.array([sp['confirmS'] for _, sp in spans], float),
        contact_span_end_s=np.array([sp['endS'] for _, sp in spans], float),
        contact_span_at_segment_start=np.array([sp['flag'] == 'at_segment_start' for _, sp in spans], bool),
        contact_span_start_verdict=np.array([verdict_code[sp['verdict']] for _, sp in spans], np.int8),
        contact_span_certain=np.array([sp['certain'] for _, sp in spans], bool),
        contact_span_onset_window_s=np.array([[sp['onsetEarliestS'], sp['onsetLatestS']] for _, sp in spans], float).reshape(len(spans), 2),
        contact_span_end_window_s=np.array([[sp['endEarliestS'], sp['endLatestS']] for _, sp in spans], float).reshape(len(spans), 2),
        contact_span_peak_z=np.array([sp['peakZ'] for _, sp in spans], np.float32),
        palm_cells_over_threshold=region_over[:, REGIONS.index('palm')],
        site_ids=np.array([b['id'] for b in blocks]), site_finger=np.array([b['finger'] for b in blocks]),
        site_segment=np.array([b['segment'] for b in blocks]), site_face=np.array([b['face'] for b in blocks]),
        site_region=np.array([b['region'] for b in blocks]), site_bone=np.array([b['bone'] for b in blocks]),
        site_along=np.array([b['alongRange'] or [np.nan, np.nan] for b in blocks], np.float32).reshape(S, 2),
        site_around_deg=np.array([np.nan if b['aroundDeg'] is None else b['aroundDeg'] for b in blocks], np.float32),
        site_cells=np.array([json.dumps(b['cells']) for b in blocks]),
        site_boundary_cells=np.array([json.dumps(b['boundaryCells']) for b in blocks]),
        site_mano_face_index=mano_i, site_mano_face_weight=mano_w, site_layout_sha=np.array(lay['layoutSha256']),
        site_contact_state=site_state, site_counts=site_counts, site_contact_confidence=site_p,
        site_near_saturation=site_sat, site_has_channel=np.array([x['has'] for x in bs], bool),
        bend_names=np.array([n for n, _ in bends], dtype='<U32'),
        bend_counts=(bend[safe].astype(np.float32) if bends else np.zeros((nf, 0), np.float32)),
        bend_has_channel=np.array([any(b in col for b in bb) for _, bb in bends], bool),
        cell_counts=np.where(valid[:, None], cell_sig[safe], np.nan).astype(np.float32).reshape(nf, len(cells)),
        cell_rc=np.array([[int(r), int(c)] for _, _, r, c in cells], np.int16).reshape(len(cells), 2),
        cell_region=np.array([str(g) for g, _, _, _ in cells], dtype='<U16'),
        cell_kind=np.array([str(k) for _, k, _, _ in cells], dtype='<U16'), cell_has_channel=cell_has,
        channel_byte_offsets=np.asarray(offsets, np.int32),
        channel_rest_raw=rest['q'][np.asarray(offsets, int)].astype(np.float32),
        channel_rest_noise=rest['n'][np.asarray(offsets, int)].astype(np.float32),
        channel_high_at_rest=rest['highAtRest'][np.asarray(offsets, int)])
    arrays['bend_counts'][~valid] = np.nan
    link_names, link_flag, link_p90, link_free = fold_links(arrays)
    site_link = [f"{f}.{g}" for f, g in zip(arrays['site_finger'], arrays['site_segment'])]
    site_fold = np.array([link_flag[link_names.index(x)] if x in link_names else -1 for x in site_link], np.int8)
    rc_site = {(int(r), int(c)): k for k, b in enumerate(blocks) for r, c in b['cells']}
    cell_fold = np.array([1 if str(kind) == 'bend' else (site_fold[rc_site[(int(r), int(c))]] if (int(r), int(c)) in rc_site else -1)
                          for kind, (r, c) in zip(arrays['cell_kind'], arrays['cell_rc'])], np.int8)
    arrays.update(link_names=np.array(link_names), link_fold_flag=np.array(link_flag, np.int8),
                  link_free_p90_counts=np.array(link_p90, np.float32), link_free_frames=np.array(link_free, np.int32),
                  site_fold_flag=site_fold, cell_fold_flag=cell_fold)

    def runs(state, times_):
        out = []; on = None
        for k, v in enumerate(state):
            if v == 1 and on is None: on = times_[k]
            if v != 1 and on is not None: out.append([round(float(on), 3), round(float(times_[k]), 3)]); on = None
        if on is not None: out.append([round(float(on), 3), None])
        return out
    summary = dict(distinctReceipts=int(len(t)), frames=int(nf), matchedFrames=int(valid.sum()),
                   maxReceiptGapS=round(float(np.diff(t).max()), 3) if len(t) > 1 else None,
                   regionP95=dict(zip(REGIONS, [None if not np.isfinite(x) else round(float(x), 1) for x in p95])),
                   regionEnter=dict(zip(REGIONS, [None if not np.isfinite(x) else round(float(x), 1) for x in enter])),
                   regionRestNoise=dict(zip(REGIONS, [None if not np.isfinite(x) else round(float(x), 2) for x in sigma])),
                   regionContactSpansS={r: runs(region_state[:, i], q) for i, r in enumerate(REGIONS)},
                   contactSpans=[dict(region=REGIONS[k], onsetS=round(sp['onsetS'], 3), confirmS=round(sp['confirmS'], 3),
                                      endS=round(sp['endS'], 3), flag=sp['flag'], startVerdict=sp['verdict'],
                                      peakCounts=round(sp['peak'], 1), certain=sp['certain'], peakZ=sp['peakZ'],
                                      cellsAtPeak=sp['cellsAtPeak'], durationS=sp['durationS'], relaxed=sp.get('relaxed', False), endClipped=sp.get('endClipped', False),
                                      onsetWindowS=[round(sp['onsetEarliestS'], 3), round(sp['onsetLatestS'], 3)],
                                      endWindowS=[round(sp['endEarliestS'], 3), round(sp['endLatestS'], 3)]) for k, sp in spans],
                   startVerdicts={REGIONS[k]: x['verdict'] for k, x in enumerate(reg[:5]) if x.get('verdict')},
                   regionsWithoutChannel=[r for r, h in zip(REGIONS, has) if not h],
                   sites=dict(count=S, layoutSha256=lay['layoutSha256'], uncovered=lay['uncovered']),
                   rest=dict((k, rest[k]) for k in ('source', 'receipts', 'quietReceipts', 'spanS', 'quietFrac', 'restBaselineGridSha256')),
                   frameStates={k: {r: int((region_state[:, i] == v).sum()) for i, r in enumerate(REGIONS)}
                                for k, v in (('contact', 1), ('none', 0), ('unknown', -1))})
    trace = dict(schema='ego-03-touch-contact-trace-v1', timeS=np.round(q, 4).tolist(), valid=valid.astype(int).tolist(),
                 regions=[dict(name=r, has=bool(has[i]), amp=[None if not np.isfinite(v) else round(float(v), 2) for v in region_counts[:, i]],
                               state=region_state[:, i].astype(int).tolist(), p=np.round(region_p[:, i], 3).tolist(),
                               enter=None if not np.isfinite(enter[i]) else round(float(enter[i]), 2),
                               exit=None if not np.isfinite(exitf[i]) else round(float(exitf[i]), 2),
                               startVerdict=(reg[i].get('verdict') or {}).get('result') if i < 5 else None)
                          for i, r in enumerate(REGIONS)],
                 spans=summary['contactSpans'], segment=dict(startS=float(interval[0]), endS=float(interval[1])),
                 sites=[dict(id=b['id'], finger=b['finger'], segment=b['segment'], face=b['face']) for b in blocks],
                 siteState=site_state.astype(int).T.tolist(), siteP=np.round(site_p.T, 3).tolist(),
                 layoutSha256=lay['layoutSha256'], rules=hc.rules())
    return arrays, summary, trace


def rules():
    import hand03_contact as hc
    return dict(name=METHOD_ID, version=VERSION, contact=hc.rules(),
                reads=['01 touch.cells (whole recording for the rest level; the segment for contact), else touch.legacyChannels',
                       '01 sampling.frames', '01 glove touch map bound to the recording (hand checked against handSamples.side) and its W',
                       'recording calibration rest grid (quiet-receipt selection only)'],
                doesNotRead=['hand fit / EMF / SDK joints', '02 / 04 results', 'recording calibration touch_sites'],
                states={'1': 'contact', '0': 'no contact', '-1': f'unknown: no receipt within {FRAME_MAX_AGE_S} s, a gap > {GAP_S} s, or no byte in the 01 port'},
                frameAssociation=f'latest receipt at or before the 01 frame time_s, at most {FRAME_MAX_AGE_S} s old',
                sites='map-derived blocks (hand03_contact.layout): <finger>_<distal|middle|proximal>_<radial|front|ulnar>, '
                      '<finger>_root, palm_<radial|ulnar>_<proximal|distal>; a block touches when its region does and its amplitude >= the region enter',
                countsConvertedToN=False, downstreamUse='Downstream use: only state 1 (certain contact) and 0 (certain none) are hard constraints; -1 (uncertain) carries no contact constraint; contact constraints are weighted by the per-frame contact probability (*_contact_confidence, the SNR confidence of the contact method).',
                contactMethod=hc.DEFAULT_METHOD)


def calibration_info(segment):
    """Recording calibration (rest grid only; touch_sites are no longer read) with its provenance."""
    from hand03_touch import calibration_path, load_calibration
    path = calibration_path(segment)
    if path is None:
        raise ValueError('录制没有触觉标定（calibration.json），无法取静息基线')
    calibration = load_calibration(path, segment)
    return dict(restBaseline=np.asarray(calibration['touch_pressure_baseline']['grid'], float).ravel(),
                restBaselineSource=(calibration.get('touch_pressure_baseline') or {}).get('source'),
                calibrationPath=_data_root.rel(path, ROOT).as_posix() if _data_root.within(path, ROOT) else str(path),
                calibrationSha256=_sha(path), baselineProvenance=calibration.get('baselineProvenance') or 'calibration',
                restBaselineSha256=calibration.get('restBaselineSha256'))


def sites_from_map(segment):
    """{site id: [byte ids]} of the 03 touch map, with its info (operator map or calibration touch_sites)."""
    from hand03_touch import apply_touch_map, calibration_path, load_calibration
    path = calibration_path(segment)
    if path is None:
        raise ValueError('录制没有触点标定（calibration.json），无法确定 03 触点图')
    calibration, info = apply_touch_map(segment.recording_id, load_calibration(path, segment))
    sites = {s['id']: [int(b) for b in s['bytes']] for s in calibration['touch_sites'] if s.get('role', 'touch') == 'touch'}
    info = dict(info, restBaseline=np.asarray(calibration['touch_pressure_baseline']['grid'], float).ravel(),
                restBaselineSource=(calibration.get('touch_pressure_baseline') or {}).get('source'), calibrationPath=_data_root.rel(path, ROOT).as_posix() if _data_root.within(path, ROOT) else str(path),
                calibrationSha256=_sha(path), touchSitesSource=calibration.get('touch_sites_source'),
                baselineProvenance=calibration.get('baselineProvenance') or 'calibration',
                restBaselineSha256=calibration.get('restBaselineSha256'))
    return sites, info


def input_ports_sha256(manifest, touch_map_sha256, calibration_sha256, weights_sha256=None, fields=('touch.cells', 'touch.cells30')):
    """{01 field key (touch.cells, touch.cells30; touch.legacyChannels when 01 has no cells): its fieldSha256,
    touchMap = 01 glove touch map sha256 (null = legacy map of the calibration), touchWeights = W weightsSha256,
    touchSitesCalibration}."""
    from workflow_delivery_freshness import port_hash
    out = {k: port_hash(manifest, k) for k in fields}
    out.update(touchMap=touch_map_sha256, touchWeights=weights_sha256, touchSitesCalibration=calibration_sha256)
    return out


def read_cells(manifest, start, end):
    """01 touch.cells (every receipt's full 23 x 20 grid, palm included) in [start - PRE_ROLL_S, end + .2], invalid
    receipts dropped: (times, raw (n, 460) uint8, byte offsets 6..465, entry) or None when 01 has no touch.cells."""
    import hand03_glove_inputs as gi
    if not gi.has(manifest, 'touch.cells'):
        return None
    t, cells, valid, entry = gi.cells(manifest, start - PRE_ROLL_S, end + .2)
    return t[valid], cells[valid], list(range(6, 466)), entry


def cross_check_cells30(manifest, times, raw, frame_times):
    """Compare the full-rate touch.cells (latest receipt at or before each 01 frame, maxAgeS) with 01 touch.cells30."""
    import hand03_glove_inputs as gi
    got = gi.cells30(manifest)
    if got is None:
        return dict(status='no_cells30')
    ref, valid_ref, entry = got
    t = np.asarray(times, float)
    keep = np.r_[np.flatnonzero(np.diff(t) != 0), len(t) - 1] if len(t) else np.zeros(0, int)
    t, raw = t[keep], np.asarray(raw, np.int16)[keep]
    q = np.asarray(frame_times, float)
    idx = np.searchsorted(t, q, side='right') - 1; safe = np.clip(idx, 0, len(t) - 1)
    valid = (idx >= 0) & (q - t[safe] <= float(entry.get('maxAgeS', FRAME_MAX_AGE_S)))
    if len(ref) != len(q):
        return dict(status='frame_count_mismatch', cells30Frames=int(len(ref)), frames=int(len(q)))
    both = valid & valid_ref
    diff = np.abs(raw[safe][both] - ref[both]) if both.any() else np.zeros((0, 460))
    return dict(status='ok' if (valid == valid_ref).all() and (not both.any() or diff.max() == 0) else 'differs',
                frames=int(len(q)), validAgree=int((valid == valid_ref).sum()), framesCompared=int(both.sum()),
                framesIdentical=int((diff.max(axis=1) == 0).sum()) if len(diff) else 0,
                maxAbsDiff=int(diff.max()) if diff.size else 0, cells30Sha256=entry.get('sha256'))


def run_segment(segment, d, check=lambda: None, *, publish_root=VIEW):
    """Compute and publish for one registered segment with a 01 delivery. Returns the pointer row.

    Reads 01 touch.cells (all 460 cells of every glove receipt, palm included; touch v2) and cross-checks it against
    touch.cells30 / valid30; filters per region (the region signal, then the 80 ms centred median). Without
    touch.cells the 54 probe channels of touch.legacyChannels are used (no palm) and stated as such. Never glove.bin."""
    import hand03_glove_inputs as gi
    manifest = d['manifest']
    start, end = float(manifest['startS']), float(manifest['endS'])
    clock = gi.glove_clock(manifest, window=(start, end))           # 01 touch.clockAlignment, else receipt time
    got = read_cells(manifest, *gi.raw_window(start, end, clock))
    if got is not None:
        times_in, raw_in, offsets, port = got
        fields = ('touch.cells', 'touch.cells30') if gi.has(manifest, 'touch.cells30') else ('touch.cells',)
    else:
        times_in, raw_in, offsets, port = gi.legacy_channels(manifest, *gi.raw_window(start - PRE_ROLL_S, end + .2, clock))
        fields = ('touch.legacyChannels',)
    raw_times = times_in                                             # 01's own clock, for the cells30 cross-check
    times_in = gi.align_times(times_in, clock)
    source_port = fields[0]
    check()
    map_info = calibration_info(segment)
    grid = manifest['sampling']['frames']
    q = np.array([float(g['time_s']) for g in grid])
    import hand03_contact as hc
    from hand03_glove_map_read import for_segment, regions_of
    side = str(((manifest.get('ports') or {}).get('handSamples') or {}).get('side') or '').lower() or None
    body, glove = for_segment(segment)      # the map 01 binds (MapUnavailable: none at all)
    W = body.pop('_weights')
    lay = hc.layout(body, W)
    rest = hc.recording_rest(manifest, map_info['restBaseline'], lay)
    regs = regions_of(body)
    bends = [(f'{r}_bend', v['bytes']) for (r, kind), v in regs.items() if kind == 'bend']
    arrays, summary, trace = compute(times_in, raw_in, offsets, q, (start, end), rest, lay, bends=bends,
                                     cells=[(c['region'], c['kind'], c['r'], c['c']) for c in W['cells']])
    summary['sourcePort'] = source_port
    summary['cells30Check'] = (cross_check_cells30(manifest, raw_times, raw_in, q) if source_port == 'touch.cells'
                               else dict(status='no_touch_cells'))
    check()
    job = secrets.token_hex(8)
    computed = _data_root.data_dir(publish_root) / 'viewer/computed' / segment.key
    out = computed / 'versions' / f'{job}-03-{METHOD_ID}'
    out.mkdir(parents=True, exist_ok=False)
    rel = lambda p: _data_root.rel(p, publish_root).as_posix()
    npz = out / f'{STEM}.npz'
    with npz.open('xb') as f:
        np.savez_compressed(f, **arrays)
    trace_path = out / f'{TRACE_STEM}.json'
    trace['seg'] = segment.key
    trace_path.write_text(json.dumps(trace, ensure_ascii=False, allow_nan=False, separators=(',', ':')), encoding='utf-8')
    ports = input_ports_sha256(manifest, glove['sha256'], map_info['calibrationSha256'], W['weightsSha256'], fields)
    from workflow_delivery_freshness import port_hash
    ports['touch.restBaseline'] = port_hash(manifest, 'touch.restBaseline')   # 01 rest baseline (null: calibration has one)
    ports['touch.clockAlignment'] = port_hash(manifest, 'touch.clockAlignment')   # 01 glove clock (null: none delivered)
    if gi.clock_shift(manifest):
        ports['gloveClock'] = gi.clock_shift(manifest)
    consumes = list(fields) + ['touch.restBaseline', 'touch.clockAlignment', 'sampling.frames', 'touchMap', 'touchWeights',
                               'touchSitesCalibration']
    summary['baselineProvenance'] = map_info.get('baselineProvenance')
    summary['gloveClock'] = dict(status=clock['status'], mode=clock['mode'], offsetS=clock['offsetS'],
                                 clockAlignmentSha256=(clock['entry'] or {}).get('sha256'))
    bind = dict(clip=segment.key, methodId=METHOD_ID, outputHz=30, consumes=consumes, deliverySha256=manifest['deliverySha256'],
                samplingIdentitySha256=manifest['samplingIdentitySha256'], inputPortsSha256=ports,
                touchMapSha256=glove['sha256'], siteLayoutSha256=lay['layoutSha256'], handSide=side,
                frameCount=int(len(q)), baselineProvenance=map_info.get('baselineProvenance'),
                clockAlignmentSha256=(clock['entry'] or {}).get('sha256'))
    import sys
    compute_dir = str(publish_root / 'viewer/compute')
    if compute_dir not in sys.path:
        sys.path.append(compute_dir)
    from hand03_clean_v2 import prune_plan, prune_run
    stale, previous = prune_plan(computed, segment.key, METHOD_ID, out, computed / POINTER)
    receipt = dict(schema=SCHEMA, owner='03', status='complete', jobId=job, version=VERSION, arraysUrl=rel(npz),
                   arraysSha256=_sha(npz), ruleSet=rules(), summary=summary,
                   inputs=dict(touchPort=dict(field=source_port, path=port['path'], sha256=port['sha256'], clock=port.get('clock'),
                                              portVersion=((manifest.get('ports') or {}).get('touch') or {}).get('portVersion'),
                                              channels=len(offsets)),
                               gloveTouchMap=glove, touchWeights=dict(weightsSha256=W['weightsSha256'],
                                                                      algorithmVersion=W['algorithmVersion']),
                               restCalibration=dict((k, map_info.get(k)) for k in ('calibrationPath', 'calibrationSha256',
                                                                              'restBaselineSource', 'baselineProvenance')),
                               siteLayout={k: v for k, v in lay.items() if k != 'blocks'} | dict(
                                   blocks=[{k: v for k, v in b.items() if k != 'manoFaces'} for b in lay['blocks']]),
                               rest=summary['rest']),
                   fields=FIELDS, code=[dict(path=_data_root.rel(p, ROOT).as_posix(), sha256=_sha(p))
                                         for p in (Path(__file__).resolve(), ROOT / 'scripts/hand03_touch.py',
                                                   ROOT / 'scripts/hand03_contact.py', ROOT / 'scripts/hand03_glove_map_read.py')],
                   prunedVersions=[p.name for p in stale], keptPreviousVersion=previous.name if previous else None, **bind)
    receipt_path = out / f'{STEM}.json'
    with receipt_path.open('x', encoding='utf8') as f:
        json.dump(receipt, f, ensure_ascii=False, allow_nan=False, indent=1)
    pointer = dict(schema=INDEX_SCHEMA, status='complete', owner='03', jobId=job, arraysUrl=rel(npz), arraysSha256=_sha(npz),
                   contactTraceUrl=rel(trace_path), contactTraceSha256=_sha(trace_path),
                   receiptUrl=rel(receipt_path), receiptSha256=_sha(receipt_path), **bind)
    from workflow_delivery_freshness import replace_pointer
    target = computed / POINTER
    replace_pointer(target, pointer, manifest, clip=segment.key, root=publish_root)
    prune_run(stale, computed, target)
    return pointer, summary


FIELDS = dict(
    downstreamUse='Downstream use: only state 1 (certain contact) and 0 (certain none) are hard constraints; -1 (uncertain) carries no contact constraint; contact constraints are weighted by the per-frame contact probability (*_contact_confidence, the SNR confidence of the contact method).',
    contactMethod='hand03_contact.contact(method): threshold-v4 (default, published 2026-11-30: touch-only driving blocks), threshold-v2 / threshold-v3 (earlier rules) or hmm-v1 (offline trial)',
    source_times_s='(T,) float: 01 delivery frame time_s (recording clock), one per 30 Hz exposure',
    receipt_time_s='(T,) float: glove receipt used for the frame; NaN when none',
    tactile_valid='(T,) bool: a receipt at most 0.1 s old exists',
    region_names='(6,) str: thumb, index, middle, ring, little, palm (glove map regions)',
    region_contact_state='(T, 6) int8: 1 certain contact, 0 certain none, -1 uncertain (only 1 / 0 are hard constraints; see hand03_contact)',
    region_counts='(T, 6) float32: amplitude = max over the region cells of counts above the recording rest, 80 ms centred median (not newtons)',
    region_contact_confidence='(T, 6) float32: SNR confidence p (z = amplitude / region rest noise; 0 at 3, 0.5 at 6, 1 at 12, log)',
    region_near_saturation='(T, 6) bool: a raw byte of the region >= 250',
    region_cells_over_noise='(T, 6) int16: cells above rest + 4 noise (palm: above the palm cell threshold)',
    region_has_channel='(6,) bool', region_enter_counts='(6,) float32', region_exit_floor_counts='(6,) float32',
    region_p95_counts='(6,) float32: recording P95 of the amplitude', region_rest_noise_counts='(6,) float32: rest noise of the amplitude',
    finger_names='(5,) str: thumb, index, middle, ring, pinky (= regions thumb..little)',
    finger_contact_state='(T, 5) int8: = region_contact_state[:, :5]', finger_counts='(T, 5) float32',
    finger_contact_confidence='(T, 5) float32', finger_near_saturation='(T, 5) bool',
    finger_enter_counts='(5,) float32', finger_exit_floor_counts='(5,) float32', finger_p95_counts='(5,) float32',
    finger_start_verdict='(5,) int8: finger at/above enter at the segment start: -1 no, 0 judged no contact, 1 suspicious (amplitude only), 2 contact',
    contact_span_region='(K,) int8: region index of each contact', contact_span_onset_s='(K,) float: onset (rising edge, never before the segment start)',
    contact_span_confirm_s='(K,) float', contact_span_end_s='(K,) float',
    contact_span_at_segment_start='(K,) bool: still in contact at the segment start (onset = segment start)',
    contact_span_start_verdict='(K,) int8: as finger_start_verdict for a contact at the segment start, else -1',
    palm_cells_over_threshold='(T,) int16: palm cells above their threshold max(20, 4 x rest noise)',
    site_ids='(S,) str: map-derived blocks <finger>_<segment>_<face>, <finger>_root, palm_<side>_<part> (hand03_contact.layout)',
    site_finger='(S,) str: thumb..little | palm', site_segment='(S,) str: distal | middle | proximal | root | (palm) proximal | distal',
    site_face='(S,) str: radial | front | ulnar', site_region='(S,) str: the glove-map region whose contact gates the block',
    site_bone='(S,) str', site_along='(S, 2) float32: along-bone range of the block MANO faces (0 proximal, 1 distal)',
    site_around_deg='(S,) float32: around-bone angle (0 palmar, + little side)', site_cells='(S,) str: JSON [[r, c], ...]',
    site_boundary_cells='(S,) str: JSON cells whose segment joint holds < 0.65 of their W weight',
    site_mano_face_index='(S, K) int32: MANO faces of the block (-1 pad)', site_mano_face_weight='(S, K) float32: their W weight share',
    site_layout_sha='() str: layout sha256 (changes with the map, W or the MANO joint table)',
    site_contact_state='(T, S) int8: 1 region certain and block >= max(region enter, 3 block sigma); 0 region 0 or block <= 3 sigma; -1 uncertain',
    contact_span_certain='(K,) bool', contact_span_onset_window_s='(K, 2) float: [earliest, latest] onset',
    contact_span_end_window_s='(K, 2) float: [start of the fall, release]', contact_span_peak_z='(K,) float32: peak / rest noise',
    site_counts='(T, S) float32: block amplitude above the recording rest', site_contact_confidence='(T, S) float32: SNR confidence of the block',
    site_near_saturation='(T, S) bool', site_has_channel='(S,) bool',
    bend_names='(B,) str', bend_counts='(T, B) float32: bend counts above rest (never contact)', bend_has_channel='(B,) bool',
    cell_counts='(T, N) float32: every glove cell of the map in W.cells order, counts above the recording rest, 80 ms centred median',
    cell_rc='(N, 2) int16', cell_region='(N,) str', cell_kind='(N,) str', cell_has_channel='(N,) bool',
    link_names='(L,) str: finger.phalanx of the site blocks', link_fold_flag='(L,) int8: fold-link-v1 (1 glove crease / false pressure, 0 no, -1 unknown)',
    link_free_p90_counts='(L,) float32: p90 of the link block counts on the no-contact frames of its finger', link_free_frames='(L,) int32',
    site_fold_flag='(S,) int8: its link flag', cell_fold_flag='(N,) int8: bend cells 1, else its block flag, -1 unmapped',
    channel_byte_offsets='(C,) int32', channel_rest_raw='(C,) float32: recording rest level per byte',
    channel_rest_noise='(C,) float32: recording rest noise per byte', channel_high_at_rest='(C,) bool: rest above the calibration grid by > max(4 noise, 4)')
