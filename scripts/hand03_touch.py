"""03-owned glove tactile channel: calibrated site counts, contact hysteresis and grasp phase on the 03 frames.

Owner: 03 (hand node). Rules moved here from 04 ABC Part A (rules='04_ABC_partA_moved_to_03'); 04 no
longer opens raw glove packets for registered segments and reads these 03 outputs instead.

Copied implementations (copied, not imported; 04 files stay unchanged and are not a dependency):
  * scripts/source_grip_state.py  sha256 8ba82ffd5283c54ccee68f81d856d2eeb384d90c03bc8ed18d37a8751bd51326
      - PHASES, CONTACT_ENTRY_COUNT, CONTACT_EXIT_COUNT       -> PHASES, PAIR_ENTRY_COUNT, PAIR_EXIT_COUNT
      - infer_states (verbatim)                               -> infer_states
      - prepare_grip_bank: valid/ordered receipts, same-time batch -> last packet, per-site
        max(byte - baseline[byte-6], 0) with max over the site's bytes, the 0.2 s EMF age rule
                                                              -> site_counts / receipt_dedupe / grip_states
  * scripts/source_tactile_curves.py sha256 2e48989235343b0b228ac46099aad1cb7c0c40c0e414f7fe97023cf19f92f94f
      - _active_hysteresis (verbatim)                         -> _active_hysteresis
      - source_curve_bank / mapped_activity: per-finger P95 over the window, enter max(8, .12 P95),
        leave max(4, .06 P95), quiet max(4, .06 P95), reliable P95 >= 12, near saturation raw >= 250
                                                              -> finger_contact
  * scripts/workflow_recorded_perception.py sha256 a9f374aa74a104f7bd42ac5b24229365abc862d4305b1314c0c3b5a49c8e511a
      - raw_glove: glove.bin reads, host clock, map_touch_time compensation and tactileWindowS
        (here every packet in the window is kept, not only the latest per frame) -> read_packets

Per-finger signal (prepare_grip_bank / infer_states): site count = max over the site's bytes of
max(byte - baseline[byte-6], 0); 80 ms causal median per site; finger = max of its three sites.
index_bend is a bend channel (role 'bend') and never counts as contact.

Differences from the copied 04 code, all stated in info:
  * Per-finger contact uses the source_curve_bank P95 thresholds with a 100 ms dwell on the 80 ms
    median finger signal. prepare_grip_bank itself uses fixed 8/4 counts on the thumb+index PAIR;
    infer_states (the grasp phase) keeps those fixed 8/4 pair thresholds unchanged. For a finger with
    P95 <= 66.7 counts the P95 enter threshold equals the fixed 8 (exit: P95 <= 66.7 -> 4).
  * The thumb-index aperture for infer_states comes from the EMF sensors of the same glove packet
    (04 took them from its 30 Hz source frames, at most 0.2 s old). Invalid sensors give NaN.
Operator touch map: when viewer/hand03-touch-map/<recordingId>.json (ego-03-touch-map-v1, written by the
03 editor viewer/hand03-touch-map.js) exists and validates, its per-site cells replace calibration touch_sites
(info: touchMapSha256, touch_sites_source=operator_edited_03_touch_map); an invalid map falls back to the
calibration with the reason in info.touchMap. Without a map the result is the calibration result unchanged.
Counts are relative baseline-residual counts, never newtons.

v2 (2026-11-28, fixes normal-4 thumb contact lasting ~1.2 s after release): contact now uses the rules of
hand03_touch_fast (one 03 contact rule): per-byte baseline = max(calibration rest grid, the segment's lowest
sustained level), 80 ms CENTRED median (no filter lag), enter max(8, .12 P95), exit max(4, .06 P95, .25 x peak of
the current contact), 100 ms dwell. The phase of infer_states is published as hand_aperture_phase: an
aperture/tactile-pattern heuristic, NOT a hold state (use contact for holding).

v3 (2026-11-28, normal-7 thumb contact ~2.8 s early): entry needs a rise of `enter` counts above the lowest level
since the window start / last release / gap (hand03_touch_fast.hysteresis), so a glove offset that is already above
the entry threshold when the window starts is not contact.
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

from collections import deque
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'code') not in sys.path:
    sys.path.insert(0, str(ROOT / 'code'))
VERSION = 'hand03-touch-v6'   # v6: hand03_contact (recording rest, segment-bounded onset, SNR confidence, map blocks)
# v5: onset at the rising edge; v4: contact onset backtracked (hand03_touch_fast.backtrack_onsets)
RULES = '04_ABC_partA_moved_to_03'
FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')
# Copied from source_grip_state.PHASES (04 maps 03 phase names onto this exact table).
PHASES = ('unknown', 'approach', 'touch', 'loading', 'holding', 'slip_candidate', 'unloading', 'released')
PAIR_ENTRY_COUNT = 8.   # source_grip_state.CONTACT_ENTRY_COUNT
PAIR_EXIT_COUNT = 4.    # source_grip_state.CONTACT_EXIT_COUNT
MEDIAN_S = .080
DWELL_S = .100
HYSTERESIS_GAP_RESET_S = .080   # source_tactile_curves._active_hysteresis
NEAR_SATURATION_RAW = 250
RELIABLE_P95 = 12.
FRAME_MAX_AGE_S = .1
MAP_SCHEMA = 'ego-03-touch-map-v1'
TRACE_SCHEMA = 'ego-03-touch-trace-v2'
MAP_DIR = _data_root.touch_map_dir()     # shared with 8796 touch_map_store (mirror layout, 2026-12-02)
# Fixed per-site order of every 03 site array: thumb_1..3, index_1..3, middle_1..3, ring_1..3, pinky_1..3.
TOUCH_IDS = tuple(f'{f}_{k}' for f in FINGERS for k in (1, 2, 3))
TOUCH_SITE_FINGER = np.repeat(np.arange(5, dtype=np.int8), 3)
PACKET_SIZE = 548
COPIED_FROM = dict(
    source_grip_state=dict(path='scripts/source_grip_state.py',
                           sha256='8ba82ffd5283c54ccee68f81d856d2eeb384d90c03bc8ed18d37a8751bd51326',
                           functions=['PHASES', 'infer_states', 'prepare_grip_bank']),
    source_tactile_curves=dict(path='scripts/source_tactile_curves.py',
                               sha256='2e48989235343b0b228ac46099aad1cb7c0c40c0e414f7fe97023cf19f92f94f',
                               functions=['_active_hysteresis', 'mapped_activity', 'source_curve_bank']),
    workflow_recorded_perception=dict(path='scripts/workflow_recorded_perception.py',
                                      sha256='a9f374aa74a104f7bd42ac5b24229365abc862d4305b1314c0c3b5a49c8e511a',
                                      functions=['raw_glove']))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- calibration
def calibration_path(segment):
    """The recording calibration 04 reads (data/ego/raw/sessions/<recording>/calibration.json).

    Falls back to the segment's own session copy when the raw-session copy does not exist."""
    primary = _data_root.data_workspace() / 'data/ego/raw/sessions' / segment.recording_id / 'calibration.json'
    local = Path(segment.session) / 'calibration.json'
    return primary if primary.is_file() else (local if local.is_file() else None)


def delivered_rest_baseline(segment):
    """(touch_pressure_baseline dict, legacy 54-ch touch_baseline, entry) from the 01 delivery port touch.restBaseline,
    which 01 only delivers when the recording calibration has no baseline (provenance e.g. 'inferred'); else None.
    The file's sha256 must match the delivery."""
    import hashlib
    manifest = _data_root.data_workspace() / 'outputs/toporetarget-human-pilot-20261026/viewer/computed' / segment.key / 'manifest-01-delivery.json'
    if not manifest.is_file():
        return None
    entry = ((json.loads(manifest.read_text(encoding='utf-8')).get('ports') or {}).get('touch') or {}).get('restBaseline')
    if not entry:
        return None
    path = _data_root.join(ROOT, entry['path'])
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
        raise ValueError('01 touch.restBaseline file differs from the delivery')
    value = json.loads(path.read_text(encoding='utf-8'))
    return value['touch_pressure_baseline'], value.get('touch_baseline'), entry


def load_calibration(path, segment=None):
    """touch_sites (id/finger/role/bytes) and the 23x20 rest baseline, validated as in 04. When the recording
    calibration has no baseline and `segment` is given, the 01 delivered touch.restBaseline is used and marked
    (baselineProvenance, restBaselineSha256) so results can record it."""
    calibration = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    sites = calibration.get('touch_sites')
    grid = (calibration.get('touch_pressure_baseline') or {}).get('grid')
    if grid is None and segment is not None:
        delivered = delivered_rest_baseline(segment)
        if delivered:
            pressure, legacy, entry = delivered
            calibration['touch_pressure_baseline'] = pressure
            if calibration.get('touch_baseline') is None and legacy is not None:
                calibration['touch_baseline'] = legacy
            calibration.update(baselineProvenance=entry.get('provenance') or 'delivered',
                               restBaselineSha256=entry.get('contentSha256') or entry['sha256'])
            grid = pressure.get('grid')
    if grid is None or np.asarray(grid).shape != (23, 20):
        raise ValueError('Recording calibration has no 23x20 touch_pressure_baseline')
    return calibration       # touch_sites are no longer read (2026-11-30: blocks come from the glove map)


def site_bytes(calibration):
    """(5, 3) list of packet byte indices per finger site, from touch_sites (role 'touch' only)."""
    sites = {s['id']: s for s in calibration['touch_sites']}
    out = []
    for name in FINGERS:
        row = []
        for region in range(3):
            site = sites[f'{name}_{region + 1}']
            if site.get('role') != 'touch':
                raise ValueError(f'{site["id"]} is not a touch site')
            b = np.asarray(site['bytes'], int)
            if not len(b) or np.any(b < 6) or np.any(b - 6 >= 460):
                raise ValueError('Original tactile byte binding differs')
            row.append(b)
        out.append(row)
    return out


# ----------------------------------------------------------------------------- packets
# read_packets (glove.bin) was removed 2026-11-29: 03 reads only the 01 delivery (touch.legacyChannels, touch.cells,
# handSamples.emf); see delivered_packets.


def receipt_dedupe(times):
    """prepare_grip_bank: batch-received packets share one host receipt; keep the last of each."""
    times = np.asarray(times, float)
    if not len(times):
        return np.zeros(0, int)
    if np.any(np.diff(times) < 0):
        raise ValueError('Ordered original tactile receipts required')
    return np.r_[np.flatnonzero(np.diff(times) != 0), len(times) - 1]


def segment_floor(times, packets):
    """(460,) per-byte lowest sustained level of the window (min of the hand03_touch_fast centred rolling median)."""
    from hand03_touch_fast import BASELINE_S, centred_median
    return centred_median(np.asarray(times, float), np.asarray(packets, float)[:, 6:466], BASELINE_S).min(axis=0)


def site_counts(packets, calibration, floor=None):
    """(n, 5, 3) per-site counts: max over the site's bytes of max(byte - baseline[byte-6], 0).

    baseline = calibration rest grid, raised to the segment floor (segment_floor) when one is given."""
    packet = np.asarray(packets, float)
    baseline = np.asarray(calibration['touch_pressure_baseline']['grid'], float).ravel()
    if floor is not None:
        baseline = np.maximum(baseline, np.asarray(floor, float))
    regions = np.zeros((len(packet), 5, 3))
    for f, row in enumerate(site_bytes(calibration)):
        for region, byte_ids in enumerate(row):
            regions[:, f, region] = np.maximum(packet[:, byte_ids] - baseline[byte_ids - 6], 0).max(axis=1)
    return regions


def site_near_saturation(packets, calibration):
    """(n, 5, 3) bool: any raw byte of the site >= 250."""
    packet = np.asarray(packets)
    return np.stack([np.stack([packet[:, b].max(axis=1) >= NEAR_SATURATION_RAW for b in row], axis=1)
                     for row in site_bytes(calibration)], axis=1)


def near_saturation(packets, calibration):
    """(n, 5) bool: any raw byte of the finger's touch sites >= 250 (source_curve_bank rule)."""
    packet = np.asarray(packets)
    return np.stack([np.concatenate([packet[:, b] for b in row], axis=1).max(axis=1) >= NEAR_SATURATION_RAW
                     for row in site_bytes(calibration)], axis=1)


def causal_median(times, regions, window_s=MEDIAN_S):
    """80 ms causal median per site (the infer_states history window), then max over sites per finger."""
    times = np.asarray(times, float)
    out = np.zeros_like(np.asarray(regions, float))
    first = 0
    for i, stamp in enumerate(times):
        while times[first] < stamp - window_s:
            first += 1
        out[i] = np.median(regions[first:i + 1], axis=0)
    return out


# ----------------------------------------------------------------------------- copied 04 state logic
def _active_hysteresis(t, signal, valid, enter, leave, dwell=.08):
    # Verbatim copy of source_tactile_curves._active_hysteresis.
    active = False; pending = None; out = []
    for i, stamp in enumerate(t):
        if not valid[i] or i and stamp - t[i - 1] > .080: active = False; pending = None
        change = bool(signal[i] <= leave) if active else bool(signal[i] >= enter)
        if change and valid[i]:
            if pending is None: pending = stamp
            if stamp - pending >= dwell: active = not active; pending = None
        else: pending = None
        out.append(active and valid[i])
    return np.asarray(out, bool)


def infer_states(times, regions, aperture_m, *, selected=(0, 1), median_s=.080, dwell_s=.100):
    # Verbatim copy of source_grip_state.infer_states (fixed 8/4 counts on the selected pair).
    CONTACT_ENTRY_COUNT, CONTACT_EXIT_COUNT = PAIR_ENTRY_COUNT, PAIR_EXIT_COUNT
    times = np.asarray(times, float); regions = np.asarray(regions, float); aperture = np.asarray(aperture_m, float)
    if times.ndim != 1 or regions.shape != (len(times), 5, 3) or aperture.shape != times.shape:
        raise ValueError('Aligned times, five-finger three-region counts and EMF aperture required')
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0) or not np.isfinite(regions).all() or np.any(regions < 0):
        raise ValueError('Strict increasing receipt times and finite nonnegative counts required')
    history = deque(); phase = []; activity = []; patterns = []; confidence = []; active = False; pending = None
    peak = np.zeros(2); minimum_aperture = np.inf; released_once = False; hold_start = None
    for i, stamp in enumerate(times):
        if i and stamp-times[i-1]>.060:
            active=False;pending=None;hold_start=None;peak=np.zeros(2);minimum_aperture=np.inf
        history.append(i)
        while history and times[history[0]] < stamp - median_s: history.popleft()
        values = np.median(regions[list(history)], axis=0); finger = values.max(axis=1)
        pair = finger[list(selected)]; predicate = bool(np.any(pair <= CONTACT_EXIT_COUNT)) if active else bool(np.all(pair >= CONTACT_ENTRY_COUNT))
        if predicate:
            if pending is None: pending = stamp
            if stamp - pending >= dwell_s:
                active = not active; pending = None
                if active: peak = pair.copy(); minimum_aperture = aperture[i] if np.isfinite(aperture[i]) else np.inf; hold_start = stamp
                else: released_once = True; hold_start = None
        else: pending = None
        pattern = values / np.maximum(values.sum(axis=1, keepdims=True), 1e-9)
        if active:
            peak = np.maximum(peak, pair)
            if np.isfinite(aperture[i]): minimum_aperture = min(minimum_aperture, aperture[i])
            ids = np.flatnonzero((times[:i+1] >= stamp - .25))
            past = np.asarray(activity + [finger.tolist()])[ids][:, list(selected)]
            cv = np.std(past, axis=0) / np.maximum(np.mean(past, axis=0), 8.)
            old = max(0, int(np.searchsorted(times, stamp - .20)))
            previous = np.asarray(activity[old])[list(selected)] if old < len(activity) else pair
            relative_slope = np.max(np.abs(pair - previous) / np.maximum(peak, 8.)) / max(stamp - times[old], .016)
            opened = bool(np.isfinite(aperture[i]) and aperture[i] > minimum_aperture + .001)
            decreasing = bool(np.all(pair < .80 * np.maximum(peak, 8.)) and np.mean(pair - previous) < 0)
            stable_aperture = np.isfinite(aperture[ids]).sum() >= 2 and np.nanstd(aperture[ids]) < .0015
            stable = bool(stamp - hold_start >= .20 and np.max(cv) < .15 and relative_slope < .35 and stable_aperture)
            pattern_step = float(np.abs(pattern[list(selected)] - np.asarray(patterns[-1])[list(selected)]).sum()) if patterns else 0.
            if decreasing and (opened or np.all(pair < .5 * np.maximum(peak, 8.))): mode = 'unloading'
            elif stable and pattern_step > .18: mode = 'slip_candidate'
            elif stable: mode = 'holding'
            else: mode = 'loading'
            score = .85 if mode == 'holding' else .65
        else:
            mode = 'released' if released_once else 'touch' if np.all(pair >= CONTACT_ENTRY_COUNT) else 'approach'
            score = .7 if released_once else .4
        phase.append(PHASES.index(mode)); activity.append(finger.tolist()); patterns.append(pattern.tolist()); confidence.append(score)
    return dict(phase=np.asarray(phase, np.int8), activity_counts=np.asarray(activity), region_pattern=np.asarray(patterns), confidence=np.asarray(confidence))


def contact_hysteresis(times, signal, enter, leave):
    """hand03_touch_fast.hysteresis (exit also at .25 x the current contact peak) as a bool array."""
    from hand03_touch_fast import hysteresis
    return hysteresis(np.asarray(times, float), signal, np.ones(len(times), bool), enter, leave, dwell=DWELL_S) == 1


def finger_contact(times, raw_finger, filtered_finger):
    """Per-finger P95 thresholds (source_curve_bank) and the v2 release-aware hysteresis with a 100 ms dwell.

    P95 is taken over the window's unfiltered finger counts (as source_curve_bank); the hysteresis
    runs on the 80 ms centred median finger signal."""
    peaks = np.quantile(raw_finger, .95, axis=0)
    enter = np.maximum(8., .12 * peaks); leave = np.maximum(4., .06 * peaks); quiet = np.maximum(4., .06 * peaks)
    active = np.column_stack([contact_hysteresis(times, filtered_finger[:, f], enter[f], leave[f]) for f in range(5)])
    return active, dict(p95=peaks, enter=enter, leave=leave, quiet=quiet, reliable=peaks >= RELIABLE_P95)


# ----------------------------------------------------------------------------- 03 frames
def glove_map(recording_id, calibration):
    """(body, info) of the 01 glove touch map (hand03_glove_map.resolve: bound map, else the legacy map of the calibration)."""
    from hand03_glove_map_read import resolve
    return resolve(recording_id, calibration)


def compute(times, packets, emf, frame_times, offsets, rest, lay, interval, *, selected=(0, 1)):
    """Contact on decoded packets with the shared 03 contact core (hand03_contact). Returns (result arrays on the
    frames, stream, summary). The finger signal is the glove-map region amplitude above the recording rest."""
    import hand03_contact as hc
    times = np.asarray(times, float); packets = np.asarray(packets, np.uint8)
    keep = receipt_dedupe(times)
    t0 = times[keep]; packet = packets[keep]; sensors = np.asarray(emf, float)[keep]
    i0 = max(int(np.searchsorted(t0, interval[0] + 1e-9, side='right')) - 1, 0)   # last receipt at / before the start
    t0, packet, sensors = t0[i0:], packet[i0:], sensors[i0:]
    if len(t0) < 2:
        raise ValueError('Fewer than two distinct tactile receipts in the segment')
    offsets = [int(o) for o in offsets]
    core = hc.contact(hc.DEFAULT_METHOD, t0, packet[:, offsets], offsets, rest, lay, interval)
    t = core['t']; R = core['region']; B = core['block']
    names = ('thumb', 'index', 'middle', 'ring', 'little')
    fin = [R.get(r, dict(has=False)) for r in names]
    n = len(t)
    amp = np.column_stack([x['amp'] if x['has'] else np.zeros(n) for x in fin])
    state = np.column_stack([x['state'] if x['has'] else np.full(n, -1, np.int8) for x in fin])
    pconf = np.column_stack([x['p'] if x['has'] else np.zeros(n) for x in fin])
    sat = np.column_stack([x['sat'] if x['has'] else np.zeros(n, bool) for x in fin])
    # grasp phase heuristic (infer_states): per finger the distal / middle / proximal block amplitudes
    regions3 = np.zeros((n, 5, 3))
    for b in lay['blocks']:
        if b['finger'] in names and b['region'] == b['finger'] and B[b['id']]['has']:
            k = ('distal', 'middle', 'proximal').index(b['segment']) if b['segment'] in ('distal', 'middle', 'proximal') else 2
            f = names.index(b['finger'])
            regions3[:, f, k] = np.maximum(regions3[:, f, k], np.maximum(B[b['id']]['amp'], 0))
    aperture = np.linalg.norm(sensors[:, selected[0]] - sensors[:, selected[1]], axis=1)
    phase_state = infer_states(t, regions3, aperture, selected=selected)
    safe, valid = hc.at_frames(t, frame_times, FRAME_MAX_AGE_S)
    contact = (state[safe] == 1) & valid[:, None]
    blocks = lay['blocks']
    bs = [B[b['id']] for b in blocks]
    nf = len(safe)

    def pf(a, fill, dtype):
        out = np.asarray(a)[safe].astype(dtype); out[~valid] = fill; return out
    site_state = np.column_stack([pf(x['state'], -1, np.int8) if x['has'] else np.full(nf, -1, np.int8) for x in bs])
    # contact_active = certain contact only (state 1); state -1 is uncertain and carries no constraint downstream
    result = dict(counts=np.where(valid[:, None], amp[safe], np.nan), valid=valid, contact_active=contact,
                  contact_state=np.where(valid[:, None], state[safe], -1).astype(np.int8),
                  contact_confidence=np.where(valid[:, None], pconf[safe], 0.),
                  near_saturation=sat[safe] & valid[:, None],
                  hand_aperture_phase=np.where(valid, phase_state['phase'][safe], PHASES.index('unknown')).astype(np.int8),
                  grasp_active=contact[:, 0] & (contact.sum(axis=1) >= 2), receipt_time_s=np.where(valid, t[safe], np.nan),
                  enter_counts=np.array([x.get('enter', np.nan) for x in fin]), leave_counts=np.array([x.get('exit', np.nan) for x in fin]),
                  phase_names=list(PHASES),
                  site_ids=[b['id'] for b in blocks], site_finger=[b['finger'] for b in blocks],
                  site_segment=[b['segment'] for b in blocks], site_face=[b['face'] for b in blocks],
                  site_layout_sha=lay['layoutSha256'],
                  site_counts=np.column_stack([pf(x['amp'], np.nan, np.float32) if x['has'] else np.full(nf, np.nan, np.float32) for x in bs]),
                  site_contact=site_state == 1, site_contact_state=site_state,
                  site_intensity=np.column_stack([pf(x['p'], 0., np.float32) if x['has'] else np.zeros(nf, np.float32) for x in bs]),
                  site_near_saturation=np.column_stack([pf(x['sat'], False, bool) if x['has'] else np.zeros(nf, bool) for x in bs]))
    stream = dict(time_s=t, finger_counts=amp, contact_state=state, confidence=pconf, near_saturation=sat,
                  hand_aperture_phase=phase_state['phase'], aperture_m=aperture)
    summary = dict(packets=int(len(times)), distinctReceipts=int(n), matchedFrames=int(valid.sum()), frames=int(nf),
                   p95Counts={FINGERS[i]: x.get('p95') for i, x in enumerate(fin)},
                   enterCounts={FINGERS[i]: x.get('enter') for i, x in enumerate(fin)},
                   exitCounts={FINGERS[i]: x.get('exit') for i, x in enumerate(fin)},
                   restNoise={FINGERS[i]: x.get('sigma') for i, x in enumerate(fin)},
                   startVerdicts={FINGERS[i]: x.get('verdict') for i, x in enumerate(fin) if x.get('verdict')},
                   contactSpans=[dict(finger=FINGERS[i], onsetS=round(sp['onsetS'], 3), confirmS=round(sp['confirmS'], 3),
                                      endS=round(sp['endS'], 3), flag=sp['flag'], startVerdict=sp['verdict'])
                                 for i, x in enumerate(fin) if x['has'] for sp in x['spans']],
                   apertureValidReceipts=int(np.isfinite(aperture).sum()),
                   sites=dict(count=len(blocks), layoutSha256=lay['layoutSha256'], uncovered=lay['uncovered']))
    return result, stream, summary


def rules():
    import hand03_contact as hc
    return dict(name=RULES, version=VERSION, contact=hc.rules(), fingers=list(FINGERS),
                fingerSignal='glove-map region amplitude above the recording rest (hand03_contact), 80 ms centred median',
                handAperturePhase='source_grip_state.infer_states verbatim on the distal / middle / proximal block amplitudes of '
                                  'each finger (fixed 8/4 pair counts); a heuristic, NOT a hold state',
                graspActive='>= 2 fingers in contact including the thumb', contactConfidence='SNR confidence p (hand03_contact)',
                frameAlignment=f'latest receipt at or before alignedSessionTimeS, at most {FRAME_MAX_AGE_S} s old',
                countsConvertedToN=False, touchSites='not read (blocks come from the glove map)',
                downstreamUse='Downstream use: only state 1 (certain contact) and 0 (certain none) are hard constraints; -1 (uncertain) carries no contact constraint; contact constraints are weighted by the per-frame contact probability (*_contact_confidence, the SNR confidence of the contact method).', contactMethod=hc.DEFAULT_METHOD)


# ----------------------------------------------------------------------------- operator touch map
def touch_map_path(recording_id):
    return MAP_DIR / f'{recording_id}.json'




def _map_sites(value, recording_id, calibration):
    """Validated touch_sites (id/finger/role/bytes) from an ego-03-touch-map-v1 document."""
    if not isinstance(value, dict) or value.get('schema') != MAP_SCHEMA:
        raise ValueError(f'schema is not {MAP_SCHEMA}')
    if value.get('recordingId') not in (None, recording_id):
        raise ValueError('map belongs to another recording')
    rows = value.get('sites')
    if not isinstance(rows, list) or not rows:
        raise ValueError('map has no sites')
    allowed = set(TOUCH_IDS) | {s['id'] for s in calibration['touch_sites']}
    sites, seen, used = [], set(), {}
    for row in rows:
        sid = row.get('id') if isinstance(row, dict) else None
        if sid not in allowed or sid in seen:
            raise ValueError(f'unknown or repeated site {sid!r}')
        seen.add(sid)
        role = row.get('role', 'touch')
        finger = row.get('finger', sid.split('_')[0])
        if role not in ('touch', 'bend') or finger != sid.split('_')[0] or finger not in FINGERS:
            raise ValueError(f'{sid}: finger/role differ from the site id')
        if sid in TOUCH_IDS and role != 'touch':
            raise ValueError(f'{sid} must stay a touch site')
        cells = row.get('cells')
        if cells is None:
            cells = [[(int(b) - 6) // 20, (int(b) - 6) % 20] for b in row.get('bytes') or []]
        if not isinstance(cells, list) or not cells:
            raise ValueError(f'{sid}: no cells')
        bytes_ = []
        for cell in cells:
            if (not isinstance(cell, (list, tuple)) or len(cell) != 2
                    or not all(isinstance(v, int) and not isinstance(v, bool) for v in cell)
                    or not (0 <= cell[0] < 23 and 0 <= cell[1] < 20)):
                raise ValueError(f'{sid}: invalid cell {cell!r}')
            b = 6 + cell[0] * 20 + cell[1]
            if b in used:
                raise ValueError(f'cell {list(cell)} is assigned to both {used[b]} and {sid}')
            used[b] = sid
            bytes_.append(b)
        if row.get('bytes') is not None and sorted(int(b) for b in row['bytes']) != sorted(bytes_):
            raise ValueError(f'{sid}: bytes disagree with cells')
        sites.append(dict(id=sid, finger=finger, role=role, bytes=sorted(bytes_)))
    missing = [i for i in TOUCH_IDS if i not in seen]
    if missing:
        raise ValueError('map lacks touch sites ' + ', '.join(missing))
    # A bend channel left out of the map keeps its calibration bytes unless the map took them.
    for site in calibration['touch_sites']:
        if site['id'] not in seen and site.get('role') == 'bend':
            if any(int(b) in used for b in site['bytes']):
                raise ValueError(f'map cells overlap the unedited bend channel {site["id"]}')
            sites.append(dict(site))
    return sites


def apply_touch_map(recording_id, calibration, map_dir=None):
    """(calibration to use, map info). Without a map file the calibration is returned unchanged."""
    path = (Path(map_dir) if map_dir else MAP_DIR) / f'{recording_id}.json'
    rel = _data_root.rel(path, ROOT).as_posix() if _data_root.within(path, ROOT) else str(path)
    if not path.is_file():
        return calibration, dict(status='absent', path=rel, touchMapSha256=None, fileSha256=None)
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    try:
        value = json.loads(data.decode('utf-8'))
        sites = _map_sites(value, recording_id, calibration)
    except (ValueError, TypeError, KeyError, AttributeError, UnicodeDecodeError) as error:
        return calibration, dict(status='rejected', path=rel, touchMapSha256=None, fileSha256=digest,
                                 reason=str(error), fallback='recording calibration touch_sites')
    edited = dict(calibration, touch_sites=sites, touch_sites_source='operator_edited_03_touch_map')
    surface = value.get('surface') or {}
    return edited, dict(status='applied', path=rel, touchMapSha256=digest, fileSha256=digest,
                        version=value.get('version'), parentSha256=value.get('parentSha256'),
                        mapStatus=value.get('status'), updatedAt=value.get('updatedAt'),
                        surfaceModel=surface.get('model'),
                        surfaceFaces={k: list(v) for k, v in (surface.get('faces') or {}).items()},
                        surfaceFacesPerSite={k: len(v) for k, v in (surface.get('faces') or {}).items()})


def touch_regions(sites, map_info):
    """Receipt block: the sites in effect with their grid cells/bytes and painted hand-surface faces."""
    faces = map_info.get('surfaceFaces') or {}
    return dict(touchMapSha256=map_info.get('touchMapSha256'), surfaceModel=map_info.get('surfaceModel'),
                sites=[dict(row, surfaceFaces=list(faces.get(row['id']) or [])) for row in _cells(sites)])


def _cells(sites):
    return [dict(id=s['id'], finger=s['finger'], role=s['role'], bytes=[int(b) for b in s['bytes']],
                 cells=[[(int(b) - 6) // 20, (int(b) - 6) % 20] for b in s['bytes']]) for s in sites]


def trace_document(seg_key, recording_id, info, stream, frames=None):
    """hand03-touch-trace.json (ego-03-touch-trace-v2, read only): contact curves of the segment receipts; the page's
    calibration check adds handCameraCalibration."""
    doc = dict(schema=TRACE_SCHEMA, seg=seg_key, recordingId=recording_id, rules=info.get('ruleSet'),
               touchMap=info.get('touchMap'), siteLayout=info.get('siteLayout'),
               thresholds=dict(fingers=list(FINGERS), p95=[info['p95Counts'][f] for f in FINGERS],
                               enter=[info['enterCounts'][f] for f in FINGERS], exit=[info['exitCounts'][f] for f in FINGERS],
                               restNoise=[info['restNoise'][f] for f in FINGERS]),
               contactSpans=info.get('contactSpans'), phaseNames=list(PHASES),
               receipts=dict(timeS=np.round(stream['time_s'], 4).tolist(),
                             fingerCounts=np.round(stream['finger_counts'], 2).tolist(),
                             contactState=np.asarray(stream['contact_state'], int).tolist(),
                             confidence=np.round(stream['confidence'], 3).tolist(),
                             phase=np.asarray(stream['hand_aperture_phase'], int).tolist(),
                             nearSat=np.asarray(stream['near_saturation'], int).tolist()))
    if frames is not None:
        doc['frames'] = dict(timeS=np.round(np.asarray(frames['time_s'], float), 4).tolist(),
                             localJoints=np.round(np.nan_to_num(np.asarray(frames['local'], float)), 4).tolist(),
                             valid=np.asarray(frames['valid'], bool).tolist())
    return doc


def delivered_packets(manifest, interval):
    """(times, packets (n, 548) uint8, emf (n, 5, 3) m, clock, fields, cells_residual_source) from the 01 delivery,
    never glove.bin: contact bytes from touch.legacyChannels (the 54 probe channels, placed at their packet bytes),
    EMF from handSamples.emf on the same receipts, and touch.cells (when delivered) for every other cell of the 23 x 20
    grid: the finger signal is the max over the whole glove-map finger region, which spans cells outside the probe
    channels. Without touch.cells only the probe channels are known (stated in deliveryFields).
    The tactile window and clock mapping follow the interval as read_packets did."""
    import hand03_glove_inputs as gi
    from ego_hand.clock import map_touch_time
    alignment = interval.get('alignment') or {}
    start, end = alignment.get('tactileWindowS') or (interval['startS'], interval['endS'])
    # Glove clock: 01's delivered touch.clockAlignment (applied / post_hoc / station_default / none) when present,
    # else the interval's tactile clock as before (recordings delivered without the field). Shared with the 03 fast
    # tactile method, touchAtlas and the EMF of the hand fit (hand03_glove_inputs.glove_clock).
    clock = gi.glove_clock(manifest, fallback=alignment.get('tactileClock'), window=(start, end))
    delivered, timing = clock['entry'], clock['timing']
    applied = clock['mode'] == 'map'
    offset_s = clock['offsetS']
    lo, hi = (timing['taskRangeS'] if applied else (start - 5. - offset_s, end + 5. - offset_s))
    # touch.legacyChannels, handSamples.emf and touch.cells hold the same glove receipts in the same order (01 writes
    # them from one decode); several receipts share a host time, so they are aligned by position, not by time.
    t, raw, offsets, _ = gi.legacy_channels(manifest, lo, hi)
    te, emf, _, _ = gi.emf(manifest, lo, hi)
    if len(te) != len(t) or not np.array_equal(te, t):
        raise ValueError('01 handSamples.emf 与 touch.legacyChannels 的接收不一一对应')
    fields = ['touch.legacyChannels', 'handSamples.emf']
    cells = None
    if gi.has(manifest, 'touch.cells'):
        tc, cc, _, _ = gi.cells(manifest, lo, hi)
        if len(tc) != len(t) or not np.array_equal(tc, t):
            raise ValueError('01 touch.cells 与 touch.legacyChannels 的接收不一一对应')
        cells = cc
        fields.append('touch.cells')
    mapped = gi.align_times(t, clock)
    keep = (mapped >= start) & (mapped < end) & ((t >= lo) & (t < hi) if applied else True)
    mapped, raw, emf = mapped[keep], raw[keep], emf[keep]
    cells = cells[keep] if cells is not None else None
    packets = np.zeros((len(mapped), PACKET_SIZE), np.uint8)
    if cells is not None:           # the glove-map finger regions span cells beyond the 54 probe channels
        packets[:, 6:466] = cells
    packets[:, offsets] = raw       # probe channels (identical to those cells; touch.legacyChannels)
    clock = dict(status=(delivered or timing).get('status', 'not_requested'), windowS=[float(start), float(end)],
                 mapping='map_touch_time' if applied else 'station_offset' if offset_s else 'host_receipt_identity',
                 source='01 touch.clockAlignment' if delivered else '01 delivery fields',
                 clockAlignmentSha256=(delivered or {}).get('sha256'))
    return mapped, packets, emf, clock, fields, cells


def segment_touch(segment, interval, frames, check=lambda: None, manifest=None):
    """03 tactile for the frames (alignedSessionTimeS, else time_s). Returns (result, info) or (None, info).
    Reads only the 01 delivery (touch.legacyChannels, handSamples.emf, touch.cells), never glove.bin."""
    path = calibration_path(segment)
    if path is None:
        return None, dict(status='calibration_missing', rules=RULES)
    try:
        calibration = load_calibration(path, segment)
    except (ValueError, KeyError) as error:
        return None, dict(status='calibration_unusable', reason=str(error), calibrationPath=str(path), rules=RULES)
    if manifest is None:
        return None, dict(status='no_01_delivery', rules=RULES)
    try:
        times, packets, emf, clock, fields, cells = delivered_packets(manifest, interval)
    except ValueError as error:      # a missing / mismatching 01 field
        return None, dict(status='delivery_field_missing', reason=str(error), rules=RULES)
    check()
    if len(times) < 2:
        return None, dict(status='touch_samples_unavailable', samples=int(len(times)), rules=RULES)
    q = [float(f.get('alignedSessionTimeS', f['time_s'])) for f in frames]
    import hand03_contact as hc
    from hand03_glove_map_read import MapUnavailable, for_segment
    side = str(((manifest.get('ports') or {}).get('handSamples') or {}).get('side') or '').lower() or None
    try:
        body, glove = for_segment(segment, side=side)
    except MapUnavailable as error:
        return None, dict(status='glove_map_unavailable', reason=str(error), rules=RULES)   # recording has no map at all
    W = body.pop('_weights')
    lay = hc.layout(body, W)
    rest = hc.recording_rest(manifest, np.asarray(calibration['touch_pressure_baseline']['grid'], float).ravel(), lay)
    import hand03_glove_inputs as gi
    offsets = list(range(6, 466)) if cells is not None else gi.legacy_channels(manifest, 0., 0.)[2]
    seg_start = float(manifest.get('startS', interval['startS']))
    result, stream, summary = compute(times, packets, emf, q, offsets, rest, lay, (seg_start, float(manifest.get('endS', interval['endS']))))
    summary['fingerSignal'] = ('glove-map finger region amplitude above the recording rest (touch.cells)' if cells is not None else
                               'glove-map finger region amplitude above the recording rest, probe channels only (no touch.cells)')
    summary['deliveryFields'] = fields
    result['stream'] = stream
    local = Path(segment.session) / 'calibration.json'
    info = dict(status='ready', source='hand03_touch_glove_packets', rules=RULES,
                baselineProvenance=calibration.get('baselineProvenance') or 'calibration',
                clockAlignmentSha256=clock.get('clockAlignmentSha256'), gloveClock=clock,
                restBaselineSha256=calibration.get('restBaselineSha256'),
                calibrationPath=_data_root.rel(path, ROOT).as_posix() if _data_root.within(path, ROOT) else str(path),
                calibrationSha256=_sha(path),
                sessionCalibrationPath=str(local) if local.is_file() else None,
                sessionCalibrationSha256=_sha(local) if local.is_file() else None,
                touchMap={k: v for k, v in glove.items() if k != 'weightRegions'}, touchMapSha256=glove['sha256'],
                touchWeightsSha256=glove['weightsSha256'], touchWeightRegions=glove['weightRegions'], handSide=side,
                siteLayout={k: v for k, v in lay.items() if k != 'blocks'} | dict(
                    blocks=[{k: v for k, v in b.items() if k != 'manoFaces'} for b in lay['blocks']]),
                siteBlocks=lay['blocks'],
                rest={k: rest[k] for k in ('source', 'receipts', 'quietReceipts', 'spanS', 'quietFrac', 'restBaselineGridSha256')},
                baselineSource=(calibration.get('touch_pressure_baseline') or {}).get('source'),
                clock=clock, handAperturePhaseNames=list(PHASES), ruleSet=rules(), **summary)
    return result, info
