"""Cached tactile response candidates and separate human review decisions.

No physical grasp, object identity, exposure alignment or training label is inferred.
Raw decoding, baseline parameters and anatomical regions reuse existing project code.
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from ego_capture.contact_calibration import POSTHOC_REVIEW, REVIEW, map_touch_time, move_between_camera_axes, review_camera_axes
# 2026-12-01: the one per-recording glove <-> video time model (capture-time review / accepted post-hoc / station)
from ego_capture.time_model import CHOICE_FILE as TIME_MODEL_CHOICE, timing_for_recording
from visuotactile.storage import is_paused, paused_ranges
from transparent_capture.contact_events import DECLARED_PARAMETERS
from transparent_capture.glove_stream import pressure_series

from ego_capture.review_padding import observed_tactile_runs, detector_revision

VERSION = 'tactile-event-review-v2'
BASE = _data_root.data_workspace() / 'outputs/retarget-timeline-20261017/event-reviews'
LAYOUT = ROOT / 'configs/glove-tactile-layout-v1.json'
MAX_GAP_S = .1
MIN_HOLD_S = .15
MAX_REVIEW_FRAME_DISTANCE_S = .15


def read(path, default=None):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else default


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.{threading.get_ident()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=True, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def stream_name(hand):
    if hand not in ('left', 'right'):
        raise ValueError('无效的事件手侧')
    return 'glove_right' if hand == 'right' else 'glove'


def fingerprint(directory, hand='left'):
    stream = stream_name(hand)
    names = ['metadata.json', stream + '.bin', stream + '-reads.csv', 'calibration.json',
             'derived/paired_frames.jsonl']
    if hand == 'left' and any((directory / name).is_file() for name in (REVIEW, POSTHOC_REVIEW, TIME_MODEL_CHOICE)):
        names += [REVIEW, POSTHOC_REVIEW, TIME_MODEL_CHOICE, 'derived/exo-session.json', 'derived/qr-sync.json', 'derived/qr-auto-sync.json']
    facts = {name: [p.stat().st_size, p.stat().st_mtime_ns] if (p := directory / name).exists()
             else None for name in names}
    algorithm_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    facts['algorithm_sha256'] = detector_revision(algorithm_sha) if hand == 'left' else algorithm_sha
    if hand == 'left':
        facts['layout_sha256'] = hashlib.sha256(LAYOUT.read_bytes()).hexdigest()
    else:
        facts['hand'] = hand
    facts['parameters'] = DECLARED_PARAMETERS
    return hashlib.sha256(json.dumps(facts, sort_keys=True).encode()).hexdigest()


def episodes(times, values, valid, threshold=8, debounce=3, min_hold_s=0):
    """Return onset brackets and censored episodes; gaps never become releases."""
    output, opened, start, run, previous = [], None, None, 0, None
    continuous_previous = False
    pending_censored = False
    for i, (stamp, value, known) in enumerate(zip(times, values, valid)):
        gap = previous is not None and stamp is not None and stamp - previous > MAX_GAP_S
        if stamp is None or not known or gap:
            if opened is not None:
                output.append(dict(start=opened, end=None, last=i-1, end_reason='missing_observation'))
            opened, start, run = None, None, 0
            previous = stamp
            continuous_previous = False
            # Restart on the next sample; never span a missing interval.
            continue
        active = bool(value >= threshold)
        target = active != (opened is not None)
        if not target:
            run, start = 0, None
        else:
            if not run:
                start = i
                pending_censored = not continuous_previous
            run += 1
            if run >= debounce and stamp - times[start] >= min_hold_s:
                if active:
                    opened = dict(index=start, available_index=i,
                                  left_censored=pending_censored,
                                  bracket_s=[None if pending_censored else times[max(0, start-1)], times[start]])
                else:
                    output.append(dict(start=opened, end=dict(index=start, available_index=i,
                                       bracket_s=[times[max(0, start-1)], times[start]]), last=i,
                                       end_reason='response_below_threshold'))
                    opened = None
                run, start = 0, None
        previous = stamp
        continuous_previous = True
    if opened is not None:
        output.append(dict(start=opened, end=None, last=len(times)-1, end_reason='session_end'))
    return output


def compute(directory, progress=lambda *args: None, *, base=BASE, hand='left'):
    stream = stream_name(hand)
    if hand == 'right':
        base = base.with_name(base.name + '-right')
    progress('decode', 0, 3)
    meta = read(directory / 'metadata.json')
    if meta.get('status') == 'recording':
        raise ValueError('Wait until the recording has been saved')
    source_revision = fingerprint(directory, hand)
    series = pressure_series(directory, stream + '.bin')
    if not series.accepted:
        raise ValueError('No accepted tactile samples; contact remains unknown')
    if hand == 'right' and set(series.hand_side) != {0}:
        raise ValueError('右手原始数据的手侧标识不一致')
    grids = series.grids.astype(np.int16)
    window = DECLARED_PARAMETERS['baseline_window_frames']
    pauses = paused_ranges(meta) if meta.get('excludedRanges') or meta.get('pauseStartedAtS') is not None else []
    if pauses:
        origin = meta['start_mono_ns']
        active = [i for i, stamp in enumerate(series.host_mono_ns)
                  if stamp is not None and not is_paused((stamp-origin) / 1e9, pauses)]
        seed = active[:window]
    else:
        seed = list(range(min(window, len(grids))))
    calibration = read(directory / 'calibration.json', {})
    baseline_key = 'touch_pressure_baseline_right' if hand == 'right' else 'touch_pressure_baseline'
    baseline_record = calibration.get(baseline_key) or {}
    baseline = np.asarray(baseline_record.get('grid', []), dtype=float)
    saved_baseline = bool(baseline.shape == grids.shape[1:] and np.isfinite(baseline).all())
    if not saved_baseline:
        if not seed:
            raise ValueError('暂停区间之外没有触觉样本')
        baseline = grids[seed].min(axis=0)
    delta = np.maximum(grids - baseline, 0)
    origin = meta.get('start_mono_ns')
    times = [round((stamp-origin)/1e9, 6) if stamp is not None and origin is not None else None
             for stamp in series.host_mono_ns]
    if pauses:
        times = [stamp if stamp is not None and not is_paused(stamp, pauses) else None for stamp in times]
    raw_times = times
    if hand == 'left':
        timing, camera, _ = timing_for_recording(directory, meta)
    else:
        timing, camera = {'status': 'unverified_right_glove_clock'}, None
    applied = timing.get('status') == 'applied'
    host_axis, camera_axis = review_camera_axes(directory, meta, camera if applied else None)
    if applied:
        lo, hi = timing['taskRangeS']
        left, right = move_between_camera_axes(np.asarray([lo, hi]), host_axis, camera_axis)
        times = [map_touch_time(stamp, timing) if stamp is not None and lo <= stamp < hi else None
                 for stamp in raw_times]
        times = [float(stamp) if stamp is not None and left <= stamp < right else None for stamp in times]
    def review_time(stamp):
        return None if stamp is None else float(move_between_camera_axes(stamp, camera_axis, host_axis))
    seed_end = seed[-1] + 1 if seed else 0
    valid = [stamp is not None and (saved_baseline or i >= seed_end) for i, stamp in enumerate(times)]
    left = hand == 'left' and set(series.hand_side) == {1}
    regions = [r for r in read(LAYOUT)['regions'] if r.get('role') == 'touch'
               and r.get('state') == 'available' and left]
    groups = {}
    for region in regions:
        group = region['anatomy']
        groups.setdefault(group, []).extend((r, c) for r in region['rows'] for c in region['cols'])
    signals = {name: delta[:, [p[0] for p in cells], [p[1] for p in cells]].max(axis=1)
               for name, cells in groups.items()}
    # Unknown cells remain available for inspection without assigning them anatomy.
    all_score = delta.max(axis=(1, 2))
    threshold = DECLARED_PARAMETERS['delta_threshold_raw_counts']
    debounce = DECLARED_PARAMETERS['debounce_frames']
    progress('detect', 1, 3)
    pairs_file = directory / 'derived/paired_frames.jsonl'
    pairs = [json.loads(line) for line in pairs_file.read_text(encoding='utf-8').splitlines() if line.strip()] if pairs_file.exists() else []
    pair_host_times = np.array([p['t_s'] for p in pairs])
    pair_times = move_between_camera_axes(pair_host_times, host_axis, camera_axis)
    events, spans = [], []

    def event(kind, group, boundary, censored=False):
        i = boundary['index']; stamp = times[i]
        nearest = int(np.argmin(abs(pair_times-stamp))) if len(pair_times) and stamp is not None else None
        nearest_delta = round(float(pair_times[nearest]-stamp)*1000, 3) if nearest is not None else None
        if nearest_delta is not None and abs(nearest_delta) > MAX_REVIEW_FRAME_DISTANCE_S*1000:
            nearest = None
        association = 'manual_tactile_alignment' if applied else 'nearest_host_arrival_unverified_latency'
        event_id = f'{kind}:{group}:{i}'
        item = dict(id=event_id if hand == 'left' else 'right:' + event_id, hand=hand,
                    kind=kind, region=group, t_s=review_time(stamp),
                    tactile_frame_index=i, stream_sequence=int(series.stream_sequence[i]),
                    available_at_s=review_time(times[boundary['available_index']]),
                    onset_bracket_s=[review_time(t) for t in boundary['bracket_s']],
                    left_censored=censored, evidence_class='threshold_response_candidate',
                    paired_frame_index=nearest, camera_association=association,
                    camera_t_s=float(pair_host_times[nearest]) if nearest is not None else None,
                    camera_delta_ms=nearest_delta if nearest is not None else None,
                    nearest_camera_delta_ms=nearest_delta)
        if applied:
            item.update(raw_t_s=raw_times[i], aligned_t_s=stamp)
        if nearest is not None:
            item['image'], item['image1'] = pairs[nearest]['image'], pairs[nearest]['image1']
        events.append(item)
        return item

    def detect(group, signal, on, off, minimum=0):
        for interval in episodes(times, signal, valid, threshold if not minimum else 1, debounce, minimum):
            b = interval['start']; idx=b['index']
            # An initially active state or a restart after missing samples is left-censored.
            censored = b['left_censored']
            first = event(on, group, b, censored)
            final = event(off, group, interval['end']) if interval['end'] else None
            spans.append(dict(region=group, hand=hand, kind=on, start_s=first['t_s'],
                              end_s=final['t_s'] if final else None,
                              last_observed_s=review_time(times[interval['last']]), end_reason=interval['end_reason'],
                              left_censored=censored))

    detect('any_taxel', all_score, 'contact_on', 'contact_off')
    for name, signal in signals.items():
        detect(name, signal, 'region_on', 'region_off')
    if 'thumb' in signals and len(signals) > 1:
        opposition = ((signals['thumb'] >= threshold) &
                      np.any(np.stack([v >= threshold for k, v in signals.items() if k != 'thumb']), axis=0))
        detect('thumb_and_other_finger', opposition.astype(int), 'grasp_candidate', 'release_candidate', MIN_HOLD_S)
    events.sort(key=lambda x: (x['t_s'] if x['t_s'] is not None else float('inf'), x['id']))
    stride = max(1, len(times)//1800)
    samples = [dict(t_s=review_time(times[i]), peak=float(all_score[i]), known=valid[i],
                    fingers={k: float(v[i]) for k,v in signals.items()}) for i in range(0, len(times), stride)
               if not applied or times[i] is not None]
    report = dict(schema=VERSION, session=directory.name, hand=hand, source_revision=source_revision,
                  duration_s=meta.get('duration_s'), parameters=dict(DECLARED_PARAMETERS,
                  max_gap_s=MAX_GAP_S, grasp_cocontact_hold_s=MIN_HOLD_S,
                  max_review_frame_distance_s=MAX_REVIEW_FRAME_DISTANCE_S,
                  aggregation='max_over_cells_then_debounce_per_region'),
                  hand_side_values=sorted(set(int(x) for x in series.hand_side)),
                  anatomical_mapping_available=left,
                  baseline_source='recorded_rest_grid' if saved_baseline else 'initial_window_minimum_unverified_rest',
                  timing=dict(basis='manual_tactile_alignment' if applied else 'host_monotonic_arrival_minus_session_start',
                              tactile_alignment=timing, exposure_offset_s=None,
                              cross_sensor_uncertainty_ms=None, qualified_for_precise_training=False),
                  inference=dict(grasp=('thumb and another mapped touch region active together; no object motion proof' if left
                                        else 'unavailable; no side-specific anatomical map'),
                                 release='end of sustained co-contact; not proof of physical release'),
                  frames=series.accepted, camera_review_frames=len(pairs), samples=samples, events=events,
                  intervals=spans, observed_tactile_runs=observed_tactile_runs(times, valid, review_time, MAX_GAP_S),
                  summary={k:sum(e['kind']==k for e in events) for k in
                  ['contact_on','contact_off','region_on','region_off','grasp_candidate','release_candidate']},
                  limitations=['Baseline does not establish current wearing calibration.',
                               ('Touch timing is estimated between two reviewed contact anchors.' if applied
                                else 'Camera association uses host arrival; exposure latency is unknown.'),
                               'Initial contact, missing data and ongoing contact at the end are censored.',
                               'Human decisions do not calibrate timing or establish robot training labels.'])
    if fingerprint(directory, hand) != source_revision:
        raise ValueError('Recording changed during event calculation; retry against the saved recording')
    write(base / directory.name / 'report.json', report)
    progress('complete', 3, 3)
    return report


class EventJobs:
    """Deduplicate inexpensive event-only derivations without rerunning perception."""
    def __init__(self, directory, calculate=None, base=None, source_revision=None, hand='left'):
        stream_name(hand)
        self.hand = hand
        self.directory = directory
        common = base or BASE
        self.base = common.with_name(common.name + '-right') if hand == 'right' else common
        self.calculate = calculate or (lambda directory, progress: compute(directory, progress, base=common, hand=hand))
        self.fingerprint = source_revision or (lambda directory: fingerprint(directory, hand))
        self.lock = threading.RLock()
        self.jobs = {}
        self.compute_lock = threading.Lock()

    def get(self, sid):
        directory = self.directory(sid)
        report = read(self.base / sid / 'report.json')
        current = bool(report and report.get('schema') == VERSION
                       and report.get('hand', 'left') == self.hand
                       and isinstance(report.get('observed_tactile_runs'), list)
                       and report.get('source_revision') == self.fingerprint(directory))
        with self.lock:
            job = dict(self.jobs.get(sid, {}))
        decisions = read(self.base / sid / 'decisions.json', {})
        state = 'complete' if current else job.get('state', 'not_started')
        if not current and state == 'complete':
            state = 'not_started'
        if current and 'hand' not in report:
            # Pre-existing left reports keep their on-disk identity and reviewed decisions.
            report['hand'] = 'left'
            for row in report.get('events', []) + report.get('intervals', []):
                row['hand'] = 'left'
        return dict(session=sid, hand=self.hand, state=state,
                    progress=job, report=report if current else None,
                    decisions=decisions.get('decisions', {}) if current and decisions.get('source_revision') == report['source_revision'] else {})

    def ensure(self, sid):
        directory = self.directory(sid)
        with self.lock:
            state = self.get(sid)
            if state['state'] in ('complete', 'running', 'queued'):
                return dict(state, reused=True)
            self.jobs[sid] = dict(state='queued', completed=0, total=3, phase='queued')
            threading.Thread(target=self.work, args=(sid,directory), daemon=True).start()
            return dict(session=sid, hand=self.hand, state='queued', reused=False)

    def work(self, sid, directory):
        def progress(phase, completed, total):
            with self.lock:
                self.jobs[sid] = dict(state='complete' if phase=='complete' else 'running',
                                      phase=phase, completed=completed, total=total)
        try:
            with self.compute_lock:
                self.calculate(directory, progress)
        except Exception as error:
            with self.lock:
                self.jobs[sid] = dict(state='failed', message=str(error))

    def review(self, data):
        sid=data.get('session_id')
        with self.lock:
            state = self.get(sid); report=state['report']
            if not report or data.get('source_revision') != report['source_revision']:
                raise ValueError('Event source changed; reload before confirming')
            if data.get('event_id') not in {e['id'] for e in report['events']}:
                raise ValueError('Unknown event identifier')
            if data.get('decision') not in ('confirmed','rejected','unobservable','pending'):
                raise ValueError('Invalid review decision')
            decisions=state['decisions']
            decisions[data['event_id']]=dict(decision=data['decision'], reviewed_unix=time.time(),
                                             scope='human_interpretation_only_not_timing_calibration')
            write(self.base/sid/'decisions.json', dict(session=sid, hand=self.hand, source_revision=report['source_revision'],
                                                decisions=decisions, qualified_for_precise_training=False))
            return dict(ok=True, decisions=decisions)
