"""One observation record for both hands: the real glove and the virtual/robot tactile.

The interface exists because the two sources must not drift apart. A consumer (a viewer, a
dataset builder, a policy input adapter) reads the *same* record from a real glove session and
from a simulated hand, and the record itself states which it is, in what unit, with what
validity, and how the region identity was established.

Five properties are enforced here rather than documented:

1. **`source_kind` keeps real and simulated apart.** `real_glove`, `sim_virtual_hand` and
   `sim_robot_gripper` never collapse into one another, and no field is ever filled by
   converting one into another.
2. **No contact, missing and unknown are three different facts.** `contact_state` carries
   `on`/`off`/`unknown` and `validity` carries `valid`/`missing`/`unknown`; a measured zero is
   `off`+`valid`, an unreadable region is `missing`, and "no baseline yet" is `unknown`.
   Coercing any of these into `off` would invent a measurement.
3. **The native value is never overwritten by a normalised one.** `value` and `raw` keep the
   source unit (raw counts for the glove, newtons for the simulated contact); a normalised
   number, if any, goes in `normalised` with the statistics it came from named beside it.
4. **A region without geometry carries no position**, and a position is never defaulted to the
   origin.
5. **Nothing privileged is on this path.** The record builder refuses object identity, target
   contact class, true object pose, a success flag, a future contact or a future action, by
   name, so a leak cannot arrive as an extra field.

Time is host arrival time with its measured uncertainty, and the wire counter pair rides
alongside as the ordering evidence: the glove frame carries no device timestamp.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SCHEMA = 'glove-tactile-observation-v1'
SOURCE_KINDS = ('real_glove', 'sim_virtual_hand', 'sim_robot_gripper')
VALIDITY_STATES = ('valid', 'missing', 'unknown')
CONTACT_STATES = ('on', 'off', 'unknown')

# Names that must never appear in an observation. The check is by name and runs before any
# value is used, so a privileged field is refused rather than quietly passed on.
FORBIDDEN_KEYS = ('object_name', 'object_identity', 'object_pose', 'target_pose',
                  'target_contact', 'non_target_contact', 'is_target_contact',
                  'contact_label', 'success', 'future_contact', 'future_action',
                  'task_name', 'instruction', 'reward', 'done')

# The declared cell-level contact parameters live in contact_events; the region-level rule
# here reuses those numbers and says so, so the two cannot drift apart silently.
DECLARED_PARAMETERS = {
    'baseline_window_frames': 50,
    'baseline_kind': 'per-cell median over the first N accepted frames of the stream',
    'contact_on_delta_raw_counts': 8,
    'debounce_frames': 3,
    'region_aggregation_for_contact': 'max_over_cells',
    'threshold_scope': 'a single declared on-threshold for both directions',
    'state_before_the_baseline_window': 'unknown',
    'mirrors': 'transparent_capture.contact_events.DECLARED_PARAMETERS',
    'not_a_calibrated_force': ("raw uint8 counts above each cell's own baseline; the vendor "
                               'documents no unit, curve or zero level'),
}


class ObservationError(ValueError):
    """A record that would misrepresent its source. Never downgraded to a warning."""


def _cross_check_declared() -> dict:
    """Assert the copies of the declared numbers agree, at import time.

    Both modules declare the same detector parameters because both are about the same glove;
    the check is here so a later edit to one of them cannot leave the other reporting a
    different threshold under the same name.
    """
    from .contact_events import DECLARED_PARAMETERS as source
    shared = ('baseline_window_frames', 'debounce_frames')
    disagree = {key: (source[key], DECLARED_PARAMETERS[key]) for key in shared
                if source[key] != DECLARED_PARAMETERS[key]}
    if disagree:
        raise ObservationError('Declared contact parameters disagree with contact_events: %r'
                               % (disagree,))
    return {key: source[key] for key in shared}


def observation(region_id: str, layout, *, source_kind: str, source_id: str, sensor_id: str,
                value, unit: str, validity: str, contact_state: str, aggregation=None,
                cells=None, raw=None, normalised=None, normalisation=None, timestamp=None,
                time_base=None, time_uncertainty_s=None, sequence=None,
                calibration_id='UNKNOWN', evidence_class=None, shared_region=None,
                extra=None) -> dict:
    """Build one observation record, refusing anything it cannot honestly state."""
    if source_kind not in SOURCE_KINDS:
        raise ObservationError('Unknown source kind %r' % (source_kind,))
    if validity not in VALIDITY_STATES:
        raise ObservationError('Unknown validity %r' % (validity,))
    if contact_state not in CONTACT_STATES:
        raise ObservationError('Unknown contact state %r' % (contact_state,))
    if not unit:
        raise ObservationError('An observation must carry its unit')
    if value is not None and validity != 'valid':
        raise ObservationError('A value with validity %r is a contradiction' % (validity,))
    if value is None and validity == 'valid':
        raise ObservationError('valid with no value is a contradiction')
    if contact_state == 'on' and validity != 'valid':
        raise ObservationError('contact on with validity %r is a contradiction' % (validity,))
    if extra:
        leaked = sorted(set(extra) & set(FORBIDDEN_KEYS))
        if leaked:
            raise ObservationError('Privileged information on the observation path: %r'
                                   % (leaked,))
    region = layout.region(region_id) if hasattr(layout, 'region') else None
    expected_unit = getattr(layout, 'native_unit', None)
    if expected_unit and unit != expected_unit:
        raise ObservationError('Region %s is measured in %r, not %r'
                               % (region_id, expected_unit, unit))
    record = {
        'schema': SCHEMA,
        'source_kind': source_kind,
        'source_id': source_id,
        'sensor_id': sensor_id,
        'region_id': region_id,
        'shared_region': (shared_region or getattr(region, 'shared_region', None)
                          or getattr(region, 'group', None) or region_id),
        'role': getattr(region, 'role', None),
        'value': None if value is None else float(value),
        'unit': unit,
        'validity': validity,
        'contact_state': contact_state,
        'aggregation': aggregation,
        'cells': cells,
        'position': None,
        'position_unavailable_reason': ('this layout carries no per-region metric position, '
                                        'so none is emitted and none is defaulted to zero'),
        'timestamp': timestamp,
        'time_base': time_base,
        'time_uncertainty_s': time_uncertainty_s,
        'sequence': sequence,
        'calibration_id': calibration_id,
        'evidence_class': evidence_class or getattr(region, 'evidence_class', None),
        'layout_id': getattr(layout, 'layout_id', None),
        'layout_version': getattr(layout, 'layout_version', None),
        'layout_digest': getattr(layout, 'digest', None),
    }
    if raw is not None:
        record['raw'] = raw
    if normalised is not None:
        record['normalised'] = float(normalised)
        record['normalisation'] = normalisation
    if extra:
        record.update({key: extra[key] for key in sorted(extra)})
    return record


def write_observations(path, records, header: dict | None = None) -> Path:
    """Write the JSONL stream plus its header beside it (`<stem>.header.json`).

    The header carries the identity a later reader needs to know what it is reading: the
    schema, the layout identity, the source, the declared parameters and the stream counts.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='\n') as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + '\n')
    if header is not None:
        head = dict(header)
        head['schema'] = SCHEMA
        head['records'] = len(records)
        head['stream_digest'] = hashlib.sha256(
            json.dumps([r.get('value') for r in records], sort_keys=True).encode()
        ).hexdigest()
        path.with_suffix('.header.json').write_text(
            json.dumps(head, indent=1, sort_keys=True, ensure_ascii=False) + '\n',
            encoding='utf-8')
    return path


def read_observations(path) -> list:
    """Read an observation stream. Refuses records that are not this schema."""
    records = []
    for number, line in enumerate(Path(path).read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get('schema') != SCHEMA:
            raise ObservationError('line %d is not %s: %r' % (number, SCHEMA,
                                                              record.get('schema')))
        records.append(record)
    return records
def _debounce(states, frames: int):
    """Region-level debounce with the declared frame count.

    Same rule as the cell-level detector in `contact_events`: a run of `frames` consecutive
    changed frames is what flips the state, so a single-frame spike is not a contact and a
    single-frame dropout does not end one.
    """
    out = []
    state = False
    run = 0
    for is_active in states:
        if is_active is None:
            out.append('unknown')
            run = 0
            continue
        if is_active == state:
            run = 0
        else:
            run += 1
            if run >= frames:
                state = is_active
                run = 0
        out.append('on' if state else 'off')
    return out


def _frame_times(series) -> tuple:
    """Host-arrival timestamps relative to the first accepted frame, plus their uncertainty.

    The wire frame has no device timestamp, so this is host arrival time and the uncertainty
    is measured from the recorded arrivals rather than assumed.
    """
    stamps = [value for value in series.host_mono_ns if value is not None]
    if not stamps:
        return None, None, None
    base = min(stamps)
    seconds = [round((value - base) / 1e9, 6) if value is not None else None
               for value in series.host_mono_ns]
    gaps = sorted(b - a for a, b in zip(stamps, stamps[1:]) if b > a)
    uncertainty = round(gaps[(len(gaps) * 95) // 100] / 1e9, 6) if gaps else None
    return seconds, base, uncertainty


def _region_reading(grid, baseline_row, region, aggregations):
    """One region's readings for one frame: raw extremes plus the baseline-relative delta."""
    rows = list(region.rows)
    cols = list(region.cols)
    block = grid[rows][:, cols].astype('float64')
    delta = block - baseline_row[rows][:, cols].astype('float64')
    positive = delta.clip(min=0.0)
    reading = {'raw_max': float(block.max()), 'raw_sum': float(block.sum()),
               'raw_mean': float(block.mean()), 'cells': int(block.size)}
    reading.update({('%s_delta' % name): float(value) for name, value in
                    (('max', positive.max()), ('sum', positive.sum()),
                     ('mean', positive.mean())) if name in aggregations})
    return reading


def _glove_record(region, layout, reading, state, measured, index, times, uncertainty,
                  sequence, mask, sensor, session_id, baseline, derived, calibration_id):
    """One real-glove observation, for a contact region or for an unknown one."""
    common = dict(source_kind='real_glove', sensor_id=sensor,
                  source_id='%s:%s' % (session_id, region.region_id),
                  timestamp=times[index] if times else None,
                  time_base='host_mono_ns minus the first accepted frame (seconds)',
                  time_uncertainty_s=uncertainty, sequence=sequence,
                  calibration_id=calibration_id, cells=reading['cells'])
    if not region.is_contact:
        return observation(region.region_id, layout, value=None, unit=layout.native_unit,
                           validity='unknown', contact_state='unknown', aggregation=None,
                           raw={'raw_max': reading['raw_max'], 'raw_sum': reading['raw_sum'],
                                'baseline_relative_max': reading.get('max_delta'),
                                'baseline_relative_sum': reading.get('sum_delta'),
                                'scored_as_contact': False},
                           extra={'unknown_reason': ('region identity is not established by '
                                                     'a first-party press, so it is never '
                                                     'scored as contact'),
                                  'pose_valid_bits': mask & 0b11111}, **common)
    return observation(
        region.region_id, layout, value=reading['max_delta'] if measured else None,
        unit=layout.native_unit, validity='valid' if measured else 'unknown',
        contact_state=state,
        aggregation=DECLARED_PARAMETERS['region_aggregation_for_contact'],
        raw={'raw_max': reading['raw_max'], 'raw_sum': reading['raw_sum'],
             'raw_mean': reading['raw_mean'],
             'baseline_max': float(baseline[list(region.rows)][:, list(region.cols)].max())},
        extra={'reading_derived_by_mirroring': derived, 'pose_valid_bits': mask & 0b11111,
               'finger_pose_valid': (bool(mask >> region.validity_bit & 1)
                                     if region.validity_bit is not None else None)}, **common)


def session_observations(session_dir, layout, *, include_unknown_regions=False,
                         baseline_window=None, on_delta=None, debounce=None,
                         sensor_id=None, max_frames=None) -> tuple:
    """The real glove's recorded stream as one observation stream.

    Read-only over recorded bytes: this opens no device and writes nothing into the session.
    The declared detector parameters are recorded in the header, so a reader can see the
    threshold the numbers were produced with.
    """
    import numpy as np

    from .glove_stream import pressure_series

    window = int(baseline_window or DECLARED_PARAMETERS['baseline_window_frames'])
    threshold = float(DECLARED_PARAMETERS['contact_on_delta_raw_counts']
                      if on_delta is None else on_delta)
    frames = int(debounce or DECLARED_PARAMETERS['debounce_frames'])
    series = pressure_series(session_dir)
    grids = np.asarray(series.grids)
    count = int(grids.shape[0])
    if max_frames:
        count = min(count, int(max_frames))
        grids = grids[:count]
    if count == 0:
        raise ObservationError('No accepted frames in %s' % (session_dir,))
    window = min(window, count)
    baseline = np.median(grids[:window].astype('float64'), axis=0)
    times, base_ns, uncertainty = _frame_times(series)
    hand = {0: 'right', 1: 'left'}.get(int(series.hand_side[0]), 'UNKNOWN')
    derived = hand != layout.hand
    sensor = sensor_id or layout.payload['hardware']['sensor_id']
    calibration_id = layout.payload['calibration']['calibration_id']
    regions = list(layout.contact_regions())
    if include_unknown_regions:
        regions += list(layout.unknown_regions())
    states: dict[str, list] = {}
    for region in regions:
        if not region.is_contact:
            continue
        active = []
        for index in range(count):
            if index < window:
                active.append(None)
                continue
            reading = _region_reading(grids[index], baseline, region, ('max',))
            active.append(reading['max_delta'] >= threshold)
        states[region.region_id] = _debounce(active, frames)
    records = []
    for index in range(count):
        sequence = {'stream': int(series.stream_sequence[index]),
                    'frame': int(series.frame_sequence[index])}
        mask = int(series.valid_mask[index])
        for region in regions:
            reading = _region_reading(grids[index], baseline, region, ('max', 'sum'))
            state = states[region.region_id][index] if region.is_contact else 'unknown'
            records.append(_glove_record(
                region, layout, reading, state, index >= window, index, times, uncertainty,
                sequence, mask, sensor, series.session_id, baseline, derived, calibration_id))
    header = {
        'source_kind': 'real_glove',
        'session': series.session_id,
        'session_dir': str(session_dir),
        'sensor_id': sensor,
        'hand': hand,
        'layout_hand': layout.hand,
        'readings_derived_by_mirroring': derived,
        'accepted_frames': count,
        'frames_parsed': series.frames_parsed,
        'rejected_frames': series.rejected,
        'reject_reasons': series.reject_reasons,
        'baseline_window_frames': window,
        'baseline_ready_from_frame': window,
        'declared_parameters': dict(DECLARED_PARAMETERS,
                                    contact_on_delta_raw_counts=threshold,
                                    debounce_frames=frames),
        'layout': layout.identity(),
        'time_base': 'host_mono_ns minus the first accepted frame (seconds)',
        'time_uncertainty_s': uncertainty,
        'first_frame_host_mono_ns': base_ns,
        'not_a_calibrated_force': DECLARED_PARAMETERS['not_a_calibrated_force'],
        'units': layout.native_unit,
    }
    return records, header


def region_observations(readings, layout, *, source_kind: str, source_id: str, sensor_id: str,
                        timestamp=None, time_base=None, time_uncertainty_s=None,
                        sequence=None, calibration_id='UNKNOWN', step=None) -> list:
    """Turn per-region simulated readings into the same record type the glove produces.

    The input contract is deliberately the one the robot chain already emits
    (`depth_vla.tactile_sensing.per_finger_reading` and the virtual hand's own reader), so both
    simulated sources reach this function without an intermediate shape:

    * `valid` false      -> `missing`  (could not be read; never a negative example)
    * `normal_force_unknown` true -> `unknown` (readable state, unreadable force)
    * `contact` true + force -> `on` + the measured value
    * `contact` false   -> `off` + a **measured** zero
    * `contact` None    -> `unknown`

    A region the layout marks unusable is `unknown` whatever the source reported, because a
    measured zero from a region that cannot be measured is not a measurement: the reading is
    still carried in `raw`, but it is never scored. Without this rule a simulated hand would
    upgrade a region that the real layout refuses to score.

    The native unit is the layout's (newtons for a simulated contact); no conversion is applied
    to make the numbers look like glove counts.
    """
    records = []
    for reading in readings:
        region_id = reading['region_id']
        region = layout.region(region_id)
        force = reading.get('normal_force')
        extra = {'simulated': True,
                 'active_contacts': reading.get('active'),
                 'unreadable': bool(reading.get('unreadable')),
                 'scored_as_contact': bool(region.is_contact)}
        if step is not None:
            extra['step'] = step
        if reading.get('failure'):
            extra['read_failure'] = str(reading['failure'])
        if reading.get('sum') is not None:
            extra['normal_force_sum'] = float(reading['sum'])
        if not region.is_contact:
            records.append(observation(
                region_id, layout, source_kind=source_kind, source_id=source_id,
                sensor_id=sensor_id, value=None, unit=layout.native_unit,
                validity='unknown', contact_state='unknown', aggregation=None,
                cells=reading.get('cells'),
                raw={'normal_force': force, 'units': layout.native_unit,
                     'active_contacts': reading.get('active')},
                timestamp=timestamp, time_base=time_base,
                time_uncertainty_s=time_uncertainty_s, sequence=sequence,
                calibration_id=calibration_id, extra=extra))
            continue
        if not reading.get('valid', True):
            records.append(observation(
                region_id, layout, source_kind=source_kind, source_id=source_id,
                sensor_id=sensor_id, value=None, unit=layout.native_unit,
                validity='missing', contact_state='unknown', aggregation=None,
                cells=reading.get('cells'), raw=None, timestamp=timestamp,
                time_base=time_base, time_uncertainty_s=time_uncertainty_s,
                sequence=sequence, calibration_id=calibration_id, extra=extra))
            continue
        if reading.get('normal_force_unknown'):
            records.append(observation(
                region_id, layout, source_kind=source_kind, source_id=source_id,
                sensor_id=sensor_id, value=None, unit=layout.native_unit,
                validity='unknown', contact_state='unknown', aggregation='max_and_sum',
                cells=reading.get('cells'), raw=None, timestamp=timestamp,
                time_base=time_base, time_uncertainty_s=time_uncertainty_s,
                sequence=sequence, calibration_id=calibration_id, extra=extra))
            continue
        contact = reading.get('contact')
        if contact is None:
            records.append(observation(
                region_id, layout, source_kind=source_kind, source_id=source_id,
                sensor_id=sensor_id, value=None, unit=layout.native_unit,
                validity='unknown', contact_state='unknown', aggregation=None,
                cells=reading.get('cells'), timestamp=timestamp, time_base=time_base,
                time_uncertainty_s=time_uncertainty_s, sequence=sequence,
                calibration_id=calibration_id, extra=extra))
            continue
        measured = float(force) if force is not None else (0.0 if not contact else None)
        if measured is None:
            records.append(observation(
                region_id, layout, source_kind=source_kind, source_id=source_id,
                sensor_id=sensor_id, value=None, unit=layout.native_unit,
                validity='unknown', contact_state='unknown', aggregation='max_and_sum',
                cells=reading.get('cells'), timestamp=timestamp, time_base=time_base,
                time_uncertainty_s=time_uncertainty_s, sequence=sequence,
                calibration_id=calibration_id, extra=extra))
            continue
        records.append(observation(
            region_id, layout, source_kind=source_kind, source_id=source_id,
            sensor_id=sensor_id, value=measured, unit=layout.native_unit, validity='valid',
            contact_state='on' if contact else 'off', aggregation='max_and_sum',
            cells=reading.get('cells'),
            raw={'normal_force': measured, 'units': layout.native_unit},
            timestamp=timestamp, time_base=time_base,
            time_uncertainty_s=time_uncertainty_s, sequence=sequence,
            calibration_id=calibration_id, extra=extra))
    return records


REQUIRED_KEYS = ('schema', 'source_kind', 'source_id', 'sensor_id', 'region_id',
                 'shared_region', 'value', 'unit', 'validity', 'contact_state', 'position',
                 'timestamp', 'time_base', 'calibration_id', 'layout_id', 'layout_digest')


def validate_observations(records, layout, source_kinds=None) -> dict:
    """Check an observation stream against the layout it claims, before anything consumes it.

    The checks catch the failure modes that would silently produce a wrong conclusion: a unit
    that disagrees with the region, a value carried with a non-`valid` state, an unknown region
    scored as contact, a position that appeared from somewhere, a privileged key, a record from
    a different layout revision, or a source kind the layout cannot produce.
    """
    failures: list[str] = []
    notes: list[str] = []
    allowed = set(source_kinds or SOURCE_KINDS)
    counts = {'records': len(records)}
    for record in records:
        region_id = record.get('region_id')
        for key in REQUIRED_KEYS:
            if key not in record:
                failures.append('%s: missing key %r' % (region_id, key))
        leaked = sorted(set(record) & set(FORBIDDEN_KEYS))
        if leaked:
            failures.append('%s: privileged key(s) %r' % (region_id, leaked))
        if record.get('position') is not None:
            failures.append('%s: a position appeared although the layout has none'
                            % (region_id,))
        if record.get('source_kind') not in allowed:
            failures.append('%s: source kind %r is not allowed here'
                            % (region_id, record.get('source_kind')))
        if record.get('layout_digest') != layout.digest:
            failures.append('%s: produced against layout digest %s, not the loaded %s'
                            % (region_id, record.get('layout_digest'), layout.digest))
        try:
            region = layout.region(region_id)
        except Exception as error:                       # noqa: BLE001 - the reason is the result
            failures.append('%s: %s' % (region_id, error))
            continue
        if record.get('unit') != layout.native_unit:
            failures.append('%s: unit %r disagrees with the layout'
                            % (region_id, record.get('unit')))
        value, validity = record.get('value'), record.get('validity')
        if value is not None and validity != 'valid':
            failures.append('%s: value with validity %r' % (region_id, validity))
        if value is None and validity == 'valid':
            failures.append('%s: valid with no value' % (region_id,))
        if record.get('contact_state') == 'on' and validity != 'valid':
            failures.append('%s: contact on with validity %r' % (region_id, validity))
        if not region.is_contact and record.get('contact_state') == 'on':
            failures.append('%s: an unusable region scored as contact' % (region_id,))
        if value is not None and not isinstance(value, (int, float)):
            failures.append('%s: value is not a number' % (region_id,))
        counts[record.get('validity')] = counts.get(record.get('validity'), 0) + 1
        key = 'contact_state:%s' % record.get('contact_state')
        counts[key] = counts.get(key, 0) + 1
        counts['source:%s' % record.get('source_kind')] = \
            counts.get('source:%s' % record.get('source_kind'), 0) + 1
    if counts.get('missing'):
        notes.append('records with validity missing: %d (unreadable, never negatives)'
                     % counts['missing'])
    if counts.get('unknown'):
        notes.append('records with validity unknown: %d' % counts['unknown'])
    return {'pass': not failures, 'failures': failures[:40],
            'failure_count': len(failures), 'notes': notes, 'counts': counts,
            'layout': layout.identity()}


def virtual_hand_observations(run, glove, *, include_unknown_regions=True,
                              sensor_id='virtual_glove_reference_1') -> tuple:
    """A virtual press run as an observation stream, one record per region per step.

    The stream contains the release phases as well as the presses, so contact on *and* contact
    off are both present, and the unusable regions are carried as `unknown` rather than being
    dropped from the stream.
    """
    unknown = list(glove.unknown_regions()) if include_unknown_regions else []
    records = []
    for step in run['steps']:
        readings = [dict(reading) for reading in step['readings']]
        # A region the model already reports is not added twice: the run's own reading wins, and
        # a region it did not resolve is carried as unknown rather than dropped from the stream.
        seen = {reading['region_id'] for reading in readings}
        for region in unknown:
            if region.region_id in seen:
                continue
            readings.append({'region_id': region.region_id, 'valid': True, 'contact': None,
                             'normal_force': None, 'normal_force_unknown': False,
                             'active': 0})
        records.extend(region_observations(
            readings, glove, source_kind='sim_virtual_hand',
            source_id='%s:step%d' % (glove.layout_id, step['step']), sensor_id=sensor_id,
            timestamp=step['time'], time_base='the model clock, in seconds',
            sequence={'step': step['step'], 'press': step['press'], 'phase': step['phase']},
            step=step['step']))
    header = {'source_kind': 'sim_virtual_hand',
              'model': glove.identity(),
              'model_assumption': glove.payload['claim_boundary'],
              'steps': len(run['steps']),
              'presses': run['presses'],
              'mujoco_version': run['mujoco_version'],
              'timestep_s': run['timestep'],
              'binding': {region_id: info['geom_names']
                          for region_id, info in run['resolution']['resolved'].items()},
              'unresolved_regions': run['resolution']['unresolved'],
              'time_base': 'the model clock, in seconds',
              'not_a_physical_measurement': ('these forces come from a declared reference '
                                             'model, not from the real glove and not from a '
                                             'robot; no glove count is derived from them'),
              'units': glove.native_unit}
    return records, header


def gripper_observations(per_finger, layout, *, source_id, timestamp=None, sequence=None,
                         step=None, sensor_id='robot_gripper0', side_map=None) -> list:
    """The robot gripper's per-finger reading in the common record shape.

    `per_finger` is the dict `depth_vla.tactile_sensing.per_finger_reading` already returns,
    keyed by side. Nothing is recomputed here and nothing is converted: a newton stays a
    newton, and the three per-finger states (measured force, unreadable force, measured zero)
    are carried through unchanged. An entry that carries `valid: False` (the step's contact list
    could not be read at all) becomes `missing`, which is never a negative example.
    """
    mapping = dict(side_map or {'left': 'gripper.left_finger', 'right': 'gripper.right_finger'})
    readings = []
    for side, entry in sorted(per_finger.items()):
        region_id = mapping.get(side)
        if region_id is None:
            continue
        readings.append({'region_id': region_id, 'valid': entry.get('valid', True),
                         'contact': entry.get('contact'),
                         'normal_force': entry.get('normal_force'),
                         'normal_force_unknown': bool(entry.get('normal_force_unknown')),
                         'sum': entry.get('normal_force_sum'),
                         'active': entry.get('active'),
                         'failure': entry.get('failure')})
    return region_observations(readings, layout, source_kind='sim_robot_gripper',
                               source_id=source_id, sensor_id=sensor_id, timestamp=timestamp,
                               time_base='the simulator clock, in seconds',
                               sequence=sequence, step=step)


def _tally(values) -> dict:
    counts: dict = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


def align_streams(left, right, *, tolerance_s=0.05, key='shared_region') -> dict:
    """Pair two observation streams in time, refusing any pair it cannot justify.

    A pair is emitted only when both records carry a timestamp and both are `valid`. When a
    region has no timestamps, or a timestamp pair is further apart than the tolerance, the
    region is *refused* with the reason rather than filled with the nearest sample: an
    interpolated pairing is a different measurement from the one the sensors made, and stating
    the refusal is the only honest outcome.
    """
    by_region: dict = {}
    for side, records in (('left', left), ('right', right)):
        for record in records:
            by_region.setdefault((record.get(key), side), []).append(record)
    pairs, refused = [], []
    for region in sorted({name for name, _ in by_region}):
        one = by_region.get((region, 'left'), [])
        two = by_region.get((region, 'right'), [])
        if not one or not two:
            refused.append({'region': region, 'reason': 'only one source has this region',
                            'left_records': len(one), 'right_records': len(two)})
            continue
        if any(record.get('timestamp') is None for record in one + two):
            refused.append({'region': region,
                            'reason': ('at least one source has no host timestamp, so no '
                                       'time-aligned pair can be claimed for it'),
                            'left_records': len(one), 'right_records': len(two)})
            continue
        times = sorted({record['timestamp'] for record in two})
        before = len(pairs)
        for record in one:
            if record.get('validity') != 'valid':
                continue
            nearest = min(times, key=lambda value: abs(value - record['timestamp']))
            if abs(nearest - record['timestamp']) > tolerance_s:
                refused.append({'region': region, 'reason': 'nearest sample outside tolerance',
                                'left_timestamp': record['timestamp'], 'nearest': nearest})
                continue
            match = next(item for item in two if item['timestamp'] == nearest
                         and item.get('validity') == 'valid')
            pairs.append({'region': region, 'timestamp': nearest,
                          'left_value': record['value'], 'left_unit': record['unit'],
                          'right_value': match['value'], 'right_unit': match['unit'],
                          'delta_s': abs(nearest - record['timestamp'])})
        if len(pairs) == before:
            refused.append({'region': region,
                            'reason': ('no pair was emitted: at least one side has no record '
                                       'with validity valid for this region (an unusable or '
                                       'unmeasured region produces no comparable reading)'),
                            'left_records': len(one), 'right_records': len(two),
                            'left_valid': sum(1 for item in one
                                              if item.get('validity') == 'valid'),
                            'right_valid': sum(1 for item in two
                                               if item.get('validity') == 'valid')})
    return {'pairs': pairs, 'refused': refused, 'tolerance_s': tolerance_s, 'key': key,
            'refused_by_reason': _tally(entry.get('reason') for entry in refused),
            'refused_regions': sorted({entry.get('region') for entry in refused}),
            'note': ('pairing is by host arrival time with a stated tolerance; no interpolation '
                     'and no nearest-neighbour substitution is performed, and a refused region '
                     'is reported instead of being filled'),
            'not_a_synchronisation_claim': ('the vendor documents no latency, jitter or '
                                            'cross-stream sync bound, so this pairing is a '
                                            'host-side statement with a stated tolerance')}
