"""Look up recorded raw glove and wrist-local hand samples by session time."""
import csv
from functools import lru_cache
import json
import re
from threading import Lock

import numpy as np

from .contact_calibration import map_touch_time, move_between_camera_axes, raw_touch_time
from visuotactile import skeleton_stream
from visuotactile.protocol import GloveDecoder, decode_emf, decode_pressure, glove_analysis_view

MAX_DELTA_NS = 75_000_000
SKELETON_STAMP = re.compile(rb'"host_mono_ns"\s*:\s*(\d+)')
BRIDGE_STAMP = re.compile(rb'"bridge_timestamp_sec"\s*:\s*([-+0-9.eE]+)')
SKELETON_INDEX_LOCK = Lock()
GLOVE_INDEX_LOCK = Lock()


@lru_cache(maxsize=2)
def _read_index(path, size, mtime_ns):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = np.asarray([(int(row['host_mono_ns']), int(row['offset']), int(row['length']))
                           for row in csv.DictReader(stream)], dtype=np.int64).reshape(-1, 3)
    if len(rows) == 0:
        return rows
    if (np.any(np.diff(rows[:, 0]) < 0) or np.any(rows[:, 1:] < 0)
            or np.any(rows[1:, 1] != rows[:-1, 1] + rows[:-1, 2])):
        raise ValueError('手套接收时间索引无效')
    return rows


def _packet_at(folder, target, kind='glove'):
    index_file = folder / f'{kind}-reads.csv'
    stat = index_file.stat()
    with GLOVE_INDEX_LOCK:
        rows = _read_index(index_file, stat.st_size, stat.st_mtime_ns)
    first, stop = rows[:, 0].searchsorted([target - MAX_DELTA_NS, target + MAX_DELTA_NS])
    window = rows[max(first - 2, 0):stop]
    if first == stop or len(window) == 0:
        return None
    offset = int(window[0, 1])
    length = int(window[-1, 1] + window[-1, 2]) - offset
    if length > 4 * 1024 ** 2:
        raise ValueError('所选时刻的手套数据块过大')
    with (folder / f'{kind}.bin').open('rb') as stream:
        stream.seek(offset)
        data = stream.read(length)
    decoder = GloveDecoder()
    ends = window[:, 1] + window[:, 2] - offset
    best = None
    for frame, end in decoder.feed(data):
        row = window[ends.searchsorted(end)]
        stamp = int(row[0])
        delta = abs(stamp - target)
        if delta <= MAX_DELTA_NS and (best is None or delta <= best[0]):
            best = delta, stamp, frame
    return (best[1], best[2]) if best is not None else None


def pressure_at(folder, origin, time_s):
    target = origin + round(time_s * 1e9)
    packet = _packet_at(folder, target)
    if packet is None:
        return None
    stamp, frame = packet
    return dict(timeS=(stamp - origin) / 1e9, deltaMs=(stamp - target) / 1e6,
                grid=decode_pressure(frame).tolist())


@lru_cache(maxsize=2)
def _read_skeleton_index(path, size, mtime_ns, clock_sha=None):
    """Index timestamps (glove_clock.hand_shape_mono_ns: glove receipt clock when the recording has a hand-shape
    clock, else host_mono_ns) and byte offsets, decoding only the selected pose."""
    from .glove_clock import hand_shape_mono_ns, session_hand_shape_clock
    clock = session_hand_shape_clock(path.parent) if clock_sha else None
    records = []
    offset = 0
    with path.open('rb') as stream:
        for line in stream:
            field_start = line.rfind(b'"host_mono_ns"')
            stamp = SKELETON_STAMP.match(line, field_start) if field_start >= 0 else None
            bridge_start = line.rfind(b'"bridge_timestamp_sec"')
            bridge = BRIDGE_STAMP.match(line, bridge_start) if bridge_start >= 0 else None
            ns = hand_shape_mono_ns(dict(host_mono_ns=int(stamp[1]) if stamp else None,
                                         bridge_timestamp_sec=float(bridge[1]) if bridge else None), clock)
            if ns is not None:
                records.append((ns, offset))
            offset += len(line)
    index = np.asarray(records, dtype=np.int64).reshape(-1, 2)
    if len(index) and np.any(np.diff(index[:, 0]) < 0):
        index = index[index[:, 0].argsort(kind='stable')]
    return index


def _skeleton_at(folder, origin, target):
    path = folder / 'openxr_skeleton.jsonl'
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None, '录制未保存手套骨架。'
    from .glove_clock import session_hand_shape_clock
    clock = session_hand_shape_clock(folder)
    with SKELETON_INDEX_LOCK:
        index = _read_skeleton_index(path, stat.st_size, stat.st_mtime_ns, (clock or {}).get('sha256'))
    if not len(index):
        return None, '录制未保存带时间的手套骨架。'
    right = int(index[:, 0].searchsorted(target))
    candidates = index[max(0, right - 1):right + 1]
    stamp, offset = min(candidates, key=lambda row: abs(int(row[0]) - target))
    if abs(int(stamp) - target) > MAX_DELTA_NS:
        return None, '此时刻附近没有手套骨架帧。'
    with path.open('rb') as stream:
        stream.seek(int(offset))
        pose = json.loads(stream.readline())
    if (pose.get('kind') != skeleton_stream.RECORD_KIND
            or pose.get('coordinate_frame') != skeleton_stream.COORDINATE_FRAME
            or pose.get('position_unit') != skeleton_stream.POSITION_UNIT
            or pose.get('session_id') != folder.name):
        return None, '录制的手套骨架来源或坐标系无法核验。'
    try:
        skeleton_stream.validate_nodes(pose['names'], pose['positions_local'],
                                       pose['orientations_local_xyzw'])
    except (KeyError, TypeError, ValueError):
        return None, '录制的手套骨架帧不完整。'
    pose['timeS'] = (int(stamp) - origin) / 1e9
    pose['deltaMs'] = (int(stamp) - target) / 1e6
    return pose, ''


@lru_cache(maxsize=4)
def _recorded_calibration(path, size, mtime_ns):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def _curve_sources(folder, origin, hand, cells_path, raw_path, signals_path):
    if cells_path and hand == 'left':
        with np.load(cells_path, allow_pickle=False) as data:
            return data['time_s'], data['cells'], data['valid']
    if cells_path and hand == 'right' and raw_path:
        from zipfile import BadZipFile
        from .glove_cells import SCHEMA, sha256_file
        try:
            with np.load(cells_path, allow_pickle=False) as data:
                summary = json.loads(str(data['summary']))
                if (summary.get('schema') == SCHEMA and summary.get('side') == hand
                        and summary.get('sourceSha256') == sha256_file(raw_path)
                        and summary.get('sourceReadsSha256') == sha256_file(folder / 'glove_right-reads.csv')
                        and json.loads((folder / 'metadata.json').read_text(encoding='utf-8-sig'))['start_mono_ns'] == origin):
                    times, cells, valid = data['time_s'], data['cells'], data['valid']
                    if (times.ndim == 1 and cells.shape == (len(times), 23, 20) and cells.dtype == np.uint8
                            and valid.shape == times.shape and valid.dtype == bool):
                        return times, cells, valid
        except (OSError, EOFError, TypeError, AttributeError, ValueError, KeyError, BadZipFile):
            pass  # Unusable or stale derived data: the original stream remains authoritative.
    if raw_path:
        from transparent_capture.glove_stream import pressure_series
        series = pressure_series(folder, raw_path.name)
        stamps = np.asarray([(stamp - origin) / 1e9 if stamp is not None else np.nan
                             for stamp in series.host_mono_ns])
        if len(stamps):
            return stamps, series.grids, np.isfinite(stamps)
    if signals_path and hand == 'left':
        with np.load(signals_path, allow_pickle=False) as data:
            times = data['time_s']
            return times, data['raw_values'], np.isfinite(times)
    return None


def _touch_sources(folder, hand):
    paths = ([folder / 'derived/glove_cells.npz', folder / 'glove.bin', folder / 'glove-reads.csv',
              folder / 'derived/glove_signals.npz', folder / 'calibration.json',
              folder / 'derived/touch-baseline-inferred.json'] if hand == 'left'
             else [folder / 'derived/glove_right_cells.npz', folder / 'glove_right.bin',
                   folder / 'glove_right-reads.csv', None, folder / 'calibration.json', None])
    sources = []
    for path in paths:
        if path and path.is_file():
            stat = path.stat()
            sources.append((path, stat.st_size, stat.st_mtime_ns))
        else:
            sources.append(None)
    return tuple(sources)


@lru_cache(maxsize=2)
def _touch_samples(folder, origin, hand, sources):
    cells_path, raw_path, receipt_path, signals_path = (entry[0] if entry else None for entry in sources[:4])
    result = _curve_sources(folder, origin, hand, cells_path, raw_path if receipt_path else None, signals_path)
    if result is None:
        return None
    times, cells, valid = result
    valid = valid & np.isfinite(times)
    if not valid.any():
        return None
    if not valid.all():
        times, cells = times[valid], cells[valid]
    if (np.diff(times) < 0).any():
        order = times.argsort(kind='stable')
        times, cells = times[order], cells[order]
    return times, cells


@lru_cache(maxsize=6)
def _summed_touch_samples(folder, origin, hand, sources):
    result = _touch_samples(folder, origin, hand, sources)
    if result is None:
        return None
    times, cells = result
    saved_path, inferred_path = (entry[0] if entry else None for entry in sources[4:])

    baseline = None
    for path in (saved_path, inferred_path):
        if not path:
            continue
        stat = path.stat()
        record = _recorded_calibration(path, stat.st_size, stat.st_mtime_ns)
        if hand == 'right':
            record = record.get('right_glove_calibration', {})
        values = ((record.get('touch_pressure_baseline') or {}).get('grid')
                  if cells.ndim == 3 else record.get('touch_baseline'))
        if values is not None:
            grid = np.asarray(values, dtype=np.float32)
            if grid.shape == cells.shape[1:] and np.isfinite(grid).all():
                baseline = grid
                break
    if baseline is None:
        baseline = np.percentile(cells, 10, axis=0).astype(np.float32)
    summed = np.empty(len(times), dtype=np.float64)
    for begin in range(0, len(times), 4096):
        block = cells[begin:begin + 4096]
        delta = np.maximum(block - baseline, 0).reshape(len(block), -1)
        summed[begin:begin+len(block)] = delta.sum(axis=1)

    stamps, indices = np.unique(times, return_index=True)
    peaks = np.maximum.reduceat(summed, indices)
    level = float(np.percentile(peaks, 98)) or float(peaks.max()) or 1
    scaled = (100 * peaks / level).clip(0, 100)
    return stamps, scaled, int(np.prod(cells.shape[1:]))


def _curve_preview(stamps, scaled):
    if not len(stamps):
        return []
    # Preserve brief extrema and actual breaks while limiting the preview payload.
    cuts = np.flatnonzero(np.diff(stamps) > .25) + 1
    stride = max(1, (len(stamps) + 749) // 750)
    samples = []
    for lo, hi in zip(np.r_[0, cuts], np.r_[cuts, len(stamps)]):
        if samples:
            samples.append((float(stamps[lo - 1] + stamps[lo]) / 2, None))
        indices = {int(lo), int(hi - 1)}
        for base in range(lo, hi, stride):
            block = scaled[base:min(base + stride, hi)]
            indices.update((base + int(block.argmin()), base + int(block.argmax())))
        samples.extend((float(stamps[i]), round(float(scaled[i]), 1)) for i in sorted(indices))
    return samples


def _review_touch_curve(folder, metadata, timing, camera_axes, hand, *, bounds=None, include_raw=False):
    result = _summed_touch_samples(folder, metadata['start_mono_ns'], hand, _touch_sources(folder, hand))
    if result is None:
        return None
    stamps, scaled, channels = result
    aligned = hand == 'left' and timing.get('status') == 'applied'

    def clipped(times, values, limits):
        lo, hi = times.searchsorted(limits)
        return times[lo:hi], values[lo:hi]

    raw = _curve_preview(*clipped(stamps, scaled, bounds)) if aligned and include_raw else []
    if aligned:
        stamps, scaled = clipped(stamps, scaled, timing['taskRangeS'])
        stamps = map_touch_time(stamps, timing)
        if camera_axes is not None:
            stamps = move_between_camera_axes(stamps, *camera_axes[::-1])
        if (np.diff(stamps) < 0).any():
            order = stamps.argsort(kind='stable')
            stamps, scaled = stamps[order], scaled[order]
        if bounds is None:
            stamps, scaled = clipped(stamps, scaled, timing['taskRangeS'])
    if bounds is not None:
        stamps, scaled = clipped(stamps, scaled, bounds)
    samples = _curve_preview(stamps, scaled)
    if not (samples or raw):
        return None
    curve = dict(hand=hand, aligned=aligned, channels=channels, samples=samples)
    if aligned and include_raw:
        curve['rawSamples'] = raw
    return curve


def review_touch_curves(folder, metadata, timing, camera_axes=None, *, bounds=None, include_raw=False):
    curves = []
    for hand in ('left', 'right'):
        try:
            curve = _review_touch_curve(folder, metadata, timing, camera_axes, hand,
                                        bounds=bounds, include_raw=include_raw)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if curve is not None:
            curves.append(curve)
    return curves


def recorded_touch_matrix(folder, origin, hand):
    """Raw pressure samples and their display channel labels for one recorded glove."""
    sources = _touch_sources(folder, hand)
    result = _touch_samples(folder, origin, hand, sources)
    if result is None:
        return None
    times, cells = result
    if cells.ndim == 3:
        rows, cols = cells.shape[1:]
        channels = [{'label': f'{row + 1} 行 {col + 1} 列'} for row in range(rows) for col in range(cols)]
        counts = cells.reshape(len(times), -1)
    else:
        with np.load(sources[3][0], allow_pickle=False) as signals:
            offsets = signals['byte_offsets']
            labels = signals.get('channel_labels', ())
        channels = [{'offset': int(offset), 'label': str(labels[i]) if i < len(labels) else ''}
                    for i, offset in enumerate(offsets)]
        counts = cells
    if counts.dtype != np.uint8 or counts.shape[1] != len(channels):
        raise ValueError('原始触觉数据的样本和通道不一致')
    return times, counts, channels


def _finger_scores(frame, calibration):
    """Use the saved zero and same touch-site score as the live view."""
    frame = glove_analysis_view(frame)
    offsets = calibration.get('touch_offsets')
    baseline = calibration.get('touch_baseline')
    if not isinstance(offsets, list) or not isinstance(baseline, list) or len(offsets) != len(baseline):
        return {}
    rest = {offset: count for offset, count in zip(offsets, baseline)
            if isinstance(offset, int) and 0 <= offset < len(frame)
            and isinstance(count, (float, int)) and np.isfinite(count)}
    scores = {}
    for site in calibration.get('touch_sites') or []:
        if site.get('role') != 'touch' or not site.get('finger'):
            continue
        samples = site.get('bytes') or []
        if not samples or any(offset not in rest for offset in samples):
            continue
        value = round(float(np.median([max(0, frame[offset] - rest[offset]) for offset in samples])), 1)
        finger = site['finger']
        scores[finger] = max(scores.get(finger, 0), value)
    return scores


def recorded_hand_at(folder, origin, time_s, *, timing=None, camera_axes=None, hand='left'):
    if hand not in ('left', 'right'):
        raise ValueError('请选择左手或右手')
    kind = 'glove' if hand == 'left' else 'glove_right'
    target = origin + round(time_s * 1e9)
    adjusted = hand == 'left' and (timing or {}).get('status') == 'applied'
    visual_s = move_between_camera_axes(time_s, *camera_axes) if adjusted and camera_axes is not None else time_s
    tactile_s = raw_touch_time(visual_s, timing) if adjusted else time_s
    tactile_target = origin + round(tactile_s * 1e9)
    sample = dict(grid=None, emf=None, finger_scores={}, pressure_baseline=None,
                  gloveStatus='此时刻附近没有手套数据帧。')
    try:
        packet = _packet_at(folder, tactile_target, kind)
    except FileNotFoundError:
        packet = None
        sample['gloveStatus'] = '录制未保存可读取的手套原始数据。'
    if packet is not None and adjusted:
        lo, hi = timing['taskRangeS']
        raw_s = (packet[0] - origin) / 1e9
        sample_s = map_touch_time(raw_s, timing)
        left, right = move_between_camera_axes(np.asarray([lo, hi]), *camera_axes) if camera_axes is not None else (lo, hi)
        if not (lo <= raw_s < hi and left <= sample_s < right and abs(sample_s - visual_s) <= MAX_DELTA_NS / 1e9):
            packet = None
    if packet is not None:
        stamp, frame = packet
        calibration = {}
        path = folder / 'calibration.json'
        try:
            stat = path.stat()
            calibration = _recorded_calibration(path, stat.st_size, stat.st_mtime_ns)
        except FileNotFoundError:
            pass
        if hand == 'right':
            calibration = calibration.get('right_glove_calibration', {})
        raw_s = (stamp - origin) / 1e9
        sample_s = map_touch_time(raw_s, timing) if adjusted else raw_s
        sample.update(timeS=sample_s, rawTimeS=raw_s, timingApplied=adjusted,
                      deltaMs=(sample_s - visual_s) * 1000.0, grid=decode_pressure(frame).tolist(), emf=decode_emf(frame),
                      finger_scores=_finger_scores(frame, calibration),
                      pressure_baseline=(calibration.get('touch_pressure_baseline') or {}).get('grid'),
                      gloveStatus='')
    sample['hand'] = hand
    sample['skeleton_pose'], sample['skeletonStatus'] = (_skeleton_at(folder, origin, target) if hand == 'left'
                                                       else (None, '当前录制保存右手原始触觉和 EMF，未保存右手骨架回放。'))
    return sample
