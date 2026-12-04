"""Estimate optical clock mappings while preserving the recorded glove clock."""
from __future__ import annotations

from bisect import bisect_left
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
from statistics import median
from threading import local

import av
import cv2
import numpy as np

from visuotactile.pipeline import read_json
from visuotactile.storage import dump_json

REPORT = 'qr-sync.json'
AUTO_REPORT = 'qr-auto-sync.json'
SCAN_SECONDS = 25
SAMPLE_SECONDS = 0.2
INTERIOR_SAMPLE_SECONDS = 0.5
MAX_AUTO_MEDIAN_RESIDUAL_MS = 80  # Two ticks of the 40 ms display clock.
BURST_GAP_SECONDS = 2
MIN_DRIFT_SPAN_SECONDS = 10
QR_PATTERN = re.compile(r'EGO1:([0-9a-f]{8}):([0-9]{1,12}):([0-9]{1,3})')


def read_code(detector, image):
    if image is None:
        return None
    height, width = image.shape[:2]
    scale = min(1, 1280 / max(width, height))
    if scale < 1:
        image = cv2.resize(image, (round(width * scale), round(height * scale)),
                           interpolation=cv2.INTER_AREA)
    try:
        found, values, _, _ = detector.detectAndDecodeMulti(image)
        if not found:
            values = (detector.detectAndDecode(image)[0],)
    except cv2.error:
        return None
    valid = {value for value in values if QR_PATTERN.fullmatch(value)}
    if len(valid) != 1:
        return None
    display, clock_ms, rtt_ms = QR_PATTERN.fullmatch(valid.pop()).groups()
    return display, int(clock_ms) / 1000, int(rtt_ms)


def read_code_full(detector, image, aruco=None):
    """Read native pixels, retaining the located quad for the small-code crop retries."""
    if image is None:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

    def decode(reader, pixels, *, locate_on_error=False):
        try:
            value, quad, _ = reader.detectAndDecode(pixels)
        except cv2.error:
            if locate_on_error:
                try:
                    found, quad = reader.detect(pixels)
                    if found:
                        return None, quad
                except cv2.error:
                    pass
            return None, None
        match = QR_PATTERN.fullmatch(value or '')
        if not match:
            return None, quad
        display, clock_ms, rtt_ms = match.groups()
        return (display, int(clock_ms) / 1000, int(rtt_ms)), quad

    code, quad = decode(detector, gray, locate_on_error=True)
    if code:
        return code
    if aruco is not None:
        code, _ = decode(aruco, gray)
        if code:
            return code
    if quad is None or not quad.size:
        return None

    pts = quad.reshape(-1, 2)
    (x0, y0), (x1, y1) = pts.min(0).astype(int), pts.max(0).astype(int)
    margin = max(20, int(0.4 * max(x1 - x0, y1 - y0)))
    crop = gray[max(0, y0 - margin):y1 + margin, max(0, x0 - margin):x1 + margin]
    if crop.size:
        for factor in (2, 3, 4):
            pixels = cv2.resize(crop, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
            for reader in (detector, aruco):
                if reader is not None:
                    code, _ = decode(reader, pixels)
                    if code:
                        return code
    return None

FULL_RES_WINDOW_S = 0.3
FULL_RES_MAX_WINDOWS = 40


def _scan_in_order(exposures, read, workers, check, *, thread_name):
    if workers == 1:
        for exposure in exposures:
            check()
            yield read(exposure)
        return

    # Limit the queued work and consume the results in exposure order.
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix=thread_name) as pool:
        pending = deque()
        for exposure in exposures:
            check()
            pending.append(pool.submit(read, exposure))
            if len(pending) == 2 * workers:
                yield pending.popleft().result()
        while pending:
            check()
            yield pending.popleft().result()


def full_resolution_rescan(folder, rows, located, progress, *, decoded_frames=None):
    """Read native pixels near preview frames with a located but undecodable QR."""
    need = [cam for cam in (0, 1) if len({r[2] for r in rows[cam]}) < 3 and located[cam]]
    if not need:
        return rows
    from .hevc_frames import decode_pairs, packet_index, stereo_pairs

    index = packet_index(folder)
    if index is None:
        return rows
    times = sorted({t for cam in need for t in located[cam]})
    windows = []
    for t in times:
        if windows and t - FULL_RES_WINDOW_S <= windows[-1][1]:
            windows[-1][1] = t + FULL_RES_WINDOW_S
        else:
            windows.append([t - FULL_RES_WINDOW_S, t + FULL_RES_WINDOW_S])
    windows = windows[:FULL_RES_MAX_WINDOWS]
    window_ends = [hi for _, hi in windows]

    def inside(time_s):
        i = bisect_left(window_ends, time_s)
        return i < len(windows) and windows[i][0] <= time_s

    pairs, packets = stereo_pairs(index, inside)
    if not pairs:
        return rows
    progress(f'全分辨率复查头戴双目时间码 · 0 / {len(pairs)} 帧')
    check = getattr(progress, 'check_cancelled', lambda: None)
    exposures = (decoded_frames.pairs(pairs) if decoded_frames is not None and decoded_frames.covers(pairs)
                 else decode_pairs(folder, pairs, packets, native=True, check=check))
    readers = local()

    def read_exposure(exposure):
        pair, left, right = exposure
        if not hasattr(readers, 'detector'):
            readers.detector = cv2.QRCodeDetector()
            readers.aruco = getattr(cv2, 'QRCodeDetectorAruco', lambda: None)()
        result = []
        for cam, image, ns in ((0, left, pair['device_ns']), (1, right, pair.get('right_device_ns'))):
            if cam not in need or image is None or not ns:
                continue
            code = read_code_full(readers.detector, image, readers.aruco)
            if code:
                result.append((cam, (int(ns) / 1e9, *code)))
        return result

    def accept(count, found):
        for cam, reading in found:
            rows[cam].append(reading)
        if count == len(pairs) or count % 25 == 0:
            progress(f'全分辨率复查头戴双目时间码 · {count} / {len(pairs)} 帧')

    workers = max(1, min(4, (os.cpu_count() or 4) // 8, len(pairs) // 32))
    results = _scan_in_order(exposures, read_exposure, workers, check, thread_name='ego-qr-native')
    for count, found in enumerate(results, 1):
        accept(count, found)
    return rows

def ego_observations(folder, duration, progress, *, decoded_frames=None):
    rows = [[], []]
    located = [[], []]
    next_time = [-math.inf, -math.inf]
    readers = local()
    index = folder / 'derived/frames.jsonl'
    if not index.is_file():
        raise ValueError('请先整理录制，生成保留双目设备时间戳的预览帧')
    progress('扫描头戴双目时间码…')
    check = getattr(progress, 'check_cancelled', lambda: None)

    def selected_frames():
        with index.open(encoding='utf-8-sig') as stream:
            for line in stream:
                frame = json.loads(line)
                cam, time_s = frame['cam'], frame['t_s']
                if cam not in (0, 1) or time_s < next_time[cam]:
                    continue
                next_time[cam] = time_s + sample_interval(time_s, duration)
                yield frame

    def read_preview(frame):
        image = frame['image']
        if not re.fullmatch(rf'cam{frame["cam"]}/[0-9]+[.]jpg', image):
            return frame, None, False
        filename = folder / 'derived' / image
        if not filename.is_file():
            return frame, None, False
        pixels = cv2.imdecode(np.fromfile(filename, dtype=np.uint8), cv2.IMREAD_COLOR)
        if not hasattr(readers, 'detector'):
            readers.detector = cv2.QRCodeDetector()
        code = read_code(readers.detector, pixels)
        found = False
        if code is None and pixels is not None:
            try:
                found = readers.detector.detect(pixels)[0]
            except cv2.error:
                pass
        return frame, code, found

    workers = max(1, min(4, (os.cpu_count() or 4) // 8))
    results = _scan_in_order(selected_frames(), read_preview, workers, check, thread_name='ego-qr-preview')
    last_progress = -math.inf
    for frame, code, found in results:
        cam, time_s = frame['cam'], frame['t_s']
        if duration and time_s >= last_progress + 2:
            progress(f'扫描头戴双目时间码 · {min(100, max(0, 100*time_s/duration)):.0f}%')
            last_progress = time_s
        if code:
            rows[cam].append((frame['device_ns'] / 1e9, *code))
        elif found:
            located[cam].append(float(time_s))      # a QR quad is there but too small to read here
    return full_resolution_rescan(folder, rows, located, progress, decoded_frames=decoded_frames)


def sample_interval(time_s, duration):
    return INTERIOR_SAMPLE_SECONDS if duration and SCAN_SECONDS < time_s < duration - SCAN_SECONDS else SAMPLE_SECONDS


def exo_observations(path, progress):
    progress('扫描外视角 ' + path.name + ' 的时间码…')
    detector = cv2.QRCodeDetector()
    observations = []
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError('外视角文件没有视频流')
        stream = container.streams.video[0]
        duration = (float(stream.duration * stream.time_base) if stream.duration is not None and stream.time_base
                    else container.duration / av.time_base if container.duration is not None else None)
        origin = None
        next_pts = last_progress = -math.inf
        for frame in container.decode(stream):
            if frame.pts is None or not frame.time_base:
                continue
            pts = float(frame.pts * frame.time_base)
            if origin is None:
                origin = pts
            if pts + 1e-8 < next_pts:
                continue
            next_pts = pts + sample_interval(pts - origin, duration)
            elapsed = pts - origin
            if duration and elapsed >= last_progress + 2:
                progress(f'扫描 {path.name} 时间码 · {min(100, 100*elapsed/duration):.0f}%')
                last_progress = elapsed
            code = read_code(detector, frame.to_ndarray(format='bgr24'))
            if code:
                observations.append((pts, *code))
        if origin is None:
            raise ValueError('外视角视频缺少 PTS 时间基准')
    return observations


def fit_clock(rows, name):
    # Group repeated sightings into bursts. One burst can estimate offset only.
    rows = sorted(set(rows))
    if len({clock for _, _, clock, _ in rows}) < 3:
        raise ValueError(f'{name} 识别不足 3 个有效时间码')
    displays = {display for _, display, _, _ in rows}
    if len(displays) != 1:
        raise ValueError(f'{name} 混入不同页面的时间码，请用同一个屏幕、保持页面开启')
    groups = []
    for row in rows:
        if not groups or row[0] - groups[-1][-1][0] > BURST_GAP_SECONDS:
            groups.append([])
        if groups[-1] and row[2] < groups[-1][-1][2] - 0.05:
            raise ValueError(f'{name} 的二维码时间出现倒退')
        groups[-1].append(row)
    groups = [group for group in groups if len({row[2] for row in group}) >= 3]
    if not groups:
        raise ValueError(f'{name} 没有一段连续拍到至少 3 个时间码')
    origin = groups[0][0][0]
    anchors = []
    for group in groups:
        # Continuous visibility also provides independent observations over
        # time. Use disjoint windows so a continuously visible code is not
        # reduced to one anchor with no measurable drift.
        windows = [group]
        if group[-1][0] - group[0][0] > 4.0:
            windows = []
            for row in group:
                if not windows or row[0] - windows[-1][0][0] >= 4.0:
                    windows.append([])
                windows[-1].append(row)
        for window in windows:
            if len({row[2] for row in window}) < 3:
                continue
            center = median(row[0] for row in window)
            clock = center + median(row[2] - row[0] for row in window)
            anchors.append({'source_s': center, 'host_mono_s': clock, 'frames': len(window)})
    rate = 1.0
    drift = anchors[-1]['source_s'] - anchors[0]['source_s'] >= MIN_DRIFT_SPAN_SECONDS
    if drift:
        rate = ((anchors[-1]['host_mono_s'] - anchors[0]['host_mono_s']) /
                (anchors[-1]['source_s'] - anchors[0]['source_s']))
        if abs(rate - 1) > 0.01:
            raise ValueError(f'{name} 时钟速率差异常，请检查原视频 PTS 和二维码画面')
    used = [row for group in groups for row in group]
    host_origin = median(row[2] - rate * (row[0] - origin) for row in used)
    errors_ms = [abs(row[2] - host_origin - rate * (row[0] - origin)) * 1000 for row in used]
    return {
        'display_id': displays.pop(), 'mode': 'offset_and_drift' if drift else 'offset_only',
        'source_origin_s': origin, 'host_mono_at_origin_s': host_origin, 'scale': rate,
        'observations': len(used), 'anchors': anchors,
        'median_abs_residual_ms': median(errors_ms), 'max_abs_residual_ms': max(errors_ms),
        'max_display_rtt_ms': max(row[3] for row in used),
    }


STEREO_SHARED_CLOCK_STD_US = 100.0      # cam0/cam1 matched device_ns difference std below this: one clock
DISPLAY_TICK_MS = 40.0                  # the QR page advances its clock every 40 ms


def stereo_shared_clock(folder):
    """(shared, std_us, median_us): cam0 and cam1 device_ns of matched exposures differ by a constant (hardware sync)."""
    from .hevc_frames import packet_index
    index = packet_index(folder)
    if index is None:
        return False, None, None
    eyes = ([], [])
    with Path(index).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                eyes[int(row['camera'])].append(int(row['device_ns']))
    left, right = (np.asarray(sorted(e), np.int64) for e in eyes)
    if len(left) < 10 or len(right) < 10:
        return False, None, None
    i = np.clip(np.searchsorted(right, left), 1, len(right) - 1)
    j = np.where(np.abs(right[i] - left) < np.abs(right[i - 1] - left), i, i - 1)
    delta = (right[j] - left) / 1e3
    matched = delta[np.abs(delta) < 5000]
    if len(matched) < 10:
        return False, None, None
    std = float(matched.std())
    return std < STEREO_SHARED_CLOCK_STD_US, round(std, 3), round(float(np.median(matched)), 3)


def receipt_drift_model(folder, start):
    """Whole-recording least squares host_mono_s = a + b * (cam0 device_s - origin) from the receipt stamps."""
    from .hevc_frames import packet_index
    rows = []
    with Path(packet_index(folder)).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if int(row['camera']) == 0:
                    rows.append((int(row['device_ns']) / 1e9, start + float(row['time_s'])))
    rows.sort()
    x = np.asarray([r[0] for r in rows]); y = np.asarray([r[1] for r in rows])
    slope, intercept = np.polyfit(x - x[0], y, 1)
    resid = (y - (intercept + slope * (x - x[0]))) * 1000
    return dict(origin=float(x[0]), intercept=float(intercept), scale=float(slope),
                receipt_rms_ms=round(float(np.sqrt(np.mean(resid ** 2))), 3))


def offset_only_qr(folder, rows, name, start):
    """1-2 QR codes: drift/scale from the whole-recording receipt fit, offset from the codes. Lower quality."""
    rows = sorted(set(rows))
    codes = {clock for _, _, clock, _ in rows}
    displays = {display for _, display, _, _ in rows}
    if not codes:
        raise ValueError(f'{name} 没有识别到二维码时间码')
    if len(displays) != 1:
        raise ValueError(f'{name} 混入不同页面的时间码')
    fit = receipt_drift_model(folder, start)
    predicted = lambda source_s: fit['intercept'] + fit['scale'] * (source_s - fit['origin'])
    corrections = [clock - predicted(source_s) for source_s, _, clock, _ in rows]
    correction = float(median(corrections))
    errors = [abs(c - correction) * 1000 for c in corrections]
    return {'display_id': displays.pop(), 'mode': 'offset_only_qr', 'source_origin_s': fit['origin'],
            'host_mono_at_origin_s': fit['intercept'] + correction, 'scale': fit['scale'],
            'observations': len(rows), 'codes': len(codes), 'anchors': [],
            'offset_correction_ms': round(correction * 1000, 3),
            'estimated_precision_ms': round(DISPLAY_TICK_MS / 2 / math.sqrt(len(codes)), 1),
            'drift_source': 'host_receipt_linear_fit', 'receipt_rms_ms': fit['receipt_rms_ms'],
            'median_abs_residual_ms': median(errors), 'max_abs_residual_ms': max(errors),
            'max_display_rtt_ms': max(row[3] for row in rows)}


def recording_time(folder):
    meta = read_json(folder / 'metadata.json')
    if meta.get('session_id') != folder.name or meta.get('status') != 'recorded':
        raise ValueError('请选择一条已保存的本机录制')
    return meta, meta['start_mono_ns'] / 1e9, meta['duration_s']


def camera_clock(rows, name, source, start, duration):
    model = fit_clock(rows, name)
    if any(clock < start - 1 or clock > start + duration + 1 for _, _, clock, _ in rows):
        raise ValueError(f'{name} 的二维码时间超出所选录制，请核对是否同一次采集')
    return {'name': name, 'source_clock': source, **model}


def glove_clock(folder, start, duration):
    sides = read_json(folder / 'metadata.json').get('glove_sides', ['left'])
    kind = 'glove_right' if sides == ['right'] else 'glove'
    signals = folder / 'derived' / (kind + '_signals.npz')
    if not signals.is_file():
        raise ValueError('未找到手套接收时间轴，请先完成录制整理')
    with np.load(signals, allow_pickle=False) as data:
        receipt = data['time_s']
    if (not receipt.size or not np.isfinite(receipt).all() or
            (np.diff(receipt) < 0).any() or receipt[0] < 0 or receipt[-1] > duration):
        raise ValueError('手套接收时间轴缺失或无效')
    return {'source': 'serial_host_receipt', 'record_count': int(receipt.size),
            'hand_side': 'right' if kind == 'glove_right' else 'left',
            'host_mono_at_origin_s': start, 'scale': 1.0, 'first_session_s': float(receipt[0]),
            'last_session_s': float(receipt[-1]), 'internal_sample_clock_available': False,
            'sensor_to_receipt_offset_ms': None}


def clock_report(folder, display, cameras, glove):
    return {'schema': 'ego-qr-clock-v1', 'session_id': folder.name,
            'clock': 'recording_computer_monotonic_seconds', 'display_id': display,
            'camera_mapping': 'host_mono_s = host_mono_at_origin_s + scale * (source_s - source_origin_s)',
            'glove': glove, 'cameras': cameras,
            'stereo_scan_basis': 'derived_frame_pixels_with_original_device_timestamps',
            'clock_fit_validated_by_independent_stimulus': False}


def analyze(folder, videos=(), progress=lambda _: None, *, publish=True):
    folder = Path(folder)
    _, start, duration = recording_time(folder)
    scans = [(f'Ego CAM{cam}', 'device_timestamp_seconds', rows)
             for cam, rows in enumerate(ego_observations(folder, duration, progress))]
    scans.extend((path.name, 'video_pts_seconds', exo_observations(path, progress)) for path in videos)
    cameras = [camera_clock(rows, name, basis, start, duration) for name, basis, rows in scans]
    displays = {camera['display_id'] for camera in cameras}
    if len(displays) != 1:
        raise ValueError('Ego 双目和 EXO 须拍摄同一个持续开启的二维码页面')
    report = clock_report(folder, displays.pop(), cameras, glove_clock(folder, start, duration))
    if publish:
        dump_json(folder / 'derived' / REPORT, report)
    return report


def _live_exo_roles(meta):
    from .live_exo import ROLES

    configured = (meta.get('capture_sources') or {}).get('exo', {})
    saved = meta.get('exo_live', {})
    return [(number, role) for number, role in enumerate(ROLES, 1) if role in configured or role in saved]


def _automatic_scan_inputs(folder, meta):
    """Identify the immutable inputs that produced an automatic scan report."""
    from .hevc_frames import packet_index

    def signature(path):
        try:
            stat = path.stat() if path is not None else None
        except OSError:
            stat = None
        return [stat.st_size, stat.st_mtime_ns] if stat is not None else None

    sides = meta.get('glove_sides', ['left'])
    glove = 'glove_right' if sides == ['right'] else 'glove'
    files = ('camera.bin', 'camera-reads.csv', 'channels.json', 'derived/frames.jsonl',
             'derived/' + glove + '_signals.npz')
    basis = {'recordingClock': [meta['start_mono_ns'], meta['duration_s']],
             'pauses': [meta.get('excludedRanges'), meta.get('pauseStartedAtS')],
             'gloveSides': sides,
             'files': {name: signature(folder / name) for name in files},
             'packetIndex': signature(packet_index(folder)),
             'exo': {}}
    for _, role in _live_exo_roles(meta):
        row = meta.get('exo_live', {}).get(role, {})
        name = f'exo-live/{role}-live.mp4'
        basis['exo'][role] = [row.get('status'), row.get('video')]
        basis['files'][name] = signature(folder / name)
    return basis


def automatic_report_is_current(folder, report, *, report_mtime_ns=None):
    folder = Path(folder)
    if (not isinstance(report, dict) or report.get('schema') != 'ego-qr-clock-v1'
            or report.get('session_id') != folder.name):
        return False
    try:
        meta, _, _ = recording_time(folder)
        basis = _automatic_scan_inputs(folder, meta)
    except (OSError, ValueError, KeyError, TypeError):
        return False
    previous = report.get('inputBasis')
    if previous is not None:
        return previous == basis
    expected = 2 + len(basis['exo'])
    if report.get('expected_cameras', expected) != expected:
        return False
    # Local legacy reports predate the signature. Reject known source changes.
    return report_mtime_ns is None or all(not stamp or stamp[1] <= report_mtime_ns
                                          for stamp in basis['files'].values())


def analyze_recording(folder, progress, *, decoded_frames=None):
    """Automatically examine every source recorded in this session."""
    folder = Path(folder)
    meta, start, duration = recording_time(folder)
    input_basis = _automatic_scan_inputs(folder, meta)
    outcomes, models = [], {}

    def assess(name, basis, rows, error=None):
        outcome = dict(name=name, observations=len(rows), status='host_receipt', reason=error)
        if error is None:
            try:
                model = camera_clock(rows, name, basis, start, duration)
                outcome.update(observations=model['observations'], residual_ms=model['median_abs_residual_ms'])
                if model['median_abs_residual_ms'] > MAX_AUTO_MEDIAN_RESIDUAL_MS:
                    outcome['reason'] = '二维码残差过大，保留电脑接收时间'
                else:
                    models[name] = model
                    outcome['status'] = model['mode']
                    if model['mode'] == 'offset_only':
                        outcome['reason'] = '有效观察跨度不足，仅能估计偏移'
            except ValueError as exc:
                outcome['reason'] = str(exc)
        outcomes.append(outcome)

    try:
        ego_rows = ego_observations(folder, duration, progress, decoded_frames=decoded_frames)
        try:
            shared, std_us, median_us = stereo_shared_clock(folder)
        except (OSError, ValueError, KeyError):
            shared, std_us, median_us = False, None, None
        if shared:
            # cam0 / cam1 share one device clock (hardware-synced pair): their codes form one fit.
            pooled = ego_rows[0] + ego_rows[1]
            try:
                model = camera_clock(pooled, 'Ego CAM0+1', 'device_timestamp_seconds', start, duration)
            except ValueError as exc:
                model = None
                try:
                    model = dict(name='Ego CAM0+1', source_clock='device_timestamp_seconds',
                                 **offset_only_qr(folder, pooled, 'Ego 双目', start))
                except (OSError, ValueError, KeyError) as second:
                    reason = f'{exc}；{second}'
            for cam in range(2):
                name = f'Ego CAM{cam}'
                outcome = dict(name=name, observations=len(ego_rows[cam]), pooledObservations=len(pooled),
                               stereoClockStdUs=std_us, stereoClockMedianUs=median_us, status='host_receipt', reason=None)
                if model is None:
                    outcome['reason'] = reason
                elif model['median_abs_residual_ms'] > MAX_AUTO_MEDIAN_RESIDUAL_MS:
                    outcome['reason'] = '二维码残差过大，保留电脑接收时间'
                else:
                    models[name] = dict(model, name=name, pooled=True)
                    outcome.update(status=model['mode'], residual_ms=model['median_abs_residual_ms'])
                    if model['mode'] == 'offset_only_qr':
                        outcome['reason'] = (f"双目合计 {model['codes']} 个时间码：偏差来自二维码，快慢来自电脑接收时间拟合，"
                                             f"估计精度约 ±{model['estimated_precision_ms']} ms")
                    elif model['mode'] == 'offset_only':
                        outcome['reason'] = '有效观察跨度不足，仅能估计偏移'
                outcomes.append(outcome)
        else:
            for cam, rows in enumerate(ego_rows):
                assess(f'Ego CAM{cam}', 'device_timestamp_seconds', rows)
    except (OSError, ValueError, cv2.error) as exc:
        for cam in range(2):
            assess(f'Ego CAM{cam}', 'device_timestamp_seconds', [], str(exc))

    for number, role in _live_exo_roles(meta):
        name = f'EXO {number}'
        asset = meta.get('exo_live', {}).get(role, {})
        path = folder / 'exo-live' / f'{role}-live.mp4'
        video = f'exo-live/{path.name}'
        try:
            if asset.get('status') != 'saved' or asset.get('video') != video or path.resolve() != path or not path.is_file():
                raise ValueError('该路视频不完整或缺失')
            rows = exo_observations(path, progress)
            assess(name, 'video_pts_seconds', rows)
            outcomes[-1]['video'] = video
        except (OSError, ValueError, av.error.FFmpegError, cv2.error) as exc:
            assess(name, 'video_pts_seconds', [], str(exc))

    displays = {model['display_id'] for model in models.values()}
    left, right = models.get('Ego CAM0'), models.get('Ego CAM1')
    preferred = left['display_id'] if left and right and left['display_id'] == right['display_id'] else None
    display = next(iter(displays)) if len(displays) == 1 else preferred
    for outcome in outcomes:
        model = models.get(outcome['name'])
        if model and model['display_id'] != display:
            outcome.update(status='host_receipt', reason='相机拍到不同的二维码页面')
            models.pop(outcome['name'])

    try:
        glove = glove_clock(folder, start, duration)
    except (OSError, ValueError, KeyError) as exc:
        glove = {'source': 'unavailable', 'record_count': 0, 'sensor_to_receipt_offset_ms': None,
                 'error': str(exc)}
    count = sum(outcome['status'] == 'offset_and_drift' for outcome in outcomes)
    status = ('aligned' if count == len(outcomes) else 'partial' if count
              else 'offset_only' if models else 'host_receipt')
    report = clock_report(folder, display, list(models.values()), glove)
    report.update(status=status, method='automatic_session_sources', outcomes=outcomes,
                  drift_aligned_cameras=count, expected_cameras=len(outcomes),
                  inputBasis=input_basis)
    dump_json(folder / 'derived' / AUTO_REPORT, report)
    return report


EXO_SUFFIXES = {'.mp4', '.mov', '.m4v', '.webm'}


def exo_catalog(directory):
    return {path.name: path for path in directory.iterdir()
            if path.suffix.lower() in EXO_SUFFIXES and path.is_file() and
            not path.is_symlink() and path.resolve().parent == directory.resolve()} if directory.is_dir() else {}
