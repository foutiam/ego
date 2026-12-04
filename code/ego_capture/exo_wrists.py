"""Fixed monocular EXO camera: wrist-tag observations on every recorded EXO frame (01, read-only on the recording).

The EXO camera (metadata exo_live / recording_world.mono_exo_profiles, e.g. a "USB2.0 HD UVC WebCam") is fixed and
registered to the table ChArUco board, i.e. to the same world as the head stereo. While recording, the recorder only
kept ~10 Hz live samples (recording-world.jsonl exoMono / exoHands). Here every frame of exo-live/<role>-live.mp4 is
re-detected with the recorder's own detector and tag fit (recording_mono_exo.wrist_from_tags), placed in the world
with the recorded T_world_from_camera, and given a 1-sigma wrist error with the wristSigma rule (ego_capture.wrist_sigma):

    sigmaMm = max(FLOOR_MM, K_STEREO * leverMm * max(reprojPx, MONO_MIN_PX) / sidePx)   (best tag of the fit)
    sigmaDeg = degrees(atan(sigmaMm / leverMm))

K is an error scale (reprojection px -> wrist mm), fitted on the head stereo; it is not separately fitted for the EXO
camera (kCalibrated: false). The EXO tag fit itself uses the EXO camera's own intrinsics (exo-calibrations profile,
recorded in intrinsics). The tag->wrist offset is
taken as exact (user, 2026-11-30); fingers / palm are not observed by the EXO camera.

Clock: the EXO camera has no device clock. When the recorder's QR sync fitted the EXO video (derived/qr-auto-sync.json
camera 'EXO <n>', source_clock video_pts_seconds) the exposure time is that model applied to video_pts: the same QR
display clock the head stereo grid v2 uses (009: the source_pts receipt stamps lag it by ~177 ms). Otherwise the
host source_pts_s stamp is used and marked uncorrected. hostTimeS = (host mono - metadata.start_mono_ns) / 1e9, the
clock of the 01 grid's time_s.

Output: <session>/derived/exo-wrist-observations.json (schema ego-exo-wrist-observations-v1).
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[2] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[2] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import csv
import hashlib
import json
import math
import os
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import local

import numpy as np

SCHEMA = 'ego-exo-wrist-observations-v1'
FILE = 'derived/exo-wrist-observations.json'
VERSION = 'exo-wrists-20261201'    # 20261201: relaxed tag detector; ambiguous planar fits kept with their candidates and
                                  # resolved in the delivery by the head-stereo wrist prior + EXO continuity
# 20261130b: K note wording, grid-clock matching (v1.1 bundle)
PROFILE_DIR = _data_root.data_workspace() / 'outputs/capture-station/exo-calibrations'
MOVE_WARN_MM = 5.0
MOVE_WARN_DEG = 1.0
BOARD_CHECK_EVERY = 30          # offline board re-check: every Nth EXO frame
DETECTION_WORKERS = max(1, min(4, (os.cpu_count() or 4) // 8))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def exo_roles(session):
    meta = json.loads((Path(session) / 'metadata.json').read_text(encoding='utf-8'))
    live = meta.get('exo_live') or {}
    profiles = ((meta.get('recording_world') or {}).get('mono_exo_profiles') or {})
    return meta, {role: (row, profiles.get(role)) for role, row in live.items()
                  if (row or {}).get('status') == 'saved' and (Path(session) / row['video']).is_file()}


def recorded_extrinsics(session, role):
    """T_world_from_camera samples the recorder logged (recording-world.jsonl exoMono.<role>) and their spread."""
    poses, rms, anchors = [], [], Counter()
    path = Path(session) / 'recording-world.jsonl'
    if path.is_file():
        for line in path.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            mono = ((json.loads(line).get('exoMono') or {}).get(role) or {})
            if mono.get('state') == 'aligned' and mono.get('T_world_from_camera'):
                poses.append(np.asarray(mono['T_world_from_camera'], float))
                anchors[str(mono.get('anchor_id'))] += 1
                if mono.get('boardRmsPx') is not None:
                    rms.append(float(mono['boardRmsPx']))
    return poses, rms, anchors


def spread(poses, ref):
    if not poses:
        return None, None
    t = max(float(np.linalg.norm(p[:3, 3] - ref[:3, 3])) for p in poses) * 1000
    r = max(math.degrees(math.acos(np.clip((np.trace(ref[:3, :3].T @ p[:3, :3]) - 1) / 2, -1, 1))) for p in poses)
    return round(t, 2), round(r, 3)


STATION_FILE = _data_root.data_workspace() / 'outputs/capture-station/exo-clock-station.json'
STATION_FILE_REL = 'outputs/capture-station/exo-clock-station.json'
UNCORRECTED_SIGMA_MS = 200.0


def station_latency(session, role):
    """The station latency entry of this recording's EXO camera (by capture source id), or None."""
    try:
        meta = json.loads((Path(session) / 'metadata.json').read_text(encoding='utf-8'))
        source = (((meta.get('exo_live') or {}).get(role) or {}).get('source') or {}).get('id')
        cameras = json.loads(STATION_FILE.read_text(encoding='utf-8')).get('cameras') or {}
    except (OSError, ValueError):
        return None
    return cameras.get(source)


def exo_clock(session, role):
    """(mapping(video_pts_s, source_pts_s) -> host mono s, clock description)."""
    path = Path(session) / 'derived/qr-auto-sync.json'
    number = ''.join(ch for ch in role if ch.isdigit())
    try:
        report = json.loads(path.read_text(encoding='utf-8'))
        cam = next(c for c in report.get('cameras') or []
                   if c.get('name') == f'EXO {number}' and c.get('source_clock') == 'video_pts_seconds')
    except (OSError, ValueError, StopIteration):
        cam = None
    if cam is None:
        station = station_latency(session, role)
        if station is not None:
            lat = station['latencyMs'] / 1000
            return (lambda pts, src: src - lat), dict(
                mode='station_default', qr=False, latencyMs=station['latencyMs'], sigmaMs=station['sigmaMs'],
                mapping=dict(basis='source_pts_s', offsetS=-lat),
                source=station.get('source'), measuredOn=station.get('recording'), stationFile=STATION_FILE_REL,
                note='no QR model for this EXO camera: receipt stamps minus the station latency measured with QR')
        return (lambda pts, src: src), dict(mode='host_source_pts_uncorrected', qr=False, sigmaMs=UNCORRECTED_SIGMA_MS,
                                            mapping=dict(basis='source_pts_s', offsetS=0.),
                                            note='no QR model and no station latency: receipt stamps, latency unknown')
    o, h, k = float(cam['source_origin_s']), float(cam['host_mono_at_origin_s']), float(cam['scale'])
    return (lambda pts, src: h + k * (pts - o)), dict(
        mode='qr_' + cam.get('mode', 'model'), qr=True, observations=cam.get('observations'),
        mapping=dict(basis='video_pts_seconds', sourceOriginS=o, hostMonoAtOriginS=h, scale=k),
        medianAbsResidualMs=cam.get('median_abs_residual_ms'), maxAbsResidualMs=cam.get('max_abs_residual_ms'),
        source='derived/qr-auto-sync.json ' + cam['name'])



@lru_cache(maxsize=64)
def _cached_sha256(path, size, mtime_ns, ctime_ns):
    return sha256_file(path)


def _source_sha256(path):
    stat = path.stat()
    return _cached_sha256(path.resolve(), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _observation_clock(session, role, row, meta):
    to_host, clock = exo_clock(session, role)
    base = row.get('video_time_base') or '1/90000'
    numerator, denominator = (int(n) for n in str(base).split('/'))
    start = int(meta['start_mono_ns'])
    clock['mapping'].update(videoTimeBase=str(base), recordingStartMonoNs=start)

    def map_stamp(stamp):
        source_s = float(stamp['source_pts_s'])
        video_s = int(stamp['video_pts']) * numerator / denominator
        return to_host(video_s, source_s), source_s

    return clock, map_stamp, start


def _observation_times(path, clock, map_stamp, start):
    with path.open(encoding='utf-8', newline='') as stream:
        stamps = {int(row['frame']): row for row in csv.DictReader(stream)}

    times, lags = {}, []
    for index, stamp in stamps.items():
        if not (stamp.get('source_pts_s') and stamp.get('video_pts')):
            continue
        host_s, receipt_s = map_stamp(stamp)
        times[index] = round(host_s - start / 1e9, 5)
        if clock['qr']:
            lags.append(receipt_s - host_s)
    if lags:
        clock['receiptLagMs'] = dict(median=round(float(np.median(lags)) * 1000, 1),
                                     p10=round(float(np.percentile(lags, 10)) * 1000, 1),
                                     p90=round(float(np.percentile(lags, 90)) * 1000, 1),
                                     note='source_pts_s minus the QR-mapped exposure time')
    return times


def measured_exo(world_from_camera, camera_from_wrist, px, ids, contours, rows):
    """wrist (world) + sigma of one EXO tag fit (the best tag of the fit sets sigma)."""
    from ego_capture.wrist_sigma import FLOOR_MM, K_STEREO, MONO_MIN_PX, lever_mm
    pose = np.eye(4)
    pose[:3, :3] = np.asarray(camera_from_wrist['rotation'], float)
    pose[:3, 3] = camera_from_wrist['translationM']
    world = world_from_camera @ pose
    best = None
    for idx in ids:
        c = contours[idx]
        side_px = float(np.mean(np.linalg.norm(c - np.roll(c, 1, axis=0), axis=1)))
        lever = lever_mm(rows[idx])
        s = max(FLOOR_MM, K_STEREO * lever * max(px, MONO_MIN_PX) / side_px)
        if best is None or s < best[0]:
            best = (s, idx, side_px, lever)
    s, idx, side_px, lever = best
    return dict(wrist=dict(origin=np.round(world[:3, 3], 5).tolist(), axes=np.round(world[:3, :3].T, 6).tolist()),
                reprojPx=round(px, 3), sigmaMm=round(s, 2), sigmaDeg=round(math.degrees(math.atan(s / lever)), 2),
                sigmaTag=dict(tagId=idx, tagSizeMm=float(rows[idx]['side_m']) * 1000,
                              leverMm=round(lever, 1), sidePx=round(side_px, 2)))


def _ordered_detections(detector, frames, check):
    """Decode serially and retain a bounded number of independent detection jobs."""
    if DETECTION_WORKERS == 1:
        for index, gray in frames:
            check()
            yield detector(index, gray)
        return

    pending = deque()
    workers = ThreadPoolExecutor(max_workers=DETECTION_WORKERS, thread_name_prefix='qc-exo-tag')
    try:
        for index, gray in frames:
            check()
            pending.append(workers.submit(detector, index, gray))
            if len(pending) >= 2 * DETECTION_WORKERS:
                yield pending.popleft().result()
        while pending:
            check()
            yield pending.popleft().result()
    finally:
        workers.shutdown(wait=True, cancel_futures=True)


def observe(session, role, row, profile_ref, layouts, *, defer_clock=False, progress=lambda _: None):
    """Re-detect every EXO frame, optionally leaving clock binding for final QC."""

    import av
    import cv2
    from ego_capture import exo_calibration as calibration
    from ego_capture.fiducial_registration import detect_marker
    from ego_capture.recording_mono_exo import camera_from_board, wrist_from_tags
    from ego_capture.wrist_sigma import FLOOR_MM, K_STEREO, MONO_MIN_PX, lever_mm
    session = Path(session)
    meta = json.loads((session / 'metadata.json').read_text(encoding='utf-8'))
    square = float((meta.get('recording_world') or {}).get('square_mm') or 0) or None
    profile_path = PROFILE_DIR / profile_ref['profile_id']
    profile = calibration.read_profile(profile_path)
    video, stamps = session / row['video'], session / row['timestamps']
    poses, rms, anchors = recorded_extrinsics(session, role)
    if not poses:
        raise ValueError(f'{role}: the recording has no aligned EXO extrinsics (recording-world.jsonl exoMono)')
    world_from_camera = poses[len(poses) // 2]
    t_spread, r_spread = spread(poses, world_from_camera)
    rows = {int(r['idx']): r for layout in layouts.values() for r in layout['markers']}
    declared = Counter(tag['idx'] for layout in layouts.values() for tag in layout['markers'])
    worker = local()
    # Validate the configured board even if the video has no decodable frames.
    if square:
        calibration.validate_board_square(square)
    lens = None

    def decoded_frames(container):
        nonlocal lens
        for index, frame in enumerate(container.decode(video=0)):
            gray = frame.to_ndarray(format='gray')
            if lens is None:
                lens = calibration.load_intrinsics(profile, (gray.shape[1], gray.shape[0]))
            yield index, gray

    def detect_frame(index, gray):
        found = None
        if square and index % BOARD_CHECK_EVERY == 0:
            if not hasattr(worker, 'board'):
                worker.board = calibration._board(square)
                worker.detector = cv2.aruco.CharucoDetector(worker.board)
            try:
                found = camera_from_board(gray, worker.board, worker.detector, lens)
            except (cv2.error, ValueError, np.linalg.LinAlgError):
                pass
        detections = detect_marker(gray, refine=True, relaxed=True)
        counts = Counter(d['id'] for d in detections)
        contours = {d['id']: np.asarray(d['corners_px'], float) for d in detections
                    if counts[d['id']] == declared.get(d['id'], 0) == 1}
        hands = {}
        for side, layout in layouts.items():
            try:
                wrist = wrist_from_tags(layout['markers'], contours, lens, keep_ambiguous=True)
            except (cv2.error, ValueError, np.linalg.LinAlgError):
                wrist = None
            if wrist is None:
                ids = [m['idx'] for m in layout['markers'] if m['idx'] in contours]
                hands[side] = dict(status='no_marker' if not ids else 'fit_rejected', markerIds=ids)
                continue
            if wrist['status'] == 'fit_ambiguous':
                # both planar solutions; the delivery picks one with the head-stereo wrist / EXO continuity, else rejects
                hands[side] = dict(status='fit_ambiguous', markerIds=wrist['markerIds'],
                                   candidates=[measured_exo(world_from_camera, c['cameraFromWrist'],
                                                            float(c['reprojectionRmsPx']), wrist['markerIds'], contours, rows)
                                               for c in wrist['candidates']])
                continue
            hands[side] = dict(status='exo_mono_measured', markerIds=wrist['markerIds'],
                               **measured_exo(world_from_camera, wrist['cameraFromWrist'], float(wrist['reprojectionRmsPx']),
                                              wrist['markerIds'], contours, rows))
        board_check = (np.asarray(found[0], float), found[1]) if found is not None else None
        return dict(exoFrame=index, hostTimeS=None, hands=hands), board_check

    frames, board_checks = [], []
    check = getattr(progress, 'check_cancelled', lambda: None)
    progress(f'EXO 腕部检测 · {DETECTION_WORKERS} 路')
    with av.open(str(video)) as container:
        for entry, board_check in _ordered_detections(detect_frame, decoded_frames(container), check):
            frames.append(entry)
            if board_check is not None:
                board_checks.append(board_check)
            if len(frames) % 120 == 0:
                progress(f'EXO 腕部检测 · {len(frames)} 帧')
    progress(f'EXO 腕部检测 · {len(frames)} 帧完成')

    clock = None
    if not defer_clock:
        clock, map_stamp, start = _observation_clock(session, role, row, meta)
        times = _observation_times(stamps, clock, map_stamp, start)
        for frame in frames:
            frame['hostTimeS'] = times.get(frame['exoFrame'])
    offline = [p for p, _ in board_checks]
    off_t, off_r = spread(offline, world_from_camera)
    warn = []
    if t_spread is not None and (t_spread > MOVE_WARN_MM or r_spread > MOVE_WARN_DEG):
        warn.append(f'recorded EXO extrinsics moved {t_spread} mm / {r_spread} deg during the recording')
    if off_t is not None and (off_t > MOVE_WARN_MM or off_r > MOVE_WARN_DEG):
        warn.append(f'offline board re-check differs from the recorded extrinsics by up to {off_t} mm / {off_r} deg')
    extrinsics = dict(T_world_from_camera=np.round(world_from_camera, 9).tolist(), source='recording-world.jsonl exoMono',
                      anchorIds=dict(anchors), samples=len(poses),
                      boardRmsPx=dict(median=round(float(np.median(rms)), 3), max=round(float(max(rms)), 3)) if rms else None,
                      recordedSpread=dict(translationMm=t_spread, rotationDeg=r_spread),
                      offlineBoardCheck=dict(frames=len(offline), every=BOARD_CHECK_EVERY,
                                             maxTranslationMm=off_t, maxRotationDeg=off_r,
                                             rmsPxMedian=round(float(np.median([r for _, r in board_checks])), 3)
                                             if board_checks else None),
                      warnLimit=dict(translationMm=MOVE_WARN_MM, rotationDeg=MOVE_WARN_DEG),
                      status='warning' if warn else 'ok', warnings=warn)
    return dict(schema=SCHEMA, version=VERSION, role=role, recordingId=session.name,
                camera=dict(label=((row.get('source') or {}).get('label')), sourceId=(row.get('source') or {}).get('id')),
                video=dict(path=row['video'], sha256=_source_sha256(video), frames=len(frames)),
                timestamps=dict(path=row['timestamps'], sha256=_source_sha256(stamps), clock=clock),
                intrinsics=dict(path=str(_data_root.rel(profile_path, PROFILE_DIR.parents[2])).replace('\\', '/'),
                                sha256=sha256_file(profile_path), model=(profile.get('intrinsics') or {}).get('model'),
                                holdoutRmsPx=(profile.get('intrinsics') or {}).get('holdout_rms_px')),
                extrinsics=extrinsics,
                sigmaModel=dict(rule='ego_capture.wrist_sigma, best tag of the fit', kStereo=K_STEREO,
                                monoMinPx=MONO_MIN_PX, floorMm=FLOOR_MM, kCalibrated=False,
                                note='K is the error scale (reprojection px -> wrist mm) fitted on the head stereo (009), '
                                     'not separately fitted for the EXO camera; the EXO tag fit uses the EXO camera\'s own '
                                     'intrinsics (see intrinsics)'),
                offsetError=dict(source='user_declared', valueMm=0.),
                frames=frames)


def _publish_observations(path, doc):
    # An 01 publication worker and QC can both refresh this recording.
    with NamedTemporaryFile(dir=path.parent, prefix=path.stem + '-', suffix='.tmp', delete=False,
                            mode='w', encoding='utf-8') as stream:
        tmp = Path(stream.name)
        try:
            stream.write(json.dumps(doc, separators=(',', ':')))
            stream.close()
            os.replace(tmp, path)
        finally:
            stream.close()
            tmp.unlink(missing_ok=True)


def _observations_match(session, doc, role, row, profile_ref):
    if (doc.get('schema'), doc.get('version'), doc.get('recordingId'), doc.get('role')) != (
            SCHEMA, VERSION, session.name, role):
        return False
    video, timestamps = doc.get('video') or {}, doc.get('timestamps') or {}
    if video.get('path') != row['video'] or timestamps.get('path') != row.get('timestamps'):
        return False
    profile = PROFILE_DIR / profile_ref['profile_id'] if profile_ref else None
    if profile and profile.is_file() and (doc.get('intrinsics') or {}).get('sha256') != _source_sha256(profile):
        return False
    return (_source_sha256(session / row['video']) == video.get('sha256') and
            _source_sha256(session / row['timestamps']) == timestamps.get('sha256'))


def _refresh_clock(session, path, doc, meta, role, row, profile_ref):
    """Return a cache status, or None when the saved detections cannot be reused."""
    if not _observations_match(session, doc, role, row, profile_ref):
        return None
    timestamps = doc['timestamps']
    clock, map_stamp, start = _observation_clock(session, role, row, meta)
    old = timestamps.get('clock')
    old = old if isinstance(old, dict) else {}
    same_mode = all(old.get(key) == clock.get(key) for key in ('mode', 'qr', 'sigmaMs', 'latencyMs'))
    if same_mode and old.get('mapping') == clock['mapping']:
        return 'present'

    frames = doc['frames']
    times = _observation_times(session / row['timestamps'], clock, map_stamp, start)
    if (same_mode and old.get('receiptLagMs') == clock.get('receiptLagMs') and
            all(frame['hostTimeS'] == times.get(frame['exoFrame']) for frame in frames)):
        # Older or equivalent coefficient records retain their bytes when the result agrees.
        return 'present'

    for frame in frames:
        frame['hostTimeS'] = times.get(frame['exoFrame'])
    timestamps['clock'] = clock
    _publish_observations(path, doc)
    return 'remapped'


def _spatial_inputs(session, meta):
    return (float((meta.get('recording_world') or {}).get('square_mm') or 0),
            _source_sha256(session / 'recording-world.jsonl'))


def prepare_exo_wrists(session, layouts, *, progress=lambda _: None):
    """Compute a candidate without reading the QR clock or touching published observations."""
    session = Path(session)
    if not layouts:
        return None
    meta, roles = exo_roles(session)
    if not roles:
        return None
    role, (row, profile_ref) = sorted(roles.items())[0]
    if not profile_ref:
        return None
    doc = read(session)
    if doc is not None and _observations_match(session, doc, role, row, profile_ref):
        return None
    inputs = _spatial_inputs(session, meta)
    doc = observe(session, role, row, profile_ref, layouts, defer_clock=True, progress=progress)
    return layouts, inputs, doc


def ensure_exo_wrists(session, *, force=False, prepared=None, progress=lambda _: None):
    """Reuse or refresh observations for the first saved EXO camera of this recording."""
    session = Path(session)
    meta, roles = exo_roles(session)
    if not roles:
        return 'no_exo'
    role, (row, profile_ref) = sorted(roles.items())[0]
    path = session / FILE
    doc = None if force else read(session)
    if doc is not None:
        status = _refresh_clock(session, path, doc, meta, role, row, profile_ref)
        if status is not None:
            return status
    if not profile_ref:
        return f'{role}: no intrinsics profile'
    world = session / 'derived/world-recording.json'
    if not world.is_file():
        return 'no_world'
    layouts = (json.loads(world.read_text(encoding='utf-8')).get('inputs') or {}).get('wristLayouts') or {}
    if not layouts:
        return 'no_wrist_layout'
    if prepared is not None:
        candidate_layouts, spatial_inputs, candidate = prepared
        if (candidate_layouts == layouts and spatial_inputs == _spatial_inputs(session, meta)
                and _observations_match(session, candidate, role, row, profile_ref)):
            status = _refresh_clock(session, path, candidate, meta, role, row, profile_ref)
            if status == 'remapped':
                return 'built'
    _publish_observations(path, observe(session, role, row, profile_ref, layouts, progress=progress))
    return 'built'


def read(session):
    try:
        return json.loads((Path(session) / FILE).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------------ delivery annotations

MATCH_MS = 33.4


def grid_clock_basis(manifest):
    """'exposure' when the 01 grid time_s is a QR-corrected exposure clock (grid v2 device_ns_qr_*), else 'receipt'
    (grid v1, or grid v2 fitted to the host receipt stamps): the head-stereo receipt latency (~180 ms) is then still in
    time_s."""
    sampling = manifest.get('sampling') or {}
    contract = sampling.get('samplingContract') or sampling.get('contract') or {}
    kind = str((contract.get('frameClock') or {}).get('kind') or '')
    return 'exposure' if kind.startswith('device_ns_qr_') else 'receipt'


def exo_match_times(doc, basis):
    """EXO frame times on the clock of the grid (2026-11-30 fix). hostTimeS is the EXO exposure time (QR model or
    receipt minus the station latency); a receipt-clock grid is matched against the EXO receipt time instead, so both
    streams carry the same latency (008: a -209 ms mismatch before this fix)."""
    exposure = np.asarray([np.nan if f['hostTimeS'] is None else f['hostTimeS'] for f in doc['frames']], float)
    mode = (doc.get('timestamps') or {}).get('clock')
    mode = mode if isinstance(mode, dict) else {}
    if basis == 'exposure':
        return exposure, 0.0
    if mode.get('mode') == 'station_default':
        shift = float(mode.get('latencyMs') or 0) / 1000
    elif mode.get('qr'):   # QR EXO clock against a receipt grid: add back the measured EXO receipt lag
        shift = float(((mode.get('receiptLagMs') or {}).get('median')) or 0) / 1000
    else:                  # receipt stamps already (uncorrected) or an older document: nothing to add back
        shift = 0.0
    return exposure + shift, shift


def delivery_exo(manifest, session, *, project):
    """(exoObservations block, {side: exoWrists block}) for a delivery, or (None, None) without EXO observations."""
    doc = read(session)
    frames = (manifest.get('sampling') or {}).get('frames') or []
    if doc is None or not frames:
        return None, None
    obs_path = Path(session) / FILE
    rel = lambda p: str(_data_root.rel(Path(p).resolve(), Path(project).resolve())).replace('\\', '/')
    session_rel = lambda p: rel(Path(session) / p)
    exo = dict(schema='ego-01-exo-observations-v1', role=doc['role'], camera=doc['camera'],
               video=dict(doc['video'], path=session_rel(doc['video']['path'])),
               timestamps=dict(doc['timestamps'], path=session_rel(doc['timestamps']['path'])),
               intrinsics=doc['intrinsics'], extrinsics=doc['extrinsics'],
               world='same as worldFrame (table ChArUco board)',
               observations=dict(path=rel(obs_path), sha256=sha256_file(obs_path), schema=doc['schema'],
                                 version=doc['version']),
               sigmaModel=doc['sigmaModel'], offsetError=doc['offsetError'],
               match=dict(rule='nearest EXO frame to the grid frame time_s (host clock)', toleranceMs=MATCH_MS))
    exo['sha256'] = canonical(exo)
    basis = grid_clock_basis(manifest)
    times, shift = exo_match_times(doc, basis)
    clock = (doc.get('timestamps') or {}).get('clock')
    clock = clock if isinstance(clock, dict) else {}
    speed = {s: exo_speed(doc, s) for s in {s for f in doc['frames'] for s in f['hands']}}
    sides = sorted({s for f in doc['frames'] for s in f['hands']})
    out = {}
    for side in sides:
        rows, pending = [], []
        for i, g in enumerate(frames):
            t = float(g['time_s'])
            j = int(np.nanargmin(np.abs(times - t))) if np.isfinite(times).any() else None
            dt = None if j is None else (times[j] - t) * 1000
            base = dict(gridIndex=i, hostTimeS=round(t, 5))
            if j is None or abs(dt) > MATCH_MS:
                rows.append(dict(base, exoFrame=None, dtMs=None, wrist=None, sigmaMm=None, sigmaDeg=None,
                                 status='no_exo_frame', reason=f'no EXO frame within {MATCH_MS} ms'))
                continue
            h = doc['frames'][j]['hands'].get(side) or {}
            e = dict(base, exoFrame=j, dtMs=round(float(dt), 2), markerIds=h.get('markerIds') or [])
            if h.get('status') == 'fit_ambiguous':
                pending.append((len(rows), i, h))
            if h.get('status') == 'exo_mono_measured':
                e.update(wrist=h['wrist'], reprojPx=h['reprojPx'], sigmaMm=h['sigmaMm'], sigmaDeg=h['sigmaDeg'],
                         status='measured', sigmaTag=h['sigmaTag'])
                if not clock.get('qr'):
                    # internal (fusion only): the clock uncertainty and the EXO wrist's own speed around this frame
                    e.update(clockMode=clock.get('mode'), sigmaTimeMs=clock.get('sigmaMs') or UNCORRECTED_SIGMA_MS,
                             speedMps=speed[side].get(j))
            else:
                e.update(wrist=None, reprojPx=None, sigmaMm=None, sigmaDeg=None, status=h.get('status') or 'no_marker',
                         reason=h.get('status') or 'no_marker')
            rows.append(e)
        resolve_ambiguous(rows, pending, manifest, side, clock, speed[side])
        vals = [r['sigmaMm'] for r in rows if r.get('sigmaMm') is not None]
        block = dict(schema='ego-01-exo-wrists-v1', side=side, frame='world (worldFrame), wrist point',
                     source='exoObservations', exoObservationsSha256=exo['sha256'],
                     clock=dict(exo=doc['timestamps']['clock'], grid='sampling.frames[].time_s (host clock)', toleranceMs=MATCH_MS,
                                gridBasis=basis, exoShiftMs=round(shift * 1000, 3),
                                rule='EXO frames matched on the grid clock: receipt grids against the EXO receipt time'),
                     summary=dict(frames=len(rows), measured=len(vals),
                                  medianSigmaMm=round(float(np.median(vals)), 2) if vals else None,
                                  p90SigmaMm=round(float(np.percentile(vals, 90)), 2) if vals else None),
                     frames=rows)
        block['sha256'] = canonical(block)
        out[side] = block
    return exo, out


# 2026-12-01: an ambiguous planar EXO fit (two candidates within 0.5 px, > 15 deg apart) is resolved only by a prior:
# the head-stereo wrist of the same grid neighbourhood (status stereo_supported / consistent, within PRIOR_GRID frames),
# else an already measured / resolved EXO wrist within CHAIN_S. A candidate is taken when it is within PICK_MAX_DEG of
# the prior and every other one is more than PICK_RATIO times farther; otherwise the frame stays fit_rejected.
PRIOR_GRID = 3
CHAIN_S = 0.3
PICK_MAX_DEG = 30.
PICK_RATIO = 2.
TRUSTED_STEREO = ('stereo_supported', 'consistent')


def _rot_deg(a, b):
    return float(np.degrees(np.arccos(np.clip((np.trace(np.asarray(a).T @ np.asarray(b)) - 1) / 2, -1, 1))))


def pick_candidate(candidates, prior):
    """(index or None, angles to the prior): the candidate within PICK_MAX_DEG whose rivals are PICK_RATIO x farther."""
    angles = [_rot_deg(np.asarray(c['wrist']['axes']).T, prior) for c in candidates]
    k = int(np.argmin(angles))
    if angles[k] < PICK_MAX_DEG and all(a > PICK_RATIO * angles[k] for j, a in enumerate(angles) if j != k):
        return k, angles
    return None, angles


def resolve_ambiguous(rows, pending, manifest, side, clock, speed):
    """In place: rows[r] for each (r, grid index, hand) in pending become 'measured' (with 'ambiguity' saying how) or
    'fit_rejected' (ambiguous planar fit, no usable prior)."""
    stereo = ((manifest.get('ports') or {}).get('handSamples') or {}).get('wrists') or []

    def stereo_prior(i):
        for d in sorted(range(-PRIOR_GRID, PRIOR_GRID + 1), key=abs):
            k = i + d
            if 0 <= k < len(stereo) and (stereo[k] or {}).get('status') in TRUSTED_STEREO and stereo[k].get('worldFromWrist'):
                return np.asarray(stereo[k]['worldFromWrist']['rotation'], float), k
        return None

    def accept(r, h, k, angles, how):
        c = h['candidates'][k]
        rows[r].update(wrist=c['wrist'], reprojPx=c['reprojPx'], sigmaMm=c['sigmaMm'], sigmaDeg=c['sigmaDeg'],
                       sigmaTag=c['sigmaTag'], status='measured', reason=None,
                       ambiguity=dict(resolvedBy=how, candidateAnglesToPriorDeg=[round(a, 1) for a in angles]))
        if not clock.get('qr'):
            rows[r].update(clockMode=clock.get('mode'), sigmaTimeMs=clock.get('sigmaMs') or UNCORRECTED_SIGMA_MS,
                           speedMps=speed.get(rows[r]['exoFrame']))

    left = []
    for r, i, h in pending:
        prior = stereo_prior(i)
        k, angles = pick_candidate(h['candidates'], prior[0]) if prior else (None, None)
        if k is not None:
            accept(r, h, k, angles, f'head_stereo_wrist_grid_{prior[1]}')
        else:
            left.append((r, i, h))
    changed = True
    while left and changed:
        changed, still = False, []
        for r, i, h in left:
            t = rows[r]['hostTimeS']
            near = sorted((x for x in rows if x.get('status') == 'measured' and x.get('wrist') and x['gridIndex'] != i
                           and abs(x['hostTimeS'] - t) <= CHAIN_S), key=lambda x: abs(x['hostTimeS'] - t))
            k, angles = pick_candidate(h['candidates'], np.asarray(near[0]['wrist']['axes']).T) if near else (None, None)
            if k is not None:
                accept(r, h, k, angles, f'exo_continuity_grid_{near[0]["gridIndex"]}')
                changed = True
            else:
                still.append((r, i, h))
        left = still
    for r, i, h in left:
        rows[r].update(status='fit_rejected', reason='planar ambiguity unresolved (no head-stereo / EXO prior close enough)')


SPEED_WINDOW_S = 0.2


def exo_speed(doc, side):
    """{exo frame index: wrist speed m/s} from the nearest measured EXO neighbours within SPEED_WINDOW_S."""
    pts = [(i, f['hostTimeS'], np.asarray(f['hands'][side]['wrist']['origin'], float)) for i, f in enumerate(doc['frames'])
           if f['hostTimeS'] is not None and (f['hands'].get(side) or {}).get('status') == 'exo_mono_measured']
    out = {}
    for k, (i, t, p) in enumerate(pts):
        near = [q for q in (pts[k - 1] if k else None, pts[k + 1] if k + 1 < len(pts) else None)
                if q is not None and 0 < abs(q[1] - t) <= SPEED_WINDOW_S]
        if near:
            out[i] = float(np.median([np.linalg.norm(q[2] - p) / abs(q[1] - t) for q in near]))
    return out


def canonical(value):
    data = json.dumps({k: v for k, v in value.items() if k != 'sha256'}, sort_keys=True, separators=(',', ':'),
                      allow_nan=False, ensure_ascii=False)
    return hashlib.sha256(data.encode('utf-8')).hexdigest()
