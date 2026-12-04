"""Recording, device calibration, and session processing for the Ego workbench."""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[2] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[2] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import csv
import hashlib
import math
import tempfile
import json
import mimetypes
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse

import av
from pathlib import Path
from functools import lru_cache

ROOT = Path(__file__).resolve().parents[2]
_CODE = str(ROOT / 'code')
if _CODE not in sys.path:
    sys.path.insert(0, _CODE)
_SCRIPTS = str(ROOT / 'scripts')
if _SCRIPTS not in sys.path:
    sys.path.append(_SCRIPTS)

from visuotactile.protocol import VisioDecoder                            # noqa: E402
from visuotactile.pipeline import (process_session, build_dataset,        # noqa: E402
                                   delete_dataset, read_json,
                                   read_jsonl, validate_annotations)
from visuotactile.storage import session_path, dump_json                  # noqa: E402

from ego_capture import station_paths
from ego_capture.station_devices import StationDevices                # noqa: E402

WEB = ROOT / 'web/ego-workbench/capture'
CONFIG = ROOT / 'code/ego_capture/capture_config.json'
ROUTE = '/ego-capture'
QR_EXO = _data_root.data_workspace() / 'data/ego/qr-exo'
QR_JOB = '二维码时钟对齐'
# Live head-stereo captures (card 「采集并计算」): detected corners + result per capture, for offline review (2026-11-30).
HEAD_STEREO_CAPTURES = ROOT / 'tmp/stereo-dedicated/live-captures'


@lru_cache(maxsize=96)
def _session_catalog_document(path, revision, size):
    # Older QC writers used NaN for unavailable metrics. Keep the list valid JSON.
    value = json.loads(path.read_text(encoding='utf-8-sig'), parse_constant=lambda _: None)
    return value if isinstance(value, dict) else None


def _session_catalog_object(path):
    try:
        stat = path.stat()
        return _session_catalog_document(path, stat.st_mtime_ns, stat.st_size)
    except (OSError, ValueError):
        return None


@lru_cache(maxsize=12)
def _world_summary(path, revision, size):
    data = read_json(path)
    return dict(worldId=data['worldId'], mode=data['inputs']['mode'],
                validFrames=data['validFrames'], totalFrames=data['totalFrames'])


def world_summary(folder):
    path = folder/'derived/world-recording.json'
    if not path.is_file():
        path = folder/'derived/world-frame.json'
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return _world_summary(path, stat.st_mtime_ns, stat.st_size)


def _recording_clock_options(session, metadata):
    # Match the 01 delivery: external browser captures may use only their own clock evidence.
    if metadata.get('recording_origin') == 'browser_matrixhand_plus_seeker':
        return {'station_path': Path(session) / 'glove-clock-station.json'}
    return {}


def sha256_file(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


_ORIGIN_LOG_LOCK = threading.Lock()


_ORIGIN_LOGGED_DEVIATIONS = set()


def _log_origin_rejection(diag):
    """Record a non-canonical Origin. Rejections are always written (rare and
    security-relevant); an accepted loopback deviation is written once per
    distinct (path, origin) per server run. The token is never logged.

    Purpose (2026-09-17): all button POSTs failed with a bare 'Origin rejected'
    while GET polling worked, so the actual browser-side Origin value had to
    become visible before the mismatch could be fixed. That diagnosis is done
    (do_POST now documents the portless loopback deviation), but appending one
    line per button POST kept growing
    outputs/capture-station/logs/origin-rejections.jsonl (363 lines / 86 KB by
    2026-09-21) with no recording running. Streaming must not accumulate
    records, so only the first occurrence of each distinct deviation is kept;
    rejections are never deduplicated away."""
    accepted = diag.get('verdict') != 'rejected'
    try:
        log_dir = _data_root.data_workspace() / 'outputs/capture-station/logs'
        log_dir.mkdir(parents=True, exist_ok=True)
        with _ORIGIN_LOG_LOCK:
            if accepted:
                key = (diag.get('path'), diag.get('actual_origin'))
                if key in _ORIGIN_LOGGED_DEVIATIONS:
                    return
                _ORIGIN_LOGGED_DEVIATIONS.add(key)
            with (log_dir / 'origin-rejections.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(diag, ensure_ascii=False) + '\n')
    except OSError:
        pass
    print(('ORIGIN_REJECTED ' if not accepted else 'ORIGIN_LOOPBACK_ACCEPTED ')
          + json.dumps(diag, ensure_ascii=False), flush=True)


QC_JOB = '整理录制数据（QC）'
QC_STAGES = ('preview', 'spatial', 'timing')
_HEAD_STEREO_PROGRESS_LOCK = threading.Lock()


class QCCancelled(Exception):
    pass


class Application:
    def __init__(self, config_path=CONFIG, *, port=8793, standalone=False, connect_devices=True):
        self.config_path = Path(config_path).resolve()
        self.config = read_json(self.config_path)
        self.active_path_values = station_paths.values(self.config)
        self.config['port'] = port
        # data folders (output_root, import/export roots, exo files) resolve against the data workspace (mirror
        # layout, 2026-12-02); the station config keeps its relative paths
        base = self.config_base = self.config_path.parent if standalone else _data_root.data_workspace()
        self.standalone = standalone
        self.connect_devices = connect_devices
        self.qr_phone_url = None
        self.root = (base / self.config['output_root']).resolve()
        self.inbox = (base / self.config.get('import_root', str(self.root / 'imports') if standalone
                                             else 'data/ego/imports')).resolve()
        self.exo_root = (base / self.config.get('exo_video_root', str(self.root / 'exo-inbox') if standalone
                                                 else str(QR_EXO))).resolve()
        self.exo_profiles = (base / self.config.get('exo_profile_root', str(self.root / 'exo-calibrations'))).resolve()
        self.export_root = (base / self.config.get('export_root', str(self.root / 'exports'))).resolve()
        self.exo_video_files = self._configured_files(base, 'exo_video_files')
        self.exo_profile_files = self._configured_files(base, 'exo_profile_files')
        for directory in (self.inbox, self.exo_root, self.exo_profiles, self.export_root):
            directory.mkdir(parents=True, exist_ok=True)
        self.config['output_root'] = str(self.root)
        replay = self.config.get('replay_source')
        self.config['replay_source'] = str((base / replay).resolve()) if replay else ''
        runtime = self.config.get('qnbot_runtime_python')
        if runtime:
            code = self.config_path.parent if standalone else _data_root.code_root()   # a runtime is code, not data
            self.config['qnbot_runtime_python'] = str((code / runtime).resolve())
        (self.root / 'sessions').mkdir(parents=True, exist_ok=True)

        self.token = secrets.token_urlsafe(24)
        self.job = None
        self.lock = threading.Lock()
        self.world = None
        self.capture_world = None
        self.depth = None           # DepthRunner, created on first depth API call
        self.tracker = None         # DepthTracker, created on first track API call
        self.event_jobs = {}
        self.git_commit = self._git_commit()
        self.qc_cancel = None
        self.intake_exo_jobs = {}
        from ego_capture.segment_publications import SegmentPublications

        self.segment_publications = SegmentPublications(self.segments(), self.root if standalone else ROOT)
        self.devices = StationDevices(self.config)
        from ego_capture.timing_calibration import Calibration
        self.timing_calibration = Calibration(self)
        from ego_capture import qr_display as _qr      # iPad tap sync: taps go to the active recording (2026-12-01)
        _qr.set_tap_target(lambda: session.path if (session := self.devices.session) else None,
                           guidance=self.timing_calibration.guidance)
        self.queue_interrupted_exo()
        self.segment_publications.recover()
        if connect_devices:
            self.devices.launch()

    def path_settings(self):
        saved = station_paths.values(read_json(self.config_path))
        effective = dict(output_root=str(self.root), import_root=str(self.inbox),
                         export_root=str(self.export_root), exo_video_root=str(self.exo_root),
                         exo_profile_root=str(self.exo_profiles),
                         qnbot_runtime_python=self.config.get('qnbot_runtime_python') or '',
                         replay_source=self.config.get('replay_source') or '')
        return dict(values=saved, effective=effective, base=str(self.config_base),
                    restartRequired=saved != self.active_path_values)

    def save_paths(self, updates):
        with self.lock:
            current = read_json(self.config_path)
            updated = station_paths.update(current, updates, self.config_base)
            if updated != current:
                dump_json(self.config_path, updated)
        return self.path_settings()

    def segments(self):
        from workflow_segments import Segments
        if self.standalone:
            return Segments(viewer=self.root / 'workflow-viewer', project=self.config_base,
                            registry=self.root / 'sessions', capture_root=self.root, standalone=True)
        return Segments(capture_root=self.root)


    @staticmethod
    def _git_commit():
        try:
            out = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'],
                                 cwd=str(ROOT), capture_output=True, text=True,
                                 timeout=5, check=True)
            return out.stdout.strip()
        except Exception:
            return 'unknown'

    def depth_module(self):
        from ego_capture import depth_model
        if self.depth is None:
            self.depth = depth_model.DepthRunner()
        return depth_model

    def depth_runner(self):
        self.depth_module()
        return self.depth

    def depth_tracker(self):
        """Lazily create the Z(t) tracker bound to the newest CAM0 frame and
        the threshold-only glove contact candidate (not a ground truth)."""
        dm = self.depth_module()
        if self.tracker is None:
            self.tracker = dm.DepthTracker(
                self.depth,
                frame_source=lambda: self.devices.latest[0],
                contact_source=lambda: self.devices.state['glove'].get('contact_candidate'))
        return self.tracker

    def open_qnbot_calibration(self):
        raise ValueError('官方 QnBot 串口标定已停用：Console 会连接 COM3 telemetry，真实手套数据应走本采集站 COM8 external bridge')

    def world_space(self):
        from ego_capture.world_space import LiveWorld
        with self.lock:
            if self.world is None:
                self.world = LiveWorld(self)
        return self.world

    def recording_world(self):
        from ego_capture import exo_station, recording_world

        with self.lock:
            if self.capture_world is None:
                self.capture_world = recording_world.RecordingWorld(self, exo_station.square_mm(self))
            return self.capture_world

    def set_table_square(self, square, *, fixed_settings=None):
        from ego_capture import exo_station

        with self.devices.lock:
            if self.devices.session:
                raise ValueError('请先结束录制，再修改 ChArUco 格长')
            fixed = self.world_space() if fixed_settings is not None or self.world is not None or (
                self.root / 'calibration/world-space.json').is_file() else None
            result = None
            if fixed_settings is not None:
                result = fixed.save(dict(fixed_settings, table_square_mm=square))
            elif fixed is not None:
                config = fixed.snapshot()['config']
                if config['table_square_mm'] != square:
                    fixed.save(dict(config, table_square_mm=square, table_confirmed=False))
            exo_station.store_square(self, square)
            if self.capture_world is not None:
                self.capture_world.set_table_square(square)
            return result

    def start_world_recording(self, path, data):
        touch_map_id = data.pop('touch_map_id', None) or None    # live hand card choice; None = latest station version
        # Live card choice of the head-stereo profile version; None = the headset's latest. Checked before capture.
        head_stereo_version = self.head_stereo_choice(data.pop('head_stereo_version', None))
        session_id = self._start_world_recording(path, data)
        self.capture_bindings(session_id, touch_map_id, head_stereo_version=head_stereo_version)
        return session_id

    def capture_bindings(self, session_id, touch_map_id=None, *, head_stereo_version=None):
        """Write the recording's calibration bindings when capture starts (01 delivery only reads them): the glove
        touch map (chosen in the live hand card, else the latest version of the station 档案), the wrist tag
        profile in effect now and the head-stereo profile of the headset (chosen version, else its latest).
        A failure is logged and left for post-processing; capture never stops for it."""
        from ego_capture import exo_station, glove_touch_maps as gtm, wrist_profiles as wp, timing_profiles
        out = {}
        for name, call in (('touchMap', lambda: gtm.capture_binding(session_id, touch_map_id)),
                           ('wristProfile', lambda: wp.capture_binding(session_id, root=self.root)),
                           ('headStereoProfile', lambda: self.bind_head_stereo(session_id, head_stereo_version)),
                           ('boardCarrier', lambda: exo_station.record_board_carrier(self, session_id))):
            try:
                out[name] = call()
            except (OSError, ValueError, KeyError) as error:
                out[name] = dict(error=str(error))
                print(f'[capture] {session_id} {name} binding failed: {error}', flush=True)
        try:
            profile = timing_profiles.latest(self.root)
            if profile:
                out['timingProfile'] = timing_profiles.bind(self.root/'sessions'/session_id, profile, source='capture_start')
            else:
                from ego_capture import visuotactile_clock_profiles as pressure, sdk_hand_delay_profiles as sdk
                out['visuotactileClock'] = pressure.capture_binding(session_id)
                out['sdkHandDelay'] = sdk.capture_binding(session_id)
        except (OSError, ValueError, KeyError) as error:
            out['timingProfile'] = dict(error=str(error))
            print(f'[capture] {session_id} timing binding failed: {error}', flush=True)
        return out

    def head_stereo_serial(self):
        from .head_stereo_calibration import profile_serial
        with self.devices.lock:
            return profile_serial(self.devices.identity)

    def head_stereo_choice(self, value):
        """The head-stereo profile version chosen for the next recording: None (latest) or a stored version of the
        connected headset; an unknown version refuses the start (nothing recorded yet)."""
        if value in (None, '', 'latest'):
            return None
        from ego_capture import head_stereo_profiles as hs
        if isinstance(value, bool) or not str(value).isdigit() or int(value) < 1:
            raise ValueError('头戴双目标定档版本无效')
        serial = self.head_stereo_serial()
        if not serial or int(value) not in hs.versions(serial):
            raise ValueError(f'头戴 {serial or "未连接"} 没有双目标定档 v{int(value)}')
        return int(value)

    def bind_head_stereo(self, session_id, version=None):
        """Capture start: bind the recording to the connected headset's head-stereo profile (chosen version, else
        latest; {} when the headset has none) and stamp headStereoProfile into the recording metadata."""
        from ego_capture import head_stereo_profiles as hs
        serial = self.head_stereo_serial()
        if not serial:
            return {}
        row = hs.capture_binding(session_id, serial, version)
        if row:
            stamp = dict(serial=row['serial'], version=row['version'], sha256=row['sha256'], source=row['source'],
                         boundAt=row['boundAt'])
            dev = self.devices
            with dev.lock:
                session = dev.session
                if session is not None and session.id == session_id:
                    session.metadata['headStereoProfile'] = stamp
                    dump_json(session.path / 'metadata.json', session.metadata)
        return row

    def head_stereo_state(self):
        """01 设备与标定 → 头戴双目标定: the connected headset, its profile versions (latest first) and a computed,
        not yet saved result."""
        from ego_capture import exo_station, head_stereo_calibration as hc, head_stereo_profiles as hs
        serial = self.head_stereo_serial()
        board_only = self.devices.identity.get('role') == 'uvc_stereo'
        out = dict(serial=serial, latest=None, versions=[], pending=None, error=None, boardOnly=board_only)
        try:
            out['squareMm'] = exo_station.square_mm(self)
        except (OSError, ValueError):
            out['squareMm'] = None
        pending = getattr(self, '_head_stereo_pending', None)
        if pending:
            out['pending'] = dict(hc.summary(pending['body']), token=pending['token'], captureDir=pending.get('captureDir'))
        if not serial:
            # 00 list (2026-12-01): with the headset unplugged, still list the profiles of the only stored headset
            stored = [p.name for p in hs.store().iterdir() if p.is_dir() and (p / 'latest.json').is_file()] \
                if hs.store().is_dir() else []
            if len(stored) == 1:
                out['listSerial'] = stored[0]
                try:
                    out['versions'] = [hc.summary(hs.load(stored[0], v)) for v in reversed(hs.versions(stored[0]))]
                    out['latest'] = hc.summary(hs.latest(stored[0]))
                except (OSError, ValueError, KeyError) as error:
                    out['error'] = str(error)
        if serial:
            try:
                for version in reversed(hs.versions(serial)):
                    try:
                        out['versions'].append(hc.summary(hs.load(serial, version)))
                    except (OSError, ValueError) as error:
                        out['versions'].append(dict(version=version, error=str(error)))
                out['latest'] = hc.summary(hs.latest(serial))
            except (OSError, ValueError, KeyError) as error:
                out['error'] = str(error)
            with self.devices.lock:
                transforms = dict(self.devices.transforms or {})
            reported = [t for t in transforms.values() if isinstance(t, dict)
                        and {t.get('parent_frame_id'), t.get('child_frame_id')} == {'cam0', 'cam1'}]
            if len(reported) == 1 and len(reported[0].get('translation') or []) == 3:
                out['deviceBaselineMm'] = round(1000 * math.sqrt(sum(float(v) ** 2 for v in reported[0]['translation'])), 3)
                latest = hs.latest(serial) if out.get('latest') else None
                if latest and len(reported[0].get('rotation') or []) == 4:
                    # the stored rig against the device-reported one (parent cam0 <- child cam1, xyzw): the correction
                    # the card shows (pitch about cam0 x, yaw y, roll z; baseline)
                    import numpy as np
                    from scipy.spatial.transform import Rotation
                    device = np.eye(4)
                    device[:3, :3] = Rotation.from_quat(reported[0]['rotation']).as_matrix()
                    device[:3, 3] = reported[0]['translation']
                    device_r = np.linalg.inv(device)[:3, :3]           # T_cam1_from_cam0
                    delta = Rotation.from_matrix(np.asarray(latest['T_cam1_from_cam0']['rotation'], float) @ device_r.T)
                    pitch, yaw, roll = (round(float(v), 3) for v in np.degrees(delta.as_rotvec()))
                    out['latestVsDevice'] = dict(pitchDeg=pitch, yawDeg=yaw, rollDeg=roll,
                                                 baselineMm=round(latest['baselineMm'] - out['deviceBaselineMm'], 3))
        return out

    def head_stereo_compute(self, data):
        """Compute a head-stereo calibration (kept in memory until saved): live board frames of the connected
        headset for `seconds`, or offline from a saved recording (`recording_id` + optional `window` [start, end] s)."""
        from ego_capture import exo_station, head_stereo_calibration as hc, head_stereo_profiles as hs
        keep = data.get('keep_device_intrinsics') is True
        square = data.get('square_mm')
        square = exo_station.validate_square(square) if square is not None else exo_station.square_mm(self)
        lock = self.__dict__.setdefault('_head_stereo_lock', threading.Lock())
        if not lock.acquire(blocking=False):
            raise ValueError('头戴双目标定正在计算，请稍候')
        try:
            recording = data.get('recording_id')
            capture_dir = None
            if recording:
                window = data.get('window')
                if window is not None:
                    if (not isinstance(window, list) or len(window) != 2
                            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in window)
                            or not 0 <= window[0] < window[1]):
                        raise ValueError('时间段需要 [开始秒, 结束秒]')
                    window = (float(window[0]), float(window[1]))
                body = hc.from_session(self.closed_session_path(str(recording)), window=window, square_mm=square,
                                       keep_device_intrinsics=keep)
            else:
                if not self.connect_devices:
                    raise ValueError('当前为离线整理模式；请选择录制和时间段')
                # 2026-11-30: no duration from the card; the capture runs until the coverage goals are met
                # (head_stereo_progress), the user ends it, or the safety limit.
                import numpy as np
                from ego_capture import head_stereo_progress as hsp
                seconds = hsp.SAFETY_S
                hc.from_live.last_capture_dir = None
                progress = self.head_stereo_progress()
                progress.start(square, seconds)
                detector = hc.make_detector(square)
                try:
                    with self.devices.lock:
                        cam0 = hc.device_intrinsics(self.devices.calibration)['cam0']
                    intrinsics = (np.asarray(cam0['K'], float).reshape(3, 3), np.asarray(cam0['D'], float))
                except (ValueError, KeyError, TypeError, AttributeError):
                    intrinsics = None                               # tilt goals then stay open; the user can end it
                board_only = self.devices.identity.get('role') == 'uvc_stereo'
                update = progress.callback(lambda gray: hc.detect(gray, square, detector), hc.object_points(square),
                                           intrinsics, estimate_intrinsics=board_only)

                def collect(devices, duration):
                    result = hc.collect_live(devices, duration, progress=update, stop=progress.should_stop,
                                             max_pairs=hsp.MAX_KEPT)
                    snap = progress.snapshot()
                    reason = ('goals' if snap.get('goalsMet') else 'user' if progress.stop_requested else 'limit')
                    progress.set('computing', stopReason=reason)
                    return result
                try:
                    body = hc.from_live(self.devices, seconds=float(seconds), square_mm=square,
                                        keep_device_intrinsics=keep, capture_root=HEAD_STEREO_CAPTURES, collect=collect)
                except Exception as error:
                    progress.set('failed', message=str(error))
                    raise
                finally:
                    capture_dir = getattr(hc.from_live, 'last_capture_dir', None)
                progress.set('done', captureDir=str(capture_dir) if capture_dir else None)
                if capture_dir and (Path(capture_dir) / 'result.json').is_file():
                    result_doc = read_json(Path(capture_dir) / 'result.json')
                    result_doc['coverage'] = progress.summary()             # coverage summary next to the result
                    (Path(capture_dir) / 'result.json').write_text(json.dumps(result_doc, ensure_ascii=False),
                                                                 encoding='utf-8')
        finally:
            lock.release()
        # the corners / result of a live capture are kept for offline review (tmp, never a profile)
        self._head_stereo_pending = dict(body=body, token=hs.canonical_sha256(body),
                                         captureDir=str(capture_dir) if capture_dir else None)
        return self.head_stereo_state()

    def head_stereo_progress(self):
        """The live card capture's progress (ego_capture.head_stereo_progress; display only)."""
        from ego_capture.head_stereo_progress import Progress
        with _HEAD_STEREO_PROGRESS_LOCK:          # module lock: also for Application objects built without __init__
            return self.__dict__.setdefault('_head_stereo_progress', Progress())

    def head_stereo_save(self, data):
        """Store the computed result as a new immutable version (latest moves to it). Binds no recording."""
        from ego_capture import head_stereo_calibration as hc, head_stereo_profiles as hs
        pending = getattr(self, '_head_stereo_pending', None)
        if not pending or data.get('token') != pending['token']:
            raise ValueError('没有待保存的标定结果，或结果已变化；请重新计算')
        stored = hs.save(pending['body'])
        self._head_stereo_pending = None
        return dict(self.head_stereo_state(), saved=hc.summary(stored))

    def _start_world_recording(self, path, data):
        world = data.pop('recording_world', None) or {}
        tracker = self.recording_world()
        dev = self.devices
        with dev.lock:
            config = tracker.configure(world, starting=True)
            if path == '/api/record/quick':
                return dev.start_quick_recording(
                    data.get('name', ''), contact_calibration=data.get('contact_calibration', False),
                    recording_world=config)
            data['recording_world'] = config
            unlimited = path == '/api/record/start-unlimited'
            if unlimited:
                data['capture_mode'] = 'manual_unlimited'
            return dev.start_recording(data, enforce_recording_limits=not unlimited)

    def handpose_module(self):
        """The camera-frame hand-pose pipeline (transform convention + three views)."""
        from ego_capture import hand_pose_pipeline
        return hand_pose_pipeline

    def fiducial_module(self):
        """The AprilTag marker registration path (printed marker -> T_cam<-wrist)."""
        from ego_capture import fiducial_registration
        return fiducial_registration

    def marker_layout_module(self):
        """The declared marker table (idx -> position on the hand) plus its registration path."""
        from ego_capture import marker_layout
        return marker_layout

    @staticmethod
    def marker_camera_from_record(name, record, image_shape, source):
        """Build the marker solver's camera from a device-reported intrinsics record.

        The image being solved is often smaller than the calibrated frame (960x540 derived frames
        against 1920x1080 raw ones), so the scale is applied through the device's own
        ``from_intrinsics``: the intrinsics are never used unscaled and the model is never
        silently swapped for a pinhole. Returns ``(camera, applied_scale)`` where the scale is
        relative to the calibrated frame, so the report can state what was applied instead of
        re-deriving a scale from the already-scaled camera.
        """
        from ego_capture import marker_layout
        from ego_capture import hand_openxr_tracking as tracking
        if not record or not record.get('K'):
            raise ValueError(f'{name}: no complete device-reported K in {source}')
        camera = tracking.FisheyeCamera.from_intrinsics(name, record, scale=1.0,
                                                        evidence='device_reported')
        scale = marker_layout.scale_for_image(camera, image_shape)
        if abs(scale - 1.0) > 1e-9:
            camera = tracking.FisheyeCamera.from_intrinsics(name, record, scale=scale,
                                                            evidence='device_reported')
        return camera, scale

    def marker_registration(self, data):
        """Register the hand in the visual frame from the declared marker table.

        One image is used: an uploaded frame (``image_b64``), one stored frame of a selected
        session (``session_id`` + optional ``t_s``), or the newest live preview frame. The camera
        comes from the same session's device-reported intrinsics, or from the live device report.
        No geometry is re-derived here: the module owns the maths.
        """
        module = self.marker_layout_module()
        layout = module.load_layout(self.root)
        session_id = str(data.get('session_id') or '')
        if session_id and not re.fullmatch(r'[A-Za-z0-9_.-]{1,90}', session_id):
            raise ValueError('Invalid session identifier')
        source = 'live_preview'
        camera_note = {}
        if data.get('image_b64'):
            from ego_capture import depth_model
            image = depth_model.decode_image_b64(data['image_b64'])
            source = 'uploaded_frame'
            camera, applied_scale = self.marker_camera_from_record(
                'cam0', self._live_intrinsics_cam0(), image.shape, 'device report')
        elif session_id:
            path = session_path(self.root, session_id)
            frames = read_jsonl(path / 'derived/paired_frames.jsonl')
            if not frames:
                raise ValueError('该会话尚未整理（QC）或没有配对帧：请先运行「整理所选录制（QC）」')
            wanted = data.get('t_s')
            frame = (min(frames, key=lambda f: abs(float(f['t_s']) - float(wanted)))
                     if wanted is not None else frames[0])
            image = module.decode_jpeg_bytes((path / 'derived' / frame['image']).read_bytes())
            source = 'session_frame'
            reported = read_json(path / 'calibration.json').get('reported') or {}
            camera, applied_scale = self.marker_camera_from_record(
                'cam0', reported.get('/ego/camera/0/intrinsics') or {}, image.shape,
                'session calibration.json')
            camera_note['session_id'] = session_id
            camera_note['frame'] = {'t_s': frame['t_s'], 'image': frame['image'],
                                    'stereo_delta_ms': frame.get('stereo_delta_ms')}
        else:
            preview = self.devices.previews[0]
            if not preview:
                raise ValueError('还没有实时画面：请连接相机，或选择一条已整理的会话/上传一帧')
            image = module.decode_jpeg_bytes(preview)
            camera, applied_scale = self.marker_camera_from_record(
                'cam0', self._live_intrinsics_cam0(), image.shape, 'device report')
        camera_note.update({'name': camera.name, 'width': camera.width, 'height': camera.height,
                            'fx': camera.fx, 'fy': camera.fy,
                            'distortion_model': camera.distortion_model,
                            'image_shape': [int(image.shape[1]), int(image.shape[0])],
                            'applied_scale': applied_scale,
                            'scale_note': ('the device-reported intrinsics scaled by this factor '
                                           'to the processed image; width/height above are the '
                                           'scaled ones'),
                            'evidence': 'device_reported_not_independently_measured'})
        report = module.registration_from_image(image, camera, layout, camera_note=camera_note)
        report.update({'source_image': source,
                       'layout': module.layout_summary(layout),
                       'layout_from_disk': bool(layout.get('from_disk')),
                       'recorded_at_unix': time.time()})
        out_path = self.root / 'calibration' / 'marker-registration.json'
        out_path.parent.mkdir(parents=True, exist_ok=True)
        dump_json(out_path, report)
        report['record_path'] = str(out_path)
        return report

    def _live_intrinsics_cam0(self):
        """The first device-reported per-eye intrinsics message, as the cam0 candidate.

        Stream order is all the device gives: the physical eye behind it stays unverified until the
        operator's own left/right cover check, which the report says.
        """
        from ego_capture import camera_calibration
        reports = camera_calibration.stream_reports(self.devices.calibration or {})
        for topic, row in reports.items():
            return dict(row, topic=topic,
                        geometric_kind='cam0_candidate_by_stream_order'
                                       '_physical_eye_not_verified')
        raise ValueError('尚未收到相机自报内参：请先连接相机')

    def handpose_report_path(self, report):
        """Resolve a report argument to a path under the code root, refusing escapes."""
        if not report:
            return None
        candidate = Path(report)
        if not candidate.is_absolute():
            candidate = (_data_root.join(ROOT, candidate))
        resolved = candidate.resolve()
        if ROOT.resolve() not in resolved.parents and resolved != ROOT.resolve():
            raise ValueError('report must live under the code root')
        if resolved.suffix != '.json':
            raise ValueError('report must be a .json tracking report')
        return resolved

    def handpose_default_report(self):
        """The newest *recorded* OpenXR tracking report, so the panel works without a path.

        A synthetic report is never the default while a real recorded one exists: otherwise the
        panel would show a self-consistent synthetic PASS as if it were a session result. Among
        reports of the same kind the newest ``recorded_at_unix`` (falling back to mtime) wins.
        """
        reports = list((self.root / 'reports').glob('*-openxr-tracking.json'))
        if not reports:
            return None

        def rank(path):
            try:
                report = read_json(path)
            except (ValueError, OSError):
                report = {}
            real = str(report.get('evidence') or '') != 'synthetic'
            recorded = report.get('recorded_at_unix') or path.stat().st_mtime
            return (real, float(recorded))
        return max(reports, key=rank)

    # ---- metrics (A/B/C tiers, honest sources) ---------------------------
    def metrics_report(self):
        metrics_path = _data_root.data_workspace() / 'outputs/iebins-repro/station_metrics.json'
        tier_a = None
        if metrics_path.exists():
            try:
                tier_a = json.loads(metrics_path.read_text(encoding='utf-8'))
            except (ValueError, OSError):
                tier_a = None
        snap = self.devices.snapshot()
        cam, glove = snap.get('camera', {}), snap.get('glove', {})
        rec = snap.get('recording') or {}
        per_dev = rec.get('per_device') or {}
        sessions = self.list_sessions()
        qc_done = sum(1 for s in sessions if s.get('processed'))
        reviewed = sum(1 for s in sessions if s.get('reviewed'))

        def dev_stats(state_dev, session_dev, kind):
            return {'frames_cumulative_since_connect': state_dev.get('frames'),
                    'session_frames': (session_dev or {}).get('frames'),
                    'rate_hz_cumulative': state_dev.get('rate_hz'),
                    'session_mean_rate_hz': (session_dev or {}).get('mean_rate_hz'),
                    'invalid_or_partial_cumulative': state_dev.get('invalid_or_partial')}
        tier_b = {
            'label': 'B 级：采集站实时运行指标（自测，非科学结论）',
            'counting_note': rec.get('counting_note') or
                             'frames/bytes 为自串口连接起的累计值；录制中时 per_device 为本次录制增量。',
            'camera': dev_stats(cam, per_dev.get('camera'), 'camera'),
            'glove': dev_stats(glove, per_dev.get('glove'), 'glove'),
            'recording': rec.get('session_id'),
            'disk_free_bytes': snap.get('disk_free_bytes'),
            'sessions_total': len(sessions), 'sessions_qc_done': qc_done,
            'sessions_reviewed': reviewed,
            'note': '仅反映本站设备链路与数据整理状态；不作为任何深度/触觉精度证据。',
        }
        tier_c = {
            'status': 'not_available',
            'note': ('C 级（合成/估计指标）不存在：本站不生成任何合成或估计的指标，'
                     '避免无证据数字。透明物体深度精度的科学评测属于集群正式训练后的评测协议。'),
        }
        return {'A': tier_a, 'B': tier_b, 'C': tier_c, 'git_commit': self.git_commit}

    # ---- sessions -------------------------------------------------------
    def closed_session_path(self, session_id):
        folder = session_path(self.root, session_id)
        if read_json(folder / 'metadata.json').get('status') == 'recording':
            raise ValueError('请先停止并保存录制')
        return folder

    def tactile_events(self, hand='left'):
        from retarget_review_events import EventJobs, stream_name

        stream_name(hand)
        with self.lock:
            if hand not in self.event_jobs:
                self.event_jobs[hand] = EventJobs(self.closed_session_path, base=self.root / 'event-reviews', hand=hand)
            return self.event_jobs[hand]

    def review_frame_path(self, session_id, relative):
        folder = session_path(self.root, session_id)
        image = folder / 'derived' / relative
        if image.is_file():
            return image
        # Older station data can share read-only previews with its migrated archive.
        archive = session_path(_data_root.data_workspace() / 'data/ego/raw', session_id)
        live_meta = read_json(folder / 'metadata.json')
        old_meta = read_json(archive / 'metadata.json')
        keys = ('session_id', 'start_host_ns', 'start_mono_ns', 'raw_bytes')
        if any(live_meta.get(key) is None or live_meta.get(key) != old_meta.get(key) for key in keys):
            raise ValueError('找不到所选录制的复查图像')
        return archive / 'derived' / relative

    def touch_layout_recordings(self):
        """Recording ids a touch layout may be saved for: the station's recorded sessions."""
        return [meta.parent.name for meta in sorted((self.root / 'sessions').glob('*/metadata.json'), reverse=True)]

    def segment_names(self, recording_id):
        """'normal-1..10, miss-1..10' style summary of a recording's registered segment names (or None)."""
        import re as _re
        try:
            registry = Path(self.segments().registry) / recording_id / 'segments.json'
            rows = read_json(registry).get('segments') or []
        except (OSError, ValueError, AttributeError, TypeError):
            return None
        groups = {}
        for row in rows:
            if row.get('deleted') or row.get('recorded_status') != 'recorded':
                continue
            match = _re.fullmatch(r'(.*?)[-_]?(\d+)', str(row.get('id')))
            key, number = (match.group(1), int(match.group(2))) if match else (str(row.get('id')), None)
            groups.setdefault(key, []).append(number)
        parts = []
        for key, numbers in groups.items():
            nums = sorted(n for n in numbers if n is not None)
            parts.append(f'{key}-{nums[0]}..{nums[-1]}' if len(nums) > 1 else f'{key}-{nums[0]}' if nums else key)
        return '、'.join(parts) or None

    def wrist_archive(self):
        """标定档案 page state: profiles, explicit bindings and, per station recording, the profile it uses."""
        from ego_capture import wrist_profiles as archive
        known = archive.profiles(self.root)
        hidden = archive.hidden_profiles(self.root)
        rows = []
        for key, entry in known.items():
            body = entry['profile']
            hand, hand_problem = archive.profile_hand(body)    # top-level hand, or read from markers[].side (older profiles)
            rows.append(dict(id=key, version=body['version'], status=body['status'], label=body.get('label'), hidden=key in hidden,
                             hand=hand, handProblem=hand_problem,
                             source=body.get('source'), effectiveFrom=body.get('effectiveFrom'),
                             recordingIds=body.get('recordingIds'), sha256=entry['sha256'],
                             canActivate=archive.can_activate(body),
                             error=(body.get('provenance') or {}).get('errorOnNewDelivery'), notes=body.get('notes'),
                             markers=[dict(idx=m['idx'], sizeMm=m['sizeMm'], side=m.get('side', 'left'),
                                           translationMm=[round(v * 1000, 2) for v in m['wrist_from_marker']['translationM']])
                                      for m in body['markers']]))
        rows.sort(key=lambda r: (r['effectiveFrom'] is None, r['effectiveFrom'] or '', r['id']))
        recordings = []
        for meta in sorted((self.root / 'sessions').glob('*/metadata.json'), reverse=True):
            folder = meta.parent
            try:
                active = archive.resolve(folder, self.root)
            except (OSError, ValueError, KeyError) as error:
                active, problem = None, str(error)
            else:
                problem = None
            aligned = stale = 0
            for path in (folder / 'derived/world-segments').glob('seg-*.json'):
                try:
                    used = (read_json(path).get('inputs') or {}).get('wristTagProfile') or {}
                except (OSError, ValueError):
                    continue
                aligned += 1
                stale += bool(active) and used.get('sha256') != active['sha256']
            try:
                name = read_json(meta).get('name')
            except (OSError, ValueError):
                name = None
            recordings.append(dict(id=folder.name, name=name, segments=self.segment_names(folder.name),
                                   recordedAt=getattr(archive.recorded_at(folder), 'isoformat', lambda: None)(),
                                   profileId=active and active['activeProfileId'], binding=active and active['binding'],
                                   alignedSegments=aligned, segmentsNotOnProfile=stale, problem=problem))
        # Recordings bound explicitly but kept elsewhere (e.g. the imported 20261020 recording) are listed too.
        listed = {r['id'] for r in recordings}
        for rid, row in archive.bindings(self.root)['recordings'].items():
            if rid not in listed:
                recordings.append(dict(id=rid, name=None, segments=self.segment_names(rid), recordedAt=None,
                                       profileId=row.get('profileId'),
                                       binding=dict(kind='explicit', reason=row.get('reason'), boundAt=row.get('boundAt')),
                                       alignedSegments=None, segmentsNotOnProfile=0, problem=None, external=True))
        used = {}
        for r in recordings:
            if r.get('profileId'):
                used.setdefault(r['profileId'], []).append(dict(id=r['id'], name=r.get('name'), segments=r.get('segments'),
                                                                 kind=(r.get('binding') or {}).get('kind')))
        for row in rows:
            row['usedBy'] = used.get(row['id'], [])
        current = archive.current(self.root)
        return dict(profiles=rows, activeProfileId=current and current['activeProfileId'],
                    bindings=archive.bindings(self.root)['recordings'], recordings=recordings,
                    store=str(archive.store(self.root)))

    @staticmethod
    def replay_touch_signal(folder):
        path = folder / 'derived/glove_signals.npz'
        if not path.is_file():
            return []
        import numpy as np
        with np.load(path, allow_pickle=False) as data:
            times, scores = data['time_s'], data['score']
            stride = max(1, (len(times) + 1499) // 1500)
            samples = []
            for start in range(0, len(times), stride):
                section = scores[start:start+stride]
                valid = np.flatnonzero(np.isfinite(section))
                if len(valid):
                    index = start + int(valid[np.argmax(section[valid])])
                    if np.isfinite(times[index]):
                        samples.append((float(times[index]), float(scores[index])))
            return samples

    def list_sessions(self):
        rows = []
        for path in sorted((self.root / 'sessions').glob('*/metadata.json'), reverse=True):
            metadata = _session_catalog_object(path)
            if metadata is None:
                continue
            folder = path.parent
            row = dict(metadata)
            row.setdefault('session_id', folder.name)
            annotations = _session_catalog_object(folder / 'annotations.json') or {}
            row['reviewed'] = annotations.get('reviewed', False)
            quality = _session_catalog_object(folder / 'derived/quality.json')
            row['processed'] = quality is not None
            if quality is not None:
                row['quality'] = quality
            else:
                preview = _session_catalog_object(folder / 'derived/capture-preview.json')
                if preview is not None:
                    row['preview_quality'] = preview
            try:
                row['qc_job'] = self.quality_job(folder)
            except (AttributeError, KeyError, TypeError, ValueError, OSError):
                row['qc_job'] = None
            alignment = self.automatic_alignment(folder)
            if alignment:
                row['qr_alignment'] = {key: alignment[key] for key in
                                       ('status', 'drift_aligned_cameras', 'expected_cameras', 'outcomes', 'glove')
                                       if key in alignment}
            rows.append(row)
        # Archive-only and registered-only recordings can lack station files.
        # Keep their workflow links read-only and prefer the active station copy for duplicates.
        if not self.standalone:
            listed = {row.get('session_id') for row in rows}
            try:
                registered = self.segments().recordings()
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                registered = []
            for item in registered:
                recording_id = item.get('recordingId')
                if not recording_id or recording_id in listed or item.get('origin') == 'capture':
                    continue
                segments = item.get('segments') or []
                rows.append(dict(session_id=recording_id, name=item.get('label') or recording_id,
                                 object_id=item.get('objectId'), duration_s=item.get('durationS'),
                                 status='closed', origin=item.get('origin'), readonly=True, processed=False,
                                 segmentCount=item.get('segmentCount', len(segments)), workflowSegments=segments))
        return rows

    def import_source(self, session_id):
        from workflow_segments import identifier
        from ego_capture import timing_profiles

        session_id = identifier(session_id)
        inbox = self.inbox
        if inbox.resolve() != inbox:
            raise ValueError('录制导入目录不可被重定向')
        source = inbox / session_id
        if source.resolve() != source or not source.is_dir() or source.is_symlink():
            raise ValueError('找不到待导入的会话文件夹')
        if (self.root / 'sessions' / session_id).exists() or (_data_root.data_workspace() / 'data/ego/raw/sessions' / session_id).exists():
            raise ValueError('目录已有此录制编号')
        required = ('metadata.json', 'calibration.json', 'annotations.json', 'channels.json',
                    'camera.bin', 'glove.bin', 'camera-reads.csv', 'glove-reads.csv')
        optional = ('camera.mcap', 'device.json', 'events.jsonl',
                    'guided-capture.json', 'hand_pose.jsonl', 'openxr_skeleton.jsonl', 'manual-events.json',
                    'segments.json', 'contact-calibration-review.json',
                    'world_hand.jsonl', 'world-space-config.json', 'ego_world_pose.jsonl',
                    'ego-world-calibration.json', 'ego_world_orientation.jsonl', 'ego-imu-calibration.json',
                    'recording-world-anchor.json', 'recording-world.jsonl', timing_profiles.FILE)
        files = []
        for name in required + optional:
            file = source / name
            if not file.exists() and name in optional:
                continue
            if not file.is_file() or file.resolve() != file or file.is_symlink():
                raise ValueError(f'缺少或无法读取会话文件 {name}')
            if name in required and name != 'glove.bin' and file.stat().st_size == 0:
                raise ValueError(f'会话文件为空 {name}')
            files.append(file)
        if (source / timing_profiles.FILE).is_file():
            timing_profiles.read_binding(source)
        meta = read_json(source / 'metadata.json')
        if not isinstance(meta, dict):
            raise ValueError('录制元数据格式无效')
        duration = meta.get('duration_s')
        if (meta.get('session_id') != session_id or meta.get('format_version') != 1
                or meta.get('status') not in ('saved', 'recorded', 'complete', 'completed', 'finished', 'closed')
                or type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0
                or any(type(meta.get(key)) is not int or meta[key] <= 0 for key in ('start_host_ns', 'start_mono_ns'))):
            raise ValueError('会话身份、保存状态或时钟记录不完整')
        sides = meta.get('glove_sides', ['left'])
        if sides not in (['left'], ['right'], ['left', 'right'], ['right', 'left']):
            raise ValueError('录制手套来源不合法')
        if 'right' in sides:
            for name in ('glove_right.bin', 'glove_right-reads.csv'):
                file = source / name
                if not file.is_file() or file.resolve() != file or file.is_symlink() or not file.stat().st_size:
                    raise ValueError(f'缺少或无法读取会话文件 {name}')
                files.append(file)
        if 'left' in sides and not (source / 'glove.bin').stat().st_size:
            raise ValueError('左手手套原始流为空')
        if 'left' not in sides and (source / 'glove.bin').stat().st_size:
            raise ValueError('录制声明与左手手套原始流不符')
        kinds = ('camera', *(['glove'] if 'left' in sides else []),
                 *(['glove_right'] if 'right' in sides else []))
        for kind in kinds:
            with (source / f'{kind}-reads.csv').open(encoding='utf-8-sig', newline='') as handle:
                rows = csv.DictReader(handle)
                if (not {'host_ns', 'host_mono_ns', 'elapsed_s', 'offset', 'length'}.issubset(rows.fieldnames or [])
                        or not next(rows, None)):
                    raise ValueError(f'{kind} 缺少接收时间索引')
        raw_size = sum((source / f'{kind}.bin').stat().st_size for kind in kinds)
        if raw_size != meta.get('raw_bytes'):
            raise ValueError('原始流长度与会话记录不符')
        annotation = read_json(source / 'annotations.json')
        if not isinstance(annotation, dict):
            raise ValueError('会话标注格式错误')
        if annotation.get('reviewed') is True:
            validate_annotations(annotation, duration)
        if not isinstance(read_json(source / 'calibration.json'), dict):
            raise ValueError('录制标定格式错误')
        segment_file = source / 'segments.json'
        if segment_file.is_file():
            declared = read_json(segment_file)
            if (not isinstance(declared,dict) or declared.get('schema') != 'ego-workflow-segments-v1'
                    or declared.get('recordingId') != session_id or not isinstance(declared.get('segments'),list)):
                raise ValueError('片段索引与会话身份不一致')
            names = set()
            for row in declared['segments']:
                if not isinstance(row,dict):
                    raise ValueError('片段索引格式错误')
                name = identifier(row.get('id'))
                start,end = row.get('start_s'),row.get('end_s')
                if (name in names or row.get('recorded_status') != 'recorded'
                        or not all(type(t) in (int,float) and math.isfinite(t) for t in (start,end))
                        or not 0 <= start < end <= duration + .001):
                    raise ValueError('片段重名或区间超出录制')
                names.add(name)
        from ego_capture.live_exo import ROLES
        live_exo = meta.get('exo_live', {})
        if not isinstance(live_exo, dict) or any(role not in ROLES for role in live_exo):
            raise ValueError('会话的直连 EXO 来源记录无效')
        for role, record in live_exo.items():
            if not isinstance(record, dict) or record.get('status') not in ('saved', 'incomplete'):
                raise ValueError('会话的直连 EXO 保存状态无效')
            for key, suffix in (('video', '.mp4'), ('timestamps', '.csv')):
                relative = record.get(key)
                if relative is None and record['status'] == 'incomplete':
                    continue
                if relative != f'exo-live/{role}-live{suffix}':
                    raise ValueError('会话的直连 EXO 文件名无效')
                file = source / relative
                if not file.is_file() or file.resolve() != file or file.is_symlink():
                    raise ValueError(f'缺少或无法读取会话文件 {relative}')
                files.append(file)
        from ego_capture.exo_calibration import session_assets
        try:
            files.extend(session_assets(source))
        except (KeyError, TypeError) as error:
            raise ValueError('录制包含不完整的 EXO 处理记录') from error
        return meta, files

    def import_catalog(self):
        inbox = self.inbox
        rows = []
        if inbox.resolve() != inbox:
            raise ValueError('录制导入目录不可被重定向')
        for folder in sorted(inbox.iterdir()) if inbox.is_dir() else ():
            if not folder.is_dir():
                continue
            try:
                meta, _ = self.import_source(folder.name)
                rows.append(dict(id=folder.name, object=meta.get('object_id'), duration=meta['duration_s']))
            except (OSError, ValueError, KeyError, TypeError) as error:
                rows.append(dict(id=folder.name, error=str(error)))
        return dict(directory=str(inbox), sessions=rows)

    def import_recording(self, session_id):
        def copy(progress):
            _, files = self.import_source(session_id)
            size = sum(file.stat().st_size for file in files)
            sessions = (self.root / 'sessions').resolve()
            if shutil.disk_usage(sessions).free - size < self.config['minimum_free_bytes']:
                raise ValueError('可用空间不足以保存本次导入')
            with tempfile.TemporaryDirectory(prefix='.import-', dir=self.root) as temporary:
                staging = Path(temporary) / session_id
                staging.mkdir()
                for file in files:
                    progress(f'正在复制 {file.name}')
                    before = file.stat()
                    target = staging / _data_root.rel(file, self.inbox / session_id)
                    target.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(file, target)
                    after = file.stat()
                    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or target.stat().st_size != before.st_size:
                        raise ValueError('导入时原始文件已变化，请确认复制完成后重试')
                # Keep the originals byte-identical; 03 starts QC after intake.
                staging.rename(sessions / session_id)
            return dict(session_id=session_id)

        self.import_source(session_id)
        return self.run_job('导入录制', copy, session_id=session_id)

    def setup_catalog(self):
        rows = []
        for file in sorted((self.root / 'sessions').glob('*/calibration.json'), reverse=True):
            try:
                rows.append(self.recorded_setup(file.parent.name))
            except (OSError, ValueError, TypeError):
                continue
        return rows

    def recorded_setup(self, session_id):
        folder = self.closed_session_path(session_id)
        file = folder / 'calibration.json'
        raw = file.read_bytes()
        setup = json.loads(raw.decode('utf-8-sig'))
        if not isinstance(setup, dict):
            raise ValueError('录制标定格式错误')
        return dict(session_id=session_id, sha256=hashlib.sha256(raw).hexdigest(),
                    camera_reported=bool(setup.get('reported')),
                    touch_baseline=setup.get('touch_baseline') is not None,
                    stereo_independently_verified=setup.get('independently_verified') is True,
                    head_stereo=self.recorded_head_stereo(session_id),
                    board_height=self.recorded_board_height(folder))

    def set_board_height(self, session_id, value):
        """QC card: the recording's board-face height above the table (mm), into derived/world-settings.json
        (worldAnchor.boardAboveTableMm, or boardAboveTable before the world anchor is fixed). Computes nothing; the
        next 重新整理 rewrites the deliveries whose boardAboveTableM differs (workflow_alignment.delivery_stale)."""
        from ego_capture.exo_station import validate_board_height
        from workflow_capture_inputs import publish_json
        value = validate_board_height(value)
        session = self.closed_session_path(session_id)
        path = session / 'derived/world-settings.json'
        with self.lock:
            settings = read_json(path) if path.is_file() else {}
            row = dict(boardAboveTableMm=value, boardAboveTableSource='user_declared')
            if settings.get('worldAnchor'):
                anchor = {k: v for k, v in settings['worldAnchor'].items() if k != 'boardAboveTableNote'}
                settings['worldAnchor'] = dict(anchor, **row)
            else:
                settings['boardAboveTable'] = row
            path.parent.mkdir(parents=True, exist_ok=True)
            publish_json(path, settings)
        return self.recorded_board_height(session)

    # ---- 00 「视触对时标定」 (2026-12-01): taps on the iPad board during a short calibration recording -> profile ----
    VC_DEVICE = 'station'

    def visuotactile_clock_state(self):
        from ego_capture import visuotactile_clock_profiles as vcp
        rows = []
        for device in vcp.devices():
            for version in vcp.versions(device):
                try:
                    b = vcp.load(device, version)
                except (OSError, ValueError):
                    continue
                rows.append(dict({k: b.get(k) for k in ('device', 'version', 'createdAt', 'offsetMs', 'gloveLagMs', 'rmsMs',
                                                        'taps', 'calibrationRecording', 'sha256', 'reason', 'sourceDetail')},
                                 origin=vcp.origin(b)))
        current = {}
        for device in vcp.devices():
            try:
                head = vcp.latest(device)
            except (OSError, ValueError):
                head = None
            if head:
                current[device] = head['version']
        for row in rows:
            row['current'] = current.get(row['device']) == row['version']
        cur = next((r for r in rows if r['current']), None)
        pending = getattr(self, '_vc_pending', None)
        return dict(profiles=rows, latest=cur or (rows[-1] if rows else None), current=cur, sdk=self.sdk_delay_state(),
                    pending={k: v for k, v in pending.items() if k != 'body'} if pending else None,
                    rule=dict(minTaps=__import__('ego_capture.tap_sync', fromlist=['MIN_TAPS']).MIN_TAPS,
                              maxRmsMs=__import__('ego_capture.tap_sync', fromlist=['MAX_RMS_MS']).MAX_RMS_MS))

    def visuotactile_clock_compute(self, recording_id):
        """Fit the taps of a (closed) calibration recording; keeps the result as the card's pending profile."""
        import statistics
        from ego_capture import tap_sync, visuotactile_clock_profiles as vcp
        session = self.closed_session_path(recording_id)
        fit = tap_sync.session_fit(session)
        if fit.get('state') != 'confirmed':
            self._vc_pending = None
            return dict(self.visuotactile_clock_state(), fit=fit, saved=None)
        rtts = [r['rttMs'] for r in tap_sync.read_taps(session, int(read_json(session / 'metadata.json')['start_mono_ns']))
                if isinstance(r.get('rttMs'), (int, float))]
        with self.devices.lock:
            identity = dict(self.devices.identity or {})
        body = dict(device=self.VC_DEVICE, offsetMs=fit['offsetMs'], gloveLagMs=fit['gloveLagMs'], rmsMs=fit['rmsMs'],
                    taps=dict(total=fit['total'], accepted=fit['accepted']), ipadTouchLatencyMs=fit['ipadTouchLatencyMs'],
                    ipadTouchLatency=fit['ipadTouchLatency'],
                    rttMs=dict(median=round(statistics.median(rtts), 2), max=round(max(rtts), 2)) if rtts else None,
                    calibrationRecording=session.name, identity=dict(camera=identity),
                    sourceDetail='00 视触对时标定: iPad 板点按 vs 手套受力起点 (tap_sync.fit)')
        vcp.validate(body)
        token = vcp.canonical_sha256(body)
        self._vc_pending = dict(token=token, recordingId=session.name, offsetMs=body['offsetMs'], rmsMs=body['rmsMs'],
                                taps=body['taps'], body=body)
        return dict(self.visuotactile_clock_state(), fit=fit, saved=None)

    def visuotactile_clock_save(self, token):
        from ego_capture import visuotactile_clock_profiles as vcp
        pending = getattr(self, '_vc_pending', None)
        if not pending or pending['token'] != token:
            raise ValueError('没有可保存的对时结果（请先计算，或结果已变化）')
        stored = vcp.save(pending['body'])
        self._vc_pending = None
        return dict(self.visuotactile_clock_state(), saved={k: stored[k] for k in ('device', 'version', 'sha256', 'offsetMs')})

    # 00 card lists (2026-12-01, user: 「00 能够完成这两个的值的调整」): 设为当前 / 手动填写 / 查看详情 for both values
    @staticmethod
    def _ms(value, low, high, what):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
            raise ValueError(f'{what}需在 {low}..{high} ms')
        return round(float(value), 3)

    @staticmethod
    def _version(value):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError('版本号无效')
        return value

    def visuotactile_clock_set_current(self, data):
        from ego_capture import visuotactile_clock_profiles as vcp
        vcp.set_latest(data.get('device') or self.VC_DEVICE, self._version(data.get('version')))
        return self.visuotactile_clock_state()

    def visuotactile_clock_manual(self, data):
        from ego_capture import visuotactile_clock_profiles as vcp
        reason = str(data.get('reason') or '').strip()
        offset = self._ms(data.get('offsetMs'), -1000, 1000, '视触时间差')
        body = dict(device=self.VC_DEVICE, origin='manual', offsetMs=offset, gloveLagMs=-offset,
                    rmsMs=self._ms(data.get('sigmaMs', 0), 0, 1000, '误差'), reason=reason[:300],
                    sourceDetail='00 视触对时标定：手动填写')
        stored = vcp.save(body)
        return dict(self.visuotactile_clock_state(), saved={k: stored[k] for k in ('device', 'version', 'sha256', 'offsetMs')})

    def visuotactile_clock_profile(self, kind, version, device=None):
        """查看详情: the stored profile, plus the per-tap residuals of its calibration recording when it is a tap profile."""
        version = int(version)
        if kind == 'sdk':
            from ego_capture import sdk_hand_delay_profiles as sdp
            return dict(kind='sdk', profile=sdp.load(device or sdp.DEVICE, version))
        from ego_capture import tap_sync, visuotactile_clock_profiles as vcp
        body = vcp.load(device or self.VC_DEVICE, version)
        out = dict(kind='vc', profile=body, origin=vcp.origin(body), fit=None)
        rec = body.get('calibrationRecording')
        if out['origin'] == 'tap' and rec:
            try:
                out['fit'] = tap_sync.session_fit(self.closed_session_path(rec))
            except (OSError, ValueError, KeyError) as error:
                out['fitError'] = str(error)
        return out

    def sdk_delay_state(self):
        from ego_capture import glove_clock, sdk_hand_delay_profiles as sdp
        rows = []
        for version in sdp.versions():
            try:
                b = sdp.load(sdp.DEVICE, version)
            except (OSError, ValueError):
                continue
            row = {k: b.get(k) for k in ('device', 'version', 'createdAt', 'offsetMs', 'sigmaMs', 'origin', 'state',
                                         'reason', 'confirmsVersion', 'sha256')}
            row.update(windows=(b.get('measurement') or {}).get('windows'),
                       recording=(b.get('measurement') or {}).get('recording'))
            rows.append(row)
        try:
            head = sdp.latest()
        except (OSError, ValueError):
            head = None
        for row in rows:
            row['current'] = bool(head) and head['version'] == row['version']
        try:
            station = (glove_clock.station_default() or {}).get('sdkHandShape')
        except (OSError, ValueError):
            station = None
        pending = getattr(self, '_sdk_pending', None)
        return dict(profiles=rows, current=next((r for r in rows if r['current']), None),
                    station=dict(offsetMs=station.get('offsetMs'), sigmaMs=station.get('sigmaMs'),
                                 validated=bool(station.get('validated')), note=station.get('sigmaNote'))
                    if station else None,
                    pending={k: v for k, v in pending.items() if k != 'body'} if pending else None,
                    rule=dict(minWindows=sdp.MIN_WINDOWS, maxMadSigmaMs=sdp.MAX_MAD_SIGMA_MS))

    def sdk_delay_measure(self, recording_id):
        from ego_capture import sdk_hand_delay_profiles as sdp
        session = self.closed_session_path(recording_id)
        fit = sdp.measure(session)
        self._sdk_pending = None
        if fit.get('state') == 'measured':
            body = dict(device=sdp.DEVICE, offsetMs=fit['offsetMs'], sigmaMs=fit['sigmaMs'], basis=sdp.BASIS,
                        origin='measured', state='pending', reason='00 测量：' + session.name,
                        measurement={k: fit[k] for k in ('recording', 'windows', 'medianLagMs', 'madSigmaMs', 'semMs',
                                                          'lagsMs', 'method')})
            sdp.validate(body)
            self._sdk_pending = dict(token=sdp.canonical_sha256(body), recordingId=session.name,
                                     offsetMs=body['offsetMs'], sigmaMs=body['sigmaMs'], windows=fit['windows'], body=body)
        return dict(self.visuotactile_clock_state(), sdkFit=fit)

    def sdk_delay_save(self, token):
        from ego_capture import sdk_hand_delay_profiles as sdp
        pending = getattr(self, '_sdk_pending', None)
        if not pending or pending['token'] != token:
            raise ValueError('没有可保存的 SDK 手形延迟结果（请先测量，或结果已变化）')
        stored = sdp.save(pending['body'])
        self._sdk_pending = None
        return dict(self.visuotactile_clock_state(), saved=dict(kind='sdk', version=stored['version'], offsetMs=stored['offsetMs']))

    def sdk_delay_manual(self, data):
        """手动填写 (state pending), or 导入工位值 (data.importStation: the glove-clock-station.json value, pending)."""
        from ego_capture import glove_clock, sdk_hand_delay_profiles as sdp
        reason = str(data.get('reason') or '').strip()
        if data.get('importStation'):
            station = (glove_clock.station_default() or {}).get('sdkHandShape')
            if not station:
                raise ValueError('工位文件里没有 SDK 手形延迟')
            body = dict(device=sdp.DEVICE, offsetMs=float(station['offsetMs']), sigmaMs=station.get('sigmaMs'),
                        basis=sdp.BASIS, origin='imported', state='pending',
                        reason=reason or '导入工位值 glove-clock-station.json',
                        measurement=dict(pooled=station.get('pooled'), perRecording=station.get('perRecording'),
                                         reference=station.get('reference')))
        else:
            body = dict(device=sdp.DEVICE, offsetMs=self._ms(data.get('offsetMs'), -500, 500, 'SDK 手形延迟'),
                        sigmaMs=self._ms(data.get('sigmaMs', 0), 0, 500, '误差'), basis=sdp.BASIS, origin='manual',
                        state='pending', reason=reason[:300])
        stored = sdp.save(body)
        return dict(self.visuotactile_clock_state(), saved=dict(kind='sdk', version=stored['version'], offsetMs=stored['offsetMs']))

    def sdk_delay_set_current(self, data):
        from ego_capture import sdk_hand_delay_profiles as sdp
        sdp.set_latest(sdp.DEVICE, self._version(data.get('version')))
        return self.visuotactile_clock_state()

    def sdk_delay_confirm(self, data):
        from ego_capture import sdk_hand_delay_profiles as sdp
        stored = sdp.confirm(sdp.DEVICE, self._version(data.get('version')), reason=data.get('reason'))
        return dict(self.visuotactile_clock_state(), saved=dict(kind='sdk', version=stored['version'], offsetMs=stored['offsetMs']))

    def head_stereo_set_current(self, data):
        from ego_capture import head_stereo_profiles as hs
        serial = self.head_stereo_serial() or data.get('serial')
        if not serial:
            raise ValueError('头戴未连接')
        hs.set_latest(serial, self._version(data.get('version')))
        return self.head_stereo_state()

    # ---- QC card 「可修改参数」 (2026-12-01): a draft of per-recording settings, applied together, then 重新整理 ----
    def editable_parameters(self, session):
        """Current values the QC card lets the user change (per recording), with where each comes from."""
        session = Path(session)
        path = session / 'derived/world-settings.json'
        settings = read_json(path) if path.is_file() else {}
        anchor = settings.get('worldAnchor') or {}
        meta = read_json(session / 'metadata.json')
        square = anchor.get('squareMm') or (meta.get('recording_world') or {}).get('square_mm') or meta.get('square_mm')
        board = self.recorded_board_height(session)
        model = self.time_model_summary(session)
        from ego_capture import timing_profiles
        binding = timing_profiles.read_binding(session)
        versions = timing_profiles.versions(self.root)
        version = binding['profile']['version'] if binding else None
        local = version in versions and timing_profiles.load(self.root, version)['sha256'] == binding['profile']['sha256']
        return dict(timingProfiles=versions, timingProfile=version, timingProfileLocal=local,
                    squareMm=square, squareSource=(anchor.get('squareSource') or {}).get('kind') if isinstance(anchor.get('squareSource'), dict)
                    else anchor.get('squareSource') or ('recording_world_anchor' if anchor.get('squareMm') else 'recording_metadata'),
                    squareEditable=bool(anchor.get('worldId')),
                    boardAboveTableMm=board.get('mm'), boardSource=board.get('source'),
                    timeModel=model, headStereo=self.recorded_head_stereo(session.name),
                    tapProfileVersions=__import__('ego_capture.visuotactile_clock_profiles', fromlist=['versions']).versions(self.VC_DEVICE))

    def apply_parameters(self, session_id, changes, *, by='01 QC 卡'):
        """Write the confirmed draft (backed up first) and start 重新整理 for that recording. changes: any of squareMm,
        boardAboveTableMm, acceptPostHoc. QC then rewrites only the deliveries whose world / board / time model changed."""
        import datetime
        import shutil
        from ego_capture import time_model, timing_profiles
        from ego_capture.exo_station import validate_board_height, validate_square
        from workflow_capture_inputs import publish_json
        allowed = {'squareMm', 'boardAboveTableMm', 'acceptPostHoc', 'overrideMs', 'tapProfileVersion', 'timingProfileVersion', 'useRecordingTaps'}
        if not isinstance(changes, dict) or not changes or set(changes) - allowed:
            raise ValueError('没有可应用的修改')
        if 'overrideMs' in changes and changes['overrideMs'] is not None and (
                isinstance(changes['overrideMs'], bool) or not isinstance(changes['overrideMs'], (int, float))
                or not -1000 <= changes['overrideMs'] <= 1000):
            raise ValueError('手动视触时间差需在 -1000..1000 ms')
        if 'useRecordingTaps' in changes and not isinstance(changes['useRecordingTaps'], bool):
            raise ValueError('是否采用本录制点按需要是 是/否')
        if 'tapProfileVersion' in changes:
            from ego_capture import visuotactile_clock_profiles as vcp
            if changes['tapProfileVersion'] not in vcp.versions(self.VC_DEVICE):
                raise ValueError('没有这个版本的视触对时标定')
        combined = None
        if 'timingProfileVersion' in changes:
            if 'tapProfileVersion' in changes:
                raise ValueError('请选择一份对时档案')
            combined = timing_profiles.load(self.root, changes['timingProfileVersion'])
        # every value is checked before anything (backup included) is written
        if 'squareMm' in changes:
            validate_square(changes['squareMm'])
        if 'boardAboveTableMm' in changes:
            validate_board_height(changes['boardAboveTableMm'])
        if 'acceptPostHoc' in changes and not isinstance(changes['acceptPostHoc'], bool):
            raise ValueError('是否接受事后时间差需要是 是/否')
        session = self.closed_session_path(session_id)
        with self.lock:
            if self.job and self.job.get('status') == 'running':
                raise ValueError('已有处理任务正在运行，完成后再应用修改')
            if self.devices.session:
                raise ValueError('请先停止录制，再处理数据')
        status = self.intake_status(session)
        if status['needs_review'] and combined is None:
            raise ValueError('请选择对时档案，或在 02 核对旧录制接触帧')
        if status['exo_pending']:
            raise ValueError('EXO 正在扫描，完成后再应用修改')
        settings_path = session / 'derived/world-settings.json'
        stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
        backup = session / 'derived' / f'parameter-backup-{stamp}'
        backup.mkdir(parents=True, exist_ok=True)
        from ego_capture import visuotactile_clock_profiles as vcp
        if (vcp.store() / 'bindings.json').is_file():
            shutil.copy2(vcp.store() / 'bindings.json', backup / 'visuotactile-clock-bindings.json')
        for name in ('derived/world-settings.json', time_model.CHOICE_FILE, timing_profiles.FILE):
            if (session / name).is_file():
                shutil.copy2(session / name, backup / Path(name).name)
        applied = {}
        with self.lock:
            settings = read_json(settings_path) if settings_path.is_file() else {}
            anchor = dict(settings.get('worldAnchor') or {})
            if 'squareMm' in changes:
                if not anchor.get('worldId'):
                    raise ValueError('这条录制还没有固定的桌面世界系，请先整理一次再修改格长')
                anchor['squareMm'] = validate_square(changes['squareMm'])
                anchor['squareSource'] = dict(kind='user_declared', valueMm=anchor['squareMm'], by=by,
                                              at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))
                applied['squareMm'] = anchor['squareMm']
            if 'boardAboveTableMm' in changes:
                value = validate_board_height(changes['boardAboveTableMm'])
                row = dict(boardAboveTableMm=value, boardAboveTableSource='user_declared')
                if anchor.get('worldId'):
                    anchor = {k: v for k, v in anchor.items() if k != 'boardAboveTableNote'}
                    anchor.update(row)
                else:
                    settings['boardAboveTable'] = row
                applied['boardAboveTableMm'] = value
            if anchor:
                settings['worldAnchor'] = anchor
            if {'squareMm', 'boardAboveTableMm'} & set(applied):
                settings_path.parent.mkdir(parents=True, exist_ok=True)
                publish_json(settings_path, settings)
        if {'acceptPostHoc', 'overrideMs', 'useRecordingTaps'} & set(changes):
            kwargs = {}
            if 'overrideMs' in changes:
                kwargs['override_ms'] = changes['overrideMs']
            time_model.set_choice(session, changes.get('acceptPostHoc'), by=by,
                                  use_recording_taps=changes.get('useRecordingTaps'), **kwargs)
            applied.update({k: changes[k] for k in ('acceptPostHoc', 'overrideMs', 'useRecordingTaps') if k in changes})
        if 'tapProfileVersion' in changes:
            vcp.bind(session.name, self.VC_DEVICE, changes['tapProfileVersion'], source='operator', reason=by)
            applied['tapProfileVersion'] = changes['tapProfileVersion']
        if combined:
            timing_profiles.bind(session, combined, source='operator')
            applied['timingProfileVersion'] = combined['version']
        job = self.start_quality_control(session.name)
        return dict(applied=applied, backup=str(_data_root.rel(backup, session)), job=job)

    @staticmethod
    def recorded_board_height(session):
        """QC card: the board height 01 will deliver for this recording (workflow_delivery.board_above_table)."""
        try:
            from workflow_delivery import board_above_table
            value = board_above_table(session)
        except (ImportError, OSError, ValueError) as error:     # standalone capture station: no 01 delivery code
            return dict(error=str(error))
        height_m = value.get('valueM')
        return dict(value, mm=round(1000 * height_m, 2) if height_m is not None else None)

    @staticmethod
    def time_model_summary(session):
        """The glove <-> video time model in effect (ego_capture.time_model), for quality.json and the QC card."""
        from ego_capture import time_model
        try:
            metadata = read_json(Path(session) / 'metadata.json')
            m = time_model.effective(session, metadata, **_recording_clock_options(session, metadata))
        except (OSError, ValueError, KeyError) as error:
            return dict(state='unavailable', reason=str(error))
        g = m.get('glove') or {}
        return dict(sha256=m['sha256'], source=m['source'], state=m['state'], offsetMs=g.get('offsetMs'),
                    acceptPostHoc=m['acceptPostHoc'], postHocCandidateMs=m.get('postHocCandidateMs'),
                    pendingReviews=m['pendingReviews'], choice=m.get('choice'),
                    sdkHandShapeOffsetMs=(m.get('sdkHandShape') or {}).get('offsetMs'),
                    overrideMs=m.get('overrideMs'), useRecordingTaps=m.get('useRecordingTaps'),
                    tapClockProfile=m.get('tapClockProfile'), recordingTapCheck=m.get('recordingTapCheck'),
                    profileVersion=g.get('profileVersion'))

    @staticmethod
    def glove_clock_summary(session, metadata=None):
        """QC card: the glove clock 01 delivers (ego_capture.glove_clock) -- touch on the glove receipt clock with the
        station glove-vs-image offset, SDK hand shape on bridge_timestamp_sec minus the station filter lag."""
        from ego_capture import glove_clock
        try:
            metadata = metadata if metadata is not None else read_json(Path(session) / 'metadata.json')
            options = _recording_clock_options(session, metadata)
            if options:
                touch = glove_clock.clock_alignment(session, metadata, **options)
                sdk = glove_clock.session_hand_shape_clock(session, **options) or {}
                description = ('触觉按录制的浏览器接收时间，手套与画面的时间偏差未标定。'
                               if touch['status'] == 'none' else
                               f"触觉按本录制的时钟映射对齐，参考时刻偏移 {touch['offsetMs']:+g} ms。")
                if sdk:
                    description += f"SDK 手形按本录制的时钟设置修正 {sdk['offsetMs']:+g} ms。"
                elif (Path(session) / 'openxr_skeleton.jsonl').is_file():
                    description += 'SDK 手形按原始接收时间，延迟未标定。'
                return dict(scope='recording', description=description, touchStatus=touch['status'],
                            touchOffsetMs=touch.get('offsetMs'), touchSigmaMs=touch.get('sigmaMs'),
                            touchValidated=touch['validated'], touchClockSha256=touch['sha256'],
                            sdkOffsetMs=sdk.get('offsetMs'), sdkSigmaMs=sdk.get('sigmaMs'),
                            sdkValidated=bool(sdk.get('validated')), sdkBasis=sdk.get('basis'),
                            sdkClockSha256=sdk.get('sha256'))
            station = glove_clock.station_default()
        except (OSError, ValueError) as error:
            return dict(error=str(error))
        if not station:
            return None
        sdk = station.get('sdkHandShape') or {}
        per = (sdk.get('perRecording') or {}).get(Path(session).name) or {}
        return dict(touchStatus=station.get('status'), touchOffsetMs=station.get('offsetMs'),
                    touchSigmaMs=station.get('sigmaMs'), touchValidated=bool(station.get('validated')),
                    sdkOffsetMs=sdk.get('offsetMs'), sdkSigmaMs=sdk.get('sigmaMs'), sdkBasis=sdk.get('basis'),
                    sdkValidated=bool(sdk.get('validated')), recordingLagMs=per.get('filterLagMs'),
                    setBy=station.get('setBy'))

    @staticmethod
    def recorded_head_stereo(session_id):
        """The head-stereo station profile this recording is bound to (what 01 uses via effective_calibration), or
        None when unbound (01 then uses the device-reported values in calibration.json)."""
        from ego_capture import head_stereo_profiles as hs
        try:
            bound = hs.resolve(session_id)
        except (OSError, ValueError, KeyError, TypeError) as error:
            return dict(error=str(error))
        if not bound:
            return None
        body, row = bound['body'], bound['binding']
        quality = body.get('quality') or {}
        return dict(serial=row['serial'], version=row['version'], sha256=row['sha256'], source=row.get('source'),
                    boundAt=row.get('boundAt'), createdAt=body.get('createdAt'), baselineMm=body.get('baselineMm'),
                    epipolarPx=quality.get('epipolarPx'),
                    holdout={k: v.get('epipolarPx') for k, v in (quality.get('holdout') or {}).items()
                             if isinstance(v, dict)})

    def review_setup(self, session_id, source_id=None):
        folder = self.closed_session_path(session_id)
        path = folder / 'review-setup.json'
        if source_id is not None:
            selected = self.recorded_setup(source_id) if source_id != session_id else None
            with self.lock:
                dump_json(path, dict(session_id=session_id, comparison_setup=selected))
        saved = read_json(path) if path.is_file() else {}
        if saved and saved.get('session_id') != session_id:
            raise ValueError('会话标定选择的录制身份不一致')
        original = self.recorded_setup(session_id) if (folder / 'calibration.json').is_file() else None
        selected = saved.get('comparison_setup')
        available = True
        if selected:
            try:
                available = self.recorded_setup(selected['session_id']) == selected
            except (OSError, ValueError):
                available = False
        return dict(original=original, comparison=selected, comparison_available=available)

    @staticmethod
    def automatic_alignment(session):
        from ego_capture.qr_sync import AUTO_REPORT, automatic_report_is_current
        path = session / 'derived' / AUTO_REPORT
        try:
            report = read_json(path)
            return report if automatic_report_is_current(session, report, report_mtime_ns=path.stat().st_mtime_ns) else None
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def quality_job(self, session):
        active = self.job
        if active and active.get('label') == QC_JOB and active.get('session_id') == session.name:
            return {key: value for key, value in active.items() if key != 'result'}
        receipt = session/'derived/qc-job.json'
        try:
            saved = read_json(receipt)
        except (OSError, ValueError):
            try:
                legacy = read_json(session/'derived/world-preparation.json')
            except (OSError, ValueError):
                return None
            if legacy.get('status') != 'running':
                return None
            saved = dict(session_id=session.name, label=QC_JOB, status='running',
                         stages={'spatial': dict(status='running')})
        if saved.get('status') == 'running':
            quality = session/'derived/quality.json'
            try:
                committed = saved.get('started') is not None and read_json(quality).get('qc_started') == saved['started']
            except (OSError, ValueError):
                committed = False
            if committed:
                return dict(saved, status='complete', cancel_requested=False, message='已完成')
            saved.update(status='interrupted', cancel_requested=False,
                         message='采集服务中断，整理没有完成。可重新开始整理。')
            for stage in saved.get('stages', {}).values():
                if stage.get('status') == 'running':
                    stage['status'] = 'interrupted'
        return saved

    def intake_path(self, folder):
        return self.root / 'intake' / f'{folder.name}.json'

    def intake(self, folder):
        path = self.intake_path(folder)
        if not path.is_file():
            path = folder / 'import-intake.json'
        return read_json(path) if path.is_file() else {}

    @staticmethod
    def intake_versions(selection, checks):
        from ego_capture.contact_calibration import PARTS

        return dict(exo=selection.get('selection_saved_at_ns', 0),
                    **{part: checks.get(part, {}).get('saved_at_ns', 0) for part in PARTS})

    def intake_status(self, folder):
        from ego_capture import timing_profiles
        from ego_capture.contact_calibration import PARTS, review_notes

        timing_profile = None
        timing_profile_error = False
        try:
            binding = timing_profiles.read_binding(folder)
            if binding is not None:
                timing_profile = binding['profile']['version']
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            timing_profile_error = True
        meta = read_json(folder / 'metadata.json')
        contact = bool(meta.get('contact_calibration'))
        checks = review_notes(folder) if contact else {}
        selection = self.intake(folder)
        exo_report = self.current_exo_report(folder, selection)
        cameras = exo_report.get('cameras', []) if exo_report else []
        exo_results = [dict(role=camera['role'],
                            mode='passed' if camera['validation']['status'] == 'passed' else 'time_only',
                            clock_mode=camera['clock']['mode'],
                            residual_ms=camera['clock']['median_abs_residual_ms'],
                            holdout_rms_px=camera['validation'].get('holdout_rms_px'))
                       for camera in cameras if camera.get('clock')]
        quality = folder / 'derived/quality.json'
        tactile_status = None
        needs_reprocess = False
        if quality.is_file():
            versions = self.intake_versions(selection, checks)
            published = read_json(quality).get('intake_versions', {})
            needs_reprocess = any(revision != published.get(name, 0) for name, revision in versions.items())
            if contact and not needs_reprocess:
                from ego_capture.contact_calibration import timing_for_recording
                tactile_status = timing_for_recording(folder, meta)[0]['status']
        exo_job = self.intake_exo_jobs.get(folder.name, {})
        from ego_capture.folder_import import SCHEMA as PAIRED_IMPORT, qc_requirement
        import_issue = qc_requirement(folder) if meta.get('paired_folder_import') == PAIRED_IMPORT else None
        return dict(session_id=folder.name, contact=contact, needs_reprocess=needs_reprocess, import_issue=import_issue,
                    exo_pending=exo_job.get('status') in ('queued', 'running'),
                    checks={part:checks.get(part, {}).get('status') for part in PARTS} if contact else {},
                    cameras=selection.get('cameras', []), square_mm=selection.get('square_mm', 25),
                    worldFrame=world_summary(folder),
                    worldReference=(read_json(folder/'derived/world-reference.json') if (folder/'derived/world-reference.json').is_file() else None),
                    worldSettings=(read_json(folder/'derived/world-settings.json') if (folder/'derived/world-settings.json').is_file() else {}),
                    aligned_exo=bool(exo_results), exo_results=exo_results, tactile_status=tactile_status,
                    timing_profile_version=timing_profile, timing_profile_error=timing_profile_error,
                    needs_review=bool(timing_profile is None and meta.get('capture_intake_required') and contact and any(
                        checks.get(part, {}).get('status') not in ('pair_confirmed', 'skipped') for part in PARTS)))

    def add_intake_files(self, folder, field, paths):
        if field not in station_paths.MULTI:
            raise ValueError('请选择 EXO 视频或内参档案')
        with self.lock:
            selection = self.intake(folder)
            submitted = list(dict.fromkeys([str(path) for path in paths]))
            incoming = station_paths.update({}, {field:submitted}, self.config_base)
            known = selection.get(field, [])
            selection[field] = list(dict.fromkeys([*known, *incoming.get(field, [])]))
            path = self.intake_path(folder)
            path.parent.mkdir(parents=True, exist_ok=True)
            dump_json(path, selection)
        return self.intake_status(folder)

    def save_intake_choices(self, folder, cameras, square_mm):
        from ego_capture.exo_calibration import checked_setup

        if not isinstance(cameras, list) or type(square_mm) not in (int, float) or not 15 <= square_mm <= 40:
            raise ValueError('请核对 EXO 选择和标定板格长')
        with self.lock:
            if (self.job or {}).get('status') == 'running':
                raise ValueError('处理任务运行中，请在完成后保存选择')
            checked = list(checked_setup(cameras, self.exo_videos(folder.name), self.exo_intrinsics(folder.name))) if cameras else []
            selection = self.intake(folder)
            if (checked, square_mm) != (selection.get('cameras', []), selection.get('square_mm', 25)):
                selection.pop('exo_auto', None)
                self.intake_exo_jobs.pop(folder.name, None)
                selection.update(cameras=checked, square_mm=square_mm, selection_saved_at_ns=time.time_ns())
            path = self.intake_path(folder)
            path.parent.mkdir(parents=True, exist_ok=True)
            dump_json(path, selection)
        return self.intake_status(folder)

    @staticmethod
    def current_exo_report(folder, selection):
        path = folder / 'derived/exo-session.json'
        try:
            report = read_json(path)
        except FileNotFoundError:
            return None
        if selection.get('exo_auto') and report.get('selection_version') != selection['selection_saved_at_ns']:
            return None
        return report

    def intake_exo_state(self, folder):
        from ego_capture import exo_station

        selection = self.intake(folder)
        with self.lock:
            job = dict(self.intake_exo_jobs.get(folder.name, {}))
        report = self.current_exo_report(folder, selection) if job.get('status') not in ('queued', 'running') else None
        if report and not job:
            job = dict(status='complete', phase='扫描完成', progress=100)
        catalog = self.exo_videos(folder.name, selection)
        return dict(session_id=folder.name, job=job or None, report=report,
                    profiles=exo_station.state(self)['profiles'],
                    videos=[dict(role=row['role'],
                                 label=catalog[row['video']].name if row['video'] in catalog else row['video'],
                                 profile=row.get('profile') or '') for row in selection.get('cameras', [])])

    def update_intake_exo(self, folder, action, data, paths=()):
        from ego_capture import exo_station

        square_mm = exo_station.square_mm(self)
        with self.lock:
            if self.intake_exo_jobs.get(folder.name, {}).get('status') == 'running':
                raise ValueError('这段录像正在扫描，完成后可调整选择。')
            selection = self.intake(folder)
            old_rows = selection.get('cameras', [])
            rows = [dict(role=row['role'], video=row['video'], auto=True, profile=row.get('profile'))
                    for row in old_rows]
            if action == 'import':
                selected = list(dict.fromkeys(str(Path(path).resolve()) for path in paths))
                validation = station_paths.update({}, {'exo_video_files': selected}, self.config_base)
                known = selection.get('exo_video_files', [])
                selection['exo_video_files'] = list(dict.fromkeys([*known, *validation.get('exo_video_files', [])]))
                catalog = self.exo_videos(folder.name, selection)
                labels = {file: name for name, file in catalog.items()}
                used_roles = {row['role'] for row in rows}
                free_roles = iter(f'exo-{i}' for i in range(1, 9) if f'exo-{i}' not in used_roles)
                used_videos = {catalog.get(row['video']) for row in rows}
                for path in map(Path, selected):
                    if path in used_videos:
                        continue
                    role = next(free_roles, None)
                    if role is None:
                        raise ValueError('每条录制最多添加 8 路 EXO。')
                    rows.append(dict(role=role, video=labels[path], auto=True, profile=None))
            elif action in ('profile', 'remove'):
                row = next((item for item in rows if item['role'] == data.get('role')), None)
                if row is None:
                    raise ValueError('找不到所选录像。')
                if action == 'remove':
                    rows.remove(row)
                else:
                    profile = data.get('profile')
                    if not isinstance(profile, str) or (profile and profile not in self.exo_intrinsics()):
                        raise ValueError('请选择 00 中已添加的相机内参。')
                    row['profile'] = profile or None
            elif action != 'retry':
                raise ValueError('未知的 EXO 操作。')

            changed = rows != old_rows or square_mm != selection.get('square_mm', 25)
            if changed:
                selection.update(cameras=rows, square_mm=square_mm, exo_auto=True,
                                 selection_saved_at_ns=time.time_ns())
                path = self.intake_path(folder)
                path.parent.mkdir(parents=True, exist_ok=True)
                dump_json(path, selection)
            if changed or (action == 'retry' and rows):
                self.intake_exo_jobs[folder.name] = dict(status='queued', phase='等待开始', progress=0)

        self.dispatch_intake_exo()
        return self.intake_exo_state(folder)

    def queue_interrupted_exo(self):
        for path in (self.root / 'intake').glob('*.json'):
            try:
                folder = self.closed_session_path(path.stem)
                selection = read_json(path)
                pending = selection.get('cameras') or (folder / 'derived/exo-session.json').is_file()
                if selection.get('exo_auto') and pending and not self.current_exo_report(folder, selection):
                    self.intake_exo_jobs[folder.name] = dict(status='queued', phase='等待恢复扫描', progress=0)
            except (OSError, ValueError):
                continue

    def dispatch_intake_exo(self):
        from ego_capture.exo_calibration import process_exo

        with self.lock:
            if self.devices.session or (self.job or {}).get('status') == 'running':
                return
            if any(job['status'] == 'running' for job in self.intake_exo_jobs.values()):
                return
            pending = next(((sid, job) for sid, job in self.intake_exo_jobs.items()
                            if job['status'] == 'queued'), None)
            if pending is None:
                return
            session_id, job = pending
            job.update(status='running', phase='准备原始录像', progress=0)

        def work(progress):
            def update(percent, text):
                with self.lock:
                    job.update(progress=max(job['progress'], min(100, int(percent))), phase=text)
                progress(text)

            try:
                folder = self.closed_session_path(session_id)
                selection = self.intake(folder)
                if selection.get('cameras'):
                    if not (folder/'derived/frames.jsonl').is_file():
                        self.prepare_intake_preview(folder, progress)
                    process_exo(folder, selection['cameras'], self.exo_root, self.exo_profiles,
                                self.config['minimum_free_bytes'], progress,
                                measured_square_mm=selection['square_mm'],
                                video_catalog=self.exo_videos(session_id, selection),
                                profile_catalog=self.exo_intrinsics(session_id),
                                progress_update=update, selection_version=selection['selection_saved_at_ns'])
                else:
                    self.archive_exo_report(folder)
                with self.lock:
                    job.update(status='complete', phase='扫描完成', progress=100)
            except Exception as error:
                with self.lock:
                    job.update(status='failed', phase=str(error))
                raise
            return {'session_id': session_id}

        try:
            self.run_job('EXO 自动扫描', work, session_id=session_id)
        except ValueError:
            with self.lock:
                job.update(status='queued', phase='等待开始', progress=0)

    @staticmethod
    def archive_exo_report(folder):
        path = folder / 'derived/exo-session.json'
        if path.is_file():
            path.replace(path.with_name(f'exo-session-{time.time_ns()}.json'))

    @staticmethod
    def spatial_requested(session, reprocess, metadata):
        return reprocess or metadata.get('automatic_recording_world') or (session/'derived/world-preparation.json').is_file()

    @staticmethod
    def prepare_exo_candidate(session, progress):
        from ego_capture.exo_wrists import prepare_exo_wrists
        from ego_capture.wrist_profiles import resolve, layouts as profile_layouts

        try:
            profile = resolve(session)
            if profile is not None:
                layouts = profile_layouts(profile)
            else:
                metadata = read_json(session/'metadata.json')
                settings_path = session/'derived/world-settings.json'
                settings = read_json(settings_path) if settings_path.is_file() else {}
                layouts = metadata.get('wristMarkerLayouts') or settings.get('wristMarkerLayouts', {})
            if layouts:
                return prepare_exo_wrists(session, layouts, progress=progress)
            progress('缺少已绑定的腕部标签布局，等待空间配准')
        except (OSError, ValueError, KeyError, TypeError, ImportError) as error:
            progress('EXO 提前检测待核对：' + str(error))
        return None

    def prepare_spatial(self, session, progress, *, reprocess=False, decoded_frames=None,
                        wait_for_qr=lambda: None, wait_for_exo=lambda: None):
        """Close/import processing owns the recording reference independently of tactile review."""
        from workflow_alignment import prepare_recording_world
        from workflow_capture_inputs import publish_json
        path = session/'derived/world-preparation.json'
        metadata = read_json(session/'metadata.json')
        if not self.spatial_requested(session, reprocess, metadata):
            return None
        try:
            if not (session/'derived/paired_frames.jsonl').is_file():
                process_session(session,self.config,progress,infer_pose=False,publish_quality=False)
            # Post-recording glove products: full glove cells, then the inferred rest baseline when the calibration
            # has none (write_delivery repeats this as a fallback). A failure here never blocks the world step.
            if not self.standalone:
                try:
                    from workflow_delivery import ensure_recording_derived
                    ensure_recording_derived(session, include_exo=False)
                except Exception as error:  # optional research delivery products
                    progress('手套派生数据未生成：' + str(error))
            def prepare_exo_observations():
                if self.standalone or not metadata.get('exo_live'):
                    return None
                from workflow_delivery import ensure_exo_observations
                progress('空间配准已就绪 · 核验 EXO 腕部观测和对时')
                wait_for_qr()
                return ensure_exo_observations(session, prepared=wait_for_exo(), progress=progress)

            result = prepare_recording_world(session, progress, segments=self.segments(), decoded_frames=decoded_frames,
                                             before_deliveries=prepare_exo_observations)
        except (ValueError, OSError, KeyError) as error:
            result = dict(status='needs_input',reason=str(error))
            progress('录制空间坐标待补充：'+str(error))
        except QCCancelled:
            raise
        except Exception as error:
            if not path.is_file():
                publish_json(path,dict(status='failed',reason=str(error)))
            raise
        publish_json(path,result)
        return result

    @staticmethod
    def qc_phase(progress, name, function):
        start_phase = getattr(progress, 'start_phase', None)
        if start_phase is None:
            return function(progress)
        update, finish = start_phase(name)
        try:
            value = function(update)
        except QCCancelled:
            finish(status='cancelled')
            raise
        except Exception as error:
            finish(str(error))
            raise
        if name == 'spatial' and isinstance(value, dict) and value.get('status') == 'needs_input':
            finish(value.get('reason') or '当前录制欠缺空间定位依据', status='needs_input')
        else:
            finish()
        return value

    def finish_qc(self, progress, spatial, timing, *, timing_first=False, session=None, live_exo=False):
        from concurrent.futures import ThreadPoolExecutor

        def ready():
            return None

        with ThreadPoolExecutor(max_workers=2 if live_exo else 1, thread_name_prefix='ego-qc') as pool:
            exo = pool.submit(self.qc_phase, progress, 'exo', lambda update: self.prepare_exo_candidate(
                session, update)) if live_exo else None
            clocks = None
            if timing_first:
                self.qc_phase(progress, 'timing', timing)
            else:
                clocks = pool.submit(self.qc_phase, progress, 'timing', timing)
            result = self.qc_phase(progress, 'spatial', lambda update: spatial(
                update, clocks.result if clocks is not None else ready, exo.result if exo is not None else ready))
            if clocks is not None:
                clocks.result()
            if exo is not None:
                exo.result()
        if session is not None and not self.standalone:
            from workflow_alignment import refresh_qc_summaries

            getattr(progress, 'check_cancelled', lambda: None)()
            try:
                refresh_qc_summaries(session, segments=self.segments())
            except (OSError, ValueError, KeyError) as error:
                progress('验收汇总未更新：' + str(error))
        return result

    def prepare_intake_preview(self, session, progress):
        from ego_capture.contact_calibration import prepare_exo_frames
        from ego_capture.hevc_frames import RecordingFrames
        from ego_capture.qr_sync import analyze_recording

        def timing(update):
            prepare_exo_frames(session, self.config['minimum_free_bytes'])
            if self.automatic_alignment(session) is None:
                analyze_recording(session, update)

        with RecordingFrames(session, self.config['minimum_free_bytes'], enabled=False) as frames:
            process_session(session, self.config, progress, infer_pose=False,
                            publish_quality=False, decoded_frames=frames)
            timing(progress)
        return self.intake_status(session)

    def finalize_intake(self, session, selection, progress):
        from ego_capture.contact_calibration import review_notes
        from ego_capture.exo_calibration import process_exo
        from ego_capture.hevc_frames import RecordingFrames
        from ego_capture.qr_sync import analyze_recording

        versions = self.intake_versions(selection, review_notes(session))
        metadata = read_json(session/'metadata.json')
        reprocess_spatial = bool(selection.get('cameras'))
        live_exo = (not self.standalone and bool(metadata.get('exo_live')) and
                    self.spatial_requested(session, reprocess_spatial, metadata))
        exo_changed = bool(selection.get('cameras') or selection.get('selection_saved_at_ns'))

        def timing(update):
            if self.automatic_alignment(session) is None:
                analyze_recording(session, update, decoded_frames=frames)
            else:
                update('复用已有二维码对时')
            if selection.get('cameras') and not selection.get('exo_auto') and (
                    self.current_exo_report(session, selection) or {}).get('selection_version') != selection.get('selection_saved_at_ns', 0):
                update('正在对齐选定的 EXO 原片')
                process_exo(session, selection['cameras'], self.exo_root, self.exo_profiles,
                            self.config['minimum_free_bytes'], update,
                            measured_square_mm=selection['square_mm'],
                            video_catalog=self.exo_videos(session.name), profile_catalog=self.exo_intrinsics(session.name),
                            selection_version=selection.get('selection_saved_at_ns', 0))
            elif not selection.get('cameras') and selection.get('selection_saved_at_ns'):
                self.archive_exo_report(session)

        with RecordingFrames(session, self.config['minimum_free_bytes']) as frames:
            qc = self.qc_phase(progress, 'preview', lambda update: process_session(
                session, self.config, update, infer_pose=False, publish_quality=False, decoded_frames=frames))
            qc['intake_versions'] = versions
            spatial = self.finish_qc(progress, lambda update, wait_for_qr, wait_for_exo: self.prepare_spatial(
                session, update, reprocess=reprocess_spatial, decoded_frames=frames,
                wait_for_qr=wait_for_qr, wait_for_exo=wait_for_exo),
                timing, timing_first=exo_changed, session=session, live_exo=live_exo)
        # 2026-11-30: like prepare_recording, quality.json carries this run's world preparation (it kept the previous
        # run's copy, so the card showed stale validFrames / no stage breakdown after a 重新整理 through intake).
        qc = dict(qc, worldPreparation=spatial) if spatial is not None else qc
        return dict(qc, timeModel=self.time_model_summary(session))

    def prepare_recording(self, session, progress, *, reprocess=False):
        from ego_capture.contact_calibration import prepare_exo_frames, review_notes
        from ego_capture.hevc_frames import RecordingFrames
        from ego_capture.qr_sync import analyze_recording

        quality = session / 'derived/quality.json'
        publish = reprocess or not quality.is_file()
        meta = read_json(session / 'metadata.json')

        def timing(update):
            if meta.get('contact_calibration'):
                update('整理任务前后的校准画面')
                prepare_exo_frames(session, self.config['minimum_free_bytes'])
            if self.automatic_alignment(session) is None:
                analyze_recording(session, update, decoded_frames=frames)
            else:
                update('复用已有二维码对时')

        spatial_needed = self.spatial_requested(session, reprocess, meta)
        live_exo = not self.standalone and bool(meta.get('exo_live')) and spatial_needed
        with RecordingFrames(session, self.config['minimum_free_bytes'], enabled=spatial_needed) as frames:
            def preview(update):
                if not publish:
                    return read_json(quality)
                qc = process_session(session, self.config, update, infer_pose=False, publish_quality=False, decoded_frames=frames)
                qc['intake_versions'] = self.intake_versions(self.intake(session), review_notes(session))
                return qc

            qc = self.qc_phase(progress, 'preview', preview)
            spatial = self.finish_qc(progress, lambda update, wait_for_qr, wait_for_exo: self.prepare_spatial(
                session, update, reprocess=reprocess, decoded_frames=frames, wait_for_qr=wait_for_qr,
                wait_for_exo=wait_for_exo), timing, session=session, live_exo=live_exo)
            if spatial is not None:
                qc = dict(qc, worldPreparation=spatial)
        return dict(qc, timeModel=self.time_model_summary(session))

    @staticmethod
    def clear_interrupted_qc_scratch(session):
        from ego_capture.stereo_display import FOLDER

        derived = session/'derived'
        roots = ((derived, 'qc-frames-*', ('native-gray.u8',)),
                 (derived/FOLDER, 'build-*', ('stereo.pack', 'index.json')))
        for directory, pattern, names in roots:
            if directory.resolve() != directory:
                continue
            for scratch in directory.glob(pattern):
                if scratch.resolve() != scratch or not scratch.is_dir():
                    continue
                for name in names:
                    path = scratch/name
                    if path.is_file() and path.resolve() == path:
                        path.unlink()
                if not any(scratch.iterdir()):
                    scratch.rmdir()

    def start_quality_control(self, session_id):
        from ego_capture.folder_import import qc_requirement
        session = self.closed_session_path(session_id)
        issue = qc_requirement(session)
        if issue:
            raise ValueError(issue)
        status = self.intake_status(session)
        if status['needs_review']:
            raise ValueError('请选择对时档案，或在 02 核对旧录制接触帧')
        if status['exo_pending']:
            raise ValueError('EXO 正在扫描，完成后可整理会话。')
        selection = self.intake(session)
        needs_intake = (read_json(session/'metadata.json').get('capture_intake_required')
                        or selection.get('cameras') or selection.get('selection_saved_at_ns'))

        def process(progress):
            if needs_intake:
                return self.finalize_intake(session, selection, progress)
            return self.prepare_recording(session, progress, reprocess=True)

        return self.run_job(QC_JOB, process, session_id=session.name, qc_session=session)

    def cancel_quality_control(self, session_id):
        from workflow_capture_inputs import publish_json

        session = self.closed_session_path(session_id)
        with self.lock:
            job = self.job
            if (not self.qc_cancel or not job or job.get('label') != QC_JOB
                    or job.get('session_id') != session.name or job['status'] != 'running'):
                raise ValueError('该会话没有正在运行的整理任务')
            self.qc_cancel.set()
            job.update(cancel_requested=True, message='正在停止整理…')
            publish_json(session/'derived/qc-job.json', job)
            return dict(job)

    def run_job(self, label, function, *, session_id=None, qc_session=None):
        from workflow_capture_inputs import publish_json

        with self.lock:
            if self.job and self.job['status'] == 'running':
                raise ValueError('已有处理任务正在运行')
            if self.devices.session:
                raise ValueError('请先停止录制，再处理数据')
            job = {'label': label, 'status': 'running', 'message': '正在启动', 'started': time.time()}
            if session_id is not None:
                job['session_id'] = session_id
            cancel = threading.Event() if qc_session is not None else None
            if cancel is not None:
                previous = self.quality_job(qc_session)
                if previous and previous.get('status') == 'interrupted':
                    self.clear_interrupted_qc_scratch(qc_session)
                job['stages'] = {name: dict(status='queued') for name in QC_STAGES}
                job['cancel_requested'] = False
                publish_json(qc_session/'derived/qc-job.json', job)
            self.job = job
            self.qc_cancel = cancel

        def check_cancelled():
            if cancel is not None and cancel.is_set():
                raise QCCancelled('整理已取消')

        def progress(text):
            check_cancelled()
            job.update(message=text)

        def start_phase(name):
            started = time.monotonic()
            stages = job['stages']
            with self.lock:
                check_cancelled()
                stages[name] = dict(status='running', message='正在处理')
                publish_json(qc_session/'derived/qc-job.json', job)

            def update(text):
                with self.lock:
                    check_cancelled()
                    stages[name] = dict(status='running', message=text, elapsedSeconds=round(time.monotonic()-started, 2))
                    job.update(message=text)

            def finish(error=None, *, status=None):
                with self.lock:
                    if cancel.is_set():
                        status = 'cancelled'
                    message = error or stages[name].get('message')
                    stages[name] = dict(status=status or ('failed' if error else 'complete'), message=message,
                                        elapsedSeconds=round(time.monotonic()-started, 2))
                    publish_json(qc_session/'derived/qc-job.json', job)

            update.check_cancelled = check_cancelled
            return update, finish

        progress.check_cancelled = check_cancelled
        if cancel is not None:
            progress.start_phase = start_phase

        def work():
            status, message = 'complete', '已完成'
            result = None
            try:
                result = function(progress)
            except QCCancelled:
                status, message = 'cancelled', '整理已取消，可重新开始。'
            except Exception as error:
                status, message = 'failed', str(error)

            with self.lock:
                if cancel is not None and cancel.is_set():
                    status, message = 'cancelled', '整理已取消，可重新开始。'
                if qc_session is not None:
                    if status == 'complete':
                        try:
                            publish_json(qc_session/'derived/quality.json', dict(result, qc_started=job['started']))
                        except (OSError, TypeError, ValueError) as error:
                            status, message = 'failed', str(error)
                    if status == 'cancelled':
                        for stage in job['stages'].values():
                            if stage['status'] in ('queued', 'running'):
                                stage['status'] = 'cancelled'
                    try:
                        publish_json(qc_session/'derived/qc-job.json',
                                     dict(job, status=status, message=message, finished=time.time()))
                    except OSError as error:
                        message += ' · 无法保存任务状态：' + str(error)
                job.update(status=status, message=message, finished=time.time())
                if status == 'complete':
                    job['result'] = result

        threading.Thread(target=work, daemon=True).start()
        return job

    # ---- honest status --------------------------------------------------
    def camera_eye_assignment(self, identity):
        serial = (identity or {}).get('serial')
        assignments = self.config.get('camera_eye_assignments') or {}
        return assignments.get(serial) if serial else None

    def live_eye_labels(self, identity, calibration):
        streams = (self.camera_eye_assignment(identity) or {}).get('streams', {})
        eyes = {row.get('frame_id'): streams.get(topic, 'unknown') for topic, row in calibration.items()}
        return [eyes.get(f'cam{i}', 'unknown') for i in (0, 1)]

    def calibration_report(self):
        """Camera and glove calibration status, each item carrying its evidence class.

        The camera's own calibration is read from the device: per-eye K/D and the
        `cam0 <- cam1` transform arrive over the serial protocol. They are *reported*
        values, not measurements taken in this project, so the report keeps
        `independently_verified: False` and names what stays unverified -- the physical eye
        behind each stream index, the transform's direction convention, its unit, and any
        accuracy claim. The previous version read the per-topic calibration dict as if it
        were flat, so a session where the device *had* reported K/D still showed
        "not received".
        """
        from ego_capture import camera_calibration
        dev = self.devices
        cam = dev.state['camera']
        with dev.lock:
            identity = dict(dev.identity)
            calibration = dict(dev.calibration)
            transforms = dict(dev.transforms)
        assignment = self.camera_eye_assignment(identity)
        report = camera_calibration.device_calibration_report(
            calibration, transforms, identity, eye_assignment=assignment)
        if assignment is None and identity.get('serial'):
            legacy = camera_calibration.read_eye_assignment(self.root)
            if legacy and not (self.config.get('camera_eye_assignments') or {}):
                report['physical_eye']['previous_station_streams'] = legacy.get('streams', {})
        report['wizard'] = camera_calibration.wizard_steps(
            report, has_recording=bool(self.list_sessions()))
        report['sync'] = {
            'status': 'unverified',
            'clock_status': cam.get('clock_status', 'not_sent'),
            'note': '校时命令回执、设备钟差与视触延迟均未验证；离线 QC 只校验主机时间戳单调性与抖动。'}
        report['glove'] = {
            'status': 'unverified',
            'channel_map_source': self.config.get('contact_channel_map_source', 'unconfirmed'),
            'model_confirmed': False,
            'imu_present': 'unconfirmed',
            'note': 'VID/PID 仅识别为通用 STM32 串口设备；厂牌、通道到手指映射与 IMU 有无待实测确认。'}
        return report

    @staticmethod
    def recorded_device_report(setup):
        from ego_capture.camera_calibration import device_calibration_report

        if not isinstance(setup, dict) or not isinstance(setup.get('reported'), dict):
            raise ValueError('请选择 Ego 会话中的 calibration.json')
        report = device_calibration_report(setup['reported'], setup.get('reported_transforms') or {},
                                           setup.get('camera_identity') or {},
                                           eye_assignment=setup.get('eye_assignment'))
        report.update(touch_baseline=setup.get('touch_baseline') is not None,
                      channel_map_source=setup.get('touch_channel_map_source') or '未记录')
        return report

    def device_report(self):
        """Real serial devices vs virtual cameras are distinguishable paths."""
        from serial.tools import list_ports
        ports = [{'port': p.device, 'description': p.description,
                  'vid': p.vid, 'pid': p.pid} for p in list_ports.comports()]
        return {
            'serial_ports': ports,
            'camera_match': [p for p in ports if p['vid'] == self.config['camera_vid']
                             and p['pid'] == self.config['camera_pid']],
            'glove_match': [p for p in ports if p['vid'] == self.config['glove_vid']
                            and p['pid'] == self.config['glove_pid']],
            'virtual_cameras_note': '头戴双目和手套使用串口协议，EXO 使用系统视频设备（Windows DirectShow / macOS AVFoundation）。',
        }

    def live_sources(self, *, refresh_video=True):
        devices = self.devices
        serial = self.device_report()
        with devices.lock:
            if not self.connect_devices:
                videos, error = [], None
            else:
                try:
                    videos, error = (devices.exo.discover() if refresh_video else list(devices.exo.catalog.values())), None
                except (ValueError, av.FFmpegError) as exc:
                    videos, error = [], str(exc)
            primary = self.config.get('primary_stereo_uvc')
            if primary:
                videos = [v for v in videos if v['id'] != primary['id']]
            return dict(serial=serial, video=videos, video_error=error, primary_stereo_uvc=primary,
                        next_name=devices.next_recording_name, offline=not self.connect_devices,
                        glove_protocol=self.config.get('glove_protocol', 'qnbot_legacy'),
                        serial_selection={kind: self.config.get(f'{kind}_port_override') or ''
                                          for kind in devices.serial_generation},
                        exo=devices.exo.state())

    def _configured_files(self, base, key):
        files = self.config.get(key, [])
        if not isinstance(files, list) or any(not isinstance(path, str) or not path.strip() for path in files):
            raise ValueError(f'{key} 须为文件路径列表')
        return tuple(dict.fromkeys((base / path).resolve() for path in files))

    @staticmethod
    def _add_configured_files(catalog, files, suffixes, prefix='外部文件'):
        available = set(catalog.values())
        for index, path in enumerate(files, 1):
            if path.suffix.lower() not in suffixes or not path.is_file() or path.resolve() != path:
                continue
            if path in available:
                continue
            label = f'{prefix} {index} · {path.name}'
            while label in catalog:
                label = '外部 · ' + label
            catalog[label] = path
            available.add(path)
        return catalog

    def exo_review_views(self, folder, metadata):
        from ego_capture.exo_review import views

        selection = self.intake(folder)
        try:
            imported = self.current_exo_report(folder, selection)
        except (OSError, ValueError, KeyError):
            imported = None
        try:
            alignment = self.automatic_alignment(folder)
        except (OSError, ValueError, KeyError):
            alignment = None
        return views(folder, metadata, imported, alignment)

    def exo_intrinsics(self, session_id=''):
        from ego_capture.exo_calibration import profiles
        catalog = self._add_configured_files(profiles(self.exo_profiles), self.exo_profile_files, {'.json'})
        if session_id:
            folder = self.closed_session_path(session_id)
            files = tuple(Path(path) for path in self.intake(folder).get('exo_profile_files', []))
            self._add_configured_files(catalog, files, {'.json'}, '本次导入')
        return catalog

    def exo_videos(self, session_id='', selection=None):
        from ego_capture.qr_sync import EXO_SUFFIXES, exo_catalog
        videos = self._add_configured_files(exo_catalog(self.exo_root), self.exo_video_files, EXO_SUFFIXES)
        if session_id:
            folder = self.closed_session_path(session_id)
            intake = self.intake(folder) if selection is None else selection
            files = tuple(Path(path) for path in intake.get('exo_video_files', []))
            self._add_configured_files(videos, files, EXO_SUFFIXES, '本次导入')
            row = read_json(folder / 'metadata.json').get('exo_live', {})
            live = exo_catalog(folder / 'exo-live')
            for role, record in row.items():
                name = f'{role}-live.mp4'
                if record.get('status') == 'saved' and name in live:
                    videos[f'本次录制 · {name}'] = live[name]
        return videos

    # ---- export / loader check ------------------------------------------
    def export_session(self, session_id):
        p = self.closed_session_path(session_id)
        dest = self.export_root / f'{session_id}.zip'
        if dest.exists():
            dest.unlink()
        shutil.make_archive(str(dest.with_suffix('')), 'zip', p)
        return {'session_id': session_id, 'export_path': str(dest),
                'bytes': dest.stat().st_size, 'sha256': sha256_file(dest)}

    def import_delete_impact(self, session_id):
        if self.standalone:
            raise ValueError('独立采集服务没有导入录制')
        from ego_capture.imported_recordings import impact
        return impact(session_id, segments=self.segments())

    def import_delete(self, session_id, signature):
        if self.standalone:
            raise ValueError('独立采集服务没有导入录制')
        from ego_capture.imported_recordings import remove
        with self.lock:
            if self.job and self.job['status'] == 'running':
                raise ValueError('已有处理任务正在运行，请等待完成后再删除')
            return remove(session_id, signature, segments=self.segments())

    def delete_session_impact(self, session_id):
        from ego_capture.imported_recordings import capture_impact
        return capture_impact(session_id, segments=self.segments())

    def delete_session(self, session_id, signature):
        from ego_capture.imported_recordings import remove_capture
        with self.lock:
            if self.devices.session and self.devices.session.id == session_id:
                raise ValueError('该会话正在录制，请先停止录制再删除')
            if self.job and self.job['status'] == 'running':
                raise ValueError('已有处理任务正在运行，请等待完成后再删除')
            return remove_capture(session_id, signature, segments=self.segments())

    def loader_check(self, session_id):
        from transparent_capture.loader import SessionLoader
        from transparent_capture.qc import check_session_sync
        from transparent_capture.calibration import check_meta, check_calibrations
        p = session_path(self.root, session_id)
        out = {'session_id': session_id}
        out['meta'] = check_meta(p)
        out['sync'] = check_session_sync(p)
        out['calibrations'] = check_calibrations(p)
        try:
            loader = SessionLoader(p)
            out['streams'] = {s: {'records': len(loader.records(s))}
                              for s in loader.streams()}
        except Exception as exc:
            out['streams'] = {'error': str(exc)}
        derived = p / 'derived/paired_frames.jsonl'
        out['paired_frames'] = len(read_jsonl(derived)) if derived.exists() else 0
        out['quality_processed'] = (p / 'derived/quality.json').exists()
        ready = (out['meta']['pass'] and out['sync']['pass']
                 and out.get('quality_processed', False) and out['paired_frames'] > 0)
        out['training_data_load_ready'] = bool(ready)
        out['readiness_note'] = ('通过仅代表离线加载链路完整（元数据/时间戳/QC/配对帧）；'
                                 '标定未测量与同步未验证仍会如实保留在结果中。')
        return out

    def dataset_loader_check(self, dataset_id):
        if not re.fullmatch(r'[A-Za-z0-9_.-]{1,100}', dataset_id):
            raise ValueError('Invalid dataset identifier')
        d = self.root / 'datasets' / dataset_id
        manifest_path = d / 'manifest.json'
        if not manifest_path.exists():
            raise ValueError('Dataset not found')
        manifest = read_json(manifest_path)
        samples = []
        with (d / 'samples.jsonl').open(encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    samples.append(json.loads(line))
        missing = [s['sample_id'] for s in samples[:50]
                   if not (Path(s['image0']).exists() and Path(s['image1']).exists())]
        return {'dataset_id': dataset_id, 'manifest': manifest,
                'sample_rows_checked': min(len(samples), 50),
                'missing_images': missing[:10],
                'load_ready': bool(manifest.get('train_ready', False)) and not missing,
                'note': 'load_ready 仅表示清单与图像文件可加载；科学结论仍取决于已复核标签与未验证的标定/同步状态。'}

    # ---- offline replay (read-only sources) ------------------------------
    def replay(self, session_id=None):
        if self.devices.session:
            raise ValueError('请先停止录制')
        if self.devices.replay_thread and self.devices.replay_thread.is_alive():
            raise ValueError('已有回放正在运行')
        if session_id:
            source = session_path(self.root, session_id) / 'camera.bin'
        else:
            source = Path(self.config['replay_source'])
        if not source.exists():
            raise ValueError('没有可用的历史录像')
        self.devices.state['mode'] = 'replay'
        self.devices.replay_stop.clear()

        def run():
            # Preview playback never creates an acquisition or fabricates a
            # synchronized glove stream.
            self.devices.stop.wait(.2)
            for q in self.devices.video_queues:
                q.put(None)
            parser = VisioDecoder()
            with source.open('rb') as f:
                while True:
                    data = f.read(32768)
                    if not data:
                        break
                    if self.devices.replay_stop.is_set() or self.devices.stop.is_set():
                        break
                    self.devices.consume('camera', parser, data, time.time_ns(), time.monotonic_ns())
                    self.devices.replay_stop.wait(.015)
            self.devices.state['notice'] = '历史相机回放结束；此回放没有配对触觉数据'
        self.devices.replay_thread = threading.Thread(target=run, daemon=True)
        self.devices.replay_thread.start()
        return {'mode': 'replay', 'source': str(source)}


class CaptureRoutes:
    """Namespaced HTTP routes mounted by the local Ego workbench."""

    @property
    def app(self):
        return self.server.app

    def send(self, code, data, kind='application/json; charset=utf-8', *, cache_control='no-store'):
        if isinstance(data, (dict, list)):
            data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode('utf-8')
        if isinstance(data, str):
            data = data.encode('utf-8')
        gzipped = False
        if (len(data) > 2048 and 'gzip' in (self.headers.get('Accept-Encoding') or '')
                and (kind.startswith('application/json') or kind.startswith('text/'))):
            # 2026-12-01 (load time): segment-view / delivery JSON is 0.5-2.4 MB and compresses ~8x
            import gzip
            data, gzipped = gzip.compress(data, compresslevel=5, mtime=0), True
        self.send_response(code)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(data)))
        if gzipped:
            self.send_header('Content-Encoding', 'gzip')
            self.send_header('Vary', 'Accept-Encoding')
        self.send_header('Cache-Control', cache_control)
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_review_video(self, path):
        original = path.stat()
        size = original.st_size
        range_header = self.headers.get('Range')
        start, end = 0, size - 1
        if range_header is not None:
            match = re.fullmatch(r'bytes=(\d{0,20})-(\d{0,20})', range_header)
            if match and match[1]:
                start = int(match[1])
                end = min(end, int(match[2])) if match[2] else end
            elif match and match[2]:
                start = max(0, size - int(match[2]))
            else:
                start = size
            if start > end:
                self.send_response(416)
                self.send_header('Content-Range', f'bytes */{size}')
                self.send_header('Content-Length', '0')
                self.end_headers()
                return
        self.send_response(206 if range_header is not None else 200)
        self.send_header('Content-Type', {'.mov': 'video/quicktime', '.webm': 'video/webm'}.get(path.suffix.lower(), 'video/mp4'))
        self.send_header('Content-Length', str(end - start + 1))
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Cache-Control', 'private, no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        if range_header is not None:
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        self.end_headers()
        position = start
        try:
            while position <= end:
                # A paused browser can block socket writes. Release the Windows handle first
                # so an operator can recycle the whole recording during playback.
                with path.open('rb') as handle:
                    current = os.fstat(handle.fileno())
                    if (not os.path.samestat(original, current) or original.st_size != current.st_size
                            or original.st_mtime_ns != current.st_mtime_ns):
                        break
                    handle.seek(position)
                    block = handle.read(min(1 << 20, end - position + 1))
                if not block:
                    break
                self.wfile.write(block)
                position += len(block)
        except (FileNotFoundError, BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        if position <= end:
            self.close_connection = True

    def get_capture(self, path, query):
        try:
            app = self.app
            if path in ('/qr-timecode.html', '/qr-timecode.js', '/qr-renderer.js', '/qr-clock', '/qr-board.png'):
                from ego_capture.qr_display import response
                body, kind = response(path)
                return self.send(200, body, kind)
            if path == '/api/calibration/timing':
                return self.send(200, app.timing_calibration.state())
            if path == '/api/calibration/timing/preview':
                return self.send(200, app.timing_calibration.preview())
            if path == '/api/calibration/visuotactile-clock':
                return self.send(200, app.visuotactile_clock_state())
            if path == '/api/calibration/visuotactile-clock/profile':
                return self.send(200, app.visuotactile_clock_profile(query.get('kind', ['vc'])[0],
                                                                     query.get('version', ['0'])[0]))
            if path == '/api/calibration/qr-inputs':
                return self.send(200, {'videos': sorted(app.exo_videos(query.get('id', [''])[0])),
                                       'directory': str(app.exo_root)})
            if path == '/api/exo/options':
                return self.send(200, {'video_directory': str(app.exo_root),
                                       'profile_directory': str(app.exo_profiles),
                                       'videos': sorted(app.exo_videos(query.get('id', [''])[0])),
                                       'profiles': sorted(app.exo_intrinsics(query.get('id', [''])[0]))})
            if path == '/api/exo/station':
                from ego_capture import exo_station
                return self.send(200, exo_station.state(app))
            if path == '/api/exo/station/profile':
                from ego_capture.exo_calibration import read_profile
                profile = app.exo_intrinsics().get(query.get('id', [''])[0])
                if profile is None:
                    return self.send(404, {'message': '找不到内参档案'})
                return self.send(200, read_profile(profile))
            if path == '/api/exo/intrinsics-example':
                example = ROOT / 'configs/ego-exo-intrinsics.example.json'
                return self.send(200, example.read_bytes(), 'application/json; charset=utf-8')
            if path == '/api/exo/board.png':
                from ego_capture.exo_calibration import board_png
                return self.send(200, board_png(), 'image/png')
            if path in ('/api/exo/review-video', '/api/exo/review-poster', '/api/exo/review-frame'):
                folder = app.closed_session_path(query.get('id', [''])[0])
                metadata = read_json(folder / 'metadata.json')
                if metadata.get('session_id') != folder.name:
                    raise ValueError('录制身份不一致')
                track_id, revision = (query.get(key, [''])[0] for key in ('track', 'v'))
                track = next((track for track in app.exo_review_views(folder, metadata)
                              if track.id == track_id and track.path is not None and track.version == revision), None)
                if track is None:
                    return self.send(404, {'message': '找不到所选会话的 EXO 录像'})
                if path.endswith('-video'):
                    return self.send_review_video(track.path)
                if path.endswith('-poster'):
                    image = track.poster()
                elif 'frame' in query:
                    image = track.frame_at(int(query['frame'][0]))
                else:
                    time_s = float(query.get('time_s', ['nan'])[0])
                    image = track.frame(time_s)
                return (self.send(200, image, 'image/jpeg') if image else
                        self.send(404, {'message': '此时间没有可用的 EXO 画面'}))
            if path == '/api/exo/result':
                folder = app.closed_session_path(query.get('id', [''])[0])
                return self.send(200, app.current_exo_report(folder, app.intake(folder)) or {'status': 'missing'})
            if path == '/api/calibration/qr-result':
                from ego_capture.qr_sync import REPORT
                folder = app.closed_session_path(query.get('id', [''])[0])
                report = folder / 'derived' / REPORT
                if report.is_file():
                    return self.send(200, read_json(report))
                exo_report = folder / 'derived' / 'exo-session.json'
                if exo_report.is_file():
                    return self.send(200, read_json(exo_report)['sync'])
                return self.send(200, app.automatic_alignment(folder) or {'status':'missing'})
            if path == '/api/live/sources':
                return self.send(200, app.live_sources())
            if path.startswith('/preview/live/') and path.endswith('.mjpg'):
                role = path.removeprefix('/preview/live/').removesuffix('.mjpg')
                if role not in ('0','1','exo1','exo2','exo3'):
                    raise ValueError('无效的预览来源')
                from .live_preview import serve
                return serve(self, app.devices, int(role) if role.isdigit() else role,
                             overlay=query.get('overlay') == ['pose'])
            if path.startswith('/frame/exo'):
                role = path.removeprefix('/frame/').removesuffix('.jpg')
                with app.devices.lock:
                    feed = app.devices.exo.feeds.get(role)
                    image = feed.preview if feed else None
                if image and time.monotonic_ns() - image[0] < 3_000_000_000:
                    return self.send(200, image[1], 'image/jpeg')
                return self.send(404, {'message': '等待画面'})
            if path == '/api/state':
                out = app.devices.snapshot()
                out.update(token=app.token, job=app.job, output_root=str(app.root),
                           station=app.config.get('station', 'v2'), standalone=app.standalone,
                           qr_phone_url=app.qr_phone_url, contact_calibration_supported='glove' in app.devices.recording_glove_streams(),
                           recording_blocker=(app.devices.recording_blocker() if app.connect_devices else
                                              '当前为离线整理模式。连接设备并取消 --offline 后可录制。'),
                           recording_world_blocker=(app.devices.recording_blocker(exo_optional=True) if app.connect_devices
                                                    else '当前为离线整理模式。连接设备后可录制。'),
                           code_root=str(ROOT), git_commit=app.git_commit,
                           origin_expected=['http://127.0.0.1:%d' % app.config['port'],
                                            'http://localhost:%d' % app.config['port']],
                           previews_present=[app.devices.previews[0] is not None,
                                             app.devices.previews[1] is not None],
                           preview_hz=app.devices.preview_hz())
                return self.send(200, out)
            if path == '/api/live/meta':
                # Lightweight fast-poll endpoint: only what the preview loop
                # needs, so live preview latency is decoupled from the heavy
                # full /api/state snapshot.
                d = app.devices
                from ego_capture.record_controls import status
                with d.lock:
                    session = d.session
                    seconds = (time.monotonic_ns() - session.start_mono_ns) / 1e9 if session else 0.
                    rec = (dict(session_id=session.id, name=session.metadata.get('name'),
                                contact_phase=d.contact_phase(session),
                                seconds=seconds, recording_world=session.metadata.get('recording_world'),
                                bytes=session.byte_count + d.exo.bytes(), **status(session, seconds)) if session else None)
                    now = time.monotonic()
                    payload = {
                        'ts': time.time(), 'server_mono_ns': time.monotonic_ns(),
                        'mode': d.state['mode'], 'notice': d.state['notice'],
                        'cam_shape': [d.state['camera'].get(f'cam{cam}_shape') for cam in (0, 1)],
                        'preview_size': list(d.preview_size),
                        'physical_eyes': app.live_eye_labels(d.identity, d.calibration),
                        'vision_sides': [],
                        'vision_detected': [row['hand'] for row in d.state['pose'].get('hands', [])],
                        'previews_present': [
                            preview is not None and entry is not None and now - entry['arrived'] < 3
                            for preview, entry in zip(d.previews, d.latest, strict=True)],
                        'exo': d.exo.state(), 'next_name': d.next_recording_name,
                        'recording': rec, 'preview_hz': d.preview_hz()}
                return self.send(200, payload)
            if path == '/api/live/touch':
                # Drains scored touch samples newer than the client cursor so
                # short presses survive between polls (server samples ~20 Hz).
                try:
                    cursor = int(query.get('cursor', ['0'])[0])
                except ValueError:
                    raise ValueError('cursor must be an integer')
                if query.get('compact') == ['1']:
                    return self.send(200, app.devices.drain_touch(detail=False))
                return self.send(200, app.devices.drain_touch(cursor))
            if path == '/api/settings/paths':
                return self.send(200, app.path_settings())
            if path == '/api/calibration':
                return self.send(200, app.calibration_report())
            if path == '/api/phone-page':
                from ego_capture import phone_page
                return self.send(200, phone_page.status(app))
            if path == '/api/calibration/head-stereo':
                return self.send(200, app.head_stereo_state())
            if path == '/api/calibration/head-stereo/progress':
                return self.send(200, app.head_stereo_progress().snapshot())
            if path == '/api/calibration/recorded-device':
                folder = app.closed_session_path(query.get('id', [''])[0])
                return self.send(200, app.recorded_device_report(read_json(folder / 'calibration.json')))
            if path == '/api/devices':
                return self.send(200, app.device_report())
            if path == '/api/probe/report':
                return self.send(200, app.devices.probe_report())
            if path == '/api/probe/sequence':
                return self.send(200, app.devices.probe_sequence_status())
            if path in ('/api/recording-world/board/0.jpg', '/api/recording-world/board/1.jpg'):
                image = app.recording_world().board_preview(int(path[-5]))
                return self.send(200, image, 'image/jpeg') if image else self.send(404, {'message': '等待双目标定板画面'})
            if path.startswith('/api/world/preview/'):
                eye = path.removeprefix('/api/world/preview/').removesuffix('.jpg')
                world = app.world_space()
                image = (world.ego_head.preview(int(eye[-1])) if eye in ('ego0', 'ego1') else
                         world.preview(eye) if eye in ('a', 'b') else None)
                return self.send(200, image, 'image/jpeg') if image else self.send(404, {'message': '等待相机分目画面'})
            if path == '/api/world/stream':
                from .world_stream import serve
                return serve(self, app.world_space(), rate_hz=30 if query.get('rate') == ['30'] else 120)
            if path == '/api/world/state':
                return self.send(200, app.world_space().snapshot())
            if path == '/api/recording-world/state':
                view = query.get('view', ['world'])[0]
                return self.send(200, app.recording_world().snapshot(view))
            if path == '/api/handpose/contract':
                return self.send(200, app.handpose_module().contract_report())
            if path == '/api/handpose/fixture':
                hp = app.handpose_module()
                return self.send(200, hp.fixture_payload(hp.synthetic_replay_fixture()))
            if path == '/api/handpose/replay':
                hp = app.handpose_module()
                report = app.handpose_report_path(query.get('report', [''])[0])
                return self.send(200, hp.replay_report_payload(report or
                                                              app.handpose_default_report()))
            if path == '/api/handpose/marker':
                return self.send(200, app.fiducial_module().marker_guide())
            if path == '/api/handpose/marker-layout':
                module = app.marker_layout_module()
                layout = module.load_layout(app.root)
                out = dict(layout)
                out['summary'] = module.layout_summary(layout)
                out['default_row'] = module.default_marker()
                out['default_rows'] = module.default_layout()['markers']
                out['orientation_options'] = module.orientation_options()
                out['usage'] = ('每一行是一个二维码标识：IDX 是检测器报告的标识号，位置是它在 '
                                'wrist_local（手局部坐标系）中的米制位置，姿态从下拉框选（朝手背'
                                '外法线 / 朝拇指方向）。位置表是「声明值」，不是实测值；两枚以上'
                                '同时可见时用互相一致性交叉检查。')
                return self.send(200, out)
            if path == '/api/handpose/marker.png':
                idx = str(query.get('idx', [''])[0]).strip()
                if not idx:
                    return self.send(200, app.fiducial_module().marker_png(), 'image/png')
                if not re.fullmatch(r'[0-9]{1,3}', idx):
                    raise ValueError('Invalid marker idx')
                pixels = min(max(int(query.get('pixels', ['1024'])[0]), 128), 4096)
                return self.send(200,
                                 app.marker_layout_module().marker_plate_png(int(idx),
                                                                             pixels=pixels),
                                 'image/png')
            if path == '/api/calibration/wrist-profiles':
                return self.send(200, app.wrist_archive())
            if path.startswith('/api/calibration/recordings/') and path.endswith('/glove-weights'):
                # Read-only: glove cell -> MANO face weights W of the map the recording uses (glove_surface_weights).
                from ego_capture import touch_layout
                rid = urllib.parse.unquote(path[len('/api/calibration/recordings/'):-len('/glove-weights')])
                try:
                    return self.send(200, touch_layout.weights_of_recording(rid))
                except LookupError as error:
                    return self.send(200, dict(recordingId=rid, exists=False, error=str(error)))
            if path.startswith('/api/calibration/recordings/') and path.endswith('/glove-map'):
                # Read-only: the glove touch map (设定档案 version) a recording uses, glove_touch_maps.resolve; 03 reads
                # the same resolution. No binding -> map/binding null (not 404).
                from ego_hand import glove_touch_maps as gtm
                rid = urllib.parse.unquote(path[len('/api/calibration/recordings/'):-len('/glove-map')])
                got = gtm.resolve(rid)
                if got is None:
                    return self.send(200, dict(recordingId=rid, exists=False, id=None, profileId=None, version=None,
                                               sha256=None, path=None, binding=None, map=None))
                where = _data_root.resolve(got['path'])
                return self.send(200, dict(recordingId=rid, exists=True, id=got['id'], profileId=gtm.lineage(got['map']),
                                           name=gtm.display_name(got['map']), version=got['version'], sha256=got['sha256'],
                                           path=_data_root.rel(where, ROOT).as_posix() if _data_root.within(where, ROOT) else str(where),
                                           binding=got['binding'], map=got['map']))
            if path in ('/api/calibration/touch-layouts', '/api/calibration/touch-layout'):
                # 01 设备与标定 → 手套触觉布局: setting profiles (glove touch maps: five fingers + palm, cells, directions,
                # MANO area); every recording picks one profile. touch-layouts = profiles + recordings, touch-layout = one.
                from ego_capture import touch_layout
                known = app.touch_layout_recordings()
                if path.endswith('layouts'):
                    return self.send(200, touch_layout.profiles(known))
                try:
                    return self.send(200, touch_layout.read_profile((query.get('profile') or [''])[0] or None,
                                                                    default_for=(query.get('default') or [''])[0] or None,
                                                                    map_id=(query.get('version') or [''])[0] or None))
                except LookupError as error:
                    return self.send(404, {'error': str(error)})
            if path == '/api/handpose/marker-registration':
                record = app.root / 'calibration' / 'marker-registration.json'
                if not record.exists():
                    raise ValueError('还没有做过二维码标定：请先点「用当前画面标定手→视觉」')
                return self.send(200, read_json(record))
            if path == '/api/motion/calibration':
                return self.send(200, app.devices.motion_calibration_status())
            if path == '/api/depth/models':
                return self.send(200, app.depth_runner().list_models())
            if path == '/api/train/status':
                return self.send(200, app.depth_module().train_status())
            if path == '/api/depth/status':
                return self.send(200, app.depth_runner().status())
            if path == '/api/depth/track/status':
                return self.send(200, app.depth_tracker().status())
            if path == '/api/depth/metrics':
                return self.send(200, app.depth_module().official_metrics())
            if path == '/api/depth/gallery':
                from ego_capture import eval_gallery
                return self.send(200, eval_gallery.gallery_report())
            if path == '/api/depth/gallery/image':
                from ego_capture import eval_gallery
                dataset = query.get('dataset', [''])[0]
                name = query.get('panel', [''])[0]
                if dataset not in eval_gallery.GALLERY_SOURCES:
                    raise ValueError('Invalid gallery dataset')
                if not re.fullmatch(r'[A-Za-z0-9_.-]{1,90}\.jpg', name):
                    raise ValueError('Invalid panel name')
                p = eval_gallery.GALLERY_ROOT / dataset / name
                if not p.exists():
                    raise ValueError('Panel not found')
                return self.send(200, p.read_bytes(), 'image/jpeg')
            if path == '/api/metrics':
                return self.send(200, app.metrics_report())
            if path == '/api/health':
                return self.send(200, {'service': 'capture-station-event-review', 'token': app.token})
            if path == '/api/events':
                return self.send(200, app.tactile_events(query.get('hand', ['left'])[0]).get(query.get('id', [''])[0]))
            if path == '/api/manual-events':
                from ego_capture.manual_events import list_events
                folder = app.closed_session_path(query.get('id', [''])[0])
                scope = json.loads(query.get('scope', ['null'])[0])
                return self.send(200, list_events(folder, scope, registry=app.segments()))
            if path == '/api/sessions':
                return self.send(200, app.list_sessions())
            if path == '/api/imports':
                return self.send(200, app.import_catalog())
            if path == '/api/intake':
                folder = app.closed_session_path(query.get('id', [''])[0])
                return self.send(200, app.intake_status(folder))
            if path == '/api/intake-exo':
                folder = app.closed_session_path(query.get('id', [''])[0])
                return self.send(200, app.intake_exo_state(folder))
            if path == '/api/recorded-setups':
                return self.send(200, app.setup_catalog())
            if path == '/api/recorded-tactile':
                from ego_capture.recorded_tactile import recorded_hand_at
                folder = app.closed_session_path(query.get('id', [''])[0])
                meta = read_json(folder / 'metadata.json')
                time_s = float(query.get('time', ['nan'])[0])
                if meta.get('session_id') != folder.name or not 0 <= time_s <= meta['duration_s']:
                    raise ValueError('触觉时间超出所选录制')
                from ego_capture.contact_calibration import review_camera_axes, timing_for_recording
                hand = query.get('hand', ['left'])[0]
                timing, camera, _ = (timing_for_recording(folder, meta)
                                     if hand == 'left' and meta.get('contact_calibration') else ({}, None, None))
                axes = review_camera_axes(folder, meta, camera) if camera else None
                return self.send(200, dict(sessionId=folder.name, tactileTiming=timing,
                                           sample=recorded_hand_at(folder, meta['start_mono_ns'], time_s,
                                                                   timing=timing, camera_axes=axes, hand=hand)))
            if path == '/api/policy-labels':
                from ego_capture.policy_labels import policy_labels
                return self.send(200, policy_labels({
                    key: query.get(key, [''])[0]
                    for key in ('clip', 'recordingId', 'segmentId', 'segmentRevision')}))
            if path == '/api/guided':
                from ego_capture import guided_capture
                return self.send(200, guided_capture.status(app, query.get('id', [None])[0]))
            if path == '/api/datasets':
                return self.send(200, [read_json(p) for p in
                                       sorted((app.root / 'datasets').glob('*/manifest.json'), reverse=True)])
            if path in ('/api/contact-calibration', '/api/contact-calibration/frame'):
                from ego_capture import contact_calibration
                folder = app.closed_session_path(query.get('id', [''])[0])
                cam = query.get('cam', ['cam0'])[0]
                if path.endswith('/frame'):
                    image = contact_calibration.frame_path(folder, cam, query.get('frame', [''])[0])
                    return self.send(200, image.read_bytes(), 'image/jpeg')
                return self.send(200, contact_calibration.view(folder, query.get('part', ['before'])[0], cam))
            if path == '/api/session':
                p = session_path(app.root, query.get('id', [''])[0])
                from ego_capture import guided_capture
                quality = p / 'derived/quality.json'
                view = query.get('view')
                if view in (['quality'], ['review']):
                    meta = read_json(p / 'metadata.json')
                    if meta.get('session_id') != p.name:
                        raise ValueError('录制身份不一致')
                    preview = p / 'derived/capture-preview.json'
                    detail = {'metadata': meta,
                              'quality': read_json(quality) if quality.is_file() else None,
                              'preview_quality': read_json(preview) if not quality.is_file() and preview.is_file() else None,
                              'setup': app.review_setup(p.name), 'glove_clock': app.glove_clock_summary(p, meta),
                              'parameters': app.editable_parameters(p)}
                    if view == ['review']:
                        from workflow_segments import review_intervals
                        from visuotactile.storage import active_ranges, is_paused, paused_ranges
                        from ego_capture.record_controls import read_marks
                        pauses = paused_ranges(meta)
                        detail['active_ranges'] = active_ranges(meta)
                        detail['operator_marks'] = read_marks(p, meta['duration_s'])
                        guided_file = p / guided_capture.FILE
                        guided = read_json(guided_file) if guided_file.is_file() else None
                        from ego_capture.segment_edits import superseded_ranges

                        registry = app.segments()
                        detail['segments'] = review_intervals(p.name, meta['duration_s'], guided, registry=registry)
                        detail['superseded_segment_ranges'] = superseded_ranges(registry, p.name)
                        detail['exo_views'] = [track.describe() for track in app.exo_review_views(p, meta)]
                        detail['frames'] = read_jsonl(p / 'derived/paired_frames.jsonl')
                        from ego_capture.stereo_display import load_stereo_display
                        display = load_stereo_display(p)
                        if display:
                            detail['stereo_cache'] = {name:display[name] for name in ('generation', 'fps', 'frames')}
                        if detail['quality'] or detail['preview_quality']:
                            detail['touch_signal'] = app.replay_touch_signal(p)
                        timing, camera = {}, None
                        if meta.get('contact_calibration'):
                            from visuotactile.storage import recorded_task_range
                            task = recorded_task_range(meta)
                            from ego_capture.contact_calibration import timing_for_recording
                            timing, camera, _ = timing_for_recording(p, meta)
                            detail['tactile_timing'] = timing
                            detail['task_range'] = task
                            detail['segments'] = [row for row in detail['segments']
                                                  if task and task[0] <= row['startS'] < row['endS'] <= task[1]]
                            detail['frames'] = [
                                row for row in detail['frames'] if task and task[0] <= row['t_s'] < task[1]]
                            if display:
                                detail['stereo_cache']['frames'] = [
                                    row for row in display['frames'] if task and task[0] <= row[2] < task[1]]
                            if task and not any(row['name'] == 'task' and (row['startS'],row['endS']) == task
                                                for row in detail['segments']):
                                detail['segments'].insert(0, dict(name='task',label='正式任务',
                                                                  startS=task[0],endS=task[1],category='normal'))
                        if pauses:
                            detail['frames'] = [row for row in detail['frames'] if not is_paused(row['t_s'], pauses)]
                            if display:
                                detail['stereo_cache']['frames'] = [
                                    row for row in detail['stereo_cache']['frames'] if not is_paused(row[2], pauses)]
                        if detail['quality'] or detail['preview_quality']:
                            from ego_capture.contact_calibration import review_camera_axes
                            from ego_capture.recorded_tactile import review_touch_curves
                            try:
                                axes = review_camera_axes(p, meta, camera) if camera else None
                                curves = review_touch_curves(p, meta, timing, axes)
                            except (OSError, KeyError, ValueError, TypeError):
                                curves = []
                            if pauses:
                                for curve in curves:
                                    curve['samples'] = [point for point in curve['samples'] if not is_paused(point[0], pauses)]
                            detail['touch_curves'] = curves
                    return self.send(200, detail)
                preview_ready = (p / 'derived/capture-preview.json').is_file()
                signals = app.replay_touch_signal(p) if quality.is_file() or preview_ready else []
                return self.send(200, {'metadata': read_json(p / 'metadata.json'),
                                       'annotations': read_json(p / 'annotations.json'),
                                       'quality': read_json(quality) if quality.exists() else None,
                                       'guided_capture': read_json(p / guided_capture.FILE) if (p / guided_capture.FILE).exists() else None,
                                       'frames': read_jsonl(p / 'derived/paired_frames.jsonl'),
                                       'signals': signals})
            if path == '/api/session/delete-impact':
                return self.send(200, app.delete_session_impact(query.get('id', [''])[0]))
            if path == '/api/session/import-delete-impact':
                return self.send(200, app.import_delete_impact(query.get('id', [''])[0]))
            if path == '/api/workflow-segments':
                # Registered segments of one recording with the backend's alignment/delivery state.
                from workflow_alignment import alignment_state, delivery_status
                from workflow_segments import input_publication

                p = app.closed_session_path(query.get('session_id', [''])[0])
                registry = app.segments()
                rows = []
                for s in registry.items():
                    if s.recording_id != p.name or s.legacy:
                        continue
                    publication = input_publication(s, registry.viewer)
                    if registry.standalone and publication:
                        state = dict(aligned=None, deliveryStatus=publication.get('deliveryStatus'))
                    else:
                        state = (registry.input_status(s) if registry.standalone else
                                 dict(alignment_state(s), deliveryStatus=delivery_status(s, viewer=registry.viewer)))
                    rows.append(dict(key=s.key, name=s.segment_id, category=s.row.get('category'),
                                     source=s.row.get('source'), start_s=s.row['start_s'], end_s=s.row['end_s'],
                                     aligned=state['aligned'], reason=state.get('reason'),
                                     deliveryStatus=state['deliveryStatus'], publication=publication))
                rows.sort(key=lambda row: row['start_s'])
                return self.send(200, {'session_id': p.name, 'segments': rows})
            if path == '/api/world-frame/live':
                from ego_capture.world_frame import live_board
                from ego_capture.exo_station import square_mm
                picture=app.devices.previews[0]
                latest=app.devices.latest[0]
                if not picture or not latest or time.monotonic()-latest['arrived']>=3:
                    return self.send(200,dict(status='waiting',cameraFromWorld=None))
                return self.send(200,live_board(picture,app._live_intrinsics_cam0(),square_mm(app)))
            if path == '/api/alignment/live':
                # Live check of the unified alignment: 01's tag chain on the newest exposure.
                from ego_capture.live_alignment import snapshot
                from ego_capture.marker_layout import layout_path, load_layout
                with app.devices.lock:
                    session = app.devices.session
                    layouts = session.metadata.get('wristMarkerLayouts') if session else None
                source = 'recording' if layouts else 'station'
                if not layouts and layout_path(app.root).is_file():
                    # Same left-hand stamping as a new recording (station_devices.start_recording).
                    layout = load_layout(app.root)
                    layouts = {'left': {'frame': layout['frame'], 'markers': layout['markers']}}
                from ego_capture.exo_station import square_mm
                return self.send(200, snapshot(app.devices, layouts, layout_source=source, square_mm=square_mm(app)))
            if path == '/api/export':
                return self.send(200, app.export_session(query.get('id', [''])[0]))
            if path == '/api/loader-check':
                return self.send(200, app.loader_check(query.get('id', [''])[0]))
            if path == '/api/dataset-loader-check':
                return self.send(200, app.dataset_loader_check(query.get('id', [''])[0]))
            if path.startswith('/frame/'):
                cam = int(path.split('/')[2].split('.')[0])
                if cam not in (0, 1):
                    raise ValueError('Invalid camera')
                image = app.devices.previews[cam]
                return self.send(200, image, 'image/jpeg') if image else self.send(404, {'message': '等待画面'})
            if path == '/api/stereo-frame':
                from ego_capture.stereo_display import load_stereo_display, read_stereo_frame
                folder = app.closed_session_path(query.get('id', [''])[0])
                eye = query.get('eye', [''])[0]
                ns = query.get('ns', [''])[0]
                if eye not in ('0', '1') or not re.fullmatch(r'[0-9]{1,20}', ns):
                    raise ValueError('无效的双目缓存帧')
                index = load_stereo_display(folder)
                revision = query.get('v', [''])[0]
                frame = (read_stereo_frame(folder, index, int(eye), ns)
                         if index and revision == index['generation'] else None)
                if frame is None:
                    return self.send(404, {'error':'双目缓存缺少对应曝光'})
                return self.send(200, frame, 'image/jpeg', cache_control='private, max-age=31536000, immutable')
            if path == '/api/image':
                relative = query.get('image', [''])[0]
                if not re.fullmatch(r'cam[01]/[0-9]+\.jpg', relative):
                    raise ValueError('Invalid image')
                image = app.review_frame_path(query.get('id', [''])[0], relative)
                return self.send(200, image.read_bytes(), 'image/jpeg')
            if path in ('/device-glove/protocol.js', '/device-glove/palm-pressure.js',
                        '/device-glove/hand-model.js', '/device-glove/glove-skin.js',
                        '/device-glove/wrist-imu.js', '/device-glove/monitor.js', '/device-glove/hand-posable.glb'):
                content_type = 'model/gltf-binary' if path.endswith('.glb') else 'text/javascript; charset=utf-8'
                return self.send(200, (WEB / path[1:]).read_bytes(), content_type)
            if path in ('/', '/index.html', '/app.js', '/style.css', '/guided-capture.js',
                        '/review_event_view.js', '/recorded-hand-view.js', '/exo-setup.js', '/contact-calibration.js',
                        '/paired-folder.js', '/station-paths.js', '/world.html', '/world.js', '/world-display.js', '/recording-world.js', '/recording-wrist.js',
                        '/touch-layout.js', '/head-stereo.js', '/phone-page.js', '/visuotactile-clock.js'):
                p = WEB / ('index.html' if path == '/' else path[1:])
                return self.send(200, p.read_bytes(),
                                 (mimetypes.guess_type(p.name)[0] or 'text/plain') + '; charset=utf-8')
            self.send(404, {'error': 'Not found'})
        except Exception as exc:
            self.send(400, {'error': str(exc)})

    def post_capture(self, path):
        try:
            app = self.app
            expected = f"http://127.0.0.1:{app.config['port']}"
            expected_all = (expected, expected.replace('127.0.0.1', 'localhost'))
            origin = self.headers.get('Origin')
            path_only = urllib.parse.urlsplit(self.path).path
            origin_parts = None
            if origin:
                try:
                    origin_parts = urllib.parse.urlsplit(origin)
                except ValueError:
                    origin_parts = None
            origin_loopback = (
                origin_parts is not None
                and origin_parts.scheme == 'http'
                and origin_parts.hostname in ('127.0.0.1', 'localhost', '::1')
                and origin_parts.port in (None, app.config['port'])
            )
            if origin and not origin_loopback:
                diag = {'ts': time.strftime('%Y-%m-%dT%H:%M:%S'),
                        'path': path_only,
                        'expected_origin': list(expected_all),
                        'actual_origin': origin,
                        'remote_addr': self.client_address[0],
                        'verdict': 'rejected'}
                _log_origin_rejection(diag)
                return self.send(403, {'error': 'Origin rejected', 'origin_diagnostic': diag})
            if origin and origin not in expected_all:
                # Accepted loopback deviation. The Origin header is
                # browser-controlled (page JS cannot set it), so a portless
                # 'http://127.0.0.1' can only come from a local document or a
                # local browser component that rewrites the header. The
                # 2026-09-17 23:12-23:22 incidents showed exactly that on the
                # operator's machine while the page origin itself was correct,
                # so blocking it only locks the operator out; a foreign page
                # would still send its own origin and be rejected above.
                _log_origin_rejection({'ts': time.strftime('%Y-%m-%dT%H:%M:%S'),
                                       'path': path_only,
                                       'expected_origin': list(expected_all),
                                       'actual_origin': origin,
                                       'remote_addr': self.client_address[0],
                                       'verdict': 'accepted_loopback_deviation'})
            if self.headers.get('X-Capture-Token') != app.token:
                return self.send(403, {'error': '请刷新本地页面'})
            size = int(self.headers.get('Content-Length', '0'))
            # 10 MB: depth inference uploads a camera frame as base64 JPEG.
            if not 0 <= size <= 10_000_000:
                raise ValueError('Request too large')
            data = json.loads(self.rfile.read(size) or b'{}')
            dev = app.devices
            if path == '/api/settings/paths':
                result = app.save_paths(data)
            elif path == '/api/settings/choose-path':
                result = {'paths': station_paths.choose(data.get('field'), app.config_base, data.get('current', ''))}
            elif path == '/api/exo/station':
                from ego_capture import exo_station
                result = exo_station.save(app, data)
            elif path == '/api/exo/station/calibrate':
                from ego_capture import exo_station
                result = exo_station.calibrate_video(app)
            elif path == '/api/exo/station/profiles':
                from ego_capture import exo_station
                result = exo_station.import_profiles(app)
            elif path == '/api/calibration/head-stereo/capture':
                result = app.head_stereo_compute(data)
            elif path == '/api/calibration/head-stereo/stop':
                app.head_stereo_progress().request_stop()               # 「结束并计算」: stop the capture, then solve
                result = app.head_stereo_progress().snapshot()
            elif path == '/api/calibration/head-stereo/save':
                result = app.head_stereo_save(data)
            elif path == '/api/calibration/head-stereo/set-current':
                result = app.head_stereo_set_current(data)
            elif path == '/api/phone-page/start':
                # read-only QR clock / board page on the LAN address (ego_capture.phone_page); safe at any time,
                # recording or not: it only starts a listener and never touches the capture.
                from ego_capture import phone_page
                result = phone_page.start(app)
            elif path == '/api/recording-world/exo-profile':
                from ego_capture import exo_station
                result = exo_station.bind_live_profile(app, data.get('role'), data.get('profile_id'))
            elif path == '/api/calibration/recorded-device':
                result = app.recorded_device_report(data)
            elif path == '/api/live/source':
                if not app.connect_devices:
                    raise ValueError('当前为离线整理模式')
                role, source = data.get('role'), data.get('source', '')
                if not isinstance(source, str):
                    raise ValueError('请选择设备列表中的来源')
                primary = app.config.get('primary_stereo_uvc')
                if primary and (role == 'camera' or source == primary['id']):
                    raise ValueError('该工作站已将 USB 双目相机绑定到主双目输入')
                with dev.lock:
                    if dev.session:
                        raise ValueError('录制中不能切换来源')
                    if role in dev.serial_generation:
                        dev.bind_serial(role, source)
                    else:
                        dev.exo.bind(role, source)
                        with app.lock:
                            saved = read_json(app.config_path)
                            assignments = dict(saved.get('exo_sources') or {})
                            if source:
                                assignments[role] = source
                            else:
                                assignments.pop(role, None)
                            saved['exo_sources'] = assignments
                            dump_json(app.config_path, saved)
                            app.config['exo_sources'] = assignments
                result = app.live_sources(refresh_video=False)
            elif path == '/api/live/vision':
                if data.get('sides') != []:
                    raise ValueError('采集工作台已关闭视觉手部识别')
                result = {'sides': []}
            elif path == '/api/recording-world/config':
                world = app.recording_world()
                world.configure(data.get('settings'), reset=data.get('reset') is True)
                result = world.snapshot('raw')
            elif path in ('/api/record/quick', '/api/record/start', '/api/record/start-unlimited'):
                if path == '/api/record/quick' and not app.connect_devices:
                    raise ValueError('当前为离线整理模式')
                result = {'session_id': app.start_world_recording(path, data)}
            elif path in ('/api/record/mark', '/api/record/pause', '/api/record/resume'):
                from ego_capture.record_controls import change
                result = change(dev, data, path.rsplit('/', 1)[1])
            elif path == '/api/record/task-boundary':
                result = dev.mark_task_boundary(data.get('session_id'), data.get('action'))
            elif path == '/api/contact-calibration/review':
                from ego_capture.contact_calibration import save_check
                folder = app.closed_session_path(data.get('session_id'))
                with app.lock:
                    result = save_check(folder, data.get('part'), data.get('action'), data)
            elif path == '/api/contact-calibration/posthoc-window':
                # 事后校准: decode the ego frames around one chosen contact moment of a recording without calibration.
                from ego_capture.contact_calibration import prepare_posthoc
                folder = app.closed_session_path(data.get('session_id'))
                result = prepare_posthoc(folder, data.get('part'), data.get('center_s'))
            elif path.startswith('/api/guided/'):
                from ego_capture import guided_capture
                actions = {'/api/guided/begin': guided_capture.begin,
                           '/api/guided/end': guided_capture.end,
                           '/api/guided/select': guided_capture.change_deleted,
                           '/api/guided/annotate': guided_capture.annotate,
                           '/api/guided/finish': guided_capture.finish}
                if path not in actions:
                    raise ValueError('Unknown guided capture action')
                result = actions[path](app, data)
            elif path == '/api/record/stop':
                with dev.lock:
                    session = dev.session
                    if data.get('session_id') and (not session or session.id != data['session_id']):
                        raise ValueError('当前录制已变更，请刷新后重试。')
                    result = {'session_id': dev.stop_recording(),
                              'exo': session.metadata.get('exo_live', {}) if session else {}}
            elif path == '/api/touch/baseline':
                dev.calibrate_touch(hand=data.get('hand', 'left'))
            elif path == '/api/calibration/eye-assignment':
                # The protocol names cam0/cam1, never "left/right eye": the binding comes
                # from the operator covering one lens. Only streams the device actually
                # reported may be assigned, and an unassigned stream stays `unknown`.
                from ego_capture import camera_calibration
                with dev.lock, app.lock:
                    known = set(camera_calibration.stream_reports(dev.calibration))
                    serial = dev.identity.get('serial')
                    if not known or not serial:
                        raise ValueError('等待相机上报序列号和内参，再保存左右目对应')
                    submitted = data.get('streams')
                    if not isinstance(submitted, dict) or not submitted or not set(submitted) <= known:
                        raise ValueError('提交的相机流与设备自报的流不一致')
                    if any(eye not in camera_calibration.PHYSICAL_EYES for eye in submitted.values()):
                        raise ValueError('请选择物理左目、物理右目或未确认')
                    roles = [eye for eye in submitted.values() if eye != 'unknown']
                    if len(set(roles)) != len(roles):
                        raise ValueError('两路视频不能设置为同一个物理眼')
                    result = dict(method='operator_observed_cover_one_lens', serial=serial,
                                  streams={topic: submitted.get(topic, 'unknown') for topic in sorted(known)},
                                  recorded_at_unix=time.time())
                    saved = read_json(app.config_path)
                    assignments = dict(saved.get('camera_eye_assignments') or {}, **{serial: result})
                    saved['camera_eye_assignments'] = assignments
                    dump_json(app.config_path, saved)
                    app.config['camera_eye_assignments'] = assignments
                    dev.config['camera_eye_assignments'] = assignments
            elif path == '/api/intake/files':
                folder = app.closed_session_path(data.get('session_id', ''))
                field = data.get('field')
                if field not in station_paths.MULTI:
                    raise ValueError('请选择 EXO 视频或内参档案')
                chosen = station_paths.choose(field, app.config_base, data.get('current', ''))
                result = app.add_intake_files(folder, field, chosen) if chosen else app.intake_status(folder)
            elif path in ('/api/intake/world-frame','/api/intake/world-reference'):
                # Align the selected registered segments (default: all of them) and write their
                # 01 deliveries. The whole recording is never aligned.
                from workflow_alignment import align_segments, refresh_working_reference
                from workflow_capture_inputs import publish_json
                folder=app.closed_session_path(data.get('session_id',''))
                mode=data.get('mode')
                square=float(data.get('square_mm',25))
                keys=data.get('segments')
                if mode not in ('board','stereo','auto') or not 15<=square<=40:
                    raise ValueError('请核对世界系方案和标定板格长')
                if keys is not None and (not isinstance(keys,list) or not keys or not all(isinstance(k,str) for k in keys)):
                    raise ValueError('请至少选择一个片段')
                def align(progress):
                    settings_path=folder/'derived/world-settings.json'
                    settings=read_json(settings_path) if settings_path.is_file() else {}
                    if path == '/api/intake/world-reference':
                        result = refresh_working_reference(folder.name,segments=app.segments(),mode=mode)
                        publish_json(settings_path,dict(settings,mode=mode,squareMm=square))
                        return result
                    publish_json(settings_path,dict(settings,mode=mode,squareMm=square))
                    return align_segments(folder.name,keys,segments=app.segments(),progress=progress)
                result=app.run_job('整理世界坐标',align,session_id=folder.name)
            elif path == '/api/intake':
                folder = app.closed_session_path(data.get('session_id', ''))
                result = app.save_intake_choices(folder, data.get('cameras'), data.get('square_mm', 25))
            elif path in ('/api/intake-exo/import', '/api/intake-exo/profile',
                          '/api/intake-exo/remove', '/api/intake-exo/retry'):
                folder = app.closed_session_path(data.get('session_id', ''))
                action = path.rsplit('/', 1)[-1]
                if action == 'import':
                    chosen = station_paths.choose('exo_video_files', app.config_base, str(app.exo_root))
                    result = (app.update_intake_exo(folder, action, data, chosen)
                              if chosen else app.intake_exo_state(folder))
                else:
                    result = app.update_intake_exo(folder, action, data)
            elif path == '/api/intake/preview':
                folder = app.closed_session_path(data.get('session_id', ''))
                result = app.run_job('准备视触复核', lambda progress: app.prepare_intake_preview(folder, progress),
                                     session_id=folder.name)
            elif path == '/api/exo/process':
                from ego_capture.exo_calibration import process_exo
                folder = app.closed_session_path(data.get('session_id', ''))
                if not (folder / 'derived/quality.json').is_file():
                    raise ValueError('请先整理头戴双目和手套录制')
                def align_exo(progress):
                    report = process_exo(folder, data.get('cameras'), app.exo_root, app.exo_profiles,
                                         app.config['minimum_free_bytes'], progress,
                                         measured_square_mm=data.get('square_mm', 25),
                                         video_catalog=app.exo_videos(folder.name),
                                         profile_catalog=app.exo_intrinsics(folder.name))
                    app.prepare_spatial(folder, progress, reprocess=True)
                    return report
                result = app.run_job('EXO 标定与对齐', align_exo, session_id=folder.name)
            elif path == '/api/calibration/qr-sync':
                from ego_capture.qr_sync import analyze
                folder = app.closed_session_path(data.get('session_id', ''))
                files = data.get('videos', [])
                catalog = app.exo_videos(folder.name)
                if not isinstance(files, list) or any(type(name) is not str or name not in catalog for name in files):
                    raise ValueError('请选择导入目录里原始 Exo 视频')
                if len(files) != len(set(files)):
                    raise ValueError('外视角视频不可重复选择')
                videos = [catalog[name] for name in files]
                result = app.run_job(QR_JOB, lambda progress: analyze(folder, videos, progress),
                                     session_id=folder.name)
            elif path == '/api/calibration/sync-analysis':
                # Offline over a finished recording: no device is touched. The estimator
                # publishes an offset only when a shared stimulus is actually localisable;
                # otherwise it returns `inconclusive` with the measured peak ratio.
                from transparent_capture.time_sync import analyze_session
                session_id = str(data.get('session_id') or '')
                if not re.fullmatch(r'[A-Za-z0-9_.-]{1,100}', session_id):
                    raise ValueError('Invalid session identifier')
                session_dir = app.root / 'sessions' / session_id
                if not session_dir.is_dir():
                    raise ValueError('会话不存在')
                report = analyze_session(session_dir)
                out = app.root / 'reports' / ('%s-time-sync.report.json' % session_id)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                               encoding='utf-8')
                result = {'session_id': session_id, 'report_path': str(out),
                          'estimate': report['estimate']}
            elif path == '/api/probe/baseline':
                result = dev.probe_capture_baseline(min(max(int(data.get('seconds', 3)), 1), 15))
            elif path == '/api/probe/trial':
                result = dev.probe_capture_trial(str(data.get('position', '')), data.get('trial_type', 'press'),
                                                 min(max(int(data.get('seconds', 4)), 1), 15))
            elif path == '/api/probe/sequence/start':
                result = dev.probe_sequence_start(data.get('seconds'), data.get('gap'))
            elif path == '/api/probe/sequence/stop':
                result = dev.probe_sequence_stop()
            elif path == '/api/motion/calibration/start':
                result = dev.motion_calibration_start(data.get('seconds'), data.get('gap'))
            elif path == '/api/motion/calibration/stop':
                result = dev.motion_calibration_stop()
            elif path == '/api/probe/mapping':
                result = dev.probe_set_mapping(data.get('labels', []), str(data.get('note', ''))[:200])
                result = {'ok': True}
            elif path == '/api/marker':
                if not dev.session:
                    raise ValueError('请先开始录制')
                if data.get('kind') not in ('operator_contact', 'operator_release', 'operator_note'):
                    raise ValueError('Invalid marker')
                dev.session.event(data['kind'], note=str(data.get('note', ''))[:1000],
                                  source='operator_button_not_precise_ground_truth')
                result = {'ok': True}
            elif path == '/api/calibration/touch-layout/save':
                from ego_capture import touch_layout
                known = app.touch_layout_recordings()
                try:
                    saved = touch_layout.save_profile(data, known)
                except FileExistsError:
                    return self.send(409, {'error': '这个设定档案已有更新的版本，请重新读取后再保存'})
                result = dict(saved=saved, **touch_layout.profiles(known))
            elif path == '/api/calibration/touch-layout/settings':
                # 标定档设置: main hand and what the other hand uses (mirror | none) -> a new version.
                from ego_capture import touch_layout
                known = app.touch_layout_recordings()
                try:
                    saved = touch_layout.save_settings(data)
                except FileExistsError:
                    return self.send(409, {'error': '这个设定档案已有更新的版本，请重新读取后再保存'})
                result = dict(saved=saved, **touch_layout.profiles(known))
            elif path == '/api/calibration/touch-layout/weights-preview':
                # Read-only preview of W for the card's unsaved layout; nothing is stored.
                from ego_capture import touch_layout
                result = touch_layout.weights_preview(data)
            elif path == '/api/calibration/touch-layout/bind':
                from ego_capture import touch_layout
                known = app.touch_layout_recordings()
                # 高级: map_id = pin the recording to that version of the station 档案; null = follow the latest version.
                touch_layout.bind_profile(data.get('recording_id'), data.get('map_id'), known)
                result = touch_layout.profiles(known)
            elif path == '/api/calibration/wrist-profiles/import':
                from ego_capture import wrist_profiles as archive
                row = archive.import_profile(data.get('profile'), app.root)
                result = dict(app.wrist_archive(), imported=dict(row, path=str(row['path'])))
            elif path == '/api/calibration/wrist-profiles/bind':
                from ego_capture import wrist_profiles as archive
                archive.bind(data.get('recording_id'), data.get('profile_id'),
                             reason=str(data.get('reason') or '标定页指定'), root=app.root)
                result = app.wrist_archive()
            elif path == '/api/world/action':
                result = app.world_space().action(data.get('action'), data)
            elif path == '/api/world/config':
                from ego_capture import exo_station
                square = exo_station.validate_square(data.get('table_square_mm', exo_station.square_mm(app)))
                result = app.set_table_square(square, fixed_settings=data)
            elif path == '/api/handpose/marker-layout':
                module = app.marker_layout_module()
                stored = module.save_layout(app.root, data.get('layout') or {})
                result = dict(stored)
                result['summary'] = module.layout_summary(stored)
            elif path == '/api/handpose/wrist-assist':
                from ego_capture.wrist_calibration import handle
                result = handle(app, data)
            elif path == '/api/handpose/marker-calibrate':
                result = app.marker_registration(data)
            elif path == '/api/events/ensure':
                p = app.closed_session_path(data['session_id'])
                if not (p / 'derived/quality.json').is_file():
                    raise ValueError('请先整理所选录制（QC）')
                result = app.tactile_events(data.get('hand', 'left')).ensure(p.name)
            elif path == '/api/events/review':
                result = app.tactile_events(data.get('hand', 'left')).review(data)
            elif path == '/api/manual-events':
                from ego_capture.manual_events import change_event
                folder = app.closed_session_path(data['session_id'])
                result = change_event(folder, data['scope'], data['action'], data['event'], registry=app.segments())
            elif path in ('/api/imports/paired/inspect', '/api/imports/paired'):
                from ego_capture import folder_import
                plan = folder_import.inspect(data.get('path'))
                if path.endswith('/inspect'):
                    result = plan
                else:
                    def ingest(progress):
                        out = folder_import.import_pair(plan['source'], app.root, app.config['minimum_free_bytes'],
                                                       progress, expected=data.get('expected'))
                        out['qcMessage'] = folder_import.qc_requirement(app.closed_session_path(out['session_id']))
                        return out
                    result = app.run_job('导入浏览器手套和 Seeker', ingest, session_id=plan['session_id'])
            elif path == '/api/imports':
                result = app.import_recording(data['session_id'])
            elif path == '/api/policy-labels/review':
                from ego_capture.policy_labels import review_policy_label
                result = review_policy_label(data['segment'], data['traceSha256'], data['index'], data['choice'])
            elif path == '/api/review-setup':
                result = app.review_setup(data['session_id'], data['source_id'])
            elif path == '/api/process':
                result = app.start_quality_control(data['session_id'])
            elif path == '/api/calibration/timing/start':
                result = app.timing_calibration.start()
            elif path == '/api/calibration/timing/stop':
                result = app.timing_calibration.stop()
            elif path == '/api/calibration/timing/recompute':
                result = app.timing_calibration.recompute(data.get('recording_id'))
            elif path == '/api/calibration/timing/save':
                result = app.timing_calibration.save(data)
            elif path == '/api/calibration/timing/current':
                result = app.timing_calibration.set_current(data.get('version'))
            elif path == '/api/calibration/visuotactile-clock/compute':
                result = app.visuotactile_clock_compute(data.get('recording_id'))
            elif path == '/api/calibration/visuotactile-clock/save':
                result = app.visuotactile_clock_save(data.get('token'))
            elif path == '/api/calibration/visuotactile-clock/set-current':
                result = app.visuotactile_clock_set_current(data)
            elif path == '/api/calibration/visuotactile-clock/manual':
                result = app.visuotactile_clock_manual(data)
            elif path == '/api/calibration/sdk-hand-delay/measure':
                result = app.sdk_delay_measure(data.get('recording_id'))
            elif path == '/api/calibration/sdk-hand-delay/save':
                result = app.sdk_delay_save(data.get('token'))
            elif path == '/api/calibration/sdk-hand-delay/manual':
                result = app.sdk_delay_manual(data)
            elif path == '/api/calibration/sdk-hand-delay/set-current':
                result = app.sdk_delay_set_current(data)
            elif path == '/api/calibration/sdk-hand-delay/confirm':
                result = app.sdk_delay_confirm(data)
            elif path == '/api/session/parameters':
                result = app.apply_parameters(data.get('session_id'), data.get('changes'))
            elif path == '/api/session/board-height':
                result = app.set_board_height(data.get('session_id'), data.get('board_above_table_mm'))
            elif path == '/api/process/cancel':
                result = app.cancel_quality_control(data['session_id'])
            elif path == '/api/workflow-segments/timeline':
                from ego_capture.segment_edits import publish_timeline

                session = app.closed_session_path(data['session_id'])
                if data.get('clips'):
                    from ego_capture.folder_import import require_publishable
                    require_publishable(session)
                return self.send(202, publish_timeline(app.segments(), session, data.get('replace', []),
                                                       data.get('clips', []), app.segment_publications,
                                                       nonoverlapping=data.get('nonoverlapping') is True))
            elif path == '/api/workflow-segments/change':
                from ego_capture.segment_edits import change_segment

                p = app.closed_session_path(data['session_id'])
                result = change_segment(app.segments(), p, data.get('identity'), data.get('action'),
                                        start=data.get('start_s'), end=data.get('end_s'),
                                        preview_root=app.root if app.standalone else ROOT)
                if data.get('action') == 'edit' and not app.standalone and not result.get('unchanged'):
                    from workflow_segments import node015_resolve

                    node015_resolve(result['clip'])
            elif path == '/api/workflow-segments/retry':
                p = app.closed_session_path(data['session_id'])
                item = app.segments().resolve(data['identity'])
                if item.legacy or item.session != p:
                    raise ValueError('请选择本次录制的已登记片段')
                return self.send(202, app.segment_publications.retry(item))
            elif path == '/api/workflow-segments':
                from workflow_segments import register

                p = app.closed_session_path(data['session_id'])
                from ego_capture.folder_import import require_publishable
                require_publishable(p)
                registry = app.segments()
                result = register(p.name, data['name'], data['start_s'], data['end_s'], data.get('category', 'normal'),
                                  label=data.get('label'), source=data.get('source'), segments=registry,
                                  defer=app.segment_publications.reserve)
                app.segment_publications.enqueue(registry.resolve(result), result['publication'])
                from ego_capture.manual_events import copy_custom_events
                try:
                    copied = copy_custom_events(p, result['segmentId'], data['start_s'], data['end_s'])
                except (OSError, ValueError, KeyError, TypeError):
                    result['manualEventsWarning'] = '片段已登记，手动标注还保存在原自选区间。'
                else:
                    if copied:
                        result['manualEventsCopied'] = copied
                return self.send(202, result)
            elif path == '/api/annotations':
                p = session_path(app.root, data['session_id'])
                meta = read_json(p / 'metadata.json')
                annotation = data['annotations']
                validate_annotations(annotation, meta['duration_s'])
                dump_json(p / 'annotations.json', annotation)
                result = {'ok': True}
            elif path == '/api/dataset':
                task = data.get('task', 'future_contact')
                if task not in ('future_contact', 'approach_distance'):
                    raise ValueError('Invalid task')
                result = app.run_job('构建训练清单',
                                     lambda progress: build_dataset(app.root, app.config, task))
            elif path == '/api/dataset/delete':
                result = delete_dataset(app.root, data['dataset_id'])
            elif path == '/api/session/import-delete':
                result = app.import_delete(data['session_id'], data.get('signature'))
            elif path == '/api/session/delete':
                result = app.delete_session(data['session_id'], data.get('signature'))
            elif path == '/api/replay':
                result = app.replay(data.get('session_id'))
            elif path == '/api/live':
                dev.replay_stop.set()
                if dev.replay_thread:
                    dev.replay_thread.join(timeout=2)
                dev.state['mode'] = 'live'
                dev.state['notice'] = '实时模式：连接设备后会自动显示'
                result = {'ok': True}
            elif path == '/api/depth/load':
                result = app.depth_runner().load(str(data.get('model_id', '')))
            elif path == '/api/depth/infer':
                dm = app.depth_module()
                rgb = dm.decode_image_b64(data['image_b64'])
                max_fps = float(data.get('max_fps', 10.0))
                if not 0.1 <= max_fps <= 120.0:
                    raise ValueError('max_fps must be between 0.1 and 120')
                result = app.depth_runner().infer_sync(
                    rgb, post_process=bool(data.get('post_process', True)), max_fps=max_fps)
            elif path == '/api/depth/roi':
                rect = data.get('rect')
                if not (isinstance(rect, list) and len(rect) == 4):
                    raise ValueError('rect must be [x0, y0, x1, y1] normalized to [0,1]')
                rect = [float(v) for v in rect]
                if not all(0.0 <= v <= 1.0 for v in rect):
                    raise ValueError('rect coordinates must be within [0,1]')
                result = app.depth_runner().roi(rect)
            elif path == '/api/depth/track/start':
                rect = data.get('roi_rect')
                if rect is not None:
                    if not (isinstance(rect, list) and len(rect) == 4):
                        raise ValueError('roi_rect must be [x0, y0, x1, y1] normalized to [0,1]')
                    rect = [float(v) for v in rect]
                    if not all(0.0 <= v <= 1.0 for v in rect):
                        raise ValueError('roi_rect coordinates must be within [0,1]')
                result = app.depth_tracker().start(
                    interval_ms=data.get('interval_ms', 500), roi_rect=rect)
            elif path == '/api/depth/track/stop':
                result = app.depth_tracker().stop()
            elif path == '/api/depth/track/pause':
                result = app.depth_tracker().pause()
            elif path == '/api/depth/track/resume':
                result = app.depth_tracker().resume()
            elif path == '/api/depth/track/roi':
                rect = data.get('roi_rect')
                if rect is not None:
                    if not (isinstance(rect, list) and len(rect) == 4):
                        raise ValueError('roi_rect must be [x0, y0, x1, y1] normalized to [0,1]')
                    rect = [float(v) for v in rect]
                    if not all(0.0 <= v <= 1.0 for v in rect):
                        raise ValueError('roi_rect coordinates must be within [0,1]')
                result = app.depth_tracker().set_roi(rect)
            elif path == '/api/train':
                # Honest refusal: formal local training is deferred to the NTU
                # cluster (P1-FULL). Report existing log facts, never relaunch.
                result = app.depth_module().train_status()
            elif path == '/api/qnbot/calibration/open':
                result = app.open_qnbot_calibration()
            elif path == '/api/qnbot/calibration/start':
                result = app.devices.start_qnbot_calibration(hand=data.get('hand', 'left'))
            elif path == '/api/qnbot/calibration/capture':
                result = app.devices.capture_qnbot_calibration(data.get('request_id'), hand=data.get('hand', 'left'))
            elif path == '/api/qnbot/calibration/cancel':
                result = app.devices.cancel_qnbot_calibration(hand=data.get('hand', 'left'))
            elif path == '/api/qnbot/calibration/reuse':
                result = app.devices.reuse_qnbot_calibration(hand=data.get('hand', 'left'))
            else:
                return self.send(404, {'error': 'Not found'})
            self.send(200, result)
        except Exception as exc:
            self.send(400, {'error': str(exc)})
