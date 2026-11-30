"""Local workbench controller for one click capture and one combined calibration."""
from pathlib import Path
from threading import Lock, RLock, Thread
import math
import os
import time
from uuid import uuid4

from ego_capture import timing_measurement as measure, timing_profiles as profiles

NAME = '手套时间标定'
MAX_TAPS = 15
PREVIEW_PERIOD_S = .55
QR_MAX_AGE_S = 2.


class Calibration:
    def __init__(self, app):
        self.app = app
        self.lock = RLock()
        self.active = None
        self.result = None
        self.phase = None
        self.other_since = None
        self.side = None
        self.error = None
        self.tap_feedback = None
        self.preview_lock = Lock()
        self.preview_after = 0.
        self.preview_frames = [None, None]
        self.preview_codes = [None, None]
        self.qr_detector = None
        self.qr_aruco = None

    def _publish_result(self, fit, auto=False):
        self.result = dict(fit, autoStopped=auto, token=uuid4().hex)

    def guidance(self, recording):
        """Only the current calibration exposes a capture phase to the tablet."""
        with self.lock:
            if recording is not None and (self.active is None or self.active.path != recording):
                return None
            return self.phase

    def state(self):
        root = self.app.root
        with self.lock:
            cur = profiles.latest(root)
            rows = [profiles.load(root, v) for v in reversed(profiles.versions(root))]
            return dict(active=self.active.id if self.active else None, phase=self.phase,
                        result=self.result, error=self.error, current=cur, profiles=rows,
                        tapFeedback=self.tap_feedback)

    def preview(self):
        """Inspect cached live frames without taking over the camera capture loop."""
        dev = self.app.devices
        now = time.monotonic()
        with dev.lock:
            live = dev.state['mode'] == 'live'
            frames = [entry if live and jpeg and entry and now - entry['arrived'] < 3 else None
                      for jpeg, entry in zip(dev.previews, dev.latest, strict=True)]
            if not self.app.connect_devices:
                blocker = '请切回实时采集'
            elif dev.session:
                blocker = '已有录制正在进行'
            else:
                blocker = dev.recording_blocker(exo_optional=True)
        with self.preview_lock:
            if now >= self.preview_after:
                self.preview_after = now + PREVIEW_PERIOD_S
                for camera, entry in enumerate(frames):
                    if entry is self.preview_frames[camera]:
                        continue
                    self.preview_frames[camera] = entry
                    self.preview_codes[camera] = self._read_preview_code(entry) if entry else None
            eyes = []
            for entry, code in zip(frames, self.preview_codes, strict=True):
                if entry is None:
                    label = 'waiting'
                elif code is None:
                    label = 'unread'
                else:
                    label = 'seen' if abs(now - code[1]) <= QR_MAX_AGE_S else 'stale'
                eyes.append(dict(available=entry is not None, qr=label))
        return dict(eyes=eyes, blocker=blocker)

    def _read_preview_code(self, entry):
        import cv2
        from ego_capture.qr_sync import read_code, read_code_full

        if self.qr_detector is None:
            self.qr_detector = cv2.QRCodeDetector()
            aruco = getattr(cv2, 'QRCodeDetectorAruco', None)
            self.qr_aruco = aruco() if aruco else None
        image = entry['rgb']
        return read_code(self.qr_detector, image) or read_code_full(self.qr_detector, image, self.qr_aruco)

    @staticmethod
    def _tap_quality(signal, event_field):
        if not signal['samples']:
            return 'no_data'
        row = signal['rows'][-1]
        if 'offsetMs' in row:
            return 'matched'
        return 'uncertain' if row.get(event_field) is not None else 'missing'

    def start(self):
        with self.lock:
            if self.active is not None:
                raise ValueError('点按标定正在采集')
            if not self.app.connect_devices:
                raise ValueError('请切回实时采集')
            rid = self.app.start_world_recording('/api/record/quick', dict(name=NAME, contact_calibration=False))
            dev = self.app.devices
            with dev.lock:
                session = dev.session
                if not session or session.id != rid:
                    raise ValueError('录制没有启动，请检查设备')
            self.active, self.result, self.error = session, None, None
            self.phase, self.other_since, self.side = 'index', None, None
            self.tap_feedback = None
            Thread(target=self._monitor, args=(session,), name='ego-timing-calibration', daemon=True).start()
        return self.state()

    @staticmethod
    def _limits(session):
        # Snapshot the flushed byte boundaries. Video and glove writers can keep running during decoding.
        with session.lock:
            if session.closed:
                return None
            limits = {}
            for kind in session.glove_streams:
                session.files[kind].flush()
                handle = session.files[kind + '_csv']
                handle.flush()
                limits[kind] = os.fstat(handle.fileno()).st_size
            handle = session.files['skeleton']
            handle.flush()
            limits['skeleton'] = os.fstat(handle.fileno()).st_size
            return limits

    def _stop_session(self, session, reason):
        dev = self.app.devices
        with dev.lock:
            if dev.session is session:
                dev.stop_recording(reason)

    @staticmethod
    def _checked_after_switch(fit, taps, since=None):
        pressure = fit['pressureToVideo']['rows']
        sdk = fit['sdkToPressure']['rows']
        return any(tap.get('phase') == 'other' and (since is None or tap['t'] >= since)
                   and 'offsetMs' in tactile and 'offsetMs' in shape
                   for tap, tactile, shape in zip(taps, pressure, sdk))

    def _advance(self, session, fit, taps):
        if self.phase == 'index' and fit['pressureToVideo']['ready']:
            self.phase = 'other'
            self.side = fit['side']
            self.other_since = (time.monotonic_ns() - session.start_mono_ns) / 1e9
        elif (self.phase == 'other' and fit['ready']
              and self._checked_after_switch(fit, taps, self.other_since)):
            self._stop_session(session, '手套时间标定完成')
            self.active, self.phase = None, 'review'
            self._publish_result(fit, auto=True)
            return
        if fit['evaluated'] >= MAX_TAPS:
            self._stop_session(session, '手套时间标定本轮证据不足')
            self.active, self.phase = None, 'retry'
            self._publish_result(dict(fit, ready=False), auto=True)

    def _monitor(self, session):
        previous = 0
        received = 0
        while True:
            time.sleep(.20)
            with self.lock:
                if self.active is not session:
                    return
                if session.closed:
                    self.active, self.phase = None, 'retry'
                    self.error = session.metadata.get('stop_reason') or '录制已结束'
                    return
                side = self.side
            try:
                taps = measure.clicks(session.path, session.start_mono_ns, target_only=True)[:MAX_TAPS]
                if len(taps) > received:
                    received = len(taps)
                    with self.lock:
                        if self.active is not session:
                            return
                        self.tap_feedback = {'state': 'checking'}
                cutoff = (time.monotonic_ns()-session.start_mono_ns) / 1e9 - measure.SETTLE_S
                matured = sum(row['t'] <= cutoff for row in taps)
                if matured <= previous:
                    continue
                limits = self._limits(session)
                if limits is None:
                    continue
                fit = measure.evaluate(session.path, limits=limits, events=taps, cutoff=cutoff, side=side)
                previous = matured
                with self.lock:
                    if self.active is not session:
                        return
                    if matured == received:
                        self.tap_feedback = dict(state='checked', phase=taps[matured - 1].get('phase'),
                                                 pressure=self._tap_quality(fit['pressureToVideo'], 'onsetT'),
                                                 shape=self._tap_quality(fit['sdkToPressure'], 'correlation'))
                    self._advance(session, fit, taps)
                    if self.active is None:
                        return
            except (OSError, ValueError, TypeError, KeyError) as error:
                with self.lock:
                    if self.active is session:
                        self._stop_session(session, '手套时间标定读取失败')
                        self.active, self.phase = None, 'retry'
                        self.error = str(error)
                return

    def stop(self):
        with self.lock:
            session = self.active
            if session is None:
                raise ValueError('当前没有点按采集')
            self._stop_session(session, '已取消手套时间标定')
            self.active, self.phase, self.tap_feedback = None, None, None
        return self.state()

    def recent(self):
        path = self.app.root / 'sessions'
        files = sorted(path.glob('*/tap-sync.jsonl'), key=lambda p: p.stat().st_mtime_ns, reverse=True)
        from visuotactile.pipeline import read_json
        return next((p.parent.name for p in files
                     if p.is_file() and (meta := read_json(p.parent/'metadata.json')).get('status') != 'recording'
                     and meta.get('name') in (NAME, '视触对时标定')), None)

    def recompute(self, recording_id):
        with self.lock:
            if self.active is not None:
                raise ValueError('请先结束本次采集')
            if not recording_id:
                recording_id = self.recent()
            if not recording_id:
                raise ValueError('还没有可复算的点按录制')
            session = self.app.closed_session_path(recording_id)
            self.error = None
            from visuotactile.pipeline import read_json

            meta = read_json(session / 'metadata.json')
            taps = measure.clicks(session, int(meta['start_mono_ns']))
            fit = measure.evaluate(session, events=taps)
            guided = any(tap.get('phase') in ('index', 'other') for tap in taps)
            if guided and not self._checked_after_switch(fit, taps):
                fit['ready'] = False
            self.phase = 'review' if fit['ready'] else 'retry'
            self._publish_result(fit)
        return self.state()

    def save(self, data):
        with self.lock:
            if self.active:
                raise ValueError('请先结束本次采集')
            fit = self.result
            measured = bool(fit and data.get('token') == fit['token'] and fit['ready'])
            current = profiles.latest(self.app.root)
            if not measured and (not current or data.get('baseSha256') != current['sha256']):
                raise ValueError('请重新读取当前档案后再保存')
            values = {}
            edited = False
            for field in profiles.SECTIONS:
                reference = fit[field] if measured else current[field]
                offset = data.get(field, reference['offsetMs'])
                if type(offset) not in (int, float) or not math.isfinite(offset):
                    raise ValueError('偏移值无效')
                manual = offset != reference['offsetMs']
                edited |= manual
                error = reference.get('uncertaintyMs')
                if manual:
                    # A review adjustment changes the residual of the same measurement.
                    error = round(math.hypot(error, offset - reference['offsetMs']), 2) if measured else None
                values[field] = dict(offsetMs=offset, uncertaintyMs=error,
                                     verified=not manual and (measured or bool(reference.get('verified'))))
            if measured:
                body = dict(values, origin='manual' if edited else 'measured',
                            measurement=dict(recordingId=fit['recordingId'], method=measure.METHOD, side=fit['side']),
                            taps=dict(total=fit['total'], evaluated=fit['evaluated'], pressure=fit['pressureToVideo']['accepted'],
                                      sdk=fit['sdkToPressure']['accepted']))
            else:
                if not edited:
                    raise ValueError('两项时间值均未调整')
                body = dict(values, origin='manual', taps=current['taps'], parentSha256=current['sha256'])
            profiles.save(self.app.root, body)
            self.result, self.phase = None, None
        return self.state()

    def set_current(self, version):
        profiles.set_current(self.app.root, version)
        return self.state()
