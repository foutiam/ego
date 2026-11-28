import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'code'), str(ROOT / 'scripts')]

from ego_capture import video_sources
from visuotactile.devices import Devices
from diagnose_station import sdk_report


class Camera:
    def __init__(self, uid, name='DECXIN Camera'):
        self.uid, self.name = uid, name

    def uniqueID(self):
        return self.uid

    def localizedName(self):
        return self.name


def test_exo_identity_survives_camera_reordering(monkeypatch):
    monkeypatch.setattr(video_sources.sys, 'platform', 'darwin')
    monkeypatch.setattr(video_sources, 'macos_devices', lambda: [Camera('built-in'), Camera('decxin')])
    monkeypatch.setattr(video_sources, 'restore_requested_rate', lambda *a: None)
    called = []
    monkeypatch.setattr(video_sources.av, 'open', lambda *a, **kw: called.append((a, kw)))
    video_sources.open_video_source({'id': 'avfoundation:decxin', 'backend': 'avfoundation'})
    assert called[0][0] == ('1:none',)
    assert called[0][1]['format'] == 'avfoundation'


def test_removed_exo_never_falls_back_to_builtin(monkeypatch):
    monkeypatch.setattr(video_sources.sys, 'platform', 'darwin')
    monkeypatch.setattr(video_sources, 'macos_devices', lambda: [Camera('built-in')])
    with pytest.raises(ValueError, match='断开'):
        video_sources.open_video_source({'id': 'avfoundation:missing', 'backend': 'avfoundation'})


def test_camera_permission_denied_is_actionable(monkeypatch):
    fake = SimpleNamespace(AVCaptureDevice=SimpleNamespace(authorizationStatusForMediaType_=lambda _: 2),
                           AVMediaTypeVideo='video')
    monkeypatch.setitem(sys.modules, 'AVFoundation', fake)
    with pytest.raises(ValueError, match='隐私与安全性'):
        video_sources.macos_devices()


def test_serial_identity_survives_port_renumbering(monkeypatch):
    from visuotactile import devices
    intended = SimpleNamespace(device='/dev/cu.usbmodemNEW', vid=0x2207, pid=25, serial_number='wanted')
    other = SimpleNamespace(device='/dev/cu.usbmodemOTHER', vid=0x2207, pid=25, serial_number='other')
    monkeypatch.setattr(devices.list_ports, 'comports', lambda: [other, intended])
    d = Devices.__new__(Devices)
    d.config = dict(camera_vid=0x2207, camera_pid=25, camera_usb_serial='wanted')
    d.serial_generation = dict(camera=0, glove=0, glove_right=0)
    assert d._find_port('camera') is intended


def test_linux_sdk_rejected_on_macos(tmp_path, monkeypatch):
    import diagnose_station
    (tmp_path / 'manifest.json').write_text(json.dumps(dict(platform='linux-x64', version='1.0.1')))
    monkeypatch.setattr(diagnose_station.sys, 'platform', 'darwin')
    monkeypatch.setattr(diagnose_station.platform, 'machine', lambda: 'arm64')
    assert sdk_report(tmp_path)['available'] is False


def test_matrixhand_selects_native_bridge(tmp_path, monkeypatch):
    import io
    import threading
    from visuotactile import devices
    calls = []
    def popen(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(stdout=io.StringIO(''), poll=lambda: 0)
    monkeypatch.setattr(devices.subprocess, 'Popen', popen)
    d = Devices.__new__(Devices)
    d.config = {'glove_protocol': 'matrixhand_v1'}
    d.state = {'glove': {}}
    d.root = tmp_path
    d.lock = threading.RLock()
    d._start_retarget_bridge()
    d.retarget_thread.join(timeout=2)
    assert calls[0][0] == sys.executable
    assert Path(calls[0][2]).name == 'matrixhand_retarget_bridge.py'


def test_exo_rate_uses_matching_format_and_range(monkeypatch):
    monkeypatch.setitem(sys.modules, 'CoreMedia', SimpleNamespace(CMVideoFormatDescriptionGetDimensions=lambda d: d))
    slow_range = SimpleNamespace(maxFrameRate=lambda: 1)
    fast_range = SimpleNamespace(maxFrameRate=lambda: 30.00003, minFrameDuration=lambda: '30fps-duration')
    size = SimpleNamespace(width=4000, height=1200)
    slow = SimpleNamespace(videoSupportedFrameRateRanges=lambda: [slow_range], formatDescription=lambda: size)
    fast = SimpleNamespace(videoSupportedFrameRateRanges=lambda: [fast_range], formatDescription=lambda: size)
    calls = []
    device = SimpleNamespace(activeFormat=lambda: slow, formats=lambda: [fast, slow],
                             lockForConfiguration_=lambda _: (True, None),
                             setActiveFormat_=lambda f: calls.append(f),
                             setActiveVideoMinFrameDuration_=lambda t: calls.append(t),
                             setActiveVideoMaxFrameDuration_=lambda t: calls.append(t),
                             unlockForConfiguration=lambda: calls.append('unlocked'))
    video_sources.restore_requested_rate(device, SimpleNamespace(streams=SimpleNamespace(video=[size])))
    assert calls == [fast, '30fps-duration', '30fps-duration', 'unlocked']


def test_temporary_no_frame_keeps_capture_open():
    import threading
    import av
    class Camera:
        calls = 0
        def decode(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise av.error.BlockingIOError(35, 'try again')
            yield 'frame'
    camera = Camera()
    frames = video_sources.decoded_frames(camera, threading.Event())
    assert next(frames) == 'frame' and camera.calls == 2
    frames.close()


def test_missing_saved_exo_remains_a_visible_blocker(monkeypatch):
    from ego_capture.live_exo import LiveExo
    exo = LiveExo()
    monkeypatch.setattr(exo, 'discover', lambda: [])
    exo.configure({'exo1': 'missing-device'})
    assert exo.state()['exo1']['ready'] is False
    assert exo.state()['exo1']['error']
    exo.bind('exo1', '')
    assert exo.state() == {}
