"""Boundary tests: no serial access and no synthetic calibration in the live store."""
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from ego_capture.matrixhand_retarget_bridge import NativeBridge, external_frame, skeleton_payload
from visuotactile.protocol import decode_emf
from visuotactile.skeleton_stream import NODE_NAMES, skeleton_record


def real_message():
    emf = decode_emf((ROOT / 'tests/fixtures/matrixhand_qn_fabric.bin').read_bytes()[:593])
    fingers = {}
    for name, finger in zip(('thumb', 'index', 'middle', 'ring', 'pinky'), emf['fingers']):
        p, q = finger['position_mm'], finger['quaternion']
        fingers[name] = dict(position=[p[a] / 1000 for a in 'xyz'],
                             quaternion_wxyz=[q[a] for a in 'wxyz'])
    return dict(kind='frame', hand_side='left', timestamp_sec=100.25, fingers=fingers)


def test_real_matrix_frame_units_and_quaternion():
    pytest.importorskip('qnbot_sdk.glove')
    message = real_message()
    result = external_frame(message)
    assert result.timestamp_ms == 100250
    assert result.thumb.position == tuple(message['fingers']['thumb']['position'])
    q = message['fingers']['thumb']['quaternion_wxyz']
    norm = math.sqrt(sum(x*x for x in q))
    assert result.thumb.quaternion_xyzw == pytest.approx([q[1]/norm, q[2]/norm, q[3]/norm, q[0]/norm])
    message['fingers']['thumb']['quaternion_wxyz'] = [0]*4
    with pytest.raises(ValueError, match='zero quaternion'):
        external_frame(message)


def test_sdk_output_timestamp_and_record_contract():
    from dataclasses import make_dataclass
    fields = dict(timestamp_ms=100250.0, hand_side=SimpleNamespace(value='left'),
                  coordinate_frame='wrist_local', names=NODE_NAMES,
                  positions_local=[(0., 0., 0.)]*25,
                  orientations_local_xyzw=[(0., 0., 0., 1.)]*25)
    pose = make_dataclass('Pose', fields.keys())(**fields)
    result = skeleton_payload(pose)
    assert result['timestamp_sec'] == 100.25
    record = skeleton_record(result)
    assert record['node_count'] == 25
    assert record['hand_side'] == 'left'


def test_stale_calibration_click_never_confirms_next_stage(tmp_path):
    bridge = NativeBridge(tmp_path, 'test', lambda _: None)
    bridge.device = object()
    confirmed = []
    bridge.capture = SimpleNamespace(snapshot=lambda: SimpleNamespace(request_id='new-stage'),
                                     confirm=confirmed.append)
    with pytest.raises(ValueError, match='提示已更新'):
        bridge.command(dict(kind='calibration_capture', request_id='old-stage'))
    assert confirmed == []
    bridge.command(dict(kind='calibration_capture', request_id='new-stage'))
    assert confirmed == ['new-stage']


def test_saved_calibration_starts_retargeting_auto_and_manual_capture_is_explicit(tmp_path, monkeypatch):
    sdk_module = pytest.importorskip('qnbot_sdk')
    started = []
    channel = SimpleNamespace(subscribe=lambda callback: None)
    skeleton = SimpleNamespace(pose=lambda: channel, joint_angles=lambda: channel)
    device = SimpleNamespace(skeleton=lambda: skeleton,
                             calibration_status=lambda name: SimpleNamespace(state=SimpleNamespace(value='ready')),
                             start=started.append, start_capture=lambda *a, **kw: SimpleNamespace(close=lambda: None))
    sdk = SimpleNamespace(glove=lambda: SimpleNamespace(device=lambda: device),
                          run_background=lambda: None, close=lambda: None)
    monkeypatch.setattr(sdk_module, 'Sdk', lambda **kwargs: sdk)
    bridge = NativeBridge(tmp_path, 'restart-test', lambda _: None)
    bridge.initialize('left')
    assert started == ['auto'] and bridge.publish
    bridge.command({'kind': 'calibration_start'})
    assert started == ['auto', 'manual'] and not bridge.publish
    bridge.close()


def test_native_sdk_accepts_real_frame_without_claiming_calibration(tmp_path, monkeypatch):
    pytest.importorskip('qnbot_sdk.glove')
    monkeypatch.setenv('QNBOT_SDK_HOME', str(tmp_path / 'sdk'))
    messages = []
    bridge = NativeBridge(tmp_path, 'fixture-test', messages.append)
    try:
        bridge.feed(real_message())
        assert bridge.accepted == 1
        assert bridge.publish is False
        assert any(m.get('phase') == 'absent' for m in messages)
        bridge.command({'kind': 'calibration_start'})
        bridge.poll()
        prompt = messages[-1]
        assert prompt['phase'] == 'awaiting_capture'
        assert prompt['stage'] == 'close'
        assert prompt['request_id']
        bridge.command({'kind': 'calibration_cancel'})
        assert messages[-1]['phase'] == 'cancelled'
        bridge.command({'kind': 'calibration_start'})
        bridge.poll()
        assert messages[-1]['phase'] == 'awaiting_capture'
        assert messages[-1]['request_id'] != prompt['request_id']
        assert not any(m['kind'] == 'skeleton_pose' for m in messages)
    finally:
        bridge.close()
