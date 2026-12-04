"""Native QN SDK 2 bridge for validated MatrixHand EMF input (no serial owner).

JSON lines on stdin/stdout; SDK/native logging is redirected to stderr in main.
The SDK owns calibration and wrist-local FK. No uncalibrated skeleton is emitted.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import sys
import threading
import time

FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')
BUILD = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:10]


def external_frame(message):
    """Convert the station's metres/WXYZ contract to SDK milliseconds/XYZW."""
    from qnbot_sdk.glove import ExternalGloveFrame, GloveNodePose
    timestamp = float(message['timestamp_sec'])
    if not math.isfinite(timestamp):
        raise ValueError('non-finite input timestamp')
    nodes = {}
    for name in FINGERS:
        raw = message['fingers'][name]
        p, q = raw['position'], raw['quaternion_wxyz']
        if len(p) != 3 or len(q) != 4 or not all(math.isfinite(float(x)) for x in (*p, *q)):
            raise ValueError(f'invalid pose for {name}')
        norm = math.sqrt(sum(float(x) ** 2 for x in q))
        if norm < 1e-8:
            raise ValueError(f'zero quaternion for {name}')
        w, x, y, z = (float(x) / norm for x in q)
        nodes[name] = GloveNodePose(position=tuple(map(float, p)), quaternion_xyzw=(x, y, z, w))
    return ExternalGloveFrame(**nodes, timestamp_ms=timestamp * 1000.0)


def skeleton_payload(pose):
    from visuotactile.skeleton_stream import validate_nodes
    value = asdict(pose)
    value['hand_side'] = pose.hand_side.value
    value['timestamp_sec'] = value.pop('timestamp_ms') / 1000.0
    # SDK tuples become JSON arrays. Validate before publishing/recording.
    value = json.loads(json.dumps(value, allow_nan=False))
    if value['coordinate_frame'] != 'wrist_local':
        raise ValueError('SDK returned a different skeleton coordinate frame')
    sanity = validate_nodes(value['names'], value['positions_local'], value['orientations_local_xyzw'])
    if sanity['max_quaternion_norm_error'] > 1e-3:
        raise ValueError('SDK returned non-unit skeleton quaternions')
    return value


class NativeBridge:
    def __init__(self, root, identity, emit):
        self.root, self.identity, self.emit = Path(root), identity, emit
        self.sdk = self.device = self.capture = self.calibration = None
        self.side = None
        self.run_mode = None
        self.publish = False
        self.accepted = self.rejected = 0
        self.last_input = 0.0
        self.last_timestamp = -math.inf
        self.last_progress = None
        self.stage_since = time.monotonic()
        self.operator = 'ego-matrixhand'

    def state(self, phase, **fields):
        message = dict(kind='calibration_state', phase=phase, build=BUILD, **fields)
        if message != self.last_progress:
            self.emit(message)
            self.last_progress = message

    def initialize(self, side, mode=None):
        from qnbot_sdk import Sdk, Side, AlgorithmsConfig, CaptureConfig, CaptureInteractionMode
        from qnbot_sdk.glove import GloveConfig, ExternalConnection
        self.close()
        self.side = side
        self.last_timestamp = -math.inf
        self.sdk = Sdk(devices=(GloveConfig(
            side=Side(side), connection=ExternalConnection(), name=f'matrixhand-{self.identity}'),),
            algorithms=AlgorithmsConfig(capture=CaptureConfig(
                interaction=CaptureInteractionMode.EXTERNAL, operator_id=self.operator)))
        self.device = self.sdk.glove().device()
        skeleton = self.device.skeleton()
        skeleton.pose().subscribe(self.on_pose)
        skeleton.joint_angles().subscribe(self.on_joints)
        # MANUAL exposes capture/calibration control but does not start an
        # already-saved retargeting route. AUTO applies a compatible record.
        ready = self.device.calibration_status('skeleton').state.value == 'ready'
        self.run_mode = mode or ('auto' if ready else 'manual')
        self.device.start(self.run_mode)
        self.sdk.run_background()
        from importlib.metadata import version
        self.emit(dict(kind='ready', skeleton_api=True, build=BUILD,
                       sdk_version=version('qnbot-sdk-glove'), backend='qnbot_sdk_2_native'))
        self.reuse()

    def on_pose(self, sample):
        if self.publish and time.monotonic() - self.last_input < 1:
            self.emit(dict(kind='skeleton_pose', value=skeleton_payload(sample.value)))

    def on_joints(self, sample):
        if self.publish and time.monotonic() - self.last_input < 1:
            self.emit(dict(kind='joint_command', value=asdict(sample.value)))

    def feed(self, message):
        side = message.get('hand_side')
        if side not in ('left', 'right'):
            raise ValueError('MatrixHand input must identify left or right')
        frame = external_frame(message)
        if self.side != side or self.sdk is None:
            self.initialize(side)
        if frame.timestamp_ms <= self.last_timestamp:
            raise ValueError('input timestamp must strictly increase')
        self.device.push_frame(frame)
        self.last_timestamp = frame.timestamp_ms
        self.last_input = time.monotonic()
        self.accepted += 1
        if self.accepted == 1 or self.accepted % 120 == 0:
            self.emit(dict(kind='input_status', accepted=self.accepted, rejected=self.rejected,
                           hand_side=side, timestamp_sec=message['timestamp_sec'], run_mode=self.run_mode))

    def reuse(self):
        ready = self.device.calibration_status('skeleton').state.value == 'ready'
        self.publish = ready
        self.state('reused' if ready else 'absent', message=(
            '使用已存的同手套、同手侧标定；重新佩戴后请重新标定。' if ready else
            'QnBot SDK 已连接，等待佩戴者完成手套标定（按页面提示逐姿势采集）。'))

    def command(self, message):
        if self.device is None:
            raise ValueError('等待新手套的五指有效 EMF 数据')
        kind = message['kind']
        if kind == 'calibration_start':
            if self.capture or self.calibration:
                raise ValueError('标定已在进行中')
            if self.run_mode != 'manual':
                self.initialize(self.side, mode='manual')
            self.publish = False
            self.state('starting')
            self.capture = self.device.start_capture((), self.operator, force=True)
            self.stage_since = time.monotonic()
        elif kind == 'calibration_capture':
            if not self.capture:
                raise ValueError('当前没有待采集姿势')
            snapshot = self.capture.snapshot()
            request = message.get('request_id')
            if not request or request != snapshot.request_id:
                raise ValueError('姿势提示已更新，请按当前页面重新确认')
            self.capture.confirm(request)
            self.stage_since = time.monotonic()
        elif kind == 'calibration_cancel':
            if self.calibration:
                self.calibration.cancel()
            if self.capture:
                self.capture.cancel()
            self.release_workflow()
            self.publish = False
            self.state('cancelled', message='标定已取消；未生成本次标定结果。')
        elif kind == 'calibration_reuse':
            if self.capture or self.calibration:
                raise ValueError('先完成或取消当前标定')
            if self.run_mode != 'auto' and self.device.calibration_status('skeleton').state.value == 'ready':
                self.initialize(self.side, mode='auto')
            else:
                self.reuse()
        else:
            raise ValueError(f'unknown command: {kind}')

    def poll(self):
        if self.calibration:
            snapshot = self.calibration.snapshot()
            phase = snapshot.state.value
            if phase == 'completed':
                results = self.calibration.result()
                if not results or self.device.calibration_status('skeleton').state.value != 'ready':
                    raise ValueError('SDK 标定结束但未返回有效结果')
                self.publish = True
                self.state('complete', record_id=results[0].record_id)
                self.release_workflow()
            elif phase in ('failed', 'cancelled'):
                failure = next((j.failure.message for j in snapshot.jobs if j.failure), phase)
                raise ValueError(failure)
            elif time.monotonic() - self.stage_since > 120:
                raise TimeoutError('骨架标定计算超时')
        elif self.capture:
            snapshot = self.capture.snapshot()
            phase = snapshot.state.value
            if phase == 'completed':
                self.state('finalizing', message='姿势采集完成，正在计算手套骨架标定…')
                self.calibration = self.device.start_calibration(self.capture, ('skeleton',))
                self.stage_since = time.monotonic()
            elif phase in ('failed', 'cancelled'):
                raise ValueError(snapshot.failure.message if snapshot.failure else phase)
            else:
                stage = next((s for s in snapshot.stage_progress if s.stage_id == snapshot.current_stage), None)
                if stage:
                    collecting = stage.state.value == 'collecting'
                    self.state('capturing' if collecting else 'awaiting_capture',
                               stage=stage.stage_id, prompt=stage.prompt,
                               request_id=snapshot.request_id,
                               captured=stage.collected_sample_count,
                               sample_count=stage.required_sample_count)
                    if collecting and time.monotonic() - self.stage_since > 15:
                        raise TimeoutError('未收到足够的新鲜五指帧，请检查手套后重新标定')

    def release_workflow(self):
        for name in ('calibration', 'capture'):
            session = getattr(self, name)
            if session:
                session.close()
                setattr(self, name, None)

    def close(self):
        self.publish = False
        self.release_workflow()
        if self.sdk:
            self.sdk.close()
        self.sdk = self.device = None


def configure_runtime(station_root):
    root = Path(station_root).resolve() / 'qnbot-native'
    root.mkdir(parents=True, exist_ok=True)
    os.environ['QNBOT_SDK_HOME'] = str(root)
    # The hand solver uses QNBOT_HOME separately from the SDK capture store.
    os.environ['QNBOT_HOME'] = str(root)
    if sys.platform == 'win32' and not os.environ.get('HOME'):
        os.environ['HOME'] = str(Path.home())
    os.environ['QNBOT_LANGUAGE'] = 'zh-CN'
    return root


def main():
    root = configure_runtime(sys.argv[1])
    # Reserve stdout for JSON, including when a native dependency prints to fd 1.
    output = os.fdopen(os.dup(1), 'w', buffering=1, encoding='utf-8')
    os.dup2(2, 1)
    lock = threading.Lock()

    def emit(value):
        with lock:
            output.write(json.dumps(value, ensure_ascii=True, allow_nan=False) + '\n')

    bridge = NativeBridge(root, sys.argv[2] if len(sys.argv) > 2 else 'external', emit)
    frames = deque(maxlen=1)
    commands = queue.Queue()
    wake = threading.Event()

    def read_input():
        try:
            for line in sys.stdin:
                message = json.loads(line)
                if message.get('kind') == 'frame':
                    frames.append(message)
                else:
                    commands.put(message)
                wake.set()
        finally:
            commands.put({'kind': 'stop'})
            wake.set()

    threading.Thread(target=read_input, daemon=True, name='matrixhand-input').start()
    bridge.state('absent', message='等待新手套有效数据，随后加载 QnBot 骨架 SDK…')
    try:
        while True:
            wake.wait(.05)
            wake.clear()
            while not commands.empty():
                message = commands.get_nowait()
                if message.get('kind') == 'stop':
                    return 0
                try:
                    bridge.command(message)
                except Exception as exc:
                    emit(dict(kind='command_error', message=str(exc)))
                    if bridge.capture is None and bridge.calibration is None:
                        bridge.state('error', message=str(exc))
            if frames:
                try:
                    bridge.feed(frames.pop())
                except Exception as exc:
                    bridge.rejected += 1
                    if bridge.rejected == 1 or bridge.rejected % 120 == 0:
                        emit(dict(kind='input_status', accepted=bridge.accepted,
                                  rejected=bridge.rejected, error=str(exc)))
            try:
                bridge.poll()
            except Exception as exc:
                bridge.publish = False
                bridge.release_workflow()
                bridge.state('error', message=str(exc))
    finally:
        bridge.close()


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    raise SystemExit(main())
