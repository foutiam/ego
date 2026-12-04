"""Capture a DECXIN side-by-side UVC camera as the station's primary stereo pair."""
import time
from fractions import Fraction

import av
import cv2
import numpy as np

from .exo_stereo_world import DEFAULT_LAYOUT
from .seeker_import import wire_packet
from .video_sources import decoded_frames
from visuotactile.protocol import VisioDecoder


def encoder(width, height, codec):
    enc = av.CodecContext.create(codec, 'w')
    enc.width, enc.height = width, height
    enc.time_base = Fraction(1, 30)
    enc.framerate = Fraction(30)
    enc.pix_fmt = 'yuv420p'
    enc.gop_size = 30
    enc.max_b_frames = 0
    enc.bit_rate = 8_000_000
    enc.options = (dict(preset='p1', tune='ull', zerolatency='1', delay='0') if codec == 'hevc_nvenc'
                   else {'preset': 'ultrafast', 'tune': 'zerolatency', 'x265-params': 'log-level=error:pools=2'})
    enc.open()
    return enc


def record_pair(dev, session, encoders, images, seq, host, mono):
    pair = []
    for eye, (enc, image) in enumerate(zip(encoders, images)):
        yuv = cv2.cvtColor(image, cv2.COLOR_RGB2YUV_I420)
        frame = av.VideoFrame.from_ndarray(yuv, format='yuv420p')
        frame.pts = seq
        packets = enc.encode(frame)
        if len(packets) != 1:
            raise RuntimeError('双目录制编码器未及时输出图像')
        packet = packets[0]
        wire = wire_packet(eye, seq, mono, f'cam{eye}'.encode(), bytes(packet))
        msg, = VisioDecoder().feed(wire, host, mono)
        pair.append((wire, msg, packet.is_keyframe))
    with dev.lock:
        if dev.session is not session:
            return
        for eye, (wire, msg, keyframe) in enumerate(pair):
            session.raw('camera', wire, host, mono)
            session.message(msg, dev.channels[10 + eye])
            if keyframe:
                dev.camera_keyframes[eye].append(dict(device_ns=mono, host_mono_ns=mono,
                    generation=dev.serial_generation['camera'], session_id=session.id))


def capture(dev, source):
    first = source.get('cam0_region', 'eye_a_roi')
    if first not in ('eye_a_roi', 'eye_b_roi'):
        raise ValueError('DECXIN cam0_region 必须对应一个有效的分目区域')
    second = 'eye_b_roi' if first == 'eye_a_roi' else 'eye_a_roi'
    regions = [DEFAULT_LAYOUT[key] for key in (first, second)]
    while not dev.stop.is_set():
        try:
            with av.open('video=' + source['id'], format='dshow', timeout=(4, 2),
                         options=dict(video_size='4000x1200', framerate='30', vcodec='mjpeg', rtbufsize='12M')) as camera:
                start = time.monotonic()
                owner, encoders = None, []
                for seq, frame in enumerate(decoded_frames(camera, dev.stop), 1):
                    host, mono = time.time_ns(), time.monotonic_ns()
                    if [frame.width, frame.height] != DEFAULT_LAYOUT['frame_size']:
                        raise ValueError('双目合帧尺寸与 DECXIN 分幅配置不符')
                    rgb = frame.to_ndarray(format='rgb24')
                    images = [np.ascontiguousarray(rgb[y:y+h, x:x+w]) for x, y, w, h in regions]
                    with dev.lock:
                        if seq == 1:
                            dev.identity = dict(name=source['label'], serial=source['id'], role='uvc_stereo')
                            dev.channels = {10+i: dict(topic=f'/ego/camera/encoded/{i}', encoding='protobuf',
                                schema='foxglove.CompressedVideo', schema_encoding='protobuf', schema_data=b'')
                                for i in range(2)}
                            dev.calibration = {f'/ego/camera/{i}/stream': dict(frame_id=f'cam{i}',
                                width=w, height=h, source='uvc_rgb') for i, (_, _, w, h) in enumerate(regions)}
                        generation = dev.serial_generation['camera']
                        dev.state['camera'].update(connected=True, port=source['label'], identity=dev.identity,
                            message='USB 双目视频接收中', clock_status='同一合帧 · 主机接收时间',
                            frames=seq, rate_hz=round(seq/max(time.monotonic()-start, .1), 1),
                            last_data_mono_ns=mono)
                        for eye, image in enumerate(images):
                            entry = dict(rgb=image, device_ns=mono, host_ns=host, host_mono_ns=mono,
                                sequence=seq, arrived=time.monotonic(), generation=generation, decoded_index=seq)
                            dev.latest[eye] = entry
                            dev.world_camera_history[eye].append(entry)
                            dev.state['camera'][f'cam{eye}_shape'] = [image.shape[1], image.shape[0]]
                        session = dev.session
                    if owner is not session:
                        encoders = [encoder(w,h,source.get('encoder','libx265')) for _,_,w,h in regions] if session else []
                        owner = session
                    if session is not None and mono >= session.start_mono_ns:
                        record_pair(dev, session, encoders, images, seq, host, mono)
        except Exception as exc:
            with dev.lock:
                dev.state['camera'].update(connected=False, message=f"{source['label']}：{exc}")
                dev.serial_generation['camera'] += 1
                dev.latest[:] = [None, None]
                dev.previews[:] = [None, None]
                for history in dev.world_camera_history:
                    history.clear()
                if dev.session:
                    dev.stop_recording('USB 双目视频中断')
            dev.stop.wait(2)
