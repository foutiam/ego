"""Native EXO inputs. Persist device identities, never a macOS camera index."""
from __future__ import annotations

import sys
import time
import av


def macos_devices():
    try:
        from AVFoundation import AVCaptureDevice, AVMediaTypeVideo
    except ImportError as exc:
        raise ValueError('macOS EXO 需要安装 configs/ego-capture-macos-requirements.txt') from exc
    status = AVCaptureDevice.authorizationStatusForMediaType_(AVMediaTypeVideo)
    if status in (1, 2):
        raise ValueError('macOS 相机权限未获准：在系统设置 → 隐私与安全性 → 相机中允许启动工作台的应用，然后重启工作台。')
    return list(AVCaptureDevice.devicesWithMediaType_(AVMediaTypeVideo))


def macos_sources():
    if 'avfoundation' not in av.formats_available:
        raise ValueError('当前 PyAV 不支持 AVFoundation 相机输入')
    return [dict(id='avfoundation:' + str(device.uniqueID()),
                 label=str(device.localizedName()), virtual=False,
                 backend='avfoundation') for device in macos_devices()]


def open_video_source(source):
    """Resolve the current index only at open; a removed camera must fail closed."""
    backend = source.get('backend', 'dshow')
    if backend == 'avfoundation':
        if sys.platform != 'darwin':
            raise ValueError('此相机来源属于 macOS，请重新扫描设备')
        uid = source['id'].removeprefix('avfoundation:')
        devices = macos_devices()
        index = next((i for i, device in enumerate(devices)
                      if str(device.uniqueID()) == uid), None)
        if index is None:
            raise ValueError('所选 EXO 已断开，请重新连接并扫描相机')
        camera = av.open(f'{index}:none', format='avfoundation',
                         options={'framerate': '30', 'pixel_format': 'nv12', 'capture_cursor': '0'}, timeout=(4, 2))
        try:
            restore_requested_rate(devices[index], camera)
        except Exception:
            camera.close()
            raise
        return camera
    if backend == 'dshow' and sys.platform == 'win32':
        return av.open('video=' + source['id'], format='dshow', timeout=(4, 2))
    raise ValueError('此系统不支持所选相机来源，请重新扫描设备')


def restore_requested_rate(device, camera):
    """Correct FFmpeg 7's format/rate mismatch on equal-size device formats.

    configure_video_device retains a matching range but overwrites its format
    with a later equal-size entry. DECXIN exposes NV12/30 and YUYV/1 at the same
    size. Reapply a matching pair after FFmpeg has started/unlocked the device.
    """
    from CoreMedia import CMVideoFormatDescriptionGetDimensions
    width, height = camera.streams.video[0].width, camera.streams.video[0].height
    def matching(fmt):
        return next((r for r in fmt.videoSupportedFrameRateRanges()
                     if abs(r.maxFrameRate() - 30) < .01), None)
    if matching(device.activeFormat()) is not None:
        return
    for fmt in device.formats():
        size = CMVideoFormatDescriptionGetDimensions(fmt.formatDescription())
        rate = matching(fmt)
        if (size.width, size.height) != (width, height) or rate is None:
            continue
        ok, error = device.lockForConfiguration_(None)
        if not ok:
            raise ValueError(f'无法设置 EXO 帧率：{error}')
        try:
            device.setActiveFormat_(fmt)
            device.setActiveVideoMinFrameDuration_(rate.minFrameDuration())
            device.setActiveVideoMaxFrameDuration_(rate.minFrameDuration())
        finally:
            device.unlockForConfiguration()
        return
    raise ValueError('EXO 未提供与当前分辨率匹配的 30 fps 模式')


def decoded_frames(camera, stop):
    """AVFoundation returns EAGAIN between frames; retain the active capture."""
    last_frame = time.monotonic()
    while not stop.is_set():
        try:
            for frame in camera.decode(video=0):
                if stop.is_set():
                    return
                last_frame = time.monotonic()
                yield frame
            raise OSError('相机视频流已结束')
        except av.error.BlockingIOError:
            if time.monotonic() - last_frame > 3:
                raise OSError('EXO 超过 3 秒没有视频帧')
            stop.wait(.005)
