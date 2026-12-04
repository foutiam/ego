"""01 segment preview cache: shared recording images plus a precomputed playback overlay.

Preview only. It exists so 01 opens a segment in milliseconds; no computation path may read it
(02/03/04 decode camera.bin themselves) and it is not part of the 01 delivery.

    outputs/frame-cache/<recordingId>/<seg>/
        preview.json   schema ego-segment-preview-v1: grid frame i -> video time, encoding, video hashes
        overlay.json   the 01 playback payload (poses, tactile, hand, perception) per grid frame; its camera
                       URLs .../frames/cam<e>/<i:06d>.jpg are cut from the videos on request (frame_jpeg)
        cam0.mp4, cam1.mp4   H.264 960x540, 30 fps CFR; video frame i == delivery grid frame i

    python scripts/workflow_frame_cache.py <seg> [<seg> ...]
    python scripts/workflow_frame_cache.py --recording <recordingId>
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import argparse
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import time

from workflow_segments import ROOT, VIEWER, Segments, read

if str(ROOT / 'code') not in sys.path:
    sys.path.insert(0, str(ROOT / 'code'))

SCHEMA = 'ego-segment-preview-v1'
PURPOSE = 'preview-only'
CACHE_ROOT = _data_root.data_workspace() / 'outputs/frame-cache'
URL_ROOT = '/frame-cache'
WIDTH, HEIGHT, FPS = 960, 540, 30
GOP = 10
X264 = {'crf': '28', 'preset': 'medium', 'g': str(GOP), 'keyint_min': str(GOP), 'sc_threshold': '0', 'bf': '0'}


def sha256_file(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def cache_dir(segment):
    return CACHE_ROOT / segment.recording_id / segment.key


def delivery_manifest(segment, viewer=VIEWER):
    path = _data_root.data_dir(Path(viewer)) / 'computed' / segment.key / 'manifest-01-delivery.json'
    return read(path) if path.is_file() else None


def load_index(segment):
    """The preview index if complete and still on the segment's current delivery grid, else None."""
    folder = cache_dir(segment)
    if not all((folder / name).is_file() for name in ('preview.json', 'overlay.json')):
        return None
    index = read(folder / 'preview.json')
    delivery = delivery_manifest(segment)
    if (index.get('schema') != SCHEMA or index.get('seg') != segment.key or delivery is None
            or index.get('samplingIdentitySha256') != delivery.get('samplingIdentitySha256')):
        return None
    from ego_capture.stereo_display import load_stereo_display
    display = load_stereo_display(segment.session)
    if display:
        return index if index.get('recordingDisplayRevision') == display['generation'] else None
    if index.get('recordingDisplayRevision') or not all((folder / name).is_file() for name in ('cam0.mp4', 'cam1.mp4')):
        return None
    return index


def capture_payload(segment, registry_root, *, data=None, grid=None, videos=None, display=None):
    """The 01 playback payload for a capture segment (same shape as /api/workflow/input-preview).

    With grid+videos the frames follow the delivery grid and each camera entry names a preview video
    frame (rawUrl 'preview-video:<eye>:<i>'); otherwise the QC preview images are used.
    """
    from workflow_capture_inputs import capture_inputs
    from workflow_recorded_perception import preview_results
    from urllib.parse import urlencode
    data = data or capture_inputs(segment)

    def preview_url(p):
        return ('/' + p.removeprefix('outputs/') if p.startswith('outputs/') else
                '/ego-capture/api/image?' + urlencode({'id': segment.recording_id, 'image': '/'.join(Path(p).parts[-2:])}))

    def frame(row, cameras, perception):
        return dict(time_s=row['time_s'], cameras=cameras, sdkLocalPoints=(row['sdk'] or {}).get('positions_local'),
                    sdkCoordinateFrame='wrist_local', cameraFromWorld=row.get('cameraFromWorld'),
                    wrists=row.get('wrists', {}), sdkWorldPointsM=row.get('sdkWorldPointsM', {}),
                    recordedPerception=perception, overlays={}, tactile=row['tactile'],
                    stereoDeviceDeltaMs=row['stereoDeviceDeltaMs'], stereoReceiptDeltaMs=row['stereoReceiptDeltaMs'])

    methods = {}
    frames = [frame(row, [dict(rawUrl=preview_url(p), deviceNs=Path(p).stem) for p in row['cameras']], {})
              for row in data['frames']]
    for method, results in preview_results(segment, registry_root, data):
        methods[method] = dict(available=True)
        for item, result in zip(frames, results):
            item['recordedPerception'][method] = {k: result[k] for k in
                                                  ('wristLocalPoints', 'worldPointsM', 'worldFromWrist', 'previewLines')
                                                  if result.get(k)}
    extra = dict(frameSource='preview_pairs')
    if grid is not None:
        # Perception results were computed on the QC preview exposures; attach them by exposure.
        by_ns = {row['leftDeviceNs']: item['recordedPerception'] for row, item in zip(data['frames'], frames)}
        full = capture_inputs(segment, full_rate=grid)
        if len(full['frames']) != len(grid):
            raise ValueError('预览缓存帧数与交付网格不一致')
        from ego_capture.stereo_display import stereo_frame_url
        frames = [frame(row, [dict(rawUrl=(stereo_frame_url(display, eye, ns) if display
                                          else frame_url(segment, eye, i, videos)), deviceNs=ns)
                              for eye, ns in enumerate((row['leftDeviceNs'], str(grid[i]['right_device_ns'])))],
                        by_ns.get(row['leftDeviceNs'], {})) for i, row in enumerate(full['frames'])]
        data = dict(data, alignment=full['alignment'], worldFrame=full.get('worldFrame'))
        extra = dict(frameSource='segment_frame_cache',
                     previewFps=FPS, previewSize=[WIDTH, HEIGHT], purpose=PURPOSE)
        if display:
            extra['previewFps'] = display['fps']
            extra['recordingDisplayRevision'] = display['generation']
    return dict(clip=segment.key, segmentIdentity=segment.identity(), **extra,
                frameCount=len(frames), frames=frames, methods=methods, methodOrder=list(methods),
                alignment=data['alignment'], worldFrame=data.get('worldFrame'),
                recordingMetadata=data['recordingMetadata'], associationClock=data['associationClock'],
                physicalExposureSyncQualified=data['physicalExposureSyncQualified'])


def shared_recording_payload(segment, registry_root, *, data=None, delivery=None):
    from ego_capture.stereo_display import load_stereo_display, segment_display_grid
    display = load_stereo_display(segment.session)
    if not display:
        return None
    sampling = (delivery or {}).get('sampling') or {}
    grid = (sampling['frames'] if sampling.get('gridSource') == 'full_rate_packets'
            else segment_display_grid(display, segment.row['start_s'], segment.row['end_s']))
    if not grid:
        return None
    return capture_payload(segment, registry_root, data=data, grid=grid, display=display)


def frame_url(segment, eye, i, videos):
    return f"{URL_ROOT}/{segment.recording_id}/{segment.key}/frames/cam{eye}/{i:06d}.jpg?v={videos[f'cam{eye}']['sha256'][:16]}"


FRAME_PATH = re.compile(r'/frame-cache/([A-Za-z0-9][A-Za-z0-9_-]{0,95})/(seg-[0-9a-f]{32})/frames/cam([01])/(\d{6})\.jpg')
_gops = OrderedDict()
_gop_lock = threading.Lock()


def frame_jpeg(url_path, quality=85):
    """JPEG bytes of one grid frame cut from a preview video; None when the path is not a preview frame.

    Decodes the frame's GOP (10 frames) once and keeps recent GOPs in memory.
    """
    import av
    import cv2
    match = FRAME_PATH.fullmatch(url_path)
    if not match:
        return None
    recording, seg, eye, index = match.group(1), match.group(2), int(match.group(3)), int(match.group(4))
    video = (CACHE_ROOT / recording / seg / f'cam{eye}.mp4').resolve()
    if not _data_root.within(video, CACHE_ROOT.resolve()) or not video.is_file():
        return None
    stat = video.stat()
    ident = (str(video), stat.st_size, stat.st_mtime_ns)
    frames = _gop_frames(ident, index // GOP, quality)
    _warm(ident, quality)
    return frames.get(index)


def _gop_frames(ident, gop, quality):
    """JPEGs of one GOP (decoded once, kept in an LRU of recent GOPs)."""
    import av
    import cv2
    key = ident + (gop,)
    with _gop_lock:
        if key in _gops:
            _gops.move_to_end(key)
            return _gops[key]
    frames = {}
    with av.open(ident[0]) as container:
        stream = container.streams.video[0]
        start = gop * GOP
        container.seek(int(start / FPS / stream.time_base), stream=stream, backward=True)
        for frame in container.decode(stream):
            i = int(round(float(frame.pts * stream.time_base) * FPS))
            if i >= start + GOP:
                break
            if i >= start:
                ok, data = cv2.imencode('.jpg', frame.to_ndarray(format='bgr24'), [cv2.IMWRITE_JPEG_QUALITY, quality])
                frames[i] = data.tobytes()
    with _gop_lock:
        _gops[key] = frames
        while len(_gops) > 600:
            _gops.popitem(last=False)
    return frames


_warming = set()


def _warm(ident, quality):
    """After the first request of a video, decode its remaining GOPs in the background so seeks are instant."""
    with _gop_lock:
        if ident in _warming:
            return
        _warming.add(ident)

    def run():
        import av
        with av.open(ident[0]) as container:
            stream = container.streams.video[0]
            count = stream.frames or (int(float(stream.duration * stream.time_base) * FPS) if stream.duration else 0)
        for gop in range((count + GOP - 1) // GOP if count else 0):
            _gop_frames(ident, gop, quality)

    threading.Thread(target=run, name='preview-gop-warm', daemon=True).start()


def refresh_overlay(seg_key, *, segments=None, viewer=VIEWER):
    """Rewrite overlay.json for an existing preview (no re-encoding)."""
    segments = segments or Segments()
    segment = segments.resolve(seg_key)
    index = load_index(segment)
    if index is None:
        raise ValueError(f'{seg_key} 没有预览缓存')
    grid = delivery_manifest(segment, viewer)['sampling']['frames']
    if index.get('recordingDisplayRevision'):
        overlay = shared_recording_payload(segment, segments.registry, delivery=delivery_manifest(segment, viewer))
        if overlay is None:
            raise ValueError(f'{seg_key} 的录制双目缓存不可用')
    else:
        overlay = capture_payload(segment, segments.registry, grid=grid, videos=index['videos'])
    tmp = cache_dir(segment) / 'overlay.json.tmp'
    _write_json(tmp, overlay)
    os.replace(tmp, cache_dir(segment) / 'overlay.json')
    return dict(seg=seg_key, frames=len(grid))


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')), encoding='utf8')


def build_cache(seg_key, *, segments=None, viewer=VIEWER):
    """Decode the segment's delivery grid, write two 960x540 H.264 previews and the overlay."""
    import av
    import cv2
    import numpy as np
    from ego_capture.hevc_frames import packet_index, stereo_pairs, decode_pairs
    started = time.time()
    segments = segments or Segments()
    segment = segments.resolve(seg_key)
    delivery = delivery_manifest(segment, viewer)
    if delivery is None:
        raise ValueError(f'{seg_key} 没有 01 交付清单，先对齐片段')
    if delivery['sampling'].get('gridSource') != 'full_rate_packets':
        raise ValueError(f'{seg_key} 的交付网格不是全速率曝光，无法生成预览')
    grid = delivery['sampling']['frames']
    final = cache_dir(segment)
    shared = shared_recording_payload(segment, segments.registry, delivery=delivery)
    if shared is not None:
        from workflow_capture_inputs import publish_json
        index = dict(schema=SCHEMA, purpose=PURPOSE, seg=segment.key, recordingId=segment.recording_id,
                     segmentId=segment.segment_id, segmentRevision=segment.revision,
                     samplingIdentitySha256=delivery['samplingIdentitySha256'], frameCount=len(grid),
                     recordingDisplayRevision=shared['recordingDisplayRevision'])
        publish_json(final / 'overlay.json', shared)
        publish_json(final / 'preview.json', index)
        return dict(seg=seg_key, segmentId=segment.segment_id, frames=len(grid),
                    recordingDisplayRevision=shared['recordingDisplayRevision'], videoBytes={},
                    seconds=round(time.time() - started, 1))
    tmp = final.with_name(final.name + '.tmp')
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    index_path = packet_index(segment.session)
    _, packets = stereo_pairs(index_path, (grid[0]['time_s'], grid[-1]['time_s'] + 1e-6))
    wanted = [dict(device_ns=int(f['left_device_ns']), t_s=float(f['time_s']), right_device_ns=int(f['right_device_ns']), i=i)
              for i, f in enumerate(grid)]
    outputs, streams = [], []
    for eye in (0, 1):
        container = av.open(str(tmp / f'cam{eye}.mp4'), 'w', options={'movflags': '+faststart'})
        stream = container.add_stream('libx264', rate=FPS)
        stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, 'yuv420p'
        stream.time_base = Fraction(1, FPS)
        stream.options = dict(X264)
        outputs.append(container)
        streams.append(stream)
    missing, last = [], [None, None]
    written = 0
    for pair, left, right in decode_pairs(segment.session, wanted, packets, native=True):
        i = pair['i']
        if i != written:
            raise ValueError(f'{seg_key} 网格帧顺序不连续（{i} != {written}）')
        for eye, image in ((0, left), (1, right)):
            if image is None:
                # Keep frame i == grid frame i: repeat the previous picture and record the gap.
                missing.append(dict(i=i, eye=f'cam{eye}'))
                image = last[eye] if last[eye] is not None else np.zeros((HEIGHT, WIDTH, 3), np.uint8)
            else:
                image = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
            last[eye] = image
            frame = av.VideoFrame.from_ndarray(image, format='bgr24')
            frame.pts = i
            for packet in streams[eye].encode(frame):
                outputs[eye].mux(packet)
        written += 1
    for eye in (0, 1):
        for packet in streams[eye].encode():
            outputs[eye].mux(packet)
        outputs[eye].close()
    if written != len(grid):
        shutil.rmtree(tmp, ignore_errors=True)
        raise ValueError(f'{seg_key} 只解码出 {written}/{len(grid)} 帧')
    videos = {f'cam{eye}': dict(file=f'cam{eye}.mp4', sha256=sha256_file(tmp / f'cam{eye}.mp4'),
                                bytes=(tmp / f'cam{eye}.mp4').stat().st_size) for eye in (0, 1)}
    index = dict(schema=SCHEMA, purpose=PURPOSE, seg=segment.key, recordingId=segment.recording_id,
                 segmentId=segment.segment_id, segmentRevision=segment.revision,
                 samplingIdentitySha256=delivery['samplingIdentitySha256'],
                 encoding=dict(codec='h264', encoder='libx264 via PyAV ' + av.__version__, width=WIDTH, height=HEIGHT,
                               fps=FPS, constantFrameRate=True, options=X264, movflags='+faststart',
                               frameTime='video frame i is shown during [i/fps, (i+1)/fps); seek to (i+0.5)/fps'),
                 videos=videos, frameCount=len(grid), missingExposures=missing,
                 frames=[dict(i=i, time_s=f['time_s'], leftDeviceNs=str(f['left_device_ns']),
                              rightDeviceNs=str(f['right_device_ns']), videoTimeS=round(i / FPS, 6))
                         for i, f in enumerate(grid)])
    overlay = capture_payload(segment, segments.registry, grid=grid, videos=videos)
    _write_json(tmp / 'preview.json', index)
    _write_json(tmp / 'overlay.json', overlay)
    old = final.with_name(final.name + '.old')
    shutil.rmtree(old, ignore_errors=True)
    if final.exists():
        os.replace(final, old)
    os.replace(tmp, final)
    shutil.rmtree(old, ignore_errors=True)
    total = sum(p.stat().st_size for p in final.iterdir() if p.is_file())
    return dict(seg=segment.key, segmentId=segment.segment_id, frames=len(grid), bytes=total,
                videoBytes={k: v['bytes'] for k, v in videos.items()}, missing=len(missing),
                seconds=round(time.time() - started, 1))


def _build_one(key):
    try:
        return build_cache(key)
    except (OSError, ValueError, KeyError) as error:
        return dict(seg=key, error=str(error))


def ensure_cache(keys, segments=None, workers=4):
    """Build the display cache of the segments whose cache is missing or on another delivery grid (load_index None).
    Returns the build rows of those built (a failure is reported in its row, never raised)."""
    segments = segments or Segments()
    missing = []
    for key in keys:
        try:
            if load_index(segments.resolve(key)) is None:
                missing.append(key)
        except (OSError, ValueError, KeyError):
            missing.append(key)
    return build_many(missing, workers) if missing else []


def build_many(keys, workers=4):
    """Build several segment previews in parallel; a failed segment is reported, not raised."""
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(keys)))) as pool:
        return list(pool.map(_build_one, keys))


def main():
    parser = argparse.ArgumentParser(description='Build the 01 segment preview cache.')
    parser.add_argument('segments', nargs='*')
    parser.add_argument('--recording')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    keys = list(args.segments)
    if args.recording:
        from workflow_alignment import alignment_state
        keys += [s.key for s in Segments().items() if s.recording_id == args.recording and not s.legacy
                 and alignment_state(s)['aligned']]
    if not keys:
        parser.error('no segment selected')
    for row in build_many(keys, args.workers):
        print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
