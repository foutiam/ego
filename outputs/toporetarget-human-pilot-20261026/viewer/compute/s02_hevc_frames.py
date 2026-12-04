"""Decode exact stereo exposures from the raw HEVC camera stream named by a 01 images port.

Port schema ego-camera-packets-hevc-jsonl: `path` = camera-packets.jsonl (camera, device_ns, host_mono_ns,
host_ns, time_s, raw_begin, raw_end); `transport` = camera.bin + channels.json (+ sha256) and readsPath/readsSha256
(camera-reads.csv), codec hevc.
The decoding follows viewer/compute/prepare_raw.decode exactly (VisioDecoder unpacks the recorded
transport, PyAV hevc decodes, frames are keyed by device_ns = pts, 960x540 BGR JPEG); only the input
paths are parameters here instead of prepare_raw's fixed RAW/SESSION globals. No frame is interpolated:
an exposure that does not decode stays missing.
"""
import base64
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))
import data_root

if str(ROOT / 'code') not in sys.path:
    sys.path.insert(0, str(ROOT / 'code'))


def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _resolve(project, value):
    p = Path(value)
    if p.is_absolute():
        return p
    if Path(project).resolve() == ROOT:
        # Stored 01 data paths follow the configured workspace. Code-local legacy paths remain valid.
        return ROOT / data_root.resolve(p)
    return Path(project) / p


def decode_exposures(port, wanted, dest, *, project=ROOT, check=lambda: None, size=(960, 540)):
    """wanted = [set(cam0 device_ns), set(cam1 device_ns)] -> {(eye, device_ns): jpg path}; missing ones absent."""
    import av
    import cv2
    from visuotactile.protocol import VisioDecoder, first, protobuf
    index = _resolve(project, port['path'])
    if port.get('sha256') and _sha(index) != port['sha256']:
        raise ValueError('01 camera packet index changed since the delivery')
    transport = port.get('transport') or {}
    # Transport fields (ego-01-delivery-v1): path/sha256 = camera.bin, channels/channelsSha256 = channels.json,
    # readsPath/readsSha256 = camera-reads.csv. Nested {camera:{path}, channels:{path}} is also accepted.
    entries = dict(camera=(transport.get('path'), transport.get('sha256')),
                   channels=(transport.get('channels'), transport.get('channelsSha256')))
    for key in ('camera', 'channels'):
        if isinstance(transport.get(key), dict):
            entries[key] = (transport[key].get('path'), transport[key].get('sha256'))
    files = {}
    for key, (value, digest) in entries.items():
        if not value:
            raise ValueError('01 images transport is missing ' + key)
        path = _resolve(project, value)
        if digest and _sha(path) != digest:
            raise ValueError('01 images transport file changed: ' + str(value))
        files[key] = path
    if not transport.get('readsPath'):
        raise ValueError('01 images transport is missing readsPath (camera-reads.csv)')
    reads = _resolve(project, transport['readsPath'])
    if not reads.is_file():
        raise ValueError('camera-reads.csv named by the 01 transport is missing')
    if transport.get('readsSha256') and _sha(reads) != transport['readsSha256']:
        raise ValueError('camera-reads.csv changed since the delivery')
    dest = Path(dest)
    out, remaining = {}, [set(), set()]
    for eye in (0, 1):
        (dest / f'cam{eye}').mkdir(parents=True, exist_ok=True)
        for ns in wanted[eye]:
            path = dest / f'cam{eye}' / f'{int(ns)}.jpg'
            if path.is_file():
                out[(eye, int(ns))] = path
            else:
                remaining[eye].add(int(ns))
    if not any(remaining):
        return out
    packets = [r for r in (json.loads(line) for line in index.read_text(encoding='utf8').splitlines() if line.strip())
               if int(r['device_ns']) in remaining[int(r['camera'])]]
    if not packets:
        return out
    # Start a little before the first wanted packet so the decoder sees a key frame (as prepare_raw does).
    first_t = min(r['time_s'] for r in packets)
    span = [r for r in (json.loads(line) for line in index.read_text(encoding='utf8').splitlines() if line.strip())
            if first_t - 2.5 <= r['time_s'] <= max(p['time_s'] for p in packets) + .15]
    begin, end = min(r['raw_begin'] for r in span), max(r['raw_end'] for r in span)
    channels = {int(k): dict(v, schema_data=base64.b64decode(v['schema_data']))
                for k, v in json.loads(files['channels'].read_text(encoding='utf8')).items()}
    parser = VisioDecoder()
    parser.channels = channels
    codecs = [av.CodecContext.create('hevc', 'r') for _ in (0, 1)]
    for c in codecs:
        c.thread_count = 1
    ready = [False, False]

    def consume(eye, frames):
        for frame in frames:
            if frame.pts not in remaining[eye]:
                continue
            image = frame.reformat(width=int(size[0]), height=int(size[1]), format='bgr24').to_ndarray()
            path = dest / f'cam{eye}' / f'{frame.pts}.jpg'
            cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
            out[(eye, int(frame.pts))] = path
            remaining[eye].discard(frame.pts)

    with files['camera'].open('rb') as raw, reads.open(encoding='utf-8-sig', newline='') as log:
        for record in csv.DictReader(log):
            offset = int(record['offset'])
            if offset < begin:
                continue
            if offset > end:
                break
            check()
            raw.seek(offset)
            for msg in parser.feed(raw.read(int(record['length'])), int(record['host_ns']), int(record['host_mono_ns'])):
                channel = channels.get(msg.stream_id, {})
                if channel.get('schema') != 'foxglove.CompressedVideo':
                    continue
                eye = 0 if channel['topic'].endswith('/0') else 1
                payload = first(protobuf(msg.payload), 3, b'')
                if not ready[eye]:
                    start = next((m.start() for m in re.finditer(b'\x00\x00\x00?\x01', payload)
                                  if m.end() < len(payload) and (payload[m.end()] >> 1) & 63 == 32), None)
                    if start is None:
                        continue
                    payload = payload[start:]
                    ready[eye] = True
                p = av.Packet(payload)
                p.pts = msg.device_ns
                p.dts = msg.device_ns
                consume(eye, codecs[eye].decode(p))
            if not any(remaining):
                break
    for eye in (0, 1):
        if ready[eye]:
            consume(eye, codecs[eye].decode(None))
    return out
