"""Full-rate stereo frames decoded from a recording's camera.bin (HEVC), in time order.

The packet index (data/ego/derived/<id>/source-index/camera-packets.jsonl) lists every recorded
exposure. Pairs keep the left exposure and the nearest right exposure by device clock; a right
exposure further than 5 ms away is not used as a stereo partner. Nothing is interpolated.
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[2] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[2] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
from bisect import bisect_left
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
from fractions import Fraction
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile, TemporaryDirectory
from shutil import disk_usage
from threading import Lock, local

import cv2
import numpy as np

PAIR_LIMIT_NS = 5_000_000
WIDTH, HEIGHT = 960, 540  # Same pixel grid as the QC previews, so intrinsics scale identically.


def packet_index(session, project=None):
    local = Path(session) / 'derived/camera-packets.jsonl'
    if local.is_file():
        return local
    project = Path(project) if project else Path(__file__).resolve().parents[2]
    path = _data_root.data_dir(project) / 'data/ego/derived' / Path(session).name / 'source-index/camera-packets.jsonl'
    return path if path.is_file() else None


def index_recording_packets(session):
    """Index HEVC packets without changing the original transport."""
    from visuotactile.pipeline import raw_reads, read_json
    from visuotactile.protocol import VisioDecoder

    if not all((session / name).is_file() for name in ('camera.bin', 'camera-reads.csv', 'channels.json')):
        return None
    start = read_json(session / 'metadata.json')['start_mono_ns']
    parser = VisioDecoder()
    parser.channels = {int(key): row for key, row in read_json(session / 'channels.json').items()}
    destination = session / 'derived/camera-packets.jsonl'
    indexed = set()
    with NamedTemporaryFile(dir=destination.parent, mode='w', encoding='utf-8', delete=False) as output:
        pending = Path(output.name)
        try:
            for data, host, mono in raw_reads(session, 'camera'):
                for msg in parser.feed(data, host, mono):
                    channel = parser.channels.get(msg.stream_id, {})
                    if channel.get('schema') != 'foxglove.CompressedVideo':
                        continue
                    cam = 0 if channel['topic'].endswith('/0') else 1
                    indexed.add(cam)
                    row = dict(camera=cam, device_ns=msg.device_ns, time_s=(msg.host_mono_ns - start) / 1e9,
                               raw_begin=msg.begin_offset, raw_end=msg.end_offset)
                    output.write(json.dumps(row, separators=(',', ':')) + '\n')
            output.close()
            if indexed == {0, 1}:
                os.replace(pending, destination)
                return destination
        finally:
            output.close()
            pending.unlink(missing_ok=True)
    return None


def stereo_pairs(index, keep=None):
    """Left exposures (optionally only those whose time keep(t) accepts) with their nearest right exposure."""
    if isinstance(keep, (tuple, list)):
        start, end = keep
        keep = lambda t: start <= t < end
    eyes = ([], [])
    with Path(index).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                eyes[int(row['camera'])].append(row)
    left, right = (sorted(e, key=lambda r: int(r['device_ns'])) for e in eyes)
    clock = [int(r['device_ns']) for r in right]
    pairs = []
    for row in left:
        if keep and not keep(float(row['time_s'])):
            continue
        ns = int(row['device_ns'])
        i = bisect_left(clock, ns)
        near = min((j for j in (i - 1, i) if 0 <= j < len(clock)), key=lambda j: abs(clock[j] - ns), default=None)
        partner = right[near] if near is not None and abs(clock[near] - ns) <= PAIR_LIMIT_NS else None
        pairs.append(dict(device_ns=ns, t_s=float(row['time_s']), right_device_ns=int(partner['device_ns']) if partner else None,
                          stereo_delta_ms=(int(partner['device_ns']) - ns) / 1e6 if partner else float('inf'),
                          raw_begin=int(row['raw_begin'])))
    return pairs, (left, right)


def decode_pairs(session, pairs, packets, lead_s=2.5, *, native=False, check=lambda: None):
    """Yield (pair, left, right_or_None) in pair order, decoding each eye's HEVC stream once.

    Default: 960x540 grayscale (the world-frame pixel grid). native=True: the recorded resolution in BGR."""
    import av
    from visuotactile.protocol import VisioDecoder, first, protobuf
    session = Path(session)
    if not pairs:
        return
    left, right = packets
    wanted = [{p['device_ns'] for p in pairs}, {p['right_device_ns'] for p in pairs if p['right_device_ns']}]
    first_t = pairs[0]['t_s'] - lead_s
    last_t = pairs[-1]['t_s'] + .5
    span = [r for eye in (left, right) for r in eye if first_t <= float(r['time_s']) <= last_t]
    begin, end = min(int(r['raw_begin']) for r in span), max(int(r['raw_end']) for r in span)
    channels = {int(k): v for k, v in json.loads((session / 'channels.json').read_text(encoding='utf-8')).items()}
    parser = VisioDecoder()
    parser.channels = channels
    codecs = [av.CodecContext.create('hevc', 'r') for _ in (0, 1)]
    for codec in codecs:
        codec.thread_count = 2
    ready = [False, False]
    frames = [{}, {}]
    newest = [0, 0]  # Latest decoded presentation time per eye; older wanted frames are lost.
    cursor = 0
    reorder_ns = 300_000_000

    def emit():
        nonlocal cursor
        while cursor < len(pairs):
            p = pairs[cursor]
            r_ns = p['right_device_ns']
            left_done = p['device_ns'] in frames[0] or newest[0] > p['device_ns'] + reorder_ns
            right_done = not r_ns or r_ns in frames[1] or newest[1] > r_ns + reorder_ns
            if not (left_done and right_done):
                return
            yield p, frames[0].pop(p['device_ns'], None), frames[1].pop(r_ns, None) if r_ns else None
            cursor += 1

    def consume(eye, decoded):
        for frame in decoded:
            newest[eye] = max(newest[eye], int(frame.pts))
            if frame.pts in wanted[eye]:
                frames[eye][frame.pts] = (frame.to_ndarray(format='bgr24') if native else
                                          frame.reformat(width=WIDTH, height=HEIGHT, format='gray').to_ndarray())

    with (session / 'camera.bin').open('rb') as raw, \
            (session / 'camera-reads.csv').open(encoding='utf-8-sig', newline='') as log:
        for record in csv.DictReader(log):
            check()
            offset = int(record['offset'])
            length = int(record['length'])
            if offset + length <= begin:
                continue
            if offset >= end:
                break
            raw.seek(offset)
            for msg in parser.feed(raw.read(length), int(record['host_ns']), int(record['host_mono_ns'])):
                channel = channels.get(msg.stream_id, {})
                if channel.get('schema') != 'foxglove.CompressedVideo':
                    continue
                eye = 0 if channel['topic'].endswith('/0') else 1
                payload = first(protobuf(msg.payload), 3, b'')
                if not ready[eye]:
                    # Start each stream at a parameter set (VPS) so the first decoded frame is complete.
                    start = next((m.start() for m in re.finditer(b'\x00\x00\x00?\x01', payload)
                                  if m.end() < len(payload) and (payload[m.end()] >> 1) & 63 == 32), None)
                    if start is None:
                        continue
                    payload = payload[start:]
                    ready[eye] = True
                packet = av.Packet(payload)
                packet.pts = packet.dts = msg.device_ns
                consume(eye, codecs[eye].decode(packet))
            yield from emit()
            if cursor >= len(pairs):
                return
    for eye in (0, 1):
        if ready[eye]:
            consume(eye, codecs[eye].decode(None))
    yield from emit()
    # Pairs whose exposure never decoded are reported by the caller as unreadable.
    for p in pairs[cursor:]:
        yield p, frames[0].pop(p['device_ns'], None), frames[1].pop(p['right_device_ns'], None) if p['right_device_ns'] else None


class RecordingFrames:
    """Temporary native grayscale shared by replay, world reconstruction, and QR rescans."""

    MAX_BYTES = 12 * 1024**3
    PACK_WORKERS = 2

    def __init__(self, session, minimum_free_bytes, *, enabled=True):
        self.derived = Path(session) / 'derived'
        self.minimum_free_bytes = minimum_free_bytes
        self.enabled = enabled
        self.temp = self.stream = None
        self.offsets = [{}, {}]
        self.packets = []
        self.pool = None
        self.pending = deque()
        self.codecs = local()
        self.read_lock = Lock()

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.close()

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None
        self.pending.clear()
        with self.read_lock:
            if self.stream is not None:
                self.stream.close()
                self.stream = None
        if self.temp is not None:
            self.temp.cleanup()
            self.temp = None
        self.enabled = False
        self.offsets = [{}, {}]
        self.packets.clear()

    def add_packet(self, eye, message, origin):
        self.packets.append(dict(camera=eye, device_ns=message.device_ns,
                                 time_s=(message.host_mono_ns - origin) / 1e9,
                                 raw_begin=message.begin_offset, raw_end=message.end_offset))

    def _encode(self, gray):
        import av

        shape = gray.shape
        if not hasattr(self.codecs, 'encoders'):
            self.codecs.encoders = {}
        encoders = self.codecs.encoders
        try:
            if shape not in encoders:
                height, width = shape
                codec = av.CodecContext.create('ffvhuff', 'w')
                codec.width, codec.height, codec.pix_fmt = width, height, 'gray'
                codec.time_base, codec.thread_count = Fraction(1, 30), 1
                codec.options = {'pred': 'plane'}
                codec.open()
                encoders[shape] = codec
            codec = encoders[shape]
            if codec is not None:
                packets = codec.encode(av.VideoFrame.from_ndarray(gray, format='gray'))
                # Each packet is independently decodable with the same size and header.
                if len(packets) == 1 and packets[0].size < gray.nbytes and codec.extradata:
                    return memoryview(packets[0]), codec.extradata
        except (ValueError, av.error.FFmpegError):
            encoders[shape] = None
        return memoryview(gray).cast('B'), None

    def _write(self, eye, stamp, shape, data, header):
        offset = self.stream.tell()
        if offset + data.nbytes > self.limit:
            self.close()
            return
        try:
            self.stream.write(data)
        except OSError:
            self.close()
            return
        self.offsets[eye][int(stamp)] = (offset, *shape, data.nbytes, header)

    def _flush_next(self):
        eye, stamp, shape, future = self.pending.popleft()
        self._write(eye, stamp, shape, *future.result())

    def add_frame(self, eye, stamp, bgr):
        if not self.enabled:
            return
        if self.stream is None:
            try:
                self.limit = min(self.MAX_BYTES, disk_usage(self.derived).free - self.minimum_free_bytes)
                self.temp = TemporaryDirectory(prefix='qc-frames-', dir=self.derived)
                self.stream = (Path(self.temp.name) / 'native-gray.u8').open('w+b')
            except OSError:
                self.close()
                return
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        # Leave room to losslessly compress the tail instead of discarding the whole cache.
        if self.pool is None and self.stream.tell() + gray.nbytes <= self.limit // 2:
            self._write(eye, stamp, gray.shape, memoryview(gray).cast('B'), None)
            return
        if self.pool is None:
            self.pool = ThreadPoolExecutor(max_workers=self.PACK_WORKERS, thread_name_prefix='ego-gray-pack')
        self.pending.append((eye, stamp, gray.shape, self.pool.submit(self._encode, gray)))
        if len(self.pending) >= 2 * self.PACK_WORKERS:
            self._flush_next()

    def finish(self):
        while self.pending:
            self._flush_next()
        if not self.available:
            return
        self.stream.flush()
        dest = self.derived / 'camera-packets.jsonl'
        with NamedTemporaryFile(dir=self.derived, mode='w', encoding='utf-8', delete=False) as output:
            pending = Path(output.name)
            try:
                for packet in self.packets:
                    output.write(json.dumps(packet, separators=(',', ':')) + '\n')
                output.close()
                os.replace(pending, dest)
            finally:
                output.close()
                pending.unlink(missing_ok=True)
        self.packets.clear()

    @property
    def available(self):
        return self.stream is not None and all(self.offsets)

    def covers(self, pairs):
        """Whether the archive has all requested exposures, including both sides of each pair."""
        left, right = self.offsets
        return self.available and all(
            pair['device_ns'] in left and
            (not pair['right_device_ns'] or pair['right_device_ns'] in right)
            for pair in pairs)

    def pairs(self, pairs):
        used_right = set()
        for pair in pairs:
            right_ns = pair['right_device_ns']
            right_frame = None if not right_ns or right_ns in used_right else self.read(1, right_ns)
            if right_frame is not None:
                used_right.add(right_ns)
            yield pair, self.read(0, pair['device_ns']), right_frame

    def read(self, eye, stamp):
        frame = self.offsets[eye].get(stamp)
        if frame is None:
            return None
        offset, height, width, size, header = frame
        with self.read_lock:
            if self.stream is None:
                return None
            self.stream.seek(offset)
            data = self.stream.read(size)
        if header is None:
            return np.frombuffer(data, np.uint8).reshape(height, width)
        import av

        if not hasattr(self.codecs, 'decoders'):
            self.codecs.decoders = {}
        decoders = self.codecs.decoders
        key = height, width, header
        if key not in decoders:
            codec = av.CodecContext.create('ffvhuff', 'r')
            codec.width, codec.height, codec.extradata, codec.thread_count = width, height, header, 1
            decoders[key] = codec
        return decoders[key].decode(av.Packet(data))[0].to_ndarray()


def as_gray(image):
    return image if image is None or image.ndim == 2 else cv2.cvtColor(np.asarray(image), cv2.COLOR_BGR2GRAY)
