"""Recording-scoped, color stereo display cache shared by capture and node 01."""

from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.parse import urlencode
from uuid import uuid4

from visuotactile.storage import is_paused, paused_ranges

SCHEMA = 'ego-recording-stereo-display-v1'
FILES = ('camera.bin', 'camera-reads.csv', 'channels.json')
FOLDER = 'stereo-display'
MAX_CACHE_BYTES = 4 * 1024**3


@lru_cache(maxsize=24)
def _pause_ranges(path, modified, size):
    return paused_ranges(json.loads(path.read_bytes()))


def _session_pauses(session):
    path = session / 'metadata.json'
    if not path.is_file():
        return []
    stat = path.stat()
    return _pause_ranges(path, stat.st_mtime_ns, stat.st_size)


def _source_revision(session):
    sources = []
    for name in FILES:
        stat = (session / name).stat()
        sources.append((name, stat.st_size, stat.st_mtime_ns))
    identity = [SCHEMA, session.name, sources]
    pauses = _session_pauses(session)
    if pauses:
        identity.append(pauses)
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()


@lru_cache(maxsize=6)
def _load_index(path, mtime, size):
    return json.loads(path.read_bytes())


def load_stereo_display(session):
    path = session / 'derived' / FOLDER / 'index.json'
    try:
        stat = path.stat()
        data = _load_index(path, stat.st_mtime_ns, stat.st_size)
        if (data['schema'] == SCHEMA and data['recordingId'] == session.name
                and data['sourceRevision'] == _source_revision(session)
                and data['generation'] == uuid_hex(data['generation'])
                and (path.parent / (data['generation'] + '.pack')).stat().st_size == data['bytes']):
            return data
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def uuid_hex(value):
    return value if isinstance(value, str) and len(value) == 32 and all(c in '0123456789abcdef' for c in value) else None


class StereoDisplayWriter:
    """Append each decoded exposure once, then publish a single shared index."""

    def __init__(self, session, minimum_free_bytes):
        self.session = session
        self.folder = session / 'derived' / FOLDER
        self.exposures = [{}, {}]
        self.pauses = _session_pauses(session)
        self.output = self.temp = None
        self.enabled = False
        try:
            self.source = _source_revision(session)
            if load_stereo_display(session):
                return
            gross = shutil.disk_usage(session).free
            self.limit = min(MAX_CACHE_BYTES, gross - minimum_free_bytes)
            if self.limit <= 0:
                return
            self.folder.mkdir(parents=True, exist_ok=True)
            self.temp = TemporaryDirectory(prefix='build-', dir=self.folder)
            self.output = (Path(self.temp.name) / 'stereo.pack').open('wb')
            self.enabled = True
        except OSError:
            self.close()

    def add(self, eye, frame, receipt_s, host_mono_ns):
        if not self.enabled or frame.pts is None or is_paused(receipt_s, self.pauses):
            return
        import cv2
        ns = str(frame.pts)
        if ns in self.exposures[eye]:
            return
        scale = min(1., 960 / frame.width)
        bgr = frame.reformat(width=round(frame.width * scale), height=round(frame.height * scale),
                             format='bgr24').to_ndarray()
        ok, encoded = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 78])
        if not ok:
            return
        try:
            position = self.output.tell()
            length = encoded.nbytes
            if position + length > self.limit:
                self.close()
                return
            self.output.write(encoded)
            self.exposures[eye][ns] = (receipt_s, host_mono_ns, position, length)
        except OSError:
            self.close()

    def publish(self):
        if not self.enabled:
            return load_stereo_display(self.session)
        from visuotactile.pipeline import pair_stereo_frames
        sides = ([dict(device_ns=int(ns), image=ns, t_s=row[0], host_mono_ns=row[1])
                  for ns, row in eye.items()] for eye in self.exposures)
        paired, _, _, _ = pair_stereo_frames(*sides, pauses=self.pauses)
        if not paired or self.source != _source_revision(self.session):
            return None
        paired.sort(key=lambda row: (row['t_s'], row['device_ns']))
        frames = [[str(row['device_ns']), row['image1'], row['t_s'], row['stereo_delta_ms']]
                  for row in paired]
        elapsed = (int(frames[-1][0]) - int(frames[0][0])) / 1e9
        fps = round((len(frames) - 1) / elapsed, 2) if elapsed > 0 else 0
        generation = uuid4().hex
        size = self.output.tell()
        self.output.close()
        self.output = None
        temp = Path(self.temp.name)
        index = dict(schema=SCHEMA, recordingId=self.session.name, sourceRevision=self.source,
                     generation=generation, frames=frames, fps=fps, bytes=size,
                     eyes=[{ns: row[2:] for ns, row in side.items()} for side in self.exposures])
        (temp / 'index.json').write_text(json.dumps(index, separators=(',', ':'), allow_nan=False), encoding='utf-8')
        os.replace(temp / 'stereo.pack', self.folder / (generation + '.pack'))
        os.replace(temp / 'index.json', self.folder / 'index.json')
        return index

    def close(self):
        self.enabled = False
        if self.output is not None:
            self.output.close()
            self.output = None
        if self.temp is not None:
            self.temp.cleanup()
            self.temp = None


def build_stereo_display(session, minimum_free_bytes, *, check=lambda: None):
    """Backfill older recordings in a single sequential pass when QC must reuse its old outputs."""
    from visuotactile.pipeline import raw_reads, read_json
    from visuotactile.devices import VideoDecoder
    from visuotactile.protocol import VisioDecoder, first, protobuf

    writer = StereoDisplayWriter(session, minimum_free_bytes)
    if not writer.enabled:
        return load_stereo_display(session)
    try:
        meta = read_json(session / 'metadata.json')
        origin = int(meta['start_mono_ns'])
        parser = VisioDecoder()
        parser.channels = {int(k): v for k, v in read_json(session / 'channels.json').items()}
        decoders = [VideoDecoder(), VideoDecoder()]
        receipts = [OrderedDict(), OrderedDict()]

        def save(eye, frames):
            for frame in frames:
                stamp = receipts[eye].pop(frame.pts, None)
                if stamp is not None:
                    writer.add(eye, frame, (stamp - origin) / 1e9, stamp)

        for content, host, mono in raw_reads(session, 'camera'):
            check()
            if not writer.enabled:
                return None
            for message in parser.feed(content, host, mono):
                channel = parser.channels.get(message.stream_id, {})
                if channel.get('schema') != 'foxglove.CompressedVideo':
                    continue
                eye = 0 if channel['topic'].endswith('/0') else 1
                table = receipts[eye]
                table[message.device_ns] = message.host_mono_ns
                if len(table) > 256:
                    table.popitem(last=False)
                save(eye, decoders[eye].decode(first(protobuf(message.payload), 3, b''), message.device_ns))
        for eye, decoder in enumerate(decoders):
            if decoder.ready:
                save(eye, decoder.codec.decode(None))
        return writer.publish()
    finally:
        writer.close()


def stereo_frame_url(index, eye, ns):
    if str(ns) not in index['eyes'][eye]:
        return None
    query = urlencode(dict(id=index['recordingId'], eye=eye, ns=ns, v=index['generation']))
    return '/ego-capture/api/stereo-frame?' + query


def read_stereo_frame(session, index, eye, ns):
    offset, length = index['eyes'][eye].get(str(ns), (0, 0))
    if not 0 < length <= 2 * 1024**2 or not 0 <= offset < offset + length <= index['bytes']:
        return None
    pack = session / 'derived' / FOLDER / (index['generation'] + '.pack')
    with pack.open('rb') as stream:
        stream.seek(offset)
        data = stream.read(length)
    return data if len(data) == length else None


def segment_display_grid(index, start, end):
    return [dict(time_s=time, left_device_ns=left, right_device_ns=right)
            for left, right, time, _ in index['frames'] if start <= time < end]
