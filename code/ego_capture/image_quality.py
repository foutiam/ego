"""Per-camera packet loss and keyframes of a recording's HEVC streams, and the delivery grid frames they make unusable.

A lost packet breaks every following frame that predicts from it, up to the next keyframe (IRAP NAL 16-21); the
decoder still returns pictures there, but they are grey or smeared (normal-7 right eye, 2026-11-29). A loss is a gap
in a camera's device_ns sequence longer than LOSS_FACTOR x its median frame period.

The keyframe flags live in a sidecar next to the packet index, derived/camera-keyframes.json, not in
camera-packets.jsonl itself: the 01 images port fingerprints that file, so changing it would make every 02/03
result of the recording stale. Display / annotation only; nothing here changes a delivery port or the grid.
"""
import csv
import json
import os
from pathlib import Path
import re

import numpy as np

SCHEMA = 'ego-camera-keyframes-v1'
FILE = 'derived/camera-keyframes.json'
LOSS_FACTOR = 1.5
IRAP = range(16, 22)
REASON = 'packet_loss_until_keyframe'
START_CODE = re.compile(b'\x00\x00\x01')


def nal_types(payload):
    return {(payload[m.end()] >> 1) & 63 for m in START_CODE.finditer(payload) if m.end() < len(payload)}


def scan_keyframes(session):
    """{camera: sorted device_ns of keyframe packets} from camera.bin (read-only)."""
    from visuotactile.protocol import VisioDecoder, first, protobuf
    session = Path(session)
    channels = {int(k): v for k, v in json.loads((session / 'channels.json').read_text(encoding='utf-8')).items()}
    parser = VisioDecoder()
    parser.channels = channels
    keys = {0: [], 1: []}
    with (session / 'camera.bin').open('rb') as raw, \
            (session / 'camera-reads.csv').open(encoding='utf-8-sig', newline='') as log:
        for record in csv.DictReader(log):
            raw.seek(int(record['offset']))
            for msg in parser.feed(raw.read(int(record['length'])), int(record['host_ns']), int(record['host_mono_ns'])):
                channel = channels.get(msg.stream_id, {})
                if channel.get('schema') != 'foxglove.CompressedVideo':
                    continue
                if nal_types(first(protobuf(msg.payload), 3, b'')) & set(IRAP):
                    keys[0 if channel['topic'].endswith('/0') else 1].append(int(msg.device_ns))
    return {c: sorted(v) for c, v in keys.items()}


def packet_clock(index):
    eyes = {0: [], 1: []}
    with Path(index).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                eyes[int(row['camera'])].append((int(row['device_ns']), float(row['time_s'])))
    return {c: sorted(v) for c, v in eyes.items()}


def losses(clock, keyframes):
    """Per camera: [{lossDeviceNs, lossTimeS, gapMs, missingFrames, untilDeviceNs}] - the interval from the last
    good exposure before the gap to the next keyframe (exclusive; None: no keyframe until the end)."""
    out = {}
    for cam, rows in clock.items():
        ns = np.asarray([r[0] for r in rows], np.int64)
        if ns.size < 3:
            out[cam] = []
            continue
        period = float(np.median(np.diff(ns)))
        keys = np.asarray(keyframes.get(cam) or [], np.int64)
        events = []
        for i in np.flatnonzero(np.diff(ns) > LOSS_FACTOR * period):
            after = int(ns[i + 1])
            k = keys[keys >= after]
            events.append(dict(lossDeviceNs=int(ns[i]) + int(round(period)), lossTimeS=round(rows[i][1] + period / 1e9, 4),
                               gapMs=round((after - int(ns[i])) / 1e6, 1),
                               missingFrames=int(round((after - int(ns[i])) / period)) - 1,
                               untilDeviceNs=int(k[0]) if k.size else None, lastGoodDeviceNs=int(ns[i])))
        out[cam] = events
    return out


def write_sidecar(session):
    """Scan and write derived/camera-keyframes.json (keyframes + loss events). Returns the payload."""
    from ego_capture.hevc_frames import packet_index
    session = Path(session)
    index = packet_index(session)
    keyframes = scan_keyframes(session)
    payload = dict(schema=SCHEMA, packetIndex=str(index), lossFactor=LOSS_FACTOR,
                   note='keyframe = packet with an IRAP NAL (types 16-21); sidecar of camera-packets.jsonl, which '
                        'is left unchanged (the 01 images port fingerprints it)',
                   keyframes={str(c): v for c, v in keyframes.items()},
                   losses={str(c): v for c, v in losses(packet_clock(index), keyframes).items()})
    path = session / FILE
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, separators=(',', ':')), encoding='utf-8')
    os.replace(tmp, path)
    return payload


def read_sidecar(session):
    path = Path(session) / FILE
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


EYES = (('0', 'left_device_ns', 'left'), ('1', 'right_device_ns', 'right'))


def unusable_frames(frames, sidecar):
    """{'left': [...], 'right': [...]} of delivery grid frames (index, time_s, reason, lossTimeS) that are missing
    for that camera or lie between a packet loss and the next keyframe of that camera."""
    out = {}
    for cam, field, eye in EYES:
        events = (sidecar.get('losses') or {}).get(cam) or []
        rows = []
        for i, frame in enumerate(frames):
            ns = frame.get(field)
            if ns is None:
                rows.append(dict(index=i, time_s=frame.get('time_s'), reason='missing_exposure'))
                continue
            ns = int(ns)
            hit = next((e for e in events if e['lastGoodDeviceNs'] < ns and
                        (e['untilDeviceNs'] is None or ns < e['untilDeviceNs'])), None)
            if hit:
                rows.append(dict(index=i, time_s=frame.get('time_s'), reason=REASON, lossTimeS=hit['lossTimeS'],
                                 lossDeviceNs=hit['lossDeviceNs']))
        out[eye] = rows
    return out


def image_quality(manifest, session):
    """The delivery's optional imageQuality block, or None when the recording has no keyframe sidecar."""
    sidecar = read_sidecar(session)
    if sidecar is None or (manifest.get('sampling') or {}).get('gridSource') != 'full_rate_packets':
        return None
    frames = manifest['sampling']['frames']
    bad = unusable_frames(frames, sidecar)
    return dict(schema='ego-01-image-quality-v1', source=FILE, reason=REASON,
                note='display / annotation only; excluded from deliverySha256 and every port fingerprint',
                unusableFrames=bad, unusableCount={k: len(v) for k, v in bad.items()}, frameCount=len(frames),
                packetLosses=segment_losses(frames, sidecar))


def segment_losses(frames, sidecar):
    """Per eye, the losses whose gap lies inside the segment: a lost exposure that is followed directly by a
    keyframe leaves no unusable grid frame (grid v2 simply has no frame there), so it is listed here."""
    out = {}
    for cam, field, eye in EYES:
        stamps = [int(f[field]) for f in frames if f.get(field) is not None]
        if not stamps:
            out[eye] = []
            continue
        lo, hi = min(stamps), max(stamps)
        out[eye] = [dict(lossTimeS=e['lossTimeS'], lossDeviceNs=e['lossDeviceNs'], missingFrames=e['missingFrames'],
                         gapMs=e['gapMs'], untilDeviceNs=e['untilDeviceNs'])
                    for e in (sidecar.get('losses') or {}).get(cam) or [] if lo <= e['lossDeviceNs'] <= hi]
    return out
