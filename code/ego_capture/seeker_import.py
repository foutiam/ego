"""Read the native uncompressed ROS1 Seeker export and index original exposures."""
import binascii
import csv
import json
import struct
from collections import Counter

from visuotactile.protocol import field

MAGIC = b'\x89MCAP0\r\n'
TOPICS = {'/fisheye/left/video': 0, '/fisheye/right/video': 1}


def blob(buf, offset):
    length, = struct.unpack_from('<I', buf, offset)
    end = offset + 4 + length
    if end > len(buf):
        raise ValueError('MCAP 字段被截断')
    return buf[offset + 4:end], end


def records(stream):
    if stream.read(8) != MAGIC:
        raise ValueError('无效的 MCAP 文件头')
    while True:
        start = stream.read(8)
        if start == MAGIC and not stream.read(1):
            return
        header = start + stream.read(1)
        op, size = struct.unpack('<BQ', header)
        if size > 256 * 1024**2:
            raise ValueError('MCAP 记录长度超出本导入器支持范围')
        data = stream.read(size)
        if len(data) != size:
            raise ValueError('MCAP 记录被截断')
        if op != 6:
            yield op, data
            continue
        codec, offset = blob(data, 28)
        if codec:
            raise ValueError('暂不支持压缩的 Seeker MCAP')
        length, = struct.unpack_from('<Q', data, offset)
        offset += 8
        if len(data) != offset + length:
            raise ValueError('MCAP chunk 长度不符')
        while offset < len(data):
            kind, size = struct.unpack_from('<BQ', data, offset)
            offset += 9
            if offset + size > len(data):
                raise ValueError('MCAP chunk 内部记录被截断')
            yield kind, data[offset:offset + size]
            offset += size


def videos(head, inventory):
    for path in sorted(head.glob('*.mcap')):
        channels = {}
        with path.open('rb') as stream:
            for op, data in records(stream):
                if op == 12:
                    name, pos = blob(data, 0)
                    pos += 4
                    keys = []
                    while pos < len(data):
                        key, pos = blob(data, pos)
                        _, pos = blob(data, pos)
                        keys.append(key.decode())
                    inventory['metadata'][name.decode()] = keys
                if op == 4:
                    channel, = struct.unpack_from('<H', data)
                    topic, _ = blob(data, 4)
                    channels[channel] = topic.decode()
                if op != 5:
                    continue
                channel, sequence, _, published = struct.unpack_from('<HIQQ', data)
                topic = channels[channel]
                inventory['topics'][topic] += 1
                if not topic.startswith('/fisheye/') or not topic.endswith('/video'):
                    continue
                sec, ns = struct.unpack_from('<II', data, 22)
                frame, pos = blob(data, 30)
                payload, pos = blob(data, pos)
                codec, end = blob(data, pos)
                if end != len(data) or codec.lower() not in (b'h265', b'hevc'):
                    raise ValueError('不支持的 Seeker 视频载荷')
                yield topic, sequence, sec * 10**9 + ns, published, frame, payload


def wire_packet(camera, sequence, ns, frame, video):
    stamp = field(1, ns // 10**9) + field(2, ns % 10**9)
    header = field(1, camera + 10) + field(2, sequence) + field(3, stamp)
    raw = bytes([len(header)]) + header + field(1, stamp) + field(2, frame) + field(3, video) + field(4, b'h265')
    raw += struct.pack('<H', binascii.crc_hqx(raw, 65535))
    encoded = bytearray()
    for run in raw.split(b'\0'):
        for offset in range(0, len(run) - 253, 254):
            encoded.append(255)
            encoded.extend(run[offset:offset + 254])
        tail = len(run) // 254 * 254
        encoded.append(len(run) - tail + 1)
        encoded.extend(run[tail:])
    encoded.append(0)
    return encoded


def convert(head, stage, meta, progress):
    """Use sensor-local exposure times. Wall-clock projection is provisional until QC verifies sync."""
    inventory = {'topics': Counter(), 'metadata': {}, 'exposures': {}}
    stats = inventory['exposures']
    offset_ns = int(meta['browser_time_origin_ms']) * 10**6
    start = int(meta['start_host_mono_ns'])
    channels = {}
    index = stage / 'camera-reads.csv'
    with (stage / 'camera.bin').open('xb') as output, index.open('x', newline='', encoding='utf8') as file:
        writer = csv.writer(file)
        writer.writerow(('host_ns','host_mono_ns','elapsed_s','offset','length','source_eye','source_index','ros_ns','mcap_publish_ns'))
        for topic, seq, ns, pub, frame, video in videos(head, inventory):
            row = stats.setdefault(topic, dict(count=0, firstNs=ns, lastNs=ns))
            row['count'] += 1
            row['lastNs'] = ns
            if topic not in TOPICS:
                continue
            cam = TOPICS[topic]
            channels[str(10 + cam)] = dict(topic=f'/seeker/encoded/{cam}', sourceTopic=topic,
                encoding='protobuf', schema='foxglove.CompressedVideo', schema_encoding='protobuf',
                source_frame_id=frame.decode(), schema_data='')
            pkt = wire_packet(cam, seq, ns, frame, video)
            mono = ns - offset_ns
            writer.writerow((ns, mono, f'{(mono-start)/1e9:.9f}', output.tell(), len(pkt), topic.split('/')[2],
                             row['count']-1, ns, pub))
            output.write(pkt)
    if len(channels) != 2:
        raise ValueError('缺少一个或两个前置双目视频流')
    (stage/'channels.json').write_text(json.dumps(channels, indent=2), encoding='utf8')
    return inventory
