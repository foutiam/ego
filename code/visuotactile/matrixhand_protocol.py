"""MatrixHand v1 QN/fabric stream, verified against SDK 1.0.1 and live frames.

Only the observed QN fabric product is admitted (460 pressure slots, 97-byte
QN block). This is raw acquisition, not the vendor's calibrated skeleton solver.
Original envelopes, device ticks and the QN extension remain in glove.bin.
"""
from functools import lru_cache
import struct

PREFIX = b'\xa5\x5a\x01\xfd\xfe'
MAX_FRAME = 8192


def crc16(data):
    value = 0xffff
    for byte in data:
        value ^= byte
        for _ in range(8):
            value = (value >> 1) ^ (0xa001 if value & 1 else 0)
    return value


@lru_cache(maxsize=256)
def blocks(raw: bytes):
    if not raw.startswith(PREFIX) or not 22 <= len(raw) <= MAX_FRAME:
        raise ValueError('MatrixHand envelope/header invalid')
    if struct.unpack_from('<H', raw, 5)[0] + 2 != len(raw):
        raise ValueError('MatrixHand length mismatch')
    if crc16(raw[:-2]) != struct.unpack_from('<H', raw, len(raw) - 2)[0]:
        raise ValueError('MatrixHand CRC16 mismatch')
    # Board event type=2, domain=3, command=3; payload version/status=0.
    if raw[7] != 2 or raw[12:16] != b'\x03\x03\x00\x00':
        raise ValueError('MatrixHand packet is not a sensor stream')
    bitmap = struct.unpack_from('<I', raw, 16)[0]
    offset, result = 20, {}
    for bit in range(32):
        if not bitmap & (1 << bit):
            continue
        if offset + 2 > len(raw) - 2:
            raise ValueError('MatrixHand truncated block length')
        size = struct.unpack_from('<H', raw, offset)[0]
        offset += 2
        if offset + size > len(raw) - 2:
            raise ValueError('MatrixHand truncated block')
        result[bit] = raw[offset:offset + size]
        offset += size
    if offset != len(raw) - 2:
        raise ValueError('MatrixHand trailing payload bytes')
    if len(result.get(1, b'')) != 460 or len(result.get(4, b'')) != 97:
        raise ValueError('仅支持已验证的 MatrixHand QN 织物手套（460 压感槽位 + 97 字节 QN 数据）')
    if 0 in result and len(result[0]) != 8:
        raise ValueError('MatrixHand device tick block length invalid')
    if result[4][9] not in (0, 1):
        raise ValueError('MatrixHand unknown hand side')
    return result


def analysis_view(raw):
    """Legacy-layout analysis view, never substituted for the recorded wire bytes.

Pressure indices and the first 80 QN bytes retain their original values. This
lets existing contact/probe code address pressure at 6..465. The 548-byte result
is explicitly a derived representation; its checksum is not the wire CRC.
"""
    parts = blocks(bytes(raw))
    view = bytearray(b'\xa5\x5a\x01\x22\x02\x71' + parts[1] + parts[4][:80])
    view.extend(struct.pack('<H', sum(view) & 0xffff))
    return bytes(view)
