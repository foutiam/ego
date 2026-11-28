import csv
import hashlib
import json
from pathlib import Path
import random
import struct
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from visuotactile.protocol import GloveDecoder, decode_frame, glove_side, glove_analysis_view
from visuotactile.matrixhand_protocol import blocks, crc16
from transparent_capture.glove_stream import parse_glove_stream, pressure_series
from ego_capture.recorded_tactile import _packet_at

WIRE = (ROOT / 'tests/fixtures/matrixhand_qn_fabric.bin').read_bytes()


def test_live_golden_preserves_pressure_emf_and_original_wire():
    decoder = GloveDecoder()
    frames = decoder.feed(WIRE)
    assert decoder.good == 4 and decoder.bad == 0
    assert b''.join(raw for raw, _ in frames) == WIRE
    raw, end = frames[0]
    assert end == 593 and glove_side(raw) == 'left'
    decoded = decode_frame(raw)
    np.testing.assert_array_equal(decoded['pressure'].ravel(), np.frombuffer(raw[32:492], dtype=np.uint8))
    assert decoded['emf']['valid_mask'] == 31
    assert decoded['emf']['fingers'][0]['position_mm']['x'] == 45.71
    view = glove_analysis_view(raw)
    assert len(view) == 548 and view[466:546] == raw[494:574]
    assert len(blocks(raw)[4]) == 97


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_arbitrary_read_boundaries_and_initial_partial_frame(seed):
    rng = random.Random(seed)
    data = WIRE[100:]
    decoder, frames, offset = GloveDecoder(), [], 0
    while offset < len(data):
        count = rng.randint(1, 700)
        frames.extend(decoder.feed(data[offset:offset + count])); offset += count
    assert [end for _, end in frames] == [1086, 1679, 2272]
    assert b''.join(raw for raw, _ in frames) == WIRE[593:]


def test_crc_corruption_is_rejected_and_next_frame_recovered():
    bad = bytearray(WIRE[:593]); bad[50] ^= 1
    decoder = GloveDecoder()
    frames = decoder.feed(bytes(bad) + WIRE[593:1186])
    assert len(frames) == 1 and decoder.bad >= 1
    assert frames[0] == (WIRE[593:1186], 1186)


def test_valid_crc_does_not_hide_invalid_blocks():
    raw = bytearray(WIRE[:593]); struct.pack_into('<H', raw, 30, 461)
    struct.pack_into('<H', raw, 591, crc16(raw[:-2]))
    with pytest.raises(ValueError):
        blocks(bytes(raw))


def test_recorded_native_stream_replays_with_exact_completion_timestamps(tmp_path):
    blob = WIRE[100:]
    (tmp_path / 'glove.bin').write_bytes(blob)
    (tmp_path / 'metadata.json').write_text(json.dumps({'glove_wire_protocol': 'matrixhand_v1'}))
    cuts = [0, 400, 1100, len(blob)]
    with (tmp_path / 'glove-reads.csv').open('w') as stream:
        writer = csv.writer(stream); writer.writerow(['host_ns','host_mono_ns','offset','length'])
        for index, (start, end) in enumerate(zip(cuts, cuts[1:])):
            writer.writerow([1_000_000_000 + index * 10_000_000, 2_000_000_000 + index * 10_000_000, start, end - start])
    report = parse_glove_stream(tmp_path)
    series = pressure_series(tmp_path)
    assert report.accepted == series.accepted == 3 and report.frame_size == 593
    assert series.host_mono_ns == [2_010_000_000, 2_020_000_000, 2_020_000_000]
    assert report.frames[0].offset == 493
    assert report.frames[0].frame_sha256 == hashlib.sha256(WIRE[593:1186]).hexdigest()
    assert report.reads_reconciliation['sum_length_matches_file_bytes']
    stamp, frame = _packet_at(tmp_path, 2_010_000_000)
    assert stamp == 2_010_000_000 and frame == WIRE[593:1186]


def test_legacy_548_byte_protocol_still_decodes():
    legacy = glove_analysis_view(WIRE[:593])
    decoder = GloveDecoder()
    assert decoder.feed(legacy[:13]) == []
    result = decoder.feed(legacy[13:] + legacy)
    assert result == [(legacy, 548), (legacy, 1096)]
    assert decode_frame(legacy)['emf']['valid_mask'] == 31
