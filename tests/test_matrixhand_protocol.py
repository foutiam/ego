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



@pytest.mark.parametrize('right_wire', ['qnbot', 'matrixhand'])
def test_review_normalizes_each_glove_on_its_own_receipt_clock(tmp_path, right_wire):
    from ego_capture.recorded_tactile import review_touch_curves

    origin = 2_000_000_000
    meta = dict(start_mono_ns=origin, glove_sides=['left', 'right'],
                glove_wire_protocol='matrixhand_v1')
    (tmp_path / 'metadata.json').write_text(json.dumps(meta))
    left = [raw for raw, _ in GloveDecoder().feed(WIRE)]
    right = []
    for index, raw in enumerate(left):
        if right_wire == 'matrixhand':
            frame = bytearray(raw)
            frame[494 + 9] = 0
            frame[32] = index * 20
            struct.pack_into('<H', frame, len(frame) - 2, crc16(frame[:-2]))
        else:
            frame = bytearray(glove_analysis_view(raw))
            frame[466 + 9] = 0
            frame[6] = index * 20
            struct.pack_into('<H', frame, 546, sum(frame[:546]) & 0xffff)
        assert glove_side(frame) == 'right'
        right.append(frame)

    for name, frames, start in [('glove', left, .1), ('glove_right', right, .3)]:
        (tmp_path / f'{name}.bin').write_bytes(b''.join(frames))
        with (tmp_path / f'{name}-reads.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['host_ns', 'host_mono_ns', 'offset', 'length'])
            for index, frame in enumerate(frames):
                stamp = origin + round((start + index*.01) * 1e9)
                writer.writerow([stamp, stamp, index*len(frame), len(frame)])

    curves = {curve['hand']: curve for curve in review_touch_curves(tmp_path, meta, {})}
    assert set(curves) == {'left', 'right'}
    assert [t for t, _ in curves['left']['samples']] == [.1, .11, .12, .13]
    assert [t for t, _ in curves['right']['samples']] == [.3, .31, .32, .33]
    assert curves['right']['channels'] == 460
    levels = [level for _, level in curves['right']['samples']]
    assert all(0 <= level <= 100 for level in levels) and max(levels) == 100

    (tmp_path / 'glove.bin').unlink()
    assert [curve['hand'] for curve in review_touch_curves(tmp_path, meta, {})] == ['right']
    (tmp_path / 'glove_right-reads.csv').unlink()
    assert review_touch_curves(tmp_path, meta, {}) == []


def test_station_import_preserves_matrixhand_and_world_streams(tmp_path, monkeypatch):
    import time
    from ego_capture.application import Application
    from ego_capture.recorded_tactile import pressure_at
    from visuotactile.pipeline import process_session

    monkeypatch.syspath_prepend(str(ROOT / 'scripts'))
    config = tmp_path / 'capture.json'
    config.write_bytes((ROOT / 'configs/ego-capture.example.json').read_bytes())
    app = Application(config, standalone=True, connect_devices=False)
    try:
        folder = app.inbox / 'matrixhand-fixture'
        folder.mkdir()
        camera = b'camera index fixture'
        for name, data in [('camera', camera), ('glove', WIRE)]:
            (folder / (name + '.bin')).write_bytes(data)
            (folder / (name + '-reads.csv')).write_text(
                'host_ns,host_mono_ns,elapsed_s,offset,length\n'
                f'1000000000,2000000000,0,0,{len(data)}\n', encoding='utf-8')
        meta = dict(session_id=folder.name, format_version=1, status='saved', duration_s=.1,
                    start_host_ns=1000000000, start_mono_ns=2000000000,
                    raw_bytes=len(camera) + len(WIRE), glove_sides=['left'],
                    glove_wire_protocol='matrixhand_v1')
        calibration = dict(touch_offsets=[6, 465], touch_channel_labels=[], touch_baseline=[0, 0],
                           touch_channel_map_source='new_glove_unverified')
        for name, entry in [('metadata', meta), ('annotations', {}), ('calibration', calibration), ('channels', {})]:
            (folder / (name + '.json')).write_text(json.dumps(entry), encoding='utf-8')
        world_files = ('world_hand.jsonl', 'world-space-config.json', 'ego_world_pose.jsonl',
                       'ego-world-calibration.json', 'ego_world_orientation.jsonl', 'ego-imu-calibration.json',
                       'recording-world-anchor.json', 'recording-world.jsonl')
        for name in world_files:
            (folder / name).write_text(json.dumps({'fixture': name}) + '\n', encoding='utf-8')

        job = app.import_recording(folder.name)
        deadline = time.monotonic() + 10
        while job['status'] == 'running' and time.monotonic() < deadline:
            time.sleep(.01)
        assert job['status'] == 'complete', job
        saved = app.root / 'sessions' / folder.name
        for name in ('glove.bin', 'glove-reads.csv', *world_files):
            assert (saved / name).read_bytes() == (folder / name).read_bytes()
        report = parse_glove_stream(saved)
        assert report.accepted == 4 and report.frame_size == 593
        replay = pressure_at(saved, meta['start_mono_ns'], 0)
        np.testing.assert_array_equal(replay['grid'], decode_frame(WIRE[-593:])['pressure'])

        receiver = dict(app.config, contact_byte_offsets=[100], contact_channel_map=['thumb'])
        quality = process_session(saved, receiver, infer_pose=False)
        assert quality['glove_valid_frames'] == 4 and quality['baseline_source'] == 'captured_rest_calibration'
        with np.load(saved / 'derived/glove_signals.npz', allow_pickle=False) as signals:
            np.testing.assert_array_equal(signals['byte_offsets'], [6, 465])
            expected = [glove_analysis_view(raw) for raw, _ in GloveDecoder().feed(WIRE)]
            np.testing.assert_array_equal(signals['raw_values'], [[r[6], r[465]] for r in expected])
            assert signals['channel_labels'].size == 0
            assert signals['channel_map_source'].item() == 'new_glove_unverified'
    finally:
        app.devices.close()
