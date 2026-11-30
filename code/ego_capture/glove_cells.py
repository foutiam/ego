"""Full glove pressure frames for the 01 touch port (owner 01): every valid QNBot frame's 23 x 20 grid, raw.

The recording processing (code/visuotactile/pipeline.py) keeps only the calibration touch_offsets (54 finger-site
bytes) in derived/glove_signals.npz; the palm was never delivered. This module adds, without touching that file:

  build(session)        -> <session>/derived/glove_cells.npz (schema ego-glove-cells-v2), one decode of glove.bin:
                           time_s (N,) float64, same clock as glove_signals.npz ((host_mono_ns - start_mono_ns) / 1e9,
                           i.e. recording_raw_time_s); valid (N,) bool (every stored frame passed the frame check);
                           cells (N, 23, 20) uint8 with cells[i, r, c] = frame byte 6 + 20 r + c (raw device count,
                           not baseline-subtracted; the index bend cells row 19 x cols 4-7 included); EMF of the same
                           frames (visuotactile.protocol.decode_emf): emf (N, 5, 3) float64 finger position mm,
                           emf_quaternion (N, 5, 4) float64 wxyz, emf_valid (N, 5) bool, emf_hand_side (N,) uint8,
                           emf_stream_sequence / emf_frame_sequence (N,) uint32; plus sourceSha256 (glove.bin),
                           badFrames (checksum failures, not stored), maxGapS and the content hashes below. It is only
                           written when its frames match glove_signals.npz one to one (same N and identical time_s); a
                           missing / bad frame is a gap in time_s, never a zero row.

Content hashes (independent of npz compression): cellsContentSha256 = sha256('ego-touch-cells-v1' | time_s float64 LE |
valid uint8 | cells uint8 C-order); emfContentSha256 = sha256('ego-hand-emf-v1' | time_s | valid | emf | emf_quaternion
float64 LE | emf_valid uint8 | emf_hand_side uint8 | emf_stream_sequence | emf_frame_sequence uint32 LE);
cells30ContentSha256 = sha256('ego-touch-cells30-v1' | gridTimeS | valid30 uint8 | receiptTimeS float64 (NaN as stored)
| cells30 uint8).
  build_segment_cells30(cells_path, grid_times, out)
                        -> 30 Hz per segment (schema ego-glove-cells30-v1): cells30 (F, 23, 20) uint8, valid30 (F,)
                           bool, receiptTimeS (F,) float64 (NaN when invalid), ageS (F,). Every grid time takes the
                           latest receipt at or before it, valid only if its age <= MAX_AGE_S (the 03 tactile rule,
                           workflow_capture_inputs.TACTILE_MAX_AGE_S); an invalid frame has cells30 = 0, which must not
                           be read as "no pressure".
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

SCHEMA = 'ego-glove-cells-v2'
SCHEMA30 = 'ego-glove-cells30-v1'
ROWS, COLS = 23, 20
PRESSURE_OFFSET = 6
MAX_AGE_S = .1
BYTE_OF_CELL = '6 + 20*r + c'


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def frame_cells(frame):
    """(23, 20) uint8 pressure grid of one validated glove frame (analysis view)."""
    data = np.frombuffer(bytes(frame), np.uint8)
    if len(data) < PRESSURE_OFFSET + ROWS * COLS:
        raise ValueError('glove frame too short for the 23x20 pressure grid')
    return data[PRESSURE_OFFSET:PRESSURE_OFFSET + ROWS * COLS].reshape(ROWS, COLS).copy()


def content_sha256(tag, *arrays):
    digest = hashlib.sha256(tag.encode('ascii'))
    for a in arrays:
        a = np.ascontiguousarray(a)
        digest.update(str(a.dtype.str).encode('ascii')); digest.update(str(a.shape).encode('ascii')); digest.update(a.tobytes())
    return digest.hexdigest()


def emf_arrays(frames_emf):
    """decode_emf dicts -> (emf (N,5,3) mm, quaternion (N,5,4) wxyz, valid (N,5), hand_side (N,), stream, frame seq)."""
    n = len(frames_emf)
    pos = np.full((n, 5, 3), np.nan); quat = np.full((n, 5, 4), np.nan); ok = np.zeros((n, 5), bool)
    side = np.zeros(n, np.uint8); stream = np.zeros(n, np.uint32); seq = np.zeros(n, np.uint32)
    for i, e in enumerate(frames_emf):
        for k, f in enumerate(e['fingers']):
            pos[i, k] = [f['position_mm'][a] for a in 'xyz']; quat[i, k] = [f['quaternion'][a] for a in 'wxyz']
            ok[i, k] = bool(f['valid'])
        side[i] = e['hand_side']; stream[i] = e['stream_sequence']; seq[i] = e['frame_sequence']
    return pos, quat, ok, side, stream, seq


def decode(session, *, with_emf=False, side='left', index_bytes=None):
    """Read validated pressure and EMF on the selected stream's receipt clock."""
    from visuotactile.pipeline import raw_reads
    from visuotactile.protocol import GloveDecoder, decode_emf, glove_analysis_view, glove_side
    session = Path(session)
    meta = json.loads((session / 'metadata.json').read_text(encoding='utf-8-sig'))
    origin = int(meta['start_mono_ns'])
    decoder = GloveDecoder(); times, cells, emf = [], [], []
    stream = 'glove_right' if side == 'right' else 'glove'
    for data, _host, mono in raw_reads(session, stream, index_bytes=index_bytes):
        for raw, _end in decoder.feed(data):
            if side == 'right' and glove_side(raw) != 'right':
                raise ValueError('右手串口录制包含非右手数据')
            view = glove_analysis_view(raw)
            cells.append(frame_cells(view))
            if with_emf:
                emf.append(decode_emf(view))
            times.append((mono - origin) / 1e9)
    out = (np.asarray(times, float), np.asarray(cells, np.uint8).reshape(-1, ROWS, COLS), int(decoder.bad))
    return out + (emf,) if with_emf else out


def check_against_signals(times, signals_path):
    """Refuse unless the frames match glove_signals.npz one to one (same count and identical time_s)."""
    with np.load(signals_path, allow_pickle=False) as z:
        reference = np.asarray(z['time_s'], float)
    if len(reference) != len(times):
        raise ValueError(f'glove_cells 帧数 {len(times)} 与 glove_signals {len(reference)} 不一致')
    if not np.array_equal(reference, np.asarray(times, float)):
        raise ValueError('glove_cells 的时间与 glove_signals 不逐帧一致')


def build(session, out=None, *, decoded=None, side='left'):
    """Publish the selected glove stream and return its summary."""
    session = Path(session)
    stream = 'glove_right' if side == 'right' else 'glove'
    got = decoded if decoded is not None else decode(session, with_emf=True, side=side)
    times, cells, bad = got[:3]
    emf = emf_arrays(got[3]) if len(got) > 3 and got[3] is not None else emf_arrays([])
    if len(got) > 3 and len(got[3]) != len(times):
        raise ValueError('EMF 帧数与压力帧数不一致')
    valid = np.ones(len(times), bool)
    check_against_signals(times, session / f'derived/{stream}_signals.npz')
    out = Path(out) if out else session / f'derived/{stream}_cells.npz'
    gaps = np.diff(times) if len(times) > 1 else np.zeros(0)
    source = session / f'{stream}.bin'
    has_emf = len(got) > 3 and got[3] is not None and len(got[3]) == len(times) and len(times) > 0
    summary = dict(schema=SCHEMA, frames=int(len(times)), badFrames=bad, byteOfCell=BYTE_OF_CELL, shape=[ROWS, COLS],
                   dtype='uint8', clock='recording_raw_time_s', maxGapS=round(float(gaps.max()), 6) if len(gaps) else None,
                   sourceSha256=sha256_file(source) if source.is_file() else None,
                   cellsContentSha256=content_sha256('ego-touch-cells-v1', times, valid.astype(np.uint8), cells),
                   emf=has_emf, emfContentSha256=content_sha256('ego-hand-emf-v1', times, valid.astype(np.uint8), emf[0], emf[1],
                                                                emf[2].astype(np.uint8), emf[3], emf[4], emf[5]) if has_emf else None)
    if side == 'right':
        summary['side'] = side
        summary['sourceReadsSha256'] = sha256_file(session / f'{stream}-reads.csv')
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + '.tmp.npz')
    extra = dict(emf=emf[0], emf_quaternion=emf[1], emf_valid=emf[2], emf_hand_side=emf[3], emf_stream_sequence=emf[4],
                 emf_frame_sequence=emf[5]) if has_emf else {}
    np.savez_compressed(tmp, time_s=times, valid=valid, cells=cells, schema=np.asarray(SCHEMA),
                        summary=np.asarray(json.dumps(summary)), **extra)
    os.replace(tmp, out)
    return dict(summary, path=str(out), sha256=sha256_file(out))


def resample30(times, cells, grid_times, max_age_s=MAX_AGE_S):
    """(cells30, valid30, receiptTimeS, ageS) on the grid: latest receipt at or before each grid time within max_age_s."""
    times = np.asarray(times, float); grid = np.asarray(grid_times, float)
    k = np.searchsorted(times, grid, side='right') - 1
    has = k >= 0
    receipt = np.where(has, times[np.clip(k, 0, max(len(times) - 1, 0))] if len(times) else np.nan, np.nan)
    age = grid - receipt
    valid = has & np.isfinite(age) & (age <= max_age_s)
    out = np.zeros((len(grid), ROWS, COLS), np.uint8)
    out[valid] = np.asarray(cells)[k[valid]]
    return out, valid, np.where(valid, receipt, np.nan), np.where(valid, age, np.nan)


def build_segment_cells30(cells_path, grid_times, out, *, max_age_s=MAX_AGE_S):
    """Write the 30 Hz per-segment file from a recording's glove_cells.npz; returns its summary."""
    cells_path = Path(cells_path); out = Path(out)
    with np.load(cells_path, allow_pickle=False) as z:
        times, cells = np.asarray(z['time_s'], float), np.asarray(z['cells'], np.uint8)
    c30, valid, receipt, age = resample30(times, cells, grid_times, max_age_s)
    grid = np.asarray(grid_times, float)
    summary = dict(schema=SCHEMA30, frames=int(len(c30)), validFrames=int(valid.sum()), maxAgeS=max_age_s,
                   sourceCellsSha256=sha256_file(cells_path), byteOfCell=BYTE_OF_CELL, shape=[ROWS, COLS], dtype='uint8',
                   cells30ContentSha256=content_sha256('ego-touch-cells30-v1', grid, valid.astype(np.uint8), receipt, c30))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + '.tmp.npz')
    np.savez_compressed(tmp, cells30=c30, valid30=valid, receiptTimeS=receipt, ageS=age,
                        gridTimeS=np.asarray(grid_times, float), schema=np.asarray(SCHEMA30),
                        summary=np.asarray(json.dumps(summary)))
    os.replace(tmp, out)
    return dict(summary, path=str(out), sha256=sha256_file(out))


def read_summary(path):
    with np.load(path, allow_pickle=False) as z:
        return json.loads(str(z['summary'])), np.asarray(z['time_s'], float) if 'time_s' in z.files else None
