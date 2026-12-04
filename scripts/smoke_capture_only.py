"""Exercise CPU capture, QC and the public 01 handoff with generated video and glove packets."""
from __future__ import annotations

import argparse
from fractions import Fraction
import importlib.util
import json
import os
from pathlib import Path
import struct
import sys
import time
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
VIEWER = ROOT / 'outputs' / 'toporetarget-human-pilot-20261026' / 'viewer'
for p in (ROOT / 'scripts', ROOT / 'code', VIEWER / 'compute', VIEWER / 'local-service'):
    sys.path.insert(0, str(p))
FPS = 30
COUNT = 60
END_S = 1.7


def pressure(side, i):
    from visuotactile.protocol import (CHECKSUM_OFFSET, EMF_OFFSET, GLOVE_DATA_TYPE, GLOVE_FRAME_SIZE,
                                       GLOVE_FRAME_TYPE, GLOVE_HEADER, GLOVE_LENGTH, PRESSURE_OFFSET)
    p = bytearray(GLOVE_FRAME_SIZE)
    p[:2] = GLOVE_HEADER
    p[2] = GLOVE_FRAME_TYPE
    struct.pack_into('<H', p, 3, GLOVE_LENGTH)
    p[5] = GLOVE_DATA_TYPE
    p[EMF_OFFSET + 9] = side
    p[PRESSURE_OFFSET:EMF_OFFSET] = bytes([40 if 15 < i < 42 else 3]) * (EMF_OFFSET - PRESSURE_OFFSET)
    struct.pack_into('<H', p, CHECKSUM_OFFSET, sum(p[:CHECKSUM_OFFSET]) & 0xffff)
    return bytes(p)


def generated_camera(eye):
    import av
    import numpy as np
    ctx = av.CodecContext.create('libx265', 'w')
    ctx.width, ctx.height = 160, 96
    ctx.pix_fmt = 'yuv420p'
    ctx.time_base, ctx.framerate = Fraction(1, FPS), Fraction(FPS, 1)
    ctx.options = {'preset': 'ultrafast', 'x265-params': 'bframes=0:keyint=15:pools=1:frame-threads=1:log-level=error'}
    for i in range(COUNT):
        pixels = np.full((96, 160, 3), 85, np.uint8)
        pixels[::6, :, 0] = 150
        x = 52 + i // 6 - eye * 6
        pixels[20:71, x:x+36] = [195, 86, 32]
        frame = av.VideoFrame.from_ndarray(pixels, format='rgb24')
        frame.pts = i
        frame.time_base = Fraction(1, FPS)
        for packet in ctx.encode(frame):
            yield packet.pts, bytes(packet)
    for packet in ctx.encode():
        yield packet.pts, bytes(packet)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'local-data' / 'capture-smoke',
                        help='Parent directory for a new, separate synthetic workspace')
    args = parser.parse_args(argv)
    if importlib.util.find_spec('torch') is not None:
        parser.error('Use the ego-capture environment without PyTorch for this check')
    workspace = args.output.resolve() / ('synthetic-' + uuid4().hex[:8])
    workspace.mkdir(parents=True)
    os.environ['EGO_CODE_ROOT'] = str(ROOT)
    os.environ['EGO_DATA_WORKSPACE'] = str(workspace)
    import data_root
    from ego_capture import application
    from ego_capture.seeker_import import wire_packet
    from visuotactile.pipeline import process_session
    from visuotactile.storage import Session, dump_json
    from visuotactile.skeleton_stream import NODE_NAMES, skeleton_record
    from workflow_alignment import prepare_recording_world
    from workflow_delivery import write_delivery
    from workflow_segments import Segments, register

    assert data_root.data_workspace().resolve() == workspace
    out = data_root.root()
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / 'capture/configs/capture_config.json.example').read_text(encoding='utf-8'))
    cfg['minimum_free_bytes'] = 0
    t = time.perf_counter()
    live = Session(out, dict(name='Synthetic dual-hand replay', object_id='synthetic-box', scene='synthetic',
                             split='test', glove_sides=['left', 'right'], recording_world={'origin': 'camera'}), cfg, enforce_recording_limits=False)
    live.metadata['evidence'] = 'synthetic'
    a = [dict(generated_camera(eye)) for eye in range(2)]
    assert all(len(s) == COUNT for s in a)
    camera_type = {str(10 + eye): dict(topic=f'/seeker/encoded/{eye}', encoding='protobuf',
                                       schema='foxglove.CompressedVideo', schema_encoding='protobuf',
                                       source_frame_id=f'synthetic-eye-{eye}', schema_data='') for eye in range(2)}
    dump_json(live.path / 'channels.json', camera_type)
    intr = dict(width=160, height=96, fx=128., fy=128., cx=79.5, cy=47.5,
                K=[128., 0., 79.5, 0., 128., 47.5, 0., 0., 1.], D=[0., 0., 0., 0.],
                distortion_model='kannala_brandt')
    dump_json(live.path / 'calibration.json',
              dict(schema='synthetic-camera-calibration-v1',
                   reported={f'/ego/camera/{eye}/intrinsics': dict(intr, frame_id=f'cam{eye}') for eye in range(2)},
                   reported_transforms={'/ego/camera/1/extrinsics': dict(parent_frame_id='cam0', child_frame_id='cam1',
                                                                          translation=[.062, 0., 0.],
                                                                          rotation=[0., 0., 0., 1.])},
                   touch_offsets=cfg['contact_byte_offsets'],
                   touch_baseline=[3 for _ in cfg['contact_byte_offsets']]))
    for i in range(COUNT):
        delta = round(i / FPS * 10**9)
        host, mono = live.start_ns + delta, live.start_mono_ns + delta
        for eye in range(2):
            packet = wire_packet(eye, i, host, f'synthetic-eye-{eye}'.encode(), a[eye][i])
            live.raw('camera', packet, host, mono + eye * 1000)
        live.raw('glove', pressure(1, i), host, mono)
        live.raw('glove_right', pressure(0, i), host, mono)
        for side in ('left', 'right'):
            sign = 1 if side == 'left' else -1
            positions = [[0., 0., 0.]] + [[.005, sign * (.035 - .003 * j), .018 + .004 * (j % 4)]
                                         for j in range(24)]
            with_hand = dict(coordinate_frame='wrist_local', hand_side=side, names=NODE_NAMES,
                             positions_local=positions, orientations_local_xyzw=[[0., 0., 0., 1.]] * len(NODE_NAMES))
            live.skeleton(skeleton_record(with_hand, host_ns=host, host_mono_ns=mono,
                                          session_id=live.id, source='synthetic_fixture'))
    live.close('Synthetic fixture')
    live.metadata['duration_s'] = COUNT/FPS
    dump_json(live.path / 'metadata.json', live.metadata)
    record_s = time.perf_counter()-t
    t = time.perf_counter()
    print('Record', record_s, 's', len(a), 'eyes', COUNT, 'per eye and glove', flush=True)
    qc = process_session(live.path, cfg, progress=lambda msg: print('QC', msg, flush=True), infer_pose=False)
    assert qc['stereo_pairs_paired'] > 0, qc
    assert qc['glove_valid_frames'] > 0 and qc['glove_right_valid_frames'] > 0, qc
    data_view = data_root.viewer_data()
    segs = Segments(viewer=data_view, project=ROOT, capture_root=out, standalone=True)
    prepare_recording_world(live.path, lambda msg: print('QC', msg, flush=True), segments=segs)
    qc_s = time.perf_counter()-t
    t = time.perf_counter()
    ref = register(live.id, 'synthetic-pick-place', .10, END_S, segments=segs, preview_root=ROOT)
    seg = segs.resolve(ref['clip'])
    manifest_path, manifest = write_delivery(seg.key, viewer=data_view, segments=segs, project=ROOT)
    ports = manifest.get('ports') or {}
    print('Delivery ports', {k: v.get('status') for k, v in ports.items()}, flush=True)
    assert ports['images']['status'] == 'ready' and ports['touch']['status'] == 'ready'
    assert ports['touchRight']['status'] == 'ready', ports
    assert ports['cameraObservations']['status'] == 'ready' and ports['handShape']['status'] == 'ready', manifest['missing']
    assert manifest['status'] in ('observations_ready', 'complete'), manifest['missing']
    assert manifest_path.is_file()
    assert 'torch' not in sys.modules
    print(json.dumps(dict(workspace=str(workspace), captureApplication=str(Path(application.__file__).name),
                          capturedVideoPerEye=COUNT, stereoPairs=qc['stereo_pairs_paired'],
                          leftTouch=qc['glove_valid_frames'], rightTouch=qc['glove_right_valid_frames'],
                          recordingS=round(record_s,3), qcS=round(qc_s,3), handoffS=round(time.perf_counter()-t,3),
                          deliveryFrames=manifest['sampling']['frameCount'],
                          outputHz=manifest['sampling']['contract']['outputHz'],
                          manifest=str(manifest_path), publication=manifest.get('status')), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
