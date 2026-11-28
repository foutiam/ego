"""Read back a real recording; validate raw glove bytes, both eyes and EXO video."""
import argparse
import json
from pathlib import Path
import sys

import av

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from transparent_capture.glove_stream import parse_glove_stream, pressure_series
from visuotactile.protocol import VisioDecoder, protobuf, first
from visuotactile.devices import VideoDecoder


def verify(folder):
    meta = json.loads((folder / 'metadata.json').read_text())
    report = parse_glove_stream(folder, include_frames=False)
    series = pressure_series(folder)
    parser = VisioDecoder()
    parser.channels = {int(k): v for k, v in json.loads((folder / 'channels.json').read_text()).items()}
    decoders, counts, shapes = [VideoDecoder(), VideoDecoder()], [0, 0], [None, None]
    packets = [0, 0]
    with (folder / 'camera.bin').open('rb') as raw:
        while chunk := raw.read(65536):
            for msg in parser.feed(chunk):
                channel = parser.channels.get(msg.stream_id, {})
                if channel.get('schema') != 'foxglove.CompressedVideo':
                    continue
                eye = 0 if channel['topic'].endswith('/0') else 1
                packets[eye] += 1
                for frame in decoders[eye].decode(first(protobuf(msg.payload), 3, b''), msg.device_ns):
                    counts[eye] += 1
                    shapes[eye] = [frame.width, frame.height]
    pts, exo_shape = [], None
    with av.open(str(folder / 'exo-live/exo1-live.mp4')) as container:
        for frame in container.decode(video=0):
            pts.append(float(frame.pts * frame.time_base))
            exo_shape = [frame.width, frame.height]
    ordered = all(b > a for a, b in zip(pts, pts[1:]))
    reconciled = report.reads_reconciliation.get('sum_length_matches_file_bytes', False)
    # A preview or one decoded frame is not a stable recording. These thresholds
    # apply to this station's nominal 30 Hz stereo and 120 Hz glove smoke check.
    stereo_rates = [n / meta['duration_s'] for n in counts]
    enough_stereo = all(hz >= 20 for hz in stereo_rates)
    return dict(session_id=folder.name, duration_s=meta['duration_s'],
                camera_frames=counts, camera_shapes=shapes, camera_video_packets=packets,
                camera_decoded_hz=stereo_rates, camera_invalid_or_partial=parser.bad,
                glove_frames=report.accepted, glove_rejected=report.rejected,
                glove_wire_frame_bytes=report.frame_size, glove_grid_shape=list(series.grids.shape),
                glove_reads_reconciled=reconciled, exo_frames=len(pts), exo_shape=exo_shape,
                exo_effective_hz=(len(pts) - 1) / (pts[-1] - pts[0]) if len(pts) > 1 and ordered else None,
                exo_timestamps_monotonic=ordered,
                passed=enough_stereo and report.accepted > 0 and report.rejected == 0 and reconciled and len(pts) > 1 and ordered,
                calibration_note='Connectivity and file decoding only; spatial/temporal calibration not verified')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = verify(args.session)
    text = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    if args.output:
        args.output.write_text(text, encoding='utf-8')
    print(text)
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
