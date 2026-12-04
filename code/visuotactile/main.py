"""Command-line monitor for the QNBot Vetra Glove Pro."""
from __future__ import annotations

import argparse
import time

import numpy as np

from .protocol import decode_frame
from .serial_reader import QNBotSerialReader, find_glove_port


HAND_SIDE = {0: 'right', 1: 'left'}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Monitor raw QNBot glove frames')
    parser.add_argument('--port', help='serial port, for example COM7; auto-detect by default')
    parser.add_argument('--every', type=int, default=0,
                        help='print the pressure grid every N frames (0 disables it)')
    parser.add_argument('--save-pressure', metavar='PATH',
                        help='save the most recent pressure grid to this .npy path')
    return parser


def _print_frame(decoded: dict[str, object], frame_rate: float, dropped: int) -> None:
    emf = decoded['emf']
    assert isinstance(emf, dict)
    side = HAND_SIDE.get(int(emf['hand_side']), f'unknown({emf["hand_side"]})')
    fingers = []
    for index, finger in enumerate(emf['fingers']):
        valid = bool(finger['valid'])
        if valid:
            position = finger['position_mm']
            xyz = ','.join(f'{position[axis]:.1f}' for axis in ('x', 'y', 'z'))
            fingers.append(f'F{index} valid xyz=({xyz})')
        else:
            fingers.append(f'F{index} invalid')
    print(f'rate={frame_rate:6.1f}Hz dropped={dropped} side={side} '
          f'stream={emf["stream_sequence"]} frame={emf["frame_sequence"]} '
          + ' | '.join(fingers), flush=True)


def run(args: argparse.Namespace) -> None:
    port = args.port or find_glove_port()
    if not port:
        raise SystemExit('No QNBot glove port found; pass --port COMx')
    print(f'Listening on {port}; press Ctrl+C to stop.', flush=True)
    previous_sequence: int | None = None
    received = 0
    dropped = 0
    started = time.monotonic()
    with QNBotSerialReader(port=port) as reader:
        try:
            for frame in reader.frames():
                decoded = decode_frame(frame)
                received += 1
                stream_sequence = int(decoded['emf']['stream_sequence'])
                if previous_sequence is not None and stream_sequence > previous_sequence + 1:
                    dropped += stream_sequence - previous_sequence - 1
                previous_sequence = stream_sequence
                elapsed = max(time.monotonic() - started, 1e-9)
                _print_frame(decoded, received / elapsed, dropped)
                if args.every and received % args.every == 0:
                    pressure = decoded['pressure']
                    assert isinstance(pressure, np.ndarray)
                    if args.save_pressure:
                        np.save(args.save_pressure, pressure)
                    else:
                        print(pressure, flush=True)
        except KeyboardInterrupt:
            print(f'\nStopped after {received} frames; dropped={dropped}.', flush=True)


def main() -> None:
    run(_parser().parse_args())


if __name__ == '__main__':
    main()
