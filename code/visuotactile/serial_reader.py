"""Serial stream reader for the QNBot Vetra Glove Pro."""
from __future__ import annotations

from collections.abc import Iterator
from typing import BinaryIO

import serial
from serial.tools import list_ports

from .protocol import GLOVE_FRAME_SIZE, GloveDecoder


GLOVE_VID = 0x0483
GLOVE_PID = 0x5739


def find_glove_port() -> str | None:
    """Return the first matching USB CDC port, if one is present."""
    for port in list_ports.comports():
        if port.vid == GLOVE_VID and port.pid == GLOVE_PID:
            return port.device
    return None


class QNBotSerialReader:
    """Read and frame a continuous QNBot byte stream."""

    def __init__(self, port: str | None = None, baudrate: int = 115200,
                 timeout: float = 0.1) -> None:
        self.port = port or find_glove_port()
        if not self.port:
            raise RuntimeError('No QNBot glove port found; pass --port COMx')
        self.baudrate = baudrate
        self.timeout = timeout
        self.serial: serial.Serial | None = None
        self.decoder = GloveDecoder()

    def __enter__(self) -> 'QNBotSerialReader':
        self.open()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def open(self) -> None:
        if self.serial is None:
            self.serial = serial.Serial(self.port, self.baudrate, timeout=self.timeout)

    def close(self) -> None:
        if self.serial is not None:
            self.serial.close()
            self.serial = None

    def frames(self, chunk_size: int = GLOVE_FRAME_SIZE) -> Iterator[bytes]:
        """Yield validated frames while handling partial and combined reads."""
        if self.serial is None:
            self.open()
        assert self.serial is not None
        while True:
            chunk = self.serial.read(max(1, chunk_size))
            if not chunk:
                continue
            for frame, _ in self.decoder.feed(chunk):
                yield frame


# Kept as a small protocol for tests and alternative serial backends.
def read_frames(stream: BinaryIO, chunk_size: int = GLOVE_FRAME_SIZE) -> Iterator[bytes]:
    """Yield frames from any binary stream using the same sticky-buffer parser."""
    decoder = GloveDecoder()
    while True:
        chunk = stream.read(max(1, chunk_size))
        if not chunk:
            return
        for frame, _ in decoder.feed(chunk):
            yield frame
