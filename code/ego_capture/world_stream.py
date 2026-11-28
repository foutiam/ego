"""Latest-only local SSE delivery. No per-client pose queue or replay backlog."""
import json
import socket
import time


def serve(handler, world):
    handler.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    handler.connection.settimeout(.5)
    handler.send_response(200)
    handler.send_header('Content-Type', 'text/event-stream; charset=utf-8')
    handler.send_header('Cache-Control', 'no-store')
    handler.send_header('X-Accel-Buffering', 'no')
    handler.end_headers()
    try:
        handler.wfile.write(b'retry: 500\n\n')
        handler.wfile.flush()
        while not world.app.devices.stop.is_set():
            started = time.monotonic()
            state = world.snapshot(live=True)
            handler.wfile.write(('data: '+json.dumps(state, ensure_ascii=False, allow_nan=False,
                                                   separators=(',', ':'))+'\n\n').encode())
            handler.wfile.flush()
            # 120 Hz maximum, always take the newest state after a slow write.
            world.app.devices.stop.wait(max(0., 1/120-(time.monotonic()-started)))
    except (BrokenPipeError, ConnectionResetError, TimeoutError):
        pass
    finally:
        handler.close_connection = True
