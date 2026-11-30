"""Deliver only the latest JPEG to a recording-page camera preview."""
import time


def serve(handler, devices, role, *, overlay=False):
    handler.connection.settimeout(1.)
    previous = None
    last_write = time.monotonic()
    try:
        handler.send_response(200)
        handler.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
        handler.send_header('Cache-Control', 'no-store')
        handler.send_header('X-Accel-Buffering', 'no')
        handler.end_headers()
        while not devices.stop.is_set():
            image = (devices.next_preview(role, previous, overlay=overlay) if isinstance(role, int)
                     else next_exo(devices, role, previous))
            if image is None:
                if time.monotonic() - last_write > 3:
                    return
                continue
            header = b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n' % len(image)
            handler.wfile.write(header + image + b'\r\n')
            previous = image
            last_write = time.monotonic()
    except (ConnectionError, TimeoutError):
        pass
    finally:
        handler.close_connection = True


def next_exo(devices, role, previous):
    with devices.lock:
        feed = devices.exo.feeds.get(role) if devices.state['mode'] == 'live' else None
        image = feed.preview if feed else None
    if image and image[1] is not previous and time.monotonic_ns() - image[0] < 3_000_000_000:
        return image[1]
    devices.stop.wait(.025)
    return None
