"""Phone / iPad page for the sync QR clock and the calibration board (2026-11-30), openable without recording.

Exposure: only the read-only QR listener of scripts/serve_ego_qr_clock.py (qr_display.response: /, /qr-timecode.html,
/qr-timecode.js, /qr-renderer.js, /qr-clock, /qr-board.png) is bound to the station's private LAN IPv4 address. 8793
itself stays on 127.0.0.1; no capture or workflow API is reachable from the LAN. Started on demand from the capture
page (POST /api/phone-page/start) inside the 8793 process, or reused when 8793 was started with --qr-bind / a standalone
serve_ego_qr_clock.py already answers on that address. Board / QR mode links: ?mode=board, ?mode=qr (qr-timecode.js)."""
import ipaddress
import json
import socket
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

PORT = 8765
_LOCK = threading.Lock()


def _usable(address):
    try:
        ip = ipaddress.IPv4Address(address)
    except ValueError:
        return False
    return ip.is_private and not (ip.is_loopback or ip.is_link_local or ip.is_unspecified)


def lan_ipv4():
    """The station's private LAN IPv4 address: the source address of the default route (a UDP connect sends nothing),
    else the first private address of the host name. ValueError without one."""
    routed = None
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(('10.255.255.255', 1))
            routed = probe.getsockname()[0]
    except OSError:
        pass
    if routed and _usable(routed):
        return routed
    try:
        names = {row[4][0] for row in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)}
    except OSError:
        names = set()
    for address in sorted(names):
        if _usable(address):
            return address
    raise ValueError('没有找到本机的局域网 IPv4 地址：请确认电脑已连到和 iPad / 手机相同的 Wi-Fi 或有线网络')


def _answers(url):
    try:
        with urllib.request.urlopen(url + 'qr-clock', timeout=1.5) as response:
            return 'hostMonoMs' in json.loads(response.read().decode('utf-8'))
    except (OSError, ValueError):
        return False


def links(url):
    return dict(url=url, boardUrl=url + '?mode=board', qrUrl=url + '?mode=qr',
                tapUrl=url + '?mode=tap') if url else dict(url=None)


def status(app):
    return dict(links(app.qr_phone_url), running=bool(app.qr_phone_url),
                ownServer=getattr(app, '_phone_page_server', None) is not None)


def start(app, *, port=PORT, address=None):
    """Start (or reuse) the read-only QR listener on the LAN address; returns status(app)."""
    with _LOCK:
        if app.qr_phone_url and _answers(app.qr_phone_url):
            return status(app)
        ip = address or lan_ipv4()
        if not _usable(ip):
            raise ValueError('只能绑定私有局域网地址')
        url = f'http://{ip}:{port}/'
        scripts = str(Path(__file__).resolve().parents[2] / 'scripts')
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        from serve_ego_qr_clock import Handler
        try:
            server = ThreadingHTTPServer((ip, port), Handler)
        except OSError as error:
            if _answers(url):            # a standalone QR listener already serves this address
                app.qr_phone_url = url
                return status(app)
            raise ValueError(f'{ip}:{port} 无法监听（{error}）') from error
        threading.Thread(target=server.serve_forever, name='ego-phone-page', daemon=True).start()
        app._phone_page_server = server
        app.qr_phone_url = f'http://{ip}:{server.server_port}/'
        return status(app)
