"""Phone QR clock and board on a specific, currently reachable private address.

The capture API stays on loopback. Only the QR handler is placed on the LAN.
An on-demand clock follows the operating system's IPv4 source route while enabled.
"""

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
            probe.connect(('192.0.2.1', 1))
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



class LanQrClock:
    """Keep one listener on a live private address for the requested port."""

    def __init__(self, port=PORT, *, handler, address=None, on_url_change=None, interval=3.0):
        if address is not None and not _usable(address):
            raise ValueError('只能绑定私有局域网地址')
        self._port = port
        self._handler = handler
        self._configured_address = address
        self._on_url_change = on_url_change
        self._interval = interval
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._monitor = None
        self._server = None
        self._address = self._url = self._error = None
        self._enabled = False

    def status(self):
        with self._lock:
            return dict(links(self._url), running=bool(self._url), enabled=self._enabled,
                        ownServer=self._server is not None, error=self._error)

    def _publish(self, server, address=None, error=None):
        with self._lock:
            previous = self._server
            self._server, self._address, self._error = server, address, error
            self._url = f'http://{address}:{server.server_port}/' if server else None
            if self._on_url_change is not None:
                self._on_url_change(self._url)
        if previous is not None and previous is not server:
            previous.shutdown()
            previous.server_close()

    def _refresh(self):
        try:
            address = self._configured_address or lan_ipv4()
        except (OSError, ValueError):
            self._publish(None, error='等待电脑连接局域网')
            return
        if self._server is not None and address == self._address:
            return
        try:
            server = ThreadingHTTPServer((address, self._port), self._handler)
        except OSError:
            self._publish(None, error=f'等待可用地址 · {address}:{self._port}')
            return
        threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.15},
                         name='ego-qr-http', daemon=True).start()
        self._publish(server, address)

    def _follow(self):
        while not self._stop.wait(self._interval):
            self._refresh()

    def start(self):
        if not self._enabled:
            self._enabled = True
            self._stop.clear()
            self._refresh()
            if self._configured_address is None:
                self._monitor = threading.Thread(target=self._follow, name='ego-qr-network', daemon=True)
                self._monitor.start()
        return self.status()

    def close(self):
        self._stop.set()
        if self._monitor is not None:
            self._monitor.join()
            self._monitor = None
        self._enabled = False
        self._publish(None)


def status(app):
    clock = getattr(app, '_phone_clock', None)
    if clock is not None:
        return clock.status()
    url = app.qr_phone_url
    return dict(links(url), running=bool(url), enabled=bool(url), ownServer=False, error=None)


def start(app, *, port=PORT, address=None):
    """Enable the phone page in the capture process so tap events reach its active session."""
    if address is not None and not _usable(address):
        raise ValueError('只能绑定私有局域网地址')
    with _LOCK:
        clock = getattr(app, '_phone_clock', None)
        if clock is None and app.qr_phone_url and _answers(app.qr_phone_url):
            return status(app)          # a fixed listener started with the capture service
        if clock is None:
            scripts = str(Path(__file__).resolve().parents[2] / 'scripts')
            if scripts not in sys.path:
                sys.path.insert(0, scripts)
            from serve_ego_qr_clock import Handler

            clock = LanQrClock(port, handler=Handler, address=address,
                               on_url_change=lambda url: setattr(app, 'qr_phone_url', url))
            app._phone_clock = clock
        return clock.start()
