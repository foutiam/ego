"""Phone / iPad page (ego_capture.phone_page): starts the read-only QR listener on demand, serves only the QR / board
assets (no capture API), refuses non-private addresses, and the capture page wires the button."""
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

from ego_capture import phone_page

ROOT = Path(__file__).resolve().parents[2]


def test_only_private_lan_addresses_are_usable():
    assert phone_page._usable('192.0.2.20') and phone_page._usable('192.0.2.5')
    assert not phone_page._usable('127.0.0.1') and not phone_page._usable('0.0.0.0')
    assert not phone_page._usable('8.8.8.8') and not phone_page._usable('169.254.1.1')
    app = SimpleNamespace(qr_phone_url=None)
    with pytest.raises(ValueError):
        phone_page.start(app, address='8.8.8.8', port=0)


def test_start_serves_only_the_qr_page(monkeypatch):
    monkeypatch.setattr(phone_page, '_usable', lambda address: True)        # loopback stands in for the LAN address
    app = SimpleNamespace(qr_phone_url=None)
    state = phone_page.start(app, address='127.0.0.1', port=0)
    try:
        url = state['url']
        assert state['boardUrl'] == url + '?mode=board' and state['qrUrl'] == url + '?mode=qr' and state['ownServer']
        assert state['tapUrl'] == url + '?mode=tap'
        with urllib.request.urlopen(url + 'qr-clock', timeout=3) as r:
            assert 'hostMonoMs' in json.loads(r.read())
        with urllib.request.urlopen(url, timeout=3) as r:
            page = r.read()
            assert b'data-display-mode="board"' in page and b'data-display-mode="tap"' in page
            assert b'id="tapTarget"' in page
        for path in ('api/state', 'api/phone-page', 'api/calibration/head-stereo', 'index.html'):
            with pytest.raises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(url + path, timeout=3)
            assert error.value.code == 404
        assert phone_page.start(app, address='127.0.0.1', port=0)['url'] == url     # reused, not a second listener
    finally:
        app._phone_clock.close()


def test_enabled_clock_follows_the_route_and_recovers_after_disconnect(monkeypatch):
    address = ['192.0.2.135']
    changes = []
    servers = []

    class FakeServer:
        def __init__(self, endpoint, _handler):
            self.address, self.server_port = endpoint
            self.closed = False
            servers.append(self)

        def serve_forever(self, **_kwargs):
            pass

        def shutdown(self):
            pass

        def server_close(self):
            self.closed = True

    def route():
        if address[0] is None:
            raise ValueError('network unavailable')
        return address[0]

    def wait_for(predicate):
        deadline = time.monotonic() + 3
        while not predicate():
            assert time.monotonic() < deadline
            time.sleep(0.01)

    monkeypatch.setattr(phone_page, 'lan_ipv4', route)
    monkeypatch.setattr(phone_page, 'ThreadingHTTPServer', FakeServer)
    clock = phone_page.LanQrClock(18765, handler=object, on_url_change=changes.append, interval=0.03)
    try:
        assert clock.start()['url'] == 'http://192.0.2.135:18765/'
        assert clock.start()['url'] == 'http://192.0.2.135:18765/'
        assert len(servers) == 1
        address[0] = None
        wait_for(lambda: servers[0].closed)
        assert clock.status()['enabled'] and not clock.status()['running'] and clock.status()['url'] is None
        address[0] = '192.0.2.102'
        wait_for(lambda: clock.status()['running'])
        assert clock.status()['url'] == 'http://192.0.2.102:18765/'
        assert changes[0] == 'http://192.0.2.135:18765/' and None in changes
        assert [server.address for server in servers] == ['192.0.2.135', '192.0.2.102']
    finally:
        clock.close()


def test_capture_page_wires_the_button_and_board_mode_link():
    web = ROOT / 'web/ego-workbench/capture'
    html = (web / 'index.html').read_text(encoding='utf-8')
    assert html.count('phone-page-open') == 4          # same launcher includes the unified timing card
    assert 'id="phonePageCard"' not in html                          # no separate card (off by default, 2026-11-30)
    assert 'phone-page.js?v=' in html and 'qr-timecode.js?v=' in html
    tablet = (web / 'qr-timecode.html').read_text(encoding='utf-8')
    assert 'id="tapFeedback" role="status"' in tablet
    assert 'id="tapTarget" aria-label="点按校准按钮" aria-disabled="true"' in tablet
    js = (web / 'phone-page.js').read_text(encoding='utf-8')
    assert "getElementById('live')" in js and 'autoOpened' in js     # opens with the live recording view
    assert "post('/api/phone-page/start'" in (web / 'phone-page.js').read_text(encoding='utf-8')
    assert "get('mode')" in (web / 'qr-timecode.js').read_text(encoding='utf-8')
    app = (ROOT / 'code/ego_capture/application.py').read_text(encoding='utf-8')
    assert "'/phone-page.js'" in app and "path == '/api/phone-page/start'" in app
