"""Serve only the QR display and the recording computer's monotonic clock."""
import time
import math
import re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / 'web/ego-workbench/capture'
RENDERER = ROOT / 'third_party/ego-iphone-qr-sync/qrcode.js'
ASSETS = {
    '/qr-timecode.html': (WEB / 'qr-timecode.html', 'text/html; charset=utf-8'),
    '/qr-timecode.js': (WEB / 'qr-timecode.js', 'application/javascript; charset=utf-8'),
    '/qr-renderer.js': (RENDERER, 'application/javascript; charset=utf-8'),
}


@lru_cache(maxsize=1)
def screen_board():
    from ego_capture.exo_calibration import board_png
    return board_png()


def response(path):
    if path == '/qr-clock':
        mono_ms = time.monotonic_ns() // 1_000_000
        recording = _tap_target() if _tap_target else None
        payload = {'hostMonoMs': mono_ms, 'tapsActive': recording is not None}
        if _tap_guidance:
            payload['tapPhase'] = _tap_guidance(recording)
        return payload, 'application/json; charset=utf-8'
    if path == '/qr-board.png':
        return screen_board(), 'image/png'
    asset = ASSETS.get(path)
    if asset:
        file, media_type = asset
        return file.read_bytes(), media_type
    return None


# ---- iPad tap sync (2026-12-01) ------------------------------------------------------------------------------------
# The QR page reports finger taps as host-monotonic times (performance.now() + its /qr-clock offset); they are appended
# to the active recording's tap-sync.jsonl (schema ego-tap-sync-v1) and paired with glove pressure onsets offline
# (ego_capture.tap_sync). No recording active -> taps are ignored. The page is on the LAN without the capture token, so
# the input is bounded and validated here.
import json as _json
import threading as _threading

TAP_FILE = 'tap-sync.jsonl'
TAP_SCHEMA = 'ego-tap-sync-v1'
_tap_target = None
_tap_guidance = None
_tap_lock = _threading.Lock()
MAX_TAPS_PER_POST = 64


def set_tap_target(target, *, guidance=None):
    """Set the active recording lookup and optional timing-calibration instruction."""
    global _tap_target, _tap_guidance
    _tap_target, _tap_guidance = target, guidance


def record_taps(body):
    """Append the posted taps to the active recording; returns {'stored', 'ignored'}."""
    data = body if isinstance(body, dict) else _json.loads(body or b'{}')
    taps = data.get('taps')
    if not isinstance(taps, list) or len(taps) > MAX_TAPS_PER_POST:
        raise ValueError('taps must be a list of at most %d entries' % MAX_TAPS_PER_POST)
    rows = []
    page_id = data.get('pageId')
    if not isinstance(page_id, str) or not re.fullmatch(r'[a-f\d]{8}', page_id):
        page_id = None
    for tap in taps:
        host, rtt, seq = (tap or {}).get('hostMonoMs'), (tap or {}).get('rttMs'), (tap or {}).get('seq')
        if not (type(host) in (int, float) and math.isfinite(host) and host > 0
                and type(rtt) in (int, float) and 0 <= rtt < 1000):
            raise ValueError('tap needs hostMonoMs > 0 and 0 <= rttMs < 1000')
        phase = tap.get('phase')
        rows.append(dict(schema=TAP_SCHEMA, hostMonoMs=float(host), rttMs=float(rtt),
                         seq=int(seq) if isinstance(seq, int) else None, page=str(data.get('page') or '')[:40],
                         receivedMonoMs=time.monotonic_ns() / 1e6,
                         mode='tap' if tap.get('mode') == 'tap' else 'board', pageId=page_id,
                         phase=phase if phase in ('index', 'other') else None))
    folder = _tap_target() if _tap_target else None
    if folder is None:
        return dict(stored=0, ignored=len(rows), reason='no active recording')
    with _tap_lock, (Path(folder) / TAP_FILE).open('a', encoding='utf-8') as out:
        for row in rows:
            out.write(_json.dumps(row) + '\n')
    return dict(stored=len(rows), ignored=0)
