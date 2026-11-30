"""One immutable pressure/video and SDK/pressure calibration per station version."""
from pathlib import Path
from threading import RLock
import math
import re

from ego_capture.visuotactile_clock_profiles import _now, _read, _write, canonical_sha256

SCHEMA = 'ego-station-timing-profile-v1'
BINDING_SCHEMA = 'ego-recording-timing-binding-v1'
FILE = 'timing-calibration.json'
SECTIONS = ('pressureToVideo', 'sdkToPressure')
_LOCK = RLock()


def directory(root):
    return Path(root) / 'calibration' / 'timing' / 'station'


def _number(value, lower, upper):
    return type(value) in (int, float) and math.isfinite(value) and lower <= value <= upper


def _validate(body):
    if not isinstance(body, dict):
        raise ValueError('对时档案格式无效')
    for field, limit in zip(SECTIONS, (1000, 500)):
        entry = body.get(field)
        if not isinstance(entry, dict) or not _number(entry.get('offsetMs'), -limit, limit):
            raise ValueError(f'{field} 偏移无效')
        sigma = entry.get('uncertaintyMs')
        if sigma is not None and not _number(sigma, 0, 1000):
            raise ValueError('不确定度无效')
    counts = body.get('taps')
    if not isinstance(counts, dict) or any(
            value is not None and (type(value) is not int or value < 0) for value in counts.values()):
        raise ValueError('点按次数无效')


def _verified(body):
    _validate(body)
    if (body.get('schema') != SCHEMA or body.get('device') != 'station'
            or type(body.get('version')) is not int or body['version'] < 1
            or body.get('sha256') != canonical_sha256({k: v for k, v in body.items() if k != 'sha256'})):
        raise ValueError('对时档案的身份或 SHA-256 不符')
    return body


def versions(root):
    values = []
    for path in directory(root).glob('v*.json'):
        m = re.fullmatch(r'v([1-9][0-9]*)', path.stem)
        if m:
            values.append(int(m[1]))
    return sorted(values)


def load(root, version):
    if type(version) is not int or version < 1:
        raise ValueError('对时档案版本无效')
    body = _verified(_read(directory(root) / f'v{version}.json'))
    if body['version'] != version:
        raise ValueError('对时档案版本与文件名不符')
    return body


def latest(root):
    path = directory(root) / 'latest.json'
    if not path.is_file():
        return None
    row = _read(path)
    body = load(root, row['version'])
    if row.get('sha256') != body['sha256']:
        raise ValueError('工位对时档案指针与档案不符')
    return body


def set_current(root, version):
    with _LOCK:
        body = load(root, version)
        _write(directory(root) / 'latest.json', {k: body[k] for k in ('version', 'sha256')})
    return body


def save(root, values):
    _validate(values)
    with _LOCK:
        version = max(versions(root), default=0) + 1
        body = dict(values, schema=SCHEMA, device='station', version=version, createdAt=_now())
        body.pop('sha256', None)
        body['sha256'] = canonical_sha256(body)
        _write(directory(root) / f'v{version}.json', body)
        return set_current(root, version)


def combine_existing(root):
    """Create the first combined station profile from the active legacy pair, once."""
    from ego_capture import sdk_hand_delay_profiles as sdk, visuotactile_clock_profiles as pressure

    with _LOCK:
        current = latest(root)
        if current is not None:
            return current
        touch, hand = pressure.latest('station', root=root), sdk.latest(root=root)
        if touch is None or hand is None:
            return None
        counts = touch.get('taps') or {}
        return save(root, dict(origin='imported',
                               pressureToVideo=dict(offsetMs=touch['offsetMs'], uncertaintyMs=touch['rmsMs'],
                                                    verified=False),
                               sdkToPressure=dict(offsetMs=hand['offsetMs'], uncertaintyMs=hand.get('sigmaMs'),
                                                  verified=hand.get('state') == 'confirmed'),
                               taps=dict(total=counts.get('total'), pressure=counts.get('accepted'), sdk=None),
                               sourceProfiles={
                                   'pressureToVideo': {key: touch[key] for key in ('version', 'sha256')},
                                   'sdkToPressure': {key: hand[key] for key in ('version', 'sha256')},
                               }))


def bind(session, body, *, source):
    session = Path(session)
    _verified(body)
    with _LOCK:
        path = session / FILE
        if source == 'capture_start' and path.is_file():
            return read_binding(session)
        row = dict(schema=BINDING_SCHEMA, recordingId=session.name, source=source, profile=body)
        _write(path, row)
    return row


def read_binding(session):
    session = Path(session)
    file = session / FILE
    if not file.is_file():
        return None
    row = _read(file)
    if row.get('schema') != BINDING_SCHEMA or row.get('recordingId') != session.name:
        raise ValueError('对时档案绑定与本录制不符')
    _verified(row['profile'])
    return row


def project(session, field):
    """Preserve the two existing clock readers while projecting the same bound file and SHA."""
    row = read_binding(session)
    if row is None:
        return None
    saved = row['profile']
    values = saved[field]
    body = {k: saved[k] for k in ('device', 'version', 'sha256', 'origin')}
    body['offsetMs'] = values['offsetMs']
    if field == 'pressureToVideo':
        body['rmsMs'] = values.get('uncertaintyMs')
    else:
        body.update(sigmaMs=values.get('uncertaintyMs'), basis='bridge_timestamp_sec',
                    state='confirmed' if values.get('verified') else 'pending')
    return dict(body=body, binding=row, unified=True)
