"""Head-stereo calibration profiles (01 设备与标定, 2026-11-30): intrinsics of both eyes + T_cam1_from_cam0, per headset.

Owner design: the head-stereo extrinsics are calibrated before recording, kept next to the intrinsics as a versioned
station calibration profile of the headset, and bound to a recording when capture starts (like the glove touch-map
profile p-xxx-vN). 01 reads only the recording's binding; without one it falls back to the device-reported values and
says so (warning head_stereo_factory_reported).

Layout under <station>/calibration/head-stereo/:

    <serial>/v<N>.json      immutable profile version (schema ego-01-head-stereo-profile-v1), identified by sha256
    <serial>/latest.json    pointer {schema, serial, version, sha256}
    bindings.json           {schema, recordings: {recordingId: {serial, version, sha256, source, reason, boundAt}}}

Profile body (sha256 = canonical sha256 of the body without 'sha256'):
    serial, version, createdAt, source ('station_calibration' | 'derived_from_recordings'), sourceDetail,
    board {type: charuco, squaresX, squaresY, squareMm, markerMm, dictionary},
    cameras {cam0: {model: kannala_brandt, width, height, K[9], D[4]}, cam1: {...}},
    T_cam1_from_cam0 {rotation[3][3], translationM[3]}, baselineMm,
    quality {monoReprojPx {cam0, cam1}, jointReprojPx, epipolarPx, squareRelError, frames}, note
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[2] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[2] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import hashlib
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = 'ego-01-head-stereo-profile-v1'
LATEST_SCHEMA = 'ego-01-head-stereo-latest-v1'
BINDINGS_SCHEMA = 'ego-01-head-stereo-bindings-v1'
STATION = _data_root.data_workspace() / 'outputs/capture-station'
SOURCES = ('station_calibration', 'derived_from_recordings')
BIND_SOURCES = ('capture_start', 'post_processing', 'operator')
SERIAL_PATTERN = re.compile(r'^[0-9A-Za-z_-]{1,64}$')
RECORDING_PATTERN = re.compile(r'^[0-9A-Za-z_.-]{1,96}$')


def store(root=None) -> Path:
    return Path(root or STATION) / 'calibration' / 'head-stereo'


def canonical_sha256(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode('utf-8')).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def profile_serial(identity):
    """Map Windows camera device paths to the same key for archive reads and writes."""
    serial = (identity or {}).get('serial')
    if serial and identity.get('role') == 'uvc_stereo':
        import hashlib
        return 'uvc-' + hashlib.sha256(serial.encode('utf-8')).hexdigest()[:24]
    return serial


def _serial(value):
    s = str(value or '')
    if not SERIAL_PATTERN.match(s):
        raise ValueError('头戴序列号无效')
    return s


def _recording(value):
    r = str(value or '')
    if not RECORDING_PATTERN.match(r) or '..' in r:
        raise ValueError('录制编号无效')
    return r


def _numbers(value, n, where):
    if (not isinstance(value, (list, tuple)) or len(value) != n
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value)):
        raise ValueError(f'{where}：需要 {n} 个有限数')
    return [float(v) for v in value]


def validate(body) -> dict:
    """The profile body (without sha256 / version / createdAt), checked; raises ValueError naming the problem."""
    if not isinstance(body, dict):
        raise ValueError('标定档必须是对象')
    out = dict(body)
    out['serial'] = _serial(body.get('serial'))
    if body.get('source') not in SOURCES:
        raise ValueError(f'source 只能是 {SOURCES}')
    board = body.get('board') or {}
    if board.get('type') != 'charuco' or not all(isinstance(board.get(k), (int, float)) and board.get(k) > 0
                                                 for k in ('squaresX', 'squaresY', 'squareMm', 'markerMm')):
        raise ValueError('board 需要 charuco 的 squaresX / squaresY / squareMm / markerMm')
    cams = body.get('cameras') or {}
    for eye in ('cam0', 'cam1'):
        cam = cams.get(eye) or {}
        if cam.get('model') != 'kannala_brandt':
            raise ValueError(f'{eye}：只支持 kannala_brandt 模型')
        _numbers(cam.get('K'), 9, f'{eye}.K')
        _numbers(cam.get('D'), 4, f'{eye}.D')
        if not all(isinstance(cam.get(k), int) and cam.get(k) > 0 for k in ('width', 'height')):
            raise ValueError(f'{eye}：需要 width / height')
    t = body.get('T_cam1_from_cam0') or {}
    rot = t.get('rotation')
    if not isinstance(rot, list) or len(rot) != 3:
        raise ValueError('T_cam1_from_cam0.rotation 需要 3×3')
    rows = [_numbers(r, 3, 'T_cam1_from_cam0.rotation') for r in rot]
    det = (rows[0][0] * (rows[1][1] * rows[2][2] - rows[1][2] * rows[2][1])
           - rows[0][1] * (rows[1][0] * rows[2][2] - rows[1][2] * rows[2][0])
           + rows[0][2] * (rows[1][0] * rows[2][1] - rows[1][1] * rows[2][0]))
    if abs(det - 1) > 1e-3:
        raise ValueError('T_cam1_from_cam0.rotation 不是旋转矩阵')
    tr = _numbers(t.get('translationM'), 3, 'T_cam1_from_cam0.translationM')
    baseline = 1000 * math.sqrt(sum(v * v for v in tr))
    if not 20 <= baseline <= 200:
        raise ValueError(f'基线 {baseline:.1f} mm 不在 20–200 mm 内')
    out['baselineMm'] = round(baseline, 3)
    return out


def path_of(serial, version, root=None) -> Path:
    return store(root) / _serial(serial) / f'v{int(version)}.json'


def versions(serial, root=None) -> list:
    folder = store(root) / _serial(serial)
    found = []
    for p in folder.glob('v*.json') if folder.is_dir() else []:
        m = re.fullmatch(r'v(\d+)\.json', p.name)
        if m:
            found.append(int(m.group(1)))
    return sorted(found)


def load(serial, version, root=None) -> dict:
    """One profile version, verified against its own sha256."""
    body = _read(path_of(serial, version, root))
    sha = body.get('sha256')
    if body.get('schema') != SCHEMA or sha != canonical_sha256({k: v for k, v in body.items() if k != 'sha256'}):
        raise ValueError(f'头戴双目标定档 {serial} v{version} 与自己的 sha256 不一致')
    return body


def latest(serial, root=None) -> dict | None:
    """The latest version of a headset's profile (via latest.json), or None when the headset has none."""
    pointer = store(root) / _serial(serial) / 'latest.json'
    if not pointer.is_file():
        return None
    ref = _read(pointer)
    body = load(serial, ref['version'], root)
    if body['sha256'] != ref.get('sha256'):
        raise ValueError(f'头戴双目标定档 {serial} 的 latest 指针与文件不一致')
    return body


def save(body, *, root=None, now=None) -> dict:
    """Store a new immutable version (versions are never edited) and move latest to it. Returns the stored body."""
    body = validate({k: v for k, v in body.items() if k not in ('sha256', 'version', 'createdAt', 'schema')})
    serial = body['serial']
    version = (versions(serial, root) or [0])[-1] + 1
    stored = dict(body, schema=SCHEMA, version=version,
                  createdAt=now or datetime.now(timezone.utc).isoformat(timespec='seconds'))
    stored['sha256'] = canonical_sha256(stored)
    path = path_of(serial, version, root)
    if path.exists():
        raise FileExistsError(f'{path} 已存在')
    _write(path, stored)
    _write(store(root) / serial / 'latest.json', dict(schema=LATEST_SCHEMA, serial=serial, version=version,
                                                     sha256=stored['sha256']))
    return stored


def set_latest(serial, version, root=None) -> dict:
    """「设为当前」 (00 card, 2026-12-01): new recordings bind this version from now on (capture_binding without a
    chosen version); recordings already bound keep theirs -- rebinding one is 01 「可修改参数」."""
    body = load(serial, version, root)
    _write(store(root) / _serial(serial) / 'latest.json', dict(schema=LATEST_SCHEMA, serial=serial, version=int(version),
                                                              sha256=body['sha256']))
    return body


def _check_bindings(value):
    if (not isinstance(value, dict) or value.get('schema') != BINDINGS_SCHEMA
            or not isinstance(value.get('recordings'), dict)):
        raise ValueError('头戴双目标定档的绑定文件格式不对')
    for rid, row in value['recordings'].items():
        _recording(rid)
        if not isinstance(row, dict) or not all(row.get(k) is not None for k in ('serial', 'version', 'sha256')):
            raise ValueError(f'绑定 {rid} 不完整')
    return value


BINDINGS_WARNINGS = []      # last read problems (a broken bindings.json falls back to .last-good), newest last


def bindings(root=None) -> dict:
    """The recording -> profile bindings. Like the glove touch map (2026-11-30): a checked copy is kept in
    .last-good/bindings.json; a missing / unreadable / malformed bindings.json falls back to it (a warning is kept in
    BINDINGS_WARNINGS) and only fails without one."""
    path = store(root) / 'bindings.json'
    if not path.is_file():
        return dict(schema=BINDINGS_SCHEMA, recordings={})
    try:
        return _check_bindings(_read(path))
    except (OSError, ValueError, TypeError) as error:
        good = store(root) / '.last-good' / 'bindings.json'
        if good.is_file():
            BINDINGS_WARNINGS.append(f'bindings.json 无法读取（{error}），已退回上一版')
            return _check_bindings(_read(good))
        raise


def _write_bindings(value, root=None):
    """Check, write atomically, then keep the checked copy as .last-good."""
    _check_bindings(value)
    _write(store(root) / 'bindings.json', value)
    _write(store(root) / '.last-good' / 'bindings.json', value)


def bind(recording_id, serial, version, *, source, reason='', root=None, now=None) -> dict:
    """Bind a recording to one profile version (by sha). Rebinding an already bound recording needs source 'operator'."""
    rid = _recording(recording_id)
    if source not in BIND_SOURCES:
        raise ValueError(f'绑定来源只能是 {BIND_SOURCES}')
    body = load(serial, version, root)
    value = bindings(root)
    old = value['recordings'].get(rid)
    if old and source != 'operator' and (old['serial'], old['version']) != (body['serial'], body['version']):
        raise ValueError(f'{rid} 已绑定 {old["serial"]} v{old["version"]}；改绑需要操作员确认')
    row = dict(serial=body['serial'], version=body['version'], sha256=body['sha256'], source=source, reason=reason,
               boundAt=now or datetime.now(timezone.utc).isoformat(timespec='seconds'))
    value['recordings'][rid] = row
    _write_bindings(value, root)
    return row


def capture_binding(recording_id, serial, version=None, *, root=None) -> dict:
    """At capture start: bind the chosen version, else the headset's latest. {} when the headset has no profile."""
    if version is None:
        head = latest(serial, root)
        if head is None:
            return {}
        version = head['version']
    return bind(recording_id, serial, version, source='capture_start', reason='录制开始时绑定', root=root)


def recording_time(recording_id):
    """Local start time of a station recording from its id (YYYYMMDD-HHMMSS-xxxxxx), timezone-aware, or None."""
    import re
    m = re.match(r'^(\d{8})-(\d{6})-', str(recording_id))
    if not m:
        return None
    return datetime.strptime(m[1] + m[2], '%Y%m%d%H%M%S').astimezone()


def version_at(serial, when, root=None):
    """The newest version of the headset whose createdAt is at or before `when` (the profile in effect then), else None."""
    best = None
    for version in versions(serial, root):
        try:
            body = load(serial, version, root)
            created = datetime.fromisoformat(str(body.get('createdAt')).replace('Z', '+00:00'))
        except (OSError, ValueError, TypeError):
            continue
        if created <= when and (best is None or version > best):
            best = version
    return best


def post_processing_binding(recording_id, serial, *, root=None, backfill=False) -> dict:
    """Bind a recording that capture did not bind (e.g. imported) the same way as the glove touch map (2026-11-30):
    the version in effect when it was recorded (version_at its id time). A recording older than every version gets no
    binding (it keeps the factory values) unless backfill=True, which binds the latest version - off by default so
    that re-scanning never re-binds earlier recordings. An existing binding is never changed. Returns the row or
    {reason}."""
    rid = _recording(recording_id)
    if bindings(root)['recordings'].get(rid):
        return dict(reason='present')
    when = recording_time(rid)
    version = version_at(serial, when, root) if when is not None else None
    source_reason = '录制后整理时补写绑定（录制时间点生效的版本）'
    if version is None and backfill:
        head = latest(serial, root)
        version = head['version'] if head else None
        source_reason = '录制后整理时补写绑定（回填最新版本）'
    if version is None:
        return dict(reason='no_profile_at_recording_time')
    return bind(rid, serial, version, source='post_processing', reason=source_reason, root=root)


def resolve(recording_id, root=None) -> dict | None:
    """The profile a recording is bound to (verified sha), or None when it has no binding."""
    row = bindings(root)['recordings'].get(_recording(recording_id))
    if not row:
        return None
    body = load(row['serial'], row['version'], root)
    if body['sha256'] != row['sha256']:
        raise ValueError(f'{recording_id} 绑定的头戴双目标定档 sha256 已变化')
    return dict(body=body, binding=row)


def bound_sha256(recording_id, root=None):
    """sha256 of the profile a recording is bound to (binding row only, no profile read), else None."""
    try:
        rid = _recording(recording_id)
    except ValueError:
        return None
    return (bindings(root)['recordings'].get(rid) or {}).get('sha256')


def identity(info) -> dict | None:
    """{serial, version, sha256} of a bound profile (world / delivery identities), None for factory values."""
    if not info or info.get('source') != 'bound_profile':
        return None
    return {k: info[k] for k in ('serial', 'version', 'sha256')}


def apply_profile(calibration, body):
    """Replace both camera models and the stereo transform without modifying the input."""
    import numpy as np
    from .kinematics import matrix_to_quaternion_xyzw
    serial = profile_serial(calibration.get('camera_identity'))
    if serial and serial != body['serial']:
        raise ValueError(f'头戴双目标定档属于 {body["serial"]}，当前相机是 {serial}')
    reported = dict(calibration.get('reported') or {})
    for eye in ('cam0', 'cam1'):
        keys = [k for k, c in reported.items() if isinstance(c, dict) and c.get('frame_id') == eye]
        if len(keys) != 1:
            raise ValueError(f'设备没有唯一的 {eye} 内参')
        cam, old = body['cameras'][eye], reported[keys[0]]
        if (old.get('width'), old.get('height')) != (cam['width'], cam['height']):
            raise ValueError(f'{eye}：标定档分辨率 {cam["width"]}x{cam["height"]} 与相机 {old.get("width")}x{old.get("height")} 不同')
        K = [float(v) for v in cam['K']]
        reported[keys[0]] = dict(old, K=K, D=[float(v) for v in cam['D']], distortion_model='kannala_brandt',
                                 P=[K[0], K[1], K[2], 0., K[3], K[4], K[5], 0., K[6], K[7], K[8], 0.],
                                 source=f'head_stereo_profile {body["serial"]} v{body["version"]}')
    transforms = dict(calibration.get('reported_transforms') or {})
    keys = [k for k, t in transforms.items() if isinstance(t, dict)
            and {t.get('parent_frame_id'), t.get('child_frame_id')} == {'cam0', 'cam1'}]
    key = keys[0] if len(keys) == 1 else '/ego/camera/1/extrinsics'
    cam1_from_cam0 = np.eye(4)
    cam1_from_cam0[:3, :3] = np.asarray(body['T_cam1_from_cam0']['rotation'], float)
    cam1_from_cam0[:3, 3] = np.asarray(body['T_cam1_from_cam0']['translationM'], float)
    cam0_from_cam1 = np.linalg.inv(cam1_from_cam0)
    transforms[key] = dict(transforms.get(key) or {}, parent_frame_id='cam0', child_frame_id='cam1',
                           translation=[float(v) for v in cam0_from_cam1[:3, 3]],
                           rotation=[float(v) for v in matrix_to_quaternion_xyzw(cam0_from_cam1[:3, :3])],
                           source=f'head_stereo_profile {body["serial"]} v{body["version"]}')
    return dict(calibration, reported=reported, reported_transforms=transforms)


def effective_calibration(calibration, recording_id, root=None):
    """Return the recording's calibration with its bound profile, or the original device calibration."""
    serial = profile_serial(calibration.get('camera_identity'))
    got = resolve(recording_id, root) if bound_sha256(recording_id, root) else None
    if got is None:
        return calibration, dict(source='factory_reported', serial=serial)
    body, row = got['body'], got['binding']
    try:
        out = apply_profile(calibration, body)
    except ValueError as error:
        raise ValueError(f'{recording_id}：{error}') from error
    info = dict(source='bound_profile', serial=body['serial'], version=body['version'], sha256=body['sha256'],
                profileSource=body.get('source'), baselineMm=body.get('baselineMm'),
                binding={k: row.get(k) for k in ('source', 'boundAt', 'reason')})
    out['head_stereo_profile'] = identity(info)
    return out, info
