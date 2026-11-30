"""Shared capture-station board scale and imported EXO intrinsics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from ego_capture import station_paths
from ego_capture.exo_calibration import BOARD, calibrate_intrinsics, read_profile, validate_board_square
from visuotactile.pipeline import read_json
from visuotactile.storage import dump_json


SQUARE_KEY = 'exo_square_mm'
LIVE_PROFILE_KEY = 'live_exo_intrinsics'
DEFAULT_SQUARE_MM = BOARD['square_m'] * 1000
IMPORTED_PROFILE = re.compile(r'^(.*?)--([0-9a-f]{16})\.json$')


def validate_square(square_mm):
    return round(validate_board_square(square_mm), 2)


# Board carrier height (2026-11-30, owner): world z = 0 is the board face. A board shown on an iPad lying on the table
# is ~5.9 mm above the table; a printed board lying flat is 0 (default). Station setting (capture_config
# board_above_table_mm), recorded into each new recording at capture start (board-carrier.json); a recording's own
# value set on the QC card (world-settings.json worldAnchor.boardAboveTableMm) wins. 01 delivers it as
# boardAboveTableM (workflow_delivery.board_above_table); 02 reads it for the table plane.
BOARD_HEIGHT_KEY = 'board_above_table_mm'
DEFAULT_BOARD_HEIGHT_MM = 0.0
CARRIER_FILE = 'board-carrier.json'


def validate_board_height(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= float(value) <= 50:
        raise ValueError('板面高出桌面需在 0–50 mm（平铺的打印板填 0，iPad 当板子填它的厚度，约 5.9）')
    return round(float(value), 2)


def board_height_mm(app):
    value = read_json(app.config_path).get(BOARD_HEIGHT_KEY)
    return DEFAULT_BOARD_HEIGHT_MM if value is None else validate_board_height(value)


def store_board_height(app, value):
    value = validate_board_height(value)
    with app.lock:
        config = read_json(app.config_path)
        if config.get(BOARD_HEIGHT_KEY) != value:
            config[BOARD_HEIGHT_KEY] = value
            dump_json(app.config_path, config)
        app.config[BOARD_HEIGHT_KEY] = value
    return value


def record_board_carrier(app, session_id):
    """Capture start: the station board height into <session>/board-carrier.json (read by 01's board_above_table)."""
    import datetime
    value = board_height_mm(app)
    row = dict(schema='ego-board-carrier-v1', boardAboveTableMm=value, valueM=round(value / 1000, 6), sigmaM=0.0005,
               source='station_setting', recordedAt=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))
    from visuotactile.storage import session_path
    dump_json(session_path(app.root, session_id) / CARRIER_FILE, row)
    return row


def square_mm(app):
    value = read_json(app.config_path).get(SQUARE_KEY)
    if value is None:
        path = app.root / 'calibration/world-space.json'
        if path.is_file():
            try:
                fixed = read_json(path)
                if 'table_square_mm' in fixed:
                    return validate_square(fixed['table_square_mm'])
            except (OSError, ValueError, AttributeError):
                pass
        value = DEFAULT_SQUARE_MM
    return validate_square(value)


def state(app):
    profiles = []
    for profile_id, path in sorted(app.exo_intrinsics().items()):
        try:
            record = read_profile(path)
        except (OSError, ValueError, TypeError):
            continue
        intrinsics = record.get('intrinsics', record)
        imported = IMPORTED_PROFILE.fullmatch(profile_id)
        profiles.append(dict(id=profile_id, label=imported[1] if imported else profile_id,
                             image_size=intrinsics['image_size'], model=intrinsics['model'],
                             holdout_rms_px=intrinsics.get('holdout_rms_px')))
    return dict(square_mm=square_mm(app), board_above_table_mm=board_height_mm(app),
                board=dict(columns=BOARD['width'], rows=BOARD['height']), profiles=profiles,
                live_profiles=app.config.get(LIVE_PROFILE_KEY, {}))


def store_square(app, measured):
    with app.lock:
        config = read_json(app.config_path)
        if config.get(SQUARE_KEY) != measured:
            config[SQUARE_KEY] = measured
            dump_json(app.config_path, config)
        app.config[SQUARE_KEY] = measured


def save(app, data):
    if 'board_above_table_mm' in data:
        store_board_height(app, data['board_above_table_mm'])
    if 'square_mm' in data or 'board_above_table_mm' not in data:
        app.set_table_square(validate_square(data.get('square_mm')))
    return state(app)


def _digest(profile):
    data = json.dumps(profile, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(data.encode('utf-8')).hexdigest()[:16]


def bind_live_profile(app, role, profile_id):
    from .live_exo import ROLES
    from .exo_calibration import load_intrinsics

    if role not in ROLES or not isinstance(profile_id, str):
        raise ValueError('请选择 EXO 和对应的内参档案')
    with app.devices.lock, app.lock:
        if app.devices.session:
            raise ValueError('录制中不能更换 EXO 内参')
        saved = read_json(app.config_path)
        bindings = dict(saved.get(LIVE_PROFILE_KEY) or {})
        if profile_id:
            feed = app.devices.exo.feeds.get(role)
            path = app.exo_intrinsics().get(profile_id)
            if not feed or path is None:
                raise ValueError('请先连接该 EXO，并在 00 添加对应内参')
            profile = read_profile(path)
            with feed.lock:
                shape = feed.shape
            if shape:
                load_intrinsics(profile, shape)
            bindings[role] = dict(source_id=feed.source['id'], profile_id=profile_id, sha256=_digest(profile))
        else:
            bindings.pop(role, None)
        saved[LIVE_PROFILE_KEY] = bindings
        dump_json(app.config_path, saved)
        app.config[LIVE_PROFILE_KEY] = bindings
        if app.capture_world is not None:
            app.capture_world.exo_profile_changed()
    return dict(live_profiles=bindings)


def live_records(app, bindings):
    if not bindings:
        return {}
    profiles = app.exo_intrinsics()
    records = {}
    for role, binding in bindings.items():
        try:
            profile = read_profile(profiles[binding['profile_id']])
            if _digest(profile) == binding['sha256']:
                records[role] = profile
        except (OSError, KeyError, TypeError, ValueError):
            continue
    return records


def import_profiles(app):
    chosen = station_paths.choose('exo_profile_files', app.config_base, str(app.exo_profiles))
    validated = {}
    for name in chosen:
        path = Path(name)
        if path.suffix.lower() != '.json':
            raise ValueError('请选择 EXO 内参 JSON')
        try:
            record = read_profile(path)
            identifier = _digest(record)
        except (OSError, ValueError, TypeError) as error:
            raise ValueError(f'{path.name} 无法用作相机内参。{error}') from error
        validated.setdefault(identifier, (path.stem[:80], record))
    added = _save_profiles(app, validated)
    return dict(state(app), added=added, selected=len(chosen))


def _save_profiles(app, profiles):
    added = []
    with app.lock:
        for identifier, (label, record) in profiles.items():
            existing = next((path for path in app.exo_profiles.glob(f'*--{identifier}.json')
                             if path.is_file() and not path.is_symlink()), None)
            if existing is not None:
                if _digest(read_profile(existing)) != identifier:
                    raise ValueError(f'内参库中的 {existing.name} 内容已变化，请检查档案')
                continue
            destination = app.exo_profiles / f'{label}--{identifier}.json'
            if destination.is_symlink():
                raise ValueError(f'无法写入内参库中的 {destination.name}')
            dump_json(destination, record)
            added.append(destination.name)
    return added


def calibrate_video(app):
    chosen = station_paths.choose('exo_video_files', app.config_base, str(app.exo_root))
    if not chosen:
        return {'job': None}
    if len(chosen) != 1:
        raise ValueError('每次请选择一段来自同一台相机的标定录像')
    path = Path(chosen[0]).resolve(strict=True)
    if path.suffix.lower() not in station_paths.FILE_TYPES['exo_video_files'] or not path.is_file():
        raise ValueError('请选择 MP4、MOV 或 M4V 标定录像')

    square = square_mm(app)
    def work(progress):
        original = path.stat()
        profile = calibrate_intrinsics(path, square_mm=square, progress=progress)
        after = path.stat()
        if (original.st_size, original.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError('标定录像在处理中发生变化，请复制完成后重试')
        added = _save_profiles(app, {_digest(profile): (path.stem[:80], profile)})
        return dict(state(app), added=added, holdout_rms_px=profile['intrinsics']['holdout_rms_px'],
                    calibration_views=profile['calibration_views'], holdout_views=profile['holdout_views'])

    return {'job': app.run_job('EXO 录像内参标定', work)}
