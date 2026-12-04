"""Discover saved Ego and Capture Station recordings without processing raw data."""

import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import json
from pathlib import Path
import tempfile


ROOT = Path(__file__).resolve().parents[1]
RAW = _data_root.data_workspace() / 'data/ego/raw/sessions'
CATALOG = _data_root.data_workspace() / 'data/ego/recordings.json'
STATION_CONFIG = ROOT / 'code/ego_capture/capture_config.json'
ACTIVE_STATUSES = {'recording', 'capturing', 'running'}
SAVED_STATUSES = {'recorded', 'saved', 'complete', 'completed', 'finished', 'closed'}


def _read_json(path):
    value = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(value, dict):
        raise ValueError(f'{path.name} must contain a JSON object')
    return value


def _station_sessions():
    try:
        output_root = _read_json(STATION_CONFIG).get('output_root')
        if not output_root:
            return None
        sessions = (_data_root.join(ROOT, output_root) / 'sessions').resolve()
    except (OSError, ValueError, TypeError):
        return None
    if _data_root.within(sessions, ROOT):
        return sessions
    return None


def _session_folders(root):
    if root is None or not root.is_dir() or not _data_root.within(root.resolve(), ROOT):
        return {}
    return {
        folder.name: folder
        for folder in root.iterdir()
        if folder.is_dir() and folder.resolve().parent == root.resolve()
        and _session_file(folder, 'metadata.json')
    }


def _session_file(folder, filename):
    path = folder / filename
    if not _data_root.within(path.resolve(), folder.resolve()):
        return False
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _station_state(folder, metadata):
    try:
        station_metadata = _read_json(folder / 'metadata.json')
    except (OSError, ValueError):
        return None
    if (station_metadata.get('session_id') != metadata.get('session_id')
            or station_metadata.get('start_host_ns') != metadata.get('start_host_ns')
            or station_metadata.get('start_mono_ns') != metadata.get('start_mono_ns')):
        return None
    try:
        processed = _read_json(folder / 'derived/quality.json').get('session_id') == folder.name
    except (OSError, ValueError):
        processed = False
    try:
        reviewed = _read_json(folder / 'annotations.json').get('reviewed') is True
    except (OSError, ValueError):
        reviewed = False
    return dict(processed=processed, reviewed=reviewed)


def _recording(folder, station_folder):
    metadata_file = folder / 'metadata.json'
    metadata = _read_json(metadata_file)
    issues = []
    if metadata.get('session_id', folder.name) != folder.name:
        issues.append('session_identity_mismatch')
    status = metadata.get('status')
    if status in ACTIVE_STATUSES:
        issues.append('capture_still_running')
    elif status not in SAVED_STATUSES:
        issues.append('capture_not_confirmed_saved')

    required = ['calibration.json', 'glove.bin']
    camera_names = ('camera.bin', 'camera.mcap', 'cam0.mp4', 'videos/cam0.mp4')
    if folder == station_folder:
        required.extend(('camera-reads.csv', 'glove-reads.csv'))
        camera_names = ('camera.bin',)
    issues.extend('missing_' + name for name in required if not _session_file(folder, name))
    camera = next((name for name in camera_names if _session_file(folder, name)), None)
    if camera is None:
        issues.append('missing_camera_stream')
    if metadata.get('start_host_ns') is None or (
            folder == station_folder and metadata.get('start_mono_ns') is None):
        issues.append('missing_clock_origin')

    metadata_stat = metadata_file.stat()
    row = dict(
        sessionId=folder.name,
        path=_data_root.rel(folder, ROOT).as_posix(),
        status='needs_input' if issues else 'ready_for_alignment',
        issues=issues,
        durationS=metadata.get('duration_s'),
        objectId=metadata.get('object_id'),
        sceneId=metadata.get('scene_id'),
        split=metadata.get('split'),
        sourceHand=metadata.get('hand'),
        cameraStream=camera,
        clockAlignment=metadata.get('clock_alignment'),
        physicalExposureSyncQualified=False,
        evidenceClass='original_capture',
        alignmentComputed=False,
        derivedDirectory='data/ego/derived/' + folder.name,
        metadataSize=metadata_stat.st_size,
        metadataModifiedNs=metadata_stat.st_mtime_ns,
    )
    if station_folder is not None:
        station = _station_state(station_folder, metadata)
        if station is not None:
            row['captureStation'] = station
    return row


def _publish(result):
    text = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    if CATALOG.exists() and CATALOG.read_text(encoding='utf-8') == text:
        return
    CATALOG.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
            mode='w', encoding='utf-8', newline='\n', dir=CATALOG.parent, delete=False,
            prefix=CATALOG.name + '.', suffix='.tmp') as stream:
        temporary = Path(stream.name)
        stream.write(text)
    try:
        temporary.replace(CATALOG)
    finally:
        temporary.unlink(missing_ok=True)


def scan(*, publish=True):
    from workflow_segments import IDENTIFIER, Segments

    registry = Segments()
    station_root = _station_sessions()
    station_folders = _session_folders(station_root)
    folders = {**station_folders, **_session_folders(RAW)}
    sessions = []
    for session_id, folder in sorted(folders.items()):
        if IDENTIFIER.fullmatch(session_id) and registry.is_removed(session_id):
            continue
        try:
            sessions.append(_recording(folder, station_folders.get(session_id)))
        except (OSError, TypeError, ValueError) as error:
            sessions.append(dict(sessionId=session_id, path=_data_root.rel(folder, ROOT).as_posix(),
                                 status='needs_input', issues=['invalid_metadata'], message=str(error)))
    result = dict(
        schema='ego-recording-discovery-v1',
        projectRoot=str(ROOT),
        rawFolder=_data_root.rel(RAW, ROOT).as_posix(),
        captureStationRawFolder=_data_root.rel(station_root, ROOT).as_posix() if station_root else None,
        sessions=sessions,
        discoveryRunsProcessing=False,
        rawUnmodified=True,
        alignedCandidatesStoredSeparately=True,
    )
    if publish:
        _publish(result)
    return result
