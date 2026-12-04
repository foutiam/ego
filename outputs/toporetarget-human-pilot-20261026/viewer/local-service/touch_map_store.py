"""Read/write the 03 touch map of one recording: viewer/hand03-touch-map/<recordingId>.json.

The editor sends {parentSha256, map}; a write succeeds only when parentSha256 matches the file on
disk (null when creating), so two editors never overwrite each other silently.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import threading

SCHEMA = 'ego-03-touch-map-v1'
RECORDING_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}')
MAX_BYTES = 8 * 1024 * 1024
_write_lock = threading.Lock()


class NotFound(LookupError):
    pass


class Conflict(Exception):
    def __init__(self, current):
        super().__init__('触觉映射已被其他编辑修改，请重新读取后再保存')
        self.current = current


def map_path(viewer, recording_id, known_recordings):
    """The map file of a registered recording; rejects malformed ids and paths outside the folder."""
    if not isinstance(recording_id, str) or not RECORDING_ID.fullmatch(recording_id):
        raise ValueError('Invalid recording id')
    if recording_id not in known_recordings():
        raise NotFound('Unknown recording')
    import data_root as _data_root   # same folder 03 reads (data_root.touch_map_dir, 2026-12-02)
    root = _data_root.touch_map_dir(viewer).resolve()
    path = (root / f'{recording_id}.json').resolve()
    if path.parent != root:
        raise ValueError('Touch map path escapes its folder')
    return path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_map(path):
    if not path.is_file():
        return dict(exists=False, sha256=None, map=None)
    data = path.read_bytes()
    return dict(exists=True, sha256=digest(data), map=json.loads(data.decode('utf-8')))


def write_map(path, body, check=None):
    """Compare-and-swap write. check(map) runs first (the same rule a 03 run applies); a map that fails it is
    refused and the file on disk stays as it was."""
    if set(body) - {'parentSha256', 'map'} or 'map' not in body or 'parentSha256' not in body:
        raise ValueError('Expected {parentSha256, map}')
    value, parent = body['map'], body['parentSha256']
    if not isinstance(value, dict) or value.get('schema') != SCHEMA:
        raise ValueError(f'map.schema must be {SCHEMA}')
    if parent is not None and (not isinstance(parent, str) or not re.fullmatch(r'[0-9a-f]{64}', parent)):
        raise ValueError('parentSha256 must be a sha256 hex string or null')
    if check is not None:
        check(value)
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8') + b'\n'
    if len(data) > MAX_BYTES:
        raise ValueError('Touch map exceeds the size limit')
    with _write_lock:  # compare-and-swap: the parent check and the replace happen together
        current = digest(path.read_bytes()) if path.is_file() else None
        if parent != current:
            raise Conflict(current)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + '.tmp')
        tmp.write_bytes(data)
        os.replace(tmp, path)
    return dict(exists=True, sha256=digest(data), parentSha256=parent)
