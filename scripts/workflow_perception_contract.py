"""Shared timeout and payload I/O for recorded-perception jobs."""
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

DEFAULT_LIMIT_S = 180.


class PerceptionTimeout(TimeoutError):
    """The run exceeded its registered time limit (method timeoutS)."""


def method_limit_s(stage, method):
    """Time limit of one recorded-perception run: the registry row's timeoutS (node = stage), else 180 s."""
    try:
        from workflow_method_registry import nodes
        value = ((nodes().get(stage) or {}).get('methods') or {}).get(method, {}).get('timeoutS')
    except (ImportError, OSError, ValueError, KeyError, AttributeError):
        value = None
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else DEFAULT_LIMIT_S


def finite_json(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(item) for item in value]
    return value


def publish_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False, mode='w', encoding='utf-8') as stream:
        temp = Path(stream.name)
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
