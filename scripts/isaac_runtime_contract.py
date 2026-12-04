"""Versioned simulator identity; never substitute a different Isaac runtime."""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/ego-isaac-runtimes.json'


# Isaac Sim 5.1 retired 2026-11-30 (owner: keep only 6.1); a request naming it is refused (HTTP 410 in the service).
RETIRED_VERSIONS = {'5.1.0': 'Isaac Sim 5.1 已退役（2026-11-30，只保留 Isaac Sim 6.1）；请选择 Isaac Sim 6.1'}
CURRENT_VERSION = '6.1.0'


class RetiredRuntime(ValueError):
    """A request for a retired Isaac Sim runtime."""


def version(selection):
    value = selection.get('isaacVersion', CURRENT_VERSION)
    if value in RETIRED_VERSIONS:
        raise RetiredRuntime(RETIRED_VERSIONS[value])
    if value != CURRENT_VERSION:
        raise ValueError('Unsupported Isaac Sim version: ' + str(value))
    return value


def matches(record, selection):
    # A record without a version is a 5.1-era record (5.1 was the old default): never a match for a current selection.
    return record.get('isaacVersion', record.get('selection', {}).get('isaacVersion', '5.1.0')) == version(selection)


def execution_runtime(selection):
    selected = version(selection)
    runtime = json.loads(CONFIG.read_text(encoding='utf-8'))['runtimes'][selected]
    if runtime['workflowReady'] is not True:
        raise ValueError('Isaac Sim '+selected+': '+runtime['executionBlocker'])
    if runtime['location']=='configured_project_server':
        if not (_data_root.join(ROOT, runtime['adapter'])).is_file():raise ValueError('Remote Isaac adapter is missing')
        return runtime
    python = _data_root.resolve(runtime['python'])
    if not python.is_file():
        raise ValueError('The selected Isaac runtime is missing: '+str(python))
    return runtime
