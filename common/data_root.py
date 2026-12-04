"""The one data root of the workbench (2026-12-01, storage plan; user: everything the workbench produces lives under
the 'data saving location' shown at the bottom of the capture page, which is editable).

    import data_root
    data_root.layer('tmp')       # <root>/tmp      new: temp files of services and compute children
    data_root.layer('cache')     # <root>/cache    new: pure caches (regenerable)
    data_root.layer('logs')      # <root>/logs     new: service and job logs
    data_root.layer('backups')   # <root>/backups  new: backups before changes
    data_root.child_env()        # os.environ copy with TEMP/TMP/TMPDIR and pure-cache variables under the root
    data_root.apply()            # the same, set in this process (children started with os.environ inherit it)

Existing data is NOT moved by this module. The layers that already hold data return where it is today (compatibility
mapping; TODO storage plan: move them under the root after the 'read through layer()' stage):
    raw       -> <root>/sessions                       (already under the root)
    delivery  -> <project>/data/ego/derived            TODO move to <root>/delivery
    results   -> <project>/outputs/.../viewer/computed TODO move to <root>/results
    library   -> <project>/outputs/.../viewer/objects07 TODO move to <root>/library

Model weights are framework, not produced data: they stay in the project folder (models_root(), default
<project>/runtime/models). TORCH_HOME / HF_HOME / TRANSFORMERS_CACHE / HUGGINGFACE_HUB_CACHE / PIP_CACHE_DIR point at
weight or package stores (as does XDG_CACHE_HOME through ~/.cache), so child_env() does not change them (no re-download); the model plan moves them later.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
CONFIG = PROJECT / 'code' / 'ego_capture' / 'capture_config.json'
DEFAULT_ROOT = PROJECT / 'outputs' / 'capture-station'   # legacy caller compatibility
VIEWER = PROJECT / 'outputs' / 'toporetarget-human-pilot-20261026' / 'viewer'
NEW_LAYERS = ('tmp', 'cache', 'logs', 'backups', 'exports', 'experiments')
# exports: downloadable packages, kept 7 days; experiments: E1 and other experiment threads (<layer>/<thread>/...),
# never cleaned automatically -- kept until the owning thread claims them
LEGACY_LAYERS = {'raw': lambda r: r / 'sessions', 'delivery': lambda r: data_workspace() / 'data' / 'ego' / 'derived',
                 'results': lambda r: viewer_data() / 'computed', 'library': lambda r: viewer_data() / 'objects07'}
LAYOUT = Path('configs') / 'data-layout.json'      # {"dataWorkspace": <absolute, or relative to the code root>}
VIEWER_REL = Path('outputs') / 'toporetarget-human-pilot-20261026' / 'viewer'
# temp and pure caches only (regenerable): {variable: sub-path under the root}
TEMP_VARS = ('TEMP', 'TMP', 'TMPDIR')
# XDG_CACHE_HOME is NOT moved yet: the libraries that fall back to it (torch hub, huggingface) keep weights there
# (~/.cache/huggingface/hub, ~/.cache/torch/checkpoints); it moves with the model plan.
CACHE_VARS = {'MPLCONFIGDIR': 'cache/matplotlib', 'CUDA_CACHE_PATH': 'cache/cuda', 'NUMBA_CACHE_DIR': 'cache/numba'}
DISK_WARN_GB = dict(root=20.0, code=10.0)        # data root's drive, compute root's drive (no C: check)


def root(config=CONFIG):
    """The data root: capture_config.json output_root (relative to the project folder), else the default."""
    try:
        value = json.loads(Path(config).read_text(encoding='utf-8')).get('output_root')
    except (OSError, ValueError):
        value = None
    if not value:
        return data_workspace() / 'outputs' / 'capture-station'
    value = Path(value)
    return value if value.is_absolute() else (data_workspace() / value)


def layer(name, base=None):
    """Folder of one layer (created for the new layers)."""
    base = root() if base is None else Path(base)
    if name in LEGACY_LAYERS:
        return LEGACY_LAYERS[name](base)
    if name not in NEW_LAYERS:
        raise ValueError(f'unknown data layer: {name}')
    path = base / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def code_root():
    """The compute root (code, models, environments, configuration): EGO_CODE_ROOT, else the exported repository."""
    return Path(os.environ.get('EGO_CODE_ROOT') or PROJECT)


def runtime_root():
    """<code root>/runtime (EGO_RUNTIME_ROOT overrides)."""
    return Path(os.environ.get('EGO_RUNTIME_ROOT') or code_root() / 'runtime')


def isaac_root():
    """Isaac Sim 6.1 install: EGO_ISAAC61_ROOT, else <runtime>/isaac61-local/isaac-sim-6.1.0 (same as
    source04_batch_front.isaac61_root)."""
    return Path(os.environ.get('EGO_ISAAC61_ROOT') or runtime_root() / 'isaac61-local' / 'isaac-sim-6.1.0')


def models_root():
    """Framework model weights (separate from the data root): EGO_MODELS_ROOT, else <runtime>/models."""
    return Path(os.environ.get('EGO_MODELS_ROOT') or runtime_root() / 'models')


def model_path(name):
    """Path of one model: its entry in <models root>/models.json ({"models": {name: {"path": ...}}} or
    {name: {"path": ...}}, path relative to the models root or absolute), else <models root>/<name>. Never downloads."""
    base = models_root()
    try:
        index = json.loads((base / 'models.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        index = {}
    entries = index.get('models', index) if isinstance(index, dict) else {}
    entry = entries.get(name) if isinstance(entries, dict) else None
    path = entry.get('path') if isinstance(entry, dict) else entry if isinstance(entry, str) else None
    return (base / path) if path else base / name


def child_env(base=None, data=None):
    """A copy of `base` (default os.environ) for services and compute children: temp under <root>/tmp, pure caches
    under <root>/cache. Weight / package stores (TORCH_HOME, HF_HOME, PIP_CACHE_DIR, ...) are left as they are."""
    data = root() if data is None else Path(data)
    env = dict(os.environ if base is None else base)
    tmp = data / 'tmp'
    tmp.mkdir(parents=True, exist_ok=True)
    for name in TEMP_VARS:
        env[name] = str(tmp)
    for name, sub in CACHE_VARS.items():
        (data / sub).mkdir(parents=True, exist_ok=True)
        env[name] = str(data / sub)
    return env


def apply(data=None):
    """Set child_env() in this process (every child started from os.environ inherits it)."""
    env = child_env(data=data)
    for name in (*TEMP_VARS, *CACHE_VARS):
        os.environ[name] = env[name]
    tempfile.tempdir = None                       # re-read TEMP on the next tempfile call
    return {name: env[name] for name in (*TEMP_VARS, *CACHE_VARS)}


def disk_status(data=None):
    """Free space of the data root's drive and the compute root's drive, and whether each is below its threshold."""
    data = root() if data is None else Path(data)
    out = {}
    for key, path in (('root', data.anchor or str(data)), ('code', code_root().anchor or str(code_root()))):
        try:
            free = shutil.disk_usage(path).free / 2 ** 30
        except OSError:
            continue
        out[key] = dict(path=path, freeGb=round(free, 2), warnBelowGb=DISK_WARN_GB[key], low=free < DISK_WARN_GB[key])
    return out


# ---- mirror layout (2026-12-02) -------------------------------------------------------------------------------------
# Relative paths retain their historical meaning in the split workspace.

def _layout():
    try:
        return json.loads((code_root() / LAYOUT).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def data_workspace():
    """Folder that holds the data in the old relative layout: EGO_DATA_WORKSPACE, else configs/data-layout.json
    dataWorkspace, else a sibling named after the compute root with a -data suffix."""
    value = os.environ.get('EGO_DATA_WORKSPACE') or _layout().get('dataWorkspace')
    if not value:
        code = code_root().resolve()
        return code.with_name(code.name + '-data')
    value = Path(value)
    return value if value.is_absolute() else code_root() / value


def viewer_data():
    """The viewer's data folders (computed/, objects07/, ego-downloads/, local-service/jobs/) live here."""
    return data_workspace() / VIEWER_REL


def data_path(relative):
    """A workspace-relative data path ('outputs/...', 'data/...') under the data workspace."""
    return data_workspace() / relative


def _counterpart(base):
    """The data-workspace folder that mirrors `base` (a folder under the code root), or None."""
    base = Path(base)
    try:
        return data_workspace() / base.relative_to(code_root())
    except ValueError:
        try:
            return data_workspace() / base.resolve().relative_to(code_root().resolve())
        except ValueError:
            return None


def rel(path, base):
    """path.relative_to(base) for a code-root base, also when path is the mirrored data under the data workspace (the
    relative string is the same either way)."""
    path = Path(path)
    try:
        return path.relative_to(base)
    except ValueError:
        other = _counterpart(base)
        if other is not None:
            try:
                return path.relative_to(other)
            except ValueError:
                pass
        vp, vb = _virtual(path), _virtual(base)
        if vp is not None and vb is not None:
            return vp.relative_to(vb)          # raises ValueError like Path.relative_to when not inside
        raise


def within(path, base):
    """path.is_relative_to(base), also accepting the mirrored data folder of a code-root base."""
    path = Path(path)
    if path.is_relative_to(base):
        return True
    other = _counterpart(base)
    return other is not None and path.is_relative_to(other)


def resolve(path):
    """Resolve manifest paths across the code/data split and earlier workspace layouts."""
    text = str(path).replace(chr(92), '/')
    parts = text.split('/')
    if len(parts) >= 3 and parts[0].endswith(':') and parts[1].lower() == 'diss':
        kind = parts[2].lower()
        relative = '/'.join(parts[2:])
        if kind == 'runtime':
            return runtime_root().joinpath(*parts[3:])
        if kind in ('outputs', 'data'):
            candidate = data_workspace() / relative
            code = code_root() / relative
            return code if not candidate.exists() and code.exists() else candidate
        return code_root() / relative
    if text.lower().startswith(('outputs/', 'data/')):
        candidate = data_workspace() / text
        code = code_root() / text
        return code if not candidate.exists() and code.exists() else candidate
    return Path(path)


_DATA_HEADS = ('viewer/computed', 'viewer/objects07', 'viewer/ego-downloads', 'computed', 'objects07', 'ego-downloads',
               'outputs', 'data', 'local-service/jobs')


def join(base, relative):
    """base / relative for a code-root base joined with a stored or computed relative path: the code path when it
    exists, else the same relative path under the mirrored data folder when that exists or the path names data (so a
    new data file is written to the data workspace)."""
    base = Path(base)
    code = base / relative
    if code.exists():
        return code
    other = _counterpart(base)
    if other is None:
        return code
    data = other / relative
    if data.exists():
        return data
    text = str(relative).replace(chr(92), '/').lstrip('./')
    try:
        where = base.resolve().relative_to(code_root().resolve()).as_posix()
    except ValueError:
        where = ''
    full = (where + '/' + text).lstrip('/')
    if text.startswith(_DATA_HEADS) or any(h in full for h in ('/computed/', '/objects07/', '/ego-downloads/', 'capture-station',
                                                                'data/ego/', 'local-service/jobs')):
        return data
    return code


def data_dir(base):
    """The data folder for a folder argument: the mirrored data-workspace folder when `base` is under the code root
    (the default VIEWER / ROOT / page folder), else `base` itself (a caller-supplied folder, e.g. a test's tmp_path)."""
    other = _counterpart(base)
    return Path(base) if other is None else other


def _virtual(path):
    """path relative to the code root or the data workspace (the same relative path in both trees), else None."""
    p = Path(path).resolve()
    for r in (code_root(), data_workspace()):
        try:
            return p.relative_to(Path(r).resolve())
        except ValueError:
            pass
    return None


def relpath(path, base):
    """os.path.relpath(path, base) as if code root and data workspace were one tree (the mirror layout): a link from a
    data folder to page code, or from page code to data, keeps the relative form it had before the split."""
    import os
    vp, vb = _virtual(path), _virtual(base)
    if vp is not None and vb is not None:
        return os.path.relpath(Path('/') / vp, Path('/') / vb)
    return os.path.relpath(path, base)


def touch_map_dir(viewer=None):
    """Folder of the 03 operator touch maps (<recordingId>.json): written by 8796 (touch_map_store), read by 03
    (hand03_touch). Data, so under the viewer data folder; a caller-supplied viewer folder outside the code root
    (tests) is used as is."""
    base = viewer_data() if viewer is None else data_dir(viewer)
    return Path(base) / 'hand03-touch-map'


def env_python(name):
    """Interpreter of a Python env by name (configs/envs.json, 2026-12-02): merged names (ego-main, ego-gpu, ego-recon,
    isaac61) or old names (diss, perception-gpu, fpose-gpu, p2p, gtsam) through `aliases`. An entry in `active` pins
    an old interpreter until the switch; EGO_ENV_<NAME> (name upper-cased, '-' -> '_') overrides one env."""
    import sys as _sys
    override = os.environ.get('EGO_ENV_' + name.upper().replace('-', '_'))
    if override:
        return Path(override)
    try:
        cfg = json.loads((code_root() / 'configs' / 'envs.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        cfg = {}
    active = cfg.get('active') or {}
    if name in active:
        value = Path(os.path.expandvars(active[name]))
        return value if value.is_absolute() else code_root() / value
    merged = (cfg.get('aliases') or {}).get(name, name)
    entry = (cfg.get('envs') or {}).get(merged) or {}
    rel = entry.get('linux-64' if _sys.platform.startswith('linux') else 'win-64')
    if not rel:
        raise KeyError(f'no interpreter for env {name!r} on this platform (configs/envs.json)')
    value = Path(os.path.expandvars(rel))
    if value.is_absolute():
        return value
    return runtime_root() / rel[len('runtime/'):] if rel.startswith('runtime/') else code_root() / rel


def env_subprocess_env(name_or_python, base_env=None):
    r"""Environment for a child process run with a conda env's python without `conda activate` (2026-12-02): the
    env's folders go to the front of PATH in conda-activate order (<env>, Library\mingw-w64\bin, Library\usr\bin,
    Library\bin, Scripts, bin) and CONDA_PREFIX is set. A conda-forge numpy / scipy / gtsam loads its BLAS and other
    DLLs from Library\bin; without it numpy.linalg crashes the process (0xc06d007f). The merged envs also activate
    themselves (site-packages/_ego_conda_activate.py), so this is the belt to that brace. Linux: PATH gets <env>/bin."""
    python = Path(name_or_python) if ('/' in str(name_or_python) or chr(92) in str(name_or_python)) else env_python(name_or_python)
    env = dict(os.environ if base_env is None else base_env)
    prefix = python.parent if python.parent.name.lower() not in ('scripts', 'bin') else python.parent.parent
    if os.name == 'nt':
        dirs = [prefix, prefix / 'Library/mingw-w64/bin', prefix / 'Library/usr/bin', prefix / 'Library/bin',
                prefix / 'Scripts', prefix / 'bin']
    else:
        dirs = [prefix / 'bin']
    current = env.get('PATH', '').split(os.pathsep)
    front = [str(d) for d in dirs if d.is_dir() and str(d) not in current]
    env['PATH'] = os.pathsep.join(front + current)
    if (prefix / 'conda-meta').is_dir():
        env['CONDA_PREFIX'] = str(prefix)
    return env
