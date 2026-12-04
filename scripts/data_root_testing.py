"""Test isolation for the mirror layout (2026-12-02).

Since the mirror layout, code reads and writes data through data_root.data_workspace() / viewer_data() instead of the
module constants (ROOT, VIEWER, PAGE, ...) next to the code. Tests that redirect those constants to tmp_path with
monkeypatch.setattr therefore no longer redirected the data, and wrote test segments into the real computed folder.

install(monkeypatch) wraps monkeypatch.setattr for one test: when a test points a code-root constant at a folder, the
matching data_root function follows it for that test (and is restored with the rest of the monkeypatch). Used by the
autouse fixtures in scripts/conftest.py, viewer/compute/conftest.py and viewer/local-service/conftest.py.
"""
from pathlib import Path

import data_root

# constant name -> (data_root function, how the patched value maps to it)
_ROOTS = ('ROOT', 'PROJECT', 'PROJECT_ROOT', 'REPO', 'REPO_ROOT', 'WORKSPACE', 'WORKSPACE_ROOT', '_ROOT')
_FOLLOW = {**{n: ('data_workspace', lambda v: v) for n in _ROOTS},
           'VIEWER': ('viewer_data', lambda v: v), 'V': ('viewer_data', lambda v: v),
           'PAGE': ('viewer_data', lambda v: v / 'viewer'), 'VIEW': ('viewer_data', lambda v: v / 'viewer'),
           'COMPUTED': ('viewer_data', lambda v: v.parent)}


def _real(path):
    """True when a test points the constant at the real project folders themselves (then nothing is redirected).
    tmp_path may itself live under the code root or data workspace (pytest basetemp on E:), so containment is not the
    test -- only equality with a real folder is."""
    real = set()
    for base in (data_root.code_root(), data_root.data_workspace()):
        viewer = Path(base) / data_root.VIEWER_REL
        real |= {Path(base), viewer, viewer.parent, viewer / 'computed', viewer / 'objects07'}
    real |= {data_root.VIEWER, data_root.PROJECT}
    try:
        resolved = {p.resolve() for p in real}
        return Path(path).resolve() in resolved
    except OSError:
        return False


def install(monkeypatch):
    original = monkeypatch.setattr

    def setattr_following(target, name=None, value=None, *args, **kwargs):
        original(target, name, value, *args, **kwargs)
        if isinstance(target, str) or target is data_root or name not in _FOLLOW:
            return
        if not isinstance(value, Path) or _real(value):
            return
        func, convert = _FOLLOW[name]
        folder = convert(value)
        # viewer_data() looks data_workspace() up at call time, so it follows a patched workspace by itself
        original(data_root, func, lambda: folder)

    monkeypatch.setattr = setattr_following
