"""ego (2026-12-02): conda-activation PATH for direct runs of this env's python (no `conda activate`).
Same order as conda activate on Windows; DLL dependencies of numpy/scipy/gtsam etc. live in Library\bin.
Loaded from 00-ego-conda-activate.pth; see docs/envs.md."""
import os
import sys


def _activate():
    prefix = os.path.dirname(sys.executable)
    dirs = [prefix] + [os.path.join(prefix, *sub.split('/')) for sub in
                       ('Library/mingw-w64/bin', 'Library/usr/bin', 'Library/bin', 'Scripts', 'bin')]
    current = os.environ.get('PATH', '').split(os.pathsep)
    front = [d for d in dirs if os.path.isdir(d) and d not in current]
    if front:
        os.environ['PATH'] = os.pathsep.join(front + current)
    os.environ.setdefault('CONDA_PREFIX', prefix)
    lib = os.path.join(prefix, 'Library', 'bin')
    if hasattr(os, 'add_dll_directory') and os.path.isdir(lib):
        try:
            os.add_dll_directory(lib)
        except OSError:
            pass


_activate()
