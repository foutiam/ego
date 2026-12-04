"""Load workflow modules from the exported source tree for node CLIs and import checks."""
from pathlib import Path
import sys


def configure():
    root = Path(__file__).resolve().parents[1]
    viewer = root / "outputs" / "toporetarget-human-pilot-20261026" / "viewer"
    paths = root / "scripts", root / "code", viewer / "compute", viewer / "local-service"
    for path in reversed(paths):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    return root
