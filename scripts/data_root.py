"""Compatibility import for entry scripts that already use the shared framework."""
from pathlib import Path
import sys

root = str(Path(__file__).resolve().parents[1])
if root not in sys.path:
    sys.path.insert(0, root)

from common import data_root as _implementation

sys.modules[__name__] = _implementation
