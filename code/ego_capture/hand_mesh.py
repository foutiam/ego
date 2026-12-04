"""Compatibility alias for 01 hand calibration. Implementation lives in ego_hand.hand_mesh."""

import sys

from ego_hand import hand_mesh as _implementation

sys.modules[__name__] = _implementation
