"""Compatibility alias for 01 hand calibration. Implementation lives in ego_hand.glove_surface_weights."""

import sys

from ego_hand import glove_surface_weights as _implementation

sys.modules[__name__] = _implementation
