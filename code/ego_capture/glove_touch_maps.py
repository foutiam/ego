"""Compatibility alias for 01 hand calibration. Implementation lives in ego_hand.glove_touch_maps."""

import sys

from ego_hand import glove_touch_maps as _implementation

sys.modules[__name__] = _implementation
