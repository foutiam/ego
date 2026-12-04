"""Compatibility alias for the shared wrist_profiles archive."""

import sys

from ego_hand import wrist_profiles as _implementation

sys.modules[__name__] = _implementation
