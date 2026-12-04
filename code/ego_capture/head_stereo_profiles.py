"""Compatibility alias for the shared head_stereo_profiles archive."""

import sys

from ego_hand import head_stereo_profiles as _implementation

sys.modules[__name__] = _implementation
