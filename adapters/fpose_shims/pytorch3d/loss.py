"""pytorch3d.loss placeholder (training-only losses; V-HOP inference does not call them)."""
from .transforms import _unsupported as chamfer_distance, _unsupported as mesh_normal_consistency
