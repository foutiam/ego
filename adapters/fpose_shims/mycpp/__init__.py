"""Python replacement for FoundationPose mycpp.cluster_poses (rotation-grid de-duplication)."""
import numpy as np


def cluster_poses(angle_diff_deg, dist_diff, poses_in, symmetry_tfs):
    """Greedy: keep a pose unless a kept pose is within angle_diff (min over symmetries) and dist_diff."""
    poses_in = np.asarray(poses_in, float)
    sym = np.asarray(symmetry_tfs, float)
    kept = []
    cos_thr = np.cos(np.deg2rad(angle_diff_deg))
    for pose in poses_in:
        ok = True
        for other in kept:
            if np.linalg.norm(pose[:3, 3] - other[:3, 3]) > dist_diff:
                continue
            for s in sym:
                r = (other @ s)[:3, :3].T @ pose[:3, :3]
                if (np.trace(r) - 1) / 2 >= cos_thr:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            kept.append(pose)
    return kept
