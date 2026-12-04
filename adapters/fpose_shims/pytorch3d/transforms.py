"""Re-implementations of the pytorch3d rotation helpers used by FoundationPose."""
import torch
import torch.nn.functional as F


def _hat(v):
    z = torch.zeros_like(v[:, 0])
    return torch.stack([torch.stack([z, -v[:, 2], v[:, 1]], -1),
                        torch.stack([v[:, 2], z, -v[:, 0]], -1),
                        torch.stack([-v[:, 1], v[:, 0], z], -1)], 1)


def so3_exp_map(log_rot, eps=1e-4):
    """Rodrigues formula; same convention as pytorch3d.transforms.so3_exp_map."""
    nrms = (log_rot * log_rot).sum(1)
    theta = torch.clamp(nrms, eps).sqrt()
    fac1 = theta.sin() / theta
    fac2 = (1. - theta.cos()) / (theta * theta)
    skews = _hat(log_rot)
    skews_sq = torch.bmm(skews, skews)
    eye = torch.eye(3, dtype=log_rot.dtype, device=log_rot.device)[None]
    return fac1[:, None, None] * skews + fac2[:, None, None] * skews_sq + eye


def rotation_6d_to_matrix(d6):
    """Gram-Schmidt; same convention as pytorch3d (rows b1, b2, b3)."""
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


def _unsupported(*args, **kwargs):
    raise NotImplementedError('not provided by the S2 pytorch3d shim')


se3_exp_map = se3_log_map = matrix_to_axis_angle = _unsupported
matrix_to_euler_angles = euler_angles_to_matrix = _unsupported


def so3_log_map(R, eps=1e-4, cos_bound=1e-4):
    """Rotation matrices (B,3,3) -> axis-angle (B,3); pytorch3d convention (V-HOP adapter)."""
    cos = ((R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2] - 1) / 2).clamp(-1 + cos_bound, 1 - cos_bound)
    theta = torch.acos(cos)
    v = torch.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], -1)
    return v * (theta / (2 * torch.sin(theta)).clamp_min(eps))[:, None]
