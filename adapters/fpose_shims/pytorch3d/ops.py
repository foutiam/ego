"""Plain-PyTorch replacements for the pytorch3d.ops used by V-HOP's PointNet++ (project adapter, Windows).

Semantics follow pytorch3d: sample_farthest_points(points (B,N,3), K) -> (selected (B,K,3), idx (B,K));
first point is index 0 (pytorch3d default random_start_point=False).
ball_query(p1 (B,P,3), p2 (B,N,3), K, radius) -> (dists (B,P,K) squared, idx (B,P,K) with -1 padding, nn (B,P,K,3)):
the first K points of p2 (in index order) within radius of each p1 point.
knn_points(p1, p2, K) -> (dists squared (B,P,K), idx (B,P,K), nn None).
"""
import torch


def sample_farthest_points(points, lengths=None, K=50, random_start_point=False):
    B, N, _ = points.shape
    K = int(K)
    idx = torch.zeros(B, K, dtype=torch.long, device=points.device)
    dist = torch.full((B, N), float('inf'), device=points.device)
    far = torch.zeros(B, dtype=torch.long, device=points.device)
    ar = torch.arange(B, device=points.device)
    for k in range(K):
        idx[:, k] = far
        c = points[ar, far].unsqueeze(1)
        dist = torch.minimum(dist, ((points - c) ** 2).sum(-1))
        far = dist.argmax(-1)
    return points.gather(1, idx[..., None].expand(-1, -1, points.shape[-1])), idx


def ball_query(p1, p2, lengths1=None, lengths2=None, K=500, radius=0.2, return_nn=True):
    d = torch.cdist(p1, p2) ** 2                                   # (B,P,N)
    inside = d <= radius ** 2
    N = p2.shape[1]
    order = torch.where(inside, torch.arange(N, device=p1.device).expand_as(d), torch.full_like(d, N, dtype=torch.long))
    sel, _ = order.sort(-1)
    sel = sel[..., :K]
    valid = sel < N
    idx = torch.where(valid, sel, torch.full_like(sel, -1))
    safe = torch.where(valid, sel, torch.zeros_like(sel))
    dists = torch.where(valid, d.gather(-1, safe), torch.zeros_like(safe, dtype=d.dtype))
    nn = None
    if return_nn:
        B, P, _ = safe.shape
        nn = p2.gather(1, safe.reshape(B, -1, 1).expand(-1, -1, p2.shape[-1])).reshape(B, P, K, p2.shape[-1])
        nn = nn * valid[..., None]
    return dists, idx, nn


def knn_points(p1, p2, lengths1=None, lengths2=None, K=1, return_nn=False, **_):
    d = torch.cdist(p1, p2) ** 2
    dists, idx = d.topk(K, dim=-1, largest=False)
    nn = None
    if return_nn:
        B, P, _ = idx.shape
        nn = p2.gather(1, idx.reshape(B, -1, 1).expand(-1, -1, p2.shape[-1])).reshape(B, P, K, p2.shape[-1])
    return dists, idx, nn


def knn_gather(x, idx, lengths=None):
    B, P, K = idx.shape
    return x.gather(1, idx.reshape(B, -1, 1).expand(-1, -1, x.shape[-1])).reshape(B, P, K, x.shape[-1])
