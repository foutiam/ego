"""FoundationStereo (NVlabs, CVPR 2025) depth for 02, on the rectified virtual-pinhole stereo pair that
v7_stereo_pointcloud.StereoCloud already builds from the recorded fisheye calibration.

Upstream code stays pristine in third_party/FoundationStereo-main; this adapter only
  * loads the checkpoint with torch.load(weights_only=True) (no arbitrary unpickling);
  * redirects the DINOv2 torch.hub.load to the repo's own local dinov2 copy (no network, no hub cache);
  * stubs open3d (used only by upstream visualisation helpers in Utils.py);
  * orders the pair so the physically left camera is the 'left' input (horizontal flip when cam0 is
    the right camera) and returns disparity / depth for cam0's rectified pixels.
Runs in runtime/envs/perception-gpu (CUDA only).
"""
from pathlib import Path
import sys
import types

import numpy as np

# 2026-12-01: code / model locations through scripts/data_root (EGO_CODE_ROOT / EGO_MODELS_ROOT; same paths by default)
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'scripts'))
import data_root  # noqa: E402
ROOT = data_root.code_root()
FS_DIR = ROOT / 'third_party' / 'FoundationStereo-main'
MODELS = data_root.model_path('foundation-stereo')
VARIANTS = {'vits': '11-33-40', 'vitl': '23-51-11'}


def _prepare_imports():
    if 'open3d' not in sys.modules:
        sys.modules['open3d'] = types.ModuleType('open3d')     # upstream Utils.py visualisation only
    if str(FS_DIR) not in sys.path:
        sys.path.insert(0, str(FS_DIR))
    import torch
    original = torch.hub.load

    def local_hub(repo, model, *a, **k):
        if repo == 'facebookresearch/dinov2':
            k.pop('source', None)
            return original(str(FS_DIR / 'dinov2'), model, *a, source='local', **k)
        return original(repo, model, *a, **k)
    torch.hub.load = local_hub
    return torch


def restricted_load(path):
    """torch.load through an unpickler that resolves only torch tensor/storage rebuild helpers and plain
    containers; any other global (numpy scalars, OmegaConf configs stored next to the weights) becomes an
    inert stub, so no foreign code runs. Only ckpt['model'] (tensors) is used."""
    import pickle
    import torch

    class Stub:
        def __init__(self, *a, **k):
            pass

        def __setstate__(self, state):
            pass

        def __call__(self, *a, **k):
            return None

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module.startswith('torch') or (module, name) in {('collections', 'OrderedDict'), ('builtins', 'set'),
                                                                 ('builtins', 'frozenset'), ('builtins', 'dict'), ('builtins', 'list')}:
                return super().find_class(module, name)
            return Stub

    mod = type('restricted_pickle', (), dict(Unpickler=Unpickler, load=pickle.load, __name__='restricted_pickle'))
    return torch.load(path, map_location='cpu', weights_only=False, pickle_module=mod)


class StereoDepth:
    def __init__(self, variant='vits', valid_iters=16, scale=1.0):
        torch = _prepare_imports()
        from omegaconf import OmegaConf
        # FoundationPose also has a top-level 'Utils' module: import FoundationStereo with its own Utils, then restore.
        previous = sys.modules.pop('Utils', None)
        sys.path.insert(0, str(FS_DIR))
        try:
            from core.foundation_stereo import FoundationStereo
            from core.utils.utils import InputPadder
        finally:
            sys.path.remove(str(FS_DIR))
            if previous is not None:
                sys.modules['Utils'] = previous
        folder = MODELS / VARIANTS[variant]
        cfg = OmegaConf.load(folder / 'cfg.yaml')
        cfg['vit_size'] = cfg.get('vit_size', 'vitl')
        cfg['valid_iters'] = valid_iters
        cfg['hiera'] = 0
        self.torch, self.Padder, self.scale, self.iters = torch, InputPadder, scale, valid_iters
        self.model = FoundationStereo(cfg)
        ckpt = restricted_load(folder / 'model_best_bp2.pth')
        self.model.load_state_dict(ckpt['model'])
        self.model.cuda().eval()
        self.variant = variant
        self.batch = 8
        self.checkpoint = folder / 'model_best_bp2.pth'

    def disparity(self, left_bgr, right_bgr):
        """Disparity (pixels, >0) for the LEFT image of a rectified pair (left = physically left camera)."""
        import cv2
        torch = self.torch
        a, b = left_bgr, right_bgr
        if self.scale != 1:
            a = cv2.resize(a, None, fx=self.scale, fy=self.scale)
            b = cv2.resize(b, None, fx=self.scale, fy=self.scale)
        t = [torch.as_tensor(cv2.cvtColor(x, cv2.COLOR_BGR2RGB)).cuda().float()[None].permute(0, 3, 1, 2) for x in (a, b)]
        padder = self.Padder(t[0].shape, divis_by=32, force_square=False)
        t0, t1 = padder.pad(*t)
        with torch.inference_mode(), torch.autocast('cuda', enabled=True):
            d = self.model.forward(t0, t1, iters=self.iters, test_mode=True)
        d = padder.unpad(d.float()).data.cpu().numpy().reshape(a.shape[:2])
        if self.scale != 1:
            d = cv2.resize(d, (left_bgr.shape[1], left_bgr.shape[0]), interpolation=cv2.INTER_LINEAR) / self.scale
        return d

    def depth_cam0(self, rect0, rect1, Q, sign):
        """Depth (m) on cam0's rectified grid. sign = StereoCloud.sign (disparity sign of cam0 - cam1)."""
        import cv2
        if sign > 0:          # cam0 is the left camera
            d = self.disparity(rect0, rect1)
        else:                 # cam0 is the right camera: mirror both, cam0 becomes the left input
            d = self.disparity(cv2.flip(rect0, 1), cv2.flip(rect1, 1))[:, ::-1]
        disp = d * sign
        pts = cv2.reprojectImageTo3D(disp.astype(np.float32), Q)
        z = pts[..., 2]
        return np.where(np.isfinite(z) & (z > .1) & (z < 3.), z, 0.).astype(np.float32), d

    def depth_cam0_roi(self, rect0, rect1, Q, sign, box, margin=60, max_disp=120):
        """Depth only around box=[x0,y0,x1,y1] of cam0's rectified image (zeros elsewhere). Both images are
        cropped with the same columns (disparity is invariant to a common crop), extended by max_disp toward
        where the region appears in the other eye."""
        H, W = rect0.shape[:2]
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        r0, r1 = max(0, y0 - margin), min(H, y1 + margin)
        if sign > 0:      # cam0 left: the same point is further left in cam1
            c0, c1 = max(0, x0 - margin - max_disp), min(W, x1 + margin)
        else:             # cam0 right: further right in cam1
            c0, c1 = max(0, x0 - margin), min(W, x1 + margin + max_disp)
        if r1 - r0 < 32 or c1 - c0 < 64:
            return np.zeros((H, W), np.float32), None
        a, b = rect0[r0:r1, c0:c1], rect1[r0:r1, c0:c1]
        if sign > 0:
            d = self.disparity(a, b)
        else:
            import cv2
            d = self.disparity(cv2.flip(a, 1), cv2.flip(b, 1))[:, ::-1]
        disp = np.zeros((H, W), np.float32)
        disp[r0:r1, c0:c1] = d * sign
        import cv2
        pts = cv2.reprojectImageTo3D(disp, Q)
        z = pts[..., 2]
        valid = np.zeros((H, W), bool)
        valid[r0:r1, c0:c1] = True
        return np.where(valid & np.isfinite(z) & (z > .1) & (z < 3.), z, 0.).astype(np.float32), (r0, r1, c0, c1)

    def depth_cam0_roi_batch(self, pairs, Q, sign, boxes, size, max_disp=120):
        """Batched ROI depth: pairs = [(rect0, rect1)], boxes = [[x0,y0,x1,y1] | None]; every ROI has the same
        size (w, h) (centred on the box, shifted toward the other eye's disparity side), so B frames run in one
        FoundationStereo forward. Returns a list of full-size depth maps (zeros outside each ROI)."""
        import cv2
        torch = self.torch
        H, W = pairs[0][0].shape[:2]
        w, h = size
        crops, places = [], []
        for (r0, r1), b in zip(pairs, boxes):
            if b is None:
                crops.append(None)
                places.append(None)
                continue
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            # widen toward where the region appears in the other eye
            cx += (-max_disp / 2) if sign > 0 else (max_disp / 2)
            x0 = int(np.clip(round(cx - w / 2), 0, W - w))
            y0 = int(np.clip(round(cy - h / 2), 0, H - h))
            a, bb = r0[y0:y0 + h, x0:x0 + w], r1[y0:y0 + h, x0:x0 + w]
            if sign < 0:
                a, bb = cv2.flip(a, 1), cv2.flip(bb, 1)
            crops.append((a, bb))
            places.append((y0, x0))
        out = [np.zeros((H, W), np.float32) for _ in pairs]
        idx = [i for i, c in enumerate(crops) if c is not None]
        # Batches of `self.batch` ROIs; a batch that does not fit the process's memory cap is split (down to 1)
        # instead of failing the whole segment (ROI size varies with the object's image size).
        chunks = [idx[s:s + self.batch] for s in range(0, len(idx), self.batch)]
        self.oomSplits = 0
        while chunks:
            ii = chunks.pop(0)
            try:
                d = self._forward_batch(torch, crops, ii, h, w)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(ii) == 1:
                    raise
                self.oomSplits += 1
                half = len(ii) // 2
                chunks[:0] = [ii[:half], ii[half:]]
                continue
            for k, i in enumerate(ii):
                di = d[k][:, ::-1] if sign < 0 else d[k]
                disp = np.zeros((H, W), np.float32)
                y0, x0 = places[i]
                disp[y0:y0 + h, x0:x0 + w] = di * sign
                z = cv2.reprojectImageTo3D(disp, Q)[..., 2]
                valid = np.zeros((H, W), bool)
                valid[y0:y0 + h, x0:x0 + w] = True
                out[i] = np.where(valid & np.isfinite(z) & (z > .1) & (z < 3.), z, 0.).astype(np.float32)
        return out

    def _forward_batch(self, torch, crops, ii, h, w):
        import cv2
        if True:
            L = torch.stack([torch.as_tensor(cv2.cvtColor(crops[i][0], cv2.COLOR_BGR2RGB)) for i in ii]).cuda().float().permute(0, 3, 1, 2)
            Rr = torch.stack([torch.as_tensor(cv2.cvtColor(crops[i][1], cv2.COLOR_BGR2RGB)) for i in ii]).cuda().float().permute(0, 3, 1, 2)
            padder = self.Padder(L.shape, divis_by=32, force_square=False)
            L, Rr = padder.pad(L, Rr)
            with torch.inference_mode(), torch.autocast('cuda', enabled=True):
                d = self.model.forward(L, Rr, iters=self.iters, test_mode=True)
            return padder.unpad(d.float()).data.cpu().numpy().reshape(len(ii), h, w)
