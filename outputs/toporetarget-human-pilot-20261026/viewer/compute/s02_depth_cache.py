"""02 shared perception (layer 1): FoundationStereo depth around the target, computed once per segment.

Runs in runtime/envs/fpose-gpu. Same depth as S4 used to compute inside s4_track (rectified eye 0, batched fixed-size
ROI around the target's eye-0 mask box, zeros outside the ROI), written once so every 02 method reads the same depth:

  <output>/depth.npz   crops (object array not used: one float32 array per frame, packed), offsets (n, 2) = (y0, x0)
                       of each crop in the full rectified image, shape (H, W); a frame without depth has an empty crop.

The stored crop is the bounding box of the non-zero depth, so the full map is reconstructed exactly
(full = zeros; full[y0:y0+h, x0:x0+w] = crop).
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

VIEWER = Path(__file__).resolve().parents[1]
for p in (str(VIEWER / 'compute'),):
    if p not in sys.path:
        sys.path.insert(0, p)


def pack(maps):
    """Full depth maps -> (flat float32 values, per-frame (y0, x0, h, w))."""
    flat, boxes = [], []
    for d in maps:
        ys, xs = np.nonzero(d)
        if not len(ys):
            boxes.append((0, 0, 0, 0))
            continue
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        flat.append(np.ascontiguousarray(d[y0:y1, x0:x1], np.float32).ravel())
        boxes.append((y0, x0, y1 - y0, x1 - x0))
    return (np.concatenate(flat) if flat else np.zeros(0, np.float32)), np.asarray(boxes, np.int32)


class DepthCache:
    """Reader: DepthCache(path)[i] -> full (H, W) float32 depth map (zeros where no depth)."""

    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.values, self.boxes, self.shape = z['values'], z['boxes'], tuple(int(x) for x in z['shape'])
        self.start = np.r_[0, np.cumsum(self.boxes[:, 2] * self.boxes[:, 3])]
        self.meta = json.loads(str(z['meta']))

    def __len__(self):
        return len(self.boxes)

    def __getitem__(self, i):
        y0, x0, h, w = (int(x) for x in self.boxes[i])
        out = np.zeros(self.shape, np.float32)
        if h and w:
            out[y0:y0 + h, x0:x0 + w] = self.values[self.start[i]:self.start[i] + h * w].reshape(h, w)
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--clip', required=True)
    ap.add_argument('--segmentation', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path)
    a = ap.parse_args()
    try:
        import s02_gpu_peaks
        s02_gpu_peaks.install('depth', a.clip)                           # GPU peak sample at exit (never changes outputs)
    except Exception:
        pass
    import cv2
    import torch
    import s4_track as T
    from s4_object import ObjectModel
    from v7_stereo_pointcloud import StereoCloud
    from s02_seg_source import source_inputs
    from s4_stereo_depth import StereoDepth
    import os
    if os.environ.get('S4_GPU_FRACTION'):
        torch.cuda.set_per_process_memory_fraction(float(os.environ['S4_GPU_FRACTION']), 0)
    started = time.perf_counter()
    a.output.mkdir(parents=True, exist_ok=True)
    src = source_inputs(a.clip)
    n = len(src.rows)
    first = cv2.imread(src.exposure(0)[1][0]['source_image'])
    H, W = first.shape[:2]
    model = ObjectModel(src.shape['object_id'], src.calibration, W, selection=(getattr(src, 'view', None) or {}).get('objectModel'))
    M = T.masks(a.segmentation, trim_support_rule=model.symmetry_axis is not None)
    if len(M[0]['cup']) != n:
        raise ValueError('segmentation does not cover this source')
    cloud = StereoCloud(model, (W, H))
    CFG = T.CONFIG
    t0 = time.perf_counter()
    stereo = StereoDepth(CFG['depth_variant'], CFG['depth_iters'], CFG['depth_scale'])
    load_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    # exactly the S4 rule: eye-0 rectified mask box per exposure, the last known box where the target is hidden,
    # the first known box before it is seen; one fixed ROI size for the whole segment
    rects, boxes, last = {}, {}, None
    for i in range(n):
        _, eyes = src.exposure(i)
        rects[i] = [cv2.remap(cv2.imread(e['source_image']), *cloud.maps[k], cv2.INTER_LINEAR) for k, e in enumerate(eyes)]
        m = cv2.remap(M[0]['cup'][i].astype(np.uint8), *cloud.maps[0], cv2.INTER_NEAREST) > 0
        if m.sum() >= 20:
            ys_, xs_ = np.nonzero(m)
            last = [xs_.min(), ys_.min(), xs_.max(), ys_.max()]
        boxes[i] = last
    first_box = next((b for b in boxes.values() if b is not None), None)
    for i in range(n):
        boxes[i] = boxes[i] if boxes[i] is not None else first_box
    known = [b for b in boxes.values() if b is not None]
    if not known:
        raise ValueError('the target is never segmented in eye 0: no depth ROI')
    bw = max(b[2] - b[0] for b in known) + 2 * 60 + 120
    bh = max(b[3] - b[1] for b in known) + 2 * 60
    size = (int(min(W, 32 * np.ceil(bw / 32))), int(min(H, 32 * np.ceil(bh / 32))))
    # S02_DEPTH_INCREMENTAL=1 (A/B, default off; e.g. after the identity guard re-segmented a window): exposures whose
    # ROI (size and box) is unchanged keep the existing cache's map, only the others are recomputed
    old, todo = None, list(range(n))
    prev = a.output / 'depth.npz'
    if os.environ.get('S02_DEPTH_INCREMENTAL') == '1' and prev.is_file():
        try:
            old = DepthCache(prev)
            om = old.meta
            if om.get('roiSize') == list(size) and len(om.get('roiBoxes') or []) == n and len(old) == n:
                todo = [i for i in range(n) if om['roiBoxes'][i] != [int(x) for x in boxes[i]]]
            else:
                old = None
        except (OSError, ValueError, KeyError):
            old = None
    new = stereo.depth_cam0_roi_batch([tuple(rects[i]) for i in todo], cloud.Q, cloud.sign, [boxes[i] for i in todo], size) if todo else []
    got = dict(zip(todo, new))
    maps = [got[i] if i in got else old[i] for i in range(n)]
    torch.cuda.synchronize()
    depth_s = time.perf_counter() - t0
    values, packed = pack(maps)
    meta = dict(schema='ego-02-depth-cache-v1', clip=a.clip, frame='rectified eye 0 (v7_stereo_pointcloud.StereoCloud)',
                units='m', model=CFG['depth_variant'], iters=CFG['depth_iters'], scale=CFG['depth_scale'], roiSize=list(size),
                rule='S4: eye-0 target mask box per exposure (last/first known where hidden), fixed ROI, batched',
                timing=dict(load=round(load_s, 1), depth=round(depth_s, 1), total=round(time.perf_counter() - started, 1)),
                peakGb=dict(allocated=round(torch.cuda.max_memory_allocated() / 1e9, 2), reserved=round(torch.cuda.max_memory_reserved() / 1e9, 2)),
                oomSplits=getattr(stereo, 'oomSplits', 0), roiBoxes=[[int(x) for x in boxes[i]] for i in range(n)],
                recomputed=len(todo), reused=n - len(todo))
    np.savez(a.output / 'depth.npz', values=values, boxes=packed, shape=np.array([H, W]), meta=json.dumps(meta))
    # self-check: exact reconstruction
    cache = DepthCache(a.output / 'depth.npz')
    for i in (0, n // 2, n - 1):
        if not np.array_equal(cache[i], maps[i]):
            raise ValueError('depth cache does not reconstruct the depth exactly')
    print(json.dumps(dict(frames=n, roi=size, **meta['timing'])), flush=True)


if __name__ == '__main__':
    main()
