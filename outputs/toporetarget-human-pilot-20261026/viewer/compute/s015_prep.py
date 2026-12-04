"""Node 1.5 reconstruction stages before / after Point2Pose (each a separate process; see s015_reconstruct.py).

  prep     (fpose env, CPU)   exposures of the source segment in [start, end] with stride, original left-eye frames as
                              JPEGs (SAM 2 input), the object / hand prompts on the first kept frame -> <work>/prep.json
  sam      (perception env)   SAM 2 video: object (obj 1) and hand (obj 2) masks, original left eye -> <work>/masks.npz
  depth    (fpose env, GPU)   rectified pairs, masks to the rectified eye 0, frames with too small an object mask or too
                              much hand overlap dropped, FoundationStereo ROI depth (the 02 depth rule) -> <work>/seq.npz
  finalize (fpose env, CPU)   Point2Pose mesh -> largest component, re-centred on its geometric centre, metres; scale check
                              against the depth points of the clip carried into the object frame -> <work>/final.json + mesh.obj

Prompts (first kept frame, original left-eye pixels): {type: auto_wrist} (01 wrist: positive box over the projected
fingertip / palm region, negative points on the wrist and the back of the hand), {type: click, points: [[x, y], ...],
negative?: [[x, y]...]}, {type: box, box: [x0, y0, x1, y1]}.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

VIEWER = Path(__file__).resolve().parents[1]
ROOT = VIEWER.parents[2]
for p in (str(ROOT / 'scripts'), str(ROOT / 'code'), str(VIEWER / 'compute')):
    if p not in sys.path:
        sys.path.insert(0, p)

# finalize v2 (2026-12-01): core_margin = ~2x the stereo depth noise at 0.4-0.5 m (~2-3 mm); keep_fraction = a frame
# must agree on 90 % of its points; voxel 2.5 mm (half the 5 mm Point2Pose TSDF); support_tol = 2 voxels; a surface
# needs >= 3 or 5 % of the consistent frames (a single drifted frame cannot create geometry); last-resort cap 10 mm
FINAL = dict(core_margin_m=.005, keep_fraction=.9, voxel_m=.0025, max_resolution=256, support_tol_m=.005, min_support=3,
             min_support_fraction=.05, cap_margin_m=.01, min_supported_fraction=.5)
CONFIG = dict(min_mask_px=400, max_hand_overlap=.5, scale_tolerance=.15, fingertip_box_m=((-.07, .05), (-.06, .08), (.06, .20)),
              hand_box_m=((-.06, .04), (-.05, .07), (-.02, .18)), back_of_hand_m=(0., .045, .05), min_frames=10,
              edge_erode_px=3, depth_band_m=.06, chunk_frames=8,
              depth_ram_gb=7.5, depth_commit_gb=20.)


def load_seq(path):
    """The prepared sequence: a directory (chunked memory-mapped .npy arrays, 2026-12-01) or a legacy seq.npz."""
    path = Path(path)
    if path.is_dir():
        out = {k: np.load(path / f'{k}.npy', mmap_mode='r') for k in ('rgb', 'depth', 'mask')}
        meta = np.load(path / 'meta.npz', allow_pickle=False)
        out.update({k: meta[k] for k in meta.files})
        return out
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def rig(calibration, image_width):
    """The head stereo rig only (what StereoCloud / projection need), without an object model."""
    from types import SimpleNamespace
    from ego_capture import hand_openxr_tracking as projection
    intr = calibration['reported']
    base = projection.FisheyeCamera.from_intrinsics('0', intr['/ego/camera/0/intrinsics'])
    scale = float(image_width) / getattr(base, 'width', 1920)
    cams = [projection.FisheyeCamera.from_intrinsics(str(i), intr[f'/ego/camera/{i}/intrinsics'], scale=scale) for i in (0, 1)]
    stereo = projection.StereoGeometry.from_device_transform(*cams, calibration['reported_transforms']['/ego/camera/1/extrinsics'])
    r10 = stereo.rotation.T
    return SimpleNamespace(cams=cams, r10=r10, t10=-r10 @ stereo.translation)


PAGE_SIZE = (1920, 1080)          # the page's default prompt pixel space


def scale_prompt(prompt, size):
    """Box / click coordinates from prompt.imageSize [w, h] (default 1920x1080, the page's pixel space) to the
    decoded frame size (w, h). Returns a new prompt (imageSize set to the decode size); auto_wrist is unchanged."""
    prompt = dict(prompt or {})
    if prompt.get('type') not in ('box', 'click'):
        return prompt
    sw, sh = (float(v) for v in (prompt.get('imageSize') or PAGE_SIZE))
    fx, fy = size[0] / sw, size[1] / sh
    if prompt.get('box') is not None:
        x0, y0, x1, y1 = (float(v) for v in prompt['box'])
        prompt['box'] = [x0 * fx, y0 * fy, x1 * fx, y1 * fy]
    for k in ('points', 'negative'):
        if prompt.get(k):
            prompt[k] = [[float(x) * fx, float(y) * fy] for x, y in prompt[k]]
    prompt['imageSize'] = [int(size[0]), int(size[1])]
    return prompt


def _source(seg, full_res=False):
    import cv2
    from s02_seg_source import FramesSource
    src = FramesSource(seg, full_res=full_res)       # model-free: 1.5 runs before 02 has a model
    W, H = cv2.imread(src.exposure(0)[1][0]['source_image']).shape[1::-1]
    return src, rig(src.calibration, W), (W, H)


def _project(R_cam, t_cam, cam, pts_world):
    from ego_capture.hand_openxr_tracking import project_points
    q = (np.asarray(pts_world, float) @ R_cam.T) + t_cam
    ok = q[:, 2] > .05
    return (project_points(q[ok], cam) if ok.any() else np.zeros((0, 2))), ok


def _box_corners(R_w, t_w, box):
    (x0, x1), (y0, y1), (z0, z1) = box
    c = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)
    return c @ np.asarray(R_w, float).T + np.asarray(t_w, float)


def prep(seg, start, end, stride, prompt, work, full_res=False):
    import cv2
    work.mkdir(parents=True, exist_ok=True)
    src, rg, (W, H) = _source(seg, full_res)
    times = np.array([r['time_s'] for r in src.rows], float)
    t0 = times[0]
    s, e = (start, end) if start >= t0 - 1e-6 else (t0 + start, t0 + end)     # recording clock, else segment-relative
    idx = [int(i) for i in np.flatnonzero((times >= s - 1e-6) & (times <= e + 1e-6))][::max(1, int(stride))]
    idx = [i for i in idx if src.rows[i]['camera'].get('valid')]
    if len(idx) < CONFIG['min_frames']:
        raise ValueError(f'only {len(idx)} exposures with a camera in [{s:.3f}, {e:.3f}] s (stride {stride})')
    fdir = work / 'frames'
    fdir.mkdir(exist_ok=True)
    for j, i in enumerate(idx):
        img = cv2.imread(src.exposure(i)[1][0]['source_image'])
        cv2.imwrite(str(fdir / f'{j}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    prompts, first = [], 0
    prompt = scale_prompt(prompt, (W, H))
    kind = (prompt or {}).get('type', 'auto_wrist')
    if kind == 'auto_wrist':
        found = None
        for j, i in enumerate(idx):
            wr = src.view['frames'][i].get('wrist')
            if wr is not None:
                found = (j, i, wr)
                break
        if found is None:
            raise ValueError('auto_wrist: no 01 wrist in the range; give a click or box prompt')
        j, i, (Rw, tw) = found
        cam = src.rows[i]['camera']
        Rc, tc = np.asarray(cam['R_cam_from_reference'], float), np.asarray(cam['t_cam_from_reference_m'], float)
        tip, ok = _project(Rc, tc, rg.cams[0], _box_corners(Rw, tw, CONFIG['fingertip_box_m']))
        hand, ok2 = _project(Rc, tc, rg.cams[0], _box_corners(Rw, tw, CONFIG['hand_box_m']))
        neg, okn = _project(Rc, tc, rg.cams[0], np.stack([np.asarray(tw, float),
                                                          np.asarray(Rw, float) @ np.asarray(CONFIG['back_of_hand_m']) + np.asarray(tw, float)]))
        if len(tip) < 4:
            raise ValueError('auto_wrist: the hand is behind the camera on the first wrist frame')
        clip_box = lambda b: [float(np.clip(b[0], 0, W - 1)), float(np.clip(b[1], 0, H - 1)), float(np.clip(b[2], 0, W - 1)), float(np.clip(b[3], 0, H - 1))]
        box = clip_box([tip[:, 0].min(), tip[:, 1].min(), tip[:, 0].max(), tip[:, 1].max()])
        prompts.append(dict(frame=j, obj=1, box=box, points=[[float(x), float(y)] for x, y in neg], labels=[0] * len(neg)))
        if len(hand) >= 4:
            hbox = clip_box([hand[:, 0].min(), hand[:, 1].min(), hand[:, 0].max(), hand[:, 1].max()])
            prompts.append(dict(frame=j, obj=2, box=hbox, points=[[float(x), float(y)] for x, y in neg[:1]], labels=[1]))
        first = j
    elif kind == 'click':
        pos = [[float(x), float(y)] for x, y in prompt['points']]
        neg = [[float(x), float(y)] for x, y in prompt.get('negative') or []]
        prompts.append(dict(frame=int(prompt.get('frame', 0)), obj=1, box=None, points=pos + neg, labels=[1] * len(pos) + [0] * len(neg)))
    elif kind == 'box':
        prompts.append(dict(frame=int(prompt.get('frame', 0)), obj=1, box=[float(x) for x in prompt['box']], points=[], labels=[]))
    else:
        raise ValueError(f'unknown prompt type {kind!r}')
    info = dict(segment=seg, startS=float(s), endS=float(e), stride=int(stride), exposures=idx, size=[W, H], fullRes=bool(full_res),
                prompt=dict(type=kind, data=prompt), prompts=prompts, firstPromptFrame=first)
    (work / 'prep.json').write_text(json.dumps(info), encoding='utf-8')
    return info


def sam(work):
    import torch
    from gpu_budget import gpu_lease
    os.environ.setdefault('S02_GRAY_SKIP', '0')
    info = json.loads((work / 'prep.json').read_text(encoding='utf-8'))
    t = time.perf_counter()
    with gpu_lease(4.0, owner='015-reconstruct', stage='sam2-015'):
        from s4_segment import Video
        v = Video(os.environ.get('S4_SAM', 'base_plus'))
        res = v.run(work / 'frames', [(p['frame'], p['obj'], p['box'], p['points'], p['labels']) for p in info['prompts']])
        peak = torch.cuda.max_memory_allocated() / 2 ** 30
    W, H = info['size']
    m = len(info['exposures'])
    obj, hand = np.zeros((m, H, W), bool), np.zeros((m, H, W), bool)
    for o, arr in ((1, obj), (2, hand)):
        for f, mask in (res.get(o) or {}).items():
            mk = np.asarray(mask).reshape(-1, *np.asarray(mask).shape[-2:])[0] > 0
            if mk.shape == (H, W):
                arr[int(f)] = mk
    np.savez_compressed(work / 'masks.npz', object=np.packbits(obj, axis=-1), hand=np.packbits(hand, axis=-1), shape=np.array([m, H, W]))
    out = dict(seconds=round(time.perf_counter() - t, 1), peakGpuGb=round(peak, 2), objectFrames=int(obj.any((1, 2)).sum()),
               handFrames=int(hand.any((1, 2)).sum()))
    (work / 'sam.json').write_text(json.dumps(out), encoding='utf-8')
    return out


def _masks(work):
    z = np.load(work / 'masks.npz', allow_pickle=False)
    m, H, W = (int(x) for x in z['shape'])
    unpack = lambda a: np.unpackbits(a, axis=-1)[..., :W].astype(bool)
    return unpack(z['object']), unpack(z['hand'])


def depth(work):
    import cv2
    import torch
    import s4_track as T
    from v7_stereo_pointcloud import StereoCloud
    from s4_stereo_depth import StereoDepth
    from gpu_budget import gpu_lease
    info = json.loads((work / 'prep.json').read_text(encoding='utf-8'))
    src, rg, (W, H) = _source(info['segment'], info.get('fullRes', False))
    cloud = StereoCloud(rg, (W, H))
    obj, hand = _masks(work)
    # pass 1 (masks only, no images): which exposures are usable and their ROI boxes
    keep, boxes, cams = [], [], []
    dropped = dict(small=0, hand=0)
    rect = lambda a: cv2.remap(a.astype(np.uint8), *cloud.maps[0], cv2.INTER_NEAREST) > 0
    for j, i in enumerate(info['exposures']):
        o, h = rect(obj[j]), rect(hand[j])
        if o.sum() < CONFIG['min_mask_px']:
            dropped['small'] += 1
            continue
        if (o & h).sum() > CONFIG['max_hand_overlap'] * o.sum():
            dropped['hand'] += 1
            continue
        ys, xs = np.nonzero(o)
        boxes.append([xs.min(), ys.min(), xs.max(), ys.max()])
        cam = src.rows[i]['camera']
        cams.append(np.r_[np.asarray(cam['R_cam_from_reference'], float).ravel(), cam['t_cam_from_reference_m']])
        keep.append(j)
    if len(keep) < CONFIG['min_frames']:
        raise ValueError(f'only {len(keep)} usable frames (object mask too small on {dropped["small"]}, hand overlap on {dropped["hand"]})')
    # depth resolution (2026-12-01, lever 1b): FoundationStereo always runs on 960-wide rectified pairs (full-width
    # depth commits > 26 GB); for full-resolution frames the 960 depth is upsampled x2 (nearest, valid pixels only)
    # onto the full-resolution rectified grid, while RGB / masks / tracking stay at full resolution
    DW = min(W, 960)
    dscale = W / DW
    dcloud = cloud if DW == W else StereoCloud(rig(src.calibration, DW), (DW, int(round(H / dscale))))
    dboxes = [[int(b[0] / dscale), int(b[1] / dscale), int(np.ceil(b[2] / dscale)), int(np.ceil(b[3] / dscale))] for b in boxes]
    DH = int(round(H / dscale))
    bw = max(b[2] - b[0] for b in dboxes) + 2 * 60 + 120
    bh = max(b[3] - b[1] for b in dboxes) + 2 * 60
    size = (int(min(DW, 32 * np.ceil(bw / 32))), int(min(DH, 32 * np.ceil(bh / 32))))
    CFG = T.CONFIG
    t = time.perf_counter()
    # pass 2, streamed (2026-12-01: holding every full-resolution pair + depth committed ~24 GB): chunk_frames exposures
    # at a time are rectified, run through FoundationStereo, cleaned and written into memory-mapped arrays on disk
    seq = work / 'seq'
    seq.mkdir(exist_ok=True)
    n = len(keep)
    rgb_mm = np.lib.format.open_memmap(seq / 'rgb.npy', mode='w+', dtype=np.uint8, shape=(n, H, W, 3))
    dep_mm = np.lib.format.open_memmap(seq / 'depth.npy', mode='w+', dtype=np.float32, shape=(n, H, W))
    msk_mm = np.lib.format.open_memmap(seq / 'mask.npy', mode='w+', dtype=np.uint8, shape=(n, H, W))
    # silhouette clean-up (2026-12-01, rec 015 carton): stereo depth bleeds to the background at the object outline, so
    # the mask is eroded by edge_erode_px and depth farther than depth_band_m from the frame's median object depth is
    # dropped; both only remove points the TSDF would otherwise smear outward
    kern = np.ones((2 * CONFIG['edge_erode_px'] + 1,) * 2, np.uint8)
    step = CONFIG['chunk_frames']
    from ram_budget import ram_lease
    # FoundationStereo commits ~19 GB of virtual memory (CUDA context / host buffers) at any resolution: the same
    # RAM / commit lease as 02's own depth stage (registry commitGb 20) so it waits for headroom instead of starving
    # other jobs; plus the GPU lease
    with ram_lease(CONFIG['depth_ram_gb'], owner='015-reconstruct depth', commit_gb=CONFIG['depth_commit_gb']),             gpu_lease(5.5, owner='015-reconstruct', stage='depth-015'):
        stereo = StereoDepth(CFG['depth_variant'], CFG['depth_iters'], CFG['depth_scale'])
        for c0 in range(0, n, step):
            idx = list(range(c0, min(n, c0 + step)))
            pairs, dpairs = [], []
            for q in idx:
                _, eyes = src.exposure(info['exposures'][keep[q]])
                imgs = [cv2.imread(e['source_image']) for e in eyes]
                pairs.append((cv2.remap(imgs[0], *cloud.maps[0], cv2.INTER_LINEAR),))
                small = [im if DW == W else cv2.resize(im, (DW, DH), interpolation=cv2.INTER_AREA) for im in imgs]
                dpairs.append(tuple(cv2.remap(im, *dcloud.maps[k], cv2.INTER_LINEAR) for k, im in enumerate(small)))
            maps = stereo.depth_cam0_roi_batch(dpairs, dcloud.Q, dcloud.sign, [dboxes[q] for q in idx], size)
            if DW != W:      # valid pixels only, never blended across the outline: nearest
                maps = [cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST) for d in maps]
            for q, pair, d in zip(idx, pairs, maps):
                j = keep[q]
                m = rect(obj[j]) & ~rect(hand[j])
                m2 = cv2.erode(m.astype(np.uint8), kern) > 0
                z = d[m2 & (d > 0)]
                if len(z):
                    m2 &= np.abs(d - float(np.median(z))) <= CONFIG['depth_band_m']
                rgb_mm[q] = cv2.cvtColor(pair[0], cv2.COLOR_BGR2RGB)
                dep_mm[q] = d
                msk_mm[q] = m2
            del pairs, dpairs, maps
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 2 ** 30
    for a in (rgb_mm, dep_mm, msk_mm):
        a.flush()
    del rgb_mm, dep_mm, msk_mm
    f, cx, cy = cloud.Q[2, 3], -cloud.Q[0, 3], -cloud.Q[1, 3]
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.]])
    np.savez(seq / 'meta.npz', K=K, cam=np.stack(cams), R0=cloud.R0, keep=np.array(keep), exposures=np.array(info['exposures'])[keep])
    (seq / 'done').write_text('ok', encoding='utf-8')
    import psutil
    out = dict(frames=len(keep), dropped=dropped, roi=list(size), seconds=round(time.perf_counter() - t, 1), peakGpuGb=round(peak, 2),
               peakCommitGb=round(psutil.Process().memory_info().peak_pagefile / 2 ** 30, 2) if hasattr(psutil.Process().memory_info(), 'peak_pagefile') else None,
               chunkFrames=step, depthWidth=DW, depthUpsample=round(dscale, 3))
    (work / 'depth.json').write_text(json.dumps(out), encoding='utf-8')
    return out


def robust_extents(P, lo=3., hi=97.):
    """Sorted extents (m) of a point set along its principal axes, between the lo / hi percentiles (stray points and
    thin fringes do not count)."""
    P = np.asarray(P, float)
    if len(P) < 10:
        return np.full(3, np.nan)
    c = P - np.median(P, 0)
    _, U = np.linalg.eigh(np.cov(c.T))
    q = c @ U
    return np.sort(np.percentile(q, hi, 0) - np.percentile(q, lo, 0))


def frame_points(z, T, k, every=3):
    """Object-frame points of frame k (masked depth, every n-th pixel) and the camera points, or (None, None)."""
    d, m = np.asarray(z['depth'][k]), np.asarray(z['mask'][k]) > 0
    vv, uu = np.nonzero(m & (d > 0))
    if len(vv) < 50:
        return None, None
    vv, uu = vv[::every], uu[::every]
    K = z['K']
    Zc = d[vv, uu]
    pc = np.c_[(uu - K[0, 2]) * Zc / K[0, 0], (vv - K[1, 2]) * Zc / K[1, 1], Zc]
    inv = np.linalg.inv(T[k])
    return pc @ inv[:3, :3].T + inv[:3, 3], pc


def consistent_frames(per_frame, margin=.005, keep=.9):
    """(a) Frames whose object-frame points lie mostly (>= keep) inside the consensus core of all frames: the 3-97 %
    box along the principal axes of every point, grown by margin (stereo depth noise). Returns ({k: inside fraction},
    kept frame list)."""
    allp = np.concatenate([q for q in per_frame.values()])
    c = np.median(allp, 0)
    _, U = np.linalg.eigh(np.cov((allp - c).T))
    q = (allp - c) @ U
    lo, hi = np.percentile(q, 3, 0) - margin, np.percentile(q, 97, 0) + margin
    frac = {k: float((((p - c) @ U >= lo) & ((p - c) @ U <= hi)).all(1).mean()) for k, p in per_frame.items()}
    return frac, [k for k, f in frac.items() if f >= keep]


def finalize(work, p2p_dir, out_dir=None):
    """(2026-12-01, v2) From the Point2Pose poses and the prepared depth:
      (a) frame consistency: frames whose points fall mostly outside the consensus core are left out;
      TSDF of the consistent frames only (Open3D uniform volume, voxel FINAL['voxel_m']);
      (c) support culling: a surface vertex is kept when >= FINAL['min_support'] (or 5 %) of the consistent frames
          observe it (projects inside that frame's mask with depth within FINAL['support_tol_m']); largest component;
          last-resort cap: vertices beyond the robust point extents + FINAL['cap_margin_m'] are dropped;
      (b) scale check on robust 3-97 % principal-axis extents of the mesh vs the consistent points (+-15 %).
    The mesh is re-centred on its geometric centre (metres)."""
    import open3d as o3d
    import trimesh
    z = load_seq(work / 'seq' if (work / 'seq' / 'done').is_file() else work / 'seq.npz')
    P = np.load(p2p_dir / 'poses.npz', allow_pickle=False)
    T, valid = P['T_cam_obj'], P['valid']
    K = z['K']
    H, W = np.asarray(z['depth'][0]).shape
    per_frame = {}
    for k in np.flatnonzero(valid):
        q, _ = frame_points(z, T, k)
        if q is not None:
            per_frame[int(k)] = q
    if len(per_frame) < CONFIG['min_frames']:
        raise ValueError(f'only {len(per_frame)} tracked frames with depth')
    frac, keep = consistent_frames(per_frame, FINAL['core_margin_m'], FINAL['keep_fraction'])
    if len(keep) < CONFIG['min_frames']:
        raise ValueError(f'only {len(keep)} consistent frames')
    Q = np.concatenate([per_frame[k] for k in keep])
    centre_pts = np.median(Q, 0)
    pts_ext = robust_extents(Q)
    # TSDF of the consistent frames (ScalableTSDFVolume returns nothing in Open3D 0.20 on Windows: a uniform cube)
    L = float(np.max(pts_ext)) * 2 + .05
    res = int(min(FINAL['max_resolution'], np.ceil(L / FINAL['voxel_m'])))
    vol = o3d.pipelines.integration.UniformTSDFVolume(length=L, resolution=res, sdf_trunc=4 * L / res,
                                                      color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
                                                      origin=(centre_pts - L / 2).reshape(3, 1))
    intr = o3d.camera.PinholeCameraIntrinsic(W, H, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
    for k in keep:
        d = np.where(np.asarray(z['mask'][k]) > 0, np.asarray(z['depth'][k]), 0).astype(np.float32)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(np.ascontiguousarray(np.asarray(z['rgb'][k]))),
                                                                  o3d.geometry.Image(d), depth_scale=1., depth_trunc=3.,
                                                                  convert_rgb_to_intensity=False)
        vol.integrate(rgbd, intr, T[k])                     # extrinsic = camera-from-object
    om = vol.extract_triangle_mesh()
    V, F = np.asarray(om.vertices), np.asarray(om.triangles)
    if not len(F):
        raise ValueError('empty TSDF surface')
    # (c) support culling: how many consistent frames observe each vertex
    support = np.zeros(len(V), int)
    for k in keep:
        pc = V @ T[k][:3, :3].T + T[k][:3, 3]
        zc = pc[:, 2]
        ok = zc > .05
        u = np.round(K[0, 0] * pc[:, 0] / np.where(ok, zc, 1) + K[0, 2]).astype(int)
        v = np.round(K[1, 1] * pc[:, 1] / np.where(ok, zc, 1) + K[1, 2]).astype(int)
        ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
        d = np.asarray(z['depth'][k]); m = np.asarray(z['mask'][k]) > 0
        hit = np.zeros(len(V), bool)
        hit[ok] = m[v[ok], u[ok]] & (np.abs(d[v[ok], u[ok]] - zc[ok]) <= FINAL['support_tol_m'])
        support += hit
    need = max(FINAL['min_support'], int(np.ceil(FINAL['min_support_fraction'] * len(keep))))
    good = support >= need
    lo_c = np.median(Q, 0)
    _, U = np.linalg.eigh(np.cov((Q - lo_c).T))
    qq = (Q - lo_c) @ U
    box_lo = np.percentile(qq, 3, 0) - FINAL['cap_margin_m']
    box_hi = np.percentile(qq, 97, 0) + FINAL['cap_margin_m']
    vq = (V - lo_c) @ U
    capped = ~((vq >= box_lo) & (vq <= box_hi)).all(1)
    good &= ~capped
    faces = F[good[F].all(1)]
    mesh = trimesh.Trimesh(V, faces, process=True)
    parts = mesh.split(only_watertight=False)
    if len(parts):
        mesh = max(parts, key=lambda c: len(c.faces))
    if len(mesh.faces) < 100:
        raise ValueError('too little supported surface after culling')
    centre = (mesh.bounds[0] + mesh.bounds[1]) / 2
    mesh.apply_translation(-centre)
    mesh_ext = robust_extents(mesh.sample(20000) if len(mesh.faces) else mesh.vertices)
    ratio = float(np.max(mesh_ext) / np.max(pts_ext)) if np.isfinite(pts_ext).all() and np.max(pts_ext) > 0 else float('nan')
    supported = float((support >= need).mean())
    scale_ok = bool(np.isfinite(ratio) and abs(ratio - 1) <= CONFIG['scale_tolerance'])
    # the scale check compares the mesh with the points it came from (internal consistency); a reconstruction whose
    # surface is mostly unconfirmed by several consistent views is not trusted either (majority rule)
    support_ok = supported >= FINAL['min_supported_fraction']
    ok = scale_ok and support_ok
    out_dir = Path(out_dir or work)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_mesh = out_dir / 'mesh.obj'
    mesh.export(out_mesh)
    obb = np.sort(mesh.bounding_box_oriented.extents)
    # 2026-12-01: primitive fits (box / frustum) of the observed surface; a measurement only (no gate, mesh unchanged)
    try:
        from s015_primitive import fit_primitives
        prim = fit_primitives(mesh)
    except Exception as e:                       # never fail a reconstruction on the measurement
        prim = dict(error=str(e)[:200], best=None)
    out = dict(version='finalize-v2', centreM=[float(x) for x in centre], extentM=[round(float(x), 4) for x in mesh_ext], depthExtentM=[round(float(x), 4) for x in pts_ext],
               obbM=[round(float(x), 4) for x in obb], scaleRatio=round(ratio, 3) if np.isfinite(ratio) else None, scaleOk=ok, scaleRatioOk=scale_ok,
               supportOk=bool(support_ok),
               hullVolumeMl=round(float(mesh.convex_hull.volume) * 1e6, 1), depthResidualMm=None,
               trackedFraction=round(float(valid.mean()), 3), frames=int(len(valid)), consistentFrames=len(keep),
               droppedFrames=sorted(set(per_frame) - set(keep)), supportNeeded=need,
               supportedVertexFraction=round(supported, 3), cappedVertices=int(capped.sum()),
               faces=int(len(mesh.faces)), watertight=bool(mesh.is_watertight), mesh=str(out_mesh), rule=FINAL,
               primitiveFit=prim, fittedExtentM=(prim[prim['best']]['dimsM'] if prim.get('best') else None))
    (out_dir / 'final.json').write_text(json.dumps(out), encoding='utf-8')
    return out


# ---- optional EXO quality metric (2026-12-01): the final mesh rendered into the EXO camera vs a SAM 2 EXO mask ----
def _exo_setup(work):
    """(info, exo view, seq meta, poses, mesh in the Point2Pose object frame) for the EXO stages."""
    import trimesh
    from s02_seg_source import FramesSource, exo_view
    info = json.loads((work / 'prep.json').read_text(encoding='utf-8'))
    src = FramesSource(info['segment'])
    exo = exo_view(src.view)
    if exo is None:
        raise ValueError('no EXO camera in this delivery')
    z = load_seq(work / 'seq' if (work / 'seq' / 'done').is_file() else work / 'seq.npz')
    return info, exo, z


def _render(exo, mesh_V, mesh_F, T_world_obj):
    """Silhouette of the mesh (object frame) in the EXO image (bool HxW)."""
    import cv2
    Tw = exo['T_world_from_camera']
    Rcw = Tw[:3, :3].T
    tcw = -Rcw @ Tw[:3, 3]
    Pw = mesh_V @ T_world_obj[:3, :3].T + T_world_obj[:3, 3]
    zc = (Pw @ Rcw.T + tcw)[:, 2]
    W, H = exo['size']
    m = np.zeros((H, W), np.uint8)
    if (zc > .05).all():
        uv = cv2.projectPoints(Pw.reshape(-1, 1, 3), cv2.Rodrigues(Rcw)[0], tcw, exo['K'], exo['D'])[0].reshape(-1, 2)
        # 2026-12-01: fill every triangle on its own. cv2.fillPoly with a LIST of polygons uses the even-odd rule, so
        # overlapping front / back faces cancelled and closed meshes rendered with holes (EXO IoU too low).
        tri = np.round(uv[mesh_F]).astype(np.int32)
        for t in tri:
            cv2.fillConvexPoly(m, t, 1)
    return m.astype(bool)


def _world_obj(z, T, k):
    Rc, tc = np.asarray(z['cam'][k][:9]).reshape(3, 3), np.asarray(z['cam'][k][9:])
    M = np.eye(4)
    M[:3, :3] = Rc.T @ np.asarray(z['R0']).T
    M[:3, 3] = -Rc.T @ tc
    return M @ T[k]


def exo_prep(work, p2p_dir, final_dir=None):
    """EXO frames of the kept exposures (paired within 25 ms) + a box prompt = the rendered final mesh on the first one."""
    import cv2
    import trimesh
    final_dir = Path(final_dir or work)
    info, exo, z = _exo_setup(work)
    fin = json.loads((final_dir / 'final.json').read_text(encoding='utf-8'))
    mesh = trimesh.load(final_dir / 'mesh.obj', force='mesh')
    V = np.asarray(mesh.vertices) + np.asarray(fin['centreM'])       # back into the Point2Pose object frame
    T = np.load(p2p_dir / 'poses.npz', allow_pickle=False)['T_cam_obj']
    exps = np.asarray(z['exposures'])
    pairs = [(q, int(exo['exo_frame'][int(e)])) for q, e in enumerate(exps) if int(exo['exo_frame'][int(e)]) >= 0]
    if len(pairs) < CONFIG['min_frames']:
        raise ValueError(f'only {len(pairs)} exposures paired with EXO')
    out = work / 'exo'
    fdir = out / 'frames'
    fdir.mkdir(parents=True, exist_ok=True)
    want = {f: j for j, (_, f) in enumerate(pairs)}
    cap = cv2.VideoCapture(exo['video'])
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(want))
    f = min(want)
    while f <= max(want):
        ok, img = cap.read()
        if not ok:
            break
        if f in want:
            cv2.imwrite(str(fdir / f'{want[f]}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        f += 1
    prompt = None
    for j, (q, _) in enumerate(pairs):
        s = _render(exo, V, np.asarray(mesh.faces), _world_obj(z, T, q))
        if s.sum() > 200:
            ys, xs = np.nonzero(s)
            prompt = dict(frame=j, box=[float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())])
            break
    if prompt is None:
        raise ValueError('the mesh never projects into the EXO image')
    meta = dict(pairs=pairs, prompt=prompt, size=list(exo['size']), video=exo['video'], sha256=exo.get('sha256'))
    (out / 'prep.json').write_text(json.dumps(meta), encoding='utf-8')
    return dict(paired=len(pairs), prompt=prompt)


def exo_sam(work):
    import torch
    from gpu_budget import gpu_lease
    os.environ.setdefault('S02_GRAY_SKIP', '0')
    out = work / 'exo'
    meta = json.loads((out / 'prep.json').read_text(encoding='utf-8'))
    p = meta['prompt']
    with gpu_lease(4.0, owner='015-reconstruct', stage='sam2-015-exo'):
        from s4_segment import Video
        v = Video(os.environ.get('S4_SAM', 'base_plus'))
        res = v.run(out / 'frames', [(p['frame'], 1, p['box'], [], [])])
    W, H = meta['size']
    m = np.zeros((len(meta['pairs']), H, W), bool)
    for f, mask in (res.get(1) or {}).items():
        mk = np.asarray(mask).reshape(-1, *np.asarray(mask).shape[-2:])[0] > 0
        if mk.shape == (H, W):
            m[int(f)] = mk
    np.savez_compressed(out / 'masks.npz', object=np.packbits(m, axis=-1), shape=np.array(m.shape))
    return dict(frames=int(m.any((1, 2)).sum()))


def exo_score(work, p2p_dir, final_dir=None):
    """EXO IoU per paired frame: the final mesh at the Point2Pose pose vs the EXO SAM 2 mask (quality metric only)."""
    import trimesh
    final_dir = Path(final_dir or work)
    info, exo, z = _exo_setup(work)
    out = work / 'exo'
    meta = json.loads((out / 'prep.json').read_text(encoding='utf-8'))
    zz = np.load(out / 'masks.npz', allow_pickle=False)
    n, H, W = (int(x) for x in zz['shape'])
    masks = np.unpackbits(zz['object'], axis=-1)[..., :W].astype(bool)
    fin = json.loads((final_dir / 'final.json').read_text(encoding='utf-8'))
    mesh = trimesh.load(final_dir / 'mesh.obj', force='mesh')
    V = np.asarray(mesh.vertices) + np.asarray(fin['centreM'])
    T = np.load(p2p_dir / 'poses.npz', allow_pickle=False)['T_cam_obj']
    b = 3
    ious, per, cut = [], [], 0
    for j, (q, f) in enumerate(meta['pairs']):
        m = masks[j]
        if m.sum() < 200:
            per.append(None); continue
        ys, xs = np.nonzero(m)
        if xs.min() <= b or ys.min() <= b or xs.max() >= W - 1 - b or ys.max() >= H - 1 - b:
            cut += 1                                         # both silhouettes are clipped by the same border: comparable
        s = _render(exo, V, np.asarray(mesh.faces), _world_obj(z, T, q))
        iou = float((s & m).sum() / max((s | m).sum(), 1))
        per.append(round(iou, 3)); ious.append(iou)
    ious = np.asarray(ious)
    res = dict(paired=len(meta['pairs']), compared=int(len(ious)),
               iouMedian=round(float(np.median(ious)), 3) if len(ious) else None,
               iouP10=round(float(np.percentile(ious, 10)), 3) if len(ious) else None,
               below05=int((ious < .5).sum()), borderCutFrames=cut, perFrame=per,
               rule='final mesh at the Point2Pose pose rendered in EXO vs the EXO SAM 2 mask; both silhouettes clipped by the image border; '
                    'a quality metric, not a gate (the open back of the mesh lowers it)')
    (out / 'score.json').write_text(json.dumps(res), encoding='utf-8')
    return {k: v for k, v in res.items() if k != 'perFrame'}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('stage', choices=('prep', 'sam', 'depth', 'finalize', 'exoprep', 'exosam', 'exoscore'))
    ap.add_argument('--work', required=True, type=Path)
    ap.add_argument('--seg')
    ap.add_argument('--start', type=float)
    ap.add_argument('--end', type=float)
    ap.add_argument('--stride', type=int, default=2)
    ap.add_argument('--prompt', default='{"type":"auto_wrist"}')
    ap.add_argument('--p2p', type=Path)
    ap.add_argument('--full-res', action='store_true')
    ap.add_argument('--out', type=Path, help='finalize: output folder (default --work)')
    a = ap.parse_args()
    if a.stage == 'prep':
        out = prep(a.seg, a.start, a.end, a.stride, json.loads(a.prompt), a.work, a.full_res)
        out = {k: v for k, v in out.items() if k != 'exposures'}
    elif a.stage == 'sam':
        out = sam(a.work)
    elif a.stage == 'depth':
        out = depth(a.work)
    elif a.stage == 'finalize':
        out = finalize(a.work, a.p2p, a.out)
    elif a.stage == 'exoprep':
        out = exo_prep(a.work, a.p2p, a.out)
    elif a.stage == 'exosam':
        out = exo_sam(a.work)
    else:
        out = exo_score(a.work, a.p2p, a.out)
    print(json.dumps(out), flush=True)


if __name__ == '__main__':
    main()
