"""Node 1.5 reconstruction child: runs Point2Pose (third_party/point-to-pose, BootsTAPIR tracker) in its own venv
(runtime/envs/p2p) on a prepared RGB-D sequence and exports the fused TSDF mesh. Never imported by the service.

  python s015_p2p_child.py --input seq.npz --out <dir> [--config <yaml>]

seq.npz: rgb (n,H,W,3) uint8 RGB, depth (n,H,W) float32 metres, mask (n,H,W) uint8 0/1 (object), K (3,3).
Writes <out>/poses.npz (T_cam_obj (n,4,4), valid (n,)), <out>/mesh/pred_mesh_obj_0.ply (+ _textured.glb when
possible) and <out>/child.json (timing, peak VRAM, frames, versions). All checkpoints are loaded with
torch.load(weights_only=True) (the upstream calls are routed through a safe loader).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def _data_root():
    # 2026-12-01: compute / runtime / model paths come from scripts/data_root.py (this child runs isolated, -I)
    import importlib.util
    spec = importlib.util.spec_from_file_location('data_root', ROOT / 'scripts' / 'data_root.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DR = _data_root()
P2P = DR.code_root() / 'third_party' / 'point-to-pose'
CKPT = dict(sam2=DR.model_path('sam2.1') / 'sam2.1_hiera_small.pt',
            tapir=DR.model_path('p2p') / 'tapir' / 'causal_bootstapir_checkpoint.pt')
GTSAM_SITE = DR.runtime_root() / 'envs/gtsam/Lib/site-packages'
GTSAM_DLLS = DR.runtime_root() / 'envs/gtsam/Library/bin'


def _env():
    os.environ['TORCH_HOME'] = str(DR.model_path('p2p') / 'torch-hub')   # SuperPoint weights fetched beforehand
    import importlib.util
    if importlib.util.find_spec('gtsam') is None:
        # old split layout only (p2p venv + separate conda gtsam env). The merged ego-recon env (2026-12-02) has gtsam
        # itself; adding the old env's DLL folders there could load mismatched shared libraries.
        os.environ['PATH'] = str(GTSAM_DLLS) + os.pathsep + os.environ.get('PATH', '')
        if hasattr(os, 'add_dll_directory'):
            for d in (GTSAM_DLLS, GTSAM_DLLS.parents[1], GTSAM_DLLS.parents[1] / 'DLLs'):   # conda gtsam's DLL deps
                if d.is_dir():
                    os.add_dll_directory(str(d))
        sys.path.append(str(GTSAM_SITE))       # conda gtsam 4.3 (no Windows wheel on PyPI); numpy stays the venv's
    sys.path.insert(0, str(P2P))
    import gtsam  # noqa: F401  -- first, before open3d / cv2 load their own copies of shared DLLs (tbb etc.)
    import torch
    _load = torch.load

    def safe_load(f, *a, **k):
        k['weights_only'] = True
        return _load(f, *a, **k)
    torch.load = safe_load


def load_seq(path):
    """The prepared sequence: a directory (chunked memory-mapped .npy arrays, 2026-12-01) or a legacy seq.npz."""
    path = Path(path)
    if path.is_dir():
        out = {k: __import__("numpy").load(path / f'{k}.npy', mmap_mode='r') for k in ('rgb', 'depth', 'mask')}
        meta = __import__("numpy").load(path / 'meta.npz', allow_pickle=False)
        out.update({k: meta[k] for k in meta.files})
        return out
    z = __import__("numpy").load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def config(out, base=None, override=None):
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(str(base or P2P / 'configs/ycbineoat/eccv_final.yaml'))
    p = cfg.pipeline.params
    for k in ('debug_dir', 'pose_save_path', 'key_points_save_path', 'meta_data_save_path', 'cropped_pcd_dir'):
        if k in p:
            p[k] = str(out / 'debug' / k)
    p.save_meta_data = False
    p.sdf_mesh_save_dir = str(out / 'mesh')
    p.sdf_mesh_save_every = 0
    p.use_segmenter = False                    # masks come from 02's SAM 2 (every frame)
    cfg.reconstructor.params.sdf_use_gpu = False   # pycuda not built: numba CPU TSDF
    for sec in ('segmenter',):
        if sec in cfg and 'params' in cfg[sec]:
            cfg[sec].params.checkpoint = str(CKPT['sam2'])
            cfg[sec].params.model_cfg = 'configs/sam2.1/sam2.1_hiera_s.yaml'
    cfg.tracker.params.checkpoint_path = str(CKPT['tapir'])
    for key, value in (override or {}).items():      # e.g. {"reconstructor.params.sdf_voxel_size": 0.0025}
        OmegaConf.update(cfg, key, value, merge=True)
    for sec in cfg:
        params = cfg[sec].get('params') if hasattr(cfg[sec], 'get') else None
        if params is not None and 'debug_dir' in params:
            params.debug_dir = str(out / 'debug' / sec)
        if params is not None and 'debug_level' in params:
            params.debug_level = 0
    return cfg


def run(inp, out, base=None, override=None):
    _env()
    import numpy as np
    import torch
    from point2pose.pipeline.modular_pipeline import ModularPipeline
    from point2pose.data_types.frame import Frame
    from point2pose.utils.mesh_eval import export_final_meshes_from_pipeline
    out.mkdir(parents=True, exist_ok=True)
    z = load_seq(inp)                                 # seq dir (memory-mapped) or seq.npz
    rgb, depth, mask, K = z['rgb'], z['depth'], z['mask'], z['K'].astype(np.float64)
    n = len(rgb)
    cfg = config(out, base, override)
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    pipe = ModularPipeline(cfg)
    load_s = time.perf_counter() - t0
    poses, valid, step_s = np.full((n, 4, 4), np.nan), np.zeros(n, bool), []
    dev = torch.device('cuda')
    for i in range(n):
        t1 = time.perf_counter()
        m = torch.from_numpy(mask[i].astype(np.uint8)).unsqueeze(0).unsqueeze(0).to(dev)
        frame = Frame(id=i, rgb=rgb[i], depth=depth[i].astype(np.float32), mask=m, intrinsics=K, depth_factor=1.0,
                      timestamp=float(i))
        pose = pipe.step(frame)
        if pose is not None:
            P = np.asarray(pose, float).reshape(4, 4)
            if np.isfinite(P).all():
                poses[i], valid[i] = P, True
        torch.cuda.synchronize()
        step_s.append(time.perf_counter() - t1)
    t2 = time.perf_counter()
    meshes = export_final_meshes_from_pipeline(pipe, str(out / 'mesh'))
    export_s = time.perf_counter() - t2
    np.savez_compressed(out / 'poses.npz', T_cam_obj=poses, valid=valid)
    info = dict(frames=n, valid=int(valid.sum()), loadS=round(load_s, 1), stepMsMedian=round(float(np.median(step_s)) * 1e3, 1),
                stepMsP90=round(float(np.percentile(step_s, 90)) * 1e3, 1), trackS=round(float(sum(step_s)), 1),
                exportS=round(export_s, 1), peakAllocGb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                peakReservedGb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 2),
                meshes={str(k): v for k, v in (meshes or {}).items()}, torch=torch.__version__, tracker=cfg.tracker.type)
    (out / 'child.json').write_text(json.dumps(info, indent=1), encoding='utf-8')
    print(json.dumps(info))
    return info


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--input', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--config', type=Path)
    ap.add_argument('--override', default='{}', help='JSON {dotted.config.key: value}')
    a = ap.parse_args()
    run(a.input, a.out, a.config, json.loads(a.override))
