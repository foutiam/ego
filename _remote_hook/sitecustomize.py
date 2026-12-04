"""Remote executor hook (2026-12-02): the workbench code names its subprocess interpreters with Windows venv paths
(runtime/envs/<env>/Scripts/python.exe). On the Linux executor the merged envs are R/runtime/envs/{ego-main,ego-gpu};
this hook patches those module constants after import, so no workbench file has to change. Loaded through
PYTHONPATH by scripts/remote_compute_exec.py (and inherited by every subprocess it starts). Local runs never load it.
"""
import importlib.abc
import importlib.util
import os
import sys
from pathlib import Path

RUNTIME = Path(os.environ.get('EGO_RUNTIME_ROOT', '/nonexistent'))
GPU = RUNTIME / 'envs/ego-gpu/bin/python'
MAIN = RUNTIME / 'envs/ego-main/bin/python'
GRAPH = RUNTIME / 'envs/ego-recon/bin/python'     # remote ego-recon = its gtsam part only (02 factor graph)
MAP = dict(perception=GPU, fpose=GPU, gtsam=GRAPH)


def _patch(mod):
    n = mod.__name__
    if n == 's4_pipeline' and isinstance(getattr(mod, 'PY', None), dict):
        mod.PY.update({k: v for k, v in MAP.items() if k in mod.PY})
    if n == 'workflow_02_seg':
        mod.GPU_PYTHON, mod.FPOSE_PYTHON = GPU, GPU
    for attr in ('GPU_PYTHON', 'PERCEPTION'):
        if n in ('s1_sam2gd_masks', 'upstream_perception_job', 's02_scene_assets') and hasattr(mod, attr):
            setattr(mod, attr, GPU)


class _Finder(importlib.abc.MetaPathFinder):
    WATCH = {'s4_pipeline', 'workflow_02_seg', 's1_sam2gd_masks', 'upstream_perception_job', 's02_scene_assets'}

    def find_spec(self, name, path, target=None):
        if name not in self.WATCH:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return spec
        orig = spec.loader.exec_module

        def exec_module(module, _orig=orig):
            _orig(module)
            _patch(module)
        spec.loader.exec_module = exec_module
        return spec


if RUNTIME.is_dir() and not any(isinstance(f, _Finder) for f in sys.meta_path):
    sys.meta_path.insert(0, _Finder())
