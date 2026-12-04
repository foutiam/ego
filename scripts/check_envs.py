"""Verify the exported Python environments using CPU-only imports and a small NumPy calculation."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_root

MODULES = {
    'ego-capture': ('scipy', 'cv2', 'av', 'serial', 'mediapipe'),
    'ego-main': ('scipy', 'cv2', 'av', 'mediapipe'),
    'ego-gpu': ('transformers', 'utils3d_moge', 'kornia', 'open3d', 'warp', 'trimesh', 'timm', 'nvdiffrast.torch'),
    'ego-recon': ('gtsam', 'scipy', 'mediapy', 'open3d') if os.name == 'nt' else ('gtsam', 'scipy'),
}
PROBE = (
    "import importlib, sys; "
    "import numpy as n; n.testing.assert_allclose(n.linalg.inv(n.eye(2)*2), n.eye(2)/2); "
    "assert all(importlib.import_module(name) for name in sys.argv[1:]); print(sys.version.split()[0]);"
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env', choices=MODULES, action='append', help='Verify a selected environment only')
    parser.add_argument('--json', type=Path)
    parser.add_argument('--python-root', type=Path, help='use existing envs under this directory for a CPU-only check')
    args = parser.parse_args(argv)
    report = {}
    names = args.env or MODULES
    for name in names:
        modules = MODULES[name]
        python = (args.python_root / name / ('python.exe' if os.name == 'nt' else 'bin/python')
                  if args.python_root else data_root.env_python(name))
        env = data_root.env_subprocess_env(python)
        env.update(CUDA_VISIBLE_DEVICES='', NVIDIA_VISIBLE_DEVICES='none', PYTHONNOUSERSITE='1')
        try:
            result = subprocess.run([str(python), '-I', '-B', '-c', PROBE, *modules], env=env,
                                    capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=90)
            report[name] = {'ok': result.returncode == 0, 'out': result.stdout.strip(), 'error': result.stderr.strip()}
        except (OSError, subprocess.TimeoutExpired) as exc:
            report[name] = {'ok': False, 'error': str(exc)}
        print(name, 'OK' if report[name]['ok'] else 'FAILED')
    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + chr(10), encoding='utf-8')
    return 0 if all(row['ok'] for row in report.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
