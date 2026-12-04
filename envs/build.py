"""Build an exported conda environment from its platform lock and requirements."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'scripts'))
import data_root

NAMES = ('ego-capture', 'ego-main', 'ego-gpu', 'ego-recon')
WINDOWS = os.name == 'nt'
PLATFORM = 'win-64' if WINDOWS else 'linux-64'
DIFFRAST_URL = ('https://github.com/NVlabs/nvdiffrast/archive/refs/heads/main.zip'
                '#sha256=05c2a71ebe6561f116b07128bfaba59b8a7cedb3ea122112d83899b4c28b074b')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=NAMES)
    parser.add_argument('--step', choices=('conda', 'pip', 'extra', 'activate', 'all'), default='all')
    args = parser.parse_args(argv)
    name, step = args.name, args.step
    root = data_root.runtime_root()
    managed = root / 'miniforge' / ('Scripts/conda.exe' if WINDOWS else 'bin/conda')
    configured_conda = os.environ.get('EGO_CONDA')
    conda = configured_conda or (str(managed) if managed.is_file() else shutil.which('conda'))
    prefix = root / 'envs' / name
    python = prefix / ('python.exe' if WINDOWS else 'bin/python')
    lock = HERE / name / f'conda-{PLATFORM}.txt'
    requirements = HERE / name / 'requirements.txt'
    log = data_root.layer('logs') / 'env-build' / f'{name}-{PLATFORM}.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    data_root.layer('tmp')
    env = data_root.child_env()
    env.update(PIP_CACHE_DIR=str(data_root.layer('cache') / 'pip'),
               CONDA_PKGS_DIRS=str(data_root.layer('cache') / 'conda-pkgs'),
               PYTHONNOUSERSITE='1', CONDA_REGISTER_ENVS='false')
    env = data_root.env_subprocess_env(python, env)

    def run(command):
        with log.open('a', encoding='utf-8') as stream:
            subprocess.run([str(part) for part in command], env=env, stdout=stream,
                           stderr=subprocess.STDOUT, check=True)

    if step in ('conda', 'all') and not python.is_file():
        if not conda:
            parser.error('Install Miniforge and set EGO_CONDA to its conda executable.')
        run((conda, 'create', '--yes', '--copy', '--no-shortcuts', '--prefix', prefix, '--file', lock))
        env = data_root.env_subprocess_env(python, env)
    if step in ('pip', 'extra', 'activate', 'all') and not python.is_file():
        parser.error('Create the selected conda environment first.')
    if step in ('pip', 'all') and (WINDOWS or name != 'ego-recon'):
        # Always install into the selected environment. A bare Python in conda run can pick up another installation on Windows.
        run((python, '-I', '-c',
             'import pathlib,sys,pip; p=pathlib.Path(sys.argv[1]).resolve(); '
             'assert pathlib.Path(sys.prefix).resolve()==p and pathlib.Path(pip.__file__).resolve().is_relative_to(p)',
             prefix))
        command = [python, '-I', '-m', 'pip', 'install', '--disable-pip-version-check']
        if name == 'ego-capture':
            command.append('--only-binary=:all:')
        wheels = os.environ.get('EGO_WHEELHOUSE')
        if wheels:
            command.extend(('--find-links', wheels))
        run((*command, '-r', requirements))
    if step in ('extra', 'all') and name == 'ego-gpu':
        env.setdefault('TORCH_CUDA_ARCH_LIST', '8.9' if WINDOWS else '12.0')
        env.setdefault('MAX_JOBS', '8')
        run((python, '-m', 'pip', 'install', 'ninja'))
        run((python, '-m', 'pip', 'install', '--no-build-isolation', DIFFRAST_URL))
    if step in ('extra', 'all') and name == 'ego-recon' and WINDOWS:
        third = ROOT / 'third_party'
        paths = [third / package for package in ('LightGlue', 'sam2-rt', 'tapnet', 'point-to-pose')]
        missing = [p.name for p in paths if not p.is_dir()]
        if missing:
            parser.error('Provision the required upstream sources from LICENSE-THIRD-PARTY.md first: ' + ', '.join(missing))
        env['SAM2_BUILD_CUDA'] = '0'
        run((python, '-m', 'pip', 'install', '--no-deps', '--no-build-isolation', *paths[:3]))
        run((python, '-m', 'pip', 'install', '--no-deps', '-e', paths[3]))
    if WINDOWS and step in ('activate', 'extra', 'all'):
        site = prefix / 'Lib' / 'site-packages'
        shutil.copyfile(HERE / '_ego_conda_activate.py', site / '_ego_conda_activate.py')
        (site / '00-ego-conda-activate.pth').write_text('import _ego_conda_activate' + chr(10), encoding='utf-8')
    print(f'{name} {step} ready. Build log: {log}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
