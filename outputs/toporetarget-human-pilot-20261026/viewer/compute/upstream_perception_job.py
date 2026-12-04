"""Local-service runner for the registered 07/08 upstream perception methods.

Called by the local service exactly like the 02 runners
(--clip --job-id --progress --target-revision) with --method selecting:
  object_mesh_s7_parametric   (07) cup mesh from the 07 profile -> computed/<clip>/manifest-07-mesh.json
  scene_camera_smoothing_s3   (08) bounded camera smoothing      -> computed/<clip>/manifest-08-camera-smoothing.json
GPU steps run in runtime/envs/perception-gpu as a subprocess. Every output is a
new version directory; existing V6/V7 pointers and node04 are not touched.
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

VIEWER = Path(__file__).resolve().parents[1]
ROOT = VIEWER.parents[2]
sys.path[:0] = [str(VIEWER / 'compute'), str(ROOT / 'code'), str(ROOT / 'scripts')]
GPU_PYTHON = _data_root.env_python('perception-gpu')
METHODS = {
    'object_mesh_s7_parametric': dict(node='07', pointer='manifest-07-mesh.json'),
    'scene_camera_smoothing_s3': dict(node='08', pointer='manifest-08-camera-smoothing.json'),
}


def progress(path, status, pct, message):
    from contact_visual_v7 import write_progress
    write_progress(path, status, pct, message)


def gpu(args, log):
    env = {k: os.environ[k] for k in ('SystemRoot', 'WINDIR', 'PATH', 'PATHEXT', 'NUMBER_OF_PROCESSORS',
                                      'PROCESSOR_ARCHITECTURE', 'COMSPEC', 'TEMP', 'TMP') if k in os.environ}
    env.update(PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    env.update({k: v for k, v in os.environ.items() if k in ('EGO02_DEV_OUT', 'EGO02_DEV_WINDOW')})
    result = subprocess.run([str(GPU_PYTHON), '-u', *args], env=env, cwd=str(ROOT), capture_output=True, text=True)
    log.write_text(result.stdout + '\n' + result.stderr, encoding='utf8')
    if result.returncode:
        raise RuntimeError(result.stderr[-1500:])
    return result.stdout


def stamp_pointer(parent, name, job, revision):
    path = parent / name
    row = json.loads(path.read_text(encoding='utf8'))
    row.update(jobId=job, targetRevision=revision, status='complete', clip=parent.name)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(row, ensure_ascii=False), encoding='utf8')
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clip', required=True)
    parser.add_argument('--job-id', required=True)
    parser.add_argument('--method', required=True, choices=sorted(METHODS))
    parser.add_argument('--progress', type=Path)
    parser.add_argument('--target-revision')
    args = parser.parse_args()
    from s02_seg_source import result_dir
    parent = result_dir(args.clip)
    from s02_seg_source import base_manifest, source_inputs, is_segment
    base = base_manifest(args.clip)
    revision = base['targetRevision']
    if args.target_revision is not None and args.target_revision != revision:
        raise ValueError('当前目标没有匹配的 30 Hz 来源，请重新计算。')
    try:
        if args.method == 'object_mesh_s7_parametric':
            progress(args.progress, 'running', 20, '07：正在由参数档案生成杯体网格。')
            from s7_cup_mesh import write_mesh
            descriptor = write_mesh(source_inputs(args.clip).shape['object_id'])
            rel = _data_root.rel(descriptor.resolve(), VIEWER.parent.resolve()).as_posix()
            pointer = dict(schema='ego-07-mesh-index-v1', status='complete', owner='07', clip=args.clip, jobId=args.job_id,
                           targetRevision=revision, samplingIdentitySha256=base['samplingIdentitySha256'],
                           outputHz=30, deliverySha256=base.get('deliverySha256'),
                           methodId=args.method, descriptorUrl=rel,
                           descriptorSha256=hashlib.sha256(descriptor.read_bytes()).hexdigest())
            tmp = parent / 'manifest-07-mesh.json.tmp'
            tmp.write_text(json.dumps(pointer), encoding='utf8')
            os.replace(tmp, parent / 'manifest-07-mesh.json')
        else:
            progress(args.progress, 'running', 20, '08：正在有界平滑相机轨迹。')
            from s3_camera_smoothing import run
            run(args.clip, args.job_id)
        stamp_pointer(parent, METHODS[args.method]['pointer'], args.job_id, revision)
        if not is_segment(args.clip):  # seg- pointers carry deliverySha256 + samplingIdentitySha256 instead
            from upstream_bindings import stamp as stamp_bindings
            stamp_bindings(args.clip, args.method)
        progress(args.progress, 'complete', 100, f"{METHODS[args.method]['node']} 上游方法已保存。")
    except Exception as error:
        progress(args.progress, 'failed', 0, str(error)[:300])
        raise


if __name__ == '__main__':
    main()
