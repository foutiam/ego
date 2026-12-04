"""Remote side of a compute package (2026-12-02). Runs on the Linux GPU server under R/code; never edits code.

  <R>/runtime/envs/ego-main/bin/python <R>/code/scripts/remote_compute_exec.py <job.json>

job.json: {job, seg, node ('02'|'03'), methods, gpu, dev (bool), release}. Sets the remote roots, pins the job to one
GPU, points the 02/03 subprocess interpreters at the Linux envs (sitecustomize hook in R/code/_remote_hook), runs the
same entry the local service runs (workflow_02_seg.run_segment / 03 segment runner) and writes R/jobs/<job>/result.json
with the list of files the run wrote (relative to the data workspace) and their sha256.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
R = CODE.parent


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 22), b''):
            h.update(c)
    return h.hexdigest()


SMALL_COPY = 1 << 20      # inputs below 1 MB are copied (pointer and selection files may be rewritten in place)


def snapshot(files, data):
    """Materialise {rel: sha256} under `data`: small files copied, large ones hard-linked to R/blobs/<sha> (blobs are
    made read-only, so an in-place write to a large input fails instead of changing the store). Raises when a blob is
    missing."""
    import shutil
    import stat
    missing = []
    for rel, digest in sorted(files.items()):
        blob = R / 'blobs' / digest
        dst = data / rel
        if dst.exists():
            continue
        if not blob.is_file():
            missing.append(rel)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if blob.stat().st_size < SMALL_COPY:
            shutil.copyfile(blob, dst)
        else:
            os.chmod(blob, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            try:
                os.link(blob, dst)
            except OSError:
                shutil.copyfile(blob, dst)
    if missing:
        raise FileNotFoundError(f'{len(missing)} snapshot inputs are not in R/blobs, e.g. {missing[:3]}')
    return data


def main(job_path):
    job = json.loads(Path(job_path).read_text(encoding='utf-8'))
    work = R / 'jobs' / job['job']
    work.mkdir(parents=True, exist_ok=True)
    data = R / 'data'
    if (work / 'inputs.json').is_file():
        # 2026-12-04: the job reads only its own input snapshot (relative path -> sha256, written by the local side when
        # the job was submitted), taken out of the content-addressed store R/blobs into the job folder. The shared
        # R/data stays add-only and is no longer an input source, so two jobs with two versions of one file each see
        # their own version and nothing is overwritten.
        data = snapshot(json.loads((work / 'inputs.json').read_text(encoding='utf-8')), work / 'data')
    os.environ.update(EGO_CODE_ROOT=str(CODE), EGO_DATA_WORKSPACE=str(data), EGO_RUNTIME_ROOT=str(R / 'runtime'),
                      EGO_MODELS_ROOT=str(R / 'models'), CUDA_VISIBLE_DEVICES=str(job['gpu']),
                      EGO_REMOTE_JOB=job['job'], PYTHONPATH=str(CODE / '_remote_hook'),
                      HF_HOME=str(R / 'models/hf-cache'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      TORCH_HOME=str(R / 'models/torch-cache'))
    # the job owns its claimed card: leases are per job and budget-only (the physical check reads nvidia-smi for every
    # card on the server, not just CUDA_VISIBLE_DEVICES, and other users' memory on another card blocked the lease)
    os.environ.update(EGO_GPU_PHYSICAL_CHECK='0', EGO_GPU_BUDGET_GB='31', EGO_GPU_RESERVE_GB='1',
                      EGO_GPU_LEASE_FILE=str(work / 'gpu-leases.json'), EGO_RAM_LEASE_FILE=str(work / 'ram-leases.json'))
    tmp = (work / 'tmp') if data != R / 'data' else data / 'outputs/capture-station/tmp' / job['job']
    tmp.mkdir(parents=True, exist_ok=True)
    os.environ.update(TMPDIR=str(tmp), TEMP=str(tmp), TMP=str(tmp))
    if job.get('dev'):
        # snapshot jobs keep their dev output in the job folder (a full recompute, nothing shared); older jobs share
        os.environ['EGO02_DEV_OUT'] = str(work / 'dev-out' if data != R / 'data' else R / 'dev-out')
    sys.path[:0] = [str(CODE / '_remote_hook'), str(CODE / 'scripts'), str(CODE / 'code'),
                    str(CODE / 'outputs/toporetarget-human-pilot-20261026/viewer/compute')]
    import sitecustomize  # noqa: F401  (the hook; also inherited by subprocesses through PYTHONPATH)
    seg = job['seg']
    seg_dir = Path(os.environ['EGO02_DEV_OUT']) / seg if job.get('dev') else \
        data / 'outputs/toporetarget-human-pilot-20261026/viewer/computed' / seg
    before = {p: p.stat().st_mtime_ns for p in seg_dir.rglob('*') if p.is_file()} if seg_dir.is_dir() else {}
    started = time.time()
    t = time.perf_counter()
    status, report, error = 'complete', None, None
    try:
        if job['node'] == '02':
            import workflow_02_seg as w
            report = w.run_segment(seg, tuple(job['methods']))
        elif job['node'] == '03':
            from workflow_segments import Segments
            import workflow_recorded_perception as wrp
            segments = Segments()
            segment = segments.resolve(seg)
            payloads = []
            for method in job['methods']:
                # the perception payload is a job record, not a result: dev keeps it with the dev output, a real run
                # keeps it in the job folder (results are the pointer + version files the 03 runner publishes)
                dest = (seg_dir if job.get('dev') else work) / f'remote-03-{method}.json'
                dest.parent.mkdir(parents=True, exist_ok=True)
                wrp.run(segment, segments.registry, 'skeleton', method, dest)
                try:
                    doc = json.loads(dest.read_text(encoding='utf-8'))
                    payloads.append(dict(method=method, status=doc.get('status'), reason=doc.get('reason')))
                except (OSError, ValueError):
                    payloads.append(dict(method=method, status='failed', reason='no payload'))
            report = dict(methods=job['methods'], payloads=payloads)
            if any(x['status'] != 'complete' for x in payloads):
                status = 'failed'
                error = '; '.join(f"{x['method']}: {x['reason']}" for x in payloads if x['status'] != 'complete')
        else:
            raise ValueError(f"node {job['node']} is not a remote node")
    except Exception as e:  # noqa: BLE001 -- recorded in the result for the local side
        status, error = 'failed', f'{type(e).__name__}: {e}'
    written = []
    if seg_dir.is_dir():
        for p in sorted(seg_dir.rglob('*')):
            if p.is_file() and before.get(p) != p.stat().st_mtime_ns and p.stat().st_mtime >= started - 1:
                written.append(dict(rel=p.relative_to(seg_dir).as_posix(), sha256=sha(p), bytes=p.stat().st_size))
    result = dict(schema='ego-remote-result-v1', job=job['job'], seg=seg, node=job['node'], status=status, error=error,
                  seconds=round(time.perf_counter() - t, 1), gpu=job['gpu'], release=(CODE / 'RELEASE').read_text().strip()
                  if (CODE / 'RELEASE').is_file() else None, segDir=str(seg_dir), written=written, report=report)
    (work / 'result.json').write_text(json.dumps(result, indent=1, default=str), encoding='utf-8')
    print(json.dumps(dict(status=status, error=error, files=len(written), seconds=result['seconds'])))


if __name__ == '__main__':
    main(sys.argv[1])
