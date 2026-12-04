"""Node 1.5 · reconstruct a model of the interaction object from a time range of a segment (Point2Pose).

run(seg, source_seg, start, end, prompt, stride=2):
  1. manifest-015 of seg -> status reconstructing (previousSelection = the model in force, with its modelHash)
  2. s015_prep.py prep / sam / depth (fpose / perception envs; cached under viewer/computed/<source_seg>/015-reconstruct/<key>)
  3. s015_p2p_child.py (runtime/envs/p2p venv) -> poses + TSDF mesh
  4. s015_prep.py finalize -> largest component, centred, metres; scale check vs the clip's depth points
  5. scale check fails -> status failed (error, previousSelection kept); the model is not selected
     else: {mesh.obj, descriptor.json} in <work>/model/<sha16>/ (library no, default) or viewer/objects07/rec-<recording>-
     <key12>/<sha16>/ (library yes), pinned by the logical URL objects07://<modelId>/<sha16>/descriptor.json as the
     segment's override (source 07_mesh shape), then manifest-015 resolved (source reconstruction).
Never runs in the 8796 service process itself: every heavy step is a child process.
"""
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

VIEWER = Path(__file__).resolve().parents[1]
ROOT = VIEWER.parents[2]
for p in (str(ROOT / 'scripts'), str(ROOT / 'code'), str(VIEWER / 'compute')):
    if p not in sys.path:
        sys.path.append(p)

METHOD, VERSION = 'point2pose', 'p2p-5185622-bootstapir-edge3-depth960-final2-20261201'
import data_root as _data_root                                     # 2026-12-01: compute root from data_root
P2P_PY = _data_root.env_python('p2p')
HERE = Path(__file__).resolve().parent
# Point2Pose config profiles (2026-12-01): 'default' = the paper config (5 mm TSDF); 'fine' = 2.5 mm TSDF, more
# keyframes (5 deg), denser points and the local pose graph, for a single object whose fused shape smears
P2P_PROFILES = {
    'default': {},
    'fine': {'reconstructor.params.sdf_voxel_size': 0.0025, 'criterion.params.max_angle_deg': 5,
             'sampler.params.num_points': 50, 'sampler.params.max_points': 100, 'pipeline.params.use_local_graph': True},
}


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def _key(source_seg, start, end, prompt, stride, resolution=960, profile='default'):
    return hashlib.sha256(json.dumps(dict(s=source_seg, a=round(start, 3), b=round(end, 3), p=prompt, k=stride, v=VERSION,
                                          **({'r': resolution} if resolution != 960 else {}), **({'p2p': profile} if profile != 'default' else {})),
                                     sort_keys=True).encode()).hexdigest()


# model weight / package stores stay where the weights are (data_root: weights move later with the model plan)
CACHE = _data_root.runtime_root() / 'cache'


def child_env(env=None):
    """Temp files and pure caches of the s015 children under the data root (scripts/data_root.py, 2026-12-01:
    <root>/tmp, <root>/cache); weight / package stores (TORCH_HOME, HF_HOME, XDG_CACHE_HOME, PIP_CACHE_DIR) stay in
    runtime/cache, where the downloaded weights are. Nothing writes to C:."""
    import data_root
    e = data_root.child_env(env)                     # TEMP / TMP / TMPDIR, MPLCONFIGDIR, CUDA_CACHE_PATH, NUMBA_CACHE_DIR
    cache = data_root.layer('cache')
    for k, sub in dict(TRITON_CACHE_DIR='triton', OPEN3D_CACHE='open3d').items():
        (cache / sub).mkdir(parents=True, exist_ok=True)
        e[k] = str(cache / sub)
    for k, sub in dict(TORCH_HOME='torch', HF_HOME='hf', XDG_CACHE_HOME='xdg', PIP_CACHE_DIR='pip').items():
        (CACHE / sub).mkdir(parents=True, exist_ok=True)
        e[k] = str(CACHE / sub)
    e.pop('HYDRA_FULL_ERROR', None)
    return e


def _run(cmd, log, env=None):
    env = child_env(env)
    t = time.perf_counter()
    with open(log, 'w', encoding='utf-8') as f:
        r = subprocess.run([str(c) for c in cmd], cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT, env=env)
    text = Path(log).read_text(encoding='utf-8', errors='replace')
    if r.returncode:
        raise RuntimeError(f'{Path(str(cmd[1])).name} failed (rc {r.returncode}): {text[-800:]}')
    last = [l for l in text.splitlines() if l.startswith('{')]
    return (json.loads(last[-1]) if last else {}), time.perf_counter() - t


def exo_metric(work, p2p, final_dir, S, timing):
    """Optional EXO IoU of the final mesh (quality metric only; any failure -> {status: ...}, never fails the run)."""
    prep = HERE / 's015_prep.py'
    t0 = time.perf_counter()
    try:
        _run([S.PY['fpose'], '-u', prep, 'exoprep', '--work', work, '--p2p', p2p, '--out', final_dir], work / 'exo-prep.log')
        _run([S.PY['perception'], '-u', prep, 'exosam', '--work', work], work / 'exo-sam.log')
        res, _ = _run([S.PY['fpose'], '-u', prep, 'exoscore', '--work', work, '--p2p', p2p, '--out', final_dir], work / 'exo-score.log')
        res = dict(res, status='scored')
    except Exception as e:
        res = dict(status='not scored', reason=f'{type(e).__name__}: {e}'[:300])
    timing['exo'] = time.perf_counter() - t0
    return res


def _in_force(seg):
    """previousSelection: the model in force (with its modelHash), or None."""
    import s015_object_model as N
    old = N.read(seg)
    if not old:
        return None
    if old.get('status') == 'selected' and old.get('selection'):
        return dict(old['selection'], modelHash=old.get('modelHash'))
    return old.get('previousSelection')


def detection_text_for(label, detection_text=None):
    """GroundingDINO text: the given one, else the label when it is plain ASCII, else 'an object' (a Chinese label
    such as 红杯 names the model in the picker but is never used as detection text)."""
    text = (detection_text or '').strip() or (label if label and label.isascii() else 'an object')
    return text if text.endswith('.') else text + '.'


def write_descriptor(recording, key, mesh_path, recon, label='an object', detection_text=None, folder=None):
    """mesh.obj + descriptor.json (ego-07-object-mesh-v1) in <folder>/<sha16>/: the 06 library
    (objects07/rec-<recording>-<key12>, folder None) or the segment-local cache (<work>/model). Returns
    (modelId, logical descriptor URL objects07://<modelId>/<sha16>/descriptor.json, descriptor sha256)."""
    import shutil
    import s015_object_model as N
    model_id = f'rec-{recording}-{key[:12]}'
    data = Path(mesh_path).read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    display_label = label or 'an object'
    detection = detection_text_for(label, detection_text)
    slot = sha[:16]
    url = N.logical_url(model_id, slot)
    previous = N.descriptor_path(url)
    if previous.is_file():
        old = json.loads(previous.read_text(encoding='utf8'))
        if (old.get('label'), old.get('detectionText')) != (display_label, detection):
            # Same source and mesh, different requested metadata. Keep the earlier selection usable.
            identity = hashlib.sha256(json.dumps([sha, display_label, detection]).encode()).hexdigest()
            model_id = f'rec-{recording}-{identity[:8]}-{key[:12]}'
            slot = identity[:16]
            url = N.logical_url(model_id, slot)
            previous = N.descriptor_path(url)
    d = (Path(folder) if folder else _data_root.viewer_data() / 'objects07' / model_id) / slot
    if previous.is_file():
        # Existing selections pin these exact bytes. Per-run timings must not change an older pin.
        data = previous.read_bytes()
        if not folder and previous.parent != d:
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy2(previous.parent / 'mesh.obj', d / 'mesh.obj')
            shutil.copy2(previous, d / 'descriptor.json')
        return model_id, url, hashlib.sha256(data).hexdigest()
    d.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(mesh_path, d / 'mesh.obj')
    desc = dict(schema='ego-07-object-mesh-v1', owner='1.5', objectId=model_id, label=label or 'an object',
                detectionText=detection_text_for(label, detection_text),
                mesh_path='mesh.obj', units='m', mesh_sha256=sha, origin='reconstruction', originConvention='geometric_center',
                symmetry=dict(type='none', axisymmetric=False, kind='none', source='reconstruction', visual='textured'), source=dict(recordingId=recording, segment=recon['sourceSegment'],
                startS=recon['startS'], endS=recon['endS']), reconstruction=recon,
                semantics='reconstructed from a recording by Point2Pose (TSDF of stereo depth); not a scan or a CAD model')
    p = d / 'descriptor.json'
    p.write_text(json.dumps(desc, indent=1), encoding='utf-8')
    dsha = hashlib.sha256(p.read_bytes()).hexdigest()
    return model_id, url, dsha


def pin(recording, seg, model_id, descriptor_url, descriptor_sha):
    """Save the pinned model under the same lock as the recording instance table."""
    import s015_object_model as node
    import s02_object_model as om
    from gpu_budget import _locked

    entry = dict(modelId=model_id, modelSha256=descriptor_sha, descriptorUrl=descriptor_url,
                 descriptorSha256=descriptor_sha, source='07_mesh', origin='reconstruction', appliedAt=_now())
    with _locked(om.LIBRARY_INDEX):
        node._bind_pinned(recording, entry, segment=seg)


def run(seg, source_seg, start, end, prompt, stride=2, label='an object', detection_text=None, library=False,
        resolution=960, profile='default', targets=None, additional=False):
    import s015_object_model as N
    import s4_pipeline as S
    if profile not in P2P_PROFILES:
        raise ValueError(f'unknown Point2Pose profile {profile!r}')
    keys = [seg] if targets is None else targets
    groups = N.target_groups(keys, anchor=seg, source=source_seg)
    if additional:
        N.require_primary(groups)
    seg = keys[0]
    s = N._segment(seg)
    source = N._segment(source_seg)
    prev = _in_force(seg)
    old = N.read(seg) or {}
    base = dict(schema=N.SCHEMA, clip=seg, recordingId=s.recording_id,
                additionalSelections=old.get('additionalSelections', []))
    if old.get('primaryInstanceId'):
        base['primaryInstanceId'] = old['primaryInstanceId']
    N._write(seg, dict(base, status='reconstructing', previousSelection=prev, selection=None, modelHash=None,
                       reconstructing=dict(sourceSegment=source_seg, startS=start, endS=end, prompt=prompt, method=METHOD,
                                           startedAt=_now())))
    key = _key(source_seg, start, end, prompt, stride, resolution, profile)
    # frames / masks / depth are shared by every profile of the same range: the work folder uses the default key
    work = _data_root.viewer_data() / 'computed' / source_seg / '015-reconstruct' / _key(source_seg, start, end, prompt, stride, resolution)[:16]
    final_dir = work if profile == 'default' else work / f'final-{profile}'
    work.mkdir(parents=True, exist_ok=True)
    prep = HERE / 's015_prep.py'
    timing = {}
    try:
        t_dec = time.perf_counter()
        from s02_seg_source import FramesSource
        FramesSource(source_seg, full_res=resolution > 960)   # decodes the exposures here (this env has PyAV)
        timing['decode'] = time.perf_counter() - t_dec
        done = lambda name: (work / name).is_file()
        if not done('prep.json'):
            _, timing['prep'] = _run([S.PY['fpose'], '-u', prep, 'prep', '--work', work, '--seg', source_seg, '--start', start,
                                      '--end', end, '--stride', stride, '--prompt', json.dumps(prompt)]
                                     + (['--full-res'] if resolution > 960 else []), work / 'prep.log')
        if not done('masks.npz'):
            _, timing['sam'] = _run([S.PY['perception'], '-u', prep, 'sam', '--work', work], work / 'sam.log')
        if not (work / 'seq' / 'done').is_file() and not done('seq.npz'):
            _, timing['depth'] = _run([S.PY['fpose'], '-u', prep, 'depth', '--work', work], work / 'depth.log')
        p2p = work / ('p2p' if profile == 'default' else f'p2p-{profile}')
        if not (p2p / 'child.json').is_file():
            child, timing['point2pose'] = _run([P2P_PY, '-I', HERE / 's015_p2p_child.py', '--input',
                                                work / 'seq' if (work / 'seq' / 'done').is_file() else work / 'seq.npz', '--out', p2p,
                                                '--override', json.dumps(P2P_PROFILES[profile])],
                                               work / 'p2p.log')
        child = json.loads((p2p / 'child.json').read_text(encoding='utf-8'))
        final, timing['finalize'] = _run([S.PY['fpose'], '-u', prep, 'finalize', '--work', work, '--p2p', p2p, '--out', final_dir],
                                         final_dir.parent / f'finalize-{profile}.log' if profile != 'default' else work / 'finalize.log')
        info = json.loads((work / 'prep.json').read_text(encoding='utf-8'))
        exo = exo_metric(work, p2p, final_dir, S, timing)
        recon = dict(sourceSegment=source_seg, startS=info['startS'], endS=info['endS'], method=METHOD, version=VERSION,
                     prompt=info['prompt'], stride=stride, resolution=info.get('size'), p2pProfile=profile, workDir=_data_root.rel(work, VIEWER.parent).as_posix(),
                     quality=dict(frames=final['frames'], trackedFraction=final['trackedFraction'], extentM=final['extentM'],
                                  consistentFrames=final.get('consistentFrames'), obbM=final.get('obbM'),
                                  hullVolumeMl=final.get('hullVolumeMl'), exo=exo,
                                  depthExtentM=final['depthExtentM'], scaleRatio=final['scaleRatio'],
                                  depthResidualMm=final['depthResidualMm'],
                                  fittedExtentM=final.get('fittedExtentM'), primitiveFit=final.get('primitiveFit')),
                     timing=dict({k: round(v, 1) for k, v in timing.items()}, p2pMsPerFrame=child.get('stepMsMedian')),
                     peakGpuGb=child.get('peakReservedGb'))
        if not final['scaleOk']:
            if final.get('scaleRatioOk', True) is False or 'supportOk' not in final:
                raise ValueError(f"scale check failed: mesh extent {final['extentM']} m vs depth points {final['depthExtentM']} m "
                                 f"(ratio {final['scaleRatio']}, tolerance ±15%)")
            raise ValueError(f"surface not confirmed: only {final['supportedVertexFraction']:.0%} of the surface is seen by "
                             f">= {final['supportNeeded']} consistent frames (needs 50%)")
        model_id, url, dsha = write_descriptor(source.recording_id, key, final_dir / 'mesh.obj', recon, label=label,
                                               detection_text=detection_text, folder=None if library else final_dir / 'model')
        recon.update(modelId=model_id, descriptorUrl=url, descriptorSha256=dsha)
        if targets is not None or additional:
            entry = dict(modelId=model_id, modelSha256=dsha, descriptorUrl=url, descriptorSha256=dsha,
                         source='07_mesh', origin='reconstruction', appliedAt=_now())
            applied = N.assign_groups(groups, entry, additional)
            return dict(N.read(seg), **applied)
        pin(s.recording_id, seg, model_id, url, dsha)
        doc = N.resolve(seg, keep_running=False, model_source='15-output', register_reconstruction=True)
        return doc
    except Exception as e:                              # failed: keep the model in force, report the reason
        return N._write(seg, dict(base, status='failed', error=f'{type(e).__name__}: {e}'[:2000], previousSelection=prev,
                                  selection=None, modelHash=None,
                                  reconstructing=dict(sourceSegment=source_seg, startS=start, endS=end, prompt=prompt,
                                                      method=METHOD, workDir=str(work), failedAt=_now())))
