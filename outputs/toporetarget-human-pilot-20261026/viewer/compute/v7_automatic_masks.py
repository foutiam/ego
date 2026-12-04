"""Automatically generate and reuse source-bound bilateral model masks for V7."""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
from contextlib import contextmanager
import errno
import os
import time

import cv2
import numpy as np

from contact_visual_v7 import atomic, write_progress
from v7_model_mask_binding import load_verified_masks
from v7_source_inputs import ROOT, V, digest, own_path, read

CACHE_NAME = 'manifest-v7-auto-masks.json'
CACHE_SCHEMA = 'v7-source-automatic-mask-cache-v1'
PRODUCERS = ('v7_model_guided_masks.py', 'v7_target_selection.py', 'v7_model_temporal.py',
             'v7_temporal_mask_repair.py', 'v7_source_inputs.py', 'v7_stereo_pointcloud.py',
             'generic_cup_estimator.py', 'generic_video_observations.py')


def mask_identity(parent):
    vendor = _data_root.data_workspace()/'outputs/retarget-cup-motion-20261018/vendor'
    return dict(sourceIndexSha256=digest(parent/'manifest-30hz.json'),
                modelProvenanceSha256=digest(vendor/'sam2-source.json'),
                producerCodeHashes={name:digest(V/'compute'/name) for name in PRODUCERS})


@contextmanager
def sam2_slot(progress):
    """Serialize SAM2 on the local GPU while the CPU solvers use the other slots."""
    lock_path = V/'local-service'/'sam2-gpu.lock'
    wait_seconds = int(os.environ.get('V7_MASK_QUEUE_WAIT_SECONDS', '600'))
    if not 1 <= wait_seconds <= 1800:
        raise ValueError('V7 mask queue timeout must be between 1 and 1800 seconds')
    deadline = time.monotonic() + wait_seconds
    with lock_path.open('a+b') as handle:
        if os.name == 'nt':
            import msvcrt
            def set_lock(acquire):
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK if acquire else msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            def set_lock(acquire):
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB if acquire else fcntl.LOCK_UN)
        waiting = False
        while True:
            try:
                set_lock(True)
                break
            except OSError as error:
                if error.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                    raise
                if time.monotonic() >= deadline:
                    raise TimeoutError('本机 SAM2 遮罩等待超时。') from error
                if not waiting:
                    write_progress(progress, 'running', 1, '等待本机 GPU 生成双目遮罩。')
                    waiting = True
                time.sleep(.5)
        try:
            yield
        finally:
            set_lock(False)


def prepare(clip, job, progress, *, existing=None):
    parent = _data_root.viewer_data()/'computed'/clip
    identity = mask_identity(parent)
    revision = read(parent/'manifest-30hz.json')['targetRevision']
    mode = 'automatic' if revision == 'default' else 'target-editor'
    versions = (parent/'versions').resolve()
    if existing is None:
        try:
            cache = read(parent/CACHE_NAME)
            path = own_path(cache['path'])
            if (cache.get('schema') == CACHE_SCHEMA and cache.get('clip') == clip
                    and cache.get('identity') == identity and _data_root.within(path, versions)
                    and digest(path) == cache['sha256']):
                write_progress(progress,'running',6,'复用当前录制的模型引导双目遮罩。')
                return path, cache
        except (OSError, ValueError, KeyError, TypeError):
            pass
        from v7_model_guided_masks import run as generate
        from v7_model_temporal import run as repair
        output = versions/(job+'-v7-mask-preparation')
        output.mkdir()
        with sam2_slot(progress):
            write_progress(progress,'running',2,'正在用杯体模型和 SAM2 生成双目遮罩。')
            try:
                guided, _ = generate(clip,output/'guided',target_mode=mode,max_wall_seconds=450.)
            finally:
                import sys
                torch = sys.modules.get('torch')
                if torch is not None and torch.cuda.is_initialized():
                    torch.cuda.empty_cache()
        write_progress(progress,'running',5,'正在校验双目及前后帧的遮罩一致性。')
        path, _ = repair(guided,output/'temporal')
    else:
        path = own_path(existing)
        if not _data_root.within(path, versions):
            raise ValueError('Prepared model masks must be in the selected clip versions')
    if mask_identity(parent) != identity:
        raise ValueError('Model-mask source or producer changed during preparation')
    return path, dict(schema=CACHE_SCHEMA,clip=clip,identity=identity,path=str(path),sha256=digest(path))


def remember(parent, cache):
    if cache is not None and mask_identity(parent) == cache['identity']:
        atomic(parent/CACHE_NAME,cache)


def bind(src, manifest_path):
    path = own_path(manifest_path)
    manifest, verified = load_verified_masks(src,path)
    selection = manifest['targetSelection']
    provenance = manifest.get('segmentationModel') or {}
    vendor = _data_root.data_workspace()/'outputs/retarget-cup-motion-20261018/vendor/sam2-source.json'
    mode = 'automatic' if src.revision == 'default' else 'target-editor'
    if (selection.get('mode') != mode or provenance.get('upstream') != read(vendor)
            or provenance.get('backend') != 'official_pinned_SAM2_video_memory'
            or provenance.get('device') != 'cuda'):
        raise ValueError('Automatic model mask has unexpected target or segmentation provenance')
    from v7_model_guided_masks import CONFIG, exposure_projection, project_initialization
    from generic_cup_estimator import CupModel

    model = None
    width = 2 * CONFIG['model_margin_px'] + 1
    kernel = np.ones((width,width),dtype=np.uint8)
    records = {row['index']:row for row in manifest['records']}
    for index, row in records.items():
        if not row.get('eligible_for_v7'):
            continue
        stereo = row['stereo']
        if (stereo.get('status') != 'supported' or stereo.get('rectified_row_overlap',0) < .45
                or stereo.get('device_delta_ms',float('inf')) > 5.
                or any((index,eye) not in verified for eye in (0,1))):
            raise ValueError('Eligible automatic mask lacks same-exposure stereo support')
        for eye in row['eyes']:
            if not eye.get('uses_future_observations'):
                continue
            mask = verified[index,eye['eye']]['mask']
            if model is None:
                model = CupModel(src.shape,src.calibration,mask.shape[1])
            try:
                row_at_exposure, stereo_eyes = src.exposure(index)
                projection_row = exposure_projection(model, row_at_exposure, stereo_eyes, selection, index)
                (x,y),silhouette,_ = project_initialization(model,projection_row,eye['eye'],mask.shape)
                region = cv2.dilate(silhouette.astype(np.uint8),kernel) > 0
                supported = (bool(mask[y,x]) and np.count_nonzero(mask & region)
                             >= CONFIG['min_model_overlap'] * np.count_nonzero(mask))
            except ValueError:
                supported = False
            if not supported:
                records[index] = dict(row,eligible_for_v7=False,stereo=dict(stereo,status='unknown',
                                      reason='temporal_mask_failed_current_model_projection'))
                break
    return records, dict(path=str(path),sha256=digest(path),schema=manifest['schema'],
                         supported_exposures=sum(bool(row.get('eligible_for_v7')) for row in records.values()),
                         temporal_recoveries=manifest['temporalRecoveryCount'],
                         verified_eye_masks=len(verified),qualification='automatic_per_exposure_consistency_checks',
                         mask_observation='algorithm_generated_not_human_annotation',
                         independent_ground_truth=False,retargeting_qualified=False)
