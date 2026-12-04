"""Fit the independent V7 exposure candidates in bounded CPU processes."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
import threading
import time

import cv2

from generic_cup_estimator import CupModel
from parallel_visual_fits import available_memory
from v7_source_inputs import NoOldObjectRead
from v7_visual_candidates import generate

_MODEL = _GUARD = _CUP_SUPPORT = None


def worker_count(requested, exposures):
    if requested <= 1:
        return 1
    memory_slots = available_memory() // (768 * 1024 ** 2)
    return max(1,min(requested,exposures,(os.cpu_count() or 1)-1,memory_slots))


def _initialize(shape, calibration, width, output, cup_support):
    global _MODEL, _GUARD, _CUP_SUPPORT
    _CUP_SUPPORT = cup_support
    cv2.setNumThreads(1)
    parent = mp.parent_process()
    if parent is not None:
        def parent_exit():
            parent.join()
            os._exit(1)
        threading.Thread(target=parent_exit,daemon=True).start()
    _MODEL = CupModel(shape,calibration,width)
    _GUARD = NoOldObjectRead(output)


def generate_for_exposure(model, row, eyes, cup_support=None):
    if cup_support:
        from v7_cup_evidence import fit
        candidates, evidence = fit(model, row, eyes, cup_support)
        if evidence:
            return candidates, dict(method=evidence['method'], status='proposals' if candidates else 'unknown',
                reason=None if candidates else 'no_stereo_pose_fits_separated_body_and_rims',
                cup_support_evidence=evidence)
    return generate(model, row, eyes)


def _fit(row, eyes, allow_cup):
    _GUARD.reads.clear()
    started = time.process_time()
    with _GUARD:
        candidates, audit = generate_for_exposure(_MODEL, row, eyes, _CUP_SUPPORT if allow_cup else None)
    return candidates,audit,os.getpid(),time.process_time()-started,_GUARD.reads


def fit_pool(workers, shape, calibration, width, output, cup_support=None):
    return ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),
                               initializer=_initialize,initargs=(shape,calibration,width,output,cup_support))


def map_exposures(records, pool, workers):
    """Bound queued tasks and yield them in the input exposure order."""
    from collections import deque
    pending = deque()
    for record in records:
        _,row,eyes,model_record,_,hit = record
        allow_cup = not (model_record or {}).get('boundary_mask_requires_stereo')
        pending.append((record,pool.submit(_fit,row,eyes,allow_cup) if not hit else None))
        if len(pending) >= 2*workers:
            yield pending.popleft()
    yield from pending
