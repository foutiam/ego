"""Bounded CPU candidate fits over read-only, process-shared observations."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, TimeoutError as FutureTimeout
import ctypes
import multiprocessing as mp
from multiprocessing import shared_memory
import os
import threading
import time

import numpy as np

_ARRAY = '__ego_shared_numpy_array__'
_MODEL = _FEATURES = _MEMORY = _STOP = None


def available_memory():
    if os.name != 'nt':
        return os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
    class Memory(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in
            ('total', 'available', 'pageTotal', 'pageAvailable', 'virtualTotal', 'virtualAvailable', 'extended')]
    value = Memory(); value.length = ctypes.sizeof(value)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(value)):
        raise OSError('Cannot determine available memory for parallel fits')
    return value.available


def _restore(value, buffer):
    if isinstance(value, dict):
        if set(value) == {_ARRAY}:
            offset, shape, dtype, order = value[_ARRAY]
            array = np.ndarray(shape, dtype=np.dtype(dtype), buffer=buffer, offset=offset, order=order)
            array.flags.writeable = False
            return array
        return {key: _restore(item, buffer) for key, item in value.items()}
    if isinstance(value, list):
        return [_restore(item, buffer) for item in value]
    if isinstance(value, tuple):
        return tuple(_restore(item, buffer) for item in value)
    return value


def _initialize(model, description, memory_name, stop, geometry_cache):
    global _MODEL, _FEATURES, _MEMORY, _STOP
    import cv2
    cv2.setNumThreads(1)
    # The service can terminate the job for cancellation/deadline. Idle pool
    # processes must also exit; an Event alone cannot survive its parent dying.
    parent = mp.parent_process()
    if parent is not None:
        def parent_exit():
            parent.join()
            os._exit(1)
        threading.Thread(target=parent_exit, daemon=True).start()
    _MEMORY = shared_memory.SharedMemory(name=memory_name)
    _FEATURES = _restore(description, _MEMORY.buf)
    if geometry_cache:
        from sequence_contact_tracker import ExactGeometryCache
        model = ExactGeometryCache(model)
    _MODEL, _STOP = model, stop


def _solve_one(frame, seed, options):
    from visual_pose_multistart import fit_visual_frame
    def check():
        if _STOP.is_set():
            raise TimeoutError('Parallel candidate fitting cancelled by the parent')
    before = time.process_time()
    result = fit_visual_frame(_MODEL, _FEATURES[frame], [seed], max_starts=1, check=check, **options)
    return result['candidates'][0], os.getpid(), time.process_time()-before


class ParallelVisualFits:
    """Fit seeds concurrently; consume results in the original seed order.

    Frames remain sequential because the preceding refit supplies a seed.
    Large image arrays are copied once to shared memory, never per candidate.
    """
    def __init__(self, model, features, *, workers, geometry_cache=True):
        self.workers = min(max(1, int(workers)), 5, max(1, (os.cpu_count() or 1)-1))
        self.memory = self.executor = None
        self.pids, self.cpu_seconds = set(), 0.
        self.shared_bytes = 0
        self.setup_seconds = 0.
        self.reason = 'serial_requested'
        if self.workers == 1:
            return
        arrays = {}; offset = 0
        def describe(value):
            nonlocal offset
            if isinstance(value, np.ndarray):
                if value.dtype.hasobject:
                    raise ValueError('Object arrays cannot enter the parallel image buffer')
                if id(value) not in arrays:
                    offset = (offset+63)//64*64
                    order = 'F' if value.flags.f_contiguous and not value.flags.c_contiguous else 'C'
                    arrays[id(value)] = (value, (offset, value.shape, value.dtype.str, order))
                    offset += value.nbytes
                return {_ARRAY: arrays[id(value)][1]}
            if isinstance(value, dict):
                return {key: describe(item) for key, item in value.items()}
            if isinstance(value, list):
                return [describe(item) for item in value]
            if isinstance(value, tuple):
                return tuple(describe(item) for item in value)
            return value
        description = describe(features)
        if not offset or offset > min(4*1024**3, available_memory()//4):
            self.workers = 1; self.reason = 'shared_image_memory_limit'
            return
        before = time.perf_counter()
        self.memory = shared_memory.SharedMemory(create=True, size=offset)
        try:
            for value, (start, shape, dtype, order) in arrays.values():
                target = np.ndarray(shape, dtype=np.dtype(dtype), buffer=self.memory.buf, offset=start, order=order)
                target[...] = value
            del target
            context = mp.get_context('spawn')
            self.stop = context.Event()
            self.executor = ProcessPoolExecutor(max_workers=self.workers, mp_context=context,
                initializer=_initialize, initargs=(model, description, self.memory.name, self.stop, geometry_cache))
            self.shared_bytes = offset; self.reason = 'parallel_seeds_shared_images'
        except BaseException:
            self.close(cancel=True)
            raise
        self.setup_seconds = time.perf_counter()-before

    def fit(self, frame, seeds, *, check, **options):
        tasks = [self.executor.submit(_solve_one, frame, {**seed, 'name': seed.get('name', i)}, options)
                 for i, seed in enumerate(seeds)]
        candidates = []
        try:
            for task in tasks:
                while True:
                    check()
                    try:
                        candidate, pid, cpu = task.result(timeout=.05)
                        candidates.append(candidate); self.pids.add(pid); self.cpu_seconds += cpu
                        break
                    except FutureTimeout:
                        if task.done():
                            task.result()  # Propagate a worker's own timeout.
        except BaseException:
            self.stop.set()
            for task in tasks:task.cancel()
            raise
        return dict(candidates=candidates)

    def close(self, cancel=False):
        if self.executor is not None:
            if cancel:self.stop.set()
            self.executor.shutdown(wait=True, cancel_futures=True)
            self.executor = None
        if self.memory is not None:
            self.memory.close(); self.memory.unlink(); self.memory = None

    def __enter__(self):return self
    def __exit__(self, kind, value, traceback):self.close(cancel=kind is not None)

    def report(self):
        return dict(workers=self.workers, worker_pids=sorted(self.pids), worker_cpu_seconds=self.cpu_seconds,
                    shared_image_bytes=self.shared_bytes, setup_seconds=self.setup_seconds, mode=self.reason,
                    frame_order_preserved=True, seed_order_preserved=True)
