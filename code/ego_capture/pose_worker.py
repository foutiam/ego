"""Isolate numerical pose refinement from Python serial/HTTP thread contention."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

from .exo_stereo_world import stereo_pose


def ready():
    return True


class PoseWorker:
    def __init__(self):
        self.pool = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context('spawn'))
        self.pending = self.pool.submit(ready)

    def solve(self, *args, **kwargs):
        if self.pending is not None:
            if not self.pending.done():
                raise ValueError('位姿工作进程尚忙，等待下一帧')
            finished, self.pending = self.pending, None
            finished.result()
        self.pending = self.pool.submit(stereo_pose, *args, **kwargs)
        try:
            result = self.pending.result(timeout=.2)
        except TimeoutError as exc:
            # Keep a single in-flight job. Next call cannot enqueue a backlog,
            # and a late result is never attached to a newer camera frame.
            raise ValueError('双目位姿求解超时，已丢弃该帧') from exc
        finally:
            if self.pending.done():
                self.pending = None
        return result

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)
