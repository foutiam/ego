"""Cross-process RAM leases (system memory), the same mechanism as gpu_budget: one JSON lease file under a file
lock; a lease whose process has died is dropped on the next read. The 8796 batch scheduler takes its RAM from this
pool, so a dev script holding a lease makes batch rows wait (「等待内存」) and vice versa.

    from ram_budget import ram_lease
    with ram_lease(8.0, owner='02-dev:normal-7 sam frame cache'):
        ...                                   # waits until 8 GB fit, released on exit (or when the process dies)

Admission, two accounts (2026-11-30: 02 base measured 5.6 GB resident but 15.5 GB committed; Windows fails
allocations when the commit runs out, not the RAM):
  * physical RAM: the sum of live leases' ramGb + the request within the budget (EGO_RAM_BUDGET_GB, else 0.75 x
    physical RAM - EGO_RAM_RESERVE_GB [4]), and the request within the free physical RAM;
  * commit: the request's commitGb within the Windows commit headroom minus 4 GB.
Leases granted less than their rampS (default RAMP_S) ago count against both headrooms (not yet visible in them).
A lease records gb (= ramGb, kept for older readers), ramGb and commitGb (default = ramGb). An empty pool always
admits one request, so an oversized request never deadlocks.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import time

from gpu_budget import _alive, _locked, _read, _write

DEFAULT_LEASE_FILE = Path(__file__).resolve().parents[1] / 'local-service' / 'ram-leases.json'


def lease_file(path=None):
    return Path(path or os.environ.get('EGO_RAM_LEASE_FILE') or DEFAULT_LEASE_FILE)


def _scheduler():
    """The memory probes live with the 8796 scheduler (local-service/batch_scheduler.py)."""
    import sys
    here = str(Path(__file__).resolve().parents[1] / 'local-service')
    if here not in sys.path:
        sys.path.append(here)
    import batch_scheduler
    return batch_scheduler


def budget_gb():
    return _scheduler().default_ram_budget_gb()


def headroom_gb():
    """Free physical RAM (GB) now."""
    return _scheduler().physical_ram_gb()[1]


def commit_headroom_gb():
    """Windows commit headroom minus the service reserve (GB), or None where there is no commit limit."""
    return _scheduler().commit_headroom_gb()


def lease_commit_gb(lease):
    return float(lease.get('commitGb') or lease.get('gb') or 0.0)


RAMP_S = float(os.environ.get('EGO_RAM_RAMP_S') or 30.0)


def decide(gb, leases, budget=None, headroom=None, now=None, commit_gb=None, commit_headroom=None):
    """(ok, reason) for a request of gb GB given the live leases.

    The live headroom only shows memory a process already committed; a lease granted within RAMP_S seconds has
    usually not been committed yet (the child is still starting), so those leases are subtracted from it. Without
    this, 12 rows admitted in the same second all saw the same free memory (2026-11-29, batch 159d9f60)."""
    if not leases:
        return True, None                                  # empty pool: never deadlock on an oversized request
    held = sum(float(l['gb']) for l in leases)
    if budget is not None and held + gb > budget:
        return False, f'内存预算已占 {held:.1f} / {budget:.1f} GB'
    if headroom is not None:
        now = time.time() if now is None else now
        # A lease may carry its own ramp (rampS: the method's measured load time, e.g. 02 perception base).
        pending = sum(float(l['gb']) for l in leases
                      if now - float(l.get('since') or 0) < float(l.get('rampS') or RAMP_S))
        if headroom - pending < gb:
            return False, f'可用内存 {headroom:.1f} GB（其中 {pending:.1f} GB 已分给刚启动的任务）不足 {gb:.1f} GB'
    if commit_headroom is not None:
        now = time.time() if now is None else now
        need = float(commit_gb if commit_gb is not None else gb)
        pending = sum(lease_commit_gb(l) for l in leases
                      if now - float(l.get('since') or 0) < float(l.get('rampS') or RAMP_S))
        if commit_headroom - pending < need:
            return False, (f'可提交内存 {commit_headroom:.1f} GB（其中 {pending:.1f} GB 已分给刚启动的任务）'
                           f'不足 {need:.1f} GB')
    return True, None


_LIVE = object()


def try_acquire(gb, owner, *, path=None, pid=None, budget=None, headroom=None, ramp_s=None, commit_gb=None,
                commit_headroom=_LIVE):
    """One attempt: the lease id, or None (with nothing written). gb: resident RAM (ramGb); commit_gb: committed
    memory (default gb). budget / headroom / commit_headroom: callables or numbers (tests). Without headroom the live
    free RAM and commit headroom are used; with a given headroom and no commit_headroom the commit is not checked.
    ramp_s: seconds this lease counts as still loading (default RAMP_S)."""
    path = lease_file(path)
    if commit_headroom is _LIVE:
        commit_headroom = commit_headroom_gb if headroom is None else None
    budget = budget() if callable(budget) else budget_gb() if budget is None else budget
    headroom = headroom() if callable(headroom) else headroom_gb() if headroom is None else headroom
    commit_headroom = commit_headroom() if callable(commit_headroom) else commit_headroom
    commit = float(commit_gb) if commit_gb else float(gb)
    with _locked(path):
        live = [l for l in _read(path) if _alive(l['pid'])]
        ok, _ = decide(float(gb), live, budget, headroom, commit_gb=commit, commit_headroom=commit_headroom)
        lid = None
        if ok:
            lid = f'{pid or os.getpid()}-{time.time_ns()}'
            live.append(dict(id=lid, pid=pid or os.getpid(), owner=owner, gb=float(gb), ramGb=float(gb),
                             commitGb=commit, since=time.time(), **({'rampS': float(ramp_s)} if ramp_s else {})))
        _write(path, live)
        return lid


def acquire_ram(gb, owner, wait=True, timeout=None, *, path=None, poll_s=1.0, check=lambda: None, commit_gb=None,
                **limits):
    """The lease id; waits (poll_s) while it does not fit. timeout -> TimeoutError; wait=False -> None when it
    does not fit now. commit_gb: committed memory of the holder (default gb)."""
    started = time.monotonic()
    while True:
        check()
        lid = try_acquire(gb, owner, path=path, commit_gb=commit_gb, **limits)
        if lid or not wait:
            return lid
        if timeout is not None and time.monotonic() - started > timeout:
            raise TimeoutError(f'RAM budget not available for {owner} ({gb} GB) within {timeout} s')
        time.sleep(poll_s)


def release(lid, *, path=None):
    path = lease_file(path)
    with _locked(path):
        _write(path, [l for l in _read(path) if l['id'] != lid and _alive(l['pid'])])


def leases(path=None):
    path = lease_file(path)
    with _locked(path):
        return [l for l in _read(path) if _alive(l['pid'])]


@contextmanager
def ram_lease(gb, owner, *, path=None, timeout=None, commit_gb=None, **limits):
    lid = acquire_ram(gb, owner, wait=True, timeout=timeout, path=path, commit_gb=commit_gb, **limits)
    try:
        yield lid
    finally:
        release(lid, path=path)
