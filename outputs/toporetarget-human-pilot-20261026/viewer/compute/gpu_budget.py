"""Cross-process GPU memory budget for workflow jobs on the local GPU.

A lease is (pid, owner, stage, gb). Leases live in one JSON file guarded by an OS file lock, so batch threads and
the child processes they start (e.g. s4_pipeline stages) share one budget. A lease of a process that no longer
exists is dropped automatically, so a crashed job never blocks the GPU.

    with gpu_lease(6.9, owner='s4:seg-...', stage='segment'):
        ...heavy GPU stage...

A request larger than the budget (or gb=None) is an exclusive lease: it waits until no other lease is held and
then blocks everyone else (old behaviour of a single global lock); physically it needs EGO_GPU_EXCLUSIVE_GB (6 GB) free.

Physical check (EGO_GPU_PHYSICAL_CHECK=1, default): memory held outside the leases (04 Isaac jobs, other tools,
the desktop) is invisible to the leases, so every admission also reads the GPU:
    external  = max(0, used - actual use of the leased processes and their descendants)
    committed = max(sum of declared leases, their actual use)
    admit when committed + request <= total - external - EGO_GPU_PHYSICAL_RESERVE_GB (0.5 GB)
Actual per-process use: Windows 'GPU Process Memory' counters (WDDM reports no per-process memory to nvidia-smi),
else nvidia-smi --query-compute-apps. Without per-process numbers the leased processes are assumed to use their
declared GB (external is then a lower bound). The reading is taken outside the lease-file lock, shared between
processes for SNAPSHOT_TTL_S seconds (gpu-leases.snapshot.json). When the reading fails, the last good one (at most
EGO_GPU_PHYSICAL_STALE_S = 120 s old) is used; otherwise EGO_GPU_PHYSICAL_FAIL decides: 'closed' (default: wait)
or 'budget' (fall back to the budget-only rule). Each refusal is a warning in the waiting list.

Without the physical check the budget is EGO_GPU_BUDGET_GB (12) minus EGO_GPU_RESERVE_GB (1.5); the desktop reserve
is applied once: the physical rule replaces it (the desktop's memory is part of the measured external use).

Waiting requests are listed in gpu-leases.waiting.json (see status()) with their reason, for the queue panel.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import time

def _lease_file():
    """EGO_GPU_LEASE_FILE, else the data-root tmp layer once switched, else the old code-tree file (2026-12-02).
    The switch is a marker file (<data root>/tmp/gpu-leases.USE), created at a restart when nothing holds or waits for
    a lease, so every process of the machine moves to the new file together (two files would double-book the GPU)."""
    if os.environ.get('EGO_GPU_LEASE_FILE'):
        return Path(os.environ['EGO_GPU_LEASE_FILE'])
    old = Path(__file__).resolve().parents[1] / 'local-service' / 'gpu-leases.json'
    try:
        import sys as _s
        scripts = str(Path(__file__).resolve().parents[4] / 'scripts')
        if scripts not in _s.path:
            _s.path.insert(0, scripts)
        import data_root
        tmp = data_root.layer('tmp')
        if (tmp / 'gpu-leases.USE').is_file():
            return tmp / 'gpu-leases.json'
    except Exception:  # noqa: BLE001 -- never lose the GPU budget over a path question
        pass
    return old


LEASE_FILE = _lease_file()
# Waiting rules (2026-12-02): a request the GPU cannot take is not queued in order; every waiter retries on its own.
# Aging: once a large or exclusive request has waited AGING_S, new smaller requests are not admitted until it got the
# GPU (otherwise small leases kept starving it). An exclusive request waits at most EXCLUSIVE_MAX_WAIT_S, then fails.
AGING_S = float(os.environ.get('EGO_GPU_AGING_S', '600'))
LARGE_GB = float(os.environ.get('EGO_GPU_LARGE_GB', '6'))
EXCLUSIVE_MAX_WAIT_S = float(os.environ.get('EGO_GPU_EXCLUSIVE_MAX_WAIT_S', '3600'))
SNAPSHOT_TTL_S = 3.
NVIDIA_SMI_TIMEOUT_S = 2.
PER_PROCESS_TIMEOUT_S = 8.
PLAUSIBLE_USED = 1.05          # a reading with used > 1.05 x total (or < 0) is invalid, not a measurement


def budget_gb():
    return float(os.environ.get('EGO_GPU_BUDGET_GB', '12')) - float(os.environ.get('EGO_GPU_RESERVE_GB', '1.5'))


def physical_enabled():
    return os.environ.get('EGO_GPU_PHYSICAL_CHECK', '1') == '1'


def physical_reserve_gb():
    return float(os.environ.get('EGO_GPU_PHYSICAL_RESERVE_GB', '0.5'))


def _files(path):
    path = Path(path or LEASE_FILE)
    return path, Path(str(path)[:-5] + '.waiting.json' if str(path).endswith('.json') else str(path) + '.waiting.json'), \
        Path(str(path)[:-5] + '.snapshot.json' if str(path).endswith('.json') else str(path) + '.snapshot.json')


# ---------------------------------------------------------------------------------------------------- GPU reading
def _run(cmd, timeout):
    import subprocess
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                          creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))


def _read_gpu():
    """One fresh reading: dict(t, usedGb, totalGb, perPid {pid: gb} | None, parents {pid: ppid} | None, error)."""
    snap = dict(t=time.time(), usedGb=None, totalGb=None, perPid=None, parents=None, error=None)
    try:
        r = _run(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'],
                 NVIDIA_SMI_TIMEOUT_S)
        used, total = (float(x) / 1024. for x in r.stdout.strip().splitlines()[0].split(','))
        if not (total > 0 and 0 <= used <= total * PLAUSIBLE_USED):
            # WDDM nvidia-smi sometimes answers a wrapped value (2026-12-01: 2^44 MiB minus a few GB, i.e. ~1.7e10 GB)
            snap.update(totalGb=total if total > 0 else None, invalid=True,
                        error=f'nvidia-smi memory.used implausible ({used * 1024:.0f} MiB of {total * 1024:.0f} MiB)')
            return snap
        snap.update(usedGb=used, totalGb=total)
    except Exception as e:                                          # noqa: BLE001 (reported, handled by caller)
        snap['error'] = f'nvidia-smi: {type(e).__name__}: {e}'[:300]
        return snap
    try:
        if os.name == 'nt':
            ps = ("$ErrorActionPreference='SilentlyContinue';"
                  "$m=@{};(Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage').CounterSamples|"
                  "%{if($_.InstanceName -match 'pid_(\\d+)_'){$p=$matches[1];$m[$p]=[double]$m[$p]+$_.CookedValue}};"
                  "$t=@{};Get-CimInstance Win32_Process|%{$t[[string]$_.ProcessId]=$_.ParentProcessId};"
                  "@{mem=$m;tree=$t}|ConvertTo-Json -Compress")
            r = _run(['powershell', '-NoProfile', '-NonInteractive', '-Command', ps], PER_PROCESS_TIMEOUT_S)
            d = json.loads(r.stdout)
            snap['perPid'] = {int(k): float(v) / 2 ** 30 for k, v in (d.get('mem') or {}).items()}
            snap['parents'] = {int(k): int(v) for k, v in (d.get('tree') or {}).items()}
        else:
            r = _run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                     NVIDIA_SMI_TIMEOUT_S)
            per = {}
            for line in r.stdout.strip().splitlines():
                p, m = [x.strip() for x in line.split(',')]
                per[int(p)] = float(m) / 1024.
            r = _run(['ps', '-eo', 'pid=,ppid='], NVIDIA_SMI_TIMEOUT_S)
            snap['perPid'] = per
            snap['parents'] = {int(a): int(b) for a, b in (l.split() for l in r.stdout.strip().splitlines())}
    except Exception as e:                                          # noqa: BLE001 (lower-bound fallback)
        snap['perPid'] = snap['parents'] = None
        snap['error'] = f'per-process GPU memory: {type(e).__name__}: {e}'[:300]
    return snap


def gpu_snapshot(path=None, write=True):
    """The shared reading (at most SNAPSHOT_TTL_S old). Taken outside the lease-file lock. A failed reading falls
    back to the last good one if it is at most EGO_GPU_PHYSICAL_STALE_S old (flag 'stale')."""
    _, _, snap_file = _files(path)
    try:
        last = json.loads(snap_file.read_text(encoding='utf8'))
        last['perPid'] = {int(k): v for k, v in (last.get('perPid') or {}).items()} if last.get('perPid') is not None else None
        last['parents'] = {int(k): v for k, v in (last.get('parents') or {}).items()} if last.get('parents') is not None else None
    except (OSError, ValueError, AttributeError):
        last = None
    if last and last.get('usedGb') is not None and time.time() - last['t'] <= SNAPSHOT_TTL_S:
        return last
    snap = _read_gpu()
    if snap['usedGb'] is None:
        print(f'[gpu_budget] warning: GPU reading failed ({snap["error"]})', file=sys.stderr, flush=True)
        good = last and last.get('usedGb') is not None and not last.get('stale')
        if good and time.time() - last['t'] <= float(os.environ.get('EGO_GPU_PHYSICAL_STALE_S', '120')):
            return dict(last, stale=True, error=snap['error'])
        return snap
    if write:
        tmp = snap_file.with_suffix(f'.{os.getpid()}.tmp')
        try:
            tmp.write_text(json.dumps(snap), encoding='utf8')
            os.replace(tmp, snap_file)
        except OSError:
            pass
    return snap


def physical_gb():
    """(used, total) GB of the local GPU, or None (check disabled or reading failed)."""
    if not physical_enabled():
        return None
    s = gpu_snapshot()
    return None if s.get('usedGb') is None else (s['usedGb'], s['totalGb'])


def _descendants(roots, parents):
    children = {}
    for p, pp in parents.items():
        children.setdefault(pp, []).append(p)
    seen, stack = set(), [int(r) for r in roots]
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        stack += [c for c in children.get(p, []) if c != p]
    return seen


def as_gb(value, total_gb=None):
    """A memory amount in GB. Readings must already be GB; a value that can only be bytes (> 1e6) or MiB (> 1e3, or
    above twice the card) is converted, so one unit slip cannot block (or flood) admissions. None stays None."""
    if value is None:
        return None
    v = float(value)
    if v != v or v in (float('inf'), float('-inf')):
        return None
    if abs(v) > 1e6:
        return v / 2 ** 30                              # bytes
    if abs(v) > 1e3 or (total_gb and total_gb > 0 and abs(v) > 2 * total_gb and abs(v) / 1024. <= 2 * total_gb):
        return v / 1024.                                # MiB
    return v


def physical_state(leases, snap):
    """dict(externalGb, leasedActualGb, perProcess, error, invalid, warning) from a reading and the live leases (read
    only). Sanity guard (2026-12-01): amounts are normalised to GB (as_gb). A total used outside [0, 1.05 x total] is
    not a measurement: the result is invalid (externalGb None, invalid True) and try_acquire then admits on the
    declared leases alone instead of refusing forever. A per-process entry above the card's total (Windows counters
    report shared / virtual memory, e.g. dwm ~11.6 GB) is dropped; the leased processes' sum is at most the used."""
    if snap is None or snap.get('usedGb') is None:
        return dict(externalGb=None, leasedActualGb=None, perProcess=False, error=(snap or {}).get('error'),
                    invalid=bool((snap or {}).get('invalid')))
    total = as_gb(snap.get('totalGb'))
    used = as_gb(snap['usedGb'], total)
    if used is None or total is None or total <= 0 or not 0. <= used <= total * PLAUSIBLE_USED:
        warning = f'GPU reading implausible (used {snap.get("usedGb")!r} GB, total {snap.get("totalGb")!r} GB)'
        print(f'[gpu_budget] warning: {warning}; admitting on declared leases only', file=sys.stderr, flush=True)
        return dict(externalGb=None, leasedActualGb=None, perProcess=False, invalid=True, error=warning, warning=warning,
                    totalGb=total, usedGb=None, stale=bool(snap.get('stale')))
    used = min(used, total)
    declared = sum(l['gb'] for l in leases)
    warning = None
    if snap.get('perPid') is not None and snap.get('parents') is not None:
        mine = _descendants([l['pid'] for l in leases], snap['parents'])
        values = {p: as_gb(gb, total) for p, gb in snap['perPid'].items()}
        dropped = sorted(p for p, gb in values.items() if gb is None or not 0. <= gb <= total)
        if dropped:
            warning = f'per-process readings above the card dropped: pids {dropped[:8]}'
        actual = min(used, sum(gb for p, gb in values.items() if p in mine and p not in dropped))
        per = True
    else:
        actual, per = declared, False                  # unknown: assume the leased processes use their lease
    return dict(externalGb=max(0., used - actual), leasedActualGb=actual, perProcess=per, invalid=False,
                totalGb=total, usedGb=used, stale=bool(snap.get('stale')), error=snap.get('error'), warning=warning)


def _external_gb(path=None):
    """Read-only: GPU memory currently held outside the leases (None when it cannot be read). Writes nothing."""
    path, _, _ = _files(path)
    return physical_state([l for l in _read(path) if _alive(l['pid'])], gpu_snapshot(path, write=False))['externalGb']


# ---------------------------------------------------------------------------------------------------- lease file
def _alive(pid):
    if pid == os.getpid():
        return True
    if os.name == 'nt':
        import ctypes
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))   # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return code.value == 259                                               # STILL_ACTIVE
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


@contextmanager
def _locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_suffix('.lock')
    with open(lock, 'a+b') as handle:
        while True:
            try:
                if os.name == 'nt':
                    import msvcrt
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                time.sleep(.05)
        try:
            yield
        finally:
            if os.name == 'nt':
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_UN)


def _read(path):
    try:
        return json.loads(path.read_text(encoding='utf8'))
    except (OSError, ValueError):
        return []


def _write(path, leases):
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(leases), encoding='utf8')
    # Windows: os.replace fails while another process has the file open for reading; retry briefly.
    for k in range(50):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(.02 * (k + 1))
    os.replace(tmp, path)


def _set_waiting(path, wid, entry):
    """Under the lease lock: add / update (entry) or remove (entry=None) one waiting request."""
    _, wfile, _ = _files(path)
    rows = [w for w in _read(wfile) if w.get('id') != wid and _alive(w['pid'])]
    if entry is not None:
        rows.append(dict(entry, id=wid))
    _write(wfile, rows)


# ---------------------------------------------------------------------------------------------------- admission
def decide(gb, leases, phys):
    """(ok, reason) for one request given the live leases and physical_state(...) (None: check off)."""
    budget = budget_gb()
    exclusive = gb is None or gb > budget
    declared = sum(l['gb'] for l in leases)
    if any(l.get('exclusive') for l in leases):
        return False, 'an exclusive lease is held'
    if exclusive and leases:
        return False, f'exclusive request waits for {len(leases)} lease(s) to end'
    # an exclusive request has no declared size: physically it needs EGO_GPU_EXCLUSIVE_GB free (default 6 GB; the
    # desktop alone holds ~5 GB of this 12 GB card, so 'the whole budget free' would never be met)
    need = (float(os.environ.get('EGO_GPU_EXCLUSIVE_GB', '6')) if phys is not None else budget) if exclusive else gb
    if phys is None:
        if exclusive or declared + need <= budget + 1e-9:
            return True, None
        return False, f'budget: leased {declared:.1f} + {need:.1f} GB > {budget:.1f} GB'
    if phys.get('externalGb') is None:
        return False, f'GPU reading unavailable ({phys.get("error")}); fail-closed'
    committed = max(declared, phys['leasedActualGb'] or 0.)
    room = phys['totalGb'] - phys['externalGb'] - physical_reserve_gb()
    if committed + need <= room + 1e-9:
        return True, None
    return False, (f'GPU memory: committed {committed:.1f} + request {need:.1f} GB > free for leases {room:.1f} GB '
                   f'(total {phys["totalGb"]:.1f}, outside the leases {phys["externalGb"]:.1f}, '
                   f'reserve {physical_reserve_gb():.1f}{", per-process unknown" if not phys["perProcess"] else ""})')


def _aging_gate(path, gb, budget, waiter):
    """(ok, reason): refuse a request while an older, larger (or exclusive) request has waited longer than AGING_S."""
    _, wfile, _ = _files(path)
    now = time.time()
    mine = None if gb is None or gb > budget else float(gb)
    for w in _read(wfile):
        if w.get('id') == waiter or not _alive(w['pid']):
            continue
        big = w.get('exclusive') or (w.get('gb') or 0) >= LARGE_GB
        waited = now - float(w.get('since') or now)
        if not big or waited < AGING_S:
            continue
        theirs = None if w.get('exclusive') or w.get('gb') is None else float(w['gb'])
        if mine is None:
            continue                       # an exclusive request is never held back by another waiter
        if theirs is None or theirs > mine:
            return False, (f"aging: {w.get('owner')} ({'exclusive' if theirs is None else f'{theirs:.1f} GB'}) has waited "
                           f'{waited / 60:.0f} min; smaller requests wait until it has the GPU')
    return True, None


def try_acquire(gb, owner, stage=None, path=None, pid=None, waiter=None):
    """One admission attempt. Returns the lease id or None. gb=None or gb > budget -> exclusive. `waiter`: id of the
    waiting entry to keep (refused) or clear (admitted) in the waiting list."""
    path = Path(path or LEASE_FILE)
    pid = pid or os.getpid()
    budget = budget_gb()
    exclusive = gb is None or gb > budget
    snap = gpu_snapshot(path) if physical_enabled() else None      # outside the lock (may take seconds)
    with _locked(path):
        leases = [l for l in _read(path) if _alive(l['pid'])]
        phys = None
        if snap is not None:
            phys = physical_state(leases, snap)
            if phys['externalGb'] is None and (phys.get('invalid') or
                                               os.environ.get('EGO_GPU_PHYSICAL_FAIL', 'closed') == 'budget'):
                phys = None                    # implausible reading: declared leases only (never a permanent refusal)
        ok, reason = decide(gb, leases, phys)
        if ok:
            ok, reason = _aging_gate(path, gb, budget, waiter)
        lid = None
        if ok:
            lid = f'{pid}-{time.time_ns()}'
            leases.append(dict(id=lid, pid=pid, owner=owner, stage=stage, gb=float(budget if exclusive else gb),
                               exclusive=exclusive, since=time.time()))
        _write(path, leases)
        if waiter is not None:
            _set_waiting(path, waiter, None if ok else dict(
                pid=pid, owner=owner, stage=stage, gb=None if gb is None else float(gb), exclusive=exclusive,
                since=float(waiter.split('-')[-1]) / 1e9 if waiter.split('-')[-1].isdigit() else time.time(),
                updated=time.time(), reason=reason, physicalCheck=phys is not None,
                externalGb=None if phys is None else phys.get('externalGb'),
                perProcess=None if phys is None else phys.get('perProcess')))
        return lid


def release(lid, path=None):
    path = Path(path or LEASE_FILE)
    with _locked(path):
        _write(path, [l for l in _read(path) if l['id'] != lid and _alive(l['pid'])])


def leases(path=None):
    path = Path(path or LEASE_FILE)
    with _locked(path):
        return [l for l in _read(path) if _alive(l['pid'])]


def status(path=None):
    """Read only (writes nothing): leases, waiting requests and the physical state for the queue panel."""
    path, wfile, _ = _files(path)
    ls = [l for l in _read(path) if _alive(l['pid'])]
    waiting = [w for w in _read(wfile) if _alive(w['pid'])]
    phys = physical_state(ls, gpu_snapshot(path, write=False)) if physical_enabled() else None
    return dict(leases=ls, waiting=waiting, physicalCheck=phys is not None, budgetGb=budget_gb(),
                reserveGb=physical_reserve_gb() if phys is not None else float(os.environ.get('EGO_GPU_RESERVE_GB', '1.5')),
                externalGb=None if phys is None else phys['externalGb'], physical=phys)


@contextmanager
def gpu_lease(gb, owner, stage=None, path=None, poll_s=1., check=lambda: None, timeout_s=None):
    started = time.monotonic()
    waiter = f'{os.getpid()}-{time.time_ns()}'
    lid = None
    try:
        while lid is None:
            check()
            lid = try_acquire(gb, owner, stage, path, waiter=waiter)
            if lid is None:
                if timeout_s is not None and time.monotonic() - started > timeout_s:
                    raise TimeoutError(f'GPU budget not available for {owner} ({gb} GB) within {timeout_s} s')
                if (gb is None or gb > budget_gb()) and time.monotonic() - started > EXCLUSIVE_MAX_WAIT_S:
                    raise TimeoutError(f'exclusive GPU lease for {owner} not granted within {EXCLUSIVE_MAX_WAIT_S:.0f} s '
                                       '(EGO_GPU_EXCLUSIVE_MAX_WAIT_S); declare a size (e.g. EGO_ISAAC_GPU_GB) or retry later')
                time.sleep(poll_s)
    except BaseException:
        p = Path(path or LEASE_FILE)
        with _locked(p):
            _set_waiting(p, waiter, None)
        raise
    try:
        yield lid
    finally:
        release(lid, path)
