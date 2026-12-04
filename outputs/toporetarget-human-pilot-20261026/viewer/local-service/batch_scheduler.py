"""Global admission for batch work (8796): every batch's work joins one ready pool instead of waiting for the
previous batch to finish.

A work group is one segment's rows of one batch (a legacy non-pipeline batch is a single group over all its clips).
A group starts as soon as
  * every earlier group (any batch) that touches one of its segments has finished -- per-segment FIFO, so a 03
    batch submitted after a 02 batch on the same segment runs after it (cross-batch dependency by segment), while
    different segments run side by side; and
  * a CPU slot is free (EGO_CPU_SLOTS, default half the cores, at least 1); and
  * its RAM fits: a group declares ramGb (the largest registry ramGb of its rows' methods; undeclared = 0). It is
    admitted only while (sum of running groups' ramGb) + its ramGb <= the RAM budget (EGO_RAM_BUDGET_GB, default
    0.75 x physical RAM minus EGO_RAM_RESERVE_GB, default 4) and the live available RAM >= its ramGb. When none of
    the pool's groups is running the group starts anyway (waiting cannot free memory held by other programs).
GPU work inside a group still leases memory from compute/gpu_budget (the row shows waiting_for_gpu meanwhile).
Rows are planned again when their group starts (batch_jobs replans against the current upstream).

Duplicates: a row (segment, method, batch selection) is merged with the same row of another batch when that row
completed after this batch was submitted and none of this row's dependencies on the segment completed after it, so
the result is still the one this row would compute; the row is marked complete with mergedFrom.
"""
from __future__ import annotations

import itertools
from pathlib import Path
import json
import os
import threading
import time


def physical_ram_gb():
    """(total, available) physical RAM in GB, or (None, None) when unknown."""
    try:
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                        ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                        ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                        ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                        ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]
        status = MemoryStatus(); status.dwLength = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.ullTotalPhys / 2 ** 30, status.ullAvailPhys / 2 ** 30
    except (AttributeError, OSError):
        pass
    try:
        info = dict(line.split(':', 1) for line in open('/proc/meminfo'))
        kb = lambda key: float(info[key].split()[0]) / 2 ** 20
        return kb('MemTotal'), kb('MemAvailable')
    except (OSError, KeyError, ValueError):
        return None, None


def available_commit_gb():
    """Windows commit headroom (ullAvailPageFile, GB): allocations fail when it runs out even with free RAM
    (2026-11-29: 03 children hit MemoryError allocating 12 MB at ~100 GB of 125 GB committed). None elsewhere."""
    try:
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                        ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                        ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                        ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                        ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]
        status = MemoryStatus(); status.dwLength = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.ullAvailPageFile / 2 ** 30
    except (AttributeError, OSError):
        pass
    return None


COMMIT_RESERVE_GB = 4.0     # keep this much commit headroom for the services themselves


def process_tree_memory_gb(pid):
    """(working set GB, committed private GB) of a process and all its descendants (children, grandchildren such as
    02's SAM / DINO workers), or (None, None) when it cannot be read. Windows only (Toolhelp + PSAPI via ctypes)."""
    try:
        import ctypes
        from ctypes import wintypes
        k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi

        class Entry(ctypes.Structure):
            _fields_ = [('dwSize', wintypes.DWORD), ('cntUsage', wintypes.DWORD), ('th32ProcessID', wintypes.DWORD),
                        ('th32DefaultHeapID', ctypes.c_size_t), ('th32ModuleID', wintypes.DWORD),
                        ('cntThreads', wintypes.DWORD), ('th32ParentProcessID', wintypes.DWORD),
                        ('pcPriClassBase', ctypes.c_long), ('dwFlags', wintypes.DWORD), ('szExeFile', ctypes.c_char * 260)]

        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
                        ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                        ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                        ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                        ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t),
                        ('PrivateUsage', ctypes.c_size_t)]
        k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        snap = k32.CreateToolhelp32Snapshot(0x2, 0)
        if not snap or snap == wintypes.HANDLE(-1).value:
            return None, None
        parents = {}
        try:
            entry = Entry(); entry.dwSize = ctypes.sizeof(Entry)
            ok = k32.Process32First(snap, ctypes.byref(entry))
            while ok:
                parents[entry.th32ProcessID] = entry.th32ParentProcessID
                ok = k32.Process32Next(snap, ctypes.byref(entry))
        finally:
            k32.CloseHandle(snap)
        tree, grew = {int(pid)}, True
        while grew:
            grew = False
            for child, parent in parents.items():
                if parent in tree and child not in tree and child != parent:
                    tree.add(child); grew = True
        ws = private = 0
        k32.OpenProcess.restype = wintypes.HANDLE
        for p in tree:
            handle = k32.OpenProcess(0x1000 | 0x0010, False, p)     # QUERY_LIMITED_INFORMATION | VM_READ
            if not handle:
                continue
            try:
                c = Counters(); c.cb = ctypes.sizeof(Counters)
                if psapi.GetProcessMemoryInfo(handle, ctypes.byref(c), c.cb):
                    ws += c.WorkingSetSize; private += c.PrivateUsage
            finally:
                k32.CloseHandle(handle)
        return ws / 2 ** 30, private / 2 ** 30
    except (AttributeError, OSError, ValueError):
        return None, None


class TreePeak:
    """Peak working set / commit of a child process tree, sampled at most every `every` seconds (batch rows record it
    as peakRamGb / peakCommitGb so the registry ramGb can be set from measurements)."""
    def __init__(self, pid, every=2.0):
        self.pid, self.every, self.last = pid, every, 0.0
        self.ws = self.commit = 0.0

    def sample(self):
        now = time.monotonic()
        if now - self.last < self.every:
            return
        self.last = now
        ws, commit = process_tree_memory_gb(self.pid)
        if ws is not None:
            self.ws, self.commit = max(self.ws, ws), max(self.commit, commit)

    def record(self, row):
        if self.ws:
            row.update(peakRamGb=round(self.ws, 2), peakCommitGb=round(self.commit, 2))


def commit_headroom_gb():
    """Windows commit headroom minus COMMIT_RESERVE_GB (GB), or None where it cannot be read."""
    commit = available_commit_gb()
    return None if commit is None else max(0.0, commit - COMMIT_RESERVE_GB)


def admissible_ram_gb():
    """What a new group may use now: free physical RAM, capped by the commit headroom minus COMMIT_RESERVE_GB."""
    free = physical_ram_gb()[1]
    commit = available_commit_gb()
    if commit is not None:
        commit = max(0.0, commit - COMMIT_RESERVE_GB)
        free = commit if free is None else min(free, commit)
    return free


def _env_gb(name):
    try:
        value = float(os.environ.get(name) or 'nan')
    except ValueError:
        return None
    return value if value >= 0 else None


def default_ram_budget_gb():
    """EGO_RAM_BUDGET_GB, else 0.75 x physical RAM minus EGO_RAM_RESERVE_GB (default 4); None = no RAM limit."""
    budget = _env_gb('EGO_RAM_BUDGET_GB')
    if budget is not None and budget == budget:
        return budget
    total, _ = physical_ram_gb()
    if not total:
        return None
    reserve = _env_gb('EGO_RAM_RESERVE_GB')
    reserve = 4.0 if reserve is None or reserve != reserve else reserve
    return max(0.0, 0.75 * total - reserve)


def default_slots():
    try:
        value = int(os.environ.get('EGO_CPU_SLOTS') or 0)
    except ValueError:
        value = 0
    return value if value >= 1 else max(1, (os.cpu_count() or 2) // 2)


def selection_key(item):
    """Batch selection that makes two rows of the same method on a segment the same computation."""
    plan = item.get('pipeline') or {}
    return json.dumps(dict(stage=plan.get('stage'), selection=plan.get('selection'),
                           profile=item.get('requestedProfileId'), track=item.get('retargetTrackId')),
                      sort_keys=True, ensure_ascii=False, default=str)


class Scheduler:
    def __init__(self, slots=None, ram_budget_gb='default', available_gb=None, ram_path=None, commit_gb='live'):
        self.slots = slots or default_slots()
        self.ram_budget_gb = default_ram_budget_gb() if ram_budget_gb == 'default' else ram_budget_gb
        # Physical RAM headroom = free RAM; commit headroom = Windows commit headroom - reserve. A test that injects
        # available_gb without a commit source checks the RAM only.
        self.available_gb = available_gb or (lambda: physical_ram_gb()[1])
        self.available_commit_gb = (commit_headroom_gb if available_gb is None else None) if commit_gb == 'live' else commit_gb
        # RAM comes from the cross-process lease pool (compute/ram_budget.py), shared with dev scripts.
        self.ram_path = ram_path
        self.cond = threading.Condition()
        self.groups = {}
        self.seq = itertools.count()
        self.completed = {}        # (clip, method, selection) -> (time, batch id)
        self.last_done = {}        # (clip, method) -> time of the latest completion of that method on the clip

    # ------------------------------------------------------------------ admission
    def register(self, batch, clips, label='', ram_gb=0.0, limits=None, ramp_s=None, commit_gb=None):
        """Reserve the group's place in the per-segment order (call in submission order); returns the group id.
        ram_gb: the group's peak resident RAM (largest registry ramGb of its rows' methods; 0 = undeclared).
        limits: {method: maxConcurrent} of the group's methods (registry); ramp_s: its RAM lease ramp (registry rampS)."""
        with self.cond:
            gid = next(self.seq)
            self.groups[gid] = dict(id=gid, batch=batch, clips=sorted(set(clips)), label=label, state='waiting',
                                    reason='queued', waitingFor=[], since=time.time(), startedAt=None,
                                    ramGb=float(ram_gb or 0.0), commitGb=float(commit_gb or ram_gb or 0.0),
                                    reasons=[], limits=dict(limits or {}),
                                    rampS=float(ramp_s) if ramp_s else None)
            self.cond.notify_all()
            return gid

    def _blockers(self, me):
        mine = set(me['clips'])
        return [g for g in self.groups.values() if g['id'] < me['id'] and mine & set(g['clips'])]

    def acquire(self, gid, cancelled=lambda: False, poll=1.0):
        """Block until the group may start; False when cancelled while waiting (the group is then released)."""
        with self.cond:
            me = self.groups[gid]
            while True:
                if cancelled():
                    self.groups.pop(gid, None); self.cond.notify_all()
                    return False
                blockers = self._blockers(me)
                running = sum(g['state'] == 'running' for g in self.groups.values())
                if blockers:
                    me.update(reason='dependency', waitingFor=[dict(batch=g['batch'], clips=sorted(set(g['clips']) & set(me['clips'])),
                                                                     state=g['state'], label=g['label']) for g in blockers])
                elif running >= self.slots:
                    me.update(reason='cpu_slot', waitingFor=[])
                elif self._method_limited(me):
                    me.update(reason='method_limit', waitingFor=[dict(method=m, maxConcurrent=n)
                                                                 for m, n in self._method_limited(me)])
                elif not self._take_ram(me):
                    me.update(reason='ram', waitingFor=[])
                else:
                    me.update(state='running', reason=None, waitingFor=[], startedAt=time.time())
                    return True
                if me['reason'] not in me['reasons']:
                    me['reasons'].append(me['reason'])
                self.cond.wait(poll)

    def update_needs(self, gid, ram_gb=0.0, commit_gb=None, limits=None, ramp_s=None):
        """Replace a waiting group's admission needs (its re-plan: only the methods that will compute)."""
        with self.cond:
            g = self.groups.get(gid)
            if g is None or g['state'] == 'running':
                return False
            g.update(ramGb=float(ram_gb or 0.0), commitGb=float(commit_gb or ram_gb or 0.0),
                     limits=dict(limits or {}), rampS=float(ramp_s) if ramp_s else None, planned=True)
            self.cond.notify_all()
            return True

    def requeue_if_larger(self, gid, ram_gb=0.0, commit_gb=None, limits=None, ramp_s=None):
        """After admission: when the group now needs more (RAM, commit, or a method with a concurrency limit it was
        not admitted for), give its lease back and put it back to waiting with the new needs -> True (acquire again).
        Otherwise keep running -> False. It never runs over what it was admitted for."""
        commit_gb = float(commit_gb or ram_gb or 0.0)
        with self.cond:
            g = self.groups.get(gid)
            if g is None:
                return False
            grew = (float(ram_gb or 0.0) > g['ramGb'] + 1e-9 or commit_gb > g['commitGb'] + 1e-9
                    or bool(set(limits or {}) - set(g.get('limits') or {})))
            if not grew:
                return False
            if g.get('ramLease'):
                try:
                    _ram_budget().release(g.pop('ramLease'), path=self.ram_path)
                except (OSError, ValueError):
                    pass
            g.update(state='waiting', reason='replanned', startedAt=None, ramGb=float(ram_gb or 0.0), commitGb=commit_gb,
                     limits=dict(limits or {}), rampS=float(ramp_s) if ramp_s else None)
            self.cond.notify_all()
            return True

    def _method_limited(self, me):
        """[(method, maxConcurrent)] of the group's methods already running maxConcurrent times (any batch)."""
        full = []
        for method, limit in (me.get('limits') or {}).items():
            busy = sum(1 for g in self.groups.values()
                       if g['id'] != me['id'] and g['state'] == 'running' and method in (g.get('limits') or {}))
            if busy >= limit:
                full.append((method, limit))
        return full

    def waited(self, gid):
        """{'seconds', 'reasons'}: how long the group waited in the pool and why (dependency / cpu_slot / ram)."""
        with self.cond:
            g = self.groups.get(gid) or {}
            end = g.get('startedAt') or time.time()
            return dict(seconds=max(0., end - g.get('since', end)), reasons=list(g.get('reasons') or []))

    def ram_leases(self):
        """Live leases of the shared RAM pool (this scheduler's groups and any other process, e.g. a dev script)."""
        ram = _ram_budget()
        try:
            return ram.leases(self.ram_path)
        except (OSError, ValueError):
            return []

    def reserved_ram_gb(self):
        return sum(float(l['gb']) for l in self.ram_leases())

    def reserved_commit_gb(self):
        return sum(float(l.get('commitGb') or l['gb']) for l in self.ram_leases())

    def _take_ram(self, me):
        """Lease the group's ramGb from the shared pool; groups without ramGb need none."""
        need = me['ramGb']
        if need <= 0 or me.get('ramLease'):
            return True
        ram = _ram_budget()
        lid = ram.try_acquire(need, f"batch {me['batch']} · {','.join(me['clips'])[:80]}", path=self.ram_path,
                              budget=self.ram_budget_gb, headroom=self.available_gb, ramp_s=me.get('rampS'),
                              commit_gb=me.get('commitGb') or need, commit_headroom=self.available_commit_gb)
        if lid:
            me['ramLease'] = lid
        return bool(lid)

    def release(self, gid):
        with self.cond:
            group = self.groups.pop(gid, None)
            if group and group.get('ramLease'):
                try:
                    _ram_budget().release(group['ramLease'], path=self.ram_path)
                except (OSError, ValueError):
                    pass
            self.cond.notify_all()

    # ------------------------------------------------------------------ duplicates
    def done(self, clip, method, selection, batch):
        now = time.time()
        with self.cond:
            self.completed[(clip, method, selection)] = (now, batch)
            self.last_done[(clip, method)] = now

    def merge_source(self, clip, method, selection, depends_on, submitted_at, batch):
        """(batch id, time) of an equal completed row usable instead of computing this one, else None."""
        with self.cond:
            got = self.completed.get((clip, method, selection))
            if not got or got[1] == batch or got[0] < submitted_at:
                return None
            if any(self.last_done.get((clip, d), 0) > got[0] for d in depends_on or ()):
                return None
            return got

    # ------------------------------------------------------------------ display
    def snapshot(self):
        with self.cond:
            groups = sorted(self.groups.values(), key=lambda g: g['id'])
            return dict(cpuSlots=self.slots, running=sum(g['state'] == 'running' for g in groups),
                        ramBudgetGb=None if self.ram_budget_gb is None else round(self.ram_budget_gb, 2),
                        ramReservedGb=round(self.reserved_ram_gb(), 2),
                        commitReservedGb=round(self.reserved_commit_gb(), 2),
                        ramLeases=[dict(owner=l.get('owner'), gb=l.get('gb'), ramGb=l.get('ramGb', l.get('gb')),
                                        commitGb=l.get('commitGb', l.get('gb')), rampS=l.get('rampS'),
                                        pid=l.get('pid'), since=l.get('since'))
                                   for l in self.ram_leases()],
                        groups=[dict(g, waitingFor=list(g['waitingFor']), reasons=list(g['reasons'])) for g in groups])


def _ram_budget():
    import sys
    compute = str(Path(__file__).resolve().parent.parent / 'compute')
    if compute not in sys.path:
        sys.path.insert(0, compute)
    import ram_budget
    return ram_budget
