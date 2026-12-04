"""02 base resource sampling (2026-12-01, diagnostics only): a background thread samples every period_s, during the GPU
stages of the 02 base, the GPU (nvidia-smi: utilisation, memory used / total, compute processes split into ours vs
other) and the host CPU %. Samples go to <work>/resources.log (JSON lines); summary() gives mean / max per stage for the
base pointer's timing block. Nothing here touches any result; every probe fails soft (missing nvidia-smi, no
per-process memory on Windows WDDM, non-Windows CPU counters -> None).

  with ResourceMonitor(log_path) as mon:
      mon.stage('detect'); ...; mon.stage('depth'); ...
  mon.summary() -> {stage: {samples, gpuUtilPct{mean,max}, gpuMemUsedMiB{mean,max}, gpuMemTotalMiB, cpuPct{mean,max},
                    oursMiB{max}, otherMiB{max}, topExternal[...]}}
"""
import json
import os
import subprocess
import threading
import time
from pathlib import Path

CONFIG = dict(period_s=2., timeout_s=5., ours_markers=('runtime\\envs\\', 'runtime/envs/'), top_n=3)


def _smi(args, timeout):
    try:
        out = subprocess.run(['nvidia-smi', *args], capture_output=True, text=True, timeout=timeout,
                             creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def gpu_sample(timeout=None):
    """{utilPct, memUsedMiB, memTotalMiB, apps: [{pid, name, memMiB}]} of GPU 0, or None without nvidia-smi."""
    timeout = timeout or CONFIG['timeout_s']
    g = _smi(['--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'], timeout)
    if not g or not g.strip():
        return None
    u, used, total = ([s.strip() for s in g.strip().splitlines()[0].split(',')] + [None] * 3)[:3]
    apps = []
    a = _smi(['--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader,nounits'], timeout) or ''
    for line in a.strip().splitlines():
        parts = [s.strip() for s in line.split(',')]
        if len(parts) >= 3:
            apps.append(dict(pid=int(parts[0]) if parts[0].isdigit() else None, name=parts[1], memMiB=_num(parts[2])))
    return dict(utilPct=_num(u), memUsedMiB=_num(used), memTotalMiB=_num(total), apps=apps)


class _CpuWin:
    """Host CPU % from GetSystemTimes deltas (Windows); None elsewhere."""
    def __init__(self):
        self.prev = self._times()

    @staticmethod
    def _times():
        if os.name != 'nt':
            return None
        try:
            import ctypes
            from ctypes import wintypes
            idle, kern, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
            if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user)):
                return None
            f = lambda t: (t.dwHighDateTime << 32) | t.dwLowDateTime
            return f(idle), f(kern), f(user)
        except (OSError, AttributeError, ValueError):
            return None

    def pct(self):
        now = self._times()
        prev, self.prev = self.prev, now
        if not now or not prev:
            return None
        di, dk, du = (now[i] - prev[i] for i in range(3))
        busy = dk + du - di                  # kernel time includes idle time
        return round(100. * busy / (dk + du), 1) if dk + du > 0 else None


def _is_ours(name):
    n = str(name or '')
    return any(m in n for m in CONFIG['ours_markers'])


class ResourceMonitor:
    def __init__(self, log_path=None, period_s=None):
        self.log_path = Path(log_path) if log_path else None
        self.period = period_s or CONFIG['period_s']
        self.samples, self._stage, self._stop = [], None, threading.Event()
        self._thread, self._cpu, self.t0 = None, _CpuWin(), time.perf_counter()

    def stage(self, name):
        self._stage = name

    def _sample(self):
        g = gpu_sample()
        row = dict(t=round(time.perf_counter() - self.t0, 2), stage=self._stage, cpuPct=self._cpu.pct())
        if g is not None:
            ours = [a for a in g['apps'] if _is_ours(a['name'])]
            other = [a for a in g['apps'] if not _is_ours(a['name'])]
            msum = lambda xs: (sum(a['memMiB'] for a in xs if a['memMiB'] is not None)
                               if any(a['memMiB'] is not None for a in xs) else None)
            row.update(gpuUtilPct=g['utilPct'], gpuMemUsedMiB=g['memUsedMiB'], gpuMemTotalMiB=g['memTotalMiB'],
                       oursMiB=msum(ours), otherMiB=msum(other),
                       externalProcesses=len(other),   # Windows WDDM reports no per-process memory: top list may be empty
                       topExternal=[dict(name=Path(str(a['name'])).name, memMiB=a['memMiB'])
                                    for a in sorted((a for a in other if a['memMiB'] is not None), key=lambda a: -a['memMiB'])[:CONFIG['top_n']]])
        return row

    def _run(self):
        while not self._stop.is_set():
            try:
                row = self._sample()
            except Exception as error:                       # diagnostics only: never break the base
                row = dict(t=round(time.perf_counter() - self.t0, 2), stage=self._stage, error=str(error)[:200])
            self.samples.append(row)
            if self.log_path is not None:
                try:
                    with self.log_path.open('a', encoding='utf8') as f:
                        f.write(json.dumps(row) + '\n')
                except OSError:
                    pass
            self._stop.wait(self.period)

    def __enter__(self):
        self._thread = threading.Thread(target=self._run, name='s02-resmon', daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=CONFIG['timeout_s'] * 2 + self.period)
        return False

    def summary(self):
        out = {}
        for s in self.samples:
            if s.get('stage') is None:
                continue
            out.setdefault(s['stage'], []).append(s)

        def st(rows, key):
            v = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
            return dict(mean=round(sum(v) / len(v), 1), max=round(max(v), 1)) if v else None

        res = {}
        for stage, rows in out.items():
            top = {}
            for r in rows:
                for a in r.get('topExternal') or []:
                    top[a['name']] = max(top.get(a['name']) or 0, a['memMiB'] or 0) if a['memMiB'] is not None else top.get(a['name'])
            res[stage] = dict(samples=len(rows), gpuUtilPct=st(rows, 'gpuUtilPct'), gpuMemUsedMiB=st(rows, 'gpuMemUsedMiB'),
                              gpuMemTotalMiB=next((r['gpuMemTotalMiB'] for r in rows if r.get('gpuMemTotalMiB')), None),
                              cpuPct=st(rows, 'cpuPct'), oursMiB=st(rows, 'oursMiB'), otherMiB=st(rows, 'otherMiB'),
                              topExternal=sorted(top.items(), key=lambda kv: -(kv[1] or 0))[:CONFIG['top_n']])
        return res
