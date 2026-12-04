"""GPU peak sampling of the 02 GPU children (2026-12-01, for sizing the registry GPU leases).

install(stage) registers an exit hook in a GPU child process (s4_segment detect/segment, s02_depth_cache depth,
s4_track track). At exit the hook appends a JSON line to logs/gpu-lease-peaks.jsonl in the data workspace:
  ts, owner '02', stage, segment, leasedGb (from S4_GPU_FRACTION x card size, when set), durationS,
  maxReservedGb / maxAllocatedGb (torch), processGpuMiB (nvidia-smi per-process reading incl. the CUDA context,
  when the driver reports it), pid.
Never changes any output: everything is wrapped and any error skips silently.
"""
import atexit
import json
import os
import re
import sys
import time
from pathlib import Path

def _peaks_file():
    if os.environ.get('EGO02_GPU_PEAKS_FILE'):
        return Path(os.environ['EGO02_GPU_PEAKS_FILE'])
    root = Path(__file__).resolve().parents[4] / 'scripts'
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import data_root
    return data_root.layer('logs') / 'gpu-lease-peaks.jsonl'


PEAKS = None          # resolved at write time (_peaks_file)
CARD_GB = 12.0


def _segment():
    m = re.search(r'seg-[0-9a-f]{8,}', ' '.join(sys.argv))
    return m.group(0) if m else None


def _process_mib(pid):
    """nvidia-smi per-process used memory (MiB) or None (WDDM often reports N/A)."""
    import subprocess
    r = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                       capture_output=True, text=True, timeout=5)
    for line in r.stdout.splitlines():
        parts = [x.strip() for x in line.split(',')]
        if len(parts) == 2 and parts[0] == str(pid):
            try:
                v = float(parts[1])                  # MiB (nvidia-smi used_memory, nounits)
            except ValueError:
                return None                          # '[N/A]' under WDDM
            # same sanity as gpu_budget.physical_state: NaN / inf / negative / above the card -> unread
            return v if v == v and 0 <= v <= CARD_GB * 1024 else None
    return None


def sample(stage, started, segment=None):
    """Build the record (raises on any error; record() swallows)."""
    import torch
    frac = os.environ.get('S4_GPU_FRACTION') or os.environ.get('S1_GPU_FRACTION')
    row = dict(ts=time.strftime('%Y-%m-%dT%H:%M:%S%z'), owner='02', stage=stage, segment=segment or _segment(),
               leasedGb=round(float(frac) * CARD_GB, 2) if frac else None, durationS=round(time.time() - started, 1),
               maxReservedGb=None, maxAllocatedGb=None, processGpuMiB=None, pid=os.getpid())
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        row['maxReservedGb'] = round(torch.cuda.max_memory_reserved() / 2 ** 30, 3)
        row['maxAllocatedGb'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
    try:
        row['processGpuMiB'] = _process_mib(os.getpid())
    except Exception:
        pass
    return row


def record(stage, started, segment=None, path=None):
    """Append one line; never raises."""
    try:
        row = sample(stage, started, segment)
        p = Path(path) if path else (Path(PEAKS) if PEAKS else _peaks_file())
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, 'a', encoding='utf8') as f:
            f.write(json.dumps(row) + '\n')
    except Exception:
        pass


def install(stage, segment=None):
    """Register the exit-time sample for this process; never raises."""
    try:
        started = time.time()
        atexit.register(record, stage, started, segment)
    except Exception:
        pass
