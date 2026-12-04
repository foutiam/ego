"""Shared evidence and bounded resources for the continuous five-hand comparison."""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from depth_vla.resident_queue import Ledger,atomic_write_json

BATCH='continuous-five-hand-20261019'
OUT=ROOT/'outputs'/BATCH
CONFIG=ROOT/'configs'/('depth-vla-'+BATCH+'.json')
SID='20261017-193812-669910'
BASE=_data_root.data_workspace()/'outputs/retarget-timeline-20261017'
_ledger_cache = None


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def write(path,value):atomic_write_json(Path(path),value)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def authority():
    c=read(CONFIG)
    if c['status']!='AUTHORIZED_RUNNING':raise RuntimeError('No active five-hand allocation')
    now=datetime.now(timezone.utc)
    if not datetime.fromisoformat(c['t0_utc'])<=now<datetime.fromisoformat(c['close_utc']):
        raise TimeoutError('Five-hand computation window closed')
    for name,h in c['source_bindings'].items():
        if sha(_data_root.join(ROOT, name))!=h:raise ValueError('Frozen source changed: '+name)
    return c


def charge(job,**counts):
    global _ledger_cache
    c=read(CONFIG)
    if c['status']!='AUTHORIZED_RUNNING' or datetime.now(timezone.utc)>=datetime.fromisoformat(c['close_utc']):
        raise TimeoutError('Allocation is inactive or expired')
    ledger=Ledger(OUT/'state/ledger.jsonl')
    signature=(ledger.path.stat().st_size,ledger.path.stat().st_mtime_ns) if ledger.path.exists() else None
    if _ledger_cache is None or _ledger_cache[0]!=signature:
        if ledger.unreadable_rows():raise ValueError('Unreadable accounting row')
        totals=ledger.totals()
    else:totals=dict(_ledger_cache[1])
    for k,v in counts.items():
        if v<0 or totals.get(k,0)+v>c['budget'][k]:raise RuntimeError('Resource cap: '+k)
    ledger.append(dict(kind='charge',job_id=job,**counts))
    for k,v in counts.items():totals[k]=totals.get(k,0)+v
    _ledger_cache=((ledger.path.stat().st_size,ledger.path.stat().st_mtime_ns),totals)


def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-40,40)))


def gru(x,h,w,prefix):
    a=x@w[prefix+'weight_ih'].T+w[prefix+'bias_ih']
    b=h@w[prefix+'weight_hh'].T+w[prefix+'bias_hh']
    ar,az,an=np.split(a,3);br,bz,bn=np.split(b,3)
    reset=sigmoid(ar+br);z=sigmoid(az+bz)
    new=np.tanh(an+reset*bn)
    return new+z*(h-new)


class NumpyPolicy:
    def __init__(self,path,context):
        with np.load(path,allow_pickle=False) as bank:self.w={k:bank[k] for k in bank.files}
        self.hidden=np.zeros(96,np.float32)
        h=np.zeros(32,np.float32)
        for row in context:
            h=gru(row,h,self.w,'demo.')
        self.context=h

    def step(self,observation):
        x=np.r_[observation,self.context].astype(np.float32)
        self.hidden=gru(x,self.hidden,self.w,'memory.')
        raw=self.hidden@self.w['actor.weight'].T+self.w['actor.bias']
        return np.tanh(raw)
