"""Bounded source geometry repair; separate from all closed learning packages."""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = _data_root.data_workspace() / 'outputs/whitecup-contact-alignment-20261022'
CONFIG = ROOT / 'configs/depth-vla-whitecup-contact-alignment-20261022.json'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf8')


def initialize():
    if CONFIG.exists():
        return read(CONFIG)
    now = datetime.now(timezone.utc)
    config = dict(batch_id=OUT.name, status='AUTHORIZED_RUNNING',
        t0_utc=now.isoformat(), close_utc=(now+timedelta(minutes=105)).isoformat(),
        authorization="<LOCAL_WORKSTATION_APPROVAL>",
        budget=dict(CPU_registration_solves=1200, image_tracking_frames=3000,
                    optional_segmentation_frames=0, physical_episodes=0,
                    optimizer_updates=0, VLA_forwards=0, disk_new_bytes=2*1024**3),
        validation=dict(point_rms_px=8, point_median_px=5,
            preserve_raw_sdk=True, independent_point_identity_required=True,
            holdout_not_selected_on_result=True,
            contact_geometry_is_not_measured_force=True,
            physical_clock_offset_unknown=True))
    write(CONFIG, config)
    for name in ['current.json']:
        write(OUT/'state'/('previous-'+name), read(ROOT/'docs/results/stage-handoffs'/name))
    return config


def charge(kind, count=1):
    config=read(CONFIG)
    if config['status']!='AUTHORIZED_RUNNING' or datetime.now(timezone.utc)>datetime.fromisoformat(config['close_utc']):
        raise RuntimeError('Source alignment package closed')
    path=OUT/'state/ledger.jsonl'
    rows=[json.loads(s) for s in path.read_text(encoding='utf8').splitlines()] if path.exists() else []
    if sum(r.get(kind,0) for r in rows)+count>config['budget'][kind]:
        raise RuntimeError('Source alignment cap: '+kind)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf8') as stream:
        stream.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),**{kind:count}))+'\n')


if __name__=='__main__':
    print(json.dumps(initialize(),indent=2))
