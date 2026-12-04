"""Local reference run for the remote reference check (2026-12-02). Development mode only: nothing is published.

  python scripts/remote_reference_local.py 02 <seg> <out dir>     02 default chain with EGO02_DEV_OUT=<out dir>
  python scripts/remote_reference_local.py 03 <seg> <out.json>    03 human_emf_tip_ik rows (pointer switch and version
                                                                  pruning are disabled; version files go to tmp)
Used by remote_compute.acceptance when the 02 / 03 code fingerprint has no local run yet.
"""
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'code'), str(ROOT / 'outputs/toporetarget-human-pilot-20261026/viewer/compute')]

node, seg, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
if node == '02':
    out.mkdir(parents=True, exist_ok=True)
    os.environ['EGO02_DEV_OUT'] = str(out)
    import workflow_02_seg as w
    rep = w.run_segment(seg, ('object_perception_base', 'scene_support_02_base', 'object_pose_measure_02',
                              'object_evidence_02', 'object_contact_s4_touch_v3'))
    (out / 'run.json').write_text(json.dumps(rep, indent=1, default=str), encoding='utf-8')
    bad = {m: v.get('status') for m, v in rep['methods'].items() if v.get('status') not in ('complete', 'current', 'rebound')}
    sys.exit(1 if bad else 0)
elif node == '03':
    import numpy as np
    import workflow_freshness as wf
    import hand03_clean_v2 as hc
    import workflow_recorded_perception as wrp
    import workflow_03_seg as w3
    from workflow_segments import Segments
    import data_root
    seg_dir = data_root.viewer_data() / 'computed' / seg
    before = {p.name for p in (seg_dir / 'versions').iterdir()} if (seg_dir / 'versions').is_dir() else set()
    wf.replace_pointer = lambda *a, **k: None          # never switch the live pointer
    hc.prune_run = lambda *a, **k: []                  # never prune live version folders
    segments = Segments()
    segment = segments.resolve(seg)
    interval = wrp.prepared_interval(segment)
    calibration = wrp.calibration_input(segment, wrp.local_input_dir(segment, segments.registry))
    rows, extra = w3.run(segment, interval, 'human_emf_tip_ik', calibration, lambda: None)
    # version folders this dev run wrote into the live tree go to the data root tmp layer (not results)
    spill = data_root.layer('tmp') / 'remote-reference-03'
    for p in (seg_dir / 'versions').iterdir():
        if p.name not in before:
            spill.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), str(spill / p.name))

    def plain(o):
        if isinstance(o, dict):
            return {k: plain(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [plain(v) for v in o]
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
        return str(o) if isinstance(o, Path) else o
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(rows=plain(rows)), sort_keys=True), encoding='utf-8')
else:
    sys.exit(f'unknown node {node}')
