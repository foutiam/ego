"""Batch: run the 02 segment runner over registered white_cup_2 segments, in priority order.

Order: normal-2, normal-4, normal-8, normal-7, the other normal-*, then (with --all) miss-*, adjust-*, abort-*.
A segment whose 01 delivery manifest is missing is reported as needs_input and skipped. Per segment the
runner writes viewer/computed/<seg>/report-02.json; this script appends a combined JSON line per segment
to --report (default docs/results/perception-upgrade-20261127/seg-run-<recording>.jsonl).

  python scripts/run_02_segments.py --recording RECORDING_ID [--all] [--only normal-2 normal-4]
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import argparse
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'code')]
PRIORITY = ['normal-2', 'normal-4', 'normal-8', 'normal-7']


def ordered(names, include_all):
    def key(name):
        family, _, num = name.rpartition('-')
        return (PRIORITY.index(name) if name in PRIORITY else len(PRIORITY),
                ['normal', 'miss', 'adjust', 'abort'].index(family) if family in ('normal', 'miss', 'adjust', 'abort') else 9,
                int(num) if num.isdigit() else 0)
    keep = [n for n in names if n.startswith('normal-') or include_all]
    return sorted(keep, key=key)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recording', required=True)
    p.add_argument('--all', action='store_true', help='also miss-*, adjust-*, abort-*')
    p.add_argument('--only', nargs='*')
    p.add_argument('--report', type=Path)
    a = p.parse_args()
    from workflow_segments import Segments
    import workflow_02_seg as w
    segments = {s.segment_id: s for s in Segments().items() if s.recording_id == a.recording and s.key.startswith('seg-')}
    names = a.only or ordered(list(segments), a.all)
    report = a.report or ROOT / f'docs/results/perception-upgrade-20261127/seg-run-{a.recording}.jsonl'
    report.parent.mkdir(parents=True, exist_ok=True)
    for name in names:
        seg = segments.get(name)
        if seg is None:
            row = dict(name=name, status='not_registered')
        elif not (_data_root.viewer_data() / 'computed' / seg.key / 'manifest-01-delivery.json').is_file():
            row = dict(name=name, segment=seg.key, status='needs_input', reason='01 delivery manifest not written yet')
        else:
            t0 = time.time()
            methods = w.run_segment(seg.key)
            row = dict(name=name, segment=seg.key, methods=methods, seconds=round(time.time() - t0, 1),
                       metrics=w.segment_metrics(seg.key))
        with report.open('a', encoding='utf8') as f:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
