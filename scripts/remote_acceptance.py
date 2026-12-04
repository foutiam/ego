"""Reference-segment acceptance for remote results (2026-12-02; thresholds agreed with 02 / 03).

Before a remote batch is accepted -- and again whenever the remote envs or the release change -- the reference segment
selected in the local SSH profile is computed remotely (development mode, nothing published) and compared with a local reference run
of the same code. Any check outside its limit means: do not publish that remote batch, rerun it locally.

  python scripts/remote_acceptance.py <local reference dev root> <remote dev root> [--node 02|03] [--json out]

02 (configs/remote-release.json nodes.02.acceptance):
  v3 object centre max diff <= 1 mm; axis max diff <= 1 deg
  hold intervals and their states identical (pointer holdIntervals / holdPhases, per-frame holdPhase)
  frames whose confidence grade changes <= 2 % of the frames
  evidence mirror flips only on frames where one of the two runs has a non-empty ambiguity
  pose-measure valid frame count differs by <= 1 %
03: every numeric value of the result rows within 1e-5 (absolute).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

SEG = 'seg-d1a7652d6cee6adbdfdbec82f15f08cd'
LIMITS_02 = dict(centerMaxMm=1.0, axisMaxDeg=1.0, gradeChangeMaxFraction=0.02, measureCountMaxFraction=0.01)
LIMIT_03 = 1e-5


def _segdir(root, seg):
    # a dev root holding <seg>/..., or (2026-12-04) the segment folder itself (a staged remote run)
    root = Path(root)
    return root / seg if (root / seg).is_dir() else root


def _ptr(root, name, seg=SEG):
    return json.loads((_segdir(root, seg) / name).read_text(encoding='utf-8'))


def _file(root, name, key, seg=SEG):
    u = _ptr(root, name, seg)[key].replace('\\', '/')
    return _segdir(root, seg) / u.split(seg + '/', 1)[1]


def check_02(a, b, seg=SEG):
    res = {}
    va = json.loads(_file(a, 'manifest-s4-touch-v3-30hz.json', 'objectSidecarUrl', seg).read_text(encoding='utf-8'))['frames']
    vb = json.loads(_file(b, 'manifest-s4-touch-v3-30hz.json', 'objectSidecarUrl', seg).read_text(encoding='utf-8'))['frames']
    centers, axes, grades = [], [], 0
    for x, y in zip(va, vb):
        if x.get('center_reference_m') and y.get('center_reference_m'):
            centers.append(float(np.linalg.norm(np.subtract(x['center_reference_m'], y['center_reference_m']))) * 1000)
        if x.get('axis_reference') and y.get('axis_reference'):
            c = np.dot(x['axis_reference'], y['axis_reference']) / np.linalg.norm(x['axis_reference']) / np.linalg.norm(y['axis_reference'])
            axes.append(math.degrees(math.acos(max(-1., min(1., c)))))
        if (x.get('confidence') or {}).get('grade') != (y.get('confidence') or {}).get('grade'):
            grades += 1
    res['frames'] = (len(va), len(vb))
    res['centerMaxMm'] = max(centers) if centers else None
    res['axisMaxDeg'] = max(axes) if axes else None
    res['gradeChangeFraction'] = grades / max(1, len(va))
    pa, pb = _ptr(a, 'manifest-s4-touch-v3-30hz.json', seg), _ptr(b, 'manifest-s4-touch-v3-30hz.json', seg)
    # hold intervals: status and exposure bounds/ranges must match; closing errors are measurements (floats, may vary)
    key = lambda h: (h.get('status'), h.get('startExposure'), h.get('endExposure'), tuple(h.get('startRange') or ()),
                     tuple(h.get('endRange') or ()))
    holds_same = ([key(h) for h in pa.get('holdIntervals') or []] == [key(h) for h in pb.get('holdIntervals') or []]
                  and [x.get('holdPhase') for x in va] == [y.get('holdPhase') for y in vb])
    res['holdsIdentical'] = holds_same
    ea = json.loads(_file(a, 'manifest-02-evidence-30hz.json', 'evidenceUrl', seg).read_text(encoding='utf-8'))['frames']
    eb = json.loads(_file(b, 'manifest-02-evidence-30hz.json', 'evidenceUrl', seg).read_text(encoding='utf-8'))['frames']
    bad_flips = []
    for i, (x, y) in enumerate(zip(ea, eb)):
        ka, kb = (x.get('ambiguity') or {}).get('kind'), (y.get('ambiguity') or {}).get('kind')
        if ka != kb and not (x.get('ambiguity') or y.get('ambiguity')):
            bad_flips.append(i)
    res['flipsOutsideAmbiguousFrames'] = bad_flips
    ma = json.loads(_file(a, 'manifest-02-pose-measure-30hz.json', 'trackUrl', seg).read_text(encoding='utf-8'))['frames']
    mb = json.loads(_file(b, 'manifest-02-pose-measure-30hz.json', 'trackUrl', seg).read_text(encoding='utf-8'))['frames']
    na, nb = sum(bool(f.get('valid')) for f in ma), sum(bool(f.get('valid')) for f in mb)
    res['measureValid'] = (na, nb)
    res['measureCountFraction'] = abs(na - nb) / max(1, na)
    fails = []
    if res['frames'][0] != res['frames'][1]:
        fails.append('v3 frame count differs')
    if res['centerMaxMm'] is None or res['centerMaxMm'] > LIMITS_02['centerMaxMm']:
        fails.append('v3 centre')
    if res['axisMaxDeg'] is None or res['axisMaxDeg'] > LIMITS_02['axisMaxDeg']:
        fails.append('v3 axis')
    if not holds_same:
        fails.append('hold intervals / states')
    if res['gradeChangeFraction'] > LIMITS_02['gradeChangeMaxFraction']:
        fails.append('confidence grades')
    if bad_flips:
        fails.append('evidence flips outside ambiguous frames')
    if res['measureCountFraction'] > LIMITS_02['measureCountMaxFraction']:
        fails.append('measure frame count')
    res['limits'] = LIMITS_02
    res['pass'] = not fails
    res['fails'] = fails
    return res


def check_03(a_rows, b_rows):
    mx, other = [0.0], []

    def go(x, y, p):
        if isinstance(x, dict) and isinstance(y, dict):
            for k in set(x) | set(y):
                if k not in x or k not in y:
                    other.append(p + '.' + k)
                else:
                    go(x[k], y[k], p + '.' + k)
        elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
            for u, v in zip(x, y):
                go(u, v, p)
        elif isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
            if not (isinstance(x, float) and math.isnan(x) and isinstance(y, float) and math.isnan(y)):
                if math.isinf(x) or math.isinf(y):
                    if x != y:
                        other.append(p)
                else:
                    mx[0] = max(mx[0], abs(x - y))
        elif not (x is None and isinstance(y, float) and math.isinf(y)) and not (y is None and isinstance(x, float) and math.isinf(x)) \
                and x != y:
            other.append(p)
    go(a_rows, b_rows, '')
    return dict(maxAbsDiff=mx[0], otherDiffs=len(other), examples=other[:5], limit=LIMIT_03,
                pass_=(mx[0] <= LIMIT_03 and not other), fails=[] if (mx[0] <= LIMIT_03 and not other) else ['03 rows'])


if __name__ == '__main__':
    a, b = sys.argv[1], sys.argv[2]
    node = sys.argv[sys.argv.index('--node') + 1] if '--node' in sys.argv else '02'
    if node == '02':
        out = check_02(a, b)
    else:
        out = check_03(json.loads(Path(a).read_text(encoding='utf-8'))['rows'],
                       json.loads(Path(b).read_text(encoding='utf-8'))['frames'])
    print(json.dumps(out, indent=1, default=str))
    if '--json' in sys.argv:
        Path(sys.argv[sys.argv.index('--json') + 1]).write_text(json.dumps(out, indent=1, default=str), encoding='utf-8')
