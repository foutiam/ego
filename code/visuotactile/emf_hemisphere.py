"""Live check of the glove EMF hemisphere (2026-12-01, workflow owner; user: 「确认采集的时候 如果发现不对即时提醒」).

The glove firmware resolves each finger's EMF position on one side of the source (z sign). Recording 015 (left glove)
kept the thumb at z > 0 for the whole recording while the other four fingers were at z < 0 (thumb-index ~190 mm
instead of ~40 mm): the thumb's hemisphere was locked the wrong way at power-on. All five fingers share one sign
in a correct reading (009: all z < 0).

Low rate (user, 2026-12-01: a wrong lock is rare, no dense checking): the reader asks due(now) and, about once per
SAMPLE_S, hands over only the newest decoded frame. One spot check takes each finger's z sign (|z| > MIN_ABS_MM); a
finger against the majority of the others is suspect. The shown verdict switches only after STREAK spot checks in a
row agree on the new verdict (about 3 s to raise and 3 s to clear), so a passing disagreement never shows and the
banner does not flicker. The result object changes only on a transition.
"""
from __future__ import annotations

import time

FINGERS = ('thumb', 'index', 'middle', 'ring', 'little')
FINGER_NAMES = {'thumb': '拇指', 'index': '食指', 'middle': '中指', 'ring': '无名指', 'little': '小指'}
SAMPLE_S = 1.0          # one spot check per this many seconds (newest frame only)
MIN_ABS_MM = 10.0       # |z| below this is too close to the source plane to have a meaningful sign
MIN_FINGERS = 3         # fingers with a sign before a spot check gives a verdict
STREAK = 3              # consecutive agreeing spot checks before the shown verdict switches


def spot_verdict(fingers, min_abs_mm=MIN_ABS_MM):
    """(ok, suspect) of one frame: ok None when fewer than MIN_FINGERS fingers have a sign or there is no majority."""
    signs = {}
    for i, f in enumerate((fingers or [])[:len(FINGERS)]):
        if not f.get('valid', True):
            continue
        z = (f.get('position_mm') or {}).get('z')
        if z is not None and abs(z) > min_abs_mm:
            signs[FINGERS[i]] = 1 if z > 0 else -1
    if len(signs) < MIN_FINGERS:
        return None, []
    up = sum(1 for v in signs.values() if v > 0)
    down = len(signs) - up
    if up == down:
        return None, []
    major = 1 if up > down else -1
    suspect = [k for k in FINGERS if signs.get(k) == -major]
    return not suspect, suspect


class HemisphereCheck:
    def __init__(self, sample_s=SAMPLE_S, streak=STREAK, min_abs_mm=MIN_ABS_MM):
        self.sample_s, self.streak, self.min_abs_mm = sample_s, streak, min_abs_mm
        self.next_t = None
        self.candidate, self.count = None, 0
        self.result = dict(ok=None, suspectFingers=[], message=None, meanZ={}, since=None, checkedAt=None)

    def due(self, t):
        """True about once per sample_s: the caller decodes / passes a frame only then."""
        return self.next_t is None or t >= self.next_t

    def update(self, emf, t=None):
        """emf: visuotactile.protocol.decode_emf() dict. Ignored unless due. Returns True when the shown verdict
        changed."""
        t = time.monotonic() if t is None else float(t)
        if not self.due(t):
            return False
        self.next_t = t + self.sample_s
        fingers = (emf or {}).get('fingers') or []
        ok, suspect = spot_verdict(fingers, self.min_abs_mm)
        if ok is None:
            return False                              # no verdict from this frame: neither raises nor clears
        if (ok, suspect) == self.candidate:
            self.count += 1
        else:
            self.candidate, self.count = (ok, suspect), 1
        shown = (self.result['ok'], self.result['suspectFingers'])
        if (ok, suspect) == shown or self.count < self.streak:
            return False
        names = '、'.join(FINGER_NAMES[k] for k in suspect)
        mean = {}
        for i, f in enumerate(fingers[:len(FINGERS)]):
            z = (f.get('position_mm') or {}).get('z')
            if z is not None:
                mean[FINGERS[i]] = round(float(z), 1)
        self.result = dict(ok=ok, suspectFingers=suspect, since=time.time(), checkedAt=time.time(), meanZ=mean,
                           message=(f'手套{names}方向可能锁反（EMF 半球），请重新上电或初始化手套后再录'
                                    if suspect else None))
        return True

    def state(self):
        return dict(self.result)


def check_arrays(times, emf, valid=None, sample_s=SAMPLE_S):
    """Replay of recorded samples (glove_cells.npz: time_s (N,), emf (N,5,3) mm, emf_valid (N,5)) through the live
    check; returns (fraction of shown verdicts that were suspect, the suspect fingers seen, the last state)."""
    check = HemisphereCheck(sample_s=sample_s)
    seen, suspect_n, verdicts = set(), 0, 0
    for k in range(len(times)):
        if not check.due(float(times[k])):
            continue
        fingers = [dict(position_mm=dict(z=float(emf[k][i][2])), valid=True if valid is None else bool(valid[k][i]))
                   for i in range(len(FINGERS))]
        check.update(dict(fingers=fingers), times[k])
        r = check.result
        if r['ok'] is not None:
            verdicts += 1
            if r['ok'] is False:
                suspect_n += 1
                seen.update(r['suspectFingers'])
    return (suspect_n / verdicts if verdicts else None), sorted(seen, key=FINGERS.index), check.state()
