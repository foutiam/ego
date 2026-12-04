"""02 measure: isolated axis spikes (2026-11-30, dev opt-in S02_AXIS_SIGN_CONTINUITY=1, default off).

The FoundationPose axis of the (axisymmetric) cup is smooth over long runs, including real large tilts (009: the cup
is tilted a lot while pouring, smoothly). What is wrong is an isolated spike: the axis turns by more than spike_deg in
one exposure and comes back (within back_deg of where it was) within max_len exposures, e.g. 009 auto-04 exposure
289 (11 -> 89 -> 10 deg). Such a spike is
  * flipped (axis sign reversed, centre kept: the mesh is centred on its axis) when the reversed axis is continuous
    (within flip_deg of the reference interpolated between the two good neighbours), else
  * rejected as a measurement (visual_update_accepted False, measurementRejected True) so later layers do not use it.
A long run (longer than max_len) is never changed, however large its tilt. Every change is logged.

  fix_spikes(frames) -> (frames (copy), log list)
"""
import copy

import numpy as np

CONFIG = dict(rule='axis-spike-v1', spike_deg=60., back_deg=20., flip_deg=20., max_len=3)


def _unit(a):
    a = np.asarray(a, float)
    return a / np.linalg.norm(a)


def _ang(a, b):
    return float(np.degrees(np.arccos(np.clip(_unit(a) @ _unit(b), -1, 1))))


def _ok(f):
    return bool(f.get('valid')) and bool(f.get('visual_update_accepted', True)) and f.get('axis_reference') is not None


def fix_spikes(frames, config=None):
    cfg = dict(CONFIG, **(config or {}))
    out = copy.deepcopy(frames)
    idx = [i for i, f in enumerate(out) if _ok(f)]
    log = []
    p = 1
    while p < len(idx) - 1:
        i0, i = idx[p - 1], idx[p]
        a0 = out[i0]['axis_reference']
        if _ang(out[i]['axis_reference'], a0) <= cfg['spike_deg']:
            p += 1
            continue
        # the spike run: following accepted exposures until one is back near a0 (at most max_len exposures long)
        end = None
        for q in range(p, min(p + cfg['max_len'], len(idx) - 1)):
            if _ang(out[idx[q + 1]]['axis_reference'], a0) <= cfg['back_deg']:
                end = q
                break
        if end is None:
            p += 1                                   # not an isolated spike (a long run or no return): unchanged
            continue
        a1 = out[idx[end + 1]]['axis_reference']
        span = idx[end + 1] - i0
        for q in range(p, end + 1):
            k = idx[q]
            w = (k - i0) / span
            ref = _unit((1 - w) * _unit(a0) + w * _unit(a1))
            a = _unit(out[k]['axis_reference'])
            before = _ang(a, ref)
            if _ang(-a, ref) <= cfg['flip_deg']:
                out[k]['axis_reference'] = (-a).tolist()
                if out[k].get('rotation_reference') is not None:
                    R = np.asarray(out[k]['rotation_reference'], float)
                    out[k]['rotation_reference'] = (R @ np.diag([1., -1., -1.])).tolist()   # 180 deg about body x
                action = 'flipped'
            else:
                out[k]['visual_update_accepted'] = False
                out[k]['measurementRejected'] = True
                action = 'rejected'
            out[k]['axisSpike'] = dict(rule=cfg['rule'], action=action, deviationDeg=round(before, 1))
            log.append(dict(exposure=int(k), action=action, deviationDeg=round(before, 1),
                            fromDeg=round(_ang(a0, [0, 0, 1.]), 1), spikeTiltDeg=round(_ang(a, [0, 0, 1.]), 1),
                            backDeg=round(_ang(a1, [0, 0, 1.]), 1)))
        p = end + 2
    return out, log
