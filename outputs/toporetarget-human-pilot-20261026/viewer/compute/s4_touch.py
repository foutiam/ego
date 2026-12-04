"""Raw glove touch for 02 S4 (object_contact_s4_track): per-exposure contact state of the 15 touch sites.

02 reads only the 01 delivery's touch port (ego-glove-signals-npz: time_s on the recording raw clock,
raw_values per packet byte, byte_offsets, channel_labels) and the recording calibration's 23x20 rest baseline.
It never reads 03 results. Rules (same published constants as the glove pipeline): site count = max over the
site's bytes of max(byte - baseline[byte - 6], 0); 80 ms causal median; per-site hysteresis enter 8 / leave 4
counts with a 100 ms dwell. A site whose bytes are missing or near saturation (>= 250) is 'unknown' (-1),
never 'no contact'. Grasp = a thumb site and a site of another finger in contact (opposition).
Counts are baseline-residual counts, not force; contact does not prove that the object does not slip.
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')
SITES = tuple(f'{f}_{k}' for f in FINGERS for k in (1, 2, 3))
CONFIG = dict(enter=8., leave=4., dwell_s=.1, median_s=.08, saturation=250, max_age_s=.1, change_hold_s=.15)


def _hysteresis(t, sig, enter, leave, dwell):
    out = np.zeros(len(t), bool)
    active, pending = False, None
    for i, (x, v) in enumerate(zip(t, sig)):
        want = (v <= leave) if active else (v >= enter)
        if want:
            pending = x if pending is None else pending
            if x - pending >= dwell:
                active, pending = not active, None
        else:
            pending = None
        out[i] = active
    return out


def touch_states(manifest, calibration, times):
    """-> dict(sites, state (n,15) int8 1/0/-1, counts (n,15), grasp (n,) bool, known (n,) bool, info)."""
    port = (manifest.get('ports') or {}).get('touch') or {}
    if port.get('status') != 'ready' or port.get('schema') != 'ego-glove-signals-npz':
        return None
    path = _data_root.join(ROOT, port['path'])
    z = np.load(path, allow_pickle=False)
    t = np.asarray(z['time_s'], float)
    raw = np.asarray(z['raw_values'])
    offsets = [int(b) for b in z['byte_offsets']]
    labels = [str(x) for x in z['channel_labels']]
    base = np.asarray((calibration.get('touch_pressure_baseline') or {}).get('grid'), float).ravel()
    if base.shape != (460,):
        return None
    lo, hi = times[0] - 1., times[-1] + .2
    sel = (t >= lo) & (t <= hi)
    t, raw = t[sel], raw[sel].astype(float)
    if len(t) < 10:
        return None
    col = {b: j for j, b in enumerate(offsets)}
    counts = np.zeros((len(t), len(SITES)))
    unknown = np.zeros((len(t), len(SITES)), bool)
    for s, name in enumerate(SITES):
        js = [j for j, lab in enumerate(labels) if lab == name]
        if not js:
            unknown[:, s] = True
            continue
        b = np.array([offsets[j] for j in js])
        counts[:, s] = np.maximum(raw[:, js] - base[b - 6], 0).max(1)
        unknown[:, s] = raw[:, js].max(1) >= CONFIG['saturation']
    # 80 ms causal median per site
    med = np.zeros_like(counts)
    first = 0
    for i, x in enumerate(t):
        while t[first] < x - CONFIG['median_s']:
            first += 1
        med[i] = np.median(counts[first:i + 1], axis=0)
    active = np.stack([_hysteresis(t, med[:, s], CONFIG['enter'], CONFIG['leave'], CONFIG['dwell_s'])
                       for s in range(len(SITES))], 1)
    # Sample on the exposures (latest packet at or before each exposure, if fresh).
    k = np.searchsorted(t, times, side='right') - 1
    fresh = (k >= 0) & (np.asarray(times) - t[np.clip(k, 0, None)] <= CONFIG['max_age_s'])
    kk = np.clip(k, 0, len(t) - 1)
    state = np.where(active[kk], 1, 0).astype(np.int8)
    state[unknown[kk]] = -1
    state[~fresh] = -1
    thumb = (state[:, 0:3] == 1).any(1)
    other = (state[:, 3:] == 1).any(1)
    grasp = thumb & other & fresh
    info = dict(source='01 touch port (raw glove, unconfirmed)', path=port['path'], sha256=port.get('sha256'),
                packets=int(len(t)), baseline='recording calibration touch_pressure_baseline', config=CONFIG,
                semantics='contact on/off/unknown per site; counts are not force; contact does not exclude slip')
    return dict(sites=list(SITES), state=state, counts=med[kk], grasp=grasp, known=fresh, info=info)


def site_group_key(name):
    """Contact-set unit of a site: the finger segment for the ~50-patch layout ({finger}_{segment}_{face} -> finger_segment,
    so a contact sliding between the faces of one phalanx is not a regrasp), the site itself otherwise (old 15 sites,
    {finger}_root, palm patches)."""
    parts = str(name).split('_')
    return '_'.join(parts[:2]) if len(parts) == 3 and parts[0] != 'palm' else str(name)


UNVERIFIED_MIN_S = .5     # a -1 run longer than this inside a hold leaves that span unverified (no hold anchor)


def carry_grasp(grasp_hard, known):
    """03 three-state rule: on a -1 (known False) exposure grasp keeps the last confirmed value (False before the
    first confirmed one), so a -1 run is never a release and never a new hold."""
    out = np.zeros(len(known), bool)
    last = False
    for i, (g, k) in enumerate(zip(np.asarray(grasp_hard, bool), np.asarray(known, bool))):
        if k:
            last = bool(g)
        out[i] = last
    return out


def unverified_spans(times, grasp, known, min_s=UNVERIFIED_MIN_S):
    """(first, last) exposure indices of -1 runs (known False) inside a hold (carried grasp True) lasting longer
    than min_s: contact there is not confirmed, so the span carries no hold anchor."""
    t = np.asarray(times, float)
    flag = np.asarray(grasp, bool) & ~np.asarray(known, bool)
    out, i, n = [], 0, len(flag)
    while i < n:
        if not flag[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and flag[j + 1]:
            j += 1
        # duration: from the last confirmed exposure before to the next confirmed one after (exposure spacing)
        lo = t[i - 1] if i > 0 else t[i]
        hi = t[j + 1] if j + 1 < n else t[j]
        if hi - lo > min_s:
            out.append((i, j))
        i = j + 1
    return out


def unverified_mask(times, grasp, known, min_s=UNVERIFIED_MIN_S):
    m = np.zeros(len(known), bool)
    for a, b in unverified_spans(times, grasp, known, min_s):
        m[a:b + 1] = True
    return m


def grasp_windows(times, segments, span_finger, onset_window, end_window, known=None):
    """Onset / end time windows of each grasp run from 03's contact spans (contact_span_onset_window_s /
    contact_span_end_window_s): a grasp (thumb + another finger) starts when the later of its fingers starts and ends
    when the first one leaves. span_finger: finger name of each span. known: the run's start / end are then taken at
    its first / last confirmed (known) exposure, not at carried -1 exposures. Returns per run
    dict(onsetWindowS=[lo, hi] or None, endWindowS=[lo, hi] or None)."""
    t = np.asarray(times, float)
    names = [str(x) for x in span_finger]
    on, end = np.asarray(onset_window, float).reshape(-1, 2), np.asarray(end_window, float).reshape(-1, 2)
    kn = None if known is None else np.asarray(known, bool)
    out = []
    for a, b in segments:
        if kn is not None and kn[a:b + 1].any():
            idx = a + np.flatnonzero(kn[a:b + 1])
            a, b = int(idx[0]), int(idx[-1])
        t0, t1 = t[a], t[b]
        # spans overlapping the run (a span covers [onset lo, end hi]); the onset uses the earliest-starting ones,
        # the end the latest-ending ones (a run that starts before any span still finds its onset window)
        over = [k for k in range(len(names)) if on[k, 0] <= t1 + 1e-6 and end[k, 1] >= t0 - 1e-6]
        at0 = at1 = over
        th0 = [k for k in at0 if names[k] == 'thumb']
        ot0 = [k for k in at0 if names[k] not in ('thumb', 'palm')]
        th1 = [k for k in at1 if names[k] == 'thumb']
        ot1 = [k for k in at1 if names[k] not in ('thumb', 'palm')]
        ow = ew = None
        if th0 and ot0:
            # the grasp needs the thumb and the earliest-starting other finger: the later of the two
            k_th = min(th0, key=lambda k: on[k, 0])
            k_ot = min(ot0, key=lambda k: on[k, 0])
            ow = [float(max(on[k_th, 0], on[k_ot, 0])), float(max(on[k_th, 1], on[k_ot, 1]))]
        if th1 and ot1:
            # it ends when the thumb or the last-leaving other finger leaves: the earlier of the two
            k_th = max(th1, key=lambda k: end[k, 1])
            k_ot = max(ot1, key=lambda k: end[k, 1])
            ew = [float(min(end[k_th, 0], end[k_ot, 0])), float(min(end[k_th, 1], end[k_ot, 1]))]
        out.append(dict(onsetWindowS=ow, endWindowS=ew))
    return out


def _runs(flag):
    flag = np.asarray(flag, bool)
    out, i, n = [], 0, len(flag)
    while i < n:
        if flag[i]:
            j = i
            while j + 1 < n and flag[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def bound_by_windows(times, grasp, known, grasp_on, span_finger, onset_window, end_window):
    """Carried grasp never outlives 03's own span windows (2026-11-30). Per grasp run:
      * a grasp may not start before its onset window (grasp_windows): earlier exposures become grasp False,
        known False;
      * carry stops at the end of its end window: when the run goes past it without a certain release, the grasp
        ends at the latest certain-contact exposure (known and grasp_on) inside the window, else at the last
        exposure inside it; later exposures of the run become known False with grasp False (unknown, not hold).
    Returns (grasp, known, report) as new arrays; report lists the cuts."""
    t = np.asarray(times, float)
    g, k, on = np.asarray(grasp, bool).copy(), np.asarray(known, bool).copy(), np.asarray(grasp_on, bool)
    report = []
    for a, b in _runs(g):
        w = grasp_windows(t, [(a, b)], span_finger, onset_window, end_window, known=k)[0]
        ow, ew = w['onsetWindowS'], w['endWindowS']
        if ow is not None and t[a] < ow[0] - 1e-6:
            early = np.arange(a, b + 1)[t[a:b + 1] < ow[0] - 1e-6]
            g[early], k[early] = False, False
            report.append(dict(kind='before_onset_window', first=int(early[0]), last=int(early[-1]), windowS=ow))
        if ew is not None and t[b] > ew[1] + 1e-6:
            idx = np.arange(a, b + 1)
            inside = idx[(t[idx] >= ew[0] - 1e-6) & (t[idx] <= ew[1] + 1e-6)]
            certain = inside[k[inside] & on[inside]]
            upto = idx[t[idx] <= ew[1] + 1e-6]
            cut = int(certain[-1]) if len(certain) else (int(upto[-1]) if len(upto) else a - 1)
            g[cut + 1:b + 1], k[cut + 1:b + 1] = False, False
            report.append(dict(kind='after_end_window', endAt=cut, cleared=[cut + 1, int(b)], windowS=ew))
    return g, k, report


def contact_segments(times, grasp, state, change_hold_s=CONFIG['change_hold_s'], sites=None, known=None):
    """Grasp runs split where the contact set changes and stays changed (regrasp / finger change).
    sites: the site names of the state columns; the contact set is then compared by site_group_key (any layout).
    Without names the columns are the units (as before).
    known: per exposure, False on a -1 (uncertain) exposure. There grasp is the carried value (carry_grasp): the
    run continues (or stays absent) and the contact set is not compared, so a -1 exposure is never a release, a new
    hold or a regrasp. Callers that mask grasp with known (grasp & known) keep the old behaviour."""
    keys = None if sites is None else np.array([site_group_key(x) for x in sites])
    kn = None if known is None else np.asarray(known, bool)
    segs, cur, last_set, since = [], None, None, None
    for i, g in enumerate(grasp):
        if kn is not None and not kn[i]:
            if g and cur is not None:
                cur[1] = i                          # carried grasp: the hold continues, contact set unknown
            continue
        if not g:
            s = None
        elif keys is None:
            s = tuple(np.flatnonzero(state[i] == 1))
        else:
            s = tuple(sorted(set(keys[np.flatnonzero(state[i] == 1)])))
        if not g:
            if cur is not None:
                segs.append(cur)
            cur, last_set = None, None
            continue
        if cur is None:
            cur, last_set, since = [i, i], s, None
            continue
        if s != last_set and len(set(s) ^ set(last_set)) >= 2:
            since = since if since is not None else i
            if times[i] - times[since] >= change_hold_s:
                segs.append([cur[0], since - 1])
                cur, last_set, since = [since, i], s, None
                continue
        else:
            since = None
        cur[1] = i
    if cur is not None:
        segs.append(cur)
    return [tuple(x) for x in segs if x[1] >= x[0]]
