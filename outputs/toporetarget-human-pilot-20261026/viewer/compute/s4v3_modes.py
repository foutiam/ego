"""02 S4 + touch v3: per-exposure contact mode by whole-segment forward-backward selection (after V6
sequence_contact_tracker.choose_path, on the S4 per-exposure measurements instead of a candidate bank).

Modes: 1 rest (object static in the world), 2 rigid (moves with the wrist), 3 pinch (moves with the wrist, may
turn in the fingers), 4 slip (loosely follows the wrist), 5 free (moves without a wrist-rigid relation).
Allowed modes come from touch and the hold runs (touch grasp + motion + wrist reach, s4_pipeline.graph_input):
  * in a hold run: rest, rigid, pinch, slip (a grasp of an object that is not yet lifted is rest);
  * touch known and no site in contact, outside holds: rest only (nothing can move it);
  * otherwise: rest, free.
Costs (uncalibrated, not probabilities) are paid at each measured exposure for the motion from the previous
measured exposure under the mode of the current one; a mode change costs `switch`; unmeasured exposures only
inherit through transitions. The min-marginal gap per exposure (best vs second best mode) is reported.
holdPhase = mode in (rigid, pinch, slip).
"""
import numpy as np

NAMES = {1: 'rest', 2: 'rigid', 3: 'pinch', 4: 'slip', 5: 'free'}
HELD = (2, 3, 4)
CONFIG = dict(change_pad=3, switch=.5, prior={1: 0., 2: 0., 3: .15, 4: .35, 5: .6}, rest_in_hold=.2, free_no_contact=2.,
              rest_pos_m=.004, rest_axis_deg=3., rigid_pos_m=.008, rigid_axis_deg=6., pinch_pos_m=.012,
              pinch_axis_deg=25., slip_pos_m=.03, free_speed_m_s=.6, free_floor_m=.01, gap_ref_s=.1,
              grasp_rest_prior=.05)
# graspfix (dev option): inside a touch grasp, 'rest' needs positive evidence -- the cup stands on the support
# (on_support) -- a held cup in the air is never at rest in the world; rest pays rest_in_hold on every grasp frame
# and a small prior so ties go to rigid; a missing wrist pose is no evidence against the held modes.


def _huber(x):
    x = abs(float(x))
    return .5 * x * x if x <= 1.5 else 1.5 * (x - .75)


def _deg(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.degrees(np.arccos(np.clip(abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))


def emission(m, j, i, t, C, A, WR, Wt, wv, cfg=CONFIG):
    """Cost of the motion measured from exposure j to i under mode m."""
    dt = max(t[i] - t[j], 1e-3)
    g = 1. + dt / cfg['gap_ref_s']          # tolerances grow with the time between measurements
    if m == 1:
        return _huber(np.linalg.norm(C[i] - C[j]) / (cfg['rest_pos_m'] * np.sqrt(g))) + \
            _huber(_deg(A[i], A[j]) / (cfg['rest_axis_deg'] * np.sqrt(g)))
    if m == 5:
        return _huber(np.linalg.norm(C[i] - C[j]) / (cfg['free_speed_m_s'] * dt + cfg['free_floor_m']))
    if not (wv[i] and wv[j]):
        # no wrist pose at one end: the wrist relation cannot be checked, the move is judged as a free one
        return _huber(np.linalg.norm(C[i] - C[j]) / (cfg['free_speed_m_s'] * dt + cfg['free_floor_m'])) + .3
    D = WR[i] @ WR[j].T
    cp = D @ (C[j] - Wt[j]) + Wt[i]
    ap = D @ A[j]
    e = np.linalg.norm(C[i] - cp)
    ang = _deg(A[i], ap)
    if m == 2:
        return _huber(e / (cfg['rigid_pos_m'] * g)) + _huber(ang / (cfg['rigid_axis_deg'] * g))
    if m == 3:
        return _huber(e / (cfg['pinch_pos_m'] * g)) + .1 * _huber(ang / cfg['pinch_axis_deg'])
    return _huber(e / (cfg['slip_pos_m'] * g)) + .1 * _huber(ang / cfg['pinch_axis_deg'])


def unverified_mask(touch, n):
    """02 port: spans inside a hold where touch stayed uncertain (-1) too long -- no hold anchor there."""
    u = None if touch is None else touch.get('unverified')
    return np.zeros(n, bool) if u is None else np.asarray(u, bool)


def allowed(i, hold, wv, touch, grasp=None, change=None):
    if touch is not None and touch.get('unverified') is not None and touch['unverified'][i] and hold[i]:
        # unverified span of a hold (touch uncertain too long): no rigid-grip anchor, any held mode may follow
        return (1, 2, 3, 4)
    if grasp is not None and grasp[i]:
        # touch grasp (thumb + another finger): the object is either still standing (not lifted yet) or moves rigidly
        # with the hand. Turning or sliding in the hand needs evidence that the grip changed: only next to a change
        # of the contact set (regrasp) are pinch / slip allowed.
        return (1, 2, 3, 4) if (change is not None and change[i]) else (1, 2)
    no_contact = touch is not None and bool(touch['known'][i]) and bool((np.asarray(touch['state'][i]) == 0).all())
    if no_contact:
        # touch known and no site in contact: the hand cannot be holding it, whatever the visual co-motion says
        # (free stays possible, at its cost: an object settling or tipping after the release moves without contact)
        return (1, 5)
    if hold[i]:
        # a missing wrist pose does not end a hold (its held-mode emission falls back to the free-motion cost)
        return (1, 2, 3, 4)
    if touch is not None and bool(touch['known'][i]) and bool((np.asarray(touch['state'][i]) == 0).all()):
        return (1,)
    return (1, 5)


PROB_FIELDS = ('state_prob', 'contact_prob', 'prob', 'probability')


def no_contact_mask(touch):
    """Confident no contact: touch known and EVERY site/finger state 0. A state of -1 (uncertain, 0.2 < p < 0.8) is
    neither contact nor no contact: downstream applies no contact constraint either way (03 three-state rule)."""
    st = np.asarray(touch['state'])
    return np.asarray(touch['known'], bool) & (st == 0).all(1)


def contact_prob(touch):
    """Per-site contact probability (03 per-frame probability when the port carries it, else 1 for state 1, 0 otherwise);
    contact constraints are weighted by it."""
    for f in PROB_FIELDS:
        if touch.get(f) is not None:
            return np.clip(np.nan_to_num(np.asarray(touch[f], float)), 0., 1.)
    return (np.asarray(touch['state']) == 1).astype(float)


def grasp_and_changes(t, touch, cfg=CONFIG):
    """Touch grasp per exposure (one-frame dropouts bridged) and exposures next to a contact-set change."""
    n = len(t)
    if touch is None:
        return None, None
    # grasp as the port gives it: on a -1 (uncertain) exposure known is False and grasp carries the last certain value
    # (bounded by 03's span windows), so it is neither a release nor a new hold
    g = np.asarray(touch['grasp'], bool)
    g = g | (np.r_[False, g[:-1]] & np.r_[g[1:], False])
    change = np.zeros(n, bool)
    from s4_touch import contact_segments
    # contact sets compared by site name (finger segment for the ~50-patch layout), never by column index
    for a, b in contact_segments(t, g, touch['state'], sites=touch.get('sites'), known=touch.get('known')):
        for c in (a, b):
            change[max(0, c - cfg['change_pad']):c + cfg['change_pad'] + 1] = True
    return g, change


def select(t, ok, C, A, WR, Wt, wv, hold, touch, cfg=CONFIG, on_support=None):
    n = len(t)
    grasp, change = grasp_and_changes(t, touch, cfg)
    modes = [allowed(i, hold, wv, touch, grasp, change) for i in range(n)]
    fix = on_support is not None and grasp is not None
    if fix:
        for i in range(n):
            if grasp[i] and not on_support[i] and 1 in modes[i] and len(modes[i]) > 1:
                modes[i] = tuple(m for m in modes[i] if m != 1)
    nc_all = no_contact_mask(touch) if touch is not None else np.zeros(n, bool)
    last = -1
    em = []
    for i in range(n):
        # inside a hold run (touch grasp with co-motion or unseen) 'rest' needs measured support: small cost per frame
        no_contact = touch is not None and bool(nc_all[i])
        # without contact, 'free' needs strong measured motion (per-exposure cost): hand-occlusion noise stays rest
        in_grasp = fix and bool(grasp[i])
        row = np.array([cfg['prior'][m] + (cfg['rest_in_hold'] if (m == 1 and (hold[i] or in_grasp)) else 0.)
                        + (cfg['grasp_rest_prior'] if (m == 1 and in_grasp) else 0.)
                        + (cfg['free_no_contact'] if (m == 5 and no_contact) else 0.) for m in modes[i]], float)
        if ok[i] and last >= 0:
            e = [emission(m, last, i, t, C, A, WR, Wt, wv, cfg) for m in modes[i]]
            if in_grasp and not (wv[i] and wv[last]) and 1 in modes[i]:
                # no wrist pose at one end: the wrist relation is untested, so it is no evidence against holding
                r = e[modes[i].index(1)]
                e = [min(x, r) if m in HELD else x for m, x in zip(modes[i], e)]
            row = row + np.array(e)
        if ok[i]:
            last = i
        em.append(row)

    def trans(a, b):
        return np.array([[0. if x == y else cfg['switch'] for y in modes[b]] for x in modes[a]])
    val, back = [em[0]], [None]
    for i in range(1, n):
        tot = val[-1][:, None] + trans(i - 1, i)
        back.append(np.argmin(tot, 0))
        val.append(em[i] + tot.min(0))
    sel = [int(np.argmin(val[-1]))]
    for i in range(n - 1, 0, -1):
        sel.append(int(back[i][sel[-1]]))
    sel.reverse()
    bwd = [np.zeros(len(m)) for m in modes]
    for i in range(n - 2, -1, -1):
        bwd[i] = np.min(trans(i, i + 1) + (em[i + 1] + bwd[i + 1])[None, :], axis=1)
    out = np.array([modes[i][sel[i]] for i in range(n)], int)
    gaps = []
    for i in range(n):
        s = np.sort((val[i] + bwd[i])[np.isfinite(val[i] + bwd[i])])
        gaps.append(float(s[1] - s[0]) if len(s) > 1 else None)
    return out, gaps
