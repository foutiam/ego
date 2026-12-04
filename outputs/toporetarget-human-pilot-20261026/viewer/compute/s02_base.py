"""02 layer 1 -- shared perception of one segment (method object_perception_base), computed once and read by every
02 method (S4 / S4 + touch, the table support method, the V6 / V7-new converter):

  * target identity from the 07 object model + SAM 2.1 video masks of the target, the hand and similar distractors
    in both eyes (S4's detection / selection / segmentation / re-detection stages: s4_pipeline.perceive);
  * FoundationStereo depth around the target, rectified eye 0 (s02_depth_cache.py);
  * per-exposure contact (port contact): 03 hand03_touch_fast / contact30 (glove only, does not wait for the 03 hand
    fit), with the 01 glove s4_touch rule as a switchable fallback (S02_CONTACT_SOURCE=glove_s4_rule).

Everything goes to computed/<seg>/versions/<job>-02-base/ and one pointer manifest-02-base-30hz.json
(schema ego-02-perception-base-v1) with the 01 delivery identity and the sha256 of each part.
Inputs are 01 ports only (images, camera, model, handSamples wrists, touch); no 03 results.
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

VIEWER = Path(__file__).resolve().parents[1]
ROOT = VIEWER.parents[2]
PAGE = VIEWER.parent
for p in (str(ROOT / 'scripts'), str(ROOT / 'code'), str(VIEWER / 'compute')):
    if p not in sys.path:
        sys.path.insert(0, p)

METHOD = 'object_perception_base'
POINTER = 'manifest-02-base-30hz.json'
SCHEMA = 'ego-02-perception-base-v1'
# Bump on any change that alters the base's masks / depth / contact: older base pointers then count as stale
# (workflow_02_seg.pointer_state) and every reader recomputes on the next run.
VERSION = 'perception-base-v3-20261130 (target = the object the hand touches at the 03 grasp onset, contact_target_v1, rest-anchor rule as fallback; identity guard: no overlap drift, duplicate competitor tracks kept; OOM-split depth/detect): S4 target identity + SAM2.1 video (target/hand/distractors) + FoundationStereo ROI depth + 01 glove contact'


def _rel(q):
    """Result URL by the shared rule (s02_seg_source.page_url); development files carry urlBase 'dev'."""
    from s02_seg_source import page_url
    url, base = page_url(q)
    _BASES.add(base)
    return url


_BASES = set()


def _abs(url, pointer=None):
    from s02_seg_source import url_path
    if Path(url).is_absolute():          # older development pointers wrote absolute paths
        return Path(url)
    return url_path(url, pointer)


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def _dir_sha(folder, names):
    h = hashlib.sha256()
    for n in names:
        h.update(n.encode() + b'\0' + _sha(Path(folder) / n).encode())
    return h.hexdigest()


SEG_FILES = ('segmentation.json', 'masks-eye0.npz', 'masks-eye1.npz', 'eye0.json', 'eye1.json', 'plan.json', 'identity.json')


CONTACT_SOURCES = ('hand03_touch_fast', 'glove_s4_rule')
TOUCH03_POINTER = 'manifest-03-hand03_touch_fast-30hz.json'


def contact_source():
    """Contact port source: S02_CONTACT_SOURCE = hand03_touch_fast (default; 03 contact30, glove only, no 03 hand fit)
    or glove_s4_rule (fallback: 01 glove with the s4_touch rule)."""
    src = os.environ.get('S02_CONTACT_SOURCE', 'hand03_touch_fast')
    if src not in CONTACT_SOURCES:
        raise ValueError('unknown contact source ' + src)
    if src == 'glove_s4_rule' and not os.environ.get('EGO02_DEV_OUT'):
        # retired 2026-11-29: 03 is the only contact source of published 02 results; the 54-channel glove rule
        # (s4_touch.touch_states) stays for development comparisons only
        raise ValueError('S02_CONTACT_SOURCE=glove_s4_rule is development-only (EGO02_DEV_OUT); published 02 results '
                         'read contact from 03 hand03_touch_fast')
    return src


FINGER_ALIASES = {'pinky': 'little', 'little': 'little', 'thumb': 'thumb', 'index': 'index', 'middle': 'middle',
                  'ring': 'ring', 'palm': 'palm'}
HAND_FINGERS = ('thumb', 'index', 'middle', 'ring', 'little')


def site_fingers(site_ids, site_finger=None):
    """Finger (thumb / index / middle / ring / little) or 'palm' of every site, by name, independent of the number and
    order of sites: 03's site_finger array when given (2026-11-30 layout), else the site name prefix
    ({finger}_{segment}_{face}, {finger}_root, palm_..., and the old 15-site {finger}_{1..3}; 'pinky' = 'little')."""
    if site_finger is not None:
        out = [FINGER_ALIASES.get(str(x).lower(), str(x).lower()) for x in site_finger]
        if len(out) != len(site_ids):
            raise ValueError('03 site_finger is not aligned with site_ids')
        return out
    out = []
    for sid in site_ids:
        head = str(sid).split('_')[0].lower()
        if head not in FINGER_ALIASES:
            raise ValueError(f'03 contact site {sid!r}: unknown finger / palm prefix')
        out.append(FINGER_ALIASES[head])
    return out


def contact_decisions(sites, state, valid, finger_names=None, finger_state=None, site_finger=None, region_state=None):
    """The contact decisions 02 uses, by name (any site count / order). 03 three-state rule (2026-11-30): only 1
    (contact) and 0 (no contact) are hard; -1 is uncertain and imposes nothing.
      finger state: 03's finger_contact_state when given, else per finger from its sites (1 if any site 1, else 0 if
        any site 0, else -1).
      grasp decided (hard): 1 = thumb 1 and another finger 1; 0 = thumb 0, or every other finger 0.
      known = tactile valid and grasp decided; on any other exposure (a -1 frame) known is False and grasp carries
        the last confirmed value (s4_touch.carry_grasp): never a release, never a new hold.
      contact = any site touching (palm included) among known exposures (identity guard first / last contact);
      anyContact = any finger / region touching."""
    from s4_touch import carry_grasp
    state = np.asarray(state, np.int8)
    valid = np.asarray(valid, bool)
    groups = site_fingers(sites, site_finger)
    if finger_state is None:
        finger_names = [f for f in HAND_FINGERS if f in groups]
        cols = [[j for j, g in enumerate(groups) if g == f] for f in finger_names]
        finger_state = (np.stack([np.where((state[:, c] == 1).any(1), 1, np.where((state[:, c] == 0).any(1), 0, -1))
                                  for c in cols], 1) if cols else np.zeros((len(state), 0)))
    finger = np.asarray(finger_state, np.int8)
    names = [FINGER_ALIASES.get(str(x).lower(), str(x).lower()) for x in finger_names]
    if 'thumb' not in names:
        raise ValueError('03 contact has no thumb')
    th = names.index('thumb')
    others = [k for k, nm in enumerate(names) if nm in HAND_FINGERS and k != th]
    n = len(state)
    other_on = (finger[:, others] == 1).any(1) if others else np.zeros(n, bool)
    # release test: a finger that is -1 over the whole segment carries no evidence and does not block it; release =
    # thumb 0, or every other finger with at least one certain (0 / 1) exposure is 0
    decided = [k for k in others if (finger[valid, k] != -1).any()]
    other_off = (finger[:, decided] == 0).all(1) if decided else np.ones(n, bool)
    grasp_on = (finger[:, th] == 1) & other_on
    grasp_off = (finger[:, th] == 0) | other_off
    known = valid & (grasp_on | grasp_off)
    grasp = carry_grasp(grasp_on & known, known)
    region = None if region_state is None else np.asarray(region_state, np.int8)
    any_contact = (finger == 1).any(1) | ((region == 1).any(1) if region is not None else False)
    contact = (state == 1).any(1) & known
    return dict(known=known, grasp=grasp, graspOn=grasp_on & valid, contact=contact, anyContact=any_contact,
                finger=finger, fingerNames=names, siteFinger=groups,
                undecidedFingers=[names[k] for k in others if k not in decided])


def _decisions_of(z, sites, state, region=None):
    return contact_decisions(sites, state, z['tactile_valid'],
                             finger_names=[str(x) for x in z['finger_names']] if 'finger_names' in z.files else None,
                             finger_state=z['finger_contact_state'] if 'finger_contact_state' in z.files else None,
                             site_finger=z['site_finger'] if 'site_finger' in z.files else None, region_state=region)


def touch03_status(view):
    """Cheap check of the 03 hand03_touch_fast pointer for this delivery (no arrays read): 'current', 'missing' or
    'stale (other 01 delivery)' -- the rule touch_from_03 applies."""
    ptr = _data_root.viewer_data() / 'computed' / view['segment'] / TOUCH03_POINTER
    if not ptr.is_file():
        return 'missing'
    p = json.loads(ptr.read_text(encoding='utf8'))
    if (p.get('status') != 'complete' or p.get('deliverySha256') != view['deliverySha256']
            or p.get('samplingIdentitySha256') != view['samplingIdentitySha256']):
        return 'stale (other 01 delivery)'
    return 'current'


def require_touch03(view):
    """Fail before any GPU work when the configured contact source is 03 and its result is not current
    (write_touch would otherwise raise only after segmentation and depth, ~5 min later). The development glove
    fallback (S02_CONTACT_SOURCE=glove_s4_rule) is not blocked."""
    if contact_source() != 'hand03_touch_fast':
        return
    status = touch03_status(view)
    if status != 'current':
        raise ValueError(f"03 hand03_touch_fast for this segment is {status}: compute it first "
                         f"(or S02_CONTACT_SOURCE=glove_s4_rule for the 01 glove fallback)")


def touch_from_03(view):
    """03 hand03_touch_fast (port contact30) on this delivery -> touch_states form; None when not current."""
    seg_dir = _data_root.viewer_data() / 'computed' / view['segment']
    ptr = seg_dir / TOUCH03_POINTER
    status = touch03_status(view)                       # same rule as the pre-flight check (require_touch03)
    if status != 'current':
        return None, status
    p = json.loads(ptr.read_text(encoding='utf8'))
    arrays = _data_root.join(PAGE, p['arraysUrl'])
    if _sha(arrays) != p['arraysSha256']:
        raise ValueError('03 touch-fast arrays changed after publishing')
    z = np.load(arrays, allow_pickle=False)
    times = np.array([f['time_s'] for f in view['frames']], float)
    info = dict(source='03 hand03_touch_fast (contact30)', pointerSha256=_sha(ptr), arraysSha256=p['arraysSha256'],
                deliverySha256=p['deliverySha256'])
    return touch_from_arrays(z, times, info), 'current'


SPAN_FIELDS = ('contact_span_region', 'contact_span_onset_window_s', 'contact_span_end_window_s', 'contact_span_certain')


def _span_finger(z):
    """Finger / palm name of every 03 contact span (contact_span_region indexes region_names)."""
    regions = [FINGER_ALIASES.get(str(x).lower(), str(x).lower()) for x in z['region_names']]
    return [regions[int(k)] for k in np.asarray(z['contact_span_region']).ravel()]


def touch_from_arrays(z, times, info):
    """One 03 touch-fast arrays file (any layout) on this delivery grid -> the contact port in touch_states form,
    with the three-state fields: per-site / per-finger contact probability (03 *_contact_confidence -> state_prob /
    finger_state_prob), the unverified mask (a -1 run > 0.5 s inside a hold) and 03's onset / end windows."""
    from s4_touch import unverified_mask
    if len(z['source_times_s']) != len(times) or not np.allclose(z['source_times_s'], times, rtol=0, atol=1e-6):
        raise ValueError('03 touch-fast is not on this delivery grid')
    state = np.asarray(z['site_contact_state'], np.int8)
    sites = [str(x) for x in z['site_ids']]
    region = np.asarray(z['region_contact_state'], np.int8) if 'region_contact_state' in z.files else None
    dec = _decisions_of(z, sites, state, region)          # by name: old 15 sites or the 40-block layout
    known, grasp, finger = dec['known'], dec['grasp'], dec['finger']
    layout = str(z['site_layout_sha']) if 'site_layout_sha' in z.files else None
    tri = 'site_contact_confidence' in z.files            # 03 touch-fast v7+ (three-state, per-frame probability)
    info = dict(info, semantics='03 site/finger contact 1/0/-1 (only 1 and 0 are hard); grasp = thumb + another '
                'finger, carried over -1 exposures (known False)', **({'siteLayoutSha': layout} if layout else {}))
    out = dict(sites=sites, state=state, counts=np.asarray(z['site_counts'], float),
               grasp=grasp, known=known, info=info, anyContact=dec['anyContact'],
               regionNames=[str(x) for x in z['region_names']] if 'region_names' in z.files else None,
               regionState=region, fingerState=finger, siteLayoutSha=layout,
               # persisted only for the new layout (old 15-site touch.npz stays byte-identical)
               siteFinger=dec['siteFinger'] if ('site_finger' in z.files or layout) else None)
    if tri:
        prob = np.asarray(z['site_contact_confidence'], np.float32)
        if prob.shape != state.shape:
            raise ValueError('03 site_contact_confidence is not aligned with site_contact_state')
        out.update(stateProb=prob, fingerNames=dec['fingerNames'],
                   unverified=unverified_mask(times, grasp, known))
        if 'finger_contact_confidence' in z.files:
            fp = np.asarray(z['finger_contact_confidence'], np.float32)
            if fp.shape != finger.shape:
                raise ValueError('03 finger_contact_confidence is not aligned with finger_contact_state')
            out['fingerStateProb'] = fp
        if all(f in z.files for f in SPAN_FIELDS) and 'region_names' in z.files:
            out['spans'] = sp = dict(finger=_span_finger(z),
                                     onsetWindowS=np.asarray(z['contact_span_onset_window_s'], float).reshape(-1, 2),
                                     endWindowS=np.asarray(z['contact_span_end_window_s'], float).reshape(-1, 2),
                                     certain=np.asarray(z['contact_span_certain'], bool).ravel())
            # carry never outlives 03's own onset / end windows
            from s4_touch import bound_by_windows
            grasp, known, cuts = bound_by_windows(times, grasp, known, dec['graspOn'], sp['finger'],
                                                  sp['onsetWindowS'], sp['endWindowS'])
            out.update(grasp=grasp, known=known, unverified=unverified_mask(times, grasp, known))
            if cuts:
                info['windowCuts'] = cuts          # exposure indices + the 03 window that bounded the carry
        if dec.get('undecidedFingers'):
            info['undecidedFingers'] = dec['undecidedFingers']
    return out


def contact_changed(seg, row):
    """Freshness of a base's contact port against the current 03 hand03_touch_fast (read only).

    The contact port is what 02 decides with: per-site contact state, known and grasp per exposure. A republished
    03 whose arrays changed (new fields, recomputed counts) but gives the same decisions leaves the base current.
    Returns None when unchanged or not applicable (fallback source, no current 03), else a dict naming what changed."""
    if ((row or {}).get('touch') or {}).get('source') != 'hand03_touch_fast' or not row.get('touchUrl'):
        return None
    view = dict(segment=seg, deliverySha256=row.get('deliverySha256'), samplingIdentitySha256=row.get('samplingIdentitySha256'))
    ptr = _data_root.viewer_data() / 'computed' / seg / TOUCH03_POINTER
    if not ptr.is_file():
        return None
    p = json.loads(ptr.read_text(encoding='utf8'))
    if p.get('samplingIdentitySha256') != view['samplingIdentitySha256']:
        return None                                    # another sampling grid: the 01 freshness rule decides
    z = np.load(_data_root.join(PAGE, p['arraysUrl']), allow_pickle=False)
    old = np.load(_abs(row['touchUrl'], row), allow_pickle=False)
    st = np.asarray(z['site_contact_state'], np.int8)
    sites = [str(x) for x in z['site_ids']]
    # layout: the site list itself (states are compared column by column) and 03's site_layout_sha when both sides
    # carry one; a changed layout means a full base recompute
    new_layout = str(z['site_layout_sha']) if 'site_layout_sha' in z.files else None
    old_layout = str(old['site_layout_sha']) if 'site_layout_sha' in old.files else None
    # a layout sha on only one side is a layout change too (the 03 block list is derived from the touch map / W)
    if (st.shape != old['state'].shape or sites != [str(x) for x in old['sites']] or new_layout != old_layout):
        return dict(reason='03 contact layout changed')
    times = np.asarray(old['times'], float)
    if len(z['source_times_s']) != len(times) or not np.allclose(z['source_times_s'], times, rtol=0, atol=1e-6):
        return dict(reason='03 contact is on another exposure grid')
    t = touch_from_arrays(z, times, {})
    known, grasp = t['known'], t['grasp']
    # contactFrames: 'any site touching' among known exposures -- the identity guard's first / last contact (2026-11-30)
    contact, contact_old = (st == 1).any(1) & known, (np.asarray(old['state']) == 1).any(1) & np.asarray(old['known'], bool)
    new3, old3 = three_state_arrays(t), {k: old[k] for k in THREE_STATE_KEYS if k in old.files}
    out = {k: int(v) for k, v in (('graspFrames', (grasp != old['grasp']).sum()), ('knownFrames', (known != old['known']).sum()),
                                  ('contactFrames', (contact != contact_old).sum()),
                                  ('siteStateFrames', (st != old['state']).any(1).sum())) if v}
    # three-state fields (03 touch-fast v7+): probabilities, unverified spans, onset / end windows
    for key, label in (('state_prob', 'stateProbFrames'), ('finger_state_prob', 'fingerStateProbFrames'),
                       ('unverified', 'unverifiedFrames')):
        a, b = new3.get(key), old3.get(key)
        if a is None and b is None:
            continue
        if a is None or b is None or np.shape(a) != np.shape(b):
            out[label] = len(times)
        else:
            d = np.abs(np.asarray(a, float) - np.asarray(b, float)) > 1e-6
            if d.any():
                out[label] = int(d.reshape(len(d), -1).any(1).sum())
    spans_new = {k: new3[k] for k in SPAN_KEYS if k in new3}
    spans_old = {k: old3[k] for k in SPAN_KEYS if k in old3}
    if set(spans_new) != set(spans_old) or any(np.shape(spans_new[k]) != np.shape(spans_old[k])
                                               or not np.array_equal(spans_new[k], spans_old[k]) for k in spans_new):
        out['contactSpans'] = 1
    return dict(out, reason='03 hand03_touch_fast contact changed since this base') if out else None


THREE_STATE_KEYS = ('state_prob', 'finger_state_prob', 'unverified', 'finger_names', 'span_finger',
                    'span_onset_window_s', 'span_end_window_s', 'span_certain')
SPAN_KEYS = ('span_finger', 'span_onset_window_s', 'span_end_window_s', 'span_certain')
REFRESH_ONLY = {'siteStateFrames', 'stateProbFrames', 'fingerStateProbFrames', 'unverifiedFrames', 'contactSpans'}


def refresh_only(changed):
    """True when a contact change (contact_changed) leaves grasp, known and the 'any site touching' mask identical
    frame by frame with the same site layout: only which sites touch, the 03 contact probabilities, the unverified
    spans or the onset / end windows changed. The base's masks, depth and identity guard read only grasp / known /
    any-contact, so they stay valid and only the contact port is rewritten (refresh_touch); readers of the per-site
    state and probabilities (pose measurement, S4 + touch v3, evidence) recompute."""
    return bool(changed) and set(changed) - {'reason'} <= REFRESH_ONLY and bool(set(changed) - {'reason'})


def refresh_touch(seg, work):
    """Contact-port-only refresh of the current base (no GPU): rewrite touch.npz from the current 03 into `work`,
    update touchUrl / touchSha256 / touch (03 arraysSha256), keep segmentation, depth and identity guard, and chain the
    old pointer in previousPointerSha256 and contactRefreshedFrom (readers of the site state treat it as changed).
    Refuses unless contact_changed(...) is refresh_only. Returns the pointer path."""
    import datetime
    from s02_seg_source import result_dir, replace_file
    import s4_pipeline as S
    target = result_dir(seg) / POINTER
    row = json.loads(target.read_text(encoding='utf8'))
    changed = contact_changed(seg, row)
    if not refresh_only(changed):
        raise ValueError(f'{seg}: contact change is not site-state only ({changed}); recompute the base')
    view, _ = S.load_view(seg)
    if view['deliverySha256'] != row.get('deliverySha256'):
        raise ValueError(f'{seg}: the base is from another 01 delivery; recompute the base')
    work = Path(work)
    work.mkdir(parents=True, exist_ok=False)
    touch = write_touch(view, work / 'touch.npz')
    if touch is None or touch.get('source') != 'hand03_touch_fast':
        raise ValueError(f'{seg}: no current 03 hand03_touch_fast contact to refresh from')
    old_sha = _sha(target)
    row.update(touchUrl=_rel(work / 'touch.npz'), touchSha256=_sha(work / 'touch.npz'), touch=touch,
               previousPointerSha256=(row.get('previousPointerSha256') or []) + [old_sha],
               contactRefreshedFrom=(row.get('contactRefreshedFrom') or []) + [old_sha],
               contactRefresh=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                                   changed=changed, from03=((row.get('touch') or {}).get('upstream') or {}).get('arraysSha256'),
                                   to03=(touch.get('upstream') or {}).get('arraysSha256'),
                                   note='contact port only; segmentation, depth and identity guard kept'))
    if 'dev' in _BASES:
        row['urlBase'] = 'dev'
    tmp = target.with_suffix('.tmp')
    tmp.write_text(json.dumps(row, ensure_ascii=False, default=float), encoding='utf8')
    replace_file(tmp, target)
    return target


def write_touch(view, path):
    """Contact port (one per segment, read by every 02 method): per exposure site state (1 / 0 / -1 unknown),
    grasp and known, from the configured source (contact_source())."""
    import workflow_02_seg as w
    from s4_touch import touch_states
    from s4_pipeline import touch_calibration
    times = np.array([f['time_s'] for f in view['frames']], float)
    src = contact_source()
    t, status = (touch_from_03(view) if src == 'hand03_touch_fast' else (None, 'not selected'))
    used = src
    if t is None:
        if src == 'hand03_touch_fast':
            raise ValueError(f"03 hand03_touch_fast for this segment is {status}: compute it first "
                             f"(or S02_CONTACT_SOURCE=glove_s4_rule for the 01 glove fallback)")
        t = touch_states(w._manifest(view['segment']), touch_calibration(view), times)
        used = 'glove_s4_rule'
    if t is None:
        return None
    extra = {}
    if t.get('anyContact') is not None:                # finger / region level (03 v3): additive arrays
        extra = dict(any_contact=t['anyContact'], finger_state=t['fingerState'])
        if t.get('regionState') is not None:
            extra.update(region_state=t['regionState'], region_names=np.array(t['regionNames']))
    if t.get('siteFinger') is not None:                # by-name grouping of the sites (any layout, 2026-11-30)
        extra['site_finger'] = np.array(t['siteFinger'])
    if t.get('siteLayoutSha'):
        extra['site_layout_sha'] = np.array(t['siteLayoutSha'])
    extra.update(three_state_arrays(t))
    np.savez(path, times=times, known=t['known'], grasp=t['grasp'], state=t['state'], counts=t['counts'],
             sites=np.array(t['sites']), info=json.dumps(t['info'], default=float), **extra)
    rule = ('03 hand03_touch_fast: per-site / per-finger contact from the 01 glove (03 touch map and thresholds)'
            if used == 'hand03_touch_fast' else
            's4_touch: 80 ms median, hysteresis enter 8 / leave 4 counts, dwell 100 ms, unknown on saturation / stale')
    tri = {}
    if t.get('stateProb') is not None:
        tri = dict(uncertainExposures=int((~np.asarray(t['known'], bool)).sum()),
                   carriedGraspExposures=int((np.asarray(t['grasp'], bool) & ~np.asarray(t['known'], bool)).sum()),
                   unverifiedExposures=int(np.asarray(t['unverified'], bool).sum()),
                   threeState='only 1 / 0 are hard; -1: known False, grasp carried; -1 run > 0.5 s in a hold = '
                              'unverified (no hold anchor); state_prob / finger_state_prob = 03 contact confidence')
    return dict(source=used, sites=len(t['sites']), knownExposures=int(t['known'].sum()),
                graspExposures=int((t['grasp'] & t['known']).sum()), rule=rule + '; grasp = thumb + another finger',
                upstream=t['info'] if used == 'hand03_touch_fast' else 'raw 01 glove + recording calibration baseline',
                **tri)


def three_state_arrays(t):
    """touch.npz arrays of the 03 three-state contact (empty for older 03 results and the glove fallback, whose
    touch.npz stays as before)."""
    if t.get('stateProb') is None:
        return {}
    out = dict(state_prob=np.asarray(t['stateProb'], np.float32), unverified=np.asarray(t['unverified'], bool),
               finger_names=np.array(t['fingerNames']))
    if t.get('fingerStateProb') is not None:
        out['finger_state_prob'] = np.asarray(t['fingerStateProb'], np.float32)
    sp = t.get('spans')
    if sp:
        out.update(span_finger=np.array(sp['finger'], dtype='<U8').reshape(-1),
                   span_onset_window_s=np.asarray(sp['onsetWindowS'], float).reshape(-1, 2),
                   span_end_window_s=np.asarray(sp['endWindowS'], float).reshape(-1, 2),
                   span_certain=np.asarray(sp['certain'], bool).reshape(-1))
    return out


def split_perceive_samples(samples, p0, timing):
    """Relabel the 'perceive' samples (S4 select + detect + segment run in one call) by the perceive timing:
    [p0, +select) select, [.., +detect) detect, after that segment."""
    a = p0 + float(timing.get('select') or 0.)
    b = a + float(timing.get('detect') or 0.)
    for s in samples:
        if s.get('stage') == 'perceive':
            s['stage'] = 'select' if s['t'] < a else 'detect' if s['t'] < b else 'segment'
    return samples


def run(seg, work, check=lambda: None):
    import s4_pipeline as S
    timing = {}
    t0 = time.perf_counter()
    view, model = S.load_view(seg, check)
    require_touch03(view)                      # before segmentation / depth: a missing 03 contact input fails fast
    work = Path(work)
    work.mkdir(parents=True, exist_ok=False)
    # diagnostics only (2026-12-01): GPU / CPU sampling during the GPU stages into <work>/resources.log; summary in
    # timingSeconds.resources (not part of any hashed field); fails soft without nvidia-smi
    from s02_resmon import ResourceMonitor
    mon = ResourceMonitor(work / 'resources.log')
    with mon:
        mon.stage('perceive')
        p0 = time.perf_counter() - mon.t0
        seg_dir = S.perceive(seg, work, view, model, timing, check)
        check()
        mon.stage('depth')
        t1 = time.perf_counter()
        timing['depth'] = S._run([S.PY['fpose'], '-u', VIEWER / 'compute' / 's02_depth_cache.py', '--clip', seg,
                                  '--segmentation', seg_dir, '--output', work / 'depth'], work / 'depth.log')
        mon.stage(None)
        t1 = time.perf_counter()
        touch = write_touch(view, work / 'touch.npz')
        timing['touch'] = time.perf_counter() - t1
        mon.stage('guard')
        guard = identity_guard(seg, work, seg_dir, touch, timing, check)
        mon.stage('exo')
        exo_masks(seg, view, work, seg_dir, timing, check)          # optional EXO view (when delivered; S02_EXO=0 disables)
    split_perceive_samples(mon.samples, p0, timing)
    timing['resources'] = mon.summary()
    timing['total'] = time.perf_counter() - t0
    return view, model, seg_dir, dict(touch or {}, identityGuard=guard) if touch else dict(identityGuard=guard), timing


def exo_enabled():
    """The base segments the optional EXO view when the delivery carries it (default on since 2026-12-01, user: EXO must
    be wired in and used; S02_EXO=0 switches it off). Without EXO in the delivery nothing changes. Freshness is not
    changed: a base computed without EXO stays current (exo_state judges only a recorded EXO)."""
    return os.environ.get('S02_EXO', '1') != '0'


def exo_masks(seg, view, work, seg_dir, timing, check=lambda: None):
    """Layer 1, optional EXO: SAM 2 cup / hand masks in the EXO video (compute/s02_exo_masks.py) into <work>/exo.
    Nothing happens without EXO in the delivery or with S02_EXO=0; the base output is then unchanged."""
    from s02_seg_source import exo_view
    if not exo_enabled() or exo_view(view) is None:
        return None
    import s4_pipeline as S
    out = Path(work) / 'exo'
    script = VIEWER / 'compute' / 's02_exo_masks.py'
    t = time.perf_counter()
    common = ['--clip', seg, '--output', out]
    S._run([S.PY['fpose'], '-u', script, *common, '--segmentation', seg_dir, '--depth', Path(work) / 'depth' / 'depth.npz',
            '--stage', 'prepare'], Path(work) / 'exo-prepare.log')
    check()
    S._run([S.PY['perception'], '-u', script, *common, '--stage', 'sam'], Path(work) / 'exo-sam.log')
    S._run([S.PY['fpose'], '-u', script, *common, '--stage', 'finalize'], Path(work) / 'exo-finalize.log')
    timing['exo'] = time.perf_counter() - t
    return out


def exo_use(view, work):
    """Freshness-neutral marker of the base output (2026-12-01): whether the delivery carried EXO, whether EXO was enabled
    and whether this base used it (EXO masks written), with the paired exposures. A base without the marker predates it."""
    from s02_seg_source import exo_view
    try:
        ev = exo_view(view)
    except (OSError, KeyError, ValueError):
        ev = None
    npz = Path(work) / 'exo' / 'exo-masks.npz'
    paired = rule = None
    if npz.is_file():
        summ = json.loads((Path(work) / 'exo' / 'exo-summary.json').read_text(encoding='utf8'))
        paired, rule = int(summ.get('paired') or 0), summ.get('promptRule')
    return dict(delivered=ev is not None, enabled=exo_enabled(), used=npz.is_file(), pairedExposures=paired,
                port=(ev or {}).get('port'), promptRule=rule)


def exo_pointer_fields(work):
    """Base pointer fields of the optional EXO masks ({} when they were not computed: pointer unchanged)."""
    out = Path(work) / 'exo'
    npz, summary = out / 'exo-masks.npz', out / 'exo-summary.json'
    if not npz.is_file():
        return {}
    s = json.loads(summary.read_text(encoding='utf8'))
    return dict(exoMasksUrl=_rel(npz), exoMasksSha256=_sha(npz),
                exo=dict(schema=s['schema'], port=s['exo'].get('port'), sha256=s['exo']['sha256'], role=s['exo']['role'], paired=s['paired'],
                         cupFrames=s['cupFrames'], handFrames=s['handFrames'], promptFrames=s['promptFrames'],
                         worldId=s['exo']['worldId'], interface='outputs/dev02-exo-20261130/INTERFACE.md'))


GUARD_WINDOW_PAD = 15                          # exposures of margin around the drift runs (on-demand re-segmentation)


def identity_guard(seg, work, seg_dir, touch, timing, check):
    """Hold-time identity guard (s02_identity_guard): drift runs -> SAM 2 re-prompt near the hand (re-segment that
    eye, recompute the depth), then mutual exclusion and 'lost' on exposures still drifting."""
    import s4_pipeline as S
    t = time.perf_counter()
    touch_path = work / 'touch.npz' if touch else None
    args = ['--clip', seg, '--segmentation', seg_dir, '--depth', work / 'depth' / 'depth.npz']
    if touch_path:
        args += ['--touch', touch_path]
    plan_log = work / 'guard-plan.log'
    S._run([S.PY['fpose'], '-u', VIEWER / 'compute' / 's02_identity_guard.py', *args, '--prompts', work / 'prompts.json',
            '--mode', 'plan'], plan_log)
    plan = json.loads(plan_log.read_text(encoding='utf8').strip().splitlines()[-1])
    if plan.get('reprompts'):
        # S02_GUARD_WINDOW=1 (dev A/B, default off): re-segment only the target, only over the drift runs + margin
        runs = plan.get('driftRuns') or []
        window = os.environ.get('S02_GUARD_WINDOW') == '1' and runs and ';'.join(f'{a},{b}' for a, b in runs)
        old_env = os.environ.get('S4_RESEG_RUNS')
        if window:
            os.environ['S4_RESEG_RUNS'] = window
            os.environ['S4_RESEG_PAD'] = str(GUARD_WINDOW_PAD)
        for e in (0, 1):
            if plan['reprompts'].get(str(e)):
                check()
                timing['guard_resegment'] = timing.get('guard_resegment', 0.) + S._run(
                    [S.PY['perception'], '-u', VIEWER / 'compute' / 's4_segment.py', '--prompts', work / 'prompts.json',
                     '--output', seg_dir, '--stage', 'sam', '--eye', str(e)], work / f'guard-segment-eye{e}.log')
        if window:
            if old_env is None:
                os.environ.pop('S4_RESEG_RUNS', None)
            else:
                os.environ['S4_RESEG_RUNS'] = old_env
        # on-demand guard: the depth is recomputed only where the target's ROI changed (S02_DEPTH_INCREMENTAL)
        old_inc = os.environ.get('S02_DEPTH_INCREMENTAL')
        if window:
            os.environ['S02_DEPTH_INCREMENTAL'] = '1'
        try:
            timing['guard_depth'] = S._run([S.PY['fpose'], '-u', VIEWER / 'compute' / 's02_depth_cache.py', '--clip', seg,
                                            '--segmentation', seg_dir, '--output', work / 'depth'], work / 'guard-depth.log')
        finally:
            if window:
                if old_inc is None:
                    os.environ.pop('S02_DEPTH_INCREMENTAL', None)
                else:
                    os.environ['S02_DEPTH_INCREMENTAL'] = old_inc
    apply_log = work / 'guard-apply.log'
    S._run([S.PY['fpose'], '-u', VIEWER / 'compute' / 's02_identity_guard.py', *args, '--mode', 'apply'], apply_log)
    out = json.loads(apply_log.read_text(encoding='utf8').strip().splitlines()[-1])
    out['plan'] = {k: plan.get(k) for k in ('driftRuns', 'driftExposures', 'reprompts')}
    timing['guard'] = time.perf_counter() - t
    return out


def publish(seg, view, model, seg_dir, touch, timing, work):
    import s4_pipeline as S
    from s02_seg_source import result_dir
    rel = _rel
    work = Path(work)
    depth = work / 'depth' / 'depth.npz'
    meta = json.loads(str(np.load(depth, allow_pickle=False)['meta']))
    identity = json.loads((Path(seg_dir) / 'identity.json').read_text(encoding='utf8'))
    pointer = dict(schema=SCHEMA, status='complete', clip=seg, methodId=METHOD, outputHz=30, solverVersion=VERSION,
                   layer='perception', samplingIdentitySha256=view['samplingIdentitySha256'], deliverySha256=view['deliverySha256'],
                   deliverySource=view.get('source'), frame='recording_world', worldId=view.get('worldId'), units='m',
                   recordedObjectId=view['objectId'], exposures=len(view['frames']),
                   # a directory (not a *Url file: the pointer check verifies files); its files are hashed together
                   segmentationDir=rel(seg_dir), segmentationSha256=_dir_sha(seg_dir, SEG_FILES),
                   segmentationReportUrl=rel(Path(seg_dir) / 'segmentation.json'),
                   segmentationReportSha256=_sha(Path(seg_dir) / 'segmentation.json'),
                   segmentationFiles=list(SEG_FILES),
                   depthUrl=rel(depth), depthSha256=_sha(depth), depth=meta,
                   touchUrl=rel(work / 'touch.npz') if (work / 'touch.npz').is_file() else None,
                   touchSha256=_sha(work / 'touch.npz') if (work / 'touch.npz').is_file() else None,
                   touch={k: v for k, v in (touch or {}).items() if k != 'identityGuard'} or None,
                   identityGuard=(touch or {}).get('identityGuard'),
                   targetIdentity=identity, objectModel=model.provenance,
                   runOptions=S.run_options(),                        # provenance only (not part of freshness)
                   **exo_pointer_fields(work),                         # optional EXO masks (only when computed)
                   exoUse=exo_use(view, work),                         # marker: delivered / enabled / used (not hashed)
                   **({'urlBase': 'dev'} if 'dev' in _BASES else {}),
                   produces=['targetIdentity', 'objectMasks', 'handMasks', 'distractorMasks', 'stereoDepth', 'contact'],
                   timingSeconds={k: (round(v, 1) if isinstance(v, (int, float)) else v) for k, v in timing.items()},
                   handInput='01 wrists only; contact from the configured contact source (no 03 hand fit)')
    target = result_dir(seg) / POINTER
    tmp = target.with_suffix('.tmp')
    tmp.write_text(json.dumps(pointer, ensure_ascii=False, default=float), encoding='utf8')
    from s02_seg_source import replace_file
    replace_file(tmp, target)
    return target


def load_base(seg, require_current=True):
    """The current layer-1 perception of a segment: dict(pointer, segmentationDir, depthPath, touchPath) with every
    part's sha256 checked; raises when missing, stale (other delivery) or changed."""
    import workflow_02_seg as w
    from s02_seg_source import result_dir
    path = result_dir(seg) / POINTER
    if not path.is_file():
        raise ValueError(f'{seg}: 02 共享感知（{METHOD}）尚未计算')
    p = json.loads(path.read_text(encoding='utf8'))
    if require_current and p.get('deliverySha256') != w._manifest(seg)['deliverySha256']:
        raise ValueError(f'{seg}: 02 共享感知来自旧的 01 交付，需要重算')
    seg_dir = _abs(p.get('segmentationDir') or p['segmentationUrl'], p)
    if _dir_sha(seg_dir, p['segmentationFiles']) != p['segmentationSha256']:
        raise ValueError(f'{seg}: 02 共享感知的分割文件已变化')
    depth = _abs(p['depthUrl'], p)
    if _sha(depth) != p['depthSha256']:
        raise ValueError(f'{seg}: 02 共享感知的深度文件已变化')
    touch = _abs(p['touchUrl'], p) if p.get('touchUrl') else None
    if touch is not None and _sha(touch) != p['touchSha256']:
        raise ValueError(f'{seg}: 02 共享感知的接触文件已变化')
    return dict(pointer=p, pointerPath=str(path), pointerSha256=_sha(path), segmentationDir=str(seg_dir),
                depthPath=str(depth), touchPath=str(touch) if touch else None)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--clip', required=True)
    ap.add_argument('--work', required=True)
    ap.add_argument('--publish', action='store_true')
    ap.add_argument('--refresh-touch', action='store_true',
                    help='contact-port-only refresh of the current base (site states changed only; no GPU)')
    a = ap.parse_args()
    if a.refresh_touch:
        print(json.dumps(dict(pointer=str(refresh_touch(a.clip, a.work)), refresh='contact port')), flush=True)
        sys.exit(0)
    view, model, seg_dir, touch, timing = run(a.clip, a.work)
    if a.publish:
        print(json.dumps(dict(pointer=str(publish(a.clip, view, model, seg_dir, touch, timing, a.work)))), flush=True)
    print(json.dumps(dict(timing={k: round(v, 1) if isinstance(v, (int, float)) else v for k, v in timing.items()},
                          touch=touch), default=str), flush=True)   # timing['resources'] is a dict (resource monitor)
