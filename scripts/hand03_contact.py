"""03 glove contact core (owner: 03): touch blocks derived from the bound glove map, the recording rest level, and the
contact rule shared by hand03_touch_fast and the 03 hand methods (hand03_touch). Reads only 01 data and the map / W.

Blocks ("sites", owner 2026-11-30). Every pressure cell of the bound glove map goes to exactly one block; nothing is
hard-coded to a cell, row or column:
  * segment: the MANO joint that dominates the skin weights of the MANO faces the cell lands on (01's W;
    viewer/hand03-mano-face-joints.json, exported from MANO_LEFT.pkl): finger joints 1 / 2 / 3 -> proximal / middle /
    distal phalanx, thumb 13 / 14 / 15 -> metacarpal / proximal / distal. A cell whose winning joint holds less than
    BOUNDARY_SHARE of its weight is listed as a boundary cell of its block.
  * face: the cell's position across its region (W cellUV u, thumb side -> little side, which follows the map's
    radialToUlnar direction): u < 1/4 radial, u > 3/4 ulnar, else front.
  * finger regions -> <finger>_<segment>_<face>; palm cells on a finger's proximal phalanx (thumb: metacarpal) ->
    <finger>_root; the other palm cells -> palm_<radial|ulnar>_<proximal|distal> by the halves of the palm's u / v.
  * uncovered: the finger segments with no cell (e.g. most of the proximal phalanx) are listed, not invented.
Each block carries its bone, the along-bone range and around-bone angle of its MANO faces (left reference pose of
01's hand mesh, capture-station/calibration/hand-mesh; a right map is measured through faceFromLeft) and its MANO faces with W weights.

Rest and noise (owner 2026-11-30): per cell, the median of the WHOLE recording's quiet receipts (the QUIET_FRAC of
receipts with the lowest whole-glove residual against the calibration rest grid); noise = 1.4826 x MAD there + 1 count.
A region / block amplitude = 80 ms centred median of the max over its cells of max(raw - rest, 0).

Contact (per finger region; detection inside the current segment, from its start):
  * enter = max(8, 0.12 x P95), exit = max(4, 0.06 x P95, 0.25 x the contact peak) of the recording's amplitude,
    100 ms dwell (hand03_touch_fast.hysteresis without its backtrack);
  * a finger already at or above enter at the segment start: amplitude is necessary (median of the first 0.3 s
    > 2 x enter), extent only supports (>= MIN_CELLS cells above rest + 4 noise, at least one not a cell already high
    at rest): both -> contact, amplitude only -> suspicious (both kept as contact from the segment start, verdict
    recorded), extent only or neither -> no contact at the start;
  * onset: walk back from the confirmation while the amplitude stays above max(4 x region noise, 3 % of the peak,
    the start level of a finger judged not in contact at the segment start), never before the segment start (its last
    receipt at / before the start); still above there -> onset = segment start, flagged at_segment_start;
  * confidence p (independent of the decision): z = amplitude / region rest noise; p = 0 at z <= 3, 0.5 at z = 6,
    1 at z >= 12, log-interpolated;
  * a block touches when its region touches and the block amplitude is at or above the region's enter level.
The palm keeps hand03_touch_fast's cell-count rule, with the recording rest / noise per cell.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VIEW = ROOT / 'outputs/toporetarget-human-pilot-20261026/viewer'
FACE_JOINTS = VIEW / 'hand03-mano-face-joints.json'
RIGHT_TEMPLATE = VIEW / 'hand03-mano-right-template.json'
VERSION = 'hand03-contact-1'
FINGER_REGIONS = ('thumb', 'index', 'middle', 'ring', 'little')
FACES = ('radial', 'front', 'ulnar')
SEGMENTS = dict(finger=('distal', 'middle', 'proximal'), thumb=('distal', 'proximal'))
BOUNDARY_SHARE = .65
QUIET_FRAC = .2      # quiet receipts: lowest whole-glove (finger regions) residual vs the calibration rest grid
NOISE_K = 4.
MIN_CELLS = 3
START_AMP_K = 2.
START_WINDOW_S = .3
ONSET_NOISE_K, ONSET_PEAK_FRAC = 4., .03
Z0, Z_HALF, Z1 = 3., 6., 12.
# Three-state output (owner 2026-11-30: 03 is upstream; no firm verdict where it is not sure):
#   1 certain contact: inside a contact whose peak >= SURE_Z sigma with >= MIN_CELLS cells over noise at the peak and
#     that lasts >= MIN_DUR_S, between its confirmation and the start of its fall (last sample >= half its 90th-percentile level);
#   0 certain no contact: amplitude <= NONE_Z sigma; -1 uncertain: everything else (onset / end windows, weak or short
#   contacts, a start judged suspicious, no data). Only 1 and 0 are meant as hard constraints downstream.
SURE_Z, NONE_Z, MIN_DUR_S, FALL_FRAC = 8., 3., .15, .5
RELAX_Z = 6.   # a finger contact overlapping another finger's certain contact is certain from 6 sigma (owner 2026-11-30)
NEAR_SATURATION_RAW = 250


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


# ----------------------------------------------------------------------------- blocks from the map
def _face_joint_table(surface_model):
    doc = json.loads(FACE_JOINTS.read_text(encoding='utf-8'))
    joint = np.asarray(doc['faceJoint'], int); share = np.asarray(doc['faceJointShare'], float)
    seg = {int(k): tuple(v) for k, v in doc['segmentOfJoint'].items()}
    to_left = None
    if 'right' in str(surface_model):
        perm = np.asarray(json.loads(RIGHT_TEMPLATE.read_text(encoding='utf-8'))['faceFromLeft'], int)
        to_left = np.empty_like(perm); to_left[perm] = np.arange(len(perm))     # right face -> left face
    return joint, share, seg, to_left, doc['sha256']


def _mano_geometry():
    import hand03_glove_map_read as gm
    m = gm.load_mano()
    v = np.asarray(m['vertices'], float); F = np.asarray(m['faces'], int)
    cen = v[F].mean(axis=1)
    nrm = np.cross(v[F[:, 1]] - v[F[:, 0]], v[F[:, 2]] - v[F[:, 0]])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    return dict(centre=cen, normal=nrm, part=np.asarray(m['facePart'], int), up=np.asarray(m['frame']['up'], float),
                palmar=np.asarray(m['frame']['palmar'], float), across=np.asarray(m['frame']['across'], float))


def layout(body, W):
    """Touch blocks of a glove map (see the module doc). Returns {blocks: [...], uncovered: {finger: [segments]},
    layoutSha256, faceJointsSha256, mapId, hand, surfaceModel}."""
    import hand03_glove_map_read as gm
    joint, jshare, seg_of_joint, to_left, fj_sha = _face_joint_table(body.get('surfaceModel'))
    geo = _mano_geometry()
    table = gm.cell_table(W)
    rows = []
    for c in table:
        if c['kind'] != 'pressure' or c['region'] not in FINGER_REGIONS + ('palm',):
            continue
        faces = [(int(f), float(w)) for f, w in c['faces']]
        left_faces = [(int(to_left[f]) if to_left is not None else f, w) for f, w in faces]
        acc = {}
        for f, w in left_faces:
            key = seg_of_joint[int(joint[f])]
            acc[key] = acc.get(key, 0.) + w
        best = max(acc, key=acc.get) if acc else ('palm', 'palm')
        share = acc[best] / max(sum(acc.values()), 1e-12) if acc else 0.
        u = None if c['u'] is None else (c['u'][0] + c['u'][1]) / 2
        v = None if c['v'] is None else (c['v'][0] + c['v'][1]) / 2
        rows.append(dict(region=c['region'], r=int(c['r']), c=int(c['c']), byte=int(c['byte']), faces=faces,
                         left_faces=left_faces, joint=best, share=share, u=u, v=v))
    groups = {}
    for x in rows:
        reg = x['region']
        if reg in FINGER_REGIONS:
            allowed = SEGMENTS['thumb' if reg == 'thumb' else 'finger']
            segm = x['joint'][1] if x['joint'][0] == reg and x['joint'][1] in allowed else (
                allowed[-1] if x['joint'][1] in ('proximal', 'metacarpal', 'palm') else allowed[0])
            face = 'radial' if x['u'] is not None and x['u'] < .25 else ('ulnar' if x['u'] is not None and x['u'] > .75 else 'front')
            key = (f'{reg}_{segm}_{face}', reg, reg, segm, face)
        else:   # palm region
            fj, sj = x['joint']
            if (fj in FINGER_REGIONS and fj != 'thumb' and sj == 'proximal') or (fj == 'thumb' and sj == 'metacarpal'):
                key = (f'{fj}_root', 'palm', fj, 'root', 'front')
            else:
                side = 'radial' if (x['u'] if x['u'] is not None else .5) < .5 else 'ulnar'
                part = 'proximal' if (x['v'] if x['v'] is not None else .5) < .5 else 'distal'
                key = (f'palm_{side}_{part}', 'palm', 'palm', part, side)
        groups.setdefault(key, []).append(x)
    order_f = {f: i for i, f in enumerate(FINGER_REGIONS + ('palm',))}
    order_s = {s: i for i, s in enumerate(('distal', 'middle', 'proximal', 'root'))}
    order_face = {f: i for i, f in enumerate(FACES)}

    def sort_key(k):
        bid, region, finger, segm, face = k
        return (region == 'palm' and finger == 'palm', order_f.get(finger, 9), order_s.get(segm, 9), order_face.get(face, 9))

    blocks = []
    for key in sorted(groups, key=sort_key):
        bid, region, finger, segm, face = key
        cells = sorted(groups[key], key=lambda x: (x['r'], x['c']))
        fw = {}
        for x in cells:
            for f, w in x['faces']:
                fw[f] = fw.get(f, 0.) + w
        total = sum(fw.values()) or 1.
        mano = sorted(((f, w / total) for f, w in fw.items()), key=lambda p: -p[1])
        lw = {}
        for x in cells:
            for f, w in x['left_faces']:
                lw[f] = lw.get(f, 0.) + w
        lf = np.array(list(lw), int); lwt = np.array([lw[f] for f in lf], float)
        along, around = _along_around(geo, joint, seg_of_joint, finger, segm, lf, lwt)
        blocks.append(dict(id=bid, region=region, finger=finger, segment=segm, face=face,
                           cells=[[x['r'], x['c']] for x in cells], bytes=[x['byte'] for x in cells],
                           boundaryCells=[[x['r'], x['c']] for x in cells if x['share'] < BOUNDARY_SHARE],
                           bone=f'{finger}.{segm}', alongRange=along, aroundDeg=around,
                           manoFaces=[[int(f), round(float(w), 5)] for f, w in mano]))
    uncovered = {}
    for f in FINGER_REGIONS:
        have = {b['segment'] for b in blocks if b['finger'] == f and b['region'] == f}
        uncovered[f] = [s for s in SEGMENTS['thumb' if f == 'thumb' else 'finger'] if s not in have] + (
            [] if any(b['id'] == f'{f}_root' for b in blocks) else ['root'])
    sha = _sha([[b['id'], b['cells']] for b in blocks] + [body.get('mapId'), fj_sha])
    return dict(version=VERSION, blocks=blocks, uncovered=uncovered, layoutSha256=sha, faceJointsSha256=fj_sha,
                mapId=body.get('mapId'), hand=body.get('hand'), surfaceModel=body.get('surfaceModel'),
                rule=dict(segment='dominant MANO skin joint of the W faces (finger 1/2/3 proximal/middle/distal; thumb '
                                  '13/14/15 metacarpal/proximal/distal)', face='W u < 1/4 radial, > 3/4 ulnar, else front',
                          boundaryShare=BOUNDARY_SHARE, palm='finger proximal (thumb metacarpal) cells -> <finger>_root, '
                                                             'others -> palm_<radial|ulnar>_<proximal|distal> by u / v halves'))


def _along_around(geo, joint, seg_of_joint, finger, segm, faces, weights):
    """(along range [lo, hi] within the bone, around angle deg: 0 = palmar, + towards the little side) of a block."""
    if not len(faces):
        return None, None
    cen, nrm = geo['centre'], geo['normal']
    if finger == 'palm' or segm == 'root':
        up = geo['up']
        palm = np.flatnonzero(geo['part'] == 5)
        pr = cen[palm] @ up; lo, hi = pr.min(), pr.max()
        x = (cen[faces] @ up - lo) / max(hi - lo, 1e-9)
        return [round(float(np.quantile(x, .1)), 3), round(float(np.quantile(x, .9)), 3)], 0.
    bone_faces = np.flatnonzero([seg_of_joint[int(j)] == (finger, segm) for j in joint])
    fi = FINGER_REGIONS.index(finger)
    X = cen[geo['part'] == fi]
    axis = np.linalg.svd(X - X.mean(0), full_matrices=False)[2][0]
    if axis @ geo['up'] < 0:
        axis = -axis
    pr = cen[bone_faces] @ axis if len(bone_faces) else cen[faces] @ axis
    lo, hi = pr.min(), pr.max()
    x = (cen[faces] @ axis - lo) / max(hi - lo, 1e-9)
    along = [round(float(np.clip(np.quantile(x, .1), 0, 1)), 3), round(float(np.clip(np.quantile(x, .9), 0, 1)), 3)]
    n = (nrm[faces] * weights[:, None]).sum(0)
    n -= axis * (n @ axis)
    pal = geo['palmar'] - axis * (geo['palmar'] @ axis)
    acr = geo['across'] - axis * (geo['across'] @ axis)
    ang = np.degrees(np.arctan2(n @ (acr / max(np.linalg.norm(acr), 1e-9)), n @ (pal / max(np.linalg.norm(pal), 1e-9))))
    return along, round(float(ang), 1)


# ----------------------------------------------------------------------------- recording rest
_REST = {}


def recording_rest(manifest, rest_grid, lay):
    """Per byte (6..465) rest level q and noise n from the whole recording's quiet receipts, which bytes were already
    high at rest, and per region / block the recording amplitude P95 and rest noise. Cached per recording."""
    import hand03_glove_inputs as gi
    entry = gi.field(manifest, 'touch.cells') if gi.has(manifest, 'touch.cells') else None
    rest_grid = np.asarray(rest_grid, float).ravel()
    key = ((entry or {}).get('sha256') or (entry or {}).get('path'), hashlib.sha256(rest_grid.tobytes()).hexdigest(),
           lay['layoutSha256'])
    if key in _REST:
        return _REST[key]
    if entry is not None:
        t, cells, valid, _ = gi.cells(manifest, -1e18, 1e18)
        t, raw = t[valid], cells[valid].astype(float); offsets = list(range(6, 466))
        source = 'touch.cells'
    else:
        t, raw, offsets, _ = gi.legacy_channels(manifest, -1e18, 1e18); raw = raw.astype(float)
        source = 'touch.legacyChannels'
    keep = np.r_[np.flatnonzero(np.diff(t) != 0), len(t) - 1]; t, raw = t[keep], raw[keep]
    col = {o: i for i, o in enumerate(offsets)}
    regions = _regions(lay)
    used = sorted({col[b] for name, bs in regions.items() if name in FINGER_REGIONS for b in bs if b in col})
    base = rest_grid[np.asarray(offsets) - 6]
    tot = np.maximum(raw[:, used] - base[used], 0).sum(1)
    quiet = tot <= np.quantile(tot, QUIET_FRAC)
    q = np.median(raw[quiet], 0); n = 1.4826 * np.median(np.abs(raw[quiet] - q), 0) + 1.
    high_at_rest = (q - base) > np.maximum(NOISE_K * n, 4.)
    from hand03_touch_fast import MEDIAN_S
    from scipy.ndimage import median_filter
    above = raw - q
    k = max(1, int(round(MEDIAN_S / max(float(np.median(np.diff(t))), 1e-3))) | 1)   # odd sample window ~ 80 ms

    def amp(bytes_):          # recording statistics only (P95, rest noise): fixed-sample median, ~80 ms
        c = [col[b] for b in bytes_ if b in col]
        return median_filter(np.maximum(above[:, c], 0).max(1), size=k, mode='nearest') if c else None
    region_p95, region_sigma, block_sigma = {}, {}, {}
    for name, bs in regions.items():
        a = amp(bs)
        if a is not None:
            region_p95[name] = float(np.quantile(a, .95))
            region_sigma[name] = 1.4826 * float(np.median(np.abs(a[quiet] - np.median(a[quiet])))) + 1.
    for b in lay['blocks']:
        a = amp(b['bytes'])
        if a is not None:
            block_sigma[b['id']] = 1.4826 * float(np.median(np.abs(a[quiet] - np.median(a[quiet])))) + 1.
    full_q = np.full(466, np.nan); full_n = np.full(466, np.nan); full_h = np.zeros(466, bool)
    full_q[offsets] = q; full_n[offsets] = n; full_h[offsets] = high_at_rest
    out = dict(q=full_q, n=full_n, highAtRest=full_h, regionP95=region_p95, regionSigma=region_sigma,
               blockSigma=block_sigma, source=source, receipts=int(len(t)), quietReceipts=int(quiet.sum()),
               spanS=[float(t[0]), float(t[-1])], quietFrac=QUIET_FRAC,
               restBaselineGridSha256=hashlib.sha256(rest_grid.tobytes()).hexdigest())
    _REST[key] = out
    return out


def _regions(lay):
    out = {}
    for b in lay['blocks']:
        out.setdefault(b['region'], []).extend(b['bytes'])
    return {k: sorted(set(v)) for k, v in out.items()}


# ----------------------------------------------------------------------------- confidence
def confidence(z):
    """p from z = amplitude / rest noise: 0 at z <= 3, 0.5 at z = 6, 1 at z >= 12, log-interpolated."""
    z = np.asarray(z, float)
    with np.errstate(divide='ignore', invalid='ignore'):
        lz = np.log(np.maximum(z, 1e-9))
        lo = .5 * (lz - np.log(Z0)) / np.log(Z_HALF / Z0)
        hi = .5 + .5 * (lz - np.log(Z_HALF)) / np.log(Z1 / Z_HALF)
    p = np.where(z <= Z0, 0., np.where(z <= Z_HALF, lo, np.where(z >= Z1, 1., hi)))
    return np.clip(np.nan_to_num(p), 0., 1.)


# ----------------------------------------------------------------------------- contact in one segment
def segment_contact(times, raw, offsets, rest, lay, interval, variant='v2'):
    """Contact on the receipts of one segment. times (n,) aligned receipt times, raw (n, C) bytes of `offsets`;
    receipts before interval[0] are dropped (detection starts at the segment start). Returns per receipt:
    dict(t, region {name: amp (n,), state (n,) int8 1/0/-1, p (n,), sat (n,) bool, has bool, enter, exit, sigma,
    verdict, spans [...]}, block {id: amp, state, p, sat, has}, palmOver (n,) int16).
    variant 'v3' (threshold-v3, offline trial 2026-11-30): exit = the fixed floor max(4, .06 P95) only (no 0.25 x peak),
    end window = [last sample >= enter, return to <= exit] (no 50 % contact-level rule), onset = per-block backtrack
    (block_onset) when earlier than the region backtrack."""
    from hand03_touch_fast import (DWELL_S, GAP_S, MEDIAN_S, PALM_MIN_CELLS, PALM_MIN_THRESHOLD, PALM_NOISE_K,
                                   RELEASE_FRAC, centred_median, count_hysteresis, hysteresis)
    t = np.asarray(times, float); raw = np.asarray(raw, float); offsets = [int(o) for o in offsets]
    keep = np.r_[np.flatnonzero(np.diff(t) != 0), len(t) - 1] if len(t) else np.zeros(0, int)
    t, raw = t[keep], raw[keep]
    i0 = max(int(np.searchsorted(t, interval[0] + 1e-9, side='right')) - 1, 0)   # last receipt at / before the start
    t, raw = t[i0:], raw[i0:]
    if len(t) < 2:
        raise ValueError('Fewer than two distinct 01 glove receipts in the segment')
    col = {o: i for i, o in enumerate(offsets)}
    q = rest['q'][offsets]; nn = rest['n'][offsets]; hi = rest['highAtRest'][offsets]
    above = raw - q[None, :]
    over = above > NOISE_K * nn[None, :]
    known = np.ones(len(t), bool)
    known[1:] &= np.diff(t) <= GAP_S
    regions = _regions(lay)
    out_r, out_b = {}, {}
    first = t < t[0] + START_WINDOW_S
    for name, bs in regions.items():
        c = [col[b] for b in bs if b in col]
        if not c:
            out_r[name] = dict(has=False); continue
        a = centred_median(t, np.maximum(above[:, c], 0).max(1), MEDIAN_S)
        sat = raw[:, c].max(1) >= NEAR_SATURATION_RAW
        sigma = rest['regionSigma'].get(name, 1.); p95 = rest['regionP95'].get(name, float(np.quantile(a, .95)))
        p = confidence(a / sigma)
        if name == 'palm':
            thr = np.maximum(PALM_MIN_THRESHOLD, PALM_NOISE_K * nn[c])
            cnt = (centred_median(t, above[:, c], MEDIAN_S) >= thr).sum(1).astype(np.int16)
            st = count_hysteresis(t, cnt >= PALM_MIN_CELLS, cnt >= PALM_MIN_CELLS)
            spans = _spans(t, st, None, a, sigma, None)
            tri = np.where(st == 1, 1, np.where(a <= NONE_Z * sigma, 0, -1)).astype(np.int8)
            for sp in spans:
                dur = float(t[sp['endIndex']] - t[sp['onsetIndex']])
                sp.update(onsetEarliestS=sp['onsetS'], onsetLatestS=sp['confirmS'], endEarliestS=sp['endS'], endLatestS=sp['endS'],
                          peakZ=round(sp['peak'] / sigma, 2), cellsAtPeak=int(cnt[sp['confirmIndex']:sp['endIndex'] + 1].max()),
                          durationS=round(dur, 3), certain=bool(dur >= MIN_DUR_S and sp['peak'] >= SURE_Z * sigma),
                          fallIndex=int(sp['endIndex']), relaxed=False)
                if not sp['certain']:
                    tri[sp['onsetIndex']:sp['endIndex'] + 1] = -1
            tri[~known] = -1
            out_r[name] = dict(has=True, amp=a, state=tri, decision=st, p=p, sat=sat, enter=float(np.median(thr)),
                               exit=float(np.median(thr)), sigma=sigma, p95=p95, verdict=None, spans=spans, cellsOver=cnt)
            continue
        enter = max(8., .12 * p95); exit_ = max(4., .06 * p95)
        st = hysteresis(t, a, known, enter, exit_, backtrack=False,
                        **({'release_frac': 0.} if variant in ('v3', 'v4') else {})).astype(np.int8)
        ext = centred_median(t, over[:, c].sum(1).astype(float), MEDIAN_S)
        extn = centred_median(t, (over[:, c] & ~hi[c][None, :]).sum(1).astype(float), MEDIAN_S)
        verdict = None
        if a[0] >= enter:
            ev_amp = float(np.median(a[first])) > START_AMP_K * enter
            ev_ext = float(np.median(ext[first])) >= MIN_CELLS and float(np.median(extn[first])) >= 1
            verdict = dict(amplitude=ev_amp, extent=ev_ext, value=float(np.median(a[first])),
                           cells=float(np.median(ext[first])), result='contact' if ev_amp and ev_ext else (
                               'suspicious' if ev_amp else 'none'))
            if verdict['result'] == 'none':
                st[:np.argmax(st != 1) if (st != 1).any() else len(st)] = 0 if st[0] == 1 else st[0]
            else:
                k, pk = 0, 0.
                while k < len(t) and known[k]:
                    pk = max(pk, a[k])
                    if a[k] <= max(exit_, RELEASE_FRAC * pk):
                        break
                    k += 1
                st[:k] = 1
        # a start level judged not contact is the floor the onset backtrack stops at
        floor = float(np.median(a[first])) if verdict and verdict['result'] == 'none' else 0.
        spans = _spans(t, st, verdict, a, sigma, (enter, exit_), floor)
        if variant == 'v4':
            blocks_here = []
            for b in lay['blocks']:
                cb = [col[x] for x in b['bytes'] if x in col]
                if b['region'] == name and cb:
                    blocks_here.append((b['id'], centred_median(t, np.maximum(above[:, cb], 0).max(1), MEDIAN_S),
                                        rest['blockSigma'].get(b['id'], 1.)))
            prev_end = 0
            for n_sp, sp in enumerate(spans):
                nxt = spans[n_sp + 1]['onsetIndex'] - 1 if n_sp + 1 < len(spans) else len(t) - 1
                if sp['flag'] == 'at_segment_start':
                    prev_end = sp['endIndex'] + 1; continue
                d = drive_blocks(t, blocks_here, prev_end, sp['onsetIndex'], sp['endIndex'], nxt, exit_, known)
                if d is None:
                    sp['v4'] = dict(blocks=[], cleanBlocks=[], offsetBlocks=[], note='no block rose by max(3 sigma, 8)')
                else:
                    o, e = d['onset'], d['end']
                    st[sp['onsetIndex']:sp['endIndex'] + 1] = 0
                    st[o:e + 1] = 1
                    sp.update(onsetIndex=int(o), onsetS=float(t[o]), endIndex=int(e), endS=float(t[e]),
                              confirmIndex=int(min(max(sp['confirmIndex'], d['confirm']), e)), confirmS=float(t[min(max(sp['confirmIndex'], d['confirm']), e)]),
                              v4=d['info'])
                prev_end = sp['endIndex'] + 1
        if variant == 'v3':
            # end: the region returns to near its own pre-contact level (median from the previous end to 0.15 s
            # before the onset) + the fixed exit, held DWELL_S; a standing glove offset does not keep a contact on
            prev_end = 0
            for sp in spans:
                cut = int(np.searchsorted(t, t[sp['onsetIndex']] - BLOCK_BASE_GAP_S, side='right'))
                pre = a[prev_end:cut]
                pre_level = float(np.median(pre)) if len(pre) else 0.
                thr_end = max(exit_, pre_level + exit_)
                k = sp['confirmIndex']; pend = None; new_end = None
                while k <= sp['endIndex']:
                    if a[k] <= thr_end:
                        pend = k if pend is None else pend
                        if t[k] - t[pend] >= DWELL_S:
                            new_end = pend; break
                    else:
                        pend = None
                    k += 1
                sp['preLevel'] = round(pre_level, 2); sp['endThreshold'] = round(thr_end, 2)
                if new_end is not None and new_end - 1 >= sp['confirmIndex']:
                    st[new_end:sp['endIndex'] + 1] = 0
                    sp.update(endIndex=int(new_end - 1), endS=float(t[new_end - 1]))
                prev_end = sp['endIndex'] + 1
            blocks_here = []
            for b in lay['blocks']:
                cb = [col[x] for x in b['bytes'] if x in col]
                if b['region'] == name and cb:
                    blocks_here.append((b['id'], centred_median(t, np.maximum(above[:, cb], 0).max(1), MEDIAN_S),
                                        rest['blockSigma'].get(b['id'], 1.)))
            prev_end = 0
            for sp in spans:
                if sp['flag'] != 'at_segment_start':
                    j, who = block_onset(t, blocks_here, prev_end, sp['onsetIndex'], sp['endIndex'])
                    if j is not None and j < sp['onsetIndex']:
                        sp.update(onsetIndex=int(j), onsetS=float(t[j]), onsetBlock=who, regionOnsetS=sp['onsetS'])
                prev_end = sp['endIndex'] + 1
        tri = np.where(a <= NONE_Z * sigma, 0, -1).astype(np.int8)
        for sp in spans:
            i, e, o = sp['confirmIndex'], sp['endIndex'], sp['onsetIndex']
            k = i + int(np.argmax(a[i:e + 1]))
            level = float(np.quantile(a[i:e + 1], .9))      # robust contact level (a short saturation spike does not count)
            if variant in ('v3', 'v4'):      # end window starts where the final falling edge starts (walk back up the fall)
                fall, ties = e + 1 if e + 1 < len(a) else e, 0
                while fall - 1 > i and a[fall - 1] >= a[fall]:
                    ties = ties + 1 if a[fall - 1] == a[fall] else 0
                    if ties > BLOCK_EDGE_TIES:
                        break
                    fall -= 1
                fall = min(fall, e)
                if variant == 'v4' and 'offsetEndEarliest' in sp.get('v4', {}):
                    fall = max(i, min(fall, int(sp['v4']['offsetEndEarliest'])))
            else:
                fall = k + int(np.flatnonzero(a[k:e + 1] >= FALL_FRAC * level)[-1])
            dur = float(t[e] - t[o])
            v4 = sp.get('v4') if variant == 'v4' else None
            sp.update(onsetEarliestS=float(t[v4['onsetEarliest']] if v4 and 'onsetEarliest' in v4 else t[o]),
                      onsetLatestS=float(t[i]), endEarliestS=float(t[fall]),
                      endLatestS=float(t[v4['endLatest']] if v4 and 'endLatest' in v4 else t[e]),
                      peakZ=round(sp['peak'] / sigma, 2), cellsAtPeak=int(ext[k]), durationS=round(dur, 3), fallIndex=int(fall),
                      relaxed=False)
            certain = (sp['peak'] >= SURE_Z * sigma and ext[k] >= MIN_CELLS and dur >= MIN_DUR_S
                       and sp['verdict'] != 'suspicious')
            if v4 is not None and not v4.get('cleanBlocks'):
                certain = False      # only offset blocks (or none) decided this contact: uncertain (-1), not dropped
            sp['certain'] = bool(certain)
            tri[o:e + 1] = np.where(a[o:e + 1] <= NONE_Z * sigma, 0, -1)
            if certain:
                tri[(i if sp['flag'] != 'at_segment_start' else 0):fall + 1] = 1
        tri[~known] = -1
        out_r[name] = dict(has=True, amp=a, state=tri, decision=st, p=p, sat=sat, enter=enter, exit=exit_, sigma=sigma,
                           p95=p95, verdict=verdict, spans=spans, cellsOver=ext.astype(np.int16))
    # a finger contact that overlaps another finger's certain contact is certain from RELAX_Z sigma
    fingers = [r for r in FINGER_REGIONS if out_r.get(r, {}).get('has')]
    certain_core = {r: out_r[r]['state'] == 1 for r in fingers}
    for r in fingers:
        x = out_r[r]
        for sp in x['spans']:
            if sp['certain'] or sp['verdict'] == 'suspicious' or sp['peakZ'] < RELAX_Z or sp['cellsAtPeak'] < MIN_CELLS \
                    or sp['durationS'] < MIN_DUR_S:
                continue
            i, f = sp['confirmIndex'], sp['fallIndex']
            if any(certain_core[o][i:f + 1].any() for o in fingers if o != r):
                sp['certain'] = sp['relaxed'] = True
                x['state'][(i if sp['flag'] != 'at_segment_start' else 0):f + 1] = 1
    for b in lay['blocks']:
        c = [col[x] for x in b['bytes'] if x in col]
        parent = out_r.get(b['region'], {})
        if not c or not parent.get('has'):
            out_b[b['id']] = dict(has=False); continue
        a = centred_median(t, np.maximum(above[:, c], 0).max(1), MEDIAN_S)
        sigma = rest['blockSigma'].get(b['id'], 1.)
        ps = parent['state']
        st = np.where((ps == 0) | (a <= NONE_Z * sigma), 0,
                      np.where((ps == 1) & (a >= max(parent['enter'], NONE_Z * sigma)), 1, -1)).astype(np.int8)
        out_b[b['id']] = dict(has=True, amp=a, state=st, p=confidence(a / sigma), sat=raw[:, c].max(1) >= NEAR_SATURATION_RAW,
                              sigma=sigma)
    return dict(t=t, region=out_r, block=out_b, known=known)


BLOCK_BASE_GAP_S = .15     # v3: a block's own pre-contact level = median from the previous span end to 0.15 s before
BLOCK_RISE_K = 3.          # the region onset; the block's rise = first sample >= that level + 3 sigma (block noise);
BLOCK_BACK_MAX_S = .5      # walk back along the rise (non-increasing going back, above the level), at most 0.5 s;
BLOCK_EDGE_TIES = 2        # at most 2 equal samples in a row on the way back.


def block_onset(t, blocks, lo, region_onset, end):
    """v3 per-block onset backtrack: (index, block id) of the earliest steady rise of any block of the region, or
    (None, None). blocks: [(id, amp (n,), sigma)]; lo: first index after the previous contact (or the segment start)."""
    cut = int(np.searchsorted(t, t[region_onset] - BLOCK_BASE_GAP_S, side='right'))
    best, who = None, None
    for bid, a, sigma in blocks:
        pre = a[lo:max(cut, lo + 1)]
        base = float(np.median(pre)) if len(pre) else float(a[lo])
        k = np.flatnonzero(a[lo:end + 1] >= base + BLOCK_RISE_K * sigma)
        if not len(k):
            continue
        j = lo + int(k[0]); first = j; ties = 0
        while j - 1 >= lo and a[j - 1] > base and a[j - 1] <= a[j] and t[first] - t[j - 1] <= BLOCK_BACK_MAX_S:
            ties = ties + 1 if a[j - 1] == a[j] else 0
            if ties > BLOCK_EDGE_TIES:     # a flat run is not a rise (at most 2 equal samples, as the v2 rising edge)
                break
            j -= 1
        if best is None or j < best:
            best, who = j, bid
    return best, who


BLOCK_MIN_RISE = 8.        # v4: a block takes part when it rises >= max(3 sigma, 8 counts) above its pre-contact level
DROP_WINDOW_S = .4         # v4: a steep drop = a fall of >= max(3 sigma, 8) within 0.4 s


def _block_end(t, a, pre, sigma, exit_, peak_i, hi, known):
    """(end index, 'clean' | 'offset' | 'open') of one block after its peak: clean = back to <= pre + exit (held
    DWELL_S), offset = the bottom of its last steep drop before it settles on a new plateau, open = neither by hi."""
    from hand03_touch_fast import DWELL_S
    thr = pre + exit_
    pend = None
    for k in range(peak_i, hi + 1):
        if not known[k]:
            pend = None; continue
        if a[k] <= thr:
            pend = k if pend is None else pend
            if t[k] - t[pend] >= DWELL_S:
                return max(pend - 1, peak_i), 'clean'
        else:
            pend = None
    drop = max(BLOCK_RISE_K * sigma, BLOCK_MIN_RISE)
    w = max(1, int(round(DROP_WINDOW_S / max(float(np.median(np.diff(t))), 1e-3))))
    hit = [k for k in range(peak_i + 1, hi + 1) if float(a[max(peak_i, k - w):k].max()) - a[k] >= drop]
    if not hit:
        return hi, 'open'
    hits = set(hit); j = hit[-1]
    while j - 1 in hits:                 # back to the first sample of the last run of drop hits (where it falls)
        j -= 1
    while j + 1 <= hi and a[j + 1] < a[j]:           # down to the bottom of that drop (the plateau starts there)
        j += 1
    return j, 'offset'


def drive_blocks(t, blocks, lo, o, e, hi, exit_, known):
    """v4 (touch only, owner 2026-11-30): onset / end of one region contact from its blocks.
    Each block against its own pre-contact level (median from lo to 0.15 s before the region onset): it takes part
    when it rises >= max(3 sigma, 8 counts); its onset = the walk back along that rise (block_onset rules); its end =
    _block_end. Clean blocks (back to their pre-contact level) set onset / end; offset blocks (settle on a new plateau)
    only widen the windows; with no clean block the offset blocks set them (the caller marks the contact uncertain).
    Returns dict(onset, confirm, end, info) or None."""
    cut = int(np.searchsorted(t, t[o] - BLOCK_BASE_GAP_S, side='right'))
    rows = []
    for bid, a, sigma in blocks:
        pre_a = a[lo:max(cut, lo + 1)]
        pre = float(np.median(pre_a)) if len(pre_a) else float(a[lo])
        need = pre + max(BLOCK_RISE_K * sigma, BLOCK_MIN_RISE)
        k = np.flatnonzero(a[lo:e + 1] >= need)
        if not len(k):
            continue
        first = lo + int(k[0]); j = first; ties = 0
        while j - 1 >= lo and a[j - 1] > pre and a[j - 1] <= a[j] and t[first] - t[j - 1] <= BLOCK_BACK_MAX_S:
            ties = ties + 1 if a[j - 1] == a[j] else 0
            if ties > BLOCK_EDGE_TIES:
                break
            j -= 1
        peak_i = first + int(np.argmax(a[first:hi + 1]))
        end_i, kind = _block_end(t, a, pre, sigma, exit_, peak_i, hi, known)
        rows.append(dict(id=bid, pre=round(pre, 2), onset=j, cross=first, peak=peak_i, end=end_i, kind=kind,
                         rise=round(float(a[peak_i]) - pre, 1)))
    if not rows:
        return None
    clean = [r for r in rows if r['kind'] == 'clean']
    lead = clean or rows
    onset = min(r['onset'] for r in lead); end = max(r['end'] for r in lead)
    info = dict(blocks=[dict(r, onsetS=float(t[r['onset']]), endS=float(t[r['end']])) for r in rows],
                cleanBlocks=[r['id'] for r in clean], offsetBlocks=[r['id'] for r in rows if r['kind'] != 'clean'],
                onsetEarliest=int(min(r['onset'] for r in rows)), endLatest=int(max(r['end'] for r in rows)),
                decidedBy='clean' if clean else 'offset')
    # offset blocks only widen the end window (an early end of one clean block is contact moving, not uncertainty)
    info['offsetEndEarliest'] = int(min([r['end'] for r in rows if r['kind'] != 'clean'] + [end]))
    return dict(onset=onset, confirm=min(r['cross'] for r in lead), end=end, info=info)


def _spans(t, st, verdict, a, sigma, thr, floor=0.):
    """Contact runs with onset backtracking (never before the first receipt = the segment start)."""
    out = []; i = 0; n = len(st)
    while i < n:
        if st[i] == 1:
            e = i
            while e < n and st[e] == 1:
                e += 1
            peak = float(a[i:e].max()); low = max(ONSET_NOISE_K * sigma, ONSET_PEAK_FRAC * peak, floor)
            if i == 0:
                onset, flag = 0, 'at_segment_start'
            else:
                j = i
                while j - 1 >= 0 and st[j - 1] != 1 and a[j - 1] > low:
                    j -= 1
                onset, flag = j, ('at_segment_start' if j == 0 else 'rising_edge')
            out.append(dict(onsetIndex=int(onset), confirmIndex=int(i), endIndex=int(e - 1), onsetS=float(t[onset]),
                            confirmS=float(t[i]), endS=float(t[e - 1]), flag=flag, peak=peak,
                            verdict=(verdict or {}).get('result') if i == 0 else None))
            i = e
        else:
            i += 1
    return out


def at_frames(t, frame_times, max_age):
    """(index into the receipts, valid) for each frame: latest receipt at or before it, at most max_age old."""
    q = np.asarray(frame_times, float)
    idx = np.searchsorted(t, q, side='right') - 1
    safe = np.clip(idx, 0, len(t) - 1)
    return safe, (idx >= 0) & (q - t[safe] <= max_age)


def rules():
    return dict(version=VERSION, rest=f'per cell: median of the whole recording\'s quiet receipts (lowest {QUIET_FRAC:g} of the '
                                     'whole-glove residual vs the calibration rest grid); noise = 1.4826 MAD + 1',
                amplitude='80 ms centred median of max over the cells of max(raw - rest, 0)',
                enter='max(8, 0.12 x recording P95)', exit='max(4, 0.06 x recording P95, 0.25 x contact peak)', dwellS=.1,
                detection='inside the current segment, from its start',
                startHigh=f'amplitude necessary (median first {START_WINDOW_S:g} s > {START_AMP_K:g} x enter); extent supports '
                          f'(>= {MIN_CELLS} cells above rest + {NOISE_K:g} noise, >= 1 not high at rest): both contact, '
                          'amplitude only suspicious, else no contact at the start',
                onset=f'walk back while amplitude > max({ONSET_NOISE_K:g} x region noise, {ONSET_PEAK_FRAC:g} x peak), not before '
                      'the segment start; still above there -> onset = segment start, flag at_segment_start',
                confidence=f'z = amplitude / region rest noise; p 0 at z <= {Z0:g}, 0.5 at {Z_HALF:g}, 1 at >= {Z1:g}, log-interpolated; '
                           'independent of the contact decision',
                states=f'1 certain contact (peak >= {SURE_Z:g} sigma, or >= {RELAX_Z:g} sigma while another finger is certainly in contact; '
                       f'>= {MIN_CELLS} cells, >= {MIN_DUR_S:g} s; palm: its cell-count rule, >= {MIN_DUR_S:g} s and >= {SURE_Z:g} sigma; from confirmation to the start of '
                       f'the fall, last sample >= {FALL_FRAC:g} x the contact 90th percentile), 0 certain none (<= {NONE_Z:g} sigma), -1 uncertain (onset / end '
                       'windows, weak or short contacts, suspicious start, no data); only 1 and 0 are hard constraints',
                spans='onset window [onsetEarliestS, onsetLatestS], end window [endEarliestS, endLatestS]',
                block='1 when the region is 1 and the block amplitude >= max(region enter, 3 block sigma); 0 when the region is 0 or the '
                      'block amplitude <= 3 block sigma; else -1', palm='hand03_touch_fast cell-count rule, recording rest / noise')


# ----------------------------------------------------------------------------- pluggable contact methods
DEFAULT_METHOD = 'threshold-v4'   # owner 2026-11-30: touch-only driving-block onset / end (was threshold-v2)


def segment_contact_hmm(times, raw, offsets, rest, lay, interval, hand=None, bend=None, emissions=None, features_only=False):
    """Method 'hmm-v1' (hand03_contact_hmm): per-receipt contact probability from SNR (bend removed), finger-pad patch
    area and finger closure stop; state 1 / 0 / -1 at p >= 0.8 / <= 0.2 / between. Same return shape as
    segment_contact. hand = dict(t (m,), flex (m, 5, 3)) from 03 tip_ik (None: no bend removal, no stop feature);
    bend = hand03_contact_hmm.fit_bend(...) (None: no bend removal)."""
    import hand03_contact_hmm as hm
    from hand03_touch_fast import GAP_S, MEDIAN_S, centred_median
    t = np.asarray(times, float); raw = np.asarray(raw, float); offsets = [int(o) for o in offsets]
    keep = np.r_[np.flatnonzero(np.diff(t) != 0), len(t) - 1] if len(t) else np.zeros(0, int)
    t, raw = t[keep], raw[keep]
    i0 = max(int(np.searchsorted(t, interval[0] + 1e-9, side='right')) - 1, 0)
    t, raw = t[i0:], raw[i0:]
    if len(t) < 2:
        raise ValueError('Fewer than two distinct 01 glove receipts in the segment')
    col = {o: i for i, o in enumerate(offsets)}
    q = rest['q'][offsets]; nn = rest['n'][offsets]
    flex = hm.flex_at(t, np.asarray(hand['t'], float), np.asarray(hand['flex'], float)) if hand else np.full((len(t), 5, 3), np.nan)
    above = raw - q[None, :]
    if bend:
        above = hm.remove_bend(above, offsets, flex, bend)
    over = above > NOISE_K * nn[None, :]
    known = np.ones(len(t), bool); known[1:] &= np.diff(t) <= GAP_S
    pad = {}
    for b in lay['blocks']:
        seg_ok = hm.PAD_SEGMENTS['thumb' if b['finger'] == 'thumb' else 'finger']
        if b['region'] == b['finger'] and b['face'] == 'front' and b['segment'] in seg_ok:
            pad.setdefault(b['region'], []).extend(b['bytes'])
    out_r, out_b = {}, {}
    regions = _regions(lay)

    def run(bytes_, sigma, area_bytes, finger, kind='region'):
        c = [col[x] for x in bytes_ if x in col]
        if not c:
            return None
        a = centred_median(t, np.maximum(above[:, c], 0).max(1), MEDIAN_S)
        ab = [x for x in area_bytes if x in col]
        if ab:
            rc = np.array([[(x - 6) // 20, (x - 6) % 20] for x in ab])
            area = centred_median(t, hm.largest_patch(over[:, [col[x] for x in ab]], rc).astype(float), MEDIAN_S)
        else:
            area = np.zeros(len(t))
        fi = hm.FINGER_INDEX.get(finger)
        stop = hm.closure_speed(t, flex[:, fi]) if fi is not None and np.isfinite(flex[:, fi]).any() else np.full(len(t), np.nan)
        z = a / sigma
        l = (hm.llr_fitted(z, area, stop, emissions[kind]) if emissions else
             hm.llr(z, area, np.where(np.isfinite(stop), stop, np.nan)))
        p = hm.posterior(t, l, known)
        return dict(amp=a, z=z, area=area, stop=stop, p=p, state=hm.tri_state(p, known),
                    sat=raw[:, c].max(1) >= NEAR_SATURATION_RAW)
    for name, bs in regions.items():
        sigma = rest['regionSigma'].get(name, 1.)
        r = run(bs, sigma, pad.get(name, bs) if name != 'palm' else bs, name if name != 'palm' else None)
        if r is None:
            out_r[name] = dict(has=False); continue
        sp = []
        for s in hm.spans(t, r['p'], known):
            o = int(np.searchsorted(t, s['onsetEarliestS'])); i = int(np.searchsorted(t, s['onsetLatestS']))
            e = int(np.searchsorted(t, s['endLatestS']))
            at_start = o == 0 and r['p'][0] > hm.P_LO
            peak = float(r['amp'][i:e + 1].max()) if e >= i else float(r['amp'][i])
            sp.append(dict(s, onsetIndex=o, confirmIndex=i, endIndex=e, onsetS=s['onsetEarliestS'], confirmS=s['onsetLatestS'],
                           endS=s['endLatestS'], flag='at_segment_start' if at_start else 'rising_edge', verdict=None,
                           peak=peak, peakZ=round(peak / sigma, 2), cellsAtPeak=int(r['area'][i:e + 1].max()) if e >= i else 0,
                           certain=True))
        p95 = rest['regionP95'].get(name, float(np.quantile(r['amp'], .95)))
        out_r[name] = dict(has=True, amp=r['amp'], state=r['state'], p=r['p'], sat=r['sat'], enter=max(8., .12 * p95),
                           exit=max(4., .06 * p95), sigma=sigma, p95=p95, verdict=None, spans=sp,
                           cellsOver=r['area'].astype(np.int16), z=r['z'], stop=r['stop'])
    for b in lay['blocks']:
        r = run(b['bytes'], rest['blockSigma'].get(b['id'], 1.), b['bytes'], b['finger'] if b['finger'] != 'palm' else None,
                kind='block')
        out_b[b['id']] = dict(has=False) if r is None else dict(has=True, amp=r['amp'], state=r['state'], p=r['p'], sat=r['sat'],
                                                                sigma=rest['blockSigma'].get(b['id'], 1.), z=r['z'],
                                                                area=r['area'], stop=r['stop'])
    return dict(t=t, region=out_r, block=out_b, known=known, method='hmm-v1')


def segment_contact_v3(times, raw, offsets, rest, lay, interval):
    """threshold-v3 (offline trial, not published): segment_contact with variant='v3'."""
    out = segment_contact(times, raw, offsets, rest, lay, interval, variant='v3')
    out['method'] = 'threshold-v3'
    return out


def segment_contact_v4(times, raw, offsets, rest, lay, interval):
    """threshold-v4 (offline trial, not published): touch-only driving-block onset / end (drive_blocks)."""
    out = segment_contact(times, raw, offsets, rest, lay, interval, variant='v4')
    out['method'] = 'threshold-v4'
    return out


METHODS = {'threshold-v2': segment_contact, 'threshold-v3': segment_contact_v3, 'threshold-v4': segment_contact_v4,
           'hmm-v1': segment_contact_hmm}


def contact(method, times, raw, offsets, rest, lay, interval, **extra):
    """The pluggable contact entry: METHODS[method](...) with the same return shape for every method."""
    if method not in METHODS:
        raise ValueError(f'unknown 03 contact method {method!r} (known: {sorted(METHODS)})')
    if method in ('threshold-v2', 'threshold-v3', 'threshold-v4'):
        return METHODS[method](times, raw, offsets, rest, lay, interval)
    return METHODS[method](times, raw, offsets, rest, lay, interval, **extra)
