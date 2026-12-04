"""Per-frame wrist uncertainty from the wrist tags (01 delivery annotation `wristSigma`).

The tag->wrist offset of the wrist-tag profile is taken as exact (user, 2026-11-30: "the wrist point is right relative
to the calibration"); what remains is the error of locating the tag in the image and fitting its pose. A tag rotation
error moves the wrist by the lever arm, so per frame (selected tag, as 01 selects it):

    sigmaMm  = max(FLOOR_MM, K[view] * leverMm * reprojPx_eff / sidePx)       (wrist point position, 1 sigma)
    stereo:  sigmaMm = max(sigmaMm, stereoMm / sqrt(2))                          (left-eye vs right-eye wrist)
    disagree (two tags do not agree): sigmaMm = max(DISAGREE_FACTOR * sigmaMm, largest tag-pair translation difference)
    sigmaDeg = degrees(atan(sigmaMm / leverMm))                                  (the same tag rotation error)

K is fitted on recording 009 (tmp/wrist-v6-tag-residual.json, 86 frames): for every sampled tag the corners were
jittered by that frame's own residual, the pose refitted as 01 fits it and carried to the wrist (Monte Carlo); K is the
median of wristMm / (leverMm * cornerPx / sidePx): 4.9 stereo (43 frames), 4.4 mono (43). A mono 4-corner PnP absorbs
part of the corner noise (residual median 0.43 px vs 1.31 px stereo) and has the planar ambiguity (mono p90 61 mm),
so mono uses K_STEREO * MONO_FACTOR and at least MONO_MIN_PX of corner residual. With these, the 009 per-tag medians
are predicted 6.9 / 17.6 mm for tags 1 / 2 (stereo) against 6.7 / 21.0 mm measured; tags 3 / 4 have 1 / 10 samples.

Frames get sigmaMm = null with a reason when there is no wrist tag, the left image is unusable (imageQuality), or 01
delivered no wrist pose (stereo_fit_rejected). Other profiles use the same rule with their own tag sizes and levers.
The hand offset (fingers / palm relative to the wrist) is not in here: 03's hand model rates it.

Observations (corners re-detected on the delivery grid, read-only) live in <session>/derived/wrist-tag-observations.json.
"""
import json
import math
import os
from pathlib import Path

import numpy as np

SCHEMA = 'ego-01-wrist-sigma-v1'
OBS_SCHEMA = 'ego-wrist-tag-observations-v1'
OBS_FILE = 'derived/wrist-tag-observations.json'
VERSION = 'wrist-sigma-20261130'
K_STEREO = 4.9
K_MONO = 4.4                       # measured, reported only; mono uses K_STEREO * MONO_FACTOR (see above)
MONO_FACTOR = 1.5
MONO_MIN_PX = 1.0
REF_PX = dict(stereo=1.31, mono=1.0)   # used when the selected tag was not re-detected (reprojPx null)
FLOOR_MM = 2.0
DISAGREE_FACTOR = 3.0
WITH_WRIST = ('stereo_supported', 'single_marker_no_cross_check', 'cam1_monocular', 'consistent')


def layout_rows(layout):
    from ego_capture.marker_layout import validate_layout
    return {int(r['idx']): r for r in validate_layout(layout)['markers']}


def lever_mm(row):
    return float(np.linalg.norm(np.asarray(row['position_m'], float))) * 1000.


def layout_sha(layout):
    import hashlib
    return hashlib.sha256(json.dumps(layout, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


# ---------------------------------------------------------------- observations (image re-detection, read-only)

def observe_frames(session, want, layout, cal):
    """{leftDeviceNs: [{idx, view, reprojPx, stereoMm, sidePx}]} for grid frames want = [{device_ns, t_s,
    right_device_ns}] (time order). Native resolution, 01's detector, stereo fit and PnP."""
    import cv2
    from ego_capture.hand_openxr_tracking import FisheyeCamera, StereoGeometry, project_points
    from ego_capture.hevc_frames import decode_pairs, packet_index, stereo_pairs
    from ego_capture.marker_layout import detect_markers, marker_in_wrist
    from ego_capture import fiducial_registration as fid
    from ego_capture.world_frame import stereo_marker
    cam0 = FisheyeCamera.from_intrinsics('cam0', cal['reported']['/ego/camera/0/intrinsics'])
    cam1 = FisheyeCamera.from_intrinsics('cam1', cal['reported']['/ego/camera/1/intrinsics'])
    stereo = StereoGeometry.from_device_transform(cam0, cam1, cal['reported_transforms']['/ego/camera/1/extrinsics'])
    rows = layout_rows(layout)

    def wrist(R, t, idx):
        w = marker_in_wrist(rows[idx])
        m = np.eye(4); m[:3, :3] = np.asarray(w['matrix'], float).reshape(3, 3); m[:3, 3] = w['translation_m']
        p = np.eye(4); p[:3, :3] = R; p[:3, 3] = t
        return (p @ np.linalg.inv(m))[:3, 3]

    def pnp(c, cam, side):
        p = fid.marker_pose_cam(c, cam, side)
        return np.asarray(p['matrix'], float), np.asarray(p['translation_m'], float)

    _, packets = stereo_pairs(packet_index(session))
    out = {}
    for pair, left, right in decode_pairs(session, want, packets, native=True):
        key = str(pair['device_ns'])
        if left is None:
            out[key] = None
            continue
        gl = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        L = {d['idx']: d for d in detect_markers(gl, cam0, layout)['detected']}
        Rr = {}
        if right is not None:
            Rr = {d['idx']: d for d in detect_markers(cv2.cvtColor(right, cv2.COLOR_BGR2GRAY), cam1, layout)['detected']}
        tags = []
        for idx, d in L.items():
            side = float(d['side_m']); cl = np.asarray(d['corners_px'], float)
            side_px = float(np.mean(np.linalg.norm(cl - np.roll(cl, 1, axis=0), axis=1)))
            obj = fid.marker_object_points(side)
            row = dict(idx=int(idx), sidePx=round(side_px, 2), view='mono', reprojPx=None, stereoMm=None)
            fit = None
            if idx in Rr:
                cr = np.asarray(Rr[idx]['corners_px'], float)
                fit = stereo_marker(cl, cr, side, stereo)
                if fit is not None:
                    R, t = np.asarray(fit['matrix']), np.asarray(fit['translation_m'])
                    o = obj @ R.T + t
                    res = np.r_[np.linalg.norm(project_points(o, cam0) - cl, axis=1),
                                np.linalg.norm(project_points(stereo.to_cam1(o), cam1) - cr, axis=1)]
                    R1, t1 = pnp(cr, cam1, side); Rl, tl = pnp(cl, cam0, side)
                    wl = wrist(Rl, tl, idx)
                    wr = wrist(stereo.rotation @ R1, stereo.rotation @ t1 + stereo.translation, idx)
                    row.update(view='stereo', reprojPx=round(float(np.median(res)), 3),
                               stereoMm=round(float(np.linalg.norm(wl - wr)) * 1000, 2))
            if fit is None:
                R, t = pnp(cl, cam0, side)
                res = np.linalg.norm(project_points(obj @ R.T + t, cam0) - cl, axis=1)
                row['reprojPx'] = round(float(np.median(res)), 3)
            tags.append(row)
        out[key] = tags
    return out


def read_observations(session):
    try:
        return json.loads((Path(session) / OBS_FILE).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def ensure_observations(session, frames, layout, cal_path):
    """Observations of every given grid frame (re-detects the missing ones and writes the file). Returns the doc."""
    session = Path(session)
    # Head-stereo intrinsics / extrinsics of the recording's bound station profile, else the device-reported ones;
    # observations made under another profile are made again (a recording without a binding keeps its file).
    from ego_capture.head_stereo_profiles import effective_calibration, identity as head_stereo_identity
    cal, head_stereo = effective_calibration(json.loads(Path(cal_path).read_text(encoding='utf-8')), session.name)
    head_id = head_stereo_identity(head_stereo)
    doc = read_observations(session)
    lsha = layout_sha(layout)
    if (not doc or doc.get('schema') != OBS_SCHEMA or doc.get('layoutSha256') != lsha
            or doc.get('headStereoProfile') != head_id):
        doc = dict(schema=OBS_SCHEMA, layoutSha256=lsha, layout=layout, frames={},
                   note='wrist tags re-detected on delivery grid frames at native resolution (01 detector, stereo fit, '
                        'PnP); reprojPx = median corner residual of the fitted tag, stereoMm = wrist from the left-eye '
                        'PnP vs the right-eye PnP of the same tag')
        if head_id:
            doc['headStereoProfile'] = head_id
    have = doc['frames']
    want = [dict(device_ns=int(f['left_device_ns']), t_s=float(f['time_s']),
                 right_device_ns=int(f['right_device_ns']) if f.get('right_device_ns') else None)
            for f in frames if f.get('left_device_ns') is not None and str(f['left_device_ns']) not in have]
    if want:
        want.sort(key=lambda w: w['device_ns'])
        # decode_pairs streams one span; split at long jumps so separate segments are not decoded across the gap
        chunks, start = [], 0
        for i in range(1, len(want) + 1):
            if i == len(want) or want[i]['t_s'] - want[i - 1]['t_s'] > 5.:
                chunks.append(want[start:i]); start = i
        for chunk in chunks:
            have.update(observe_frames(session, chunk, layout, cal))
        path = session / OBS_FILE
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(doc, separators=(',', ':')), encoding='utf-8')
        os.replace(tmp, path)
    return doc


# ---------------------------------------------------------------- the per-frame sigma

def select_tag(tags, ids):
    """01's choice (world_frame.locate_wrists): binocular first, then the lowest residual, then the lowest id."""
    cand = [t for t in tags if t['idx'] in ids] if ids else []
    if not cand:
        return None
    return min(cand, key=lambda t: (t['view'] != 'stereo', t['reprojPx'] if t['reprojPx'] is not None else 1e9, t['idx']))


def frame_sigma(wrist, tags, rows, agreement, image_unusable):
    """One frame: the wristSigma entry. wrist = the delivery's handSamples.wrists[i]."""
    status = (wrist or {}).get('status')
    ids = [int(m['idx']) for m in (wrist or {}).get('markers') or []]
    entry = dict(sigmaMm=None, sigmaDeg=None, status=status)
    if image_unusable:
        return dict(entry, reason='image_unusable', imageUnusable=True)
    if status in (None, 'absent', 'no_marker'):
        return dict(entry, reason='no_marker')
    if status not in WITH_WRIST + ('disagree',):          # e.g. stereo_fit_rejected: 01 delivered no wrist pose
        return dict(entry, reason=status)
    if not ids:
        return dict(entry, reason='no_marker')
    stereo_ids = {int(m['idx']) for m in wrist.get('markers') or [] if m.get('stereo')}
    seen = select_tag(tags or [], ids)
    if seen is None:                                   # not re-detected: 01's own view, reference residual
        idx = min(ids, key=lambda i: (i not in stereo_ids, i))
        view = 'stereo' if idx in stereo_ids else 'mono'
        seen = dict(idx=idx, view=view, reprojPx=None, stereoMm=None, sidePx=None)
    row = rows.get(seen['idx'])
    if row is None:
        return dict(entry, reason='tag_not_in_layout', tagId=seen['idx'])
    side_mm = float(row['side_m']) * 1000.
    lever = lever_mm(row)
    view = seen['view']
    px = seen['reprojPx'] if seen['reprojPx'] is not None else REF_PX[view]
    side_px = seen.get('sidePx')
    if not side_px:                                    # unknown pixel size: no image evidence for the scale
        return dict(entry, reason='tag_not_redetected', tagId=seen['idx'], tagSizeMm=side_mm, view=view)
    if view == 'mono':
        px = max(px, MONO_MIN_PX)
        k = K_STEREO * MONO_FACTOR
    else:
        k = K_STEREO
    sigma = max(FLOOR_MM, k * lever * px / side_px)
    if view == 'stereo' and seen.get('stereoMm') is not None:
        sigma = max(sigma, seen['stereoMm'] / math.sqrt(2))
    disagree = status == 'disagree'
    if disagree:
        diff = max([a.get('translation_difference_m') or 0. for a in agreement or []], default=0.) * 1000.
        sigma = max(DISAGREE_FACTOR * sigma, diff)
    return dict(sigmaMm=round(sigma, 2), sigmaDeg=round(math.degrees(math.atan(sigma / lever)), 2), status=status,
                wristDelivered=status != 'disagree',
                components=dict(tagId=seen['idx'], tagSizeMm=side_mm, leverMm=round(lever, 1), view=view,
                                reprojPx=seen['reprojPx'], sidePx=side_px, stereoMm=seen.get('stereoMm'),
                                disagree=disagree, imageUnusable=False))


def delivery_wrist_sigma(manifest, session, *, project, observe=True):
    """The delivery's optional wristSigma block (per hand, per grid frame), or None (no wrist tags in this delivery)."""
    hs = (manifest.get('ports') or {}).get('handSamples') or {}
    wrists = hs.get('wrists') or []
    source = hs.get('wristSource')
    frames = (manifest.get('sampling') or {}).get('frames') or []
    if not wrists or not source or len(wrists) != len(frames):
        return None
    world_path = Path(project) / source
    if not world_path.is_file():
        return None
    world = json.loads(world_path.read_text(encoding='utf-8'))
    side = str(hs.get('side') or 'left').lower()
    layout = ((world.get('inputs') or {}).get('wristLayouts') or {}).get(side)
    if not layout:
        return None
    rows = layout_rows(layout)
    cal_path = Path(session) / 'calibration.json'
    obs = ensure_observations(session, frames, layout, cal_path) if observe else (read_observations(session) or {})
    seen = (obs or {}).get('frames') or {}
    by_ns = {str(f.get('leftDeviceNs')): f for f in world.get('frames') or []}
    bad = {r['index'] for r in (((manifest.get('imageQuality') or {}).get('unusableFrames') or {}).get('left') or [])}
    out = []
    for i, (frame, wrist) in enumerate(zip(frames, wrists)):
        key = str(frame.get('left_device_ns'))
        agreement = (((by_ns.get(key) or {}).get('wrists') or {}).get(side) or {}).get('markerAgreement')
        e = frame_sigma(wrist, seen.get(key), rows, agreement, i in bad)
        out.append(dict(leftDeviceNs=key, **e))
    vals = [e['sigmaMm'] for e in out if e['sigmaMm'] is not None]
    block = dict(schema=SCHEMA, version=VERSION, side=side, frame='wrist point (handSamples.wrists[].worldFromWrist)',
                 units=dict(sigmaMm='mm, 1 sigma', sigmaDeg='deg, 1 sigma'),
                 offsetError=dict(source='user_declared', valueMm=0.,
                                  note='tag->wrist offset taken as exact (user, 2026-11-30)'),
                 handOffset='not included: fingers / palm relative to the wrist are rated by 03',
                 model=dict(kStereo=K_STEREO, kMonoMeasured=K_MONO, monoFactor=MONO_FACTOR, monoMinPx=MONO_MIN_PX,
                            floorMm=FLOOR_MM, disagreeFactor=DISAGREE_FACTOR, referencePx=REF_PX,
                            fittedOn='recording recorded validation session, tmp/wrist-v6-tag-residual.json (86 frames)'),
                 observations=OBS_FILE, profile=hs.get('calibrationProfile'),
                 **({'headStereoProfile': obs['headStereoProfile']} if (obs or {}).get('headStereoProfile') else {}),
                 summary=dict(frames=len(out), withSigma=len(vals),
                              medianMm=round(float(np.median(vals)), 2) if vals else None,
                              p90Mm=round(float(np.percentile(vals, 90)), 2) if vals else None),
                 frames=out)
    from hashlib import sha256
    block['sha256'] = sha256(json.dumps({k: v for k, v in block.items() if k != 'sha256'}, sort_keys=True,
                                        separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    return {side: block}
