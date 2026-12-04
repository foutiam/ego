"""01 fused wrist: head stereo (handSamples.wrists + wristSigma) and the fixed EXO camera (exo wrist observations),
per hand, per grid frame, in the delivery world. 03 reads only this result (delivery annotation fusedWrists).

Sources per frame
  stereo  handSamples.wrists[i].worldFromWrist with its wristSigma sigma. Not a source on disagree frames (01 gives
          no wrist there), on frames without a sigma, or on imageQuality-unusable left images.
  exo     the nearest EXO frame within +-33 ms (host clock) with a measured wrist (exo-wrist-observations.json).
Rule
  one source             -> that source (stereo_only / exo_only)
  both, |d| <= 3 * S     -> fused_ivw: position = inverse-variance weighted mean (w = 1 / sigmaMm^2),
                            sigmaMm = 1 / sqrt(sum w); orientation = weighted quaternion mean (w = 1 / sigmaDeg^2,
                            sign-aligned, normalised - stable for the small angles of agreeing sources),
                            sigmaDeg = 1 / sqrt(sum 1 / sigmaDeg^2)
  both, |d| >  3 * S     -> conflict: the source with the smaller sigma, sigmaMm = max(its sigma, |d|) (and sigmaDeg
                            scaled by the same factor); method = <that>_only, conflict = true
  S = sqrt(sigma_stereo^2 + sigma_exo^2), d = stereo origin - exo origin.
EXO clock without a QR model (clockMode station_default / host_source_pts_uncorrected, e.g. 008): the EXO time already
carries the station latency (exo_wrists); its remaining time uncertainty sigma_t (station sigmaMs, >= 30 ms) is turned
into a position error sigmaClockMm = |wrist speed| * sigma_t and added in quadrature to the EXO sigma (the angle sigma
is scaled by the same factor). Speed: the EXO wrist's own neighbours (<= 0.2 s), else the stereo wrist's, else the
recording median EXO speed. EXO rows with a QR clock (009) are untouched.
Poses use the {origin, axes} convention of the recorder (axes = the wrist x / y / z axes in the world, i.e. rows of
R^T for worldFromWrist R).
"""
import hashlib
import json
import math

import numpy as np

SCHEMA = 'ego-01-fused-wrists-v1'
VERSION = 'fused-wrists-20261130'
CONFLICT_K = 3.0


def quat(R):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_quat()


def rot(q):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(q).as_matrix()


def frame_of(R, t):
    return dict(origin=np.round(np.asarray(t, float), 5).tolist(), axes=np.round(np.asarray(R, float).T, 6).tolist())


def fuse_frame(stereo, exo):
    """stereo / exo: None or dict(R, t, sigmaMm, sigmaDeg[, dtMs]). Returns the fused entry (without bookkeeping)."""
    if stereo is None and exo is None:
        return dict(wrist=None, sigmaMm=None, sigmaDeg=None, method='none', conflict=False, disagreeMm=None)
    if stereo is None or exo is None:
        one, name = (stereo, 'stereo_only') if exo is None else (exo, 'exo_only')
        return dict(wrist=frame_of(one['R'], one['t']), sigmaMm=one['sigmaMm'], sigmaDeg=one['sigmaDeg'],
                    method=name, conflict=False, disagreeMm=None)
    d = float(np.linalg.norm(np.asarray(stereo['t']) - np.asarray(exo['t']))) * 1000
    combined = math.hypot(stereo['sigmaMm'], exo['sigmaMm'])
    if d > CONFLICT_K * combined:
        best, name = (stereo, 'stereo_only') if stereo['sigmaMm'] <= exo['sigmaMm'] else (exo, 'exo_only')
        sigma = max(best['sigmaMm'], d)
        return dict(wrist=frame_of(best['R'], best['t']), sigmaMm=round(sigma, 2),
                    sigmaDeg=round(best['sigmaDeg'] * sigma / best['sigmaMm'], 2), method=name, conflict=True,
                    disagreeMm=round(d, 2))
    ws, we = 1 / stereo['sigmaMm'] ** 2, 1 / exo['sigmaMm'] ** 2
    t = (ws * np.asarray(stereo['t']) + we * np.asarray(exo['t'])) / (ws + we)
    qs, qe = quat(stereo['R']), quat(exo['R'])
    if np.dot(qs, qe) < 0:
        qe = -qe
    rs, re = 1 / stereo['sigmaDeg'] ** 2, 1 / exo['sigmaDeg'] ** 2
    q = rs * qs + re * qe
    q /= np.linalg.norm(q)
    return dict(wrist=frame_of(rot(q), t), sigmaMm=round(1 / math.sqrt(ws + we), 2),
                sigmaDeg=round(1 / math.sqrt(rs + re), 2), method='fused_ivw', conflict=False, disagreeMm=round(d, 2))


def track_speed(frames, wrists, window_s=0.2):
    """{grid index: stereo wrist speed m/s} from the nearest stereo neighbours within window_s."""
    pts = [(i, float(g['time_s']), np.asarray(w['worldFromWrist']['translationM'], float))
           for i, (g, w) in enumerate(zip(frames, wrists)) if (w or {}).get('worldFromWrist') and g.get('time_s') is not None]
    out = {}
    for k, (i, t, p) in enumerate(pts):
        near = [q for q in (pts[k - 1] if k else None, pts[k + 1] if k + 1 < len(pts) else None)
                if q is not None and 0 < abs(q[1] - t) <= window_s]
        if near:
            out[i] = float(np.median([np.linalg.norm(q[2] - p) / abs(q[1] - t) for q in near]))
    return out


def fused_wrists(manifest, exo_rows):
    """{side: block} from the delivery's wrists, wristSigma and the per-grid EXO rows ({side: [row]} from
    exo_wrists.delivery_exo), or None when the delivery has neither source."""
    hs = (manifest.get('ports') or {}).get('handSamples') or {}
    wrists = hs.get('wrists') or []
    side = str(hs.get('side') or 'left').lower()
    sigma = ((manifest.get('wristSigma') or {}).get(side) or {}).get('frames') or []
    exo = (exo_rows or {}).get(side) or []
    frames = (manifest.get('sampling') or {}).get('frames') or []
    if not frames or (not sigma and not exo):
        return None
    bad = {r['index'] for r in (((manifest.get('imageQuality') or {}).get('unusableFrames') or {}).get('left') or [])}
    stereo_speed = track_speed(frames, wrists)
    known = [x['speedMps'] for x in exo if x.get('speedMps') is not None]
    fallback_speed = float(np.median(known)) if known else None
    out = []
    for i, g in enumerate(frames):
        w = wrists[i] if i < len(wrists) else {}
        s = sigma[i] if i < len(sigma) else {}
        x = exo[i] if i < len(exo) else {}
        pose = (w or {}).get('worldFromWrist')
        stereo_ok = bool(pose) and s.get('sigmaMm') is not None and i not in bad and w.get('status') != 'disagree'
        stereo = dict(R=np.asarray(pose['rotation'], float), t=np.asarray(pose['translationM'], float),
                      sigmaMm=float(s['sigmaMm']), sigmaDeg=float(s['sigmaDeg'])) if stereo_ok else None
        exo_ok = x.get('sigmaMm') is not None and x.get('wrist') is not None
        ex = None
        clock_extra = {}
        if exo_ok:
            ex = dict(R=np.asarray(x['wrist']['axes'], float).T, t=np.asarray(x['wrist']['origin'], float),
                      sigmaMm=float(x['sigmaMm']), sigmaDeg=float(x['sigmaDeg']))
            if x.get('clockMode'):
                v, v_src = x.get('speedMps'), 'exo'
                if v is None:
                    v, v_src = stereo_speed.get(i), 'stereo'
                if v is None:
                    v, v_src = fallback_speed, 'recording_median_exo'
                clock_mm = (v or 0.) * float(x['sigmaTimeMs'])        # m/s * ms = mm
                total = math.hypot(ex['sigmaMm'], clock_mm)
                ex['sigmaDeg'] *= total / ex['sigmaMm']
                clock_extra = dict(clockMode=x['clockMode'], sigmaTagMm=ex['sigmaMm'], sigmaClockMm=round(clock_mm, 2),
                                   sigmaTimeMs=x['sigmaTimeMs'], speedMps=None if v is None else round(v, 4),
                                   speedSource=v_src if v is not None else None)
                ex['sigmaMm'] = round(total, 2)
        e = fuse_frame(stereo, ex)
        used_stereo = e['method'] in ('fused_ivw', 'stereo_only')
        used_exo = e['method'] in ('fused_ivw', 'exo_only')
        e = dict(gridIndex=i, leftDeviceNs=str(g.get('left_device_ns')), **e,
                 sources=dict(stereo=dict(origin=None if pose is None else np.round(pose['translationM'], 5).tolist(),
                                          sigmaMm=s.get('sigmaMm'), used=used_stereo,
                                          excluded=None if stereo_ok or not pose else
                                          ('image_unusable' if i in bad else 'disagree' if w.get('status') == 'disagree'
                                           else s.get('reason') or 'no_sigma')),
                              exo=dict(origin=None if not exo_ok else x['wrist']['origin'],
                                       sigmaMm=ex['sigmaMm'] if ex is not None else x.get('sigmaMm'),
                                       dtMs=x.get('dtMs'), exoFrame=x.get('exoFrame'), used=used_exo,
                                       excluded=None if exo_ok else x.get('reason') or x.get('status'), **clock_extra)))
        out.append(e)
    methods = {}
    for e in out:
        methods[e['method']] = methods.get(e['method'], 0) + 1
    vals = [e['sigmaMm'] for e in out if e['sigmaMm'] is not None]
    block = dict(schema=SCHEMA, version=VERSION, side=side, frame='world (worldFrame), wrist point',
                 rule=dict(position='inverse-variance weighted mean', orientation='weighted quaternion mean (1/sigmaDeg^2)',
                           conflictK=CONFLICT_K, conflict='keep the smaller-sigma source, sigmaMm = max(sigma, |d|)',
                           stereoExcluded='disagree frames, frames without wristSigma, imageQuality-unusable left images'),
                 inputs=dict(wristSigmaSha256=((manifest.get('wristSigma') or {}).get(side) or {}).get('sha256'),
                             exoObservationsSha256=(manifest.get('exoObservations') or {}).get('sha256'),
                             wristsSha256=hs.get('wristsSha256')),
                 summary=dict(frames=len(out), withWrist=len(vals), methods=methods,
                              conflicts=sum(e['conflict'] for e in out),
                              medianSigmaMm=round(float(np.median(vals)), 2) if vals else None,
                              p90SigmaMm=round(float(np.percentile(vals, 90)), 2) if vals else None),
                 frames=out)
    block['sha256'] = hashlib.sha256(json.dumps({k: v for k, v in block.items() if k != 'sha256'}, sort_keys=True,
                                                separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    return {side: block}
