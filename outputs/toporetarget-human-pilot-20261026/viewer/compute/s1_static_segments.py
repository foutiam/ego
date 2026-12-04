"""02 sidecars: pre-contact / post-release static object segments and mask-drift flags.

Owner: 02. Inputs read (not recomputed): the frozen 02 exposure trajectory,
01 hand sites (raw SDK nodes placed by the recorded wrist pose) and recorded tactile counts. Window and
clustering definitions follow scripts/source04_static_segments.py (read only)
so 04 can drop its temporary implementation. Up = recorded IMU gravity (the
normal stored with the source geometry); whether the pose can rest on a support
is NOT decided here (that needs the 08 support surfaces).

Usage (after an S1 publication):
  python s1_static_segments.py --clip normal-2
writes static-segments.json and mask-drift.json next to the S1 object version
and adds staticSegmentsUrl/Sha256 and maskDriftUrl/Sha256 to the S1 pointer.
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

VIEWER = Path(__file__).resolve().parents[1]
ROOT = VIEWER.parents[2]
PAGE = VIEWER.parent
sys.path[:0] = [str(VIEWER / 'compute'), str(ROOT / 'code'), str(ROOT / 'scripts')]
POINTER = 'manifest-s1-sam2gd-30hz.json'
DEF = dict(clusterInPlaneTolM=.012, clusterAlongGravityTolM=.015, handNearMarginM=.020, tactileMarginS=.10,
           tactileActiveCounts=40., tactileMaxAgeS=.12, handMaxGridGapS=.05, maskIoULow=.5, maskSwitchIoU=.2,
           maskSwitchDiameters=.75)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def wmedian(values, weights):
    order = np.argsort(values)
    cum = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cum, .5 * cum[-1])])


def hand_sites(base, times, rows):
    """Same-exposure 01 hand sites (raw SDK nodes placed by the 01 wrist pose), or None.

    02 runs in parallel with 03, so it reads the 01 recording input (prepared hand.json:
    raw SDK wrist-local nodes in cam0 through the recorded wrist pose) instead of an 03 result.
    Exposures where 01 has no wrist pose stay None (unknown), never filled from 03.
    """
    source = _data_root.join(PAGE, base['sharedBaseManifestUrl'])
    if sha(source) != base['sharedBaseManifestSha256']:
        raise ValueError('shared source manifest changed')
    bound = {_data_root.resolve(e['path']).resolve(): e['sha256'] for e in read(source)['source_bindings']}
    path = _data_root.resolve(read(source)['rawPreparation']['hand']).resolve()
    if bound.get(path) != sha(path):
        raise ValueError('01 hand input is not bound to the shared source manifest')
    clip = base['clip']
    by_time = {round(h['time_s'], 6): h for h in read(path)['clips'][clip]}
    out = []
    for t, row in zip(times, rows):
        h = by_time.get(round(float(t), 6))
        cam = row['camera']
        if not (h and h.get('global_pose_available') and h.get('xyz_cam0_m') and cam.get('valid')):
            out.append(None)
            continue
        R = np.asarray(cam['R_cam_from_reference'], float)
        tr = np.asarray(cam['t_cam_from_reference_m'], float)
        out.append((np.asarray(h['xyz_cam0_m'], float) - tr) @ R)
    return out, dict(url=_data_root.rel(path, PAGE.resolve().parents[1]).as_posix() if _data_root.within(path, PAGE.resolve().parents[1]) else str(path),
                     sha256=bound[path], source='01 recording input: raw SDK nodes with recorded wrist pose (not 03)')


def segment(edge, idx, times, centers, axes, conf, sites, tactile, up, rim_r, drift_flags):
    radius = rim_r + DEF['handNearMarginM']
    best = None
    for seed in idx:
        c = centers[seed]
        dist = np.array([np.linalg.norm(s - c, axis=1).min() if s is not None else np.inf for s in sites])
        near = np.flatnonzero(dist < radius)
        tact = np.flatnonzero(tactile)
        if edge == 'pre_contact':
            hand_limit = times[near[0]] if len(near) else np.inf
            tact_limit = times[tact[0]] - DEF['tactileMarginS'] if len(tact) else np.inf
            limit = min(hand_limit, tact_limit)
            basis = 'hand_near' if hand_limit <= tact_limit else 'tactile_onset'
            window = idx[times[idx] < limit]
        else:
            hand_limit = times[near[-1]] if len(near) else -np.inf
            tact_limit = times[tact[-1]] + DEF['tactileMarginS'] if len(tact) else -np.inf
            limit = max(hand_limit, tact_limit)
            basis = 'hand_near' if hand_limit >= tact_limit else 'tactile_release'
            window = idx[times[idx] > limit]
        if seed not in window:
            continue
        rel = centers[window] - centers[seed]
        along = rel @ up
        inplane = np.linalg.norm(rel - np.outer(along, up), axis=1)
        members = window[(inplane <= DEF['clusterInPlaneTolM']) & (np.abs(along) <= DEF['clusterAlongGravityTolM'])]
        key = (float(conf[members].sum()), len(members))
        if best is None or key > best[0]:
            best = (key, seed, members, window, limit, basis, dist)
    if best is None:
        return None
    _, seed, members, window, limit, basis, dist = best
    w = conf[members]
    center = np.array([wmedian(centers[members, k], w) for k in range(3)])
    axis = (axes[members] * w[:, None]).sum(0)
    axis /= np.linalg.norm(axis)
    rel = centers[members] - center
    along = rel @ up
    inplane = np.linalg.norm(rel - np.outer(along, up), axis=1)
    drift = [int(i) for i in window if i not in set(members.tolist())]
    for i in drift:
        drift_flags.append(dict(index=i, timeS=float(times[i]), eye='both', reason='static_window_outlier',
                                metric=dict(name='distanceToSegmentCenterM', value=float(np.linalg.norm(centers[i] - center)),
                                            threshold=DEF['clusterInPlaneTolM'])))
    in_window = (times >= times[window].min()) & (times <= times[window].max())
    finite = np.where(in_window & np.isfinite(dist), dist, np.inf)
    nearest = int(np.argmin(finite)) if np.isfinite(finite).any() else None
    return dict(edge=edge, startTimeS=float(times[window].min()), endTimeS=float(times[window].max()),
                windowLimitS=float(limit) if np.isfinite(limit) else None,
                windowBasis=basis if np.isfinite(limit) else 'no_interaction_evidence_in_clip',
                windowEvidence=dict(handNearRadiusM=radius,
                                    nearestHandDistanceM=float(finite[nearest]) if nearest is not None else None,
                                    nearestHandDistanceTimeS=float(times[nearest]) if nearest is not None else None,
                                    handSitesAvailableExposures=int(sum(sites[i] is not None for i in window)),
                                    tactileActiveInWindow=bool(tactile[in_window].any()),
                                    limitingHandDistanceM=(float(dist[np.argmin(np.abs(times - limit))])
                                                           if np.isfinite(limit) and np.isfinite(dist[np.argmin(np.abs(times - limit))]) else None),
                                    nonIndependentExposuresInWindow=int(in_window.sum()) - len(window),
                                    note='hand distances are null where 01 has no recorded wrist pose'),
                centerReferenceM=center.tolist(), axisReference=axis.tolist(), axialYawObservable=False,
                supportingExposures=[dict(index=int(i), timeS=float(times[i]), confidence=float(conf[i])) for i in members],
                spreadM=dict(inPlaneMax=float(inplane.max()), alongGravityMax=float(np.abs(along).max()),
                             axisMaxDeg=float(np.degrees(np.arccos(np.clip(axes[members] @ axis, -1, 1))).max())),
                windowExposureIndices=[int(i) for i in window], driftExposureIndices=drift,
                restOnSupportChecked=False)


def mask_flags(mask_dir, flags):
    temporal = read(Path(mask_dir) / 'temporal' / 'model-mask-joint-manifest.json')
    previous = {}
    for r in temporal['records']:
        for e in r['eyes']:
            k = e['eye']
            if e.get('status') != 'candidate' or not e.get('mask'):
                if e.get('reason', '').startswith('s1_'):
                    flags.append(dict(index=r['index'], timeS=r['time_s'], eye=str(k),
                                      reason=('motion_identity_mismatch' if 'motion_identity' in e['reason']
                                              else 'stereo_identity_mismatch' if 'stereo_identity' in e['reason']
                                              else 'identity_shape_drift' if 'shape_drift' in e['reason'] else 'identity_unsupported' if 'identity' in e['reason'] else 'mask_lost'),
                                      metric=dict(name='s1Reason', value=e['reason'], threshold=None)))
                previous.pop(k, None)
                continue
            m = cv2.imread(e['mask']['path'], cv2.IMREAD_GRAYSCALE) > 0
            p = previous.get(k)
            if p is not None and p[0] == r['index'] - 1:
                iou = np.count_nonzero(m & p[1]) / max(1, np.count_nonzero(m | p[1]))
                jump = np.linalg.norm(np.argwhere(m).mean(0) - np.argwhere(p[1]).mean(0))
                diam = 2 * np.sqrt(max(m.sum(), p[1].sum()) / np.pi)
                if iou < DEF['maskSwitchIoU'] and jump > DEF['maskSwitchDiameters'] * diam:
                    flags.append(dict(index=r['index'], timeS=r['time_s'], eye=str(k), reason='mask_target_switch',
                                      metric=dict(name='centroidJumpPx', value=float(jump), threshold=DEF['maskSwitchDiameters'] * diam)))
                elif iou < DEF['maskIoULow']:
                    flags.append(dict(index=r['index'], timeS=r['time_s'], eye=str(k), reason='consecutive_iou_low',
                                      metric=dict(name='consecutiveMaskIoU', value=float(iou), threshold=DEF['maskIoULow'])))
            previous[k] = (r['index'], m)


def run(clip, pointer_name=POINTER):
    from v7_source_inputs import SourceInputs
    from s02_seg_source import result_dir
    parent = result_dir(clip)
    pointer = read(parent / pointer_name)
    from s02_seg_source import base_manifest, source_inputs, is_segment
    base = base_manifest(clip)
    exposure_path = _data_root.join(PAGE, pointer['v7ExposureUrl'])
    if sha(exposure_path) != pointer['v7ExposureSha256']:
        raise ValueError('S1 exposure trajectory changed')
    frames = read(exposure_path)['frames']
    src = source_inputs(clip)
    if src.geometry['support'].get('normal_reference') is None:
        raise ValueError('no up direction yet: world frame not gravity aligned and no measured 02 table normal')
    up = np.asarray(src.geometry['support']['normal_reference'], float)
    up_source = src.geometry['support'].get('source', 'recorded IMU gravity stored with the source geometry (not 08)')
    up /= np.linalg.norm(up)
    times = np.array([f['time_s'] for f in frames])
    usable = np.array([bool(f.get('valid') and f.get('visual_update_accepted') and f.get('center_reference_m')) for f in frames])
    centers = np.array([f['center_reference_m'] if f.get('center_reference_m') else [np.nan] * 3 for f in frames], float)
    axes = np.array([f['axis_reference'] if f.get('axis_reference') else [np.nan] * 3 for f in frames], float)
    conf = np.array([((f.get('confidence') or {}).get('score') or .5) if isinstance(f.get('confidence'), dict) else .5
                     for f in frames], float)
    if len(src.rows) != len(times) or any(abs(r['time_s'] - t) > 1e-6 for r, t in zip(src.rows, times)):
        raise ValueError('exposure clock differs from the source rows')
    if is_segment(clip):
        # 01 delivery: recorded wrist positions in the world frame (no SDK node sites yet).
        sites = [f['hand_world'] for f in src.view['frames']]
        hand_binding = dict(url=base['deliveryManifest'], sha256=base['deliverySha256'], source='01 delivery wrists[].worldFromWrist')
    else:
        sites, hand_binding = hand_sites(base, times, src.rows)
    sensor = src.sensor
    tactile = np.zeros(len(times), bool)
    if sensor is not None:
        counts = np.nan_to_num(np.abs(np.asarray(sensor['finger_delta_counts'], float)), nan=0.).max(1)
        age = np.asarray(sensor['pressure_age_s'], float)
        tactile = (counts >= DEF['tactileActiveCounts']) & np.isfinite(age) & (age <= DEF['tactileMaxAgeS'])
    rim_r = src.shape['rim_diameter_m'] / 2
    idx = np.flatnonzero(usable)
    flags = []
    segments = [s for s in (segment(edge, idx, times, centers, axes, conf, sites, tactile, up, rim_r, flags)
                            for edge in ('pre_contact', 'post_release')) if s]
    if pointer.get('s1MaskDirectory'):
        mask_flags(_data_root.join(PAGE, pointer['s1MaskDirectory']), flags)
    out_dir = (PAGE / (pointer.get('objectBundleUrl') or pointer['v7ExposureUrl'])).parent
    static = dict(schema='ego-02-static-segments-v1', owner='02', clip=clip, methodId=pointer['methodId'],
                  samplingIdentitySha256=pointer['samplingIdentitySha256'], frame='reference', units='m',
                  gUpReference=up.tolist(), gUpSource=up_source,
                  inputs=dict(objectExposures=dict(url=pointer['v7ExposureUrl'], sha256=pointer['v7ExposureSha256']),
                              handSites01=hand_binding, tactile='SourceInputs.sensor finger_delta_counts/pressure_age_s'),
                  definitions=DEF, eligibleExposures='valid and visual_update_accepted (independent visual) only',
                  segments=segments,
                  semantics='no interaction evidence inside a window, so disagreeing exposures are tracking shifts; '
                            'confidence uncalibrated; rest-on-support is decided with 08 surfaces downstream')
    drift = dict(schema='ego-02-mask-drift-v1', owner='02', clip=clip, methodId=pointer['methodId'],
                 flags=sorted(flags, key=lambda f: (f['index'], f['eye'])))
    paths = {}
    for name, item in (('static-segments.json', static), ('mask-drift.json', drift)):
        path = out_dir / name
        path.write_text(json.dumps(item, indent=1), encoding='utf8')
        paths[name] = path
    rel = lambda p: _data_root.rel(p.resolve(), PAGE.resolve()).as_posix()
    pointer.update(staticSegmentsUrl=rel(paths['static-segments.json']), staticSegmentsSha256=sha(paths['static-segments.json']),
                   maskDriftUrl=rel(paths['mask-drift.json']), maskDriftSha256=sha(paths['mask-drift.json']))
    tmp = parent / (pointer_name + '.tmp')
    tmp.write_text(json.dumps(pointer, ensure_ascii=False), encoding='utf8')
    os.replace(tmp, parent / pointer_name)
    return static, drift


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clip', required=True, nargs='+')
    args = parser.parse_args()
    for clip in args.clip:
        static, drift = run(clip)
        print(json.dumps(dict(clip=clip, segments=[dict(edge=s['edge'], t=[round(s['startTimeS'], 3), round(s['endTimeS'], 3)],
                                                         n=len(s['supportingExposures']), drift=s['driftExposureIndices'],
                                                         basis=s['windowBasis'], spread=s['spreadM']) for s in static['segments']],
                              flags=len(drift['flags']))))


if __name__ == '__main__':
    main()
