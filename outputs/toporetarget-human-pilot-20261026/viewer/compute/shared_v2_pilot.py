"""Unpublished, source-bound offline visual/contact tracking prototype.

This bounded CPU pilot reuses the current clip's recorded observations. It
does not acquire masks, alter inputs, publish a viewer pointer, or claim metric
ground truth. The production v1 estimator remains untouched.
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np

VIEWER = Path(__file__).resolve().parents[1]
PROJECT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(VIEWER))
import compute_clip  # Set the project runtime and module paths before imports.
from ego_capture import hand_openxr_tracking as projection
from generic_cup_estimator import CupModel, _features, unit
from visual_pose_multistart import fit_visual_frame, make_full_silhouette_feature
from association_hypotheses import State, step
from unified_pipeline import object_overlay

METHOD_ID = 'shared-contact-visual-v2-pilot'
MIN_FREE_BYTES = 10 * 1024**3


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def checked(path):
    p = Path(path)
    if not p.is_absolute():
        local = Path.cwd() / p
        p = local if local.is_file() else _data_root.join(PROJECT, p)
    p = p.resolve(strict=True)
    if not _data_root.within(p, PROJECT) or not p.is_file():
        raise ValueError('Input is not a project file')
    return p


def load_bundle(path):
    text = Path(path).read_text(encoding='utf-8-sig')
    return json.JSONDecoder().raw_decode(text[text.index(']=') + 2:].lstrip())[0]


def safe_pose(row):
    if not isinstance(row, dict):
        return None
    try:
        c = np.asarray(row['center_reference_m'], float)
        a = np.asarray(row['axis_reference'], float)
        if c.shape == (3,) and a.shape == (3,) and np.isfinite(c).all() and np.isfinite(a).all() and np.linalg.norm(a) > 1e-8:
            return c, unit(a)
    except (TypeError, KeyError, ValueError):
        pass
    return None


def multiaxis_seeds(model, feature, previous, support):
    """Current mask ray and prior depth only initialize, never constrain a fit."""
    eye = int(feature['eye'])
    ray = projection.undistort_to_normalized(np.asarray(feature['points']).mean(0)[None], model.cams[eye]).ravel()
    R = np.asarray(feature['R'], float); t = np.asarray(feature['t'], float)
    if previous is not None:
        cam0 = R @ previous[0] + t
        cam = cam0 if eye == 0 else model.r10 @ cam0 + model.t10
        depth = float(cam[2])
    else:
        span = max(8., float(np.ptp(np.asarray(feature['points'])[:, 0])))
        focal = float(getattr(model.cams[eye], 'fx', 0.))
        depth = model.rt * 2 * focal / span if focal > 0 else .5
    depth = float(np.clip(depth, .18, 1.2))
    q = np.r_[ray, 1.] * depth
    cam0 = q if eye == 0 else model.r10.T @ (q - model.t10)
    center = R.T @ (cam0 - t)
    normal = unit(np.asarray(support['normal_reference'], float)) if support else np.array([0., 0., 1.])
    guide = np.eye(3)[int(np.argmin(np.abs(normal)))]
    u = unit(np.cross(normal, guide)); v = unit(np.cross(normal, u))
    axes = (normal, -normal, u, -u, v, -v)
    return [dict(name='geometric_axis_' + str(i), center=center, axis=a) for i, a in enumerate(axes)]


def source_bundle(manifest_path):
    manifest_path = checked(manifest_path); manifest = read(manifest_path)
    if manifest.get('status') != 'complete' or manifest.get('trackingMethodId') != 'shared-contact-visual-v1':
        raise ValueError('A completed source-bound unified v1 observation bundle is required')
    bindings = manifest.get('source_bindings')
    if not isinstance(bindings, list) or not bindings:
        raise ValueError('Missing source bindings')
    binding = {}
    for item in bindings:
        path = checked(item['path']); expected = item['sha256']
        if sha(path) != expected:
            raise ValueError('Source binding changed: ' + str(path))
        binding[str(path)] = expected
    js = checked(_data_root.join(VIEWER.parent, manifest['resultBundleUrl']))
    if sha(js) != manifest['scriptSha256']:
        raise ValueError('Bundle SHA does not match manifest')
    parent = js.parent
    paths = {name: checked(parent / name) for name in ('forward-comparator.json', 'source-observations.json', 'sensor-evidence.npz')}
    geometry = checked(manifest['rawPreparation']['geometry'])
    for path in (paths['sensor-evidence.npz'], geometry):
        if binding.get(str(path)) != sha(path):
            raise ValueError('Required observation is not bound: ' + str(path))
    calibrations = [Path(p) for p in binding if Path(p).name == 'calibration.json']
    if len(calibrations) != 1:
        raise ValueError('Expected exactly one bound calibration')
    doc = load_bundle(js)
    if doc.get('clip') != manifest.get('clip'):
        raise ValueError('Clip/bundle mismatch')
    version_manifest = checked(parent / 'manifest.json')
    if read(version_manifest) != manifest:
        raise ValueError('Current manifest differs from its immutable version')
    # Older v1 receipts omit individual hashes for these two generated JSONs.
    # Hash them here and verify each image/mask binding plus before/after bytes;
    # they remain unqualified generated inputs, never independent truth.
    generated = {name: sha(paths[name]) for name in ('forward-comparator.json','source-observations.json')}
    return manifest_path, manifest, binding, js, paths, geometry, calibrations[0], doc, generated


def association_pass(inputs, reverse=False):
    state = State(); out = [None] * len(inputs)
    order = range(len(inputs)-1, -1, -1) if reverse else range(len(inputs))
    endpoint = inputs[-1]['time_s'] if reverse else 0.
    for ordinal, i in enumerate(order):
        r = inputs[i]; now = endpoint-r['time_s'] if reverse else r['time_s']
        visual = None
        if r.get('visual_candidate'):
            c = r['visual_candidate']; visual = dict(frame_index=ordinal, time_s=now, available_time_s=now,
                eye=c['eye'], stereo_gap_ms=c.get('stereo_gap_ms', 0.), fit_ok=True,
                center_reference_m=c['center_reference_m'], axis_reference=c['axis_reference'],
                identity=c['identity_heuristic'])
        tag = r.get('tag'); tactile = r.get('tactile')
        # Clock ages are original observations, transformed to a positive age.
        if tag: tag = {**{k:v for k,v in tag.items() if k != 'age_s'}, 'time_s':now-tag['age_s']}
        if tactile: tactile = {**{k:v for k,v in tactile.items() if k != 'age_s'}, 'time_s':now-tactile['age_s']}
        out[i] = step(state, ordinal, now, visual=visual, tactile=tactile, tag=tag,
                      target_association='unknown', corroborated=False)
        out[i]['frame_index']=i;out[i]['time_s']=r['time_s'];out[i]['pass']='backward_offline' if reverse else 'forward'
    return out


def run(manifest_path, output, *, stride=1):
    start = time.monotonic()
    if shutil.disk_usage(PROJECT).free < MIN_FREE_BYTES:
        raise ValueError('D drive below 10 GiB')
    output = Path(output).resolve()
    if not _data_root.within(output, (VIEWER / 'compute' / 'v2-pilot').resolve()):
        raise ValueError('Output must be in the isolated v2-pilot directory')
    if output.exists():
        raise FileExistsError('Do not overwrite an earlier v2 pilot')
    if not 1 <= stride <= 32:
        raise ValueError('Invalid pilot stride')
    manifest_path, m, binding, js, paths, geo_path, cal_path, bundle, generated = source_bundle(manifest_path)
    rows = read(geo_path)['frames']; observations = read(paths['source-observations.json']); forward = read(paths['forward-comparator.json'])['frames']
    with np.load(paths['sensor-evidence.npz'], allow_pickle=False) as z:
        evidence = {key: z[key].copy() for key in z.files}
    n = len(rows)
    if not (n == len(observations['frames']) == len(forward) == len(bundle['frames']) == len(evidence['times'])):
        raise ValueError('Frame counts differ')
    for i, (row, obs, prev, frame) in enumerate(zip(rows, observations['frames'], forward, bundle['frames'])):
        t = float(row['time_s'])
        if obs.get('index') != i or prev.get('frame_index') != i or any(abs(float(x)-t)>1e-6 for x in (obs['time_s'], prev['time_s'], frame['time_s'], evidence['times'][i])):
            raise ValueError('Frame/time mismatch')
        for eye in obs.get('eyes', []):
            if eye.get('valid'):
                e = int(eye['eye']); src = checked(eye['source_image']); expected = checked(row['source_paths'][e])
                if src != expected or str(src) not in binding:
                    raise ValueError('Observation image is not the bound same-frame source')
                for key in ('mask_path', 'occluder_path', 'marker_exclusion_path', 'known_background_path', 'visible_boundary_path'):
                    if eye.get(key):
                        p = checked(eye[key])
                        if str(p) not in binding:
                            raise ValueError('Observation file is not source-bound: '+str(p))
    shape = m['fixedDimensionsMeters']; calib = read(cal_path)
    image = cv2.imread(str(checked(rows[0]['source_paths'][0])))
    if image is None:
        raise ValueError('First source image missing')
    model = CupModel(shape, calib, image.shape[1])
    stamps = np.array([int(Path(r['source_paths'][0]).stem)/1e9 for r in rows]); stamps -= stamps[0]
    features, decisions = _features(rows, observations, None, stamps, lambda: None)
    support = read(geo_path).get('support')
    records = []; inputs = []; prior = None
    for i, (row, feats) in enumerate(zip(rows, features)):
        if shutil.disk_usage(PROJECT).free < MIN_FREE_BYTES:
            raise ValueError('D drive below 10 GiB')
        t = float(row['time_s']); observed = []
        if i % stride == 0:
            for f in feats:
                if f['source'].get('uses_future_initialization', False):
                    continue
                if float(f['source'].get('host_time_s',t)) > t+1e-6:
                    continue
                f = dict(f)
                if f.get('full'):
                    mask = cv2.imread(str(checked(f['source']['mask_path'])), 0)
                    if mask is None: raise ValueError('Full mask unavailable')
                    f = make_full_silhouette_feature(f, mask)
                observed.append(f)
        fwd_prev = safe_pose(forward[i-1]) if i else None
        seed_prior = prior or fwd_prev
        fit = None
        if observed:
            seeds = multiaxis_seeds(model, observed[0], seed_prior, support)
            fit = fit_visual_frame(model, observed, seeds, max_nfev=120, max_starts=6)
        best = fit.get('best') if fit else None
        candidate = None
        if best:
            src = observed[0]['source']; reason = str(src.get('identity_reason',''))
            identity = 'consistent' if reason == 'initialized_target_video_memory_current_pixels_candidate' else 'unknown'
            candidate = dict(center_reference_m=best['center_reference_m'], axis_reference=best['axis_reference'],
                eye=int(observed[0]['eye']), stereo_gap_ms=float(src.get('device_gap_ms',0)),
                identity_heuristic=identity, identity_reason=reason, frame_identity_is_independently_verified=False)
            if identity == 'consistent':
                prior = safe_pose(candidate)
        age = float(evidence['pressure_age_s'][i]); age = age if np.isfinite(age) and age >= 0 else 1e9
        tactile = dict(age_s=age, finger_counts=np.asarray(evidence['finger_delta_counts'][i],float).tolist())
        tag_age = float(evidence['tag_source_age_s'][i]); tag_age = tag_age if np.isfinite(tag_age) and tag_age >= 0 else 1e9
        tag = dict(age_s=tag_age, observed=bool(evidence['tag_valid'][i]), R_ref=np.asarray(evidence['tag_R_ref'][i],float).tolist(), t_ref_m=np.asarray(evidence['tag_t_ref_m'][i],float).tolist())
        inputs.append(dict(time_s=t,visual_candidate=candidate,tactile=tactile,tag=tag))
        records.append(dict(frame_index=i,time_s=t,visualFit=fit,visual_candidate=candidate,featureEyes=[int(x['eye']) for x in observed]))
        if i % 10 == 0:print('frame',i+1,'/',n,'elapsed',round(time.monotonic()-start,1),flush=True)
    fwd=association_pass(inputs);bwd=association_pass(inputs,True)
    result=[]; viewer_frames=[]
    supported_visual={'initial_candidate','consistent_visual_candidate','corroborated_reacquisition_candidate'}
    for i, (r, f, backward, frame) in enumerate(zip(records, fwd, bwd, bundle['frames'])):
        candidate=r['visual_candidate']
        accepted=bool(candidate and candidate['identity_heuristic']=='consistent'
            and f['visual_status'] in supported_visual and backward['visual_status'] in supported_visual)
        center=candidate['center_reference_m'] if accepted else None
        axis=candidate['axis_reference'] if accepted else None
        # Two passes share the same segmentation, so agreement remains only a
        # temporal gate, never an independent identity or accuracy measurement.
        # No object-specific touch bridge exists here: missing observations do
        # not become stationary or rigid-follow trajectories.
        row=dict(frame_index=i,time_s=r['time_s'],center_reference_m=center,axis_reference=axis,
                 mode='visual_fit_identity_unverified' if accepted else 'unknown_object_pose',
                 valid=accepted,pose_valid_for_retargeting=False,contact_state=f['tactile_status'],
                 identity_status='automatic_target_candidate_not_independent_truth',visual_status=f['visual_status'],
                 visual_update_accepted=accepted,uses_future_observations=True,orientation_ambiguous=True,
                 source_geometry_qualified=False,qualifiedForPreciseRetargeting=False,axial_yaw_observable=False,
                 forwardHypotheses=f,backwardHypotheses=backward,visualFit=r['visualFit'],
                 unconfirmedVisualCandidate=candidate if not accepted else None)
        result.append(row)
        overlay=object_overlay(row,frame,shape);overlay['trackingMethodId']=METHOD_ID
        viewer_frames.append(dict(time_s=frame['time_s'],cameras=frame['cameras'],cameraPose=frame['cameraPose'],
                                  overlays={'human_sdk':frame.get('overlays',{}).get('human_sdk'), 'object_shared_v2':overlay}))
    if any(sha(paths[name]) != digest for name, digest in generated.items()):
        raise ValueError('Generated observation input changed during fit')
    if read(manifest_path) != m or sha(js) != m['scriptSha256']:
        raise ValueError('Source version changed during fit')
    output.mkdir(parents=True, exist_ok=False)
    metadata=dict(clip=m['clip'],source_clip=m['clip'],trackingMethodId=METHOD_ID,status='complete_candidate',
        source_base_manifest_sha256=sha(manifest_path),source_bundle_sha256=sha(js),
        source_observations_sha256=sha(paths['source-observations.json']),source_sensor_sha256=sha(paths['sensor-evidence.npz']),
        source_generated_inputs_independently_bound=False,
        source_geometry_sha256=sha(geo_path),source_calibration_sha256=sha(cal_path),
        frameCount=n,fitStride=stride,usesFutureObservations=True,identityIsIndependentTruth=False,
        pressureIsForce=False,qualifiedForPreciseRetargeting=False,retargetGenerated=False,physicsRollouts=0,
        elapsedSeconds=round(time.monotonic()-start,3),featureDecisions=decisions)
    (output/'tracking-results.json').write_text(json.dumps(dict(metadata,frames=result),ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
    (output/'viewer-bundle.json').write_text(json.dumps(dict(metadata,frames=viewer_frames),ensure_ascii=False,allow_nan=False),encoding='utf-8')
    return metadata


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--manifest',required=True);parser.add_argument('--output',required=True);parser.add_argument('--stride',type=int,default=1)
    args=parser.parse_args();summary=run(args.manifest,args.output,stride=args.stride)
    print(json.dumps({k:v for k,v in summary.items() if k!='featureDecisions'},ensure_ascii=False,allow_nan=False))
