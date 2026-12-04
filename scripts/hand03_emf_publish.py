"""03 method human_emf ("EMF＋有界腕＋固定骨长FABRIK手型") on registered segments: arrays and publication.

Owner: 03. The rows come from workflow_03_seg.fit_hand_rows on the 01 delivery 30 Hz grid (one row per
delivered exposure): per-frame bounded wrist-EMF mount fit (35 deg / 80 mm around the segment prior),
fixed-bone-length FABRIK to the raw EMF sensor origins, and 01's worldFromWrist. Nothing is cleaned:
frames without an EMF/FABRIK hand or without a 01 wrist stay missing (NaN, valid=False). The 03 glove
tactile channel (scripts/hand03_touch.py) is attached as raw per-finger counts, contact and grip phase.

Publication: viewer/computed/<seg>/versions/<job>-03-human_emf/hand-emf-30hz.npz + hand-emf-30hz.json,
pointer viewer/computed/<seg>/manifest-03-human_emf-30hz.json (schema ego-03-hand-emf-index-v1).
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np

METHOD_ID = 'human_emf'
# v2 (2026-11-28): aperture phase published only as hand_aperture_phase (not a hold state); contact rule hand03-touch-v2.
# v3 (2026-11-29): finger_position_error_cm (T, 5); inputs record touchMap + touchWeights + touchSitesCalibration.
SCHEMA = 'ego-03-hand-emf-30hz-v3'
INDEX_SCHEMA = 'ego-03-hand-emf-index-v3'
POINTER = f'manifest-03-{METHOD_ID}-30hz.json'
# Uncleaned 03 methods published by this module: file stem, receipt schema, index schema, method description.
METHODS = {
    'human_emf': dict(stem='hand-emf-30hz', schema=SCHEMA, index=INDEX_SCHEMA,
                      method=dict(wrist='per-frame bounded wrist-EMF mount fit (35 deg, 80 mm around the segment prior)',
                                  fingers='fixed-bone-length FABRIK to raw EMF sensor origins (sensor-to-tip offset unknown)',
                                  world='01 delivered worldFromWrist; frames without it stay missing')),
    'human_sdk_raw30': dict(stem='hand-sdk-30hz', schema='ego-03-hand-sdk-30hz-v3', index='ego-03-hand-sdk-index-v3',
                            method=dict(fingers='recorded OpenXR SDK wrist-local joints, unchanged (no EMF, no FABRIK)',
                                        sdkSample='latest left SDK packet at most 0.1 s before the frame alignedSessionTimeS',
                                        world='01 delivered worldFromWrist (calibrated wrist tag x calibration profile); '
                                              'frames without it stay missing')),
}
FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')
# Same joint chains as the 03 clean hand (hand03_clean.CHAINS); readers draw finger edges from them.
CHAINS = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8, 9), (0, 10, 11, 12, 13, 14), (0, 15, 16, 17, 18, 19), (0, 20, 21, 22, 23, 24))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _pose(spec):
    """4x4 worldFromWrist from 01's {rotation, translationM}; None if absent or not a proper rigid transform."""
    if not isinstance(spec, dict):
        return None
    try:
        r = np.asarray(spec['rotation'], float); t = np.asarray(spec['translationM'], float)
    except (KeyError, TypeError, ValueError):
        return None
    if (r.shape != (3, 3) or t.shape != (3,) or not np.isfinite(r).all() or not np.isfinite(t).all()
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(r), 1., atol=1e-5)):
        return None
    m = np.eye(4); m[:3, :3] = r; m[:3, 3] = t
    return m


def emf_arrays(rows, times, touch=None):
    """Arrays of the raw EMF/FABRIK rows on their own clock (no repair, no gap filling)."""
    n = len(rows)
    t = np.asarray(times, float)
    if t.shape != (n,) or n < 1:
        raise ValueError('One time per 03 row required')
    local = np.full((n, 25, 3), np.nan); world = np.full((n, 25, 3), np.nan); w2w = np.full((n, 4, 4), np.nan)
    hand_valid = np.zeros(n, bool); wrist_valid = np.zeros(n, bool)
    registration = np.full(n, '', dtype='<U48'); reason = np.full(n, '', dtype='<U64')
    sensor_derived = np.zeros((n, 5), bool); residual = np.full((n, 5), np.nan); reachable = np.zeros((n, 5), bool)
    bone_error = np.full((n, 5), np.nan)
    rot_delta = np.full(n, np.nan); trans_delta = np.full(n, np.nan)
    rot_bound = np.zeros(n, bool); trans_bound = np.zeros(n, bool); degenerate = np.zeros(n, bool)
    mount_r = np.full((n, 3, 3), np.nan); mount_t = np.full((n, 3), np.nan)
    receipt = np.full(n, np.nan)
    for i, row in enumerate(rows):
        reason[i] = str(row.get('reason') or '')
        registration[i] = str(row.get('wristRegistration') or '')
        if row.get('gloveReceiptS') is not None:
            receipt[i] = float(row['gloveReceiptS'])
        points = row.get('wristLocalPoints')
        if points is not None:
            local[i] = np.asarray(points, float); hand_valid[i] = bool(np.isfinite(local[i]).all())
        m = _pose(row.get('worldFromWrist'))
        if m is not None:
            w2w[i] = m; wrist_valid[i] = True
            if hand_valid[i]:
                world[i] = local[i] @ m[:3, :3].T + m[:3, 3]
        for k, item in enumerate((row.get('evidence') or [])[:5]):
            if item.get('status') == 'derived_from_emf':
                sensor_derived[i, k] = True
                residual[i, k] = float(item.get('endpoint_error_m', np.nan))
                reachable[i, k] = bool(item.get('endpoint_reachable_by_chain_lengths'))
                bone_error[i, k] = float(item.get('max_bone_length_error_m', np.nan))
        fit = row.get('emfMountFit')
        if fit:
            rot_delta[i] = fit['rotationDeltaDeg']; trans_delta[i] = fit['translationDeltaM']
            rot_bound[i] = bool(fit['rotationBoundActive']); trans_bound[i] = bool(fit['translationBoundActive'])
            degenerate[i] = bool(fit['rotationGeometryDegenerate'])
            mount_r[i] = np.asarray(fit['rotationEmfFromWrist'], float); mount_t[i] = np.asarray(fit['translationEmfFromWristM'], float)
    arrays = dict(source_times_s=t, wrist_local_points=local, world_points_m=world, world_from_wrist=w2w,
                  wrist_valid=wrist_valid, hand_valid=hand_valid, world_valid=hand_valid & wrist_valid,
                  wrist_registration=registration, frame_reason=reason, glove_receipt_s=receipt,
                  emf_sensor_derived=sensor_derived, fabrik_endpoint_error_m=residual, fabrik_endpoint_reachable=reachable,
                  fabrik_max_bone_length_error_m=bone_error,
                  emf_mount_rotation_delta_deg=rot_delta, emf_mount_translation_delta_m=trans_delta,
                  emf_mount_rotation_bound_active=rot_bound, emf_mount_translation_bound_active=trans_bound,
                  emf_mount_geometry_degenerate=degenerate, emf_mount_rotation_emf_from_wrist=mount_r,
                  emf_mount_translation_emf_from_wrist_m=mount_t, finger_names=np.array(FINGERS),
                  # Field names shared with the 03 clean hand, read by the page (workflow_segment_view.view).
                  source_joints_reference_m=world, source_hand_valid=hand_valid & wrist_valid,
                  finger_joint_chains=np.array([json.dumps(list(c)) for c in CHAINS]))
    if touch is not None:
        arrays.update(tactile_counts=np.asarray(touch['counts'], float), tactile_valid=np.asarray(touch['valid'], bool),
                      contact_active=np.asarray(touch['contact_active'], bool),
                      contact_confidence=np.asarray(touch['contact_confidence'], float),
                      tactile_near_saturation=np.asarray(touch['near_saturation'], bool),
                      grasp_active=np.asarray(touch['grasp_active'], bool),
                      hand_aperture_phase=np.asarray(touch['hand_aperture_phase'], np.int8),
                      hand_aperture_phase_names=np.array([str(x) for x in touch.get('phase_names') or ()]))
        if touch.get('site_counts') is not None:
            v = np.asarray(touch['valid'], bool)
            arrays.update(touch_site_ids=np.array([str(x) for x in touch['site_ids']]),
                          touch_site_finger=np.array([str(x) for x in touch['site_finger']]),
                          touch_site_segment=np.array([str(x) for x in touch.get('site_segment') or ()]),
                          touch_site_face=np.array([str(x) for x in touch.get('site_face') or ()]),
                          touch_site_layout_sha=np.array(str(touch.get('site_layout_sha') or '')),
                          touch_site_counts=np.asarray(touch['site_counts'], np.float32),
                          touch_site_contact=np.asarray(touch['site_contact'], bool) & v[:, None],
                          touch_site_contact_state=np.where(v[:, None], np.asarray(touch['site_contact_state'], np.int8), -1).astype(np.int8),
                          touch_site_contact_confidence=np.asarray(touch['site_intensity'], np.float32),
                          touch_site_near_saturation=np.asarray(touch['site_near_saturation'], bool) & v[:, None])
    else:
        arrays.update(tactile_counts=np.full((n, 5), np.nan), tactile_valid=np.zeros(n, bool),
                      contact_active=np.zeros((n, 5), bool), contact_confidence=np.zeros((n, 5)),
                      tactile_near_saturation=np.zeros((n, 5), bool), grasp_active=np.zeros(n, bool),
                      hand_aperture_phase=np.zeros(n, np.int8), hand_aperture_phase_names=np.array([]))
    return arrays


def summary(arrays):
    def stats(v):
        v = np.asarray(v, float); v = v[np.isfinite(v)]
        return dict(count=int(v.size), median=float(np.median(v)) if v.size else None,
                    p95=float(np.quantile(v, .95)) if v.size else None, max=float(v.max()) if v.size else None)
    reasons = {}
    for r in arrays['frame_reason']:
        if r:
            reasons[str(r)] = reasons.get(str(r), 0) + 1
    return dict(frames=int(len(arrays['source_times_s'])), handValidFrames=int(arrays['hand_valid'].sum()),
                wristValidFrames=int(arrays['wrist_valid'].sum()), worldValidFrames=int(arrays['world_valid'].sum()),
                missingReasons=reasons,
                fabrikEndpointErrorM={f: stats(arrays['fabrik_endpoint_error_m'][:, k]) for k, f in enumerate(FINGERS)},
                unobservedSensorFrames={f: int((arrays['hand_valid'] & ~arrays['emf_sensor_derived'][:, k]).sum()) for k, f in enumerate(FINGERS)},
                mountRotationDeltaDeg=stats(arrays['emf_mount_rotation_delta_deg']),
                mountTranslationDeltaM=stats(arrays['emf_mount_translation_delta_m']),
                mountBoundFrames=dict(rotation=int(arrays['emf_mount_rotation_bound_active'].sum()),
                                      translation=int(arrays['emf_mount_translation_bound_active'].sum())),
                contactFrames={f: int(arrays['contact_active'][:, k].sum()) for k, f in enumerate(FINGERS)},
                graspFrames=int(arrays['grasp_active'].sum()))


def publish(view, clip, job_id, arrays, delivery, grid, inputs, report, code, touch_map_sha256=None, input_ports_sha256=None,
            touch_regions=None, files=None, pointer_fields=None, receipt_fields=None, method_id=METHOD_ID):
    """Write the version folder and the pointer. arrays must be on the delivery grid."""
    spec = METHODS[method_id]
    pointer_name = f'manifest-03-{method_id}-30hz.json'
    view = Path(view)
    if not re.fullmatch(r'[a-z][a-z0-9_-]{0,47}', clip) or not re.fullmatch(r'[0-9a-f]{16}', job_id):
        raise ValueError('Invalid segment or job id')
    if delivery.get('clip') != clip or delivery.get('status') != 'complete':
        raise ValueError('01 delivery is not complete for this segment')
    if not np.array_equal(np.asarray(arrays['source_times_s'], float), np.asarray(grid, float)):
        raise ValueError(f'03 {method_id} arrays are not on the 01 delivery grid')
    computed = _data_root.data_dir(view) / 'viewer/computed' / clip
    out = computed / 'versions' / f'{job_id}-03-{method_id}'
    out.mkdir(parents=True, exist_ok=False)
    npz = out / f'{spec["stem"]}.npz'
    np.savez_compressed(npz, **arrays)
    rel = lambda q: _data_root.rel(Path(q), view).as_posix()
    world_id = (delivery.get('worldFrame') or {}).get('worldId')
    bind = dict(clip=clip, methodId=method_id, outputHz=30, samplingIdentitySha256=delivery['samplingIdentitySha256'],
                deliverySha256=delivery['deliverySha256'], touchMapSha256=touch_map_sha256,
                inputPortsSha256=input_ports_sha256)
    receipt = dict(schema=spec['schema'], owner='03', status='complete', jobId=job_id, frame='recording_world', units='m',
                   worldId=world_id, arraysUrl=rel(npz), arraysSha256=_sha(npz), inputs=inputs,
                   code=[dict(path=str(c), sha256=_sha(c)) for c in code], report=report,
                   cleaned=False, gapsFilled=False, rawObservationsModified=False, calibratedUncertainty=False,
                   method=spec['method'],
                   handAperturePhaseNames=[str(x) for x in arrays.get('hand_aperture_phase_names', [])], touchRegions=touch_regions, **bind)
    for name, data in (files or {}).items():          # e.g. hand-surface-30hz.npz (bytes)
        if not re.fullmatch(r'[a-z0-9][a-z0-9_.-]{0,63}\.(json|npz)', name) or name.startswith(spec['stem'] + '.'):
            raise ValueError('Invalid 03 file name')
        with (out / name).open('xb') as f:
            f.write(data)
    receipt.update(receipt_fields or {}); receipt.update(pointer_fields or {})
    import sys
    compute = str(Path(__file__).resolve().parents[1] / 'outputs/toporetarget-human-pilot-20261026/viewer/compute')
    if compute not in sys.path:
        sys.path.append(compute)
    from hand03_clean_v2 import prune_plan, prune_run
    stale, previous = prune_plan(computed, clip, method_id, out, computed / pointer_name)
    receipt['prunedVersions'] = [p.name for p in stale]
    receipt['keptPreviousVersion'] = previous.name if previous else None
    receipt_path = out / f'{spec["stem"]}.json'
    with receipt_path.open('x', encoding='utf8') as f:
        json.dump(receipt, f, ensure_ascii=False, allow_nan=False, indent=1, default=str)
    pointer = dict(schema=spec['index'], status='complete', owner='03', jobId=job_id, frame='recording_world',
                   worldId=world_id, units='m', arraysUrl=receipt['arraysUrl'], arraysSha256=receipt['arraysSha256'],
                   receiptUrl=rel(receipt_path), receiptSha256=_sha(receipt_path), **bind, **(pointer_fields or {}))
    target = computed / pointer_name
    from workflow_delivery_freshness import replace_pointer   # check first; a failing pointer leaves the old one in place
    replace_pointer(target, pointer, delivery, clip=clip, root=view)
    prune_run(stale, computed, target)
    return pointer
