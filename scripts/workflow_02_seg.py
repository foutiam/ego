"""02 object tracking for registered recording segments (seg-...), on the 01 delivery.

Thin input layer: `delivery()` reads the 01 delivery (manifest-01-delivery.json, draft contract
ego-01-delivery-v1; before it exists, the 01 interval from prepared_interval) and returns what 02 needs:
per exposure the two camera images, cam0-from-world pose, 01 wrist/hand sites in the world frame,
plus the recording calibration, the recording world id and the recorded object
profile. Only this function knows the 01 field names, so it can follow the final 01 contract.

Executors (02-owned, 2026-11-29): layer 1 object_perception_base (compute/s02_base.py: S4 target identity, SAM 2.1
masks, FoundationStereo depth, contact), layer 2 scene_support_02_base (compute/s02_support.py), layer 3
object_pose_measure_02 (compute/s02_pose_measure.py: FoundationPose per exposure), then S4 + touch v3
(compute/s4v3_pipeline.py) and the vision-only evidence (compute/s02_evidence.py). S1 / S12 / S2 / S4 track /
V6 / V7 / V7-new are retired (code archived under backup/retired-methods-20261129).
Poses are in the 01 recording world frame. Values are uncalibrated estimates.
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import hashlib
import json
from pathlib import Path
import subprocess
import time
import os
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VIEWER = ROOT / 'outputs/toporetarget-human-pilot-20261026/viewer'
COMPUTE = VIEWER / 'compute'
if str(COMPUTE) not in sys.path:
    sys.path.append(str(COMPUTE))       # s02_seg_source (shared result-URL rule) and the 02 compute helpers
if str(ROOT / 'code') not in sys.path:
    sys.path.append(str(ROOT / 'code'))  # project packages (ego_capture, visuotactile) that workflow_segments imports
GPU_PYTHON = _data_root.env_python('perception-gpu')     # configs/envs.json (merged env after the switch)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


REQUIRED_PORTS = ('images', 'camera')       # required 01 ports; the object model is resolved by 02 (s02_object_model)
OPTIONAL_PORTS = ('handSamples', 'support')  # 01 support is only an optional prior; tactile is 03's, never read by 02


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def delivery(segment, interval, calibration_path):
    """The 01 delivery seen by 02 (manifest-01-delivery.json when present, else the 01 interval).

    Only this function and _manifest_frames know 01 field names (contract ego-01-delivery-v1 draft).
    """
    manifest_path = _data_root.viewer_data() / 'computed' / segment.key / 'manifest-01-delivery.json'
    if manifest_path.is_file():
        return _from_manifest(segment, _read(manifest_path), manifest_path, calibration_path)
    world = interval.get('worldFrame') or {}
    frames = [_frame(f.get('time_s'), f.get('cameras') or [], f.get('cameraFromWorld'), f.get('sdkWorldPointsM'),
                     None) for f in interval.get('frames', [])]
    meta = interval.get('recordingMetadata') or {}
    return dict(segment=segment.key, recordingId=segment.recording_id, worldId=world.get('worldId'),
                worldStatus=world.get('status'), frames=frames, objectId=meta.get('objectId'),
                calibrationPath=str(calibration_path),
                calibrationSha256=_sha(calibration_path) if Path(calibration_path).is_file() else None,
                deliverySha256=hashlib.sha256(json.dumps(interval.get('files', {}), sort_keys=True).encode()).hexdigest(),
                samplingIdentitySha256=None, grid=None, ports={}, deliveryMissing=[], source='01 interval (pre-contract)')


def _frame(time_s, cameras, pose, hand_points, _unused=None, absolute=False, wrist=None):
    hands = [np.asarray(p, float).reshape(-1, 3) for p in (hand_points or {}).values()]
    return dict(time_s=float(time_s), images=[str(c if absolute else _data_root.join(ROOT, c)) for c in cameras[:2]],
                camera=dict(valid=True, R_cam_from_reference=pose['rotation'], t_cam_from_reference_m=pose['translationM'])
                if pose else dict(valid=False),
                hand_world=np.vstack(hands) if hands else None, wrist=wrist)


class NeedsInput(ValueError):
    """Declared 01 inputs are missing; run() reports status needs_input with this message."""

    def __init__(self, missing):
        self.missing = list(dict.fromkeys(missing))
        super().__init__('02 缺少 01 交付或物体档案：' + '；'.join(self.missing))


STEREO_IMAGE_SCHEMAS = ('ego-paired-frames-jsonl',)
HEVC_SCHEMAS = ('ego-camera-packets-hevc-jsonl',)
WORK_WIDTH = 960   # 02 working resolution (masks, fits, occluders, MoGe); CupModel scales intrinsics to it
CAMERA_SCHEMAS = ('ego-recording-world-v1', 'ego-segment-world-v1')  # same frames[] format
HAND_SCHEMAS = ('ego-glove-raw',)
MODEL_PRIOR_SCHEMAS = ('ego-07-object-prior',)


def _port_file(port):
    path = _data_root.join(ROOT, port['path'])
    if not path.is_file():
        raise NeedsInput(['01 port file missing: ' + port['path']])
    if port.get('sha256') and _sha(path) != port['sha256']:
        raise NeedsInput(['01 port file changed since the delivery: ' + port['path']])
    return path


def _from_manifest(segment, m, manifest_path, calibration_path):
    """Read the raw files the delivery ports point at, dispatching on each port's schema."""
    if m.get('schema') != 'ego-01-delivery-v1' or m.get('clip') != segment.key:
        raise ValueError('01 delivery manifest belongs to another segment or schema')
    ports = m.get('ports') or {}
    missing = [f"01 port {x['port']}: {x.get('reason')}" for x in m.get('missing') or []
               if not x.get('optional') and x.get('port') in REQUIRED_PORTS + ('worldFrame',)]
    records = (m.get('sampling') or {}).get('frames') or []
    if _dev_window():
        records = records[_dev_window()]
    images, cams, wrists, object_id, wrist_pose = {}, {}, {}, None, {}
    port = ports.get('images') or {}
    grid_source = (m.get('sampling') or {}).get('gridSource')
    decode = None
    image_source = None
    # 01 preview caches are never a compute source; images come from camera.bin via the images port.
    if port.get('status') == 'ready' and port.get('schema') in HEVC_SCHEMAS and grid_source != 'preview_pairs':
        # Full-rate grid: exact exposures decoded from the raw HEVC stream on demand (ensure_images).
        cache = _data_root.viewer_data() / 'computed' / segment.key / 'perception-cache' / 'frames'
        decode = dict(kind='hevc', port=port, dest=str(cache))
        image_source = dict(port='images', schema=port.get('schema'), decoder='compute/s02_hevc_frames.py')
        for rec in (m.get('sampling') or {}).get('frames') or []:
            images[str(rec['left_device_ns'])] = (cache / 'cam0' / f"{int(rec['left_device_ns'])}.jpg",
                                                  cache / 'cam1' / f"{int(rec['right_device_ns'])}.jpg")
        port = {}
    elif port.get('status') == 'ready' and port.get('schema') in HEVC_SCHEMAS:
        port = dict(port.get('previewIndex') or {}, status='ready')
    if port.get('status') == 'ready':
        if port.get('schema') in STEREO_IMAGE_SCHEMAS:
            paired = _port_file(port)
            derived = paired.parent
            for line in paired.read_text(encoding='utf8').splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r.get('image1'):
                        images[str(r['device_ns'])] = (derived / r['image'], derived / r['image1'])
        else:
            missing.append(f"two-eye images (01 images port schema {port.get('schema')!r} is not a stereo pair index)")
    port = ports.get('camera') or {}
    if port.get('status') == 'ready':
        if port.get('schema') in CAMERA_SCHEMAS:
            world = _read(_port_file(port))
            dev_world = os.environ.get('EGO02_DEV_WORLD')
            if dev_world:
                # development only (with EGO02_DEV_OUT): cameraFromWorld from a dev rebuild of the 01 board world with
                # the same head-stereo profile as EGO02_DEV_STEREO; a pose missing there stays the delivered one
                if not os.environ.get('EGO02_DEV_OUT'):
                    raise ValueError('EGO02_DEV_WORLD is development-only (set EGO02_DEV_OUT)')
                dev = {str(f['leftDeviceNs']): f.get('cameraFromWorld') for f in _read(Path(dev_world)).get('frames', [])}
                world = dict(world, frames=[dict(f, cameraFromWorld=dev.get(str(f['leftDeviceNs'])) or f.get('cameraFromWorld'))
                                            for f in world.get('frames', [])])
            cams = {str(f['leftDeviceNs']): f.get('cameraFromWorld') for f in world.get('frames', [])}
        else:
            missing.append(f"01 camera port schema {port.get('schema')!r} is not supported")
    port = ports.get('handSamples') or {}
    if port.get('status') == 'ready' and port.get('schema') in HAND_SCHEMAS:
        # The wrist pose per grid frame is carried in the delivery itself (glove.bin is 03's input).
        for w in port.get('wrists') or []:
            if w.get('worldFromWrist'):
                wrists[str(w['leftDeviceNs'])] = {'wrist': [w['worldFromWrist']['translationM']]}
                wrist_pose[str(w['leftDeviceNs'])] = (np.asarray(w['worldFromWrist']['rotation'], float),
                                                      np.asarray(w['worldFromWrist']['translationM'], float))
    # Object model (2026-12-01): 02 no longer chooses it. The 1.5 node (manifest-015-object-model.json, written by
    # compute/s015_object_model.py) provides it; reconstructing / failed use the model in force (previousSelection).
    # No manifest, or status missing: needs_input.
    object_model = object_model_now(segment.key, m)
    if object_model:
        object_id = object_model['modelId']
    else:
        missing.append('no object model selected in 1.5 (1.5 物体模型节点未选择模型)')
    frames = []
    for rec in records:
        key = str(rec['left_device_ns'])
        left, right = (tuple(images.get(key, (None, None))) + (None, None))[:2]
        if right is not None and rec.get('right_device_ns') is not None and Path(right).stem != str(rec['right_device_ns']):
            candidate = Path(right).with_name(f"{rec['right_device_ns']}{Path(right).suffix}")
            right = candidate if candidate.is_file() else right
        missing_eyes = [eye for eye, q in enumerate((left, right)) if q is None]
        frame = _frame(rec['time_s'], [str(p) for p in (left, right) if p is not None], cams.get(key),
                       wrists.get(key), None, absolute=True, wrist=wrist_pose.get(key))
        frame['missingEyes'] = missing_eyes
        frames.append(frame)
    world = m.get('worldFrame') or {}
    sampling = m.get('sampling') or {}
    return dict(segment=segment.key, recordingId=m.get('recordingId'), worldId=world.get('worldId'),
                upWorld=world.get('gUpWorld'), upSource=(world.get('gUpSource') or {}).get('kind'),
                headStereoCalibration=m.get('headStereoCalibration'),   # 01 contract v1.1 (s02_seg_source.stereo_calibration)
                worldHeadStereoProfile=world.get('headStereoProfile'),   # 01 worldFrame: profile the world was built with
                boardAboveTableM=m.get('boardAboveTableM'),             # 01 QC board carrier height (s02_support)
                exoObservations=m.get('exoObservations'),               # optional EXO, older deliveries (s02_seg_source.exo_view)
                exoCamera=m.get('exoCamera'),                           # 01 EXO port ego-01-exo-camera-v1 (present true / false)
                tactile='not used by 02 (tactile is owned by 03; 04 cross-checks 03 grip_phase)',
                worldStatus=world.get('status'), frames=frames, objectId=object_id,
                objectModel=object_model, objectModelSource=(object_model or {}).get('source', 'none'),
                calibrationPath=str(calibration_path),
                calibrationSha256=_sha(calibration_path) if Path(calibration_path).is_file() else None,
                expectedCalibrationSha256=world.get('calibrationSha256'),
                deliverySha256=m.get('deliverySha256'), samplingIdentitySha256=m.get('samplingIdentitySha256'),
                grid=([float(t) for t in sampling.get('frameGrid') or []][_dev_window() or slice(None)]) or None,
                ports={k: (v or {}).get('status') for k, v in ports.items()}, deliveryMissing=missing,
                deliveryStatus=m.get('status'), source=str(manifest_path), decode=decode, gridSource=grid_source,
                imageSource=image_source or dict(port='images', schema=(ports.get('images') or {}).get('schema')))


def ensure_images(view, check=lambda: None):
    """Decode the delivery's exact stereo exposures from raw HEVC if the grid is full rate (idempotent)."""
    spec = view.get('decode')
    if not spec:
        return 0
    wanted = [set(), set()]
    for f in view['frames']:
        for eye, path in enumerate(f['images'][:2]):
            if not Path(path).is_file():
                wanted[eye].add(int(Path(path).stem))
    if not any(wanted):
        return 0
    if str(COMPUTE) not in sys.path:
        sys.path.insert(0, str(COMPUTE))
    from s02_hevc_frames import decode_exposures
    got = decode_exposures(spec['port'], wanted, spec['dest'], project=ROOT, check=check)
    # An exposure that does not decode keeps its slot with a blank placeholder (empty mask, no fit).
    import cv2
    blank = Path(spec['dest']) / 'missing-eye.jpg'
    for f in view['frames']:
        for eye, path in enumerate(f['images'][:2]):
            if not Path(path).is_file():
                if not blank.is_file():
                    blank.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(blank), np.zeros((540, 960, 3), np.uint8))
                f['images'][eye] = str(blank)
                f.setdefault('missingEyes', []).append(eye)
    return len(got)


def requirements(view, profile=None):
    """Missing declared required 01 ports / object profile; empty list = runnable. Optional ports never block."""
    missing = list(view.get('deliveryMissing') or [])
    for port in REQUIRED_PORTS:
        if view.get('ports') and view['ports'].get(port) != 'ready':
            missing.append('01 port ' + port)
    if view['worldStatus'] != 'available' or not view['worldId']:
        missing.append('01 recording world frame')
    if not any(f['camera']['valid'] for f in view['frames']):
        missing.append('01 camera poses (cameraFromWorld)')
    if not view['frames'] or not all(len(f['images']) == 2 and all(Path(p).is_file() for p in f['images'])
                                     for f in view['frames']):
        missing.append('two-eye images for every exposure')
    if view['calibrationSha256'] is None or (view.get('headStereoCalibration') or {}).get('source') == 'unavailable':
        missing.append('recording stereo calibration')
    elif view.get('expectedCalibrationSha256') and view['expectedCalibrationSha256'] != view['calibrationSha256']:
        missing.append('recording calibration differs from the one the 01 world frame was built with')
    if profile is None:
        missing.append('recorded object profile: cup dimensions (height, rim and bottom diameter) or a 07 mesh')
    if len(view['frames']) < 10:
        missing.append('at least 10 exposures')
    return list(dict.fromkeys(missing))


def write_pointer(view, method, rows, out, extra=None):
    """02 result pointer under viewer/computed/<seg>/ with the contract fields (01 draft, section 3)."""
    times = np.array([r['time_s'] for r in rows])
    if view.get('grid'):
        grid = np.asarray(view['grid'], float)
    elif len(times) > 1:
        grid = times[0] + np.arange(int(np.floor((times[-1] - times[0]) * 30 + 1e-8)) + 1) / 30
    else:
        grid = times
    valid = np.array([r['valid'] for r in rows])
    C = np.array([r['center_reference_m'] if r['valid'] else [np.nan] * 3 for r in rows], float)
    A = np.array([r['axis_reference'] if r['valid'] else [np.nan] * 3 for r in rows], float)
    out_rows = []
    for g in grid:
        j = int(np.searchsorted(times, g))
        lo, hi = max(0, j - 1), min(len(times) - 1, j)
        if abs(times[hi] - g) < 1e-7:
            lo = hi                       # exact exposure on the grid: no interpolation
        ok = bool(valid[lo] and valid[hi] and times[hi] - times[lo] <= .2 + 1e-9)
        c = a = None
        if ok:
            w = 0. if hi == lo else (g - times[lo]) / (times[hi] - times[lo])
            c = (1 - w) * C[lo] + w * C[hi]
            a = (1 - w) * A[lo] + w * A[hi]
            a = a / np.linalg.norm(a)
        conditional = bool(ok and (rows[lo].get('conditional_prediction') or rows[hi].get('conditional_prediction')))
        out_rows.append(dict(time_s=float(g), valid=ok, center_reference_m=c.tolist() if ok else None,
                             axis_reference=a.tolist() if ok else None, methodId=method, axial_yaw_observable=False,
                             conditional_prediction=conditional, interpolated=bool(ok and hi != lo)))
    exposures = out / 'exposures.json'
    exposures.write_text(json.dumps(dict(schema='ego-02-exposures-v1', clip=view['segment'], methodId=method,
                                         frame='recording_world', units='m', samplingIdentitySha256=view.get('samplingIdentitySha256'),
                                         frames=rows)), encoding='utf8')
    sidecar = out / 'object-30hz.json'
    sidecar.write_text(json.dumps(dict(schema='ego-02-seg-30hz-v1', clip=view['segment'], sourceKind='object', outputHz=30,
                                       samplingIdentitySha256=view.get('samplingIdentitySha256'), frames=out_rows)),
                       encoding='utf8')
    name = {'object_contact_s1_sam2gd': 'manifest-s1-sam2gd-30hz.json',
            'object_contact_s12_fused': 'manifest-s12-fused-30hz.json'}.get(method)
    if name is None:
        return None
    from s02_seg_source import page_url
    bases = set()

    def rel(q):
        url, b = page_url(q)
        bases.add(b)
        return url
    solver = {'object_contact_s1_sam2gd': 's1-v2-sam2gd-anchor-from-left-eye-support-split-stereo-identity+per-exposure-stereo-silhouette-fit',
              'object_contact_s12_fused': 's12-v3-seg: stereo-silhouette-fit + hold phases (visual co-motion) + 01-hand identity + wrist-rigid hold transfer + RTS'}
    pointer = dict(schema='ego-02-seg-result-v1', status='complete', clip=view['segment'], methodId=method, outputHz=30,
                   solverVersion=solver.get(method), tactile=view.get('tactile'), holdPhases=view.get('holdInfo'),
                   imageSource=view.get('imageSource'),
                   samplingIdentitySha256=view.get('samplingIdentitySha256'), deliverySha256=view.get('deliverySha256'),
                   deliverySource=view.get('source'), frame='recording_world', units='m',
                   objectSidecarUrl=rel(sidecar), objectSidecarSha256=_sha(sidecar),
                   v7ExposureUrl=rel(exposures), v7ExposureSha256=_sha(exposures),
                   sourceExposureFrames=len(rows), outputFrames=len(out_rows),
                   objectValidFrames=sum(r['valid'] for r in out_rows), confidenceCalibrated=False, **(extra or {}))
    if 'dev' in bases:
        pointer['urlBase'] = 'dev'
    elif 'abs' in bases:
        pointer['urlBase'] = 'abs'           # result files outside the page (tests / scratch): absolute paths
    target = _result_dir(view['segment']) / name
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix('.tmp')
    tmp.write_text(json.dumps(pointer, ensure_ascii=False), encoding='utf8')
    from s02_seg_source import replace_file
    replace_file(tmp, target)
    return target


def object_profile(object_id):
    """Object dimensions for 02: the 07 cup profile (height / rim / bottom diameter) when the catalog has one; else
    (2026-12-01, non-cup models such as a carton or a 1.5 reconstruction) the extents of the model's mesh
    ({height_m = extent along the mesh z, extentsM, shape 'mesh'}); None when neither exists. The current 02 chain
    (ObjectModel) reads the mesh itself; only reports use height_m."""
    sys.path[:0] = [str(ROOT / 'code'), str(ROOT / 'scripts')]
    from ego_object_priors import resolve
    try:
        g = dict(resolve(object_id)['geometryMeters'])
    except (ValueError, KeyError, TypeError):
        g = {}
    need = ('height_m', 'rim_diameter_m', 'bottom_diameter_m')
    if all(isinstance(g.get(k), (int, float)) and g[k] > 0 for k in need):
        return g
    return _mesh_profile(object_id)


def _mesh_profile(object_id):
    """Extents of the newest objects07/<id>/*/descriptor.json mesh, or of a 1.5 segment-local reconstruction."""
    lib = sorted((_data_root.viewer_data() / 'objects07' / str(object_id)).glob('*/descriptor.json'))
    if not lib and str(object_id).startswith('rec-'):
        key12 = str(object_id).rsplit('-', 1)[-1]
        lib = sorted(VIEWER.glob(f'computed/*/015-reconstruct/{key12}*/**/model/*/descriptor.json'))
    if not lib:
        return None
    try:
        desc = json.loads(lib[-1].read_text(encoding='utf8'))
        V = [[float(x) for x in line.split()[1:4]] for line in (lib[-1].parent / desc['mesh_path']).read_text(encoding='utf8').splitlines()
             if line.startswith('v ')]
    except (OSError, ValueError, KeyError):
        return None
    if len(V) < 4:
        return None
    V = np.asarray(V, float)
    ext = V.max(0) - V.min(0)
    return dict(height_m=float(ext[2]), extentsM=[float(x) for x in ext], shape='mesh', source=str(_data_root.rel(lib[-1], VIEWER.parent)))



def write_prompts(view, model, out_dir, occluders=None, name='prompts.json'):
    """S1 segmenter prompts from the delivery; occluders = {(index, eye): mask path} from s02_hand_occluders."""
    frames = []
    for i, f in enumerate(view['frames']):
        # The segmenter's 01-hand identity re-prompt needs hold phases, which 02 only knows after the fits
        # (visual co-motion); the first pass therefore runs without hand evidence (see second_pass_identity).
        eyes = [dict(source_image=p, occluder_path=(occluders or {}).get((i, k)), marker_exclusion_path=None, projection_box=None,
                     projection_center=None, target_hand_2d=None) for k, p in enumerate(f['images'])]
        frames.append(dict(index=i, time_s=f['time_s'], eyes=eyes))
    payload = dict(schema='s1-sam2gd-prompts-v1', clip=view['segment'], targetRevision='default',
                   samplingIdentitySha256=view.get('samplingIdentitySha256'), targetSelectionMode='automatic',
                   anchor_index=None, anchor_click=None, frames=frames,
                   # Content only (images, sampling): a delivery change in other ports must not invalidate cached masks.
                   delivery=dict(recordingId=view['recordingId'], worldId=view['worldId']))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    path.write_text(json.dumps(payload), encoding='utf8')
    return path



def triangulate_seed(model, frame, boxes):
    """Rough cup centre from the two eyes' mask-box centres (seed for the silhouette fit)."""
    from ego_capture.hand_openxr_tracking import undistort_to_normalized
    rays = []
    for k, b in enumerate(boxes):
        c = np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]], float)
        n = np.asarray(undistort_to_normalized(c, model.cams[k]), float).reshape(-1)[:2]
        rays.append(np.array([n[0], n[1], 1.]) / np.linalg.norm([n[0], n[1], 1.]))
    # Eye 1 ray in cam0: p0 = r10^T (p1 - t10).
    o1 = -model.r10.T @ model.t10
    d1 = model.r10.T @ rays[1]
    d0 = rays[0]
    w = -o1
    a, b_, c = d0 @ d0, d0 @ d1, d1 @ d1
    d, e = d0 @ w, d1 @ w
    den = a * c - b_ * b_
    if abs(den) < 1e-9:
        return None
    s = (b_ * e - c * d) / den
    u = (a * e - b_ * d) / den
    p_cam0 = .5 * (s * d0 + (o1 + u * d1))
    R = np.asarray(frame['camera']['R_cam_from_reference'], float)
    t = np.asarray(frame['camera']['t_cam_from_reference_m'], float)
    return R.T @ (p_cam0 - t), R.T @ np.array([0., -1., 0.])


HOLD = dict(min_visible_outline=.35, identity_m=.25, min_rigid=3)
HOLD_SM = dict(window_s=.25, rel_std_m=.02, reach_m=.25, noise_k=4., noise_floor_m=.008, rest_n=5, max_gap_s=.4,
               min_motion_m=.03, sustain_n=3, sustain_s=.3, grip_tol_m=.04, transit_k=2., ext_max_s=.5,
               unseen_motion_s=.6)


def _runs(flags):
    runs, cur = [], []
    for i, f in enumerate(flags):
        if f:
            cur.append(i)
        elif cur:
            runs.append(cur)
            cur = []
    return runs + ([cur] if cur else [])


def _spans(mask):
    return [(r[0], r[-1]) for r in _runs(mask)]


def hold_phases(view, times, centers, ok, cfg=None):
    """Hold phases from vision and the 01 wrist only (holdSource=visual_comotion); 02 never reads tactile.

    State machine rest -> grasp -> hold -> release -> rest:
      * rest poses and their fit noise from the first / last fits; the motion span runs from the first
        sustained (sustain_s) departure from the start rest beyond max(noise_k * noise, noise_floor_m) to
        the last sustained absence from the end rest;
      * the grip offset is the cup in the 01 wrist frame while clearly in transit; an exposure is held when
        the wrist-frame cup position is stable over +-window_s and within grip_tol_m of that offset;
      * the hold covers the motion span between its first and last held exposure (the cup cannot move
        unheld, so missing fits / wrist gaps there are bridged), plus held exposures touching it at most
        ext_max_s before the departure / after the arrival (grasp onset, set-down before release).
    `ok` marks stereo-identity-checked fits (conditional low-outline fits included for continuity).
    """
    cfg = cfg or HOLD_SM
    n = len(times)
    hold = np.zeros(n, bool)
    idx = np.flatnonzero(ok)
    info = dict(holdSource='visual_comotion', detector='rest_grasp_hold_release_v2', config=dict(cfg))
    if len(idx) < 2 * cfg['rest_n']:
        info.update(holdExposures=0, reason='too few cup fits')
        return hold, info
    # Rest poses and their noise from the first / last fits.
    s_idx, e_idx = idx[:cfg['rest_n']], idx[-cfg['rest_n']:]
    start, end = np.median(centers[s_idx], 0), np.median(centers[e_idx], 0)
    noise = max(np.median(np.linalg.norm(centers[s_idx] - start, axis=1)),
                np.median(np.linalg.norm(centers[e_idx] - end, axis=1)))   # median: robust to single bad fits
    thr = max(cfg['noise_k'] * noise, cfg['noise_floor_m'])
    dS = np.linalg.norm(centers - start, axis=1)
    dE = np.linalg.norm(centers - end, axis=1)
    if np.linalg.norm(end - start) < cfg['min_motion_m'] and np.nanmax(np.minimum(dS, dE)) < cfg['min_motion_m']:
        info.update(holdExposures=0, reason='cup never left rest', restNoiseM=float(noise))
        return hold, info
    # Sustained departure / arrival: k consecutive fits beyond the noise threshold (single outlier fits ignored).
    k = cfg['sustain_n']
    T = times[idx]
    away_s = np.array([np.all(dS[idx[(T >= T[j]) & (T <= T[j] + cfg['sustain_s'])]] > thr) and j + k <= len(idx)
                       for j in range(len(idx))])
    away_e = np.array([np.all(dE[idx[(T <= T[j]) & (T >= T[j] - cfg['sustain_s'])]] > thr) and j >= k - 1
                       for j in range(len(idx))])
    if not away_s.any() or not away_e.any():
        info.update(holdExposures=0, reason='no sustained departure from rest', restNoiseM=float(noise))
        return hold, info
    a, b = int(idx[np.argmax(away_s)]), int(idx[len(idx) - 1 - np.argmax(away_e[::-1])])
    if b < a:
        a, b = b, a
    # Cup position on every exposure (rest poses outside the motion span bridge missing fits).
    C = centers.copy()
    C[:a][~ok[:a]] = start
    C[b + 1:][~ok[b + 1:]] = end
    # Cup in the 01 wrist frame.
    rel = np.full((n, 3), np.nan)
    for i, f in enumerate(view['frames']):
        w = f.get('wrist')
        if w is not None and np.isfinite(C[i]).all():
            R, t = np.asarray(w[0], float), np.asarray(w[1], float)
            rel[i] = R.T @ (C[i] - t)
    fin = np.isfinite(rel[:, 0])
    stable = np.zeros(n, bool)
    for i in np.flatnonzero(fin):
        near = fin & (np.abs(times - times[i]) <= cfg['window_s'])
        if near.sum() >= 3 and np.linalg.norm(rel[near].std(0)) <= cfg['rel_std_m'] and np.linalg.norm(rel[i]) <= cfg['reach_m']:
            stable[i] = True
    # Grip offset: the cup in the wrist frame while clearly in transit (far from both rest poses).
    transit = fin & (np.minimum(dS, dE) > cfg['transit_k'] * thr)
    transit[:a] = False; transit[b + 1:] = False
    template = np.median(rel[transit], 0) if transit.sum() >= 3 else None
    # Held = stable in the wrist frame at the grip offset (a hand resting beside a static cup is also stable,
    # but not at the grip offset). The hold spans the motion span between the first and last held exposure
    # (the cup cannot move unheld, so missing fits there are bridged) plus held exposures touching it.
    at_grip = stable.copy()
    if template is not None:
        at_grip &= np.linalg.norm(rel - template, axis=1) <= cfg['grip_tol_m']
    st = np.flatnonzero(at_grip[a:b + 1]) + a
    core = np.zeros(n, bool)
    if len(st):
        core[st[0]:st[-1] + 1] = True
    else:
        core[a:b + 1] = True
    # The cup moved unseen inside the motion span (hand fully covering it): it cannot move unheld, so the
    # unobserved part of the span is held as well.
    seen = np.flatnonzero(ok[a:b + 1]) + a
    gaps = [(x, y) for x, y in zip(seen[:-1], seen[1:]) if times[y] - times[x] > cfg['unseen_motion_s']
            and np.linalg.norm(centers[y] - centers[x]) > 2 * thr]
    for x, y in gaps:
        core[x:y + 1] = True
    if gaps:
        on = np.flatnonzero(core)
        core[on[0]:on[-1] + 1] = True
    cand = core | at_grip
    # Bridge short gaps (missing wrist or cup) inside candidate runs.
    runs = _spans(cand)
    for (s0, e0), (s1, e1) in zip(runs, runs[1:]):
        if times[s1] - times[e0] <= cfg['max_gap_s']:
            cand[e0:s1] = True
    # Before the departure / after the arrival a static hand at the grip offset may still only touch the cup:
    # extend at most ext_max_s beyond the motion span.
    lo, hi = times[a] - cfg['ext_max_s'], times[b] + cfg['ext_max_s']
    cand &= (times >= lo) & (times <= hi)
    for s, e in _spans(cand):
        if core[s:e + 1].any():
            hold[s:e + 1] = True
    info.update(holdExposures=int(hold.sum()), restStartCenter=start.tolist(), restEndCenter=end.tolist(),
                restNoiseM=float(noise), departureThresholdM=float(thr),
                motionSpan=[float(times[a]), float(times[b])],
                gripInWristM=None if template is None else template.tolist())
    return hold, info


def hand_identity(view, times, centers, ok, hold):
    """Drop fits far (> identity_m) from where the 01 wrist says the target is: with the hand while held,
    at the grasp place before the first hold, at the release place after the last hold."""
    wrist = [f['wrist'][1] if f.get('wrist') is not None else None for f in view['frames']]
    held = [i for i in np.flatnonzero(hold) if wrist[i] is not None]
    if not held:
        return ok, dict(applied=False, reason='no hold phase with a 01 wrist pose')
    dropped = []
    ok = ok.copy()
    for i in np.flatnonzero(ok):
        if hold[i] and wrist[i] is not None:
            ref = wrist[i]
        elif i < held[0]:
            ref = wrist[held[0]]
        elif i > held[-1]:
            ref = wrist[held[-1]]
        else:
            continue
        if np.linalg.norm(centers[i] - ref) > HOLD['identity_m']:
            ok[i] = False
            dropped.append(int(i))
    return ok, dict(applied=True, droppedExposures=dropped)


def wrist_rigid_fill(view, centers, axes, ok, hold):
    """Inside each hold, exposures without an accepted fit take the hold's median cup-in-wrist pose."""
    filled = 0
    centers, axes, ok = centers.copy(), axes.copy(), ok.copy()
    for run in _runs(hold):
        rel, rel_a = [], []
        for i in run:
            w = view['frames'][i].get('wrist')
            if ok[i] and w is not None:
                rel.append(w[0].T @ (centers[i] - w[1]))
                rel_a.append(w[0].T @ axes[i])
        if len(rel) < HOLD['min_rigid']:
            continue
        rel = np.median(rel, axis=0)
        rel_a = np.asarray(rel_a)
        rel_a = np.median(rel_a * np.sign(rel_a @ rel_a[0])[:, None], axis=0)
        rel_a /= np.linalg.norm(rel_a)
        for i in run:
            w = view['frames'][i].get('wrist')
            if not ok[i] and w is not None:
                centers[i], axes[i], ok[i] = w[0] @ rel + w[1], w[0] @ rel_a, True
                filled += 1
    return centers, axes, ok, dict(filledExposures=filled)



def _consumes_current(seg, pointer):
    """A layered result is current only if the base / support pointers it recorded (consumes: method -> pointer sha256)
    are the current ones."""
    if not pointer.is_file():
        return False
    used = json.loads(pointer.read_text(encoding='utf8')).get('consumes') or {}
    if pointer.name in (POINTERS[S4_TOUCH_V3], POINTERS[EVIDENCE_METHOD]) and not used.get(MEASURE_METHOD):
        return False                    # measure-layer dependents must record the measurement they read
    for method in (BASE_METHOD, SUPPORT_BASE_METHOD) + tuple(k for k in used if k in POINTERS and k not in (BASE_METHOD, SUPPORT_BASE_METHOD)):
        path = _result_dir(seg) / POINTERS[method]
        if method == BASE_METHOD and not used.get(method):
            return False
        if used.get(method) and (not path.is_file() or not _same_result(path, used[method])):
            return False
        if (method == BASE_METHOD and used.get(method) and pointer.name in [POINTERS[m] for m in CONTACT_PORT_USERS]
                and used[method] in (json.loads(path.read_text(encoding='utf8')).get('contactRefreshedFrom') or [])):
            return False                # its per-site contact was refreshed after this result read it
    return True


def _same_result(path, sha):
    """The pointer at path is the result recorded by sha: the same bytes, or the same result rebound since (a rebind
    only rewrites the delivery binding / provenance, recorded in previousPointerSha256)."""
    if _sha(path) == sha:
        return True
    return sha in (json.loads(path.read_text(encoding='utf8')).get('previousPointerSha256') or [])


def _url_of(row, key):
    """File named by a pointer's *Url (shared rule: urlBase 'dev' -> the development root)."""
    from s02_seg_source import url_path
    return url_path(row[key], row)



AUXILIARY = ('object_mesh_s7_parametric', 'scene_camera_smoothing_s3')   # S3 measured support retired 2026-11-30


# 01 ports each 02 result reads (rebinding: a changed delivery with unchanged declared ports keeps the result).
POINTERS = {'object_perception_base': 'manifest-02-base-30hz.json', 'scene_support_02_base': 'manifest-08-support-base-30hz.json',
            'scene_camera_smoothing_s3': 'manifest-08-camera-smoothing.json', 'object_mesh_s7_parametric': 'manifest-07-mesh.json',
            'object_contact_s4_touch_v3': 'manifest-s4-touch-v3-30hz.json', 'object_evidence_02': 'manifest-02-evidence-30hz.json',
            'object_pose_measure_02': 'manifest-02-pose-measure-30hz.json'}
DECLARED_PORTS = {# Layer 1 shared perception (compute/s02_base.py): masks + depth + contact (contact30 from 03 touch-fast,
                  # itself read from the 01 touch port; fallback the 01 glove rule).
                  # Touch: only the 54-channel legacy glove signals (glove_signals.npz, ports.touch.legacyChannels)
                  # are read -- by the 01 glove rule fallback here and by 03 hand03_touch_fast; not the v2 cells.
                  'object_perception_base': ('images', 'camera', 'model', 'handSamples.wrists', 'touch.legacyChannels'),
                  # Layer 2 table support (compute/s02_support.py): reads only layer 1 + the 07 model.
                  'scene_support_02_base': ('images', 'camera', 'model'),
                  'scene_camera_smoothing_s3': ('camera',),
                  'object_mesh_s7_parametric': ('model',),
                  # (V6 / V7-new and their seg input adapter s02_legacy_seg.py were retired on 2026-11-29; archived.)
                  # S4 (SAM 2.1 + FoundationStereo + FoundationPose + GTSAM, compute/s4_pipeline.py): images, camera,
                  # the 07 model and the 01 wrists (target anchoring, hold factors); no tactile, no 03 results.
                  # S4 + touch also reads the 01 touch port (raw glove signals) for contact / regrasp.
                  # S4 + touch v3 (compute/s4v3_pipeline.py): the current S4 + touch result; contact from the 02 base
                  # contact port / 03 hand03_touch_fast (both read the 01 touch port), fallback the 01 glove rule.
                  'object_contact_s4_touch_v3': ('images', 'camera', 'model', 'handSamples.wrists', 'touch.legacyChannels'),
                  # 02 object evidence (compute/s02_evidence.py, role evidence): vision only -- the base's masks / depth
                  # (consumes: its pointer, which carries the base's own indirect 03 contact30 use), the layer-2 support,
                  # the S4 track measurements, the 07 model and the images (re-verification); no wrists, no touch.
                  'object_evidence_02': ('images', 'camera', 'model'),
                  # 02 per-exposure pose measurement (compute/s02_pose_measure.py, prerequisite): FoundationPose on the
                  # base's masks + depth, the 07 model and the images; no touch, no wrists.
                  'object_pose_measure_02': ('images', 'camera', 'model')}


def _result_dir(seg):
    """Same rule as compute/s02_seg_source.result_dir (development mode EGO02_DEV_OUT keeps results unpublished)."""
    if os.environ.get('EGO02_DEV_OUT'):
        path = Path(os.environ['EGO02_DEV_OUT']) / seg
        path.mkdir(parents=True, exist_ok=True)
        return path
    return _data_root.viewer_data() / 'computed' / seg


def _dev_window():
    if str(COMPUTE) not in sys.path:
        sys.path.insert(0, str(COMPUTE))
    from s02_seg_source import dev_window
    return dev_window()


def canonical_sha256(value):
    """Same canonical JSON as scripts/workflow_delivery.canonical_sha256."""
    data = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False, ensure_ascii=False)
    return hashlib.sha256(data.encode('utf-8')).hexdigest()


def input_ports_sha256(manifest, method, seg=None):
    """{declared input: sha256} by the shared freshness rule (whole ports, 'handSamples.wrists', 'port.field').
    'model' is the 02-selected object model: sha256 of {modelId, modelSha256} only (its source is not hashed)."""
    from workflow_freshness import port_hash
    out = {name: port_hash(manifest, name) for name in DECLARED_PORTS[method]}   # imageFrames is never an input
    if 'model' in out:
        out['model'] = object_model_hash(seg or manifest.get('clip'), manifest)
    hs = head_stereo_sha(manifest)
    if hs and method in STEREO_METHODS:
        out[HEAD_STEREO_KEY] = hs          # only when 01 delivers it: existing results keep their port hashes
    if method == SUPPORT_BASE_METHOD and (manifest or {}).get(BOARD_KEY):
        out[BOARD_KEY] = port_hash(manifest, BOARD_KEY)    # only when delivered: older deliveries unchanged
    return out


# 01 QC board carrier height (top-level delivery block boardAboveTableM, 2026-11-30): an input of the 02 support only,
# declared only when the delivery carries it; its hash is integration's port_hash (canonical sha of the block)
BOARD_KEY = 'boardAboveTableM'


def board_state(method, row, manifest):
    """'current' / 'stale' / 'not_used' of a support result against the delivery's boardAboveTableM block."""
    if method != SUPPORT_BASE_METHOD:
        return 'not_used'
    from workflow_freshness import port_hash
    # declared only when the delivery carries the block (port_hash hashes a missing block as the 0 / 'default' value)
    now = port_hash(manifest, BOARD_KEY) if (manifest or {}).get(BOARD_KEY) else None
    used = ((row or {}).get('inputPortsSha256') or {}).get(BOARD_KEY)
    if not now and not used:
        return 'not_used'
    return 'current' if now == used else 'stale'


# 01 versioned head-stereo calibration (delivery contract v1.1 headStereoCalibration): the 02 methods that triangulate /
# compute stereo depth with it record its sha as an input -- only when the delivery carries the field, so results
# made from the device calibration (no field) keep the same recorded ports and stay current.
HEAD_STEREO_KEY = '01:headStereoCalibration'
STEREO_METHODS = ('object_perception_base', 'scene_support_02_base', 'object_pose_measure_02',
                  'object_contact_s4_touch_v3', 'object_evidence_02')


def head_stereo_binding(manifest):
    """{serial, version, sha256} of the head-stereo profile the RECORDING is bound to (01's bindings.json, read through
    head_stereo_profiles; the same rule as the glove touch map: the binding written at capture / post-processing is
    the source of truth), else the profile a v1.1 delivery declares as bound_profile, else None (factory values).
    2026-11-30: 02 follows the recording binding even before the delivery is refreshed."""
    m = manifest or {}
    rec = m.get('recordingId')
    if rec:
        from ego_capture import head_stereo_profiles as hsp
        try:
            row = (hsp.bindings()['recordings'].get(rec) or {}) if hsp.bound_sha256(rec) else {}
        except (OSError, ValueError):
            row = {}
        if row.get('sha256'):
            return dict(serial=row.get('serial'), version=row.get('version'), sha256=row['sha256'])
    hs = m.get('headStereoCalibration')
    if hs and hs.get('source') == 'bound_profile' and (hs.get('profile') or {}).get('sha256'):
        p = hs['profile']
        return dict(serial=p.get('serial') or hs.get('serial'), version=p.get('version'), sha256=p['sha256'])
    return None


def head_stereo_sha(manifest):
    b = head_stereo_binding(manifest)
    return b['sha256'] if b else None   # unbound / factory_reported / no block: the device calibration, nothing recorded


EXO_KEY = '01:exo'                      # older deliveries: exoObservations.sha256
EXO_CAMERA_KEY = '01:exoCamera'         # 01 EXO port ego-01-exo-camera-v1: exoCamera.sha256 (present only)


def exo_key(manifest):
    return EXO_CAMERA_KEY if (manifest or {}).get('exoCamera') is not None else EXO_KEY


def exo_sha_now(manifest, key):
    if key == EXO_CAMERA_KEY:
        cam = (manifest or {}).get('exoCamera') or {}
        return cam.get('sha256') if cam.get('present') else None
    return ((manifest or {}).get('exoObservations') or {}).get('sha256')
EXO_METHODS = ('object_perception_base', 'object_contact_s4_touch_v3')


def _exo_used_by(method, row):
    """The EXO sha a just-written 02 result used: the base's exo.sha256 (EXO masks), v3's exoSha256 (EXO factor)."""
    if method == 'object_perception_base':
        return ((row or {}).get('exo') or {}).get('sha256')
    if method == 'object_contact_s4_touch_v3':
        return (row or {}).get('exoSha256')
    return None


def exo_state(method, row, manifest):
    """'current' / 'stale' / 'not_used' of a base that segmented the optional EXO view (S02_EXO): only a base that
    recorded '01:exo' is judged, against the delivery's exoObservations sha (changed or withdrawn -> stale). A base
    computed without EXO is not affected by EXO appearing in the delivery (EXO stays optional)."""
    rec = (row or {}).get('inputPortsSha256') or {}
    keys = [k for k in (EXO_KEY, EXO_CAMERA_KEY) if rec.get(k)]
    if method == BASE_METHOD and not keys and row is not None and 'exoUse' not in row             and exo_sha_now(manifest, exo_key(manifest)) and _exo_enabled():
        # 2026-12-01: EXO is used by default when delivered; a base written before that (no exoUse marker) on a
        # delivery that carries EXO is stale. Bases with the marker that did not use EXO, and deliveries without EXO,
        # are unaffected.
        return 'stale'
    if method == BASE_METHOD and row is not None and (row.get('exoUse') or {}).get('used') \
            and (row.get('exoUse') or {}).get('promptRule') != _exo_prompt_rule():
        return 'stale'          # 2026-12-01: EXO masks prompted by an older rule (upright model seed)
    if method not in EXO_METHODS or not keys:
        return 'not_used'
    for k in keys:
        if exo_sha_now(manifest, k) != rec[k]:
            return 'stale'
    return 'current'


def _exo_prompt_rule():
    if str(COMPUTE) not in sys.path:
        sys.path.insert(0, str(COMPUTE))
    from s02_exo_masks import PROMPT_RULE
    return PROMPT_RULE


def _exo_enabled():
    if str(COMPUTE) not in sys.path:
        sys.path.insert(0, str(COMPUTE))
    from s02_base import exo_enabled
    return exo_enabled()


def head_stereo_state(method, row, manifest):
    """'current' / 'stale' / 'not_used' of a result against the delivery's head-stereo calibration: stale when the
    delivery's sha differs from the recorded one, including a field added to (or removed from) the delivery."""
    if method not in STEREO_METHODS:
        return 'not_used'
    now = head_stereo_sha(manifest)
    used = ((row or {}).get('inputPortsSha256') or {}).get(HEAD_STEREO_KEY)
    if not now and not used:
        return 'not_used'
    return 'current' if now == used else 'stale'


# 01 calibration.json as a declared input (2026-12-01, backward-compatible form): the 02 stereo methods record the
# sha256 of the recording's calibration.json (= delivery worldFrame.calibrationSha256, which requirements() already
# enforces at compute time) as '01:calibration' when a result is written. It is judged only when recorded: a result
# that recorded it is stale when the file changed or disappeared; results written before the rule are not affected.
CALIBRATION_KEY = '01:calibration'


def calibration_sha_now(seg):
    """sha256 of the segment's recording calibration.json (None when the segment or the file is not found)."""
    try:
        from workflow_segments import Segments
        p = Segments().resolve(seg).session / 'calibration.json'
    except (ValueError, OSError, KeyError):
        return None
    return _sha(p) if p.is_file() else None


def calibration_state(seg, method, row):
    """'current' / 'stale' / 'not_used' of a result against the recording's calibration.json: judged only when the
    result recorded '01:calibration' (stale when the file now differs or is missing)."""
    used = ((row or {}).get('inputPortsSha256') or {}).get(CALIBRATION_KEY)
    if method not in STEREO_METHODS or not used:
        return 'not_used'
    return 'current' if calibration_sha_now(seg) == used else 'stale'


# 2026-12-01 generic symmetry: the object model's resolved symmetry group (kind + axis / rotations + visual; the
# 1.5 modelHash does not cover a later descriptor `symmetry` edit) is recorded as '02:objectSymmetry' by the results
# that use it. A result that recorded it is stale when it changed; one written before the rule is stale only when the
# model's symmetry is not a continuous axis (cups unchanged by this rule).
SYMMETRY_KEY = '02:objectSymmetry'
SYMMETRY_METHODS = ('object_pose_measure_02', 'object_evidence_02')


def object_symmetry_now(seg, manifest):
    """(sha256, kind) of the symmetry group of the object model 02 uses now, or None."""
    try:
        sel = object_model_now(seg, manifest)
        if not sel or not sel.get('modelId'):
            return None
        if str(COMPUTE) not in sys.path:
            sys.path.insert(0, str(COMPUTE))
        from s4_object import descriptor_for, SymmetryGroup, _load_obj
        path, _ = descriptor_for(sel['modelId'], sel)
        desc = json.loads(path.read_text(encoding='utf8'))
        sym = desc.get('symmetry') or {}
        declared = sym.get('kind') or sym.get('type') in ('none', 'discrete', 'continuous_axis') or \
            (sym.get('axisymmetric') and sym.get('local_axis'))
        V = None if declared else _load_obj(path.parent / desc['mesh_path'])[0]
        g = SymmetryGroup.from_descriptor(sym, V)
        return g.sha256(), g.kind
    except (OSError, ValueError, KeyError):
        return None


def symmetry_state(seg, method, row, manifest):
    """'current' / 'stale' / 'not_used' of a result against the model's symmetry group now."""
    if method not in SYMMETRY_METHODS:
        return 'not_used'
    used = ((row or {}).get('inputPortsSha256') or {}).get(SYMMETRY_KEY)
    now = object_symmetry_now(seg, manifest)
    if used:
        return 'current' if now is not None and now[0] == used else 'stale'
    return 'stale' if now is not None and now[1] != 'continuous_axis' else 'not_used'


def object_model_now(seg, manifest):
    """The object model 02 uses for this segment now ({modelId, modelSha256, source} or None). 2026-12-01: the 1.5
    node's manifest-015-object-model.json (workflow_freshness.segment_object_model), or None when unavailable."""
    from workflow_freshness import segment_object_model
    node15 = segment_object_model(seg or (manifest or {}).get('clip'))
    if node15 is None or not node15['selection']:
        return None                                # no 1.5 manifest / status missing: no model (needs_input)
    return dict(node15['selection'])


def object_model_hash(seg, manifest):
    from workflow_freshness import segment_object_model
    node15 = segment_object_model(seg or (manifest or {}).get('clip'))
    return node15['modelHash'] if node15 is not None else None   # = s02_object_model.model_hash of the selection


def _declared_inputs_match(recorded, method):
    """The recorded inputs are the declared ones; a v1 record of a whole port ('touch') stands for its v1 field
    ('touch.legacyChannels'), whose hash the freshness rule already compared. Upstream-node inputs ('03:...') are
    checked separately (contact03_state)."""
    from workflow_freshness import V1_FIELD
    declared = set(DECLARED_PORTS[method]) | ({BOARD_KEY} if BOARD_KEY in recorded and method == SUPPORT_BASE_METHOD else set())
    names = {k for k in recorded if ':' not in k}
    return names == declared or {f'{k}.{V1_FIELD[k]}' if k in V1_FIELD and k not in declared else k for k in names} == declared


def _manifest(seg):
    return json.loads((_data_root.viewer_data() / 'computed' / seg / 'manifest-01-delivery.json').read_text(encoding='utf8'))


# 02 methods whose contact comes from 03 hand03_touch_fast (contact30): the base reads it (s02_base.touch_from_03);
# S4 + touch and v3 read it through the base's contact port (v3 reads it directly only without a base). The 03
# result is recorded as an input ('03:hand03_touch_fast' = its arraysSha256) next to the 01 ports.
CONTACT03_KEY = '03:hand03_touch_fast'
# (S4 + touch v2, object_contact_s4_touch, is merged into v3 since 2026-11-29: a registry alias of v3 whose pointer
# manifest-s4-touch-30hz.json is read-only history; s4_pipeline stays as the library v3 imports.)
CONTACT03_METHODS = ('object_perception_base', 'object_contact_s4_touch_v3')
# Contact-port refresh (development switch, default off, 2026-11-30): when a republished 03 changes only which sites are
# in contact (grasp / known / any-contact identical, same site layout), the base is 'contact_refresh' instead of 'stale':
# run_segment rewrites only its contact port (s02_base.py --refresh-touch, no GPU) and the readers of the per-site
# state recompute; the table support (grasp only) stays current.
CONTACT_REFRESH = os.environ.get('EGO02_CONTACT_REFRESH') == '1'
CONTACT_PORT_USERS = ('object_pose_measure_02', 'object_contact_s4_touch_v3', 'object_evidence_02')
HOLD_PRIOR_METHODS = ('object_contact_s4_touch_v3',)
HOLD_DEPRECATIONS = ['holdPhase', 'holdIntervals', 'holdMode', 'graspPhase', 'contactSites']


def contact03_now(seg):
    """arraysSha256 of the current 03 hand03_touch_fast result of this segment (None when absent)."""
    p = _data_root.viewer_data() / 'computed' / seg / 'manifest-03-hand03_touch_fast-30hz.json'
    if not p.is_file():
        return None
    row = json.loads(p.read_text(encoding='utf8'))
    return row.get('arraysSha256') if row.get('status') == 'complete' else None


def _contact03_used(seg, method, row):
    """The 03 contact30 version a 02 result was computed with (None when it did not read 03)."""
    if method == BASE_METHOD:
        up = (row.get('touch') or {}).get('upstream') or {}
        return up.get('arraysSha256') if (row.get('touch') or {}).get('source') == 'hand03_touch_fast' else None
    base = _result_dir(seg) / POINTERS[BASE_METHOD]
    if base.is_file():                                # through the base contact port
        return _contact03_used(seg, BASE_METHOD, json.loads(base.read_text(encoding='utf8')))
    return contact03_now(seg)


def stamp_ports(seg, method):
    """Record the declared input-port hashes (and delivery identity) in a 02 pointer just written."""
    path = _result_dir(seg) / POINTERS[method]
    if not path.is_file():
        return
    m = _manifest(seg)
    row = json.loads(path.read_text(encoding='utf8'))
    ports = input_ports_sha256(m, method, seg)
    if 'model' in ports:
        sel = object_model_now(seg, m)
        if sel:
            from s02_object_model import hashed_fields
            row.update(objectModel=hashed_fields(sel), objectModelSource=sel['source'])
    if method in CONTACT03_METHODS:
        used = _contact03_used(seg, method, row)
        if used:
            ports[CONTACT03_KEY] = used
    exo_used = _exo_used_by(method, row)
    if exo_used:
        ports[exo_key(m)] = exo_used                   # optional EXO: recorded only when present AND used
    if method in STEREO_METHODS:
        cal = calibration_sha_now(seg)
        if cal:
            ports[CALIBRATION_KEY] = cal               # the calibration.json this result was computed with
    if method in SYMMETRY_METHODS:
        sym = object_symmetry_now(seg, m)
        if sym:
            ports[SYMMETRY_KEY] = sym[0]               # the object symmetry group this result was computed with
    if HEAD_STEREO_KEY in ports:
        row['headStereoProfile'] = head_stereo_binding(m)   # bound profile id (serial, version) + content sha, bound only
    if method in BASE_DEPENDENTS and layered(method):
        # layered results record the 02 layer pointers they were computed from (methods that do not write them)
        deps = (BASE_METHOD, SUPPORT_BASE_METHOD) + ((MEASURE_METHOD,) if method in MEASURE_DEPENDENTS else ())
        used = dict(row.get('consumes') or {})
        for dep in deps:
            q = _result_dir(seg) / POINTERS[dep]
            if dep != method and not used.get(dep) and q.is_file():
                used[dep] = _sha(q)
        row['consumes'] = used
    if method in HOLD_PRIOR_METHODS:
        # division of work (2026-11-29): holds / grip are decided in 04 Part A; 02's hold output is a prior only
        row.update(holdPhaseRole='prior', deprecations=list(HOLD_DEPRECATIONS))
    row.update(inputPortsSha256=ports, deliverySha256=m['deliverySha256'],
               frame='recording_world', worldId=(m.get('worldFrame') or {}).get('worldId'), units='m',
               samplingIdentitySha256=row.get('samplingIdentitySha256') or m['samplingIdentitySha256'])
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(row, ensure_ascii=False), encoding='utf8')
    from s02_seg_source import replace_file
    replace_file(tmp, path)


EXPOSURE_SCHEMA = 'ego-02-exposures-v1'
EXPOSURE_FIELDS = ('index', 'time_s', 'left_device_ns', 'right_device_ns', 'valid', 'center_reference_m', 'axis_reference',
                   'visual_update_accepted', 'conditional_prediction', 'inferred_source', 'visibleOutlineFraction',
                   'fitRmsPx', 'fitOffsetsPx', 'fitReason', 'supportTrimmed', 'stereoIdentityMismatch',
                   'handIdentityDropped', 'holdPhase', 'axial_yaw_observable', 'frame')


def validate_exposures(doc):
    """Check an exposures.json against ego-02-exposures-v1; returns a list of problems (empty = valid)."""
    problems = []
    if doc.get('schema') != EXPOSURE_SCHEMA:
        problems.append('schema')
    for k in ('clip', 'methodId', 'frame', 'units', 'samplingIdentitySha256', 'frames'):
        if k not in doc:
            problems.append('missing ' + k)
    for r in doc.get('frames', []):
        missing = [k for k in EXPOSURE_FIELDS if k not in r]
        if missing:
            problems.append(f"frame {r.get('index')}: missing {missing}")
            break
        if r['valid'] and (len(r['center_reference_m'] or []) != 3 or len(r['axis_reference'] or []) != 3):
            problems.append(f"frame {r['index']}: valid without a pose")
        if r['visual_update_accepted'] and r['conditional_prediction']:
            problems.append(f"frame {r['index']}: accepted and conditional")
    return problems


def _mark_status(path, status):
    if path.is_file():
        row = json.loads(path.read_text(encoding='utf8'))
        row['status'] = status
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(row, ensure_ascii=False), encoding='utf8')
        from s02_seg_source import replace_file
        replace_file(tmp, path)


def pointer_state(seg, method, write=True):
    """current | rebound | stale | missing for one 02 pointer against the current delivery (rebinds in place).
    write=False: read only (planning / estimates); a result that would be rebound is reported as 'rebindable'."""
    import datetime
    path = _result_dir(seg) / POINTERS[method]
    if not path.is_file():
        return 'missing'
    m = _manifest(seg)
    row = json.loads(path.read_text(encoding='utf8'))
    from workflow_freshness import judge   # the one staleness rule shared with the page, 03 and 04
    # upstream-node inputs ('03:...') are judged by contact03_state, not by the 01 delivery rule
    rec = row.get('inputPortsSha256') if isinstance(row.get('inputPortsSha256'), dict) else {}
    extra = {k: v for k, v in rec.items() if ':' in k}
    judged = row
    if 'model' in rec:
        # the object model is 02's selection (modelId + modelSha256), checked even on the same delivery; results
        # stamped before 2026-11-29 recorded the 01 model port hash, normalised here when it was that same model
        from s02_object_model import normalise_recorded
        extra['model'] = object_model_hash(seg, m)
        judged = dict(row, inputPortsSha256=dict(rec, model=normalise_recorded(row, m)))
    state = judge(judged, m, clip=seg, static=True,  # output rate is checked where results are read
                  extra=extra or None)['state']
    if method == BASE_METHOD and row.get('solverVersion'):
        # the shared base is reused by every 02 method: one built by an older base code is stale
        from s02_base import VERSION as BASE_VERSION
        if row['solverVersion'] != BASE_VERSION:
            return 'stale'
    if method == MEASURE_METHOD and row.get('solverVersion'):
        # 2026-12-01: a measurement by an older pose-measure code is stale (generic symmetry group, per-triangle
        # silhouettes in the accept checks)
        if str(COMPUTE) not in sys.path:
            sys.path.insert(0, str(COMPUTE))
        from s02_pose_measure import VERSION as MEASURE_VERSION
        if row.get('solverVersion') != MEASURE_VERSION:
            return 'stale'
    if method == 'object_evidence_02':
        # evidence built by an older evidence code is stale (its sidecar / quality model changed)
        if COMPUTE not in [Path(p) for p in sys.path]:
            sys.path.insert(0, str(COMPUTE))
        from s02_evidence import VERSION as EVIDENCE_VERSION
        if row.get('solverVersion') != EVIDENCE_VERSION:
            return 'stale'
    if method == SUPPORT_BASE_METHOD:
        # 01 board-plane fallback (s02_support.BOARD): on a delivery whose world is a recorded calibration board, a
        # support written before the rule, or with another board 'up', is stale; deliveries without a board frame are
        # unaffected (their support output did not change)
        world = m.get('worldFrame') or {}
        if COMPUTE not in [Path(p) for p in sys.path]:
            sys.path.insert(0, str(COMPUTE))
        from s02_support import BOARD, board_above_table
        if board_state(method, row, m) == 'stale':
            return 'stale'                              # 01 QC boardAboveTableM added / changed / withdrawn
        if board_above_table(m) is not None and world.get('gUpWorld') is not None and \
                (world.get('gUpSource') or {}).get('kind') == 'board_normal_camera_check':
            bp = row.get('boardPlane') or {}
            g = [float(x) for x in world['gUpWorld']]
            norm = sum(x * x for x in g) ** .5 or 1.
            if (bp.get('rule') != BOARD['rule'] or not bp.get('boardUp')
                    or max(abs(a - b / norm) for a, b in zip(bp['boardUp'], g)) > 1e-9):
                return 'stale'
            # board worlds only (2026-12-01, board-face-v1): a support computed by an older support code is stale;
            # stereo-mode worlds keep their support (their output does not depend on the board rules)
            from s02_support import VERSION as SUPPORT_VERSION
            if row.get('solverVersion') != SUPPORT_VERSION:
                return 'stale'
    if head_stereo_state(method, row, m) == 'stale':
        return 'stale'                                  # another (or a newly delivered) head-stereo calibration
    if exo_state(method, row, m) == 'stale':
        return 'stale'                                  # the EXO this base used changed or was withdrawn
    if calibration_state(seg, method, row) == 'stale':
        return 'stale'                                  # the recorded calibration.json changed (recorded results only)
    if symmetry_state(seg, method, row, m) == 'stale':
        return 'stale'                                  # the object's symmetry group changed / was declared
    c03 = contact03_state(seg, method, row)
    if c03 == 'contact_refresh' and state in ('current', 'rebindable'):
        return 'contact_refresh'                        # base only: rewrite its contact port (run_segment)
    if c03 == 'stale' or state not in ('current', 'rebindable'):
        return 'stale'
    if CONTACT_REFRESH and method in CONTACT_PORT_USERS and _base_contact_refresh_pending(seg):
        return 'stale'                                  # the base's per-site contact is about to change
    if method in BASE_DEPENDENTS and layered(method) and not _consumes_current(seg, path):
        return 'stale'          # same rule as run_segment: built from another (or unrecorded) base / support / measure
    if state == 'current' and c03 in ('current', 'not_used'):
        return 'current'
    if state == 'current' or _declared_inputs_match(row['inputPortsSha256'], method):
        if not write:
            return 'rebindable'
        ports = input_ports_sha256(m, method, seg)
        if method in CONTACT03_METHODS and c03 != 'not_used':
            ports[CONTACT03_KEY] = contact03_now(seg)          # provenance: the 03 version now bound
        for k in (EXO_KEY, EXO_CAMERA_KEY):
            if rec.get(k):
                ports[k] = rec[k]                              # unchanged (exo_state checked it against the delivery)
        if rec.get(CALIBRATION_KEY):
            ports[CALIBRATION_KEY] = rec[CALIBRATION_KEY]      # unchanged (calibration_state checked it); never added on rebind
        if rec.get(SYMMETRY_KEY):
            ports[SYMMETRY_KEY] = rec[SYMMETRY_KEY]            # unchanged (symmetry_state checked it)
        row.update(rebindFrom=row.get('deliverySha256'), deliverySha256=m['deliverySha256'],
                   previousPointerSha256=(row.get('previousPointerSha256') or []) + [_sha(path)],
                   inputPortsSha256=ports, **({'rebindFrom03': (row.get('inputPortsSha256') or {}).get(CONTACT03_KEY)
                                               or _contact03_used(seg, method, row)} if c03 == 'rebindable' else {}),
                   reboundAt=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(row, ensure_ascii=False), encoding='utf8')
        from s02_seg_source import replace_file
        replace_file(tmp, path)
        return 'rebound'
    return 'stale'


def _base_contact_refresh_pending(seg):
    p = _result_dir(seg) / POINTERS[BASE_METHOD]
    return p.is_file() and contact03_state(seg, BASE_METHOD, json.loads(p.read_text(encoding='utf8'))) == 'contact_refresh'


def contact03_state(seg, method, row):
    """Freshness of a 02 result against its 03 contact input: 'current' (same 03 contact30 version),
    'rebindable' (03 republished but the contact decisions 02 uses -- per-site state, known, grasp -- are identical:
    the result is the same; only the recorded 03 version is updated), 'stale' (decisions changed), or 'not_used';
    with CONTACT_REFRESH, 'contact_refresh' for the base when only the per-site states changed (s02_base.refresh_only)."""
    if method not in CONTACT03_METHODS:
        return 'not_used'
    base_row = row if method == BASE_METHOD else None
    if base_row is None:
        bp = _result_dir(seg) / POINTERS[BASE_METHOD]
        base_row = json.loads(bp.read_text(encoding='utf8')) if bp.is_file() else None
    if base_row is None or (base_row.get('touch') or {}).get('source') != 'hand03_touch_fast':
        return 'not_used'
    used = (row.get('inputPortsSha256') or {}).get(CONTACT03_KEY) or _contact03_used(seg, method, row)
    now = contact03_now(seg)
    if now is None:
        return 'stale'                                  # its 03 input is gone / not complete: cannot be confirmed
    if COMPUTE not in [Path(p) for p in sys.path]:
        sys.path.insert(0, str(COMPUTE))
    from s02_base import contact_changed, refresh_only
    # contact_changed compares the base's contact port with what the current 02 code makes of the current 03:
    # decisions (known / grasp / contact), per-site state, site_layout_sha and the three-state fields (state_prob,
    # finger_state_prob, unverified spans, onset / end windows). Even with the same 03 version, a base written
    # before these fields existed is not current.
    changed = contact_changed(seg, base_row)
    if used == now and not changed:
        return 'current'
    if not changed:
        return 'rebindable'
    if CONTACT_REFRESH and method == BASE_METHOD and refresh_only(changed):
        return 'contact_refresh'
    return 'stale'


# S1 / S12 / S2 / S4 track / V6 / V7 / V7-new were retired on 2026-11-29 (registry rows, code archived under
# backup/retired-methods-20261129); the 02 chain is base -> support -> pose measurement -> evidence / S4 + touch v3.
RUN_ORDER = ('object_perception_base', 'scene_support_02_base', 'object_pose_measure_02',
             'object_evidence_02', 'object_contact_s4_touch_v3', 'object_mesh_s7_parametric', 'scene_camera_smoothing_s3')
# S3 measured support (read S1 masks) retired 2026-11-30 with the owner's approval; nothing depends on S1 any more
S1_DEPENDENTS = ()
# Three layers (2026-11-28): layer 1 object_perception_base (shared perception), layer 2 scene_support_02_base
# (table support), layer 3 trackers. Every tracker and the support read layer 1; a recomputed layer 1 makes them stale.
# Until the layered methods are published, the layered wiring is on only in development (EGO02_LAYERED=1); the
# published S4 rows keep their own segmentation and the batch behaviour is unchanged.
LAYERED = os.environ.get('EGO02_LAYERED') == '1'


def layered(method):
    """A method uses the shared base when its registry row depends on it (segDependsOn object_perception_base),
    or everywhere in development with EGO02_LAYERED=1."""
    if LAYERED:
        return True
    from workflow_method_registry import nodes as registry_nodes
    row = registry_nodes()['tracking']['methods'].get(method) or {}
    return 'object_perception_base' in (row.get('segDependsOn') or [])
BASE_METHOD = 'object_perception_base'
SUPPORT_BASE_METHOD = 'scene_support_02_base'
BASE_DEPENDENTS = ('scene_support_02_base', 'object_pose_measure_02', 'object_evidence_02', 'object_contact_s4_touch_v3')
SUPPORT_DEPENDENTS = ()
FPOSE_PYTHON = _data_root.env_python('fpose-gpu')
LEGACY_METHODS = ()          # V6 / V7-new retired
S4_METHODS = ()              # S4 track retired (the pose measurement layer is object_pose_measure_02)
S4_TOUCH_V3 = 'object_contact_s4_touch_v3'
EVIDENCE_METHOD = 'object_evidence_02'
MEASURE_METHOD = 'object_pose_measure_02'
# read the 02 per-exposure pose measurement (prerequisite layer): the vision-only evidence and S4 + touch (v3)
MEASURE_DEPENDENTS = (EVIDENCE_METHOD, S4_TOUCH_V3)


def base_command(seg, folder, state):
    """Command for the base in run_segment: the contact-port-only refresh for 'contact_refresh' (CPU), else nothing
    here (the full base run is built inline). Separate for tests."""
    job = hashlib.sha256((seg + BASE_METHOD + _manifest(seg)['deliverySha256'] + str(time.time())).encode()).hexdigest()[:16]
    if state == 'contact_refresh':
        return [sys.executable, '-u', str(COMPUTE / 's02_base.py'), '--clip', seg, '--work',
                str(Path(folder) / 'versions' / f'{job}-02-base-contact'), '--refresh-touch', '--publish']
    return None


def run_segment(seg, methods=RUN_ORDER, *, check=lambda: None):
    """Run the 02 methods on one registered seg- segment. Frozen interface (ego-02-run-segment-v1).

    Args:
      seg: registered segment key ('seg-' + 32 hex) with viewer/computed/<seg>/manifest-01-delivery.json.
      methods: any subset of RUN_ORDER (object methods S1/S12/S2 and the auxiliaries support, mesh,
        camera smoothing); unknown ids raise ValueError. They always run in RUN_ORDER (S1 first, then the
        support fit that gives 'up', then S12, S2, mesh, camera smoothing), whatever order is passed.
        Static segments / mask drift are written inside the S1 and S12 pointers (refreshed at the end).
      check: called between steps and inside long GPU steps; raise to cancel (the exception propagates).

    Reuse: a pointer whose deliverySha256 equals the delivery's is 'current' (not recomputed); one whose
    samplingIdentitySha256 and declared input-port hashes (inputPortsSha256) are unchanged is 'rebound'
    (deliverySha256 updated, rebindFrom/reboundAt written); otherwise it is marked status 'stale' and
    recomputed. S1 dependents (support, S12, S2) are recomputed when S1 was recomputed and are skipped
    ('needs_input') when S1 is not current. A failed method leaves its pointer status 'stale' (never 'complete').

    Returns dict(schema='ego-02-run-segment-v1', segment, deliverySha256, methods={method: dict(status,
      pointer, message)}, staticSegments={'object_contact_s1_sam2gd'|'object_contact_s12_fused': status},
      seconds). status is one of 'complete' (recomputed), 'current', 'rebound', 'needs_input', 'failed';
      pointer is the path relative to outputs/toporetarget-human-pilot-20261026 or None; message is the
      missing-input list or error text (None otherwise). Also written to viewer/computed/<seg>/report-02.json.

    Raises: ValueError for an unknown method or an unregistered segment; whatever `check` raises.

    Processes: runs in the caller's Python in the service environment.
    runtime/envs/perception-gpu (SAM 2.1 / Grounding DINO segmentation, hand occluders, MoGe-2 cache,
    support fit), runtime/envs/fpose-gpu (FoundationPose S2) and the caller's interpreter for
    upstream_perception_job.py. Local CUDA GPU only, one GPU job at a time; safe to call from the service
    process (no global state; outputs only under viewer/computed/<seg>/). Typical times on normal-2:
    S1 ~5-10 min (first run), S12 ~1-3 min with cached masks, S2 ~2-4 min, support ~1 min, mesh/smoothing seconds.
    """
    unknown = [m for m in methods if m not in RUN_ORDER]
    if unknown:
        raise ValueError('unknown 02 methods: ' + ', '.join(unknown))
    from workflow_segments import Segments
    started = time.time()
    segment = Segments().resolve(seg)
    calibration = segment.session / 'calibration.json'
    folder = _result_dir(seg)
    from s02_seg_source import page_url
    rel = lambda q: page_url(q)[0]
    results = {}
    s1_recomputed = False
    base_recomputed = support_recomputed = s4_touch_recomputed = measure_recomputed = contact_refreshed = False
    for method in [m for m in RUN_ORDER if m in methods]:
        check()
        pointer = folder / POINTERS[method]
        entry = dict(status=None, pointer=None, message=None)
        results[method] = entry
        state = pointer_state(seg, method)
        if method in S1_DEPENDENTS:
            entry.update(status='needs_input', message='S1 masks are required and S1 is retired (2026-11-29)')
            continue
        if method in BASE_DEPENDENTS and (layered(method) or method in LEGACY_METHODS):
            if pointer_state(seg, BASE_METHOD) not in ('current', 'rebound'):
                entry.update(status='needs_input', message='02 共享感知（object_perception_base）不是当前交付的结果，需先计算')
                continue
            if base_recomputed or (contact_refreshed and method in CONTACT_PORT_USERS):
                state = 'stale'
            if layered(method) and state in ('current', 'rebound') and not _consumes_current(seg, pointer):
                state = 'stale'           # computed from another (or no) shared base / support than the current one
        if method in SUPPORT_DEPENDENTS and (layered(method) or method in LEGACY_METHODS):
            if pointer_state(seg, SUPPORT_BASE_METHOD) not in ('current', 'rebound'):
                entry.update(status='needs_input', message='02 桌面支撑（scene_support_02_base）不是当前交付的结果，需先计算')
                continue
            if support_recomputed:
                state = 'stale'
        if method in MEASURE_DEPENDENTS:
            if pointer_state(seg, MEASURE_METHOD) not in ('current', 'rebound'):
                entry.update(status='needs_input', message='02 逐帧位姿测量（object_pose_measure_02）不是当前交付的结果，需先计算')
                continue
            if measure_recomputed:
                state = 'stale'
        if state in ('current', 'rebound'):
            entry.update(status=state, pointer=rel(pointer))
            continue
        # Check first, then take effect: keep the old pointer bytes; a new pointer that fails the check is
        # replaced by them again (marked stale), so a bad run never overwrites the previous result.
        previous = pointer.read_bytes() if pointer.is_file() else None
        if state == 'stale':
            _mark_status(pointer, 'stale')
        try:
            if method == BASE_METHOD and state == 'contact_refresh':
                r = subprocess.run(base_command(seg, folder, state), cwd=str(ROOT), capture_output=True, text=True,
                                   encoding='utf8', errors='replace')
                if r.returncode:
                    raise ValueError(method + ' contact refresh failed: ' + r.stderr[-400:])
            elif method == BASE_METHOD:
                job = hashlib.sha256((seg + method + _manifest(seg)['deliverySha256'] + str(time.time())).encode()).hexdigest()[:16]
                work = folder / 'versions' / f'{job}-02-base'
                r = subprocess.run([sys.executable, '-u', str(COMPUTE / 's02_base.py'), '--clip', seg, '--work', str(work), '--publish'],
                                   cwd=str(ROOT), capture_output=True, text=True, encoding='utf8', errors='replace')
                if r.returncode:
                    raise ValueError(method + ' failed: ' + r.stderr[-400:])
            elif method == SUPPORT_BASE_METHOD:
                job = hashlib.sha256((seg + method + _manifest(seg)['deliverySha256'] + str(time.time())).encode()).hexdigest()[:16]
                work = folder / 'versions' / f'{job}-08-support-base'
                r = subprocess.run([str(FPOSE_PYTHON), '-u', str(COMPUTE / 's02_support.py'), '--clip', seg, '--work', str(work), '--publish'],
                                   cwd=str(ROOT), capture_output=True, text=True, encoding='utf8', errors='replace')
                if r.returncode:
                    raise ValueError(method + ' failed: ' + r.stderr[-400:])
            elif method == 'object_pose_measure_02':
                job = hashlib.sha256((seg + method + _manifest(seg)['deliverySha256'] + str(time.time())).encode()).hexdigest()[:16]
                work = folder / 'versions' / f'{job}-02-pose-measure'
                r = subprocess.run([sys.executable, '-u', str(COMPUTE / 's02_pose_measure.py'), '--clip', seg, '--work', str(work), '--publish'],
                                   cwd=str(ROOT), capture_output=True, text=True, encoding='utf8', errors='replace')
                if r.returncode:
                    raise ValueError(method + ' failed: ' + r.stderr[-400:])
            elif method == EVIDENCE_METHOD:
                job = hashlib.sha256((seg + method + _manifest(seg)['deliverySha256'] + str(time.time())).encode()).hexdigest()[:16]
                work = folder / 'versions' / f'{job}-02-evidence'
                r = subprocess.run([sys.executable, '-u', str(COMPUTE / 's02_evidence.py'), '--clip', seg, '--work', str(work), '--publish'],
                                   cwd=str(ROOT), capture_output=True, text=True, encoding='utf8', errors='replace')
                if r.returncode:
                    raise ValueError(method + ' failed: ' + r.stderr[-400:])
            elif method == S4_TOUCH_V3:
                job = hashlib.sha256((seg + method + _manifest(seg)['deliverySha256'] + str(time.time())).encode()).hexdigest()[:16]
                work = folder / 'versions' / f'{job}-s4-touch-v3'
                r = subprocess.run([sys.executable, '-u', str(COMPUTE / 's4v3_pipeline.py'), '--clip', seg, '--work', str(work), '--publish'],
                                   cwd=str(ROOT), capture_output=True, text=True, encoding='utf8', errors='replace')
                if r.returncode:
                    raise ValueError(method + ' failed: ' + r.stderr[-400:])
            else:
                job = hashlib.sha256((seg + method + _manifest(seg)['deliverySha256'] + str(time.time())).encode()).hexdigest()[:16]
                r = subprocess.run([sys.executable, '-u', str(COMPUTE / 'upstream_perception_job.py'), '--clip', seg,
                                    '--job-id', job, '--method', method], cwd=str(ROOT), capture_output=True, text=True,
                                   encoding='utf8', errors='replace')
                if r.returncode:
                    raise ValueError(method + ' failed: ' + r.stderr[-400:])
            stamp_ports(seg, method)
            from workflow_freshness import check_pointer
            from workflow_method_registry import nodes as registry_nodes
            static = bool((registry_nodes()['tracking']['methods'].get(method) or {}).get('static'))
            from s02_seg_source import url_root
            new_row = json.loads(pointer.read_text(encoding='utf8'))
            problems = check_pointer(new_row, _manifest(seg), clip=seg, static=static, root=url_root(new_row))
            if problems:
                if previous is None:
                    pointer.unlink(missing_ok=True)
                else:
                    pointer.write_bytes(previous)
                raise ValueError('新结果未通过检查，已保留原结果：' + '；'.join(problems))
            entry.update(status='complete', pointer=rel(pointer))
            if method == 'object_contact_s1_sam2gd':
                s1_recomputed = True
            if method == BASE_METHOD and state == 'contact_refresh':
                contact_refreshed = True
                entry.update(message='contact port refreshed (03 site states only); masks / depth / guard kept')
            elif method == BASE_METHOD:
                base_recomputed = True
            if method == MEASURE_METHOD:
                measure_recomputed = True
            if method == SUPPORT_BASE_METHOD:
                support_recomputed = True
        except NeedsInput as e:
            entry.update(status='needs_input', message='；'.join(e.missing))
            _mark_status(pointer, 'stale')
        except (ValueError, OSError) as e:
            entry.update(status='failed', message=str(e)[:500])
            _mark_status(pointer, 'stale')
    # The support fit gives 'up' when the world frame is not gravity aligned: refresh static windows after it.
    static = {}
    # (static-segment refresh belonged to the retired S1 / S12 pointers)
    # messages carry decoded subprocess stderr ('�' where a Windows message was not UTF-8): keep them printable
    # in the console encoding the batch runner prints the report with
    enc = (getattr(sys.stdout, 'encoding', None) or 'utf8')
    for entry in results.values():
        if isinstance(entry.get('message'), str):
            entry['message'] = entry['message'].encode(enc, 'replace').decode(enc, 'replace')
    report = dict(schema='ego-02-run-segment-v1', segment=seg, deliverySha256=_manifest(seg)['deliverySha256'],
                  methods=results, staticSegments=static, seconds=round(time.time() - started, 1))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'report-02.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf8')
    return report


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--segment', nargs='+', required=True)
    for s in parser.parse_args().segment:
        print(json.dumps(run_segment(s), ensure_ascii=False), flush=True)


def segment_metrics(seg):
    """Key 02 numbers of one segment for the run report (2026-11-30, S4 + touch v3 era). Fields (None when the
    layer is absent): segment; cupRestsOn, upSource (layer-2 support); v3 = {holdIntervals, holdSeconds,
    holdIntervalStatus, measuredExposures, exposures, measuredFraction, valid30Hz, frames30Hz, validFraction30Hz,
    meanConfidence}; touch = {exposures, unverifiedExposures, unverifiedFraction, carriedGraspExposures,
    carriedFraction}; evidence = {restCheckFlagged, correctedRestsOn, exoConsistency}."""
    folder = _result_dir(seg)
    out = dict(segment=seg, cupRestsOn=None, upSource=None, v3=None, touch=None, evidence=None)

    def frac(a, b):
        return round(a / b, 4) if isinstance(a, (int, float)) and isinstance(b, (int, float)) and b else None

    sp = folder / POINTERS[SUPPORT_BASE_METHOD]          # layer-2 table support (S3 retired 2026-11-30)
    if sp.is_file():
        sup = json.loads(_url_of(json.loads(sp.read_text(encoding='utf8')), 'supportUrl').read_text(encoding='utf8'))
        out.update(cupRestsOn=sup.get('cupRestsOn'), upSource=sup.get('upSource'))
    vp = folder / POINTERS[S4_TOUCH_V3]
    if vp.is_file():
        row = json.loads(vp.read_text(encoding='utf8'))
        iv = row.get('holdIntervals') or []
        secs = [h['endTimeS'] - h['startTimeS'] for h in iv
                if h.get('startTimeS') is not None and h.get('endTimeS') is not None]
        status = {}
        for h in iv:
            status[h.get('status')] = status.get(h.get('status'), 0) + 1
        conf = None
        if row.get('objectSidecarUrl'):
            frames = json.loads(_url_of(row, 'objectSidecarUrl').read_text(encoding='utf8')).get('frames') or []
            sc = [f['confidence']['score'] for f in frames
                  if isinstance(f.get('confidence'), dict) and isinstance(f['confidence'].get('score'), (int, float))]
            conf = round(float(np.mean(sc)), 4) if sc else None
        n = row.get('sourceExposureFrames')
        out['v3'] = dict(holdIntervals=len(iv), holdSeconds=round(float(sum(secs)), 3), holdIntervalStatus=status,
                         measuredExposures=row.get('measuredExposures'), exposures=n,
                         measuredFraction=frac(row.get('measuredExposures'), n),
                         valid30Hz=row.get('objectValidFrames'), frames30Hz=row.get('outputFrames'),
                         validFraction30Hz=frac(row.get('objectValidFrames'), row.get('outputFrames')),
                         meanConfidence=conf)
    bp = folder / POINTERS[BASE_METHOD]
    if bp.is_file():
        base = json.loads(bp.read_text(encoding='utf8'))
        tc, n = base.get('touch') or {}, base.get('exposures')
        out['touch'] = dict(exposures=n, unverifiedExposures=tc.get('unverifiedExposures'),
                            unverifiedFraction=frac(tc.get('unverifiedExposures'), n),
                            carriedGraspExposures=tc.get('carriedGraspExposures'),
                            carriedFraction=frac(tc.get('carriedGraspExposures'), n))
    ep = folder / POINTERS['object_evidence_02']
    if ep.is_file():
        extra = json.loads(ep.read_text(encoding='utf8')).get('extra') or {}
        rc = extra.get('restCheck') or {}
        exo = extra.get('exoConsistency')
        out['evidence'] = dict(restCheckFlagged=rc.get('flagged') if rc else None,
                               correctedRestsOn=rc.get('correctedRestsOn') if rc else None,
                               # 2026-12-01: rest bottom above the table per phase, upright-equivalent (decides) and the
                               # unsnapped lowest model point (diagnostic), mm
                               restBottomMm={edge: dict(upright=None if p.get('uprightBottomMedianM') is None
                                                        else round(p['uprightBottomMedianM'] * 1e3, 2),
                                                        lowestPoint=None if p.get('lowestPointMedianM', p.get('bottomMedianM')) is None
                                                        else round(p.get('lowestPointMedianM', p.get('bottomMedianM')) * 1e3, 2),
                                                        frames=p.get('frames'))
                                             for edge, p in ((rc or {}).get('phases') or {}).items()} if rc else None,
                               exoConsistency={k: v for k, v in exo.items() if k != 'perExposure'} if exo else None)
    return out
