"""SourceInputs-compatible view of a registered segment's 01 delivery, for the 02 executors.

The legacy 02 executors (S2 FoundationPose, MoGe cache, static segments, support) read a prepared
clip through v7_source_inputs.SourceInputs and a 'manifest-30hz.json' base. On seg- segments the only
input is the 01 delivery (viewer/computed/<seg>/manifest-01-delivery.json); this module gives the
executors the same small interface from it:
    rows[i] = {time_s, camera{valid, R_cam_from_reference, t_cam_from_reference_m}, source_paths[2]}
    exposure(i) -> (row, eyes[{eye, source_image, device_ns, valid, mask_path, coordinate_space}])
    shape, calibration, sensor (always None: 02 does not read tactile; 03 owns it),
    geometry['support']['normal_reference'] ('up': 01 gUpWorld, else the measured table normal), revision,
    sampling_identity
and seg_base(seg) replaces 'manifest-30hz.json' for identity fields. 'reference' == 01 world frame.
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import json
from pathlib import Path
import sys

import numpy as np

VIEWER = Path(__file__).resolve().parents[1]
ROOT = VIEWER.parents[2]
for p in (str(ROOT / 'scripts'), str(ROOT / 'code'), str(VIEWER / 'compute')):
    if p not in sys.path:
        sys.path.insert(0, p)


def dev_window():
    """Development mode: EGO02_DEV_WINDOW='a:b' restricts a segment to grid frames a..b-1."""
    import os
    value = os.environ.get('EGO02_DEV_WINDOW')
    if not value:
        return None
    a, b = value.split(':')
    return slice(int(a), int(b))


def result_dir(clip):
    """Where 02 writes and reads its seg pointers/versions. Development mode (EGO02_DEV_OUT=<dir>) keeps them
    out of the canonical viewer/computed/<seg>/ so nothing is published; caches stay shared."""
    import os
    if is_segment(clip) and os.environ.get('EGO02_DEV_OUT'):
        path = Path(os.environ['EGO02_DEV_OUT']) / clip
        path.mkdir(parents=True, exist_ok=True)
        return path
    return _data_root.viewer_data() / 'computed' / clip


def _assert_writable(target):
    """A retired (alias) result pointer, e.g. manifest-s4-touch-30hz.json since S4 + touch v2 was merged into v3, is
    read-only history: refuse writing it (registry.assert_writable_pointer)."""
    name = Path(str(target)).name
    if not (name.startswith('manifest-') and name.endswith('.json')):
        return
    import sys
    scripts = str(VIEWER.parents[2] / 'scripts')
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from workflow_method_registry import assert_writable_pointer
    assert_writable_pointer(name)


def replace_file(tmp, target, attempts=60):
    """os.replace with retries: on Windows a reader holding the target open (page server, another batch polling it)
    makes the atomic replace fail with PermissionError for a moment."""
    import os
    import time
    _assert_writable(target)
    for k in range(attempts):
        try:
            os.replace(tmp, target)
            return
        except PermissionError:
            time.sleep(min(.05 * (k + 1), .5))
    os.replace(tmp, target)


def dev_root():
    """The development result root (EGO02_DEV_OUT) or None."""
    import os
    return Path(os.environ['EGO02_DEV_OUT']).resolve() if os.environ.get('EGO02_DEV_OUT') else None


def page_url(path):
    """(url, urlBase) for a result file: relative to the page root normally; in development mode a file under the
    development root is relative to that root with urlBase 'dev' (never mistaken for a published result)."""
    q = Path(path).resolve()
    dev = dev_root()
    if dev is not None and _data_root.within(q, dev):
        return _data_root.rel(q, dev).as_posix(), 'dev'
    page = VIEWER.parent.resolve()
    if _data_root.within(q, page):
        return _data_root.rel(q, page).as_posix(), None
    # outside the page and the development root (tests, scratch runs): an absolute path, marked urlBase 'abs' so a
    # reader resolves it as is and it is never taken for a page-relative published result
    return q.as_posix(), 'abs'


def url_root(pointer):
    """The root a pointer's *Url values are relative to (urlBase 'dev' -> the development root, 'abs' -> none)."""
    if (pointer or {}).get('urlBase') == 'abs':
        return Path(Path.cwd().anchor)          # joining an absolute path keeps it absolute
    if (pointer or {}).get('urlBase') == 'dev':
        dev = dev_root()
        if dev is None:
            raise ValueError('development result (urlBase dev) read outside development mode (EGO02_DEV_OUT unset)')
        return dev
    return VIEWER.parent


def url_path(url, pointer):
    return _data_root.join(url_root(pointer), url)          # mirror layout: stored URLs may name data


def is_segment(clip):
    return isinstance(clip, str) and clip.startswith('seg-')


def _segment(seg):
    from workflow_segments import Segments
    return Segments().resolve(seg)


def seg_base(seg):
    manifest = json.loads((_data_root.viewer_data() / 'computed' / seg / 'manifest-01-delivery.json').read_text(encoding='utf8'))
    grid = (manifest.get('sampling') or {}).get('frameGrid')
    if grid and dev_window():
        grid = grid[dev_window()]
    return dict(clip=seg, status='complete', outputHz=30, targetRevision='default',
                samplingIdentitySha256=manifest['samplingIdentitySha256'], deliverySha256=manifest['deliverySha256'],
                frameGrid=grid, devWindow=None if dev_window() is None else [dev_window().start, dev_window().stop], deliveryManifest=f'viewer/computed/{seg}/manifest-01-delivery.json')


EXO_PAIR_MAX_S = .025          # an EXO frame pairs with a 02 exposure within 25 ms


def exo_view(view, root=None):
    """The optional EXO camera of a segment (None when the delivery has no EXO) -- the ONE entry point for 02.

    Reads the 01 delivery field exoObservations (ego-01-exo-observations-v1) for now; a formal 01 EXO port only changes
    this function. Returns dict(role, sha256, video, size (W, H), K (3x3), D (5, OpenCV radial-tangential),
    T_world_from_camera (4x4, the delivery world), worldId, exo_frame (n,) int (-1 = no EXO frame within 25 ms),
    exo_time_s (n,), dt_s (n,), time_map). See outputs/dev02-exo-20261130/INTERFACE.md."""
    root = Path(root) if root else _data_root.data_workspace()      # delivery paths are data-relative (mirror layout)
    cam = (view or {}).get('exoCamera')
    if cam is not None:
        # 01 EXO port (ego-01-exo-camera-v1, always written): present=false -> no EXO (no fallback)
        if not cam.get('present'):
            return None
        times = np.array([f['time_s'] for f in view['frames']], float)
        ts = np.array([np.nan if x is None else float(x) for x in cam['frames']['timeS']], float)
        ok_t = np.isfinite(ts)
        ht, ef = ts[ok_t], np.flatnonzero(ok_t)
        order = np.argsort(ht)
        ht, ef = ht[order], ef[order]
        k = np.clip(np.searchsorted(ht, times), 1, len(ht) - 1)
        k = np.where(np.abs(ht[k - 1] - times) <= np.abs(ht[k] - times), k - 1, k)
        dt = np.abs(ht[k] - times)
        ok = dt <= EXO_PAIR_MAX_S
        intr = cam['intrinsics']
        return dict(port='exoCamera', role=cam.get('role'), sha256=cam.get('sha256'), video=str(root / cam['video']['path']),
                    size=(int(intr['width']), int(intr['height'])), K=np.asarray(intr['K'], float),
                    D=np.asarray(intr['D'], float).ravel(), T_world_from_camera=np.asarray(cam['extrinsics']['T_world_from_camera'], float),
                    worldId=view.get('worldId'), exo_frame=np.where(ok, ef[k], -1), exo_time_s=np.where(ok, ht[k], np.nan),
                    dt_s=dt, time_map=dict(source='exoCamera.frames.timeS (01 grid clock)', clock=cam.get('clock'),
                                           pairMaxS=EXO_PAIR_MAX_S))
    exo = (view or {}).get('exoObservations')       # older deliveries without the exoCamera port
    if not exo:
        return None
    cal = json.loads((root / exo['intrinsics']['path']).read_text(encoding='utf8'))['intrinsics']
    obs = json.loads((root / exo['observations']['path']).read_text(encoding='utf8'))
    ht = np.array([f['hostTimeS'] for f in obs['frames']], float)
    ef = np.array([f['exoFrame'] for f in obs['frames']], int)
    times = np.array([f['time_s'] for f in view['frames']], float)
    order = np.argsort(ht)
    ht, ef = ht[order], ef[order]
    k = np.clip(np.searchsorted(ht, times), 1, len(ht) - 1)
    k = np.where(np.abs(ht[k - 1] - times) <= np.abs(ht[k] - times), k - 1, k)
    dt = np.abs(ht[k] - times)
    ok = dt <= EXO_PAIR_MAX_S
    return dict(port='exoObservations', role=exo.get('role'), sha256=exo.get('sha256'), video=str(root / exo['video']['path']),
                size=tuple(int(x) for x in cal['image_size']), K=np.asarray(cal['K'], float),
                D=np.asarray(cal['D'], float).ravel(), T_world_from_camera=np.asarray(exo['extrinsics']['T_world_from_camera'], float),
                worldId=view.get('worldId'), exo_frame=np.where(ok, ef[k], -1), exo_time_s=np.where(ok, ht[k], np.nan),
                dt_s=dt, time_map=dict(source=exo['observations']['path'], sha256=exo['observations'].get('sha256'),
                                       clock=((exo.get('timestamps') or {}).get('clock') or {}).get('mode'),
                                       pairMaxS=EXO_PAIR_MAX_S))


WORLD_HS_MISMATCH = 'world built with a different head-stereo calibration than the binding; rebuild 01 world'


def check_world_head_stereo(view, bound_sha):
    """The 01 world (cameraFromWorld) and 02's stereo depth must use the same head-stereo calibration (2026-11-30).
    01 worldFrame.headStereoProfile {serial, version, sha256} names the profile the world was built with (absent =
    factory). bound: the world must carry the same sha; unbound: the world must carry none. Raises ValueError."""
    if 'worldHeadStereoProfile' not in (view or {}):
        return                                   # a view not built from a 01 delivery (tests / dev tools): no world
    world = (view.get('worldHeadStereoProfile') or {}).get('sha256')
    if bound_sha and world != bound_sha:
        raise ValueError(f'{WORLD_HS_MISMATCH} (binding {bound_sha[:12]}, world {str(world)[:12]})')
    if not bound_sha and world:
        raise ValueError(f'{WORLD_HS_MISMATCH} (recording unbound -> factory, world built with {world[:12]})')


def stereo_calibration(view, calibration):
    """The head-stereo calibration 02 triangulates / computes depth with -- the ONE entry point for every 02 reader.

    01 delivery contract v1.1 carries headStereoCalibration (ego-01-head-stereo-calibration-v1): identity only
    (source bound_profile | factory_reported, serial, profile {serial, version, sha256}). For a bound profile the numbers
    come from 01's own head_stereo_profiles.effective_calibration(calibration.json, recordingId) -- the profile's K, D,
    P = [K|0] and the cam0 <- cam1 transform written into the device fields, exactly as 01's world / wrist readers use
    them -- and the profile sha must match the delivery's. factory_reported, or no block (deliveries before v1.1): the
    device calibration.json, returned unchanged (same object), so every existing result is computed as before."""
    # 2026-11-30: the RECORDING's binding decides (01 bindings.json via effective_calibration, the glove-map rule), not
    # the delivery block; unbound recordings get the device calibration unchanged (same object, byte-identical results).
    # A delivery that names a bound profile must agree with the binding.
    hs = (view or {}).get('headStereoCalibration') or {}
    declared = (hs.get('profile') or {}).get('sha256') if hs.get('source') == 'bound_profile' else None
    rec = (view or {}).get('recordingId')
    if not rec:
        if declared:
            raise ValueError('the delivery names a bound head-stereo profile but carries no recordingId')
        return calibration
    code = str(VIEWER.parents[2] / 'code')
    if code not in sys.path:
        sys.path.insert(0, code)
    from ego_capture.head_stereo_profiles import effective_calibration
    out, info = effective_calibration(calibration, rec)
    check_world_head_stereo(view, info.get('sha256') if info.get('source') == 'bound_profile' else None)
    if info.get('source') != 'bound_profile':
        if declared:
            raise ValueError(f'{rec}: the delivery names head-stereo profile {declared} but the recording has no binding')
        return calibration
    if declared and info.get('sha256') != declared:
        raise ValueError(f'head-stereo profile sha {info.get("sha256")} does not match the delivery ({declared})')
    return dict(out, headStereoCalibration=dict(sha256=info['sha256'], version=info.get('version'),
                                                serial=info.get('serial'), source='bound_profile',
                                                binding=info.get('binding')))

def dev_stereo_override(calibration):
    """Development only (EGO02_DEV_OUT set): EGO02_DEV_STEREO=<01 head-stereo candidate json> replaces the head-stereo
    extrinsics (reported_transforms /ego/camera/1/extrinsics) of the parsed recording calibration in memory. The
    candidate is 01's T_cam1_from_cam0 (X_cam1 = R X_cam0 + t); the recording field is the child-in-parent reading
    (X_cam0 = R' X_cam1 + t'), so R' = R^T, t' = -R^T t. Its canonical sha (sort_keys, compact, without 'sha256') must
    match its 'sha256' field. Never writes the station calibration, a delivery or a published pointer."""
    import os
    path = os.environ.get('EGO02_DEV_STEREO')
    if not path:
        return calibration
    if not os.environ.get('EGO02_DEV_OUT'):
        raise ValueError('EGO02_DEV_STEREO is development-only (set EGO02_DEV_OUT)')
    import copy
    import hashlib
    cand = json.loads(Path(path).read_text(encoding='utf8'))
    if 'devVariant' in cand:
        # a development variant of the recording's own (factory) calibration: baselineScale (translation x s, same
        # rotation) and principal-point shifts {cam0|cam1: {dcx, dcy}} in px
        v = cand['devVariant']
        out = copy.deepcopy(calibration)
        e = dict(out['reported_transforms']['/ego/camera/1/extrinsics'])
        e['translation'] = (np.asarray(e['translation'], float) * float(v.get('baselineScale', 1.))).tolist()
        out['reported_transforms']['/ego/camera/1/extrinsics'] = e
        for eye in ('cam0', 'cam1'):
            sh = (v.get('principalPointShiftPx') or {}).get(eye)
            if not sh:
                continue
            key = [k for k, c in out['reported'].items() if isinstance(c, dict) and c.get('frame_id') == eye][0]
            c = dict(out['reported'][key])
            K = [float(x) for x in c['K']]
            K[2] += float(sh.get('dcx', 0.)); K[5] += float(sh.get('dcy', 0.))
            c['K'] = K
            if c.get('P'):
                P = [float(x) for x in c['P']]
                P[2] += float(sh.get('dcx', 0.)); P[6] += float(sh.get('dcy', 0.))
                c['P'] = P
            out['reported'][key] = c
        out['devStereoOverride'] = dict(candidate=str(path), devVariant=v)
        return out
    body = {k: v for k, v in cand.items() if k != 'sha256'}
    canon = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':')).encode('utf8')).hexdigest()
    if canon != cand.get('sha256'):
        raise ValueError('head-stereo candidate: canonical sha does not match its sha256 field')
    serial = ((calibration.get('camera_identity') or {}).get('serial'))
    if cand.get('serial') != serial:
        raise ValueError(f'head-stereo candidate is for serial {cand.get("serial")}, the recording is {serial}')
    from scipy.spatial.transform import Rotation
    R = np.asarray(cand['T_cam1_from_cam0']['rotation'], float)
    t = np.asarray(cand['T_cam1_from_cam0']['translationM'], float)
    out = copy.deepcopy(calibration)
    entry = dict(out['reported_transforms']['/ego/camera/1/extrinsics'])
    entry.update(translation=(-R.T @ t).tolist(), rotation=Rotation.from_matrix(R.T).as_quat().tolist())   # x, y, z, w
    out['reported_transforms']['/ego/camera/1/extrinsics'] = entry
    # a full 01 profile (cameras block, e.g. station v1 with refined K) also replaces the intrinsics, as 01's
    # head_stereo_profiles.effective_calibration does for a bound profile, so depth and the rebuilt world agree
    intr = []
    for eye in ('cam0', 'cam1'):
        cam = (cand.get('cameras') or {}).get(eye)
        if not cam:
            continue
        keys = [k for k, c in out['reported'].items() if isinstance(c, dict) and c.get('frame_id') == eye]
        if len(keys) != 1:
            raise ValueError(f'recording calibration has no unique {eye} intrinsics')
        old = out['reported'][keys[0]]
        if (old.get('width'), old.get('height')) != (cam['width'], cam['height']):
            raise ValueError(f'{eye}: candidate {cam["width"]}x{cam["height"]} != recording {old.get("width")}x{old.get("height")}')
        K = [float(v) for v in cam['K']]
        out['reported'][keys[0]] = dict(old, K=K, D=[float(v) for v in cam['D']], distortion_model='kannala_brandt',
                                        P=[K[0], K[1], K[2], 0., K[3], K[4], K[5], 0., K[6], K[7], K[8], 0.],
                                        source=f'dev head-stereo candidate {cand.get("serial")} v{cand.get("version")}')
        intr.append(eye)
    out['devStereoOverride'] = dict(candidate=str(path), sha256=canon, intrinsics=intr)
    return out


class FramesSource:
    """Model-free view of a segment (node 1.5 reconstruction, 2026-12-01): the 01 delivery's exposures (decoded when
    needed), cameras, wrists and the effective head-stereo calibration, without any object-model requirement."""

    FULL = (1920, 1080)

    def __init__(self, seg, full_res=False):
        import workflow_02_seg as w
        segment = _segment(seg)
        calibration = segment.session / 'calibration.json'
        view = w.delivery(segment, {}, calibration)
        if full_res and view.get('decode'):
            # node 1.5 option: the same exposures decoded at the sensor size into their own folder (02's 960 frames
            # are untouched); decoding needs PyAV (the service env); stage envs only map the paths
            dest = _data_root.viewer_data() / 'computed' / seg / '015-frames' / f'{self.FULL[0]}x{self.FULL[1]}'
            spec = dict(view['decode'], dest=str(dest))
            for f in view['frames']:
                f['images'] = [str(dest / f'cam{eye}' / Path(p).name) for eye, p in enumerate(f['images'][:2])]
            view['decode'] = spec
            wanted = [set(), set()]
            for f in view['frames']:
                for eye, p in enumerate(f['images'][:2]):
                    if not Path(p).is_file():
                        wanted[eye].add(int(Path(p).stem))
            if any(wanted):
                try:
                    from s02_hevc_frames import decode_exposures
                    decode_exposures(spec['port'], wanted, dest, project=VIEWER.parents[2], size=self.FULL)
                except ModuleNotFoundError:
                    pass
        try:
            if full_res:
                raise ModuleNotFoundError('full-res: no 960 decode')
            w.ensure_images(view)
        except ModuleNotFoundError:
            # this env has no PyAV: the 1.5 parent (service env) already decoded what decodes; exposures that never
            # decode (e.g. dropped eye frames) get the same blank placeholder ensure_images writes
            blank = Path((view.get('decode') or {}).get('dest', _data_root.viewer_data() / 'computed' / seg)) / 'missing-eye.jpg'
            if not blank.is_file():
                import cv2
                blank.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(blank), np.zeros((self.FULL[1] if full_res else 540, self.FULL[0] if full_res else 960, 3), np.uint8))
            for f in view['frames']:
                for eye, path in enumerate(f['images'][:2]):
                    if not Path(path).is_file():
                        f['images'][eye] = str(blank)
                        f.setdefault('missingEyes', []).append(eye)
        if view.get('deliveryStatus') not in (None, 'complete') and not view.get('frames'):
            raise w.NeedsInput([f"01 delivery {view.get('deliveryStatus')}"])
        self.clip = seg
        self.view = view
        self.calibration = dev_stereo_override(stereo_calibration(view, json.loads(calibration.read_text(encoding='utf8'))))
        self.rows = [dict(time_s=f['time_s'], camera=f['camera'], source_paths=list(f['images'])) for f in view['frames']]
        self.times = np.array([r['time_s'] for r in self.rows])

    exposure = None   # set below (same as SegSource.exposure)


class SegSource:
    def __init__(self, seg, allow_target_mismatch=True):
        import workflow_02_seg as w
        segment = _segment(seg)
        calibration = segment.session / 'calibration.json'
        view = w.delivery(segment, {}, calibration)
        w.ensure_images(view)
        missing = w.requirements(view, w.object_profile(view['objectId']))
        if missing:
            raise w.NeedsInput(missing)
        self.clip = seg
        self.view = view
        self.calibration = dev_stereo_override(stereo_calibration(view, json.loads(calibration.read_text(encoding='utf8'))))
        self.shape = dict(w.object_profile(view['objectId']), object_id=view['objectId'])
        self.revision = self.source_revision = 'default'
        self.sampling_identity = view['samplingIdentitySha256']
        self.index_path = _data_root.viewer_data() / 'computed' / seg / 'manifest-01-delivery.json'
        self.rows = [dict(time_s=f['time_s'], camera=f['camera'], source_paths=list(f['images'])) for f in view['frames']]
        self.times = np.array([r['time_s'] for r in self.rows])
        self.sensor = None
        self.geometry = dict(frames=self.rows, support=up_reference(seg, view))
        self.shape_accuracy_qualified = False

    def exposure(self, i):
        row = self.rows[i]
        eyes = [dict(eye=k, source_image=p, device_ns=int(Path(p).stem) if Path(p).stem.isdigit() else None, valid=False,
                     mask_path=None, occluder_path=None, marker_exclusion_path=None, coordinate_space='source_image_pixels')
                for k, p in enumerate(row['source_paths'])]
        return row, eyes

    def final_check(self):
        return dict(samplingIdentitySha256=self.sampling_identity, deliverySha256=self.view['deliverySha256'])


FramesSource.exposure = SegSource.exposure


def up_reference(seg, view):
    """'Up' for heights: 01 gUpWorld if delivered; else the measured 02 table normal of this segment
    (oriented to the camera side by the support fit; 02 layer-2 scene_support_02_base -- S3 retired 2026-11-30);
    else None (static segments wait for the support fit)."""
    if view.get('upWorld') is not None:
        return dict(normal_reference=list(view['upWorld']), source=view.get('upSource') or '01 gUpWorld')
    pointer = _data_root.viewer_data() / 'computed' / seg / 'manifest-08-support-base-30hz.json'
    if pointer.is_file():
        row = json.loads(pointer.read_text(encoding='utf8'))
        from workflow_freshness import judge
        if judge(row, view, clip=seg, static=True)['state'] == 'current':
            table = json.loads((_data_root.join(VIEWER.parent, row['supportUrl'])).read_text(encoding='utf8')).get('table') or {}
            if table.get('normalReference'):
                return dict(normal_reference=table['normalReference'], source='measured_table_normal')
    return dict(normal_reference=None, source='unavailable_until_support_fit')


def source_inputs(clip, allow_target_mismatch=True):
    """SourceInputs for legacy clips, SegSource for seg- segments."""
    if is_segment(clip):
        return SegSource(clip)
    from v7_source_inputs import SourceInputs
    return SourceInputs(clip, allow_target_mismatch=allow_target_mismatch)


def base_manifest(clip):
    if is_segment(clip):
        return seg_base(clip)
    return json.loads((_data_root.viewer_data() / 'computed' / clip / 'manifest-30hz.json').read_text(encoding='utf8'))
