"""Read-only node results of a registered segment for the web page (02 / 03 / 04 panels).

Every method's result is its own pointer file in viewer/computed/<seg>/, named by the method registry
(segPointer, else pointer) and bound to the segment's 01 delivery. This module

  * results(seg)        lists, per registry method, whether that result exists and is current
                        (status complete, outputHz 30, deliverySha256 and samplingIdentitySha256 equal to
                        the delivery), with its pointer URL — no file names are hard-coded in the page;
  * view(seg, method)   turns one current result into per-grid-frame image overlays (CAM0, 960x540) in
                        the shape the existing 01 player already draws (cupLines2d / handPoints2d).

Display only; nothing here is an input to computation.
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import json
from pathlib import Path
import sys

import numpy as np

from workflow_segments import ROOT, VIEWER, Segments, read

for path in (ROOT / 'code', VIEWER / 'compute'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

WIDTH, HEIGHT = 960, 540
NODES = ('tracking', 'skeleton')


def _delivery(segment):
    path = _data_root.viewer_data() / 'computed' / segment.key / 'manifest-01-delivery.json'
    return read(path) if path.is_file() else None


def _methods():
    from workflow_method_registry import nodes, segment_pointer
    for node in NODES:
        for method, row in nodes()[node]['methods'].items():
            if row.get('legacy'):
                continue
            pointer = segment_pointer(node, method)
            if pointer:
                yield node, method, row, pointer


def _state(segment, delivery, pointer, static=False, node=None, method=None):
    """(status, row, reason) by the shared rule workflow_freshness.judge; 'complete' means current.
    03 results also hash 03's own inputs (the operator touch map) as a run would see them now."""
    from workflow_freshness import judge
    path = _data_root.viewer_data() / 'computed' / segment.key / pointer
    if not path.is_file():
        return 'missing', None, '未计算'
    try:
        row = read(path)
    except (OSError, ValueError):
        return 'unreadable', None, '结果文件无法读取'
    if node == 'tracking' and delivery is not None:
        seg02 = _seg02_state(segment, method)
        if seg02 is not None:
            return seg02[0], row, seg02[1]
    extra = None
    if node == 'skeleton' and delivery is not None:
        from workflow_03_seg import current_extra_inputs
        extra = current_extra_inputs(segment, method, delivery)
    verdict = judge(row, delivery, clip=segment.key, static=static, extra=extra)
    if verdict['state'] == 'current':
        return 'complete', row, None
    if verdict['state'] == 'incomplete':
        return 'incomplete', row, f"结果状态 {row.get('status')}"
    return verdict['state'], row, verdict['reason']


# 2026-12-01: 02 layers are judged by 02's own rule (workflow_02_seg.pointer_state, read-only), the same verdict
# run_segment acts on -- it knows 02's extra inputs (01:headStereoCalibration, 03:hand03_touch_fast, boardAboveTableM,
# the object model, solver versions), which the generic port judge reported as 「无法核对」 after any delivery rewrite.
SEG02_STATES = {'current': ('complete', None), 'rebindable': ('rebindable', '可直接重绑（输入未变，无需重算）'),
                'contact_refresh': ('contact_refresh', '需刷新接触（03 接触已更新，GPU 层不变）'),
                'stale': ('stale', '02 的输入或方法版本已变化，需要重算'), 'missing': ('missing', '未计算')}


def _seg02_state(segment, method):
    """(status, reason) by workflow_02_seg.pointer_state(write=False), or None when 02 does not run this method."""
    import os
    import workflow_02_seg as w
    if method not in getattr(w, 'POINTERS', {}) or method not in getattr(w, 'RUN_ORDER', ()):
        return None
    assert not os.environ.get('EGO02_DEV_OUT'), 'EGO02_DEV_OUT must not be set for the page (it redirects 02 results)'
    try:
        state = w.pointer_state(segment.key, method, write=False)
    except (OSError, ValueError, KeyError) as error:
        return 'unreadable', f'02 状态无法判断：{error}'
    return SEG02_STATES.get(state, (state, state))


# results(seg) cache: keyed by the mtimes of everything the verdicts read (02's list), and the 02 / 03 / registry code.
_RESULTS_CACHE = {}


def _results_key(segment):
    from workflow_segments import ROOT as root
    files = []
    seg_dir = _data_root.viewer_data() / 'computed' / segment.key
    try:
        files += [p for p in seg_dir.iterdir() if p.suffix == '.json']
    except OSError:
        pass
    session = segment.session
    # 02 object model: 02's own location (data/ego/derived/<rec>/, 2026-12-01) and, during the move, the old
    # recording-folder copy -- 02's resolve decides which one wins; both stamps keep the cache honest
    files += [root / 'data/ego/derived' / segment.recording_id / '02-object-model.json', session / '02-object-model.json',
              session / 'metadata.json', root / 'outputs/capture-station/calibration/head-stereo/bindings.json',
              VIEWER / 'clip-catalog.json']
    files += list(VIEWER.glob('workflow-methods*.json'))
    files += [VIEWER / 'compute' / n for n in ('s02_base.py', 's02_support.py', 's02_evidence.py', 's02_object_model.py')]
    files += [Path(__file__).with_name(n) for n in ('workflow_02_seg.py', 'workflow_03_seg.py', 'workflow_freshness.py',
                                                   'workflow_method_registry.py', 'workflow_segment_view.py')]
    try:   # the recording's other segments (02 reads sibling deliveries) and the segment registry
        files += list((root / 'data/ego/derived' / segment.recording_id).glob('*.json'))
    except (OSError, AttributeError):
        pass
    stamp = []
    for path in files:
        try:
            st = path.stat()
            stamp.append((str(path), st.st_mtime_ns, st.st_size))
        except OSError:
            stamp.append((str(path), None, None))
    # 02 reads the 03 contact arrays and the base touch.npz through the pointer files above (their names change with
    # every new version, so a new array always comes with a pointer whose mtime changed)
    return tuple(sorted(stamp))


def results(seg, *, segments=None):
    segments = segments or Segments()
    segment = segments.resolve(seg)
    key = _results_key(segment)
    hit = _RESULTS_CACHE.get(segment.key)
    if hit and hit[0] == key:
        return hit[1]
    out = _results(segment)
    _RESULTS_CACHE[segment.key] = (key, out)
    return out


def _qc_summary(delivery):
    """The 01 acceptance (qc-summary.json, referenced by the delivery annotation qcSummary {schema, path, sha256}; not
    in deliverySha256): a compact read-only view for the 01 node, or None. A file whose sha256 no longer matches the
    reference is reported as such, never shown as current."""
    import hashlib
    ref = (delivery or {}).get('qcSummary')
    if not isinstance(ref, dict) or not ref.get('path'):
        return None
    path = _data_root.join(ROOT, ref['path'])
    if not path.is_file():
        return dict(state='missing', path=ref['path'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != ref.get('sha256'):
        return dict(state='changed', path=ref['path'])
    q = read(path)
    world, tm = q.get('world') or {}, q.get('timeModel') or {}
    return dict(state='ok', schema=q.get('schema'), playback=(q.get('playback') or {}).get('available'),
                timeModel=tm.get('state'), worldValid=world.get('validFrames'), worldTotal=world.get('totalFrames'),
                worldMatchesDelivery=world.get('matchesDelivery'),
                exo=[dict(role=c.get('role'), sync=c.get('sync'), matched=c.get('matchedSlots'), unique=c.get('uniqueSourceFrames'))
                     for c in (q.get('exo') or {}).get('cameras') or []],
                nextAction=q.get('nextAction'))


def _results(segment):
    delivery = _delivery(segment)
    rows = []
    for node, method, row, pointer in _methods():
        status, data, reason = _state(segment, delivery, pointer, bool(row.get('static')), node, method)
        rows.append(dict(node=node, method=method, label=row.get('label'), pointer=pointer,
                         url=f'viewer/computed/{segment.key}/{pointer}', status=status, reason=reason,
                         static=bool(row.get('static')), outputs=row.get('outputs', []),
                         objectValidFrames=(data or {}).get('objectValidFrames'), outputFrames=(data or {}).get('outputFrames')))
    return dict(clip=segment.key, deliverySha256=(delivery or {}).get('deliverySha256'),
                samplingIdentitySha256=(delivery or {}).get('samplingIdentitySha256'),
                gridFrames=len((delivery or {}).get('sampling', {}).get('frames', [])), methods=rows,
                warnings=(delivery or {}).get('warnings') or [], qcSummary=_qc_summary(delivery),
                objectModel=_object_model(segment))


def _object_model(segment):
    """The 1.5 node's layer for the segment (manifest-015-object-model.json): {status, modelId, source, resolvedFrom,
    modelHash, error?, reconstruction?} or {status: 'missing'} when there is no manifest. Display only."""
    from workflow_freshness import OBJECT_MODEL_POINTER
    path = _data_root.viewer_data() / 'computed' / segment.key / OBJECT_MODEL_POINTER
    if not path.is_file():
        return dict(status='missing', pointer=OBJECT_MODEL_POINTER)
    row = read(path)
    from workflow_freshness import segment_object_model
    active = segment_object_model(segment.key) or {}
    sel = active.get('selection') or {}
    return dict(status=row.get('status'), modelId=sel.get('modelId'), source=sel.get('source'),
                resolvedFrom=sel.get('resolvedFrom'), modelHash=active.get('modelHash'), error=row.get('error'),
                reconstruction=sel.get('reconstruction'), pointer=OBJECT_MODEL_POINTER)


def _cameras(segment, grid):
    """cameraFromWorld per delivery grid frame (the segment's aligned world), None where absent."""
    from workflow_alignment import segment_world
    world, _, problem = segment_world(segment)
    by_ns = {str(f['leftDeviceNs']): f.get('cameraFromWorld') for f in (world or {}).get('frames', [])} if not problem else {}
    return [by_ns.get(str(f['left_device_ns'])) for f in grid]


def _project(points_world, pose, camera):
    from ego_capture.hand_openxr_tracking import project_points
    r, t = np.asarray(pose['rotation'], float), np.asarray(pose['translationM'], float)
    xyz = np.asarray(points_world, float) @ r.T + t
    if (xyz[:, 2] <= 0.05).any():
        return None
    return project_points(xyz, camera)


def support_for(segment, delivery, index):
    """The table support shown with a 02 result: the same choice 04 makes (workflow_method_registry.
    segment_support_choice): the result's own support, else the first support pointer (layer-2, then S3) present.
    -> dict(source, normal, offset, supports=[dict(id, top, center, halfExtents, axes)], restsOn) or None."""
    from workflow_method_registry import segment_support_choice, nodes
    kind, pointer = segment_support_choice(index, _data_root.viewer_data() / 'computed' / segment.key)
    if kind == 'missing':
        return None
    if kind == 'tracking_result':
        own = index['support']
        if not own.get('normalReference'):
            return None
        sup = [dict(id=s.get('id'), top=s.get('topHeightAboveTableM'), center=s.get('centerReferenceM'),
                    halfExtents=s.get('halfExtentsM'), axes=s.get('halfExtentAxesReference')) for s in own.get('supports') or []]
        return dict(source=own.get('supportSource') or '02 追踪结果自带', normal=own['normalReference'], offset=own['offsetM'],
                    supports=sup, restsOn=own.get('cupRestsOn'))
    method = next((m for m, row in nodes()['tracking']['methods'].items()
                   if (row.get('segPointer') or row.get('pointer')) == pointer), None)
    status, row, _ = _state(segment, delivery, pointer, True, 'tracking', method)
    if status != 'complete' or not row.get('supportUrl'):
        return None
    url = _data_root.resolve(row['supportUrl'])
    rep_ = read(url if url.is_absolute() else _data_root.join(ROOT / 'outputs/toporetarget-human-pilot-20261026', url))
    t = rep_.get('table') or {}
    if not t.get('normalReference'):
        return None
    sup = [dict(id=s.get('id'), top=s.get('topHeightAboveTableM'), center=s.get('centerReferenceM'),
                halfExtents=s.get('halfExtentsM'), axes=s.get('halfExtentAxesReference')) for s in rep_.get('supports') or []]
    return dict(source=method or pointer, normal=t['normalReference'], offset=t['offsetM'], supports=sup, restsOn=rep_.get('cupRestsOn'))


def support_lines(support, anchor, size_m=.4, step_m=.1, samples=16):
    """World polylines: a size_m square grid on the table plane around `anchor` (its projection on the plane), and
    each local support's top outline (rectangle at its height)."""
    n = np.asarray(support['normal'], float)
    n /= np.linalg.norm(n)
    off = float(support['offset'])
    c = np.asarray(anchor, float)
    c = c - (c @ n + off) * n
    u = np.cross(n, [0, 0, 1.]) if abs(n[2]) < .9 else np.cross(n, [1., 0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    half = size_m / 2
    ts = np.linspace(-half, half, samples)
    lines = []
    for k in np.arange(-half, half + 1e-9, step_m):
        lines.append(('table', [c + k * u + t * v for t in ts]))
        lines.append(('table', [c + t * u + k * v for t in ts]))
    for s in support.get('supports') or []:
        if s.get('center') is None or s.get('halfExtents') is None or s.get('axes') is None or s.get('top') is None:
            continue
        sc = np.asarray(s['center'], float)
        sc = sc - (sc @ n + off - float(s['top'])) * n
        a, b = (np.asarray(x, float) for x in s['axes'])
        ea, eb = (float(x) for x in s['halfExtents'])
        corners = [sc + ea * a + eb * b, sc - ea * a + eb * b, sc - ea * a - eb * b, sc + ea * a - eb * b]
        lines.append(('local', [corners[i % 4] + (corners[(i + 1) % 4] - corners[i % 4]) * t
                                for i in range(4) for t in np.linspace(0, 1, 6)]))
    return lines


HAND_KIND_LABEL = dict(missing='缺失', observed='腕标签观测', interpolated='腕插值补齐', repaired='修补', held='腕保持')


def _hand_confidence(conf, i):
    """Card fields from a 03 hand30 array file: frameConfidence (frame_confidence = hand x wrist confidence), kind/kindLabel
    from wrist_kind, wrist/hand confidence and badFrame; uncleaned methods (no frame_confidence) get uncleaned=True."""
    if 'frame_confidence' not in conf:
        return dict(uncleaned=True)
    names = [str(x) for x in conf.get('kind_names', ())]
    k = int(conf['wrist_kind'][i]) if 'wrist_kind' in conf else -1
    kind = names[k] if 0 <= k < len(names) else None
    out = dict(frameConfidence=float(conf['frame_confidence'][i]), kind=kind, kindLabel=HAND_KIND_LABEL.get(kind, kind))
    for key, name in (('wrist_confidence', 'wristConfidence'), ('hand_confidence', 'handConfidence')):
        if key in conf:
            out[name] = float(conf[key][i])
    if 'bad_frame' in conf:
        out['badFrame'] = bool(conf['bad_frame'][i])
    return out


_VIEW_CACHE = {}           # (seg, method) -> (input stamps, view); a few MB each, the page shows one segment at a time
_VIEW_CACHE_MAX = 24


def view(seg, method, *, segments=None):
    """One method's per-frame overlays (cached by the same input stamps as results(), 2026-12-01)."""
    segments = segments or Segments()
    segment = segments.resolve(seg)
    key = _results_key(segment)
    hit = _VIEW_CACHE.get((segment.key, method))
    if hit and hit[0] == key:
        return hit[1]
    out = _view(segment, method)
    _VIEW_CACHE.pop((segment.key, method), None)
    while len(_VIEW_CACHE) >= _VIEW_CACHE_MAX:
        _VIEW_CACHE.pop(next(iter(_VIEW_CACHE)))
    _VIEW_CACHE[(segment.key, method)] = (key, out)
    return out


_PAYLOAD_CACHE = {}        # (seg, method) -> (id of the cached view, json bytes, gzip bytes)


def view_payload(seg, method):
    """(json bytes, gzip bytes) of view(seg, method), encoded once per cached view (3 MB JSON took ~0.8 s to encode
    and compress on every request)."""
    import gzip
    out = view(seg, method)
    key = (seg, method)
    hit = _PAYLOAD_CACHE.get(key)
    if hit and hit[0] is out:
        return hit[1], hit[2]
    raw = json.dumps(out, ensure_ascii=False, allow_nan=False).encode('utf-8')
    packed = gzip.compress(raw, compresslevel=5, mtime=0)
    _PAYLOAD_CACHE[key] = (out, raw, packed)
    while len(_PAYLOAD_CACHE) > _VIEW_CACHE_MAX:
        _PAYLOAD_CACHE.pop(next(iter(_PAYLOAD_CACHE)))
    return raw, packed


def _view(segment, method):
    from workflow_method_registry import nodes
    delivery = _delivery(segment)
    found = next(((node, row, pointer) for node, m, row, pointer in _methods() if m == method), None)
    if found is None:
        raise ValueError('该方法不能在登记片段上显示')
    node, row, pointer = found
    status, index, reason = _state(segment, delivery, pointer, bool(row.get('static')), node, method)
    base = dict(clip=segment.key, method=method, node=node, status=status, reason=reason, pointer=pointer)
    if status != 'complete' or row.get('static') or 'object30' not in row.get('outputs', []) and 'hand30' not in row.get('outputs', []):
        return dict(base, frames=[])
    grid = delivery['sampling']['frames']
    calibration = read(segment.session / 'calibration.json')
    from generic_cup_estimator import CupModel
    poses = _cameras(segment, grid)
    frames = []
    support = None
    if 'object30' in row.get('outputs', []):
        from ego_object_priors import resolve
        meta = read(segment.session / 'metadata.json')
        object_id = index.get('recordedObjectId') or meta.get('object_id')
        geometry = dict(resolve(object_id)['geometryMeters'], object_id=object_id)
        model = CupModel(geometry, calibration, WIDTH)
        sidecar = read(_data_root.join(ROOT / 'outputs/toporetarget-human-pilot-20261026', index['objectSidecarUrl']))
        if len(sidecar['frames']) != len(grid):
            raise ValueError('物体轨迹帧数与交付网格不一致')
        # Table support (display only): the grid around the object's first valid position, projected per frame.
        support = support_for(segment, delivery, index)
        anchor = next((s['center_reference_m'] for s in sidecar['frames'] if s.get('valid') and s.get('center_reference_m') is not None), None)
        plane_lines = support_lines(support, anchor) if support and anchor is not None else []
        for i, (sample, pose) in enumerate(zip(sidecar['frames'], poses)):
            overlay = dict(available=True, valid=False)
            if sample.get('valid') and pose and sample.get('center_reference_m') is not None:
                pixels = _project(model.points(np.asarray(sample['center_reference_m']), np.asarray(sample['axis_reference'])),
                                  pose, model.cams[0])
                if pixels is not None:
                    p = pixels.tolist()
                    lines = [p[:32] + p[:1], p[32:] + p[32:33]] + [[p[k], p[k + 32]] for k in range(0, 32, 8)]
                    overlay = dict(available=True, valid=True, status='02 段结果', cupLines2d=lines,
                                   interpolated=bool(sample.get('interpolated')))
                    if isinstance(sample.get('confidence'), dict):
                        # per-frame confidence written by the method (e.g. S4 + touch v3), shown on the method card
                        overlay.update(confidence=sample['confidence'], holdPhase=sample.get('holdPhase'),
                                       conditionalPrediction=bool(sample.get('conditional_prediction')))
            if plane_lines and pose:
                table2d, local2d = [], []
                for kind, pts in plane_lines:
                    px = _project(np.asarray(pts), pose, model.cams[0])
                    if px is not None:
                        (table2d if kind == 'table' else local2d).append(px.tolist())
                overlay.update(supportLines2d=table2d, localSupportLines2d=local2d)
            frames.append(dict(i=i, time_s=grid[i]['time_s'], leftDeviceNs=str(grid[i]['left_device_ns']), overlay=overlay))
    else:
        arrays_url = index.get('arraysUrl')
        if not arrays_url:
            raise ValueError('03 结果没有手部数组')
        with np.load(_data_root.join(ROOT / 'outputs/toporetarget-human-pilot-20261026', arrays_url), allow_pickle=False) as z:
            joints, valid = z['source_joints_reference_m'], z['source_hand_valid']
            chains = [json.loads(c) for c in z['finger_joint_chains']]
            # 03 per-frame confidence (cleaned methods publish it; uncleaned ones say so), shown on the method card
            conf = {k: z[k] for k in ('frame_confidence', 'wrist_confidence', 'hand_confidence', 'wrist_kind', 'kind_names',
                                      'bad_frame') if k in z.files}
        if len(joints) != len(grid):
            raise ValueError('手形帧数与交付网格不一致')
        edges = [[a, b] for chain in chains for a, b in zip(chain, chain[1:])]
        model = CupModel(dict(height_m=.1, rim_diameter_m=.08, bottom_diameter_m=.05), calibration, WIDTH)
        for i, pose in enumerate(poses):
            overlay = dict(available=True, valid=False)
            if valid[i] and pose and np.isfinite(joints[i]).all():
                pixels = _project(joints[i], pose, model.cams[0])
                if pixels is not None:
                    overlay = dict(available=True, valid=True, status='03 段结果', handPoints2d=pixels.tolist(),
                                   handEdges=edges)
                    overlay.update(_hand_confidence(conf, i))
            frames.append(dict(i=i, time_s=grid[i]['time_s'], leftDeviceNs=str(grid[i]['left_device_ns']), overlay=overlay))
    sup_info = None
    if 'object30' in row.get('outputs', []) and support:
        sup_info = dict(source=support['source'], restsOn=support.get('restsOn'),
                        localSupports=[dict(id=s['id'], topHeightCm=None if s.get('top') is None else round(float(s['top']) * 100, 1))
                                       for s in support.get('supports') or []])
    return dict(base, kind='object' if 'object30' in row.get('outputs', []) else 'hand', size=[WIDTH, HEIGHT], support=sup_info,
                validFrames=sum(f['overlay']['valid'] for f in frames), frames=frames)
