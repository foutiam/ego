"""02 object_contact_s4_track, per-exposure stage (runtime/envs/fpose-gpu, local GPU):

  FoundationStereo depth (s4_stereo_depth) on the rectified pair
  + s4_segment SAM 2.1 video masks (cup, hands, competing cup-like objects)
  -> FoundationPose: multi-hypothesis registration (its own refiner + scorer, top-K kept), tracking with
     track_one, its scorer re-applied to the tracked pose, re-registration when a check fails;
  -> per-exposure checks, both eyes (the model is projected with the recorded fisheye calibration):
       visible-silhouette IoU per eye over pixels not covered by a hand (lateral error shows in BOTH eyes),
       cup-mask coverage (cup pixels the model leaves unexplained), depth residual on visible cup pixels,
       continuity with the last accepted pose, competition with the distractor tracks;
  -> identityState tracked | lost | recovered; position / orientation quality kept separately.
Whole-segment smoothing / uncertainty is the next stage (s4_graph.py, GTSAM env). Upstream FoundationPose
and FoundationStereo stay unchanged (adapters only).

  python s4_track.py --clip seg-... --segmentation <s4_segment output dir> --output <new dir> [--window a:b]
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
import time

import cv2
import numpy as np

# 2026-12-01: code / model locations through scripts/data_root (EGO_CODE_ROOT / EGO_MODELS_ROOT; same paths by default)
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'scripts'))
import data_root  # noqa: E402
VIEWER = Path(__file__).resolve().parents[1]
ROOT = data_root.code_root()
PAGE = VIEWER.parent
sys.path[:0] = [str(ROOT / 'adapters/fpose_shims'), str(ROOT / 'third_party/FoundationPose-main'),
                str(VIEWER / 'compute'), str(ROOT / 'code'), str(ROOT / 'scripts')]

CONFIG = dict(register_iterations=5, track_iterations=2, keep_hypotheses=5, min_mask_pixels=150,
              symmetry_step_deg=10, depth_scale=float(os.environ.get('S4_DEPTH_SCALE', '1')), depth_iters=int(os.environ.get('S4_DEPTH_ITERS', '4')), depth_variant='vits', depth_roi=True, depth_batch=True,
              min_iou=.55, min_iou_each=.35, min_coverage=.70, max_unseen_s=.4, max_depth_residual_m=.015, max_jump_m_per_s=1.5, max_jump_floor_m=.03,
              max_axis_jump_deg_per_s=360., rot_jump_floor_deg=20., table_frames=10, table_ransac_m=.004, partial_other_coverage=.4, local_ring_px=25, local_support_min_m=.004, partial_quality=.4, hand_cover_fraction=.6, max_hand_occluded_s=2.5, distractor_overlap=.30, recover_after=2)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def unpack(path, key):
    z = np.load(path, allow_pickle=False)
    if key not in z.files:
        return None
    w = int(z['shape'][1])
    return np.unpackbits(z[key], axis=-1, count=w).astype(bool)


DUPLICATE_OVERLAP = .8


def masks(seg_dir, trim_support_rule=True):
    out = []
    for eye in (0, 1):
        p = Path(seg_dir) / f'masks-eye{eye}.npz'
        z = np.load(p, allow_pickle=False)
        others = [unpack(p, k) for k in z.files if k.startswith('other_') and not k.startswith('other_support')]
        cup = unpack(p, 'cup')
        # A 'competitor' that covers the target on most exposures is a second SAM 2 track of the same object, not a
        # look-alike: it would veto every measurement (overlap 1.0). Drop such duplicates (object independent).
        area = cup.reshape(len(cup), -1).sum(1)
        seen = area >= 50
        keep = []
        for o in others:
            frac = (cup & o).reshape(len(cup), -1).sum(1) / np.maximum(area, 1)
            if seen.any() and np.median(frac[seen]) > DUPLICATE_OVERLAP:
                continue
            keep.append(o)
        out.append(dict(cup=cup, hand=unpack(p, 'hand'), others=keep, duplicatesDropped=len(others) - len(keep)))
    # Support trimming per exposure (the S12 rule, s12_silhouette_stereo.trim_support): a disc/coaster merged
    # under the cup is cut off and its rows become 'unknown' (added to the occluded region), so they neither
    # count as cup evidence nor penalise the model.
    from s12_silhouette_stereo import trim_support
    trimmed = 0
    # The width-profile rule (a lower part wider again than the widest row is a support) holds for objects with a
    # symmetry axis standing on a support; it is applied only when the 07 object declares / has one.
    for i in (range(len(out[0]['cup'])) if trim_support_rule else ()):
        for e in (0, 1):
            m, o = out[e]['cup'][i], out[1 - e]['cup'][i]
            if m.sum() < 50:
                continue
            cut, unknown, info = trim_support(m, o if o.sum() >= 50 else None)
            if info.get('trimmed'):
                out[e]['cup'][i] = cut
                out[e]['hand'][i] = out[e]['hand'][i] | unknown
                trimmed += 1
    out[0]['supportTrimmed'] = trimmed
    return out


def silhouette(model, c, a, camera, eye, shape):
    """Filled projection of the 07 object mesh in one fisheye eye (s4_object.ObjectModel; `a` = full rotation
    world<-object, or the symmetry axis for a symmetric object)."""
    if not camera or not camera.get('valid') or 'R_cam_from_reference' not in camera:
        return None                      # exposure without a camera pose (01 marks it invalid): nothing to project
    f = dict(eye=eye, R=np.asarray(camera['R_cam_from_reference'], float), t=np.asarray(camera['t_cam_from_reference_m'], float))
    try:
        return model.silhouette(np.asarray(c, float), np.asarray(a, float), f, shape)
    except (ValueError, cv2.error):
        return None


def axis_of(a):
    """Symmetry axis (vector) or the z column of a full rotation."""
    a = np.asarray(a, float)
    return a[:, 2] if a.ndim == 2 else a


def rotation_gate(group, orient, prev, dt):
    """(angle deg modulo the symmetry group, ok): ok when the orientation turned at most
    max(max_axis_jump_deg_per_s * dt, rot_jump_floor_deg) since the previous accepted measurement."""
    ang = group.rot_distance(orient, prev)
    return ang, ang <= max(CONFIG['max_axis_jump_deg_per_s'] * dt, CONFIG['rot_jump_floor_deg'])


def same_orientation(a, b, deg=10.):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.ndim == 1:
        return abs(a @ b) > np.cos(np.radians(deg))
    return np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))) < deg


def check_pose(model, c, a, camera, eyes_masks, i):
    """Two-sided, occlusion-aware image checks in both eyes. Returns dict of per-eye values."""
    out = dict(iou=[], coverage=[], visibleModelFraction=[])
    for eye, m in enumerate(eyes_masks):
        cup, hand = m['cup'][i], m['hand'][i]
        sil = silhouette(model, c, a, camera, eye, cup.shape)
        if sil is None or not cup.any():
            out['iou'].append(None); out['coverage'].append(None); out['visibleModelFraction'].append(None)
            continue
        free = ~cv2.dilate(hand.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        vis_model = sil & free
        inter = (vis_model & cup).sum()
        union = (vis_model | (cup & free)).sum()
        out['iou'].append(float(inter / max(union, 1)))                      # model vs evidence where not occluded
        out['coverage'].append(float((cup & sil).sum() / max(cup.sum(), 1)))  # every reliable cup pixel explained
        out['visibleModelFraction'].append(float(vis_model.sum() / max(sil.sum(), 1)))
    return out


# Occlusion strategies (each switchable, S4_OCCL=comma list of: partial,hand_evidence; default all on).
_OCC = set(filter(None, os.environ.get('S4_OCCL', 'partial,hand_evidence').split(',')))
# Development switches (default off, 2026-11-29): S4_EYE_CHECK=1 checks per exposure that both eyes' target masks
# are the same object (s02_eye_consistency); S4_MONO_EYE=1 then accepts a one-eye measurement when one eye agrees
# well with the pose (iou >= MONO['min_iou']) and the other eye tracks something else (inconsistent pair, iou low):
# measurementKind 'mono', monoEye 'L'/'R', measurementSigmaScale > 1 (qualities divided by it).
EYE_CHECK = os.environ.get('S4_EYE_CHECK') == '1'          # off by default (rule set 2026-11-29-5)
MONO_EYE = os.environ.get('S4_MONO_EYE') == '1'            # off by default (rule set 2026-11-29-5)
MONO = dict(min_iou=.8, sigma_scale=2.0, orientation_quality=.05)
# S4_GLOVE_CHECK=1 (dev, default off): an eye whose target mask lies mostly on the glove's wrist module (a disc of
# GLOVE['radius_m'] around the 01 wrist, projected into that eye) has the wrong identity, even when both eyes agree.
GLOVE_CHECK = os.environ.get('S4_GLOVE_CHECK') == '1'      # off by default (rule set 2026-11-29-5)
# S4_DEPTH_CHECK=1 (dev, default off): a candidate pose whose rendered 07 surface contradicts the 02 stereo depth on
# the unoccluded target pixels (s02_depth_check: p80(stereo - model) < -3 cm or p50 > +3 cm) is not a measurement.
DEPTH_CHECK = os.environ.get('S4_DEPTH_CHECK', '1') == '1'
# S02_GRAY_SKIP=1 (dev, default off): grey packet-loss exposures (s02_gray_frames) carry no evidence in that eye: its
# mask is ignored; both eyes grey -> the exposure is 'unusable' (not a loss: the identity state is kept).
GRAY_SKIP = os.environ.get('S02_GRAY_SKIP', '1') == '1'
GLOVE = dict(radius_m=.05, max_fraction=.5)


def glove_fraction(model, view_frame, camera, cup, eye):
    """Fraction of the eye's target mask inside the projected wrist-module disc (None without a wrist pose)."""
    wr = view_frame.get('wrist') if view_frame else None
    if wr is None or not camera or not camera.get('valid') or not cup.any():
        return None
    p = np.asarray(camera['R_cam_from_reference'], float) @ np.asarray(wr[1], float) + np.asarray(camera['t_cam_from_reference_m'], float)
    q = p if eye == 0 else model.r10 @ p + model.t10
    if q[2] <= .05:
        return None
    side = np.cross(q, [0, 1., 0]); side /= np.linalg.norm(side)
    uv = model.projection.project_points(np.stack([q, q + side * GLOVE['radius_m']]), model.cams[eye])
    if not np.isfinite(uv).all():
        return None
    r = float(np.linalg.norm(uv[1] - uv[0]))
    yy, xx = np.nonzero(cup)
    inside = (xx - uv[0][0]) ** 2 + (yy - uv[0][1]) ** 2 <= r * r
    return float(inside.mean())
OCCL = dict(partial='partial' in _OCC, hand_evidence='hand_evidence' in _OCC)


def fit_table(P, rows):
    """RANSAC plane through the FoundationStereo table points; normal oriented toward the cup (up)."""
    if len(P) < 300:
        return dict(status='unavailable', reason='too few table points', points=int(len(P)))
    rng = np.random.default_rng(0)
    best = None
    for _ in range(300):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        nrm = np.cross(b - a, c - a)
        if np.linalg.norm(nrm) < 1e-9:
            continue
        nrm /= np.linalg.norm(nrm)
        inl = np.abs((P - a) @ nrm) < CONFIG['table_ransac_m']
        if best is None or inl.sum() > best.sum():
            best = inl
    Q = P[best]
    centroid = Q.mean(0)
    nrm = np.linalg.svd(Q - centroid)[2][-1]
    cups = np.array([r['center_reference_m'] for r in rows if r.get('valid')])
    if len(cups) and np.median((cups - centroid) @ nrm) < 0:
        nrm = -nrm
    off = -float(nrm @ centroid)
    return dict(status='complete', supportSource='s4_foundationstereo_table_ring_rest_frames', normalReference=nrm.tolist(),
                offsetM=off, inlierFraction=float(best.mean()), rmsM=float(np.sqrt(np.mean(((Q - centroid) @ nrm) ** 2))),
                points=int(len(P)), planeEquation='heightM(x) = normalReference . x + offsetM (normal up)')


# Objects without a symmetry axis (2026-12-01, e.g. a carton): FoundationPose keeps every rotation hypothesis (no
# symmetry clustering), and one register pass over all of them exceeds the 5 GB track lease. The hypotheses are then
# registered in chunks of REGISTER_CHUNK; each chunk's best keep_per_chunk poses are re-scored together in one scorer
# pass (FoundationPose's scorer compares hypotheses with each other, so scores of separate chunks are not comparable),
# and est.poses / est.scores / est.pose_last are set from that joint ranking as register would set them.
REGISTER_CHUNK = int(os.environ.get('S4_REGISTER_CHUNK', '64'))


def register_chunked(est, chunk, K, rgb, depth, ob_mask, iteration, keep_per_chunk=30):
    import torch
    import estimater as E
    full = est.rot_grid
    if ((np.asarray(depth) >= .001) & (np.asarray(ob_mask) > 0)).sum() < 4:
        return est.register(K=K, rgb=rgb, depth=depth, ob_mask=ob_mask, iteration=iteration)
    cands = []
    try:
        for i in range(0, len(full), chunk):
            est.rot_grid = full[i:i + chunk]
            est.register(K=K, rgb=rgb, depth=depth, ob_mask=ob_mask, iteration=iteration)
            cands.append(est.poses[:keep_per_chunk].clone())
            torch.cuda.empty_cache()
    finally:
        est.rot_grid = full
    poses = torch.cat(cands)
    d = E.erode_depth(depth, radius=2, device='cuda')
    d = E.bilateral_filter_depth(d, radius=2, device='cuda')
    scores, _ = est.scorer.predict(mesh=est.mesh, rgb=rgb, depth=d, K=K, ob_in_cams=poses.data.cpu().numpy(), normal_map=None,
                                   mesh_tensors=est.mesh_tensors, glctx=est.glctx, mesh_diameter=est.diameter, get_vis=False)
    ids = torch.as_tensor(scores).argsort(descending=True)
    est.poses, est.scores = poses[ids], scores[ids]
    est.pose_last, est.best_id = est.poses[0], ids[0]
    return (est.poses[0] @ est.get_tf_to_centered_mesh()).data.cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--clip', required=True)
    ap.add_argument('--segmentation', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path)
    ap.add_argument('--window', default=None)
    a = ap.parse_args()
    try:
        import s02_gpu_peaks
        s02_gpu_peaks.install('track', a.clip)                           # GPU peak sample at exit (never changes outputs)
    except Exception:
        pass
    import torch
    import trimesh
    import nvdiffrast.torch as dr
    from estimater import FoundationPose, ScorePredictor, PoseRefinePredictor
    from s4_object import ObjectModel
    from v7_stereo_pointcloud import StereoCloud
    from s02_seg_source import source_inputs
    from s4_stereo_depth import StereoDepth
    started = time.perf_counter()
    if os.environ.get('S4_GPU_FRACTION'):
        torch.cuda.set_per_process_memory_fraction(float(os.environ['S4_GPU_FRACTION']), 0)
    a.output.mkdir(parents=True, exist_ok=False)
    src = source_inputs(a.clip)
    seg = json.loads((a.segmentation / 'segmentation.json').read_text(encoding='utf8'))
    M = None   # loaded after the 07 object model (its symmetry decides the support-trimming rule)
    n_all = len(src.rows)
    lo, hi = (0, n_all) if not a.window else map(int, a.window.split(':'))
    first = cv2.imread(src.exposure(0)[1][0]['source_image'])
    H, W = first.shape[:2]
    model = ObjectModel(src.shape['object_id'], src.calibration, W, selection=(getattr(src, 'view', None) or {}).get('objectModel'))    # every object parameter from 07
    M = masks(a.segmentation, trim_support_rule=model.symmetry_axis is not None)
    import s02_exo_assist as XA                     # dev flag S02_EXO_ASSIST (default off): EXO as a third view
    exo_ctx = XA.load(a.segmentation, getattr(src, 'view', None) or {}, seg=a.clip)
    if len(M[0]['cup']) != n_all:
        raise ValueError('segmentation does not cover this source')
    cloud = StereoCloud(model, (W, H))
    K = np.array([[cloud.Q[2, 3], 0, -cloud.Q[0, 3]], [0, cloud.Q[2, 3], -cloud.Q[1, 3]], [0, 0, 1]], float)
    desc_path = sorted((_data_root.viewer_data() / 'objects07' / src.shape['object_id']).glob('*/descriptor.json'))[-1]
    desc = json.loads(desc_path.read_text(encoding='utf8'))
    mesh_path = desc_path.parent / desc['mesh_path']
    if sha(mesh_path) != desc['mesh_sha256']:
        raise ValueError('07 mesh artifact changed')
    mesh = trimesh.load(str(mesh_path), process=False)
    if DEPTH_CHECK:
        import s02_depth_check as DC
        dc_pts = DC.surface_points(mesh)
    step = np.deg2rad(CONFIG['symmetry_step_deg'])
    # FoundationPose symmetry hypotheses from the 07 object's symmetry (declared or measured); none -> identity.
    sym_axis = model.symmetry_axis if model.symmetry_axis is not None else None
    if sym_axis is None:
        # 2026-12-01: discrete group (e.g. a plain box: 180 deg turns) when the model looks the same under it, else the
        # identity only (SymmetryGroup.symmetry_tfs)
        sym = model.symmetry.symmetry_tfs()
    else:
        sym = np.stack([np.r_[np.c_[trimesh.transformations.rotation_matrix(t, sym_axis)[:3, :3], np.zeros(3)], [[0, 0, 0, 1]]]
                        for t in np.arange(0, 2 * np.pi, step)])
    scratch = a.output / '_tmp'
    scratch.mkdir()
    original_export = trimesh.Trimesh.export

    def export(self, file_obj=None, *x, **k):
        if isinstance(file_obj, str) and file_obj.startswith('/tmp/'):
            file_obj = str(scratch / Path(file_obj).name)
        return original_export(self, file_obj, *x, **k)
    trimesh.Trimesh.export = export
    t0 = time.perf_counter()
    est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh, scorer=ScorePredictor(),
                         refiner=PoseRefinePredictor(), glctx=dr.RasterizeCudaContext(),
                         symmetry_tfs=torch.as_tensor(sym, dtype=torch.float32, device='cuda'), debug=0,
                         debug_dir=str(a.output / '_debug'))
    # Layer 1 (02 shared perception): the segment's FoundationStereo depth, computed once (s02_depth_cache.py).
    # Without it (S4_DEPTH_CACHE unset) the depth is computed here as before.
    depth_cache_path = os.environ.get('S4_DEPTH_CACHE')
    stereo = None if depth_cache_path else StereoDepth(CONFIG['depth_variant'], CONFIG['depth_iters'], CONFIG['depth_scale'])
    load_s = time.perf_counter() - t0
    tf_center = est.get_tf_to_centered_mesh().cpu().numpy()

    def to_world(pose_rect, camera):
        """(centre, axis-or-rotation) in the world: axis = the 07 symmetry axis for a symmetric object, otherwise the
        full rotation world<-object (its z column is reported as axis_reference for display)."""
        R = np.asarray(camera['R_cam_from_reference'], float)
        t = np.asarray(camera['t_cam_from_reference_m'], float)
        c = R.T @ (cloud.R0.T @ pose_rect[:3, 3] - t)
        Rw = R.T @ cloud.R0.T @ pose_rect[:3, :3]
        if model.symmetry_axis is not None:
            ax = Rw @ model.symmetry_axis
            return c, ax / np.linalg.norm(ax)
        # 2026-12-01: a discrete group -> the equivalent rotation nearest the last accepted one (continuity)
        ref = None if last_ok is None or last_ok.get('rotation_reference') is None else last_ok['rotation_reference']
        return c, model.symmetry.canonical(Rw, ref)

    def raw_rotation(pose_rect, camera):
        R = np.asarray(camera['R_cam_from_reference'], float)
        return R.T @ cloud.R0.T @ pose_rect[:3, :3]

    def score(poses_rect, rgb, depth):
        """FoundationPose's own scorer on given poses (centred-mesh convention)."""
        p = np.stack([q @ np.linalg.inv(tf_center) for q in poses_rect]).astype(np.float32)
        s, _ = est.scorer.predict(mesh=est.mesh, rgb=rgb, depth=depth, K=K, ob_in_cams=p, normal_map=None,
                                  mesh_tensors=est.mesh_tensors, glctx=est.glctx, mesh_diameter=est.diameter, get_vis=False)
        return np.asarray(s.detach().cpu().numpy() if hasattr(s, 'detach') else s, float)

    timing = dict(depth=0., register=0., track=0., score=0., checks=0., read=0.)
    rows, state, last_ok, last_pose, recovering, unseen_since, last_box = [], 'lost', None, None, 0, None, None
    prev_ok = None                 # the accepted measurement before last_ok (constant-velocity seed, S02_EXO_ASSIST)
    reg_store = {}                 # rejected exposures: all kept register hypotheses (world), for analysis
    table_pts = []
    local_pts = dict(start=[], end=[])
    # Batched FoundationStereo depth for the whole window (fixed-size ROI around the cup, B frames per forward).
    td = time.perf_counter()
    rects, boxes, last = {}, {}, None
    for i in range(lo, hi):
        row_i, eyes_i = src.exposure(i)
        rects[i] = [cv2.remap(cv2.imread(e['source_image']), *cloud.maps[k], cv2.INTER_LINEAR) for k, e in enumerate(eyes_i)]
        m = cv2.remap(M[0]['cup'][i].astype(np.uint8), *cloud.maps[0], cv2.INTER_NEAREST) > 0
        if m.sum() >= 20:
            ys_, xs_ = np.nonzero(m)
            last = [xs_.min(), ys_.min(), xs_.max(), ys_.max()]
        boxes[i] = last
    first_box = next((b for b in boxes.values() if b is not None), None)
    for i in range(lo, hi):
        boxes[i] = boxes[i] if boxes[i] is not None else first_box
    known = [b for b in boxes.values() if b is not None]
    depth_cache = {}
    if depth_cache_path:
        from s02_depth_cache import DepthCache
        cached = DepthCache(depth_cache_path)
        if len(cached) != n_all or cached.shape != (H, W):
            raise ValueError('02 depth cache does not match this segment')
        class _Lazy(dict):                     # full maps rebuilt per exposure on use (not all held in RAM)
            def __contains__(self, i):
                return lo <= i < hi

            def pop(self, i, *default):
                return cached[i]
        depth_cache = _Lazy()
    elif CONFIG['depth_batch'] and known:
        bw = max(b[2] - b[0] for b in known) + 2 * 60 + 120
        bh = max(b[3] - b[1] for b in known) + 2 * 60
        size = (int(min(W, 32 * np.ceil(bw / 32))), int(min(H, 32 * np.ceil(bh / 32))))
        order = list(range(lo, hi))
        maps = stereo.depth_cam0_roi_batch([tuple(rects[i]) for i in order], cloud.Q, cloud.sign, [boxes[i] for i in order], size)
        depth_cache = dict(zip(order, maps))
    timing['depth'] += time.perf_counter() - td
    hyp_id = 0
    grey = np.zeros((2, n_all), bool)
    if GRAY_SKIP:
        from s02_gray_frames import unusable
        man = json.loads(Path(src.index_path).read_text(encoding='utf8')) if getattr(src, 'index_path', None) else None
        grey, unusable_source = unusable(man, [[src.exposure(i)[1][e_]['source_image'] for i in range(n_all)] for e_ in (0, 1)])
        for e_ in (0, 1):
            for i in np.flatnonzero(grey[e_]):
                M[e_]['cup'][i] = False                # no image evidence in this eye
    for i in range(lo, hi):
        row, eyes = src.exposure(i)
        if GRAY_SKIP and grey[0, i] and grey[1, i]:
            rows.append(dict(index=i, time_s=float(row['time_s']), valid=False, identityState=state, hypothesisId=None,
                             mode=None, frame='recording_world', center_reference_m=None, axis_reference=None,
                             reason='frame unusable in both eyes (packet loss until keyframe)', unusable=True,
                             unusableEyes=[0, 1]))
            continue
        camera = row['camera']
        rec = dict(index=i, time_s=float(row['time_s']), valid=False, identityState='lost', hypothesisId=None,
                   mode=None, frame='recording_world', center_reference_m=None, axis_reference=None)
        if GRAY_SKIP and grey[:, i].any():
            rec['unusableEyes'] = [int(e_) for e_ in (0, 1) if grey[e_, i]]
        tr = time.perf_counter()
        rect = rects[i]
        timing['read'] += time.perf_counter() - tr
        cup0 = M[0]['cup'][i]
        mask = cv2.remap(cup0.astype(np.uint8), *cloud.maps[0], cv2.INTER_NEAREST) > 0
        hand_r = cv2.remap(M[0]['hand'][i].astype(np.uint8), *cloud.maps[0], cv2.INTER_NEAREST) > 0
        if not camera.get('valid'):
            rows.append(dict(rec, reason='camera_unavailable'))
            continue
        td = time.perf_counter()
        # Depth only around the cup: this exposure's eye-0 mask box, else the last box (cup hidden).
        if mask.sum() >= 20:
            ys, xs = np.nonzero(mask)
            last_box = [xs.min(), ys.min(), xs.max(), ys.max()]
        if i in depth_cache:
            depth = depth_cache.pop(i)
        elif CONFIG['depth_roi'] and last_box is not None:
            depth, _ = stereo.depth_cam0_roi(rect[0], rect[1], cloud.Q, cloud.sign, last_box)
        else:
            depth, _ = stereo.depth_cam0(rect[0], rect[1], cloud.Q, cloud.sign)
        torch.cuda.synchronize()
        timing['depth'] += time.perf_counter() - td
        rgb = cv2.cvtColor(rect[0], cv2.COLOR_BGR2RGB)
        eye_pair = None
        if EYE_CHECK or MONO_EYE:
            from s02_eye_consistency import consistency
            cup1_r = cv2.remap(M[1]['cup'][i].astype(np.uint8), *cloud.maps[1], cv2.INTER_NEAREST) > 0
            eye_pair = consistency(mask, cup1_r, depth, cloud.Q)
            rec['eyeConsistency'] = eye_pair
        glove_wrong = [False, False]
        if GLOVE_CHECK:
            vf = src.view['frames'][i] if hasattr(src, 'view') else None
            gf = [glove_fraction(model, vf, camera, M[k]['cup'][i], k) for k in (0, 1)]
            glove_wrong = [v is not None and v >= GLOVE['max_fraction'] for v in gf]
            rec['gloveFraction'] = [None if v is None else round(v, 3) for v in gf]
        # Table points for the S4 support plane: the ring around the cup's lower part on the first / last
        # exposures (cup at rest), from the same FoundationStereo depth as the pose (supportSource).
        if (i - lo < CONFIG['table_frames'] or hi - 1 - i < CONFIG['table_frames']) and mask.sum() >= CONFIG['min_mask_pixels']:
            phase = 'start' if i - lo < CONFIG['table_frames'] else 'end'
            ys_m = np.nonzero(mask)[0]
            low = int(ys_m.min() + .6 * (ys_m.max() - ys_m.min()))
            f_, cx_, cy_ = cloud.Q[2, 3], -cloud.Q[0, 3], -cloud.Q[1, 3]
            Rc_ = np.asarray(camera['R_cam_from_reference'], float)
            tc_ = np.asarray(camera['t_cam_from_reference_m'], float)
            # wide ring -> global table; narrow ring right at the object's base -> what it actually stands on
            for key, outer in (('table', 61), ('local', CONFIG['local_ring_px'])):
                ring = cv2.dilate(mask.astype(np.uint8), np.ones((outer, outer), np.uint8)) > 0
                ring &= ~(cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~hand_r & (depth > 0)
                ring[:low] = False
                vv, uu = np.nonzero(ring)
                if len(vv) > 120:
                    sel = np.linspace(0, len(vv) - 1, 400).astype(int)
                    Z = depth[vv[sel], uu[sel]]
                    Prect = np.c_[(uu[sel] - cx_) * Z / f_, (vv[sel] - cy_) * Z / f_, Z]
                    P = ((Prect @ cloud.R0) - tc_) @ Rc_
                    (table_pts if key == 'table' else local_pts[phase]).append(P)
        enough = mask.sum() >= CONFIG['min_mask_pixels']   # registration uses eye 0; eye 1 only validates
        # Competition: the cup mask must not be (mostly) a distractor track's region.
        overlap = max([float((cup0 & o[i]).sum() / max(cup0.sum(), 1)) for o in M[0]['others']] or [0.])
        rec['distractorOverlap'] = overlap
        candidates = []
        if last_pose is not None and state in ('tracked', 'recovered'):
            tt = time.perf_counter()
            p = est.track_one(rgb=rgb, depth=depth, K=K, iteration=CONFIG['track_iterations'])
            torch.cuda.synchronize()
            timing['track'] += time.perf_counter() - tt
            candidates.append(('track', p, hyp_id))
        need_register = not candidates
        visible_eyes = sum(M[k]['cup'][i].sum() >= CONFIG['min_mask_pixels'] for k in (0, 1))
        if candidates and visible_eyes == 0:
            # Cup hidden in both eyes: no image evidence; keep the tracker state for a short time (the graph
            # stage bridges with the wrist / neighbours), never accept the unobserved track as a measurement.
            unseen_since = unseen_since if unseen_since is not None else rec['time_s']
            limit_s = CONFIG['max_hand_occluded_s'] if OCCL['hand_evidence'] else CONFIG['max_unseen_s']
            if rec['time_s'] - unseen_since > limit_s:
                state, last_pose = 'lost', None
            occl = None
            if OCCL['hand_evidence'] and last_ok is not None:
                fr = []
                for k in (0, 1):
                    sil = silhouette(model, last_ok['center_reference_m'], last_ok.get('rotation_reference') or last_ok['axis_reference'],
                                     camera, k, M[k]['hand'][i].shape)
                    if sil is not None and sil.sum() > 0:
                        fr.append(float((sil & M[k]['hand'][i]).sum() / sil.sum()))
                occl = dict(handCoversPredictedCup=fr, byHand=bool(fr) and min(fr) >= CONFIG['hand_cover_fraction'])
                if occl['byHand']:
                    unseen_since = rec['time_s'] if unseen_since is None else unseen_since   # keep tracker state longer
                    if rec['time_s'] - unseen_since <= CONFIG['max_hand_occluded_s'] and state == 'lost' and last_pose is not None:
                        state = 'tracked'
            rows.append(dict(rec, identityState=state if state != 'lost' else 'lost', reason='cup not visible in either eye',
                             occluded=True, occlusionEvidence=occl))
            continue
        unseen_since = None
        def evaluate(cands):
            ts = time.perf_counter()
            sc = score([c[1] for c in cands], rgb, depth) if cands else []
            timing['score'] += time.perf_counter() - ts
            tc = time.perf_counter()
            out = []
            for (kind, p, hid), s in zip(cands, sc):
                c, ax = to_world(p, camera)
                chk = check_pose(model, c, ax, camera, M, i)
                ious = [v for v in chk['iou'] if v is not None]
                covs = [v for v in chk['coverage'] if v is not None]
                # Depth residual on visible cup pixels (rendered model depth approximated by its centre depth band).
                zc = float(p[2, 3])
                vis = mask & ~hand_r & (depth > 0)
                dres = float(np.median(np.abs(depth[vis] - zc))) if vis.sum() > 30 else None
                jump = None
                if last_ok is not None:
                    dt = max(rec['time_s'] - last_ok['time_s'], 1e-3)
                    jump = float(np.linalg.norm(c - np.asarray(last_ok['center_reference_m'])))
                    lim = max(CONFIG['max_jump_m_per_s'] * dt, CONFIG['max_jump_floor_m'])
                else:
                    lim = None
                # Eyes that see the cup (mask large enough) must all agree; at least one must agree well.
                seen = [k for k in (0, 1) if M[k]['cup'][i].sum() >= CONFIG['min_mask_pixels'] and chk['iou'][k] is not None
                        and not glove_wrong[k]]
                ok_img = bool(seen) and all(chk['iou'][k] >= CONFIG['min_iou_each'] and chk['coverage'][k] >= CONFIG['min_coverage']
                                            for k in seen) and max(chk['iou'][k] for k in seen) >= CONFIG['min_iou']
                ok_cont = jump is None or jump <= lim
                # 2026-12-01, every object: the orientation (modulo the symmetry group: the signed axis of an
                # axisymmetric object, the rotation otherwise) must not turn faster than max_axis_jump_deg_per_s since
                # the last accepted measurement (floor rot_jump_floor_deg; a longer gap allows more). A rejected track
                # step forces a fresh registration (need_register below)
                rot_jump = None
                prev_o = None if last_ok is None else (last_ok.get('rotation_reference') if np.ndim(ax) == 2 else last_ok.get('axis_reference'))
                if prev_o is not None:
                    rot_jump, ok_rot = rotation_gate(model.symmetry, ax, prev_o, dt)
                    ok_cont = ok_cont and ok_rot
                # Partial evidence (item 1): one eye explains the cup well and the other eye's cup pixels do not
                # contradict the model (the rest is hidden by the hand) -> a weaker measurement, not a loss.
                strong = [k for k in seen if chk['iou'][k] >= CONFIG['min_iou'] and chk['coverage'][k] >= CONFIG['min_coverage']]
                ok_partial = (OCCL['partial'] and not ok_img and bool(strong) and
                              all(chk['coverage'][k] >= CONFIG['partial_other_coverage'] for k in seen if k not in strong))
                # One-eye measurement: the eyes' masks are not the same object (eye check) and the pose explains one
                # eye well while the other eye's mask contradicts it -> that other eye has the wrong identity.
                mono_eye = None
                if MONO_EYE and not ok_img and ((eye_pair is not None and eye_pair.get('consistent') is False) or any(glove_wrong)):
                    good_k = [k for k in (0, 1) if chk['iou'][k] is not None and chk['iou'][k] >= MONO['min_iou']
                              and chk['coverage'][k] >= CONFIG['min_coverage'] and not glove_wrong[k]]
                    if len(good_k) == 1 and (glove_wrong[1 - good_k[0]] or chk['iou'][1 - good_k[0]] is None
                                             or chk['iou'][1 - good_k[0]] < CONFIG['min_iou_each']):
                        mono_eye = good_k[0]
                out.append(dict(kind=kind, pose=p, hyp=hid, score=float(s), center=c, axis=ax, checks=chk, depthResidualM=dres,
                                jumpM=jump, jumpLimitM=lim, rotJumpDeg=rot_jump, okImage=bool(ok_img), okContinuity=bool(ok_cont), okPartial=bool(ok_partial),
                                strongEyes=strong, monoEye=mono_eye))
            timing['checks'] += time.perf_counter() - tc
            return out
        evals = evaluate(candidates) if candidates else []
        reg_all = []

        def exo_assist(evs):
            """S02_EXO_ASSIST: the best EXO-supported, refined pose among the rejected evaluations (or None)."""
            def cont(c_, R_):
                if last_ok is None:
                    return True
                dt_ = max(rec['time_s'] - last_ok['time_s'], 1e-3)
                if np.linalg.norm(c_ - np.asarray(last_ok['center_reference_m'])) > max(CONFIG['max_jump_m_per_s'] * dt_, CONFIG['max_jump_floor_m']):
                    return False
                o_ = R_ @ model.symmetry_axis if model.symmetry_axis is not None else R_
                prev_ = last_ok.get('rotation_reference') if np.ndim(o_) == 2 else last_ok.get('axis_reference')
                return prev_ is None or rotation_gate(model.symmetry, o_, prev_, dt_)[1]
            full = lambda o_: np.asarray(o_, float) if np.ndim(o_) == 2 else model.rotation(o_)
            seeds = [dict(center=np.asarray(e['center'], float), rotation=full(e['axis']), kind=e['kind'], hyp=e['hyp'],
                          score=e['score']) for e in evs]
            seeds += [dict(center=np.asarray(c_, float), rotation=full(o_), kind='register_kept', hyp=-1, score=None)
                      for c_, o_ in reg_all]
            if last_ok is not None:
                # the last accepted pose at constant velocity (from the accepted one before it; at rest without it)
                c1_ = np.asarray(last_ok['center_reference_m'], float)
                R1_ = full(last_ok.get('rotation_reference') or last_ok['axis_reference'])
                cs_, Rs_ = c1_, R1_
                if prev_ok is not None:
                    from scipy.spatial.transform import Rotation as Rot_
                    f_ = min((rec['time_s'] - last_ok['time_s']) / max(last_ok['time_s'] - prev_ok['time_s'], 1e-3), 10.)
                    c0_ = np.asarray(prev_ok['center_reference_m'], float)
                    R0_ = full(prev_ok.get('rotation_reference') or prev_ok['axis_reference'])
                    cs_ = c1_ + f_ * (c1_ - c0_)
                    Rs_ = Rot_.from_rotvec(f_ * Rot_.from_matrix(R1_ @ R0_.T).as_rotvec()).as_matrix() @ R1_
                seeds.append(dict(center=cs_, rotation=Rs_, kind='constant_velocity', hyp=-1, score=None))
            return XA.assist(exo_ctx, model, seeds, i, lambda c_, R_: check_pose(model, c_, R_, camera, M, i), cont)
        if evals and not (evals[0]['okImage'] and evals[0]['okContinuity']):
            need_register = True
        if need_register and enough and overlap < CONFIG['distractor_overlap']:
            tg = time.perf_counter()
            if model.symmetry_axis is None and len(est.rot_grid) > REGISTER_CHUNK:
                register_chunked(est, REGISTER_CHUNK, K=K, rgb=rgb, depth=depth, ob_mask=mask, iteration=CONFIG['register_iterations'])
            else:                               # symmetric models: the unchanged single call
                est.register(K=K, rgb=rgb, depth=depth, ob_mask=mask, iteration=CONFIG['register_iterations'])
            torch.cuda.synchronize()
            timing['register'] += time.perf_counter() - tg
            hyps = []
            seen = []
            for q in est.poses[:30].cpu().numpy():
                q = q @ tf_center
                c, ax = to_world(q, camera)
                reg_all.append((c, ax))
                if any(np.linalg.norm(c - c2) < .01 and (same_orientation(ax, a2) if np.ndim(ax) == 1
                                                          else model.symmetry.rot_distance(ax, a2) < 10.) for c2, a2 in seen):
                    continue
                seen.append((c, ax))
                hyp_id += 1
                hyps.append(('register', q, hyp_id))
                if len(hyps) >= CONFIG['keep_hypotheses']:
                    break
            evals += evaluate(hyps)
        depth_rejected = []
        if DEPTH_CHECK and evals:
            for e in evals:
                r = DC.residual(e['pose'], dc_pts, K, depth, mask, hand_r)
                e['depthCheck'] = r
                if r is not None and r['reject']:
                    e['okContinuity'] = False          # not accepted under any rule (both-eye, partial, mono)
                    depth_rejected.append(e)
        good = [e for e in evals if e['okImage'] and e['okContinuity']]
        partial = mono = False
        if not good:
            good = [e for e in evals if e.get('okPartial') and e['okContinuity']]
            partial = bool(good)
        if not good:
            good = [e for e in evals if e.get('monoEye') is not None and e['okContinuity']]
            mono = bool(good)
        if good:
            best = max(good, key=lambda e: (e['kind'] == 'track', e['score']))
            if best['kind'] == 'register':
                est.pose_last = torch.as_tensor(best['pose'] @ np.linalg.inv(tf_center), dtype=torch.float32, device='cuda')
                hyp_id = best['hyp']
            new_state = 'recovered' if state == 'lost' and last_ok is not None else 'tracked'
            state = new_state
            last_pose = best['pose']
            rec.update(valid=True, identityState=state, hypothesisId=int(best['hyp']), mode=best['kind'],
                       center_reference_m=best['center'].tolist(), axis_reference=axis_of(best['axis']).tolist(),
                       rotation_reference=None if np.ndim(best['axis']) == 1 else np.asarray(best['axis']).tolist(),
                       # 2026-12-01: the raw FoundationPose rotation (world<-object) before the symmetry-group alignment
                       rotation_raw=None if np.ndim(best['axis']) == 1 else raw_rotation(best['pose'], camera).tolist(),
                       fposeScore=best['score'], poseRect=np.asarray(best['pose'], float).tolist(), iou=best['checks']['iou'], coverage=best['checks']['coverage'],
                       visibleModelFraction=best['checks']['visibleModelFraction'], depthResidualM=best['depthResidualM'],
                       jumpM=best['jumpM'], visual_update_accepted=True, conditional_prediction=False,
                       positionQuality=float(min(v for v in best['checks']['iou'] if v is not None)),
                       orientationQuality=float(min(v for v in best['checks']['coverage'] if v is not None)),
                       eyesSeen=[v is not None for v in best['checks']['iou']],
                       axialRotationObservable=model.symmetry_axis is None, measurementKind='partial' if partial else 'both_eyes')
            if partial:
                q = CONFIG['partial_quality']
                rec.update(positionQuality=rec['positionQuality'] * q, orientationQuality=rec['orientationQuality'] * q,
                           partialEyes=best['strongEyes'])
            if mono:
                k = best['monoEye']
                s_ = MONO['sigma_scale']
                # position only: one eye (mostly occluded by the grip) does not constrain the axis
                rec.update(measurementKind='mono', monoEye='LR'[k], measurementSigmaScale=s_,
                           positionQuality=float(best['checks']['iou'][k]) / s_,
                           orientationQuality=MONO['orientation_quality'], orientationUsable=False,
                           eyeIdentity=['ok' if e == k else 'wrong' for e in (0, 1)])
            elif eye_pair is not None or any(glove_wrong):
                rec['eyeIdentity'] = ['wrong' if glove_wrong[k] else ('ok' if (eye_pair or {}).get('consistent') else None) for k in (0, 1)]
            if exo_ctx is not None and exo_ctx.get('polish'):
                # S02_MULTIVIEW_POLISH: bounded refinement on EXO + both head eyes; the FoundationPose pose (poseRect)
                # and the tracker state are unchanged, the published pose is the polished one
                c_, o_ = np.asarray(rec['center_reference_m'], float), best['axis']
                R_ = np.asarray(o_, float) if np.ndim(o_) == 2 else model.rotation(o_)
                pol = XA.polish(exo_ctx, model, c_, R_, i, lambda cc, RR: check_pose(model, cc, RR, camera, M, i))
                if pol is not None and not pol[2]['applied']:
                    rec['multiviewPolish'] = pol[2]                 # tried, no clear gain: pose unchanged
                elif pol is not None:
                    c2, R2, info = pol
                    o2 = R2 @ model.symmetry_axis if model.symmetry_axis is not None else model.symmetry.canonical(
                        R2, None if last_ok is None else last_ok.get('rotation_reference'))
                    if DEPTH_CHECK:
                        Rc_ = np.asarray(camera['R_cam_from_reference'], float)
                        tc_ = np.asarray(camera['t_cam_from_reference_m'], float)
                        pr = np.eye(4)
                        pr[:3, :3], pr[:3, 3] = cloud.R0 @ Rc_ @ R2, cloud.R0 @ (Rc_ @ c2 + tc_)
                        r0_ = best.get('depthCheck') or DC.residual(best['pose'], dc_pts, K, depth, mask, hand_r)
                        r1_ = DC.residual(pr, dc_pts, K, depth, mask, hand_r)
                        info['depthResidualM'] = [None if r is None else round(r['residualM'], 4) for r in (r0_, r1_)]
                    chk2 = check_pose(model, c2, R2, camera, M, i)
                    rec.update(center_reference_m=c2.tolist(), axis_reference=axis_of(o2).tolist(),
                               rotation_reference=None if np.ndim(o2) == 1 else np.asarray(o2).tolist(),
                               iou=chk2['iou'], coverage=chk2['coverage'], visibleModelFraction=chk2['visibleModelFraction'],
                               multiviewPolish=info, unpolished=dict(center_reference_m=c_.tolist(),
                                                                     rotation_reference=np.asarray(R_).tolist()))
            prev_ok, last_ok = last_ok, rec
        elif exo_ctx is not None and (assisted := exo_assist(evals)) is not None:
            # 2026-12-01 (S02_EXO_ASSIST): no hypothesis passed the head checks, the EXO view supports a refined one.
            # FoundationPose is not re-seeded (next exposure registers again); continuity continues from here.
            state, last_pose = 'lost', None
            R1 = assisted['rotation']
            orient = R1 @ model.symmetry_axis if model.symmetry_axis is not None else model.symmetry.canonical(
                R1, None if last_ok is None else last_ok.get('rotation_reference'))
            chk = assisted['checks']
            q = XA.CONFIG['quality_scale']
            ious = [v for v in chk['iou'] if v is not None]
            covs = [v for v in chk['coverage'] if v is not None]
            rec.update(valid=True, identityState='recovered', hypothesisId=int(assisted['base']['hyp']), mode='exo_assist',
                       center_reference_m=np.asarray(assisted['center']).tolist(), axis_reference=axis_of(orient).tolist(),
                       rotation_reference=None if np.ndim(orient) == 1 else np.asarray(orient).tolist(),
                       rotation_raw=None if np.ndim(orient) == 1 else np.asarray(R1).tolist(),
                       fposeScore=assisted['base']['score'], iou=chk['iou'], coverage=chk['coverage'],
                       visibleModelFraction=chk['visibleModelFraction'], visual_update_accepted=True, conditional_prediction=False,
                       positionQuality=float(max(ious or [0.])) * q, orientationQuality=float(min(covs or [0.])) * q,
                       eyesSeen=[v is not None for v in chk['iou']], axialRotationObservable=model.symmetry_axis is None,
                       measurementKind='exo_assist', source='exo_assist',
                       exoAssist=dict(rule=XA.CONFIG['rule'], exoIou=round(assisted['exoIou'], 3),
                                      exoIouBeforeRefine=round(assisted['exoIouBeforeRefine'], 3), baseKind=assisted['base']['kind']))
            prev_ok, last_ok = last_ok, rec
        else:
            state = 'lost'
            last_pose = None
            if any(glove_wrong):
                rec['eyeIdentity'] = ['wrong' if g else None for g in glove_wrong]
            if eye_pair is not None and eye_pair.get('consistent') is False and evals and not any(glove_wrong):
                # per eye: an eye the best rejected pose explains well keeps its identity, the other is marked wrong
                ious = np.array([[v if v is not None else 0. for v in e['checks']['iou']] for e in evals]).max(0)
                if (ious >= MONO['min_iou']).sum() == 1:
                    rec['eyeIdentity'] = ['ok' if v >= MONO['min_iou'] else 'wrong' for v in ious]
            if depth_rejected and len(depth_rejected) == len(evals):
                rec['depthRejected'] = {k: round(v, 4) if isinstance(v, float) else v
                                        for k, v in (depth_rejected[0]['depthCheck'] or {}).items()}
            rec.update(reason='no hypothesis passed both-eye image and continuity checks' if evals else
                       ('cup mask overlaps a competing object' if overlap >= CONFIG['distractor_overlap'] else 'cup mask too small'),
                       rejected=[dict(kind=e['kind'], score=e['score'], iou=e['checks']['iou'], coverage=e['checks']['coverage'],
                                      jumpM=e['jumpM'], okImage=e['okImage'], okContinuity=e['okContinuity']) for e in evals[:6]])
        if not rec.get('valid') and reg_all:
            reg_store[i] = reg_all
        rows.append(rec)
        if (i - lo) % 20 == 0:
            print(json.dumps(dict(i=i, state=state, valid=rec['valid'], t=round(time.perf_counter() - started, 1))), flush=True)
    support = fit_table(np.concatenate(table_pts) if table_pts else np.empty((0, 3)), rows)
    # Local support at each rest phase: the plane right under the object (a disc, coaster, book... or the table).
    support['local'] = {}
    for phase, pts in local_pts.items():
        loc = fit_table(np.concatenate(pts) if pts else np.empty((0, 3)), rows)
        if loc.get('status') == 'complete' and support.get('status') == 'complete':
            nrm = np.asarray(support['normalReference'])
            if np.asarray(loc['normalReference']) @ nrm < 0:
                loc.update(normalReference=(-np.asarray(loc['normalReference'])).tolist(), offsetM=-loc['offsetM'])
            # height of the local plane above the table at the plane's own points
            above = float(np.median(np.concatenate(pts) @ nrm + support['offsetM']))
            loc['heightAboveTableM'] = above
            loc['restsOn'] = 'local' if above > CONFIG['local_support_min_m'] else 'table'
        support['local'][phase] = loc
    if reg_store:
        # rejected exposures: all kept register hypotheses (world centre + rotation), for offline analysis
        ks_ = sorted(reg_store)
        np.savez_compressed(a.output / 'register-hypotheses.npz', exposure=np.repeat(ks_, [len(reg_store[k]) for k in ks_]),
                            center=np.array([c for k in ks_ for c, _ in reg_store[k]], float),
                            rotation=np.array([np.asarray(o, float) if np.ndim(o) == 2 else model.rotation(o)
                                               for k in ks_ for _, o in reg_store[k]], float))
    report = dict(schema='ego-02-s4-track-exposures-v1', support=support, objectModel=model.provenance, clip=a.clip, window=[lo, hi], config=CONFIG, frames=rows,
                  devSwitches=dict(eyeCheck=EYE_CHECK, monoEye=MONO_EYE, mono=MONO, gloveCheck=GLOVE_CHECK, glove=GLOVE,
                                   exoAssist=dict(XA.CONFIG, assist=exo_ctx.get('assist'), polish=exo_ctx.get('polish')) if exo_ctx is not None else None)
                  if (EYE_CHECK or MONO_EYE or GLOVE_CHECK or exo_ctx is not None) else None,
                  segmentation=str(a.segmentation), mesh=dict(path=str(mesh_path), sha256=desc['mesh_sha256']),
                  tfToCenteredMesh=tf_center.tolist(), K=K.tolist(), poseFrame='rectified cam0 (StereoCloud.R0), original mesh frame',
                  depth=(dict(model='FoundationStereo', variant=stereo.variant, checkpoint=str(stereo.checkpoint),
                              scale=CONFIG['depth_scale'], iters=CONFIG['depth_iters']) if stereo is not None else
                         dict(cached.meta, source='02 layer-1 depth cache', path=str(depth_cache_path))),
                  timing=dict(timing, load=load_s, total=time.perf_counter() - started),
                  counts=dict(valid=sum(r['valid'] for r in rows), lost=sum(r['identityState'] == 'lost' for r in rows),
                              recovered=sum(r['identityState'] == 'recovered' for r in rows)))
    (a.output / 'track.json').write_text(json.dumps(report), encoding='utf8')
    print(json.dumps(dict(report['counts'], timing={k: round(v, 1) for k, v in report['timing'].items()})), flush=True)


if __name__ == '__main__':
    main()
