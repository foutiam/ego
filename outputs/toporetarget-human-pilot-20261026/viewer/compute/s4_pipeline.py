"""02 object_contact_s4_track: orchestration (service env) of the mature-model chain on one registered segment.

  prompts (workflow_02_seg) -> s4_segment.py (perception-gpu: Grounding DINO keyframes + SAM 2.1 video, cup /
  hands / competing objects) -> s4_track.py (fpose-gpu: FoundationStereo depth + FoundationPose multi-hypothesis
  register / track / own score, both-eye checks, identity state) -> s4_graph.py (gtsam env: factor graph with
  measurement, smoothness, rest and wrist-rigid hold factors, marginal covariances) -> re-verification of the
  smoothed poses on the original stereo masks -> ego-02-exposures-v2 rows + pointer.

Hand data: 01 wrists only (handSamples.wrists); no 03 results (02 and 03 stay parallel).
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

VIEWER = Path(__file__).resolve().parents[1]
ROOT = VIEWER.parents[2]
PAGE = VIEWER.parent
for p in (str(ROOT / 'scripts'), str(ROOT / 'code'), str(VIEWER / 'compute')):
    if p not in sys.path:
        sys.path.insert(0, p)

METHOD = 'object_contact_s4_track'
POINTER = 'manifest-s4-track-30hz.json'
# Published variants: S4 (vision-decided holds) and S4 + touch (01 raw glove contact decides holds / regrasps).
VARIANTS = {'object_contact_s4_track': dict(pointer='manifest-s4-track-30hz.json', touch=False),
            'object_contact_s4_touch': dict(pointer='manifest-s4-touch-30hz.json', touch=True)}
# 2026-12-02: interpreters by env name (configs/envs.json; 'active' can pin an old one per name)
PY = dict(perception=_data_root.env_python('perception-gpu'), fpose=_data_root.env_python('fpose-gpu'),
          gtsam=_data_root.env_python('gtsam'))
REVERIFY = dict(min_iou_drop=.10)


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


# Measured peak GPU memory per S4 stage on the RTX 4080 Laptop (normal-2/4/7), with margin.
# Measured peaks 2026-11-29 (normal-8/9/10, torch reserved): detect 4.34, segment 4.65, depth 4.5 GB; + CUDA context.
# segment 7.0 -> 6.0 (2026-11-29): with the physical check, the desktop's ~4.9 GB leaves 6.6 GB for leases on
# this 12 GB card, so a 7 GB lease could wait indefinitely; measured SAM 2 peak 4.65 GB reserved + context fits 6.
# segment 6.0 -> 3.0 (2026-11-29): with the SAM 2 frame cache (frames on the CPU) the measured peak is 1.8 GB allocated.
GPU_STAGE_GB_FALLBACK = dict(detect=5.5, segment=3.0, track=5.0, depth=5.5)
GPU_STAGE_METHODS = ('object_perception_base', 'object_pose_measure_02')     # registry rows that declare these stages


def registry_stage_gb():
    """GPU lease per stage from the method registry (workflow-methods/tracking.json gpuStages of the 02 base and
    S4 + touch): the registry is the single source. Falls back to GPU_STAGE_GB_FALLBACK with a warning."""
    try:
        import workflow_method_registry as reg
        methods = reg.nodes()['tracking']['methods']
        out = {}
        for m in GPU_STAGE_METHODS:
            out.update({k: float(v) for k, v in (methods[m].get('gpuStages') or {}).items()})
        missing = set(GPU_STAGE_GB_FALLBACK) - set(out)
        if missing:
            raise KeyError(f'registry gpuStages lack {sorted(missing)}')
        return out
    except Exception as e:                                          # noqa: BLE001 (reported, fallback kept)
        print(f'[s4_pipeline] warning: GPU stage leases from the registry unavailable ({type(e).__name__}: {e}); '
              f'using the built-in values', file=sys.stderr, flush=True)
        return dict(GPU_STAGE_GB_FALLBACK)


GPU_STAGE_GB = registry_stage_gb()


def run_options():
    """The run's switches (provenance only: recorded in the pointers for tracing, never part of freshness)."""
    env = os.environ.get
    return dict(samModel=env('S4_SAM', 'base_plus'), samImageSize=int(env('S4_SAM_IMAGE_SIZE', '1024')),
                samFrameCache=env('S4_SAM_FRAME_CACHE', '1') == '1',
                mergeDetectSegment=env('S4_MERGE_DETECT_SEGMENT', '1') == '1',
                guardWindow=env('S02_GUARD_WINDOW') == '1', depthIncremental=env('S02_DEPTH_INCREMENTAL') == '1',
                redetect=env('S4_REDETECT', '1') == '1', resegTargetOnly=env('S4_RESEG_TARGET_ONLY') == '1',
                parallelEyes=env('S4_PARALLEL_EYES') == '1', graphOpts=sorted(GRAPH_OPTS) if 'GRAPH_OPTS' in globals() else None,
                holdExtend=env('S4_HOLD_EXTEND', '0') == '1', contactLevel=env('S4_CONTACT_LEVEL', 'site'), contactSource=env('S02_CONTACT_SOURCE', 'hand03_touch_fast'),
                gpuStageGb=dict(GPU_STAGE_GB), gpuPhysicalCheck=env('EGO_GPU_PHYSICAL_CHECK', '1') == '1',
                # rule set 2026-11-29-5 (owner choice: the 5 rules that act, validated on normal-1..10 and 009 auto-03):
                # rest anchors + static look-alike exclusion, wrist hand prompts (no detector-box union), depth check,
                # support v2, 01 unusable frames skipped; eye / glove checks and one-eye measurements kept but off
                ruleSet='rules20261129-5',
                holdReprompt=dict(windowFrames=env('S02_HOLD_WINDOW', '60') or None, skipIou=env('S02_HOLD_SKIP_IOU', '0.7') or None),
                rules20261129=dict(anchorRest=env('S4_ANCHOR_REST', '1') == '1', handPrompts=env('S4_HAND_KEYPOINTS', '1') == '1',
                                   handUnion=env('S4_HAND_UNION') == '1',
                                   eyeCheck=env('S4_EYE_CHECK') == '1', monoEye=env('S4_MONO_EYE') == '1',
                                   gloveCheck=env('S4_GLOVE_CHECK') == '1', depthCheck=env('S4_DEPTH_CHECK', '1') == '1',
                                   supportV2=env('S02_SUPPORT_V2', '1') == '1'),
                targetRule=CONTACT_TARGET['rule'] if env('S02_TARGET_BY_CONTACT', '1') == '1' else 'rest_anchors_stereo_approach',
                **({'unusableFrames': '01 imageQuality, grey detector fallback'} if env('S02_GRAY_SKIP', '1') == '1' else {}))
GPU_TOTAL_GB = 12.


# RAM (GB) of the heavy stage processes (resident peak measured on a 464-exposure segment x 1.3), leased from the shared
# pool (compute/ram_budget.py) unless the caller holds the RAM for the whole job (EGO_RAM_HELD=1).
RAM_STAGE_GB = dict(segment=7.0, depth=7.5, track=6.0)


def ram_stage_lease(stage, owner):
    from contextlib import nullcontext
    gb = RAM_STAGE_GB.get(stage)
    if not gb or os.environ.get('EGO_RAM_HELD') == '1':
        return nullcontext()
    from ram_budget import ram_lease
    return ram_lease(gb, owner=owner)


def _merged_detect_segment(prompts, seg_dir, work, select):
    """S4_MERGE_DETECT_SEGMENT (default on since 2026-11-29, user-approved; =0: two processes): detection and the first SAM 2 pass in one perception process
    (s4_segment --stage plan-await-sam), the target selection (`select`, this process) in between. One lease of the
    larger stage. Returns (detect seconds incl. SAM load, segment seconds)."""
    import subprocess
    from gpu_budget import gpu_lease
    cmd = [str(c) for c in (PY['perception'], '-u', VIEWER / 'compute' / 's4_segment.py', '--prompts', prompts,
                            '--output', seg_dir, '--stage', 'plan-await-sam')]
    env = _env(cmd)
    gb = max(GPU_STAGE_GB['detect'], GPU_STAGE_GB['segment'])
    env['S1_GPU_FRACTION'] = env['S4_GPU_FRACTION'] = f'{min(.95, gb / GPU_TOTAL_GB):.3f}'
    t0 = time.perf_counter()
    with gpu_lease(gb, owner='s4:' + Path(work).name, stage='detect+segment'), \
            ram_stage_lease('segment', '02:' + Path(work).name + ' detect+segment'), \
            open(Path(work) / 'plan-segment.log', 'w', encoding='utf8') as log:
        p = subprocess.Popen(cmd, cwd=str(ROOT), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             env=env, text=True, encoding='utf8', errors='replace')
        t1 = None
        for line in p.stdout:
            log.write(line)
            if line.strip() == 'AWAIT_SELECTION':
                t1 = time.perf_counter()
                try:
                    select()
                    p.stdin.write('go\n')
                except BaseException:
                    p.stdin.write('stop\n')
                    p.stdin.flush()
                    p.wait()
                    raise
                p.stdin.flush()
        p.wait()
    if p.returncode or t1 is None:
        tail = (Path(work) / 'plan-segment.log').read_text(encoding='utf8', errors='replace')[-800:]
        raise ValueError(f's4_segment.py plan-await-sam failed (rc {p.returncode}): {tail}')
    return t1 - t0, time.perf_counter() - t1


def _env(cmd):
    env = dict(os.environ)
    env.setdefault('S1_GPU_FRACTION', '0.8')
    exe = Path(cmd[0])
    if (exe.parent / 'Library' / 'bin').is_dir():
        env['PATH'] = os.pathsep.join(str(exe.parent / d) for d in ('', 'Library/bin', 'Library/usr/bin', 'Scripts')) + os.pathsep + env.get('PATH', '')
    return env


def _run(cmd, log):
    t = time.perf_counter()
    env = dict(os.environ)
    env.setdefault('S1_GPU_FRACTION', '0.8')
    exe = Path(cmd[0])
    if (exe.parent / 'Library' / 'bin').is_dir():
        # conda env used without activation: its DLL folders must be on PATH (numpy BLAS, gtsam deps).
        env['PATH'] = os.pathsep.join(str(exe.parent / d) for d in ('', 'Library/bin', 'Library/usr/bin', 'Scripts')) + os.pathsep + env.get('PATH', '')
    # GPU stage admission (cross-process budget shared with batch jobs, compute/gpu_budget.py).
    from gpu_budget import gpu_lease
    script = Path(str(cmd[2])).name
    args = [str(c) for c in cmd]
    stage = ('detect' if script == 's4_segment.py' and 'plan' in args else 'segment' if script == 's4_segment.py'
             else 'track' if script == 's4_track.py' else 'depth' if script == 's02_depth_cache.py' else None)
    gb = GPU_STAGE_GB.get(stage)
    from contextlib import nullcontext
    lease = gpu_lease(gb, owner='s4:' + Path(log).parent.name, stage=stage) if stage else nullcontext()
    if gb:
        # The process may not grow past its lease: an over-allocation fails cleanly (OOM, job retried) instead of
        # spilling into shared system memory, which on Windows stalls every GPU job.
        env['S1_GPU_FRACTION'] = env['S4_GPU_FRACTION'] = f'{min(.95, gb / GPU_TOTAL_GB):.3f}'
    ram = ram_stage_lease('segment' if stage in ('detect', 'segment') else stage, '02:' + Path(log).parent.name + f' {stage}')
    with lease, ram, open(log, 'w', encoding='utf8') as f:
        r = subprocess.run(args, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT, env=env)
    if r.returncode:
        tail = Path(log).read_text(encoding='utf8', errors='replace')[-800:]
        raise ValueError(f'{Path(str(cmd[2])).name} failed (rc {r.returncode}): {tail}')
    return time.perf_counter() - t


def add_wrist_pixels(prompts_path, view, model):
    """01 wrist position projected into both fisheye eyes (target anchoring: the cup the hand manipulates)."""
    from ego_capture.hand_openxr_tracking import project_points
    data = json.loads(Path(prompts_path).read_text(encoding='utf8'))
    for f, fr in zip(view['frames'], data['frames']):
        wr, cam = f.get('wrist'), f['camera']
        if wr is None or not cam.get('valid'):
            continue
        p = np.asarray(cam['R_cam_from_reference'], float) @ np.asarray(wr[1], float) + np.asarray(cam['t_cam_from_reference_m'], float)
        for k in (0, 1):
            q = p if k == 0 else model.r10 @ p + model.t10
            if q[2] > .05:
                px = [float(v) for v in project_points(q.reshape(1, 3), model.cams[k])[0]]
                fr['eyes'][k]['wrist_px'] = px
                f['wrist2d%d' % k] = px
    Path(prompts_path).write_text(json.dumps(data), encoding='utf8')


SELECT = dict(box_fill=.85, stereo_jump_widths=1.0, stereo_prompt_spacing=6, max_candidates=3, max_size_error=.6, min_moved_m=.05, max_wrist_m=.2, max_ray_gap_m=.03, min_depth_m=.2, max_depth_m=1.6, size_weight=1., wrist_weight=.15, score_weight=.5,
              anchor_min_score=.35, reprompt_min_wrist_gap=2.5, distractor_reach=3.)


def _rays_gap(model, b0, b1):
    """Closest approach of the two eyes' rays through the box centres (cam0 frame): (midpoint, gap)."""
    from ego_capture.hand_openxr_tracking import undistort_to_normalized
    rays = []
    for k, b in enumerate((b0, b1)):
        c = np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]], float)
        n = np.asarray(undistort_to_normalized(c, model.cams[k]), float).reshape(-1)[:2]
        rays.append(np.array([n[0], n[1], 1.]) / np.linalg.norm([n[0], n[1], 1.]))
    o1 = -model.r10.T @ model.t10
    d0, d1 = rays[0], model.r10.T @ rays[1]
    w0 = -o1
    a, b, c = d0 @ d0, d0 @ d1, d1 @ d1
    d, e = d0 @ w0, d1 @ w0
    den = a * c - b * b
    if abs(den) < 1e-9:
        return None, np.inf
    sp, uq = (b * e - c * d) / den, (a * e - b * d) / den
    p0, p1 = sp * d0, o1 + uq * d1
    return .5 * (p0 + p1), float(np.linalg.norm(p0 - p1))


def sphere_px(model, cw, R, t):
    """Pixel diameter of the 07 mesh's bounding sphere at world point cw in eye 0."""
    p = R @ np.asarray(cw) + t
    side = np.cross(p, [0, 1., 0])
    side /= np.linalg.norm(side)
    q = np.stack([p - side * model.diameter / 2, p + side * model.diameter / 2])
    uv = model.projection.project_points(q, model.cams[0])
    return float(np.linalg.norm(uv[1] - uv[0]))


# S4_ANCHOR_REST=1 (dev, default off, 2026-11-29): the target is prompted only where it rests away from the hand --
# the start and the end rest keyframes (01 wrist far, a stereo-consistent box pair: eye 1 from its own detection
# matched by ray triangulation, no fixed pixel offset). Among rest candidates the manipulated object is the one the
# wrist comes closest to over the clip (a look-alike that is never handled is excluded by position, not appearance).
# Hold keyframes get re-prompts only after a first SAM 2 pass (hold_reprompts).
REST = dict(rest_wrist_m=.12, approach_max_m=.15, hold_iou=.3, hold_step_m=.05, hold_wrist_m=.2, static_m=.04)
# S4_HAND_KEYPOINTS=1 (dev, default off): hand prompt box = a fixed hand-sized box in the 01 wrist frame (declared
# input handSamples.wrists; fingers point along the wrist frame's +z, measured on 03 joints of 009: z 0.007..0.16 m)
# projected into each eye, +20 %; the detector's hand box is kept only where no wrist pose exists and only up to 12 %
# of the image. 02 does not read 03 hand joints (no 03 -> 02 base dependency).
# hand extent in the 01 wrist frame from 03 joints of 009 (p5..p95 x -0.05..0.023, y -0.038..0.055, z 0.007..0.16 m),
# rounded outward; a 0.22 m cube projects to 15-32 % of the image at the recorded working distance (too wide)
# union=True: the prompt box is the union of the wrist box and the detector's hand box when that one is at most
# max_box_fraction of the image (it covers the fingers the fixed wrist box may miss; a body-sized box is ignored)
HAND_KP = dict(margin=.2, max_box_fraction=.12, box_local_m=((-.06, .04), (-.05, .07), (-.02, .18)),
               union=os.environ.get('S4_HAND_UNION') == '1')     # wrist box only by default (rule set 2026-11-29-5)


def hold_mask(view):
    """Exposures in a grasp from the 03 contact the 02 base already reads (hand03_touch_fast), else None."""
    try:
        from s02_base import touch_from_03
        t, _ = touch_from_03(view)
        if t is not None:
            return np.asarray(t['grasp'], bool) & np.asarray(t['known'], bool)
    except (ValueError, OSError, KeyError):
        pass
    return None


def wrist_hand_box(view, model, k, eye, shape):
    """Projected hand-sized box around the 01 wrist pose of exposure k in one eye ([x0,y0,x1,y1] +margin) or None."""
    from ego_capture.hand_openxr_tracking import project_points
    wr, cam = view['frames'][k].get('wrist'), view['frames'][k]['camera']
    if wr is None or not cam.get('valid'):
        return None
    R, t = np.asarray(wr[0], float), np.asarray(wr[1], float)
    (x0, x1), (y0, y1), (z0, z1) = HAND_KP['box_local_m']
    C = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])
    P = C @ R.T + t
    q = P @ np.asarray(cam['R_cam_from_reference'], float).T + np.asarray(cam['t_cam_from_reference_m'], float)
    if eye == 1:
        q = q @ model.r10.T + model.t10
    q = q[q[:, 2] > .05]
    if len(q) < 4:
        return None
    uv = project_points(q, model.cams[eye])
    uv = uv[np.isfinite(uv).all(1)]
    if len(uv) < 4:
        return None
    H, W = shape
    a, b_ = uv.min(0), uv.max(0)
    m = HAND_KP['margin'] * (b_ - a)
    return [float(max(0, a[0] - m[0])), float(max(0, a[1] - m[1])), float(min(W - 1, b_[0] + m[0])), float(min(H - 1, b_[1] + m[1]))]


def hand_keypoint_prompts(plan, view, model):
    """S4_HAND_KEYPOINTS: replace the hand prompt boxes (obj >= 100) by the projected 01 wrist hand box."""
    info = dict(source='01 wrist pose + fixed hand box', replaced=0, keptDetector=0, dropped=0)
    for e, ep in enumerate(plan['eyes']):
        H, W = ep['shape']
        out = []
        for x in ep['prompts']:
            if x[1] < 100:
                out.append(x)
                continue
            box = wrist_hand_box(view, model, int(x[0]), e, (H, W))
            det_ok = (x[2][2] - x[2][0]) * (x[2][3] - x[2][1]) <= HAND_KP['max_box_fraction'] * W * H
            if box is not None and HAND_KP['union'] and det_ok:
                box = [min(box[0], x[2][0]), min(box[1], x[2][1]), max(box[2], x[2][2]), max(box[3], x[2][3])]
                info['union'] = info.get('union', 0) + 1
            if box is not None:
                out.append([int(x[0]), x[1], box, [], []])
                info['replaced'] += 1
            elif (x[2][2] - x[2][0]) * (x[2][3] - x[2][1]) <= HAND_KP['max_box_fraction'] * W * H:
                out.append(x)
                info['keptDetector'] += 1
            else:
                info['dropped'] += 1
        ep['prompts'] = out
    return info


def _wrist_world(view, k):
    wr = view['frames'][k].get('wrist')
    return None if wr is None else np.asarray(wr[1], float)


def _cam_to_world(view, k, p):
    cam = view['frames'][k]['camera']
    R, t = np.asarray(cam['R_cam_from_reference'], float), np.asarray(cam['t_cam_from_reference_m'], float)
    return R.T @ (np.asarray(p, float) - t)


def _stereo_pairs(plan, view, model, k, min_score=.3):
    from s1_sam2gd_segment import box_iou
    e0, e1 = plan['eyes']

    def targets(e):
        out = []
        for d in sorted((d for d in e['detections'].get(str(k), []) if d['query'] == 'target' and d['score'] >= min_score),
                        key=lambda d: -d['score']):
            if all(box_iou(d['box'], x['box']) < .3 for x in out):
                out.append(d)
        return out
    cam = view['frames'][k]['camera']
    if not cam.get('valid'):
        return []
    out = []
    for d0 in targets(e0):
        for d1 in targets(e1):
            mid, gap = _rays_gap(model, d0['box'], d1['box'])
            if mid is None or gap > SELECT['max_ray_gap_m'] or not SELECT['min_depth_m'] < mid[2] < SELECT['max_depth_m']:
                continue
            pw = _cam_to_world(view, k, mid)
            w = _wrist_world(view, k)
            out.append(dict(key=k, b0=d0['box'], b1=d1['box'], score=min(d0['score'], d1['score']), world=pw, gap=gap,
                            wristM=None if w is None else float(np.linalg.norm(pw - w))))
    return out


# Contact target (2026-11-30, user-approved default; S02_TARGET_BY_CONTACT=0 turns it off): WHICH object is the target comes from
# the 03 grasp (the stereo-consistent target candidate nearest the 01 wrist at grasp onset, within reach_m and ahead
# of the runner-up by min_margin_m); WHICH keyframe anchors SAM 2 is then chosen by quality among the keyframes that
# show that same object at its pre-contact place (within same_place_m): detection score, stereo ray gap, outside the
# hold; the earliest only breaks ties. SAM 2 propagates forward AND backward from the earliest prompt
# (s4_segment.py:286-287), so the anchor need not be the first frame. 02 reads no 03 hand joints: the contact place is
# the 01 wrist (the grasped object's centre lies ~0.15-0.2 m from it, 009: 0.176 / 0.196 m; reach_m 0.25 as the v3
# held-out-of-reach rule, not a fingertip radius).
# No 03 grasp / no wrist / no candidate / ambiguous -> the rest-anchor rule (fallback reason recorded).
CONTACT_TARGET = dict(rule='contact_target_v1', reach_m=.25, min_margin_m=.03, same_place_m=.03, wrist_search=5,
                      w_score=1., w_gap=10., w_hold=.2)


def _wrist_near(view, k, search):
    n = len(view['frames'])
    for d in range(search + 1):
        for j in (k - d, k + d):
            if 0 <= j < n and _wrist_world(view, j) is not None:
                return j, _wrist_world(view, j)
    return None, None


def _runs(mask):
    out, s = [], None
    for i, v in enumerate(mask):
        if v and s is None:
            s = i
        if not v and s is not None:
            out.append((s, i - 1)); s = None
    if s is not None:
        out.append((s, len(mask) - 1))
    return out


def _contact_object(plan, view, model, keys, k_touch, side):
    """The target candidate nearest the wrist at exposure k_touch, from the keyframe just before (side 'start') or
    just after (side 'end') it, while the object still rests there. Returns (info, None) or (None, reason)."""
    cfg = CONTACT_TARGET
    kw, w = _wrist_near(view, k_touch, cfg['wrist_search'])
    if w is None:
        return None, f'no 01 wrist pose within {cfg["wrist_search"]} exposures of {side} contact {k_touch}'
    near = [k for k in keys if k <= k_touch] if side == 'start' else [k for k in keys if k >= k_touch]
    if not near:
        return None, f'no keyframe {"before" if side == "start" else "after"} {side} contact {k_touch}'
    kk = near[-1] if side == 'start' else near[0]
    pairs = _stereo_pairs(plan, view, model, kk)
    if not pairs:
        return None, f'no stereo-consistent target candidate on keyframe {kk}'
    d = sorted((float(np.linalg.norm(q['world'] - w)), i) for i, q in enumerate(pairs))
    # runner-up: the nearest candidate at another place (duplicate detections of one object are not a competitor)
    others = [x for x in d[1:] if np.linalg.norm(pairs[x[1]]['world'] - pairs[d[0][1]]['world']) > cfg['same_place_m']]
    margin = others[0][0] - d[0][0] if others else None
    info = dict(contactExposure=int(k_touch), wristExposure=int(kw), keyframe=int(kk), distanceM=round(d[0][0], 4),
                runnerUpDistanceM=None if not others else round(others[0][0], 4),
                marginM=None if margin is None else round(margin, 4), world=pairs[d[0][1]]['world'],
                candidates=[dict(world=np.round(q['world'], 3).tolist(), distanceM=round(float(np.linalg.norm(q['world'] - w)), 4),
                                 score=round(q['score'], 3)) for q in pairs])
    if d[0][0] > cfg['reach_m']:
        return None, f'nearest candidate {d[0][0]:.3f} m from the wrist at {side} contact (reach {cfg["reach_m"]} m)'
    if margin is not None and margin < cfg['min_margin_m']:
        return None, f'ambiguous: runner-up only {margin * 100:.1f} cm farther at {side} contact'
    return info, None


def _best_anchor(plan, view, model, keys, place, hold, cand_keys):
    """Best-quality keyframe among cand_keys showing an object within same_place_m of place (both eyes)."""
    cfg = CONTACT_TARGET
    best = []
    for k in cand_keys:
        for q in _stereo_pairs(plan, view, model, k):
            dist = float(np.linalg.norm(q['world'] - place))
            if dist > cfg['same_place_m']:
                continue
            in_hold = bool(hold is not None and hold[k])
            quality = cfg['w_score'] * q['score'] - cfg['w_gap'] * q['gap'] - cfg['w_hold'] * in_hold
            best.append(dict(q, placeM=dist, inHold=in_hold, quality=quality))
    if not best:
        return None, []
    top = max(b['quality'] for b in best)
    chosen = min((b for b in best if b['quality'] >= top - 1e-9), key=lambda b: b['key'])   # earliest only on ties
    return chosen, best


def select_target_contact(plan, view, model):
    """S02_TARGET_BY_CONTACT=1: (selection dict, None) with the plan's prompts set, or (None, fallback reason)."""
    hold = hold_mask(view)
    if hold is None or not hold.any():
        return None, 'no 03 grasp in this segment'
    keys = plan['eyes'][0]['keyframes']
    runs = _runs(hold)
    on, off = runs[0][0], runs[-1][1]
    start, why = _contact_object(plan, view, model, keys, on, 'start')
    if start is None:
        return None, why
    s_anchor, s_all = _best_anchor(plan, view, model, keys, start['world'], hold, keys)
    if s_anchor is None:
        return None, 'the contacted object is not detected in both eyes on any keyframe'
    chosen, end, e_all, end_why = [s_anchor], None, [], None
    if off < len(hold) - 1:
        end, end_why = _contact_object(plan, view, model, keys, off, 'end')
        if end is not None:
            e_anchor, e_all = _best_anchor(plan, view, model, keys, end['world'], hold, [k for k in keys if k > off])
            if e_anchor is not None and e_anchor['key'] != s_anchor['key']:
                chosen.append(e_anchor)
            elif e_anchor is None:
                end_why = 'released object not detected in both eyes after release'

    def pt(b):
        return [[(b[0] + b[2]) / 2, b[1] + .4 * (b[3] - b[1])]]
    for e, key in zip(plan['eyes'], ('b0', 'b1')):
        e['prompts'] = [[int(q['key']), 1, q[key], pt(q[key]), [1]] for q in chosen] + [x for x in e['prompts'] if x[1] >= 100]
        e['anchor'] = dict(key=int(chosen[0]['key']), box=chosen[0][key], points=[], labels=[])
        e['distractors'] = []
        e['candidateIds'] = [1]
    row = lambda q: dict(key=int(q['key']), eye0=q['b0'], eye1=q['b1'], score=round(q['score'], 3), rayGapM=round(q['gap'], 4),
                         placeM=round(q['placeM'], 4), inHold=q['inHold'], quality=round(q['quality'], 4))
    clean = lambda c: None if c is None else {k: (np.round(v, 3).tolist() if k == 'world' else v) for k, v in c.items()}
    return dict(used=True, rule=CONTACT_TARGET['rule'], config={k: v for k, v in CONTACT_TARGET.items() if k != 'rule'},
                keyframes=[int(q['key']) for q in chosen], graspRuns=[[int(a), int(b)] for a, b in runs],
                contact=dict(start=clean(start), end=clean(end), endFallback=end_why),
                anchors=dict(start=[row(q) for q in s_all], end=[row(q) for q in e_all]),
                candidates=[row(q) for q in chosen], holdSource='03 contact'), None


def select_target_rest(plan, view, model):
    keys = plan['eyes'][0]['keyframes']
    wrists = np.array([w for w in (_wrist_world(view, i) for i in range(len(view['frames']))) if w is not None])
    if not len(wrists):
        return None
    rest = []
    for k in keys:
        for q in _stereo_pairs(plan, view, model, k):
            if q['wristM'] is None or q['wristM'] >= REST['rest_wrist_m']:      # no wrist pose: hand not tracked there
                q['approachM'] = float(np.min(np.linalg.norm(wrists - q['world'], axis=1)))
                rest.append(q)
    rest = [q for q in rest if q['approachM'] <= REST['approach_max_m']]
    # static look-alikes: a rest candidate whose place is still occupied on a hold keyframe was never picked up
    hold = hold_mask(view)
    if hold is not None:
        hold_keys = [k for k in keys if hold[k]]
    else:
        hold_keys = [k for k in keys if any(q['wristM'] is not None and q['wristM'] < REST['rest_wrist_m']
                                            for q in _stereo_pairs(plan, view, model, k))]
    # a place still occupied on a hold keyframe while the hand is elsewhere (> approach_max_m from that place): the
    # object there was not picked up (at grasp onset the hand is at the object, which is still at its rest place)
    held_places = []
    for k in hold_keys:
        wk = _wrist_world(view, k)
        for q in _stereo_pairs(plan, view, model, k):
            if wk is not None and np.linalg.norm(q['world'] - wk) > REST['approach_max_m']:
                held_places.append(q['world'])
    static = [q for q in rest if any(np.linalg.norm(q['world'] - w) <= REST['static_m'] for w in held_places)]
    rest = [q for q in rest if not any(q is r for r in static)]
    if not rest:
        return None
    mid_k = keys[len(keys) // 2]
    start = [q for q in rest if q['key'] <= mid_k]
    end = [q for q in rest if q['key'] > mid_k]
    chosen = []
    if start:
        chosen.append(min(start, key=lambda q: (q['key'], q['approachM'])))
    if end:
        chosen.append(min(end, key=lambda q: (-q['key'], q['approachM'])))

    def pt(b):
        return [[(b[0] + b[2]) / 2, b[1] + .4 * (b[3] - b[1])]]
    for e, key in zip(plan['eyes'], ('b0', 'b1')):
        e['prompts'] = [[int(q['key']), 1, q[key], pt(q[key]), [1]] for q in chosen] + [x for x in e['prompts'] if x[1] >= 100]
        e['anchor'] = dict(key=int(chosen[0]['key']), box=chosen[0][key], points=[], labels=[])
        e['distractors'] = []
        e['candidateIds'] = [1]
    return dict(used=True, rule='rest_anchors_stereo_approach', keyframes=[int(q['key']) for q in chosen],
                holdKeyframes=[int(k) for k in hold_keys], holdSource='03 contact' if hold is not None else 'wrist proximity',
                staticExcluded=[dict(key=int(q['key']), world=np.round(q['world'], 3).tolist()) for q in static],
                candidates=[dict(key=int(q['key']), eye0=q['b0'], eye1=q['b1'], score=q['score'], rayGapM=round(q['gap'], 4),
                                 wristM=None if q['wristM'] is None else round(q['wristM'], 3), approachM=round(q['approachM'], 3)) for q in chosen])


def hold_reprompts(seg_dir, view, model):
    """After the first SAM 2 pass: hold keyframes (between the rest prompts) where a stereo-consistent detection pair
    agrees with the propagated target (box IoU >= hold_iou in both eyes), lies within hold_step_m of the last trusted
    object position (stereo-consistent propagated masks, earlier exposure) and within hold_wrist_m of the wrist ->
    extra target prompts. Returns the revised plan (with 'holdReprompts') or None."""
    from s4_track import unpack
    from s1_sam2gd_segment import box_iou
    pl = json.loads((seg_dir / 'plan.json').read_text(encoding='utf8'))
    sel = pl.get('targetSelection') or {}
    if sel.get('rule') != 'rest_anchors_stereo_approach':
        return None
    rk = sel['keyframes']
    lo, hi = min(rk), (max(rk) if len(rk) > 1 else len(view['frames']) - 1)
    cups = [unpack(seg_dir / f'masks-eye{e}.npz', 'cup') for e in (0, 1)]

    def mbox(m):
        ys, xs = np.nonzero(m)
        return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())] if len(xs) >= 50 else None
    trusted = {}
    for i in range(len(view['frames'])):
        b0, b1 = mbox(cups[0][i]), mbox(cups[1][i])
        if b0 and b1 and view['frames'][i]['camera'].get('valid'):
            mid, gap = _rays_gap(model, b0, b1)
            if mid is not None and gap <= SELECT['max_ray_gap_m']:
                trusted[i] = _cam_to_world(view, i, mid)
    added, skipped_keys = [], []
    for k in pl['eyes'][0]['keyframes']:
        if not lo < k < hi:
            continue
        prev = [i for i in trusted if i < k]
        if not prev:
            continue
        last = trusted[max(prev)]
        w = _wrist_world(view, k)
        mb = [mbox(cups[0][k]), mbox(cups[1][k])]
        if w is None or mb[0] is None or mb[1] is None:
            continue
        ok = [q for q in _stereo_pairs(plan=pl, view=view, model=model, k=k)
              if box_iou(q['b0'], mb[0]) >= REST['hold_iou'] and box_iou(q['b1'], mb[1]) >= REST['hold_iou']
              and np.linalg.norm(q['world'] - last) <= REST['hold_step_m'] and q['wristM'] is not None
              and q['wristM'] <= REST['hold_wrist_m']]
        if ok:
            best = max(ok, key=lambda q: q['score'])
            skip_iou = os.environ.get('S02_HOLD_SKIP_IOU', '0.7')      # default since 2026-11-29 (owner approved); '' disables
            # S02_HOLD_SKIP_IOU (dev, default off): the propagated target already matches the detection this well in
            # both eyes -> a re-prompt would not change it; no re-segmentation for this keyframe
            if skip_iou and min(box_iou(best['b0'], mb[0]), box_iou(best['b1'], mb[1])) >= float(skip_iou):
                skipped_keys.append(int(k))
                continue
            added.append(best)
    if not added:
        return None
    for e, key in zip(pl['eyes'], ('b0', 'b1')):
        e['prompts'] = e['prompts'] + [[int(q['key']), 1, q[key], [[(q[key][0] + q[key][2]) / 2, q[key][1] + .4 * (q[key][3] - q[key][1])]], [1]]
                                       for q in added]
    pl['holdReprompts'] = [int(q['key']) for q in added]
    if skipped_keys:
        pl['holdSkipped'] = skipped_keys
    return pl


def select_target(plan, view, model):
    """Before SAM 2: every confident target-text box of the clearest keyframe becomes a candidate object
    (ids 1..m, same ids in both eyes, eye 1 matched at the expected stereo offset). Identity is decided after
    tracking, on whole 3D tracks (choose_candidate)."""
    from s1_sam2gd_segment import CONFIG as S1, box_iou
    hand_info = hand_keypoint_prompts(plan, view, model) if os.environ.get('S4_HAND_KEYPOINTS', '1') == '1' else None
    contact_fallback = None
    if os.environ.get('S02_TARGET_BY_CONTACT', '1') == '1':
        sel, contact_fallback = select_target_contact(plan, view, model)
        if sel is not None:
            if hand_info is not None:
                sel['handPrompts'] = hand_info
            return sel
    if os.environ.get('S4_ANCHOR_REST', '1') == '1':
        rest = select_target_rest(plan, view, model)
        if rest is not None and contact_fallback:
            rest['contactTargetFallback'] = dict(rule=CONTACT_TARGET['rule'], reason=contact_fallback)
        if rest is not None:
            if hand_info is not None:
                rest['handPrompts'] = hand_info
            return rest
    e0, e1 = plan['eyes']
    keys = e0['keyframes']

    def targets(e, k):
        out = []
        for d in sorted((d for d in e['detections'][str(k)] if d['query'] == 'target' and d['score'] >= .3), key=lambda d: -d['score']):
            if all(box_iou(d['box'], x['box']) < .3 for x in out):
                out.append(d)
        return out
    k = max(keys, key=lambda q: (len(targets(e0, q)), np.mean([d['score'] for d in targets(e0, q)] or [0]), -q))
    c0 = targets(e0, k)[:SELECT['max_candidates']]
    if not c0:
        return dict(used=False, reason='no target-text detection')
    off = np.asarray(S1['default_second_eye_offset_px'], float)
    c1, pool = [], targets(e1, k)
    for d in c0:
        exp = np.asarray(d['box'], float) + np.r_[off, off]
        w = d['box'][2] - d['box'][0]
        best = min(pool, key=lambda x: np.linalg.norm(np.subtract(x['box'][:2], exp[:2])), default=None)
        c1.append(best['box'] if best is not None and np.linalg.norm(np.subtract(best['box'][:2], exp[:2])) < 1.5 * w else exp.tolist())
    for e, boxes in ((e0, [d['box'] for d in c0]), (e1, c1)):
        # Box + a positive point slightly above the box centre (the cup body): a box around a cup standing on a
        # coloured disc otherwise makes SAM 2 pick the disc (normal-7).
        def pt(b):
            return [[(b[0] + b[2]) / 2, b[1] + .4 * (b[3] - b[1])]]
        e['prompts'] = [[int(k), j + 1, b, pt(b), [1]] for j, b in enumerate(boxes)] + [x for x in e['prompts'] if x[1] >= 100]
        e['anchor'] = dict(key=int(k), box=boxes[0], points=[], labels=[])
        e['distractors'] = []
        e['candidateIds'] = list(range(1, len(boxes) + 1))
    return dict(used=True, keyframe=int(k), candidates=[dict(eye0=d['box'], eye1=b, score=d['score']) for d, b in zip(c0, c1)])


def choose_candidate(seg_dir, view, model):
    """Identity on whole tracks: per candidate, both eyes' mask centroids triangulated per exposure ->
    3D track; the target is the candidate that the 07 cup size explains (mask box vs model projection at that
    depth) and, among those, the one moved by the hand (displacement + closest 01 wrist approach). The others
    become competitor tracks. Rewrites masks-eye*.npz: cup = chosen, other_<id> = the rest."""
    import cv2
    from s4_track import unpack
    pl = json.loads((seg_dir / 'plan.json').read_text(encoding='utf8'))
    ids = pl['eyes'][0].get('candidateIds') or []
    if len(ids) <= 1:
        return dict(used=False, candidates=len(ids))
    frames = view['frames']
    M = [{c: unpack(seg_dir / f'masks-eye{e}.npz', 'other_cand%d' % c) for c in ids} for e in (0, 1)]
    rows = []
    for c in ids:
        P, size_err = [], []
        for i, f in enumerate(frames):
            if not f['camera'].get('valid'):
                continue
            boxes = []
            for e in (0, 1):
                ys, xs = np.nonzero(M[e][c][i])
                boxes.append([xs.min(), ys.min(), xs.max(), ys.max()] if len(xs) >= 150 else None)
            if None in boxes or not (f.get('camera') or {}).get('valid'):
                continue
            p, gap = _rays_gap(model, boxes[0], boxes[1])
            if p is None or gap > SELECT['max_ray_gap_m'] or not SELECT['min_depth_m'] < p[2] < SELECT['max_depth_m']:
                continue
            R = np.asarray(f['camera']['R_cam_from_reference'], float)
            t = np.asarray(f['camera']['t_cam_from_reference_m'], float)
            cw = R.T @ (p - t)
            P.append((i, cw))
            try:
                b = boxes[0]
                size_err.append(abs(np.log(np.hypot(b[2] - b[0], b[3] - b[1]) / (SELECT['box_fill'] * sphere_px(model, cw, R, t)))))
            except Exception:
                pass
        if len(P) < 5:
            rows.append(dict(id=c, frames=len(P), usable=False))
            continue
        pts = np.array([q for _, q in P])
        # Rest-to-rest displacement (robust to single bad triangulations): a static look-alike stays ~0.
        m = min(10, len(pts) // 3)
        moved = float(np.linalg.norm(np.median(pts[-m:], 0) - np.median(pts[:m], 0)))
        wd = [np.linalg.norm(q - np.asarray(frames[i]['wrist'][1], float)) for i, q in P if frames[i].get('wrist') is not None]
        rows.append(dict(id=c, frames=len(P), usable=True, movedM=moved, minWristM=float(min(wd)) if wd else None,
                         # best-view size (25th percentile): in-hand frames enlarge the box (hand pixels / occlusion)
                         sizeError=float(np.percentile(size_err, 25)) if size_err else None))
    ok = [r for r in rows if r['usable'] and r['sizeError'] is not None and r['sizeError'] < SELECT['max_size_error']]
    manipulated = [r for r in ok if r['movedM'] > SELECT['min_moved_m'] and (r['minWristM'] or 9) < SELECT['max_wrist_m']]
    if not manipulated:
        # a moved-by-hand candidate whose size fits less well (held, partly occluded) still beats a static one
        manipulated = [r for r in rows if r['usable'] and r['sizeError'] is not None
                       and r['sizeError'] < 1.5 * SELECT['max_size_error'] and r['movedM'] > SELECT['min_moved_m']
                       and (r['minWristM'] or 9) < SELECT['max_wrist_m']]
    pool = manipulated or ok or [r for r in rows if r['usable']]
    if not pool:
        return dict(used=False, reason='no candidate with a stereo-consistent 3D track', candidates=rows)
    chosen = min(pool, key=lambda r: (r['sizeError'] if r['sizeError'] is not None else 9) + (0 if manipulated else .1 * (r['minWristM'] or 9)))
    for e in (0, 1):
        path = seg_dir / f'masks-eye{e}.npz'
        z = dict(np.load(path, allow_pickle=False))
        z['cup'] = z['other_cand%d' % chosen['id']]
        for c in ids:
            z.pop('other_cand%d' % c, None)
            if c != chosen['id']:
                z['other_%d' % (100 + c)] = np.packbits(M[e][c], axis=-1)
        np.savez_compressed(path, **z)
    return dict(used=True, chosen=chosen['id'], rule='07_size_then_hand_motion', candidates=rows)


def redetect_prompts(seg_dir, identity, prompts_path):
    """After identity: keyframes where the chosen target's mask disagrees with every target-text detection
    while a free detection (not on a competitor's mask) exists -> box re-prompts for the target (SAM 2
    corrections, as S1's re-detection rounds). Returns the revised plan or None when nothing drifted."""
    from s4_track import unpack
    from s1_sam2gd_segment import box_iou
    if not identity.get('used'):
        return None
    pl = json.loads((seg_dir / 'plan.json').read_text(encoding='utf8'))
    pr = json.loads(Path(prompts_path).read_text(encoding='utf8'))['frames']
    chosen = identity['chosen']
    added = {}
    for e in (0, 1):
        ep = pl['eyes'][e]
        path = seg_dir / f'masks-eye{e}.npz'
        cup = unpack(path, 'cup')
        z = np.load(path, allow_pickle=False)
        rivals = [unpack(path, k) for k in z.files if k.startswith('other_') and not k.startswith('other_support')]
        new = []
        for k in ep['keyframes']:
            w = pr[k]['eyes'][e].get('wrist_px')
            # Only where the target is clear of the hand: in-hand detections are exactly the ambiguous ones.
            dets = [d for d in ep['detections'][str(k)] if d['query'] == 'target' and d['score'] >= .3
                    and (w is None or np.linalg.norm(np.add(d['box'][:2], d['box'][2:]) / 2 - np.asarray(w))
                         > SELECT['reprompt_min_wrist_gap'] * (d['box'][2] - d['box'][0]))]
            ys, xs = np.nonzero(cup[k])
            mb = [xs.min(), ys.min(), xs.max(), ys.max()] if len(xs) >= 50 else None
            if mb is not None and any(box_iou(mb, d['box']) > .3 for d in dets):
                continue
            free = []
            for d in dets:
                x0, y0, x1, y1 = [int(round(v)) for v in d['box']]
                area = max((x1 - x0) * (y1 - y0), 1)
                if all(r[k][y0:y1, x0:x1].sum() < .3 * area for r in rivals):
                    free.append(d)
            if free and mb is not None:
                # A free detection right next to where the target mask is (the mask slid onto the support
                # under it, or onto part of the cup): re-anchor on the detected cup.
                d = min(free, key=lambda d: np.linalg.norm(np.subtract(d['box'][:2], mb[:2])))
                if np.linalg.norm(np.subtract(d['box'][:2], mb[:2])) < 1.5 * (d['box'][2] - d['box'][0]):
                    b = d['box']
                    new.append([int(k), 1, b, [[(b[0] + b[2]) / 2, b[1] + .4 * (b[3] - b[1])]], [1]])
        added[e] = new
        # Revised prompts: target = chosen candidate (obj 1) + re-detections, competitors = other candidates.
        old = [x for x in ep['prompts'] if x[1] < 100]
        tgt = [[x[0], 1, x[2], x[3], x[4]] for x in old if x[1] == chosen]
        comp = [[x[0], 1 + j + 1, x[2], x[3], x[4]] for j, x in enumerate(x for x in old if x[1] != chosen)]
        ep['prompts'] = tgt + new + comp + [x for x in ep['prompts'] if x[1] >= 100]
        ep['distractors'] = [dict(key=x[0], box=x[2]) for x in comp]
        ep['candidateIds'] = []
        ep['anchor'] = dict(key=tgt[0][0], box=tgt[0][2], points=[], labels=[])
    if not any(added.values()):
        return None
    pl['redetections'] = {str(e): [x[0] for x in v] for e, v in added.items()}
    return pl


def stereo_repair_prompts(seg_dir, identity):
    """Stereo identity repair for the chosen target (as S1's stereo repair): on frames where one eye's target
    mask no longer sits at the usual left-right offset from the other eye's, the eye whose mask jumped is
    re-prompted with the other eye's box moved by the median offset. Returns the revised plan or None."""
    from s4_track import unpack
    if not identity.get('used'):
        return None
    cups = [unpack(seg_dir / f'masks-eye{e}.npz', 'cup') for e in (0, 1)]
    n = len(cups[0])

    def box(m):
        ys, xs = np.nonzero(m)
        return np.array([xs.min(), ys.min(), xs.max(), ys.max()], float) if len(xs) >= 50 else None
    B = [[box(c[i]) for i in range(n)] for c in cups]
    off = [B[1][i][:2] - B[0][i][:2] for i in range(n) if B[0][i] is not None and B[1][i] is not None]
    if len(off) < 10:
        return None
    med = np.median(off, 0)
    bad = []
    for i in range(n):
        if B[0][i] is None or B[1][i] is None:
            continue
        w = max(B[0][i][2] - B[0][i][0], 1.)
        if np.linalg.norm(B[1][i][:2] - B[0][i][:2] - med) > SELECT['stereo_jump_widths'] * w:
            bad.append(i)
    if not bad:
        return None

    def jump(e, i):
        prev = [j for j in range(i - 1, -1, -1) if B[e][j] is not None and j not in bad]
        return np.linalg.norm(B[e][i][:2] - B[e][prev[0]][:2]) if prev else 0.
    pl = json.loads((seg_dir / 'plan.json').read_text(encoding='utf8'))
    added = {0: [], 1: []}
    last = -99
    for i in bad:
        if i - last < SELECT['stereo_prompt_spacing']:
            continue
        wrong = 0 if jump(0, i) > jump(1, i) else 1
        good = 1 - wrong
        shift = -med if wrong == 0 else med
        b = B[good][i].copy()
        b[:2] += shift
        b[2:] += shift
        added[wrong].append([int(i), 1, b.tolist(), [], []])
        last = i
    chosen = identity['chosen']
    for e in (0, 1):
        ep = pl['eyes'][e]
        old = [x for x in ep['prompts'] if x[1] < 100]
        tgt = [[x[0], 1, x[2], x[3], x[4]] for x in old if x[1] == chosen]
        comp = [[x[0], 2 + j, x[2], x[3], x[4]] for j, x in enumerate(x for x in old if x[1] != chosen)]
        ep['prompts'] = tgt + added[e] + comp + [x for x in ep['prompts'] if x[1] >= 100]
        ep['distractors'] = [dict(key=x[0], box=x[2]) for x in comp]
        ep['candidateIds'] = []
        ep['anchor'] = dict(key=tgt[0][0], box=tgt[0][2], points=[], labels=[])
    pl['stereoRepairs'] = {str(e): [x[0] for x in v] for e, v in added.items()}
    return pl


TOUCH = dict(use=os.environ.get('S4_TOUCH', '1') == '1', near_extra_m=.05, min_frames=4,
             slip_scale_stable=.5, slip_scale_change=3., held_reach_base_m=.10, held_tilt_deg=15., held_coarse_deg=30., held_pos_m=.04, held_fixed_scale=.1, held_ref_before=15,
             extend_to_comotion=os.environ.get('S4_HOLD_EXTEND', '0') == '1',
             contact_level=os.environ.get('S4_CONTACT_LEVEL', 'site'))


def layer2_support(seg):
    """The current 02 layer-2 table support (s02_support) as an S4 support dict, or None."""
    import workflow_02_seg as w
    from s02_seg_source import result_dir
    from s02_base import _abs, _sha as sha
    path = result_dir(seg) / 'manifest-08-support-base-30hz.json'
    if not path.is_file() or w.pointer_state(seg, 'scene_support_02_base') not in ('current', 'rebound'):
        return None
    p = json.loads(path.read_text(encoding='utf8'))
    rep = json.loads(_abs(p['supportUrl'], p).read_text(encoding='utf8'))
    t = rep['table']
    # per rest phase in the form 04 reads (support.local.start/end: restsOn table | local, heightAboveTableM)
    by_id = {x['id']: x for x in rep.get('supports') or []}
    local = {}
    for phase, edge in (('start', 'pre_contact'), ('end', 'post_release')):
        on = (rep.get('cupRestsOn') or {}).get(edge)
        if on == 'table':
            local[phase] = dict(status='complete', restsOn='table', heightAboveTableM=0.)
        elif on in by_id and by_id[on].get('topHeightAboveTableM') is not None:
            local[phase] = dict(status='complete', restsOn='local', heightAboveTableM=float(by_id[on]['topHeightAboveTableM']),
                                supportId=on)
        else:
            local[phase] = dict(status='unavailable', restsOn='unknown')
    return dict(pointerSha256=sha(path), support=dict(status='complete', supportSource='scene_support_02_base', local=local,
                normalReference=t['normalReference'], offsetM=t['offsetM'], inlierFraction=t.get('inlierFraction'),
                rmsM=t.get('rmsM'), points=t.get('points'), cupRestsOn=rep.get('cupRestsOn'), supports=rep.get('supports'),
                planeEquation='heightM(x) = normalReference . x + offsetM (normal up)'))


def load_touch(path, times):
    """The layer-1 contact port (s02_base.write_touch) in touch_states' form."""
    z = np.load(path, allow_pickle=False)
    if len(z['times']) != len(times) or not np.allclose(z['times'], times, rtol=0, atol=1e-6):
        raise ValueError('02 contact port is not on this delivery grid')
    return dict(known=z['known'], grasp=z['grasp'], state=z['state'], sites=[str(x) for x in z['sites']],
                info=json.loads(str(z['info'])), anyContact=z['any_contact'] if 'any_contact' in z.files else None,
                unverified=z['unverified'] if 'unverified' in z.files else None)


def touch_calibration(view):
    from workflow_segments import Segments
    seg = Segments().resolve(view['segment'])
    return json.loads((seg.session / 'calibration.json').read_text(encoding='utf8'))


GRAPH_OPTS = set(filter(None, os.environ.get('S4_GRAPH_OPTS', 'tilt').split(',')))


def object_graph_inputs(track, idx, frames, ok):
    """Measured full rotations (body frame: z = the 07 symmetry axis when there is one) and the 07 mesh hull /
    stable resting normals in that body frame, for the object-independent support factor."""
    from s4_object import ObjectModel, _align_z
    om = track.get('objectModel') or {}
    sym = om.get('symmetryAxisObject')
    R_align = _align_z(sym) if sym else np.eye(3)
    rots = np.tile(np.eye(3), (len(idx), 1, 1))
    for k, i in enumerate(idx):
        r = frames[i]
        if not ok[k]:
            continue
        if r.get('rotation_reference') is not None:
            rots[k] = np.asarray(r['rotation_reference'], float) @ R_align
        else:
            rots[k] = _align_z(r['axis_reference'])
    from s4_object import _load_obj, stable_poses
    desc = json.loads(_data_root.resolve(om['descriptor']).read_text(encoding='utf8')) if om.get('descriptor') else None
    hull, normals = np.zeros((0, 3)), np.zeros((0, 3))
    if desc:
        V, _ = _load_obj(_data_root.resolve(om['descriptor']).parent / desc['mesh_path'])
        from scipy.spatial import ConvexHull
        hull = V[ConvexHull(V).vertices] @ R_align
        normals = np.array([s_['normal'] for s_ in stable_poses(V)]).reshape(-1, 3) @ R_align
    return dict(rots=rots, symmetric=np.array(bool(sym)), hull_body=hull, stable_normals_body=normals)


def occlusion_graph_inputs(track, times, ok, hold, rest, grasp=None):
    """Item 2 (both-end anchors): tight continuity across grasp onset / release (a cup does not jump when it is
    picked up or set down) and 'standing on the support plane, upright' on rest exposures.
    Item 3: inside a hold, unmeasured exposures keep the cup's world tilt (weak) instead of turning with the wrist."""
    n = len(times)
    onset = np.zeros(n, bool)
    upright = np.zeros(n, bool)
    tilt = np.zeros(n, bool)
    plane = np.zeros((n, 4))
    if 'anchors' in GRAPH_OPTS or 'onset' in GRAPH_OPTS:
        for i in range(n - 1):
            if hold[i] != hold[i + 1]:
                onset[max(0, i - 1):i + 2] = True
    if 'anchors' in GRAPH_OPTS or 'support' in GRAPH_OPTS:
        sup = track.get('support') or {}
        if sup.get('status') == 'complete':
            # Per rest phase: the local plane under the object when it differs from the table (restsOn=local).
            plane = np.zeros((n, 4))
            mid = n // 2
            for phase, sl in (('start', slice(0, mid)), ('end', slice(mid, n))):
                loc = (sup.get('local') or {}).get(phase) or {}
                src = loc if loc.get('restsOn') == 'local' and loc.get('status') == 'complete' else sup
                plane[sl] = np.r_[src['normalReference'], src['offsetM']]
            upright = rest.copy()
    if 'tilt' in GRAPH_OPTS:
        tilt = hold & ~ok
        if grasp is not None:
            # touch grasp segments: one contact set = one fixed grip, so a hidden exposure follows the wrist with
            # the grip (hold factors), not the world tilt; without a grasp (touch known) nothing turns the object,
            # so an unmeasured exposure keeps its world tilt
            tilt = (tilt & ~grasp) | (~hold & ~ok & ~rest)
    return dict(onset_tight=onset, upright=upright, support_plane=plane, tilt_keep=tilt)


def rest_signed_tilts(track):
    """Signed tilts (deg) of the symmetry axis to the support normal in the 07 stable resting poses (prob >= .1):
    resting on face f (body outward normal) means R f = -n, so axis . n = -(axis_body . f)."""
    om = track.get('objectModel') or {}
    if not (om.get('symmetryAxisObject') and om.get('descriptor')):
        return []
    from s4_object import _load_obj, stable_poses
    d = json.loads(_data_root.resolve(om['descriptor']).read_text(encoding='utf8'))
    V, _ = _load_obj(_data_root.resolve(om['descriptor']).parent / d['mesh_path'])
    sym = np.asarray(om['symmetryAxisObject'], float)
    sym = sym / np.linalg.norm(sym)
    return [float(np.degrees(np.arccos(np.clip(-sym @ np.asarray(sp['normal'], float), -1, 1))))
            for sp in stable_poses(V) if sp['probability'] >= .1]


def graph_input(view, track, out, touch_path=None):
    import workflow_02_seg as w
    frames = {r['index']: r for r in track['frames']}
    idx = sorted(frames)
    n = len(idx)
    times = np.array([frames[i]['time_s'] for i in idx])
    ok = np.array([bool(frames[i]['valid']) for i in idx])
    C = np.array([frames[i]['center_reference_m'] if ok[k] else [np.nan] * 3 for k, i in enumerate(idx)], float)
    A = np.array([frames[i]['axis_reference'] if ok[k] else [0, 0, 1.] for k, i in enumerate(idx)], float)
    qp = np.array([frames[i].get('positionQuality') or 0. for i in idx])
    qo = np.array([frames[i].get('orientationQuality') or 0. for i in idx])
    sub = dict(frames=[view['frames'][i] for i in idx])
    hold, hold_info = w.hold_phases(sub, times, C, ok)
    hold_vis = hold.copy()
    # Touch (01 raw glove): contact state per exposure. Where touch is known it decides the hold phases (grasp =
    # thumb + another finger in contact, while the hand is at the cup), split where the contact set changes
    # (regrasp: a new grip). Without touch the visual co-motion phases are kept.
    from s4_touch import touch_states, contact_segments
    seg_key = view['segment']
    if not TOUCH['use']:
        touch = None
    elif touch_path:
        touch = load_touch(touch_path, times)        # 02 layer-1 contact port (same 01 glove rule, computed once)
    else:
        if not os.environ.get('EGO02_DEV_OUT'):
            # retired 2026-11-29: published runs read contact from the 02 base contact port (03 contact30) only
            raise ValueError('S4 + touch without the 02 base contact port: the 54-channel glove rule is development-only')
        touch = touch_states(w._manifest(seg_key), touch_calibration(view), times)
    slip = np.ones(n)
    contact = [None] * n
    flip = np.zeros(n, bool)
    grasp = None                               # touch grasp segments (exposures), when touch is known
    grip_ref = None                            # (first grasp exposure, rest exposure): grip predicted from rest
    segments = [tuple(r) for r in ((run[0], run[-1]) for run in w._runs(hold))]
    hold_source = 'visual_comotion'
    if touch is not None and touch['known'].any():
        grip = np.linalg.norm(hold_info.get('gripInWristM') or [.15, 0, 0])
        Wp = np.array([np.asarray(view['frames'][i]['wrist'][1], float) if view['frames'][i].get('wrist') is not None
                       else [np.nan] * 3 for i in idx])
        dist = np.linalg.norm(C - Wp, axis=1)
        at_cup = ~ok | ~np.isfinite(dist) | (dist <= grip + TOUCH['near_extra_m'])
        grasp = touch['grasp'] & at_cup
        # 03 three-state rule: on a -1 exposure (known False) grasp is the carried value; known lets contact_segments
        # continue the hold there without comparing the contact set (never a release / new hold / regrasp)
        segs = [sg for sg in contact_segments(times, grasp, touch['state'], sites=touch.get('sites'), known=touch['known'])
                if sg[1] - sg[0] + 1 >= TOUCH['min_frames']]
        # A touch grasp counts as a hold only where the cup is moved (visual co-motion) or unseen: fingers on a cup
        # standing at rest (or on the table next to it) are contact, not a hold.
        segs = [sg for sg in segs if hold_vis[sg[0]:sg[1] + 1].any() or (~ok[sg[0]:sg[1] + 1]).any()]
        # Touch can lag the visible grip (light first contact below threshold) or stop early: a visual co-motion run
        # that overlaps a touch grasp belongs to the same hold, so the first / last segment is extended to it.
        if TOUCH['extend_to_comotion'] and segs:
            for run in w._runs(hold_vis):
                a, b = int(run[0]), int(run[-1])
                over = [k for k, (c, d) in enumerate(segs) if c <= b and d >= a]
                if over:
                    k0, k1 = over[0], over[-1]
                    segs[k0] = (min(a, segs[k0][0]), segs[k0][1])
                    segs[k1] = (segs[k1][0], max(b, segs[k1][1]))
        known = touch['known']
        # unverified (a -1 run > 0.5 s inside a touch hold): contact not confirmed, so touch anchors no hold there;
        # those exposures keep the visual co-motion decision
        unv = (np.asarray(touch['unverified'], bool) if touch.get('unverified') is not None else np.zeros(n, bool))
        hold = np.where(known, False, hold_vis)
        in_segs = np.zeros(n, bool)
        for a, b in segs:
            hold[a:b + 1] = True
            in_segs[a:b + 1] = True
        hold[unv] = hold_vis[unv]
        segments = segs + [tuple(r) for r in ((run[0], run[-1]) for run in w._runs(hold & ~known & ~in_segs))]
        slip[:] = TOUCH['slip_scale_stable']
        for a, b in segs:                      # frames right at a contact change are allowed more slip
            for c in (a, b):
                slip[max(0, c - 2):c + 3] = TOUCH['slip_scale_change']
        contact = [[touch['sites'][j] for j in np.flatnonzero(touch['state'][k] == 1)] if known[k] else None for k in range(n)]
        # A measurement during a touch hold (contact + motion) must lie within the hand's reach of the wrist: a pose
        # left at the rest position or on a competitor while the wrist is elsewhere is another object (identity
        # switch), not the held one. Reach = wrist-to-palm + the 07 object's diameter (object independent rule).
        ext = (track.get('objectModel') or {}).get('extentsM')
        reach = TOUCH['held_reach_base_m'] + (float(np.linalg.norm(ext)) if ext else .15)
        held = np.zeros(n, bool)
        for a, b in segs:
            held[a:b + 1] = True
        held &= ~unv                           # no hold anchor where contact is unverified
        far = held & ok & np.isfinite(dist) & (dist > reach)
        if far.any():
            ok = ok & ~far
            C = np.where(far[:, None], np.nan, C)
        # Held with one contact set (no regrasp: segments split where the contact set changes), the object cannot
        # turn relative to the wrist: its orientation in the wrist frame stays what it was when the grip closed
        # (measured just before / at the segment start). A measurement whose in-wrist tilt departs from that by more
        # than `held_tilt_deg` is a pose ambiguity (e.g. an occluded rim read as a tipped cup), not motion.
        tilt_rej = np.zeros(n, bool)
        WRk = [np.asarray(view['frames'][i]['wrist'][0], float) if view['frames'][i].get('wrist') is not None else None for i in idx]
        have = [k for k in range(n) if WRk[k] is not None]

        def wrist_at(k):                       # nearest 01 wrist within 5 exposures (01 wrists have short gaps)
            if WRk[k] is not None or not have:
                return WRk[k]
            j = min(have, key=lambda q: abs(q - k))
            return WRk[j] if abs(j - k) <= 5 else None

        def Wp_at(k):
            j = k if view['frames'][idx[k]].get('wrist') is not None else min(have, key=lambda q: abs(q - k))
            return np.asarray(view['frames'][idx[j]]['wrist'][1], float)

        def in_wrist(k):
            Wk = wrist_at(k)
            return None if Wk is None or not ok[k] else Wk.T @ (A[k] / np.linalg.norm(A[k]))
        ang = lambda u, v: float(np.degrees(np.arccos(np.clip(abs(u @ v), -1, 1))))
        # Axis sign (axisymmetric object): a rim-only / oblique view is often read with the symmetry axis reversed
        # (upright cup -> upside-down cup). The axis line is what is measured; its sign is the object's state. Off
        # the hand the object rests in a 07 stable pose (signed tilt to the table normal); in a grasp segment the
        # signed in-wrist axis keeps the sign of the grip. Reversed readings are flipped (180 deg about a body axis
        # orthogonal to the symmetry axis), not rejected.
        flip = np.zeros(n, bool)
        rest_k = None
        sym_on = bool((track.get('objectModel') or {}).get('symmetryAxisObject'))
        held_any = np.zeros(n, bool)
        for a_, b_ in segs:
            held_any[a_:b_ + 1] = True

        def do_flip(k):
            A[k] = -A[k]
            flip[k] = not flip[k]
        if sym_on:
            signed_tilts = rest_signed_tilts(track)
            nrm_s = np.asarray((track.get('support') or {}).get('normalReference') or [0, 0, 0], float)
            if signed_tilts and np.linalg.norm(nrm_s) > 0:
                sang = lambda u: float(np.degrees(np.arccos(np.clip(u @ nrm_s / np.linalg.norm(u), -1, 1))))
                for k in range(n):
                    if ok[k] and not held_any[k]:
                        t_ = sang(A[k])
                        if min(abs(180. - t_ - s_t) for s_t in signed_tilts) < min(abs(t_ - s_t) for s_t in signed_tilts):
                            do_flip(k)
        # the object's orientation at rest before the first contact (static, unoccluded: the reliable one)
        first = min((sg[0] for sg in segs), default=n)
        pre = [k for k in range(first) if ok[k]][:15]
        rest_axis = None
        if len(pre) >= 3:
            cand = [A[k] / np.linalg.norm(A[k]) for k in pre]
            rest_axis = min(cand, key=lambda r: sum(ang(r, q) for q in cand))
            rest_k = pre[[i_ for i_, r in enumerate(cand) if r is rest_axis][0]]
            if sym_on and sum(float(r @ rest_axis) for r in cand) < 0:
                rest_axis = -rest_axis
        for a_, b_ in segs:
            Wa = wrist_at(a_)
            if a_ == first and rest_axis is not None and Wa is not None:
                # picking up does not turn the object in the hand: its in-wrist orientation is the rest orientation
                # seen from the wrist at the moment the grip closes
                ref = Wa.T @ rest_axis
            else:
                refs = [r for r in (in_wrist(k) for k in range(max(0, a_ - TOUCH['held_ref_before']), min(n, a_ + 6))) if r is not None]
                if len(refs) < 2:
                    continue
                ref = min(refs, key=lambda r: sum(ang(r, q) for q in refs))       # medoid (robust to one bad pose)
                if sum(float(r @ ref) for r in refs) < 0:                         # majority sign
                    ref = -ref
            if sym_on:
                for k in range(a_, b_ + 1):
                    q = in_wrist(k)
                    if q is not None and float(q @ ref) < 0:
                        do_flip(k)
            # two stages: a coarse gate around the grip predicted from the rest pose (the grasp itself tilts the
            # object a little), then the segment's own grip = medoid of the survivors, and a fine gate around it
            # (orientation; position in the wrist frame)
            cand = [k for k in range(a_, b_ + 1) if in_wrist(k) is not None]
            inl = [k for k in cand if ang(ref, in_wrist(k)) <= TOUCH['held_coarse_deg']]
            for k in cand:
                if k not in inl:
                    tilt_rej[k] = True
            if len(inl) >= 3:
                axes_ = [in_wrist(k) for k in inl]
                grip = min(axes_, key=lambda r: sum(ang(r, q) for q in axes_))
                pos = np.array([wrist_at(k).T @ (C[k] - Wp_at(k)) for k in inl])
                pmed = np.median(pos, 0)
                for k, q, pw in zip(inl, axes_, pos):
                    if ang(grip, q) > TOUCH['held_tilt_deg'] or np.linalg.norm(pw - pmed) > TOUCH['held_pos_m']:
                        tilt_rej[k] = True
            # one contact set = one grip: the object does not slide or turn in the hand inside the segment
            # (changes only right at the contact-set change), so the hold factors are tight here
            if a_ == first and rest_k is not None and Wa is not None:
                grip_ref = (a_, rest_k)
            lo_, hi_ = a_ + 3, b_ - 3
            if hi_ >= lo_:
                slip[lo_:hi_ + 1] = np.minimum(slip[lo_:hi_ + 1], TOUCH['held_fixed_scale'])
        # Without any contact the object rests: before the first contact its orientation is the start rest one, after
        # the last contact the end rest one (medoid of the last measured exposures). A tilted reading there (the hand
        # still partly covering it) is rejected the same way.
        # 'held' = the grasp segments (thumb + another finger, at the object); fingertips on the table or a light touch
        # elsewhere do not move the object, so rest is judged from the grasp, not from any contact
        any_contact = np.zeros(n, bool)
        for a_, b_ in segs:
            any_contact[a_:b_ + 1] = True
        cidx = np.flatnonzero(any_contact)
        if len(cidx):
            c_first, c_last = int(cidx[0]), int(cidx[-1])
            post = [k for k in range(c_last + 1, n) if ok[k] and not tilt_rej[k]][-15:]
            end_axis = None
            if len(post) >= 3:
                cand = [A[k] / np.linalg.norm(A[k]) for k in post]
                end_axis = min(cand, key=lambda r: sum(ang(r, q) for q in cand))
            for k in range(n):
                if not ok[k] or any_contact[max(0, k - 3):k + 4].any():
                    continue
                ref_axis = rest_axis if k < c_first else end_axis if k > c_last else None
                if ref_axis is not None and ang(ref_axis, A[k] / np.linalg.norm(A[k])) > TOUCH['held_tilt_deg']:
                    tilt_rej[k] = True
        # Off the hand (before the first / after the last grasp) an axisymmetric object rests in one of the 07 stable
        # poses on the support: its symmetry axis makes one of the stable tilts with the table normal (a standing cup:
        # parallel). A reading tilted more than held_tilt_deg away from every stable tilt is the oblique-view ambiguity.
        sup_ = track.get('support') or {}
        om_ = track.get('objectModel') or {}
        if sup_.get('status') == 'complete' and om_.get('symmetryAxisObject') and om_.get('descriptor') and len(cidx):
            from s4_object import _load_obj, stable_poses
            d_ = json.loads(_data_root.resolve(om_['descriptor']).read_text(encoding='utf8'))
            V_, _ = _load_obj(_data_root.resolve(om_['descriptor']).parent / d_['mesh_path'])
            sym_ = np.asarray(om_['symmetryAxisObject'], float)
            stable_tilts = [ang(sym_, np.asarray(sp['normal'], float)) for sp in stable_poses(V_) if sp['probability'] >= .1]
            nrm_ = np.asarray(sup_['normalReference'], float)
            for k in range(n):
                if not ok[k] or tilt_rej[k] or (c_first - 3 <= k <= c_last + 3):
                    continue
                t_ = ang(nrm_, A[k])
                if stable_tilts and min(abs(t_ - s_t) for s_t in stable_tilts) > TOUCH['held_tilt_deg']:
                    tilt_rej[k] = True
        grasp = held_any
        if tilt_rej.any():
            ok = ok & ~tilt_rej
            C = np.where(tilt_rej[:, None], np.nan, C)
        hold_info = dict(hold_info, heldTiltRejected=dict(rule='touch hold, one contact set: in-wrist tilt change > held_tilt_deg '
                                                                '-> measurement rejected', maxDeg=TOUCH['held_tilt_deg'],
                                                           rejectedExposures=[int(idx[k]) for k in np.flatnonzero(tilt_rej)]))
        rejected = [int(idx[k]) for k in np.flatnonzero(far)]
        hold_info = dict(hold_info, heldOutOfReach=dict(rule='touch hold: |object - wrist| > reach -> measurement rejected',
                                                        reachM=reach, rejectedExposures=rejected))
        hold_source = 'tactile_grasp(01 raw glove)+visual_comotion'
        hold_info = dict(hold_info, holdSource=hold_source, touch=touch['info'], contactSegments=[list(map(int, sg)) for sg in segs],
                         visualHoldExposures=int(hold_vis.sum()), touchHoldExposures=int(hold.sum()))
    hid = np.full(n, -1)
    for h, (a, b) in enumerate(sorted(segments)):
        hid[a:b + 1] = h
    WR = np.tile(np.eye(3), (n, 1, 1))
    Wt = np.zeros((n, 3))
    wv = np.zeros(n, bool)
    for k, i in enumerate(idx):
        wr = view['frames'][i].get('wrist')
        if wr is not None:
            WR[k], Wt[k], wv[k] = np.asarray(wr[0], float), np.asarray(wr[1], float), True
    # Static only where measured at a rest pose (start or end), not merely 'not held': lifting starts
    # before the hold detector fires.
    m = np.flatnonzero(ok)
    rest = np.zeros(n, bool)
    if len(m) >= 10:
        r0, r1 = np.median(C[m[:5]], 0), np.median(C[m[-5:]], 0)
        near = ok & (np.minimum(np.linalg.norm(C - r0, axis=1), np.linalg.norm(C - r1, axis=1)) < .01)
        rest = near & ~hold
    if touch is not None:
        # No contact at all (touch known) and not held: the cup cannot move, measured or not.
        touching = (touch['state'] == 1).any(1)
        if TOUCH['contact_level'] == 'finger':
            # S4_CONTACT_LEVEL=finger (dev option, default off): a finger or the palm touching at the 03 finger /
            # region level (e.g. thumb alone, palm) also means 'not at rest' -- the rest constraint is not applied
            if touch.get('anyContact') is None:
                raise ValueError('S4_CONTACT_LEVEL=finger needs the finger/region contact of 03 v3 in the 02 contact port')
            touching = touching | np.asarray(touch['anyContact'], bool)
            hold_info = dict(hold_info, contactLevel='finger', fingerOnlyContactExposures=[int(idx[k]) for k in np.flatnonzero(
                np.asarray(touch['anyContact'], bool) & ~(touch['state'] == 1).any(1))])
        rest |= touch['known'] & ~touching & ~hold
        if TOUCH['contact_level'] == 'finger':
            rest &= ~(touch['known'] & touching)       # touched: no rest constraint even at the measured rest position
    obj_in = object_graph_inputs(track, idx, frames, ok)
    if flip.any():                             # reversed symmetry axis: 180 deg about body x (z -> -z)
        obj_in['rots'][flip] = obj_in['rots'][flip] @ np.diag([1., -1., -1.])
    if grip_ref is not None:
        # Picking up does not turn the object in the hand: the first grip's rotation is the rest rotation seen from
        # the wrist when the grasp closes (prior; it carries the orientation through a fully hidden first hold).
        a_, k_ = grip_ref
        if wv[a_]:
            obj_in['grip_ref_R'] = np.tile(np.eye(3), (n, 1, 1))
            obj_in['grip_ref_R'][a_] = WR[a_].T @ obj_in['rots'][k_]
            obj_in['grip_ref'] = np.zeros(n, bool)
            obj_in['grip_ref'][a_] = True
        hold_info = dict(hold_info, axisSignFlipped=dict(rule='axisymmetric: reversed axis reading flipped to the '
                                                         'stable-pose / in-grip sign', exposures=[int(idx[k]) for k in np.flatnonzero(flip)]))
    path = out / 'graph-input.npz'
    np.savez(path, times=times, meas_valid=ok, centers=np.nan_to_num(C), axes=A, pos_quality=qp, ori_quality=qo,
             wrist_valid=wv, wrist_R=WR, wrist_t=Wt, hold_id=hid, rest=rest, slip_scale=slip,
             **occlusion_graph_inputs(track, times, ok, hold, rest, grasp), **obj_in)
    hold_info = dict(hold_info, holdSource=hold_source, touchUsed=touch is not None)
    return path, idx, hold, dict(hold_info, contactPerExposure=contact, measValid=ok)


def reverify(view, model, seg_dir, idx, C, A, before):
    """Both-eye image checks of the smoothed poses; a smoothed pose that explains the images clearly worse
    than the measurement is flagged (and the measurement kept) -- smoothing must not hide a wrong pose."""
    from s4_track import masks, check_pose
    M = masks(seg_dir, trim_support_rule=model.symmetry_axis is not None)
    out = []
    for k, i in enumerate(idx):
        chk = check_pose(model, C[k], A[k], view['frames'][i]['camera'], M, i)
        ious = [v for v in chk['iou'] if v is not None]
        b = before.get(i)
        flag = None
        if b is not None and b.get('iou') and ious:
            prev = min(v for v in b['iou'] if v is not None)
            if min(ious) < prev - REVERIFY['min_iou_drop']:
                flag = 'smoothed_pose_explains_images_worse'
        out.append(dict(check=chk, flag=flag))
    return out


# Per-exposure confidence (uncalibrated scores in [0, 1], not probabilities), same quantities and mask rule as v3
# (s4v3_pipeline.confidence): identity / position / tilt; an unmeasured exposure is capped by what carries it.
CONF = dict(inferred_cap=dict(hold=.6, rest=.8, other=.5, mask_consistent=.8), mask_consistent_iou=.7,
            mask_visible_fraction=.5, mask_floor=.4, rejected_penalty=.7, rejected_window=5, pos_scale_m=.015,
            ori_scale_deg=15., stable_tilt_deg=15., high=.7, medium=.4,
            identity=dict(measured_both_eyes=1., measured_one_eye=.7, carried_by_grasp=.9, unverified_hold=.5,
                          rest_no_contact=.85, rest=.6, interpolation=.3))


def add_confidence(rows, hold_info, track, idx):
    """rows[k]['confidence']: identity, position, tilt and overall. Mask rule for an unmeasured exposure: when the
    output pose's 07 mesh projection matches both eyes' masks (min IoU >= .7) AND the output obeys this exposure's
    physical rule (in a touch grasp: the fixed grip; off the hand: a 07 stable resting tilt on the support) AND the
    visible mask covers >= 50 % of the projected silhouette (hand occlusion removed; a rim-only view does not count),
    identity / position / tilt = max(own, IoU), basis 'mask_consistent_output', overall capped at .8 and no penalty
    for nearby rejected readings. IoU alone (rule or visibility not met) raises identity / position, never tilt."""
    n = len(rows)
    grasp = np.zeros(n, bool)
    for a, b in hold_info.get('contactSegments') or []:
        grasp[a:b + 1] = True
    pos_of = {int(i): k for k, i in enumerate(idx)}
    rej = np.zeros(n, bool)
    for key in ('heldTiltRejected', 'heldOutOfReach'):
        for i in (hold_info.get(key) or {}).get('rejectedExposures') or []:
            if int(i) in pos_of:
                rej[pos_of[int(i)]] = True
    contact = hold_info.get('contactPerExposure') or [None] * n
    sup = track.get('support') or {}
    nrm = np.asarray(sup['normalReference'], float) if sup.get('status') == 'complete' else None
    tilts = sorted({min(t, 180. - t) for t in rest_signed_tilts(track)})   # axis line: unsigned tilt to the normal
    w = CONF['rejected_window']
    b = CONF['identity']
    for k, row in enumerate(rows):
        seen_all = row.get('iouAfterGraph') or [None, None]
        seen = [v for v in seen_all if v is not None]
        if row['visual_update_accepted']:
            pos_seen = [v for v in seen if v > 0]
            basis = 'measured_both_eyes' if len(pos_seen) >= 2 else 'measured_one_eye'
            idn = (min(pos_seen) if pos_seen else 0.) * b[basis]
        elif row['holdPhase']:
            basis = 'carried_by_grasp' if grasp[k] else 'unverified_hold'
            idn = b[basis]
        elif contact[k] is not None and not contact[k]:
            basis, idn = 'rest_no_contact', b['rest_no_contact']
        elif contact[k] is not None:
            basis, idn = 'rest', b['rest']
        else:
            basis, idn = 'interpolation', b['interpolation']
        sp, so = row['positionUncertaintyM'], row['orientationUncertaintyDeg']
        pos = 1. / (1. + (sp / CONF['pos_scale_m']) ** 2) ** .5
        tilt = 1. / (1. + (so / CONF['ori_scale_deg']) ** 2) ** .5
        score = float(np.clip(idn * (pos * tilt) ** .5, 0, 1))
        vis_all = row.get('visibleFractionAfterGraph') or [None, None]
        vis = [v for v in vis_all if v is not None]
        rule = None
        if not row['visual_update_accepted']:
            both = len(seen) == 2 and min(seen) >= CONF['mask_consistent_iou']
            if row['holdPhase']:
                physical = bool(grasp[k])                   # one contact set = one fixed grip (graph hold factors)
            elif nrm is not None and tilts:
                a_ = np.asarray(row['axis_reference'], float)
                t_ = float(np.degrees(np.arccos(np.clip(abs(a_ @ nrm) / np.linalg.norm(a_), -1, 1))))
                physical = min(abs(t_ - s_) for s_ in tilts) <= CONF['stable_tilt_deg']
            else:
                physical = False
            visible = len(vis) == 2 and min(vis) >= CONF['mask_visible_fraction']
            if both and physical and visible:
                m = float(min(seen))
                idn, basis = max(idn, m), 'mask_consistent_output'
                pos, tilt = max(pos, m), max(tilt, m)
                score = min(float(np.clip(idn * (pos * tilt) ** .5, 0, 1)), CONF['inferred_cap']['mask_consistent'])
                rule = 'full'
            else:
                if both:
                    m = float(min(seen))
                    idn, pos = max(idn, m), max(pos, m)
                    score = float(np.clip(idn * (pos * tilt) ** .5, 0, 1))
                    rule = 'identity_position_only'
                cap = CONF['inferred_cap']['hold' if row['holdPhase'] else 'rest' if basis.startswith('rest') else 'other']
                img = float(np.clip(CONF['mask_floor'] + min(seen), CONF['mask_floor'], 1.)) if seen else 1.
                near = bool(rej[max(0, k - w):k + w + 1].any())
                score = min(score, cap) * img * (CONF['rejected_penalty'] if near else 1.)
        r3 = lambda x: round(float(x), 3)
        row['confidence'] = dict(score=r3(score), grade='high' if score >= CONF['high'] else 'medium' if score >= CONF['medium'] else 'low',
                                 identity=dict(score=r3(idn), basis=basis), position=dict(score=r3(pos), sigmaM=r3(sp)),
                                 tilt=dict(score=r3(tilt), sigmaDeg=r3(so)), maskRule=rule, calibrated=False, isProbability=False)


def load_view(seg, check=lambda: None):
    """01 delivery view + the 07 object model of one segment."""
    import cv2
    import workflow_02_seg as w
    from workflow_segments import Segments
    from s4_object import ObjectModel
    segment = Segments().resolve(seg)
    view = w.delivery(segment, {}, segment.session / 'calibration.json')
    w.ensure_images(view, check)
    # one entry point for the head-stereo calibration (01 headStereoCalibration, else calibration.json unchanged), then
    # the development-only candidate (EGO02_DEV_STEREO)
    from s02_seg_source import dev_stereo_override, stereo_calibration
    cal = dev_stereo_override(stereo_calibration(view, json.loads((segment.session / 'calibration.json').read_text(encoding='utf8'))))
    model = ObjectModel(view['objectId'], cal, cv2.imread(view['frames'][0]['images'][0]).shape[1], selection=view.get('objectModel'))   # all object params from 07
    return view, model


def perceive(seg, work, view, model, timing, check=lambda: None):
    """Layer 1 (02 shared perception) segmentation part: target identity from the 07 model + SAM 2 video masks of the
    target, the hand and similar distractors in both eyes, into <work>/segmentation. Returns the segmentation dir."""
    import workflow_02_seg as w
    t0 = time.perf_counter()
    prompts = w.write_prompts(view, model, work)
    add_wrist_pixels(prompts, view, model)
    pr = json.loads(Path(prompts).read_text(encoding='utf8'))
    pr['targetText'] = model.detection_text          # 07-derived detection text (s4_segment reads it)
    pr['competitorText'] = model.competitor_text
    pr['supportSplitRule'] = model.symmetry_axis is not None   # width-profile support split only for symmetric objects
    if os.environ.get('S02_GRAY_SKIP', '1') == '1':
        # frames without image evidence (01 imageQuality, else the grey detector): SAM 2 leaves them out
        import workflow_02_seg as w
        from s02_gray_frames import unusable
        paths = [[fr['eyes'][e]['source_image'] for fr in pr['frames']] for e in (0, 1)]
        flags, src_ = unusable(w._manifest(seg), paths)
        for i, fr in enumerate(pr['frames']):
            for e in (0, 1):
                fr['eyes'][e]['unusable'] = bool(flags[e, i])
        pr['unusableSource'] = src_
    Path(prompts).write_text(json.dumps(pr), encoding='utf8')
    timing['prepare'] = time.perf_counter() - t0
    seg_dir = work / 'segmentation'
    plan_path = seg_dir / 'plan.json'

    def select():
        t1 = time.perf_counter()
        pl = json.loads(plan_path.read_text(encoding='utf8'))
        pl['targetSelection'] = select_target(pl, view, model)
        plan_path.write_text(json.dumps(pl), encoding='utf8')
        timing['select'] = time.perf_counter() - t1
    if os.environ.get('S4_MERGE_DETECT_SEGMENT', '1') == '1':
        timing['detect'], timing['segment'] = _merged_detect_segment(prompts, seg_dir, work, select)
    else:
        timing['detect'] = _run([PY['perception'], '-u', VIEWER / 'compute' / 's4_segment.py', '--prompts', prompts,
                                 '--output', seg_dir, '--stage', 'plan'], work / 'plan.log')
        select()
        timing['segment'] = _run([PY['perception'], '-u', VIEWER / 'compute' / 's4_segment.py', '--prompts', prompts,
                                  '--output', seg_dir, '--stage', 'sam-both'], work / 'segment.log')
    if os.environ.get('S4_ANCHOR_REST', '1') == '1':
        revised = hold_reprompts(seg_dir, view, model)
        if revised is not None:
            (seg_dir / 'plan.json').write_text(json.dumps(revised), encoding='utf8')
            timing['segment_hold'] = 0.
            # S02_HOLD_WINDOW=N (dev, default off): instead of propagating the whole video again, only the target is
            # re-propagated in a window around each hold re-prompt (S4_RESEG_PAD exposures before, N after) and written
            # back over [k, k+N]; masks outside the windows and every other track are kept (s4_segment, S4_RESEG_RUNS)
            win = os.environ.get('S02_HOLD_WINDOW', '60')               # default since 2026-11-29 (owner approved); '' = whole video
            old_env = {k_: os.environ.get(k_) for k_ in ('S4_RESEG_RUNS', 'S4_RESEG_PAD')}
            if win:
                n_ = len(view['frames'])
                os.environ['S4_RESEG_RUNS'] = ';'.join(f'{k},{min(n_ - 1, k + int(win))}' for k in revised['holdReprompts'])
                os.environ['S4_RESEG_PAD'] = os.environ.get('S02_HOLD_WINDOW_PAD', '15')
            try:
                for e in (0, 1):
                    timing['segment_hold'] += _run([PY['perception'], '-u', VIEWER / 'compute' / 's4_segment.py', '--prompts', prompts,
                                                    '--output', seg_dir, '--stage', 'sam', '--eye', str(e)], work / f'segment-hold-eye{e}.log')
            finally:
                for k_, v_ in old_env.items():
                    if v_ is None:
                        os.environ.pop(k_, None)
                    else:
                        os.environ[k_] = v_
    t2 = time.perf_counter()
    identity = choose_candidate(seg_dir, view, model)
    (seg_dir / 'identity.json').write_text(json.dumps(identity, default=float), encoding='utf8')
    timing['identity'] = time.perf_counter() - t2
    # Re-detection pass (only next to the drifted target mask, away from the hand); S4_REDETECT=0 -> stereo repair instead.
    revised = redetect_prompts(seg_dir, identity, prompts) if os.environ.get('S4_REDETECT', '1') == '1' else stereo_repair_prompts(seg_dir, identity)
    if revised is not None:
        (seg_dir / 'plan.json').write_text(json.dumps(revised), encoding='utf8')
        fixed = revised.get('redetections') or revised.get('stereoRepairs') or {}
        timing['segment_redetect'] = 0.
        for e in (0, 1):
            if fixed.get(str(e)):
                # Only the eye that received new prompts is re-segmented.
                timing['segment_redetect'] += _run([PY['perception'], '-u', VIEWER / 'compute' / 's4_segment.py', '--prompts', prompts,
                                                    '--output', seg_dir, '--stage', 'sam', '--eye', str(e)], work / f'segment-redetect-eye{e}.log')
    return seg_dir


def run(seg, work, check=lambda: None, window=None, base=None):
    """Full chain on one segment into `work` (a new directory). Returns (rows, extra, timing).

    base: the 02 layer-1 shared perception of this segment (s02_base.load_base: segmentation dir, depth cache, touch);
    with it the segmentation and depth are read, not recomputed. Without it (dev / old behaviour) they are computed here."""
    timing = {}
    t0 = time.perf_counter()
    view, model = load_view(seg, check)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=False)
    if base is None:
        seg_dir = perceive(seg, work, view, model, timing, check)
    else:
        seg_dir = Path(base['segmentationDir'])
        timing['base'] = 0.
    check()
    trk = work / 'track'
    cmd = [PY['fpose'], '-u', VIEWER / 'compute' / 's4_track.py', '--clip', seg, '--segmentation', seg_dir, '--output', trk]
    if window:
        cmd += ['--window', window]
    if base is not None and base.get('depthPath'):
        os.environ['S4_DEPTH_CACHE'] = str(base['depthPath'])
    try:
        timing['track'] = _run(cmd, work / 'track.log')
    finally:
        os.environ.pop('S4_DEPTH_CACHE', None)
    check()
    track = json.loads((trk / 'track.json').read_text(encoding='utf8'))
    if not any(r['valid'] for r in track['frames']):
        raise ValueError('no exposure passed the both-eye identity/image checks (target not confirmed)')
    gin, idx, hold, hold_info = graph_input(view, track, work, touch_path=(base or {}).get('touchPath'))
    gout = work / 'graph-output.npz'
    timing['graph'] = _run([PY['gtsam'], '-u', VIEWER / 'compute' / 's4_graph.py', '--input', gin, '--output', gout],
                           work / 'graph.log')
    g = np.load(gout, allow_pickle=False)
    meas_ok = hold_info.get('measValid')
    frames = {r['index']: r for r in track['frames']}
    t1 = time.perf_counter()
    rots = g['rots'] if 'rots' in g.files else None
    orient = [(g['axes'][k] if model.symmetry_axis is not None or rots is None else rots[k] @ model.R_align.T) for k in range(len(idx))]
    rv = reverify(view, model, seg_dir, idx, g['centers'], orient, frames)
    timing['reverify'] = time.perf_counter() - t1
    rows = []
    for k, i in enumerate(idx):
        r = frames[i]
        f = view['frames'][i]
        measured = bool(r['valid']) and bool(meas_ok[k])
        flag = rv[k]['flag']
        use_meas = measured and flag is not None
        c = np.asarray(r['center_reference_m']) if use_meas else g['centers'][k]
        a = np.asarray(r['axis_reference']) if use_meas else g['axes'][k]
        rot = (r.get('rotation_reference') if use_meas else
               (None if model.symmetry_axis is not None or rots is None else (rots[k] @ model.R_align.T).tolist()))
        inferred = None if measured else ('wrist_rigid_hold' if hold[k] else 'graph_interpolation')
        rows.append(dict(index=k, time_s=float(f['time_s']), valid=True, frame='recording_world',
                         left_device_ns=int(Path(f['images'][0]).stem), right_device_ns=int(Path(f['images'][1]).stem),
                         center_reference_m=[float(x) for x in c], axis_reference=[float(x) for x in a / np.linalg.norm(a)],
                         visual_update_accepted=measured, conditional_prediction=not measured, inferred_source=inferred,
                         identityState=r['identityState'], hypothesisId=r.get('hypothesisId'), mode=r.get('mode'),
                         positionQuality=r.get('positionQuality'), orientationQuality=r.get('orientationQuality'),
                         positionUncertaintyM=float(g['pos_sigma_m'][k]), orientationUncertaintyDeg=float(g['ori_sigma_deg'][k]),
                         rotation_reference=rot, axialRotationObservable=model.symmetry_axis is None,
                         axial_yaw_observable=model.symmetry_axis is None, fposeScore=r.get('fposeScore'),
                         iouAfterGraph=rv[k]['check']['iou'], coverageAfterGraph=rv[k]['check']['coverage'],
                         visibleFractionAfterGraph=rv[k]['check'].get('visibleModelFraction'),
                         reverifyFlag=flag, holdPhase=bool(hold[k]), lostReason=None if measured else r.get('reason'),
                         contactSites=hold_info['contactPerExposure'][k], holdSource=hold_info.get('holdSource')))
    add_confidence(rows, hold_info, track, idx)
    support = track.get('support') or {}
    consumes = None
    if base is not None and base.get('pointerSha256'):
        consumes = dict(object_perception_base=base['pointerSha256'])
        layer2 = layer2_support(seg)
        if layer2 is not None:
            # the table of the 02 layer-2 support method (same depth and rule); S4's own fit is kept for comparison
            consumes['scene_support_02_base'] = layer2['pointerSha256']
            support = dict(layer2["support"], supportDiagnostic=support)   # S4 own fit: diagnostic only (official: layer 2)
    rest_base = None
    if support.get('status') == 'complete':
        nr, off = np.asarray(support['normalReference']), support['offsetM']
        mk = [k for k, r in enumerate(rows) if r['visual_update_accepted']]
        # height of the 07 mesh's lowest point above the plane (object independent)
        b = [model.lowest_height(rows[k]['center_reference_m'], rows[k].get('rotation_reference') or rows[k]['axis_reference'], nr, off) * 100
             for k in mk]
        if len(b) >= 20:
            rest_base = dict(startCm=float(np.median(b[:10])), endCm=float(np.median(b[-10:])), supportSource=support['supportSource'])
            # A support under the object (layer 2 saw the object stand above the table): its top height is where the
            # fitted 07 mesh's lowest point rests (pose + model), not the visible depth points (biased high: the
            # object's bottom is hidden by the support / view angle). Keeps the layer-2 value as the upper bound.
            for phase, key in (('start', 'startCm'), ('end', 'endCm')):
                loc = (support.get('local') or {}).get(phase) or {}
                if loc.get('restsOn') == 'local' and rest_base[key] > 0:
                    loc.update(heightUpperBoundM=loc.get('heightAboveTableM'), heightAboveTableM=rest_base[key] / 100,
                               heightSource='S4 pose + 07 mesh lowest point at rest')
    hold_info = {k: v for k, v in hold_info.items() if k not in ('contactPerExposure', 'measValid')}
    no_cam = [int(i) for i, f in enumerate(view['frames']) if not (f.get('camera') or {}).get('valid')]
    warnings = ([f'{len(no_cam)} exposures without a 01 camera pose (no image measurement; pose from the graph, '
                 f'inferred_source camera_missing): {no_cam}'] if no_cam else [])
    for i in no_cam:
        if i < len(rows) and not rows[i]['visual_update_accepted']:
            rows[i]['inferred_source'] = 'camera_missing'
    extra = dict(warnings=warnings, consumes=consumes, contactSource=((base or {}).get('pointer') or {}).get('touch'), touchUsed=hold_info.get('touchUsed'), support=support, restBaseHeight=rest_base, identity=json.loads((seg_dir / 'identity.json').read_text(encoding='utf8')) if (seg_dir / 'identity.json').is_file() else None,
                 exposureSchema='ego-02-exposures-v2', holdPhases=hold_info,
                 graph=dict(errorBefore=float(g['error_before']), errorAfter=float(g['error_after']), factors=int(g['factors'])),
                 trackTiming=track['timing'], segmentationReport=str(seg_dir / 'segmentation.json'),
                 depthModel=track['depth'], counts=track['counts'], solverVersion='s4-track-v1: SAM2.1 video (cup/hand/distractors) + '
                 'FoundationStereo + FoundationPose (multi-hypothesis, own score, both-eye checks, identity state) + GTSAM graph + re-verification')
    timing['total'] = time.perf_counter() - t0
    return rows, extra, timing


EXPOSURE_SCHEMA_V2 = 'ego-02-exposures-v2'
V2_FIELDS = ('index', 'time_s', 'left_device_ns', 'right_device_ns', 'valid', 'center_reference_m', 'axis_reference',
             'visual_update_accepted', 'conditional_prediction', 'inferred_source', 'holdPhase', 'axial_yaw_observable', 'frame',
             # v2 additions
             'identityState', 'hypothesisId', 'positionQuality', 'orientationQuality', 'positionUncertaintyM',
             'orientationUncertaintyDeg', 'axialRotationObservable', 'reverifyFlag')


def publish(seg, rows, extra, timing, work):
    """Seg pointer for object_contact_s4_track (testing): exposures (ego-02-exposures-v2 = the frozen v1 fields
    + identity / quality / uncertainty), 30 Hz sidecar and pointer with the 02 contract fields."""
    import workflow_02_seg as w
    from workflow_segments import Segments
    from s02_seg_source import result_dir
    segment = Segments().resolve(seg)
    view = w.delivery(segment, {}, segment.session / 'calibration.json')
    if len(rows) != len(view['frames']):
        raise ValueError('S4 result does not cover the delivery exposures')
    missing = [f for f in V2_FIELDS if f not in rows[0]]
    if missing:
        raise ValueError('S4 rows lack v2 fields: ' + ', '.join(missing))
    out = Path(work) / 'published'
    out.mkdir(parents=True, exist_ok=True)
    w.write_pointer(view, METHOD, rows, out)          # writes exposures.json + object-30hz.json (no pointer for this id)
    exposures = out / 'exposures.json'
    doc = json.loads(exposures.read_text(encoding='utf8'))
    doc['schema'] = EXPOSURE_SCHEMA_V2
    doc['fields'] = list(V2_FIELDS)
    exposures.write_text(json.dumps(doc), encoding='utf8')
    sidecar = out / 'object-30hz.json'
    grid = json.loads(sidecar.read_text(encoding='utf8'))['frames']
    from s02_seg_source import page_url
    bases = set()

    def rel(q):
        url, b = page_url(q)
        bases.add(b)
        return url
    pointer = dict(schema='ego-02-seg-result-v1', status='complete', clip=seg, methodId=METHOD, outputHz=30,
                   exposureSchema=EXPOSURE_SCHEMA_V2, solverVersion=extra['solverVersion'], imageSource=view.get('imageSource'),
                   samplingIdentitySha256=view['samplingIdentitySha256'], deliverySha256=view['deliverySha256'],
                   deliverySource=view.get('source'), frame='recording_world', worldId=view.get('worldId'), units='m',
                   objectSidecarUrl=rel(sidecar), objectSidecarSha256=_sha(sidecar), v7ExposureUrl=rel(exposures),
                   v7ExposureSha256=_sha(exposures), sourceExposureFrames=len(rows), outputFrames=len(grid),
                   objectValidFrames=sum(bool(g['valid']) for g in grid), measuredExposures=sum(bool(r['visual_update_accepted']) for r in rows),
                   identityCounts={k: sum(r['identityState'] == k for r in rows) for k in ('tracked', 'lost', 'recovered')},
                   recordedObjectId=view['objectId'], holdPhases=extra.get('holdPhases'), graph=extra.get('graph'),
                   depthModel=extra.get('depthModel'), targetIdentity=extra.get('identity'), support=extra.get('support'),
                   restBaseHeight=extra.get('restBaseHeight'), confidenceCalibrated=False,
                   consumes=extra.get('consumes'), contactSource=extra.get('contactSource'), layer='tracking',
                   warnings=extra.get('warnings') or [],
                   **({'urlBase': 'dev'} if 'dev' in bases else {}),
                   timingSeconds={k: round(v, 1) for k, v in timing.items()}, handInput='01 wrists; contact port from layer 1 (03 hand03_touch_fast or 01 glove rule); no 03 hand fit',
                   runOptions=run_options())
    target = result_dir(seg) / POINTER
    tmp = target.with_suffix('.tmp')
    tmp.write_text(json.dumps(pointer, ensure_ascii=False, default=float), encoding='utf8')
    from s02_seg_source import replace_file
    replace_file(tmp, target)
    return target


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--clip', required=True)
    ap.add_argument('--work', required=True)
    ap.add_argument('--window')
    ap.add_argument('--publish', action='store_true')
    ap.add_argument('--method', default=METHOD, choices=sorted(VARIANTS))
    ap.add_argument('--base', choices=('auto', 'none'), default='none',
                    help='auto: read the current 02 layer-1 shared perception (s02_base) instead of segmenting here')
    a = ap.parse_args()
    globals().update(METHOD=a.method, POINTER=VARIANTS[a.method]['pointer'])
    TOUCH['use'] = VARIANTS[a.method]['touch']
    base = None
    if a.base == 'auto':
        from s02_base import load_base
        base = load_base(a.clip)
    rows, extra, timing = run(a.clip, a.work, window=a.window, base=base)
    Path(a.work, 'result.json').write_text(json.dumps(dict(rows=rows, extra=extra, timing=timing)), encoding='utf8')
    if a.publish:
        print(json.dumps(dict(pointer=str(publish(a.clip, rows, extra, timing, a.work)))), flush=True)
    print(json.dumps(dict(timing={k: round(v, 1) for k, v in timing.items()}, counts=extra['counts'],
                          graph=extra['graph'], flags=sum(r['reverifyFlag'] is not None for r in rows))))
