"""Explicit batches of independently bound existing viewer jobs.

Selections do not alter targets and no task is resumed across service restart.
Each batch uses the regular job queue and its finite resource contract.
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
import threading
import time
import uuid

from target_controls import RECOMPUTABLE, GENERIC_COMPARISONS
from batch_scheduler import Scheduler, selection_key
from pipeline_dependencies import ARTIFACT_METHODS, TRACKING_30HZ_STEPS, HAND_STEPS, expand_pipeline, refuse_dangling

def pin_abc_source(clip, selection):
    from source04_upstream import VIEW, TRACKING_30HZ, batch_tracking_grid
    grid=batch_tracking_grid(clip,selection)
    method=selection['tracking']
    if method!='object_contact_v6_fused':
        folder=_data_root.viewer_data().parent/'viewer/computed'/clip
        baseline=json.loads((folder/TRACKING_30HZ['object_contact_v6_fused']).read_text('utf8'))
        selected=json.loads((folder/TRACKING_30HZ[method]).read_text('utf8'))
        for key, baseline_key in [('targetRevision','targetRevision'), ('samplingIdentitySha256','samplingIdentitySha256'),
                                  ('v6ObjectSidecarSha256','objectSidecarSha256'), ('v6ObjectBundleSha256','objectBundleSha256')]:
            if selected.get(key)!=baseline.get(baseline_key):
                raise ValueError(f'{clip} 所选 02 轨迹的目标版本或公共采样已过期，请在 02 重新计算该方法。')
    return grid


MAX_CLIPS = 256
MAX_METHODS = 11
MAX_PIPELINE_METHODS = 16
BATCH_CLIP_LIMIT = 10
SOURCE30_PARALLELISM = BATCH_CLIP_LIMIT
V7_BATCH_PARALLELISM = BATCH_CLIP_LIMIT
PROFILE_CHOICES = {'per_clip', 'white_cup_1', 'white_cup_2'}
RETARGET_TRACKS = {'object_v5_posterior', 'object_v5_forward'}
ROBOT_METHODS = {'robot_direction', 'robot_topo', 'robot_topo_emf'}
TERMINAL = {'complete', 'failed', 'needs_input', 'cancelled'}
INPUT_METHOD = 'pipeline_recording_inputs'
PERCEPTION_METHOD = 'pipeline_recording_perception'
PERCEPTION_GRACE_S = 120.      # the child enforces the method's own limit; this only catches a hung child
PERCEPTION_CHILD = Path(__file__).with_name('recorded_perception_child.py')
# Registered segments dispatch from the method registry (segRunner / segDependsOn / timeoutS):
#   segRunner 'run_segment'    -> 02: workflow_02_seg.run_segment in a child process (its own RUN_ORDER);
#   segRunner 'hand03_segment' -> 03: workflow_03_seg through the recording-perception step.
# A method without a segRunner is not dispatched on registered segments.
SEG02_METHOD = 'pipeline_segment_02'
REMOTE_CLIP_LIMIT = 6          # remote: one segment per idle 5090 (8 cards, some used by others)
REMOTE_MIN_LIMIT_S = 3600      # remote rows include the upload of a recording the first time
SEG02_LOCK = threading.Lock()
DEFAULT_TIMEOUT_S = 180
NOT_WIRED = '执行器未接入 seg'
HAND03_EXPECTED_S = 60
NO_RUNNER = '注册表未声明登记片段执行器（segRunner）'


def _tracking_row(method):
    from workflow_method_registry import canonical, nodes
    return nodes()['tracking']['methods'].get(canonical('tracking', method), {}) or {}


def seg02_supported(tracking):
    """A 02 method runs on a registered segment when its registry row declares segRunner 'run_segment'."""
    return _tracking_row(tracking).get('segRunner') == 'run_segment'


SEG_REQUIRES_LABEL = {('skeleton', 'hand03_touch_fast'): '03 触觉快速（hand03_touch_fast）'}


def seg02_requirements_missing(methods, seg_key, computed_root=None):
    """Why the 02 chain cannot start on this segment yet (another node's result it declares in segRequires is not
    complete), or None. Only refuses: the user runs the other node's step (no automatic relay)."""
    from workflow_method_registry import segment_requirements_missing
    root = Path(computed_root) if computed_root else Path(__file__).resolve().parents[1] / 'computed'
    missing = segment_requirements_missing(methods, root / seg_key)
    if not missing:
        return None
    names = list(dict.fromkeys(SEG_REQUIRES_LABEL.get((req['node'], req['method']), f"{req['node']} / {req['method']}")
                               for _, req, _ in missing))
    return '先计算' + '、'.join(names)


def seg02_methods(tracking):
    """The run_segment methods for one selected 02 tracking method: every method it needs through registry
    segDependsOn, followed transitively (e.g. S4 + touch v3 -> S4 + touch -> 02 shared perception base and support
    base), then itself. run_segment orders them by its own RUN_ORDER and reuses the ones that are current."""
    seen, order = set(), []

    def visit(method, path):
        if method in path:
            raise ValueError('注册表 segDependsOn 有循环：' + ' → '.join(path + (method,)))
        if method in seen:
            return
        seen.add(method)
        for dep in _tracking_row(method).get('segDependsOn') or []:
            visit(dep, path + (method,))
        order.append(method)

    visit(tracking, ())
    # 2026-11-30: evidence-role rows (object_evidence_02: rest check, per-exposure evidence) whose segDependsOn are
    # all already in the chain run with it -- no dependency edge onto the tracker (neither goes stale when the other
    # changes), no extra layer to compute. Without this the evidence layer ran only when selected itself.
    from workflow_method_registry import nodes
    for method, row in nodes()['tracking']['methods'].items():
        deps = (row or {}).get('segDependsOn') or []
        if ((row or {}).get('role') == 'evidence' and not row.get('hidden') and method not in seen
                and row.get('segRunner') == 'run_segment' and deps and all(d in seen for d in deps)):
            seen.add(method)
            order.append(method)
    return tuple(order)


def method_ram_gb(method, node='tracking'):
    """The registry row's ramGb (peak resident RAM of one row, GB), else 0 (undeclared)."""
    if node == 'tracking':
        row = _tracking_row(method)
    else:
        from workflow_method_registry import nodes
        row = (nodes().get(node) or {}).get('methods', {}).get(method) or {}
    value = row.get('ramGb')
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else 0.0


# Child-process rows whose methods declare no ramGb count this much (GB): a Python child with the 02/03 imports
# commits ~1-1.6 GB before computing (measured 2026-11-29). 0 let 16 children start at once and exhaust commit.
DEFAULT_CHILD_RAM_GB = float(os.environ.get('EGO_DEFAULT_CHILD_RAM_GB') or 2.0)


def method_row(method, node='tracking'):
    if node == 'tracking':
        return _tracking_row(method)
    from workflow_method_registry import nodes
    return (nodes().get(node) or {}).get('methods', {}).get(method) or {}


def group_methods(item, clips, todo=None):
    """{(node, method)} a segment group runs: a pipeline_segment_02 row counts the methods of its run_segment plan,
    or with todo ({clip: methods}) only the methods that will compute there (current / rebindable layers are
    reused by run_segment, so they take no RAM and no method slot)."""
    wanted, methods = set(clips), set()
    plan = item.get('pipeline') or {}
    selection = plan.get('selection') or {}
    for row in item.get('entries') or []:
        if row.get('clip') not in wanted:
            continue
        if row.get('methodId') == SEG02_METHOD:
            planned = todo.get(row['clip']) if todo is not None and row['clip'] in todo else None
            methods.update(('tracking', m) for m in (seg02_methods(selection.get('tracking')) if planned is None
                                                     else planned))
        elif row.get('methodId') == PERCEPTION_METHOD and plan.get('stage') in ('tracking', 'skeleton'):
            methods.add((plan['stage'], selection.get(plan['stage'])))
        elif row.get('methodId'):
            methods.add(('tracking', row['methodId']))
    return methods


def group_limits(item, clips, todo=None):
    """({method: maxConcurrent}, rampS or None) of a segment group's methods (registry maxConcurrent / rampS).
    A run_segment group counts as running each of its methods for its whole run (coarse: 02 runs them in turn)."""
    try:
        rows = [(m, method_row(m, node)) for node, m in group_methods(item, clips, todo) if m]
    except (OSError, ValueError, KeyError, TypeError):
        return {}, None
    limits = {m: r['maxConcurrent'] for m, r in rows if type(r.get('maxConcurrent')) is int and r['maxConcurrent'] >= 1}
    ramps = [float(r['rampS']) for _, r in rows
             if isinstance(r.get('rampS'), (int, float)) and not isinstance(r.get('rampS'), bool) and r['rampS'] > 0]
    return limits, (max(ramps) if ramps else None)


def group_needs(item, clips, todo=None):
    """Scheduler admission of a group: dict(ram_gb, commit_gb, limits, ramp_s) for the methods it will run."""
    limits, ramp = group_limits(item, clips, todo)
    return dict(ram_gb=group_ram_gb(item, clips, todo), commit_gb=group_commit_gb(item, clips, todo),
                limits=limits, ramp_s=ramp)


def method_commit_gb(method, node='tracking'):
    """The registry row's commitGb, else 0 (undeclared)."""
    value = method_row(method, node).get('commitGb')
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else 0.0


# Child-process rows count committed memory: a declared commitGb, else max(ramGb x CHILD_COMMIT_FACTOR, default).
# Measured 2026-11-30 (009 auto-03): 02 base chain 5.6 GB resident / 15.5 GB committed, evidence 1.0 / 3.2.
CHILD_COMMIT_FACTOR = 2.0


def group_commit_gb(item, clips, todo=None):
    """Committed memory a segment group declares: the largest over its methods (not a sum: a group runs its rows /
    run_segment methods one after another). Undeclared commitGb: ramGb, or for child-process rows
    max(ramGb x CHILD_COMMIT_FACTOR, DEFAULT_CHILD_RAM_GB x CHILD_COMMIT_FACTOR)."""
    wanted = set(clips)
    children = any(row.get('clip') in wanted and row.get('methodId') in (SEG02_METHOD, PERCEPTION_METHOD)
                   for row in item.get('entries') or [])
    try:
        values = []
        for node, m in group_methods(item, clips, todo):
            if not m:
                continue
            declared, ram = method_commit_gb(m, node), method_ram_gb(m, node)
            values.append(declared or (max(ram * CHILD_COMMIT_FACTOR, DEFAULT_CHILD_RAM_GB * CHILD_COMMIT_FACTOR)
                                       if children else ram))
        found = max(values, default=0.0)
        return found if found > 0 or not children else DEFAULT_CHILD_RAM_GB * CHILD_COMMIT_FACTOR
    except (OSError, ValueError, KeyError, TypeError):
        return 0.0


def group_ram_gb(item, clips, todo=None):
    """RAM a segment group declares: the largest ramGb over its rows' methods (not a sum); a pipeline_segment_02 row
    counts the methods of its run_segment plan, or with todo only those that will compute."""
    wanted = set(clips)
    children = any(row.get('clip') in wanted and row.get('methodId') in (SEG02_METHOD, PERCEPTION_METHOD)
                   for row in item.get('entries') or [])
    try:
        methods = group_methods(item, clips, todo)
        declared = max((method_ram_gb(m, node) for node, m in methods if m), default=0.0)
        return declared if declared > 0 or not children else DEFAULT_CHILD_RAM_GB
    except (OSError, ValueError, KeyError, TypeError):
        return 0.0


def seg02_gpu_request(methods):
    """GPU admission for one run_segment job (compute/gpu_budget.py, shared with the methods' own stage leases).

    None  -> no batch-level lease: every method declares gpuStages and leases its stages itself;
    float -> lease that many GB for the whole job (largest declared gpuMemoryGb, run_segment runs them in turn);
    'exclusive' -> a method declares nothing: the whole GPU, the old one-at-a-time behaviour.
    """
    # resource 'cpu' methods need no GPU admission (e.g. S4 + touch v3 reading the S4 result)
    rows = [r for r in (_tracking_row(m) for m in methods) if r.get('resource') != 'cpu']
    if not rows or all(r.get('gpuStages') for r in rows):
        return None
    if all(r.get('gpuStages') or isinstance(r.get('gpuMemoryGb'), (int, float)) for r in rows):
        return float(max(r.get('gpuMemoryGb') or max(r['gpuStages'].values()) for r in rows))
    return 'exclusive'


def child_env():
    """Environment of a batch child process (02 run_segment, recorded perception / 03): its group already holds a RAM
    lease for the row (batch_scheduler), so stages inside must not take another one (EGO_RAM_HELD=1)."""
    return dict(os.environ, EGO_RAM_HELD='1')


def gpu_waiting(segment_key):
    """True when a live GPU budget request of this segment is waiting (compute/gpu_budget waiting file; read only)."""
    try:
        import sys as _sys
        compute = str(Path(__file__).resolve().parents[1] / 'compute')
        if compute not in _sys.path:
            _sys.path.insert(0, compute)
        import gpu_budget
        _, waiting_file, _ = gpu_budget._files(None)
        return any(segment_key in str(w.get('owner') or '') and gpu_budget._alive(w.get('pid'))
                   for w in gpu_budget._read(waiting_file))
    except Exception:          # display only: never let the GPU bookkeeping break a running job
        return False


GPU_OOM_SIGNS = ('out of memory', 'GiB is free', 'GiB allowed', 'CUBLAS_STATUS_ALLOC_FAILED', 'CUDA error: out of memory')


def method_typical_s(method):
    """Typical run time of one 02 method: registry typicalS, else ~1/3 of its time limit (1/10 for CPU methods)."""
    row = _tracking_row(method)
    value = row.get('typicalS')
    if isinstance(value, (int, float)) and value > 0:
        return float(value)
    return method_timeout_s(method) * (0.1 if row.get('resource') == 'cpu' else 0.35)


def seg02_states(segment_key, methods, timeout_s=60):
    """{method: state} from 02's own read-only rule (workflow_02_seg.pointer_state(write=False) plus run_segment's
    shared-base check), run in a child process (seg02_plan_states.py) so a 02 code error cannot break 8796;
    None when it fails."""
    workspace = Path(__file__).resolve().parents[4]
    try:
        done = subprocess.run([sys.executable, '-B', str(Path(__file__).with_name('seg02_plan_states.py')),
                               str(workspace / 'scripts'), segment_key, *methods], cwd=str(workspace),
                              capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=timeout_s,
                              creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        line = next((l for l in reversed(done.stdout.splitlines()) if l.startswith('SEG02-STATES ')), None)
        states = json.loads(line[len('SEG02-STATES '):]) if line else None
        return states if isinstance(states, dict) and all(m in states for m in methods) else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _timing_total(path):
    """Compute seconds a result pointer recorded (timingSeconds.total, else the sum of its stages), or None."""
    try:
        timing = json.loads(Path(path).read_text(encoding='utf-8')).get('timingSeconds')
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(timing, dict):
        return None
    if isinstance(timing.get('total'), (int, float)):
        return float(timing['total'])
    values = [float(v) for v in timing.values() if isinstance(v, (int, float))]
    return sum(values) if values else None


def method_history_s(segment_key, method):
    """Historical compute time of one 02 method: this segment's last recorded timing, else the median over other
    segments, else the registry estimate (method_typical_s)."""
    try:
        from workflow_method_registry import segment_pointer
        name = segment_pointer('tracking', method)
    except (ImportError, OSError, ValueError, KeyError):
        name = None
    if name:
        computed = Path(__file__).resolve().parents[1] / 'computed'
        own = _timing_total(computed / segment_key / name)
        if own:
            return own
        others = sorted(t for t in (_timing_total(p) for p in computed.glob('seg-*/' + name)) if t)
        if others:
            return others[len(others) // 2]
    return method_typical_s(method)


def seg02_expected(segment_key, methods, states=None):
    """(expected compute seconds, methods that will compute) for one run_segment job; current and rebindable results
    are reused. Waiting for GPU / RAM is not included (rows record it separately: gpuWaitS, poolWaitS)."""
    states = seg02_states(segment_key, methods) if states is None else states
    if states is None:
        todo = list(methods)                       # the 02 rule could not be read: plan a full recompute
    else:
        todo = []
        for method in methods:          # dependency order (seg02_methods)
            if todo or states.get(method) not in ('current', 'rebindable'):
                # Something this method builds on recomputes, so run_segment recomputes it too.
                todo.append(method)
    return (sum(method_history_s(segment_key, m) for m in todo) if todo else 5.0), todo


def method_timeout_s(method):
    """Per-method time limit: the registry row's timeoutS, else 180 s."""
    value = _tracking_row(method).get('timeoutS')
    return float(value) if isinstance(value, (int, float)) and value > 0 else float(DEFAULT_TIMEOUT_S)
CONFIG_METHODS = {'pipeline_object_config', 'pipeline_scene_config'}
EXPORT_METHOD = 'pipeline_bound_export'


def _gpu_bound(row):
    """A 02 row whose remaining work includes a GPU method: such rows share one GPU and effectively run in turn."""
    if row.get('methodId') != SEG02_METHOD:
        return False
    methods = row.get('willCompute', row.get('seg02Methods') or [])
    return any(_tracking_row(m).get('resource') != 'cpu' for m in methods)


def batch_estimate(item, rows, now):
    """Rough, time-based progress of a batch.

    Each row has expected seconds (02: the methods that will really compute, 03: a fixed estimate, 04 ABC: its
    stage weights); finished rows count with the time they took. 02 rows that still need the GPU share one device,
    so their work is treated as done one after another since the batch started (elapsed counts once, not per row);
    other running rows advance with their own elapsed time (capped at 95 % until done) or reported progress."""
    def expected(row):
        if isinstance(row.get('expectedSeconds'), (int, float)):
            return float(row['expectedSeconds'])
        if row.get('abcStageWeights'):
            return float(sum(row['abcStageWeights'].values()))
        if row.get('methodId') == SEG02_METHOD:
            return float(sum(method_typical_s(m) for m in row.get('seg02Methods') or []) or 60)
        if row.get('methodId') == PERCEPTION_METHOD:
            return float(HAND03_EXPECTED_S)
        return 120.
    total = done = 0.
    remaining_running, queued, running, gpu_work = [], 0., 0, 0.
    gpu_finished = []
    for row in rows:
        e = max(1., expected(row))
        started = row.get('startedAt') if isinstance(row.get('startedAt'), (int, float)) else None
        elapsed = max(0., (row.get('finishedAt') or now) - started) if started else 0.
        if row['status'] not in TERMINAL:
            elapsed = max(0., elapsed - float(row.get('gpuWaitS') or 0.))      # waiting for the GPU is not compute
        row['expectedSeconds'] = round(e)
        if started is not None:
            row['elapsedSeconds'] = round(elapsed)
        if row['status'] in TERMINAL:
            # A finished row counts with the time it really took (reused results finish in seconds); without a
            # recorded end time it counts with its estimate.
            took = elapsed if started and row.get('finishedAt') else e
            total += max(took, 1.)
            done += max(took, 1.)
            if row.get('methodId') == SEG02_METHOD and row.get('finishedAt'):
                gpu_finished.append(row['finishedAt'])
            continue
        total += e
        if _gpu_bound(row):
            gpu_work += e
            row['progressSource'] = 'gpu_shared'
            if started is not None:
                running += 1
            continue
        if started is None:
            queued += e
            row['progressSource'] = 'queued'
            continue
        running += 1
        reported = max(0., min(100., float(row.get('progress') or 0))) / 100.
        if ((row.get('abcCurrentStep') or {}).get('progressPhase') or row.get('progressPhase')) == 'waiting_for_gpu':
            # Waiting for the GPU is not progress: keep what the row reported, do not advance by time.
            row['progressSource'] = 'waiting_gpu'
            row['estimatedProgress'] = round(100 * reported, 1)
            done += e * reported
            remaining_running.append(e * (1 - reported))
            continue
        by_time = min(.95, elapsed / e)
        fraction = max(reported, by_time)
        row['progressSource'] = 'reported' if reported >= by_time and reported > 0 else 'time'
        row['estimatedProgress'] = round(100 * fraction, 1)
        done += e * fraction
        remaining_running.append(max(e * (1 - fraction), e - elapsed if elapsed < e else e * .05))
    starts = [r['startedAt'] for r in rows if isinstance(r.get('startedAt'), (int, float))]
    gpu_remaining = 0.
    if gpu_work:
        # The GPU has been working on these rows since the batch started (or since the last 02 row finished).
        reference = max([item.get('startedAt') or (min(starts) if starts else now)] + gpu_finished)
        worked = max(0., now - reference)
        done += min(worked, .95 * gpu_work)
        gpu_remaining = max(gpu_work - worked, .05 * gpu_work)
    finished = all(r['status'] in TERMINAL for r in rows)
    lanes = max(1, running)
    remaining = 0. if finished else max([gpu_remaining] + remaining_running) + queued / lanes
    over = gpu_work and gpu_remaining <= .05 * gpu_work + 1
    return dict(progressPct=round(100. * done / total, 1) if total else None, expectedTotalSeconds=round(total),
                elapsedSeconds=round(((max(r.get('finishedAt') or 0 for r in rows) if finished else now) - min(starts))) if starts else 0,
                remainingSeconds=round(remaining), running=running, gpuSharedSeconds=round(gpu_work),
                overEstimate=bool(over and not finished),
                basis='按各项预计时长与已用时间估算：02 需要 GPU 的项共用一块 GPU、按先后计；其余按各自用时；'
                      '已复用结果的项按实际用时')


def segment_plan(plan, segment):
    """The plan for one segment; a plan whose steps depend on a step it does not contain is refused (missing_input)."""
    if segment.legacy and plan.get('capability') == 'missing_input':
        return dict(plan, segment=segment.identity())
    planned = _segment_plan({k: v for k, v in plan.items() if k not in ('capability', 'reason', 'danglingDependencies')},
                            segment)
    return refuse_dangling(planned)


def _segment_plan(plan, segment):
    stage = plan['stage']
    if not segment.legacy:
        from workflow_segments import publication_block

        if stage != 'input' and (reason := publication_block(segment)):
            return dict(plan, segment=segment.identity(), capability='missing_input', reason=reason)
        # Registered segments run only methods on the 01 delivery 30 Hz grid; legacy methods are old-clip only.
        from workflow_method_registry import segment_method_block
        blocked = segment_method_block(stage, plan['selection'])
        if blocked:
            return dict(plan, segment=segment.identity(), capability='missing_input', reason=blocked)
    imported = segment.row.get('recording_format') == 'touchscale_rgbd'
    if imported and stage not in {'input','source_physics','objects','scene','output'}:
        allowed = {'tracking':'object_rgbd_mesh','skeleton':'human_rgbd_landmarks'}
        if allowed.get(stage) is None or plan['selection'].get(stage)!=allowed[stage]:
            return dict(plan,segment=segment.identity(),capability='missing_input',
                        reason='该导入录制支持自己的 RGB-D 物体追踪和视觉手型入口。')
    if stage == 'source_physics' and plan['selection'].get('sourceMethod') == 'source04_abc':
        from source04_upstream import selected_manifest
        from source04_seg_source import is_segment, batch_gate
        try:
            if is_segment(segment.key):
                grid = batch_gate(segment.key, plan['selection'])
            else:
                selected_manifest(segment.key, require_30hz=True)
                grid = pin_abc_source(segment.key, plan['selection'])
        except (KeyError, ValueError, OSError) as error:
            return dict(plan, segment=segment.identity(), capability='missing_input', reason=str(error))
        return dict(plan, segment=segment.identity(), capability='available', trackingGridSha256=grid)
    if not imported and plan.get('executionKind') == 'imported_rgbd':
        return dict(plan,segment=segment.identity(),capability='missing_input',
                    reason='导入的 RGB-D 方法需要相匹配的录制格式。')
    supported = stage == 'input' or (
        not segment.legacy and stage == 'skeleton' and plan['selection'].get('skeleton','human_sdk') == 'human_sdk')
    if supported:
        step = dict(methodId=INPUT_METHOD, dependsOn=[], automaticDependency=False,
                    packageIds=['recording_inputs'], packageLabel='录制片段证据')
        return dict(plan, steps=[step], requestedMethods=[INPUT_METHOD],
                    segment=segment.identity(), capability='available')
    tracking = plan['selection'].get('tracking')
    if not segment.legacy and not imported and stage == 'tracking' and seg02_supported(tracking):
        methods = seg02_methods(tracking)
        step = dict(methodId=SEG02_METHOD, dependsOn=[], automaticDependency=False, seg02Methods=list(methods),
                    timeoutS=sum(method_timeout_s(m) for m in methods),
                    packageIds=['recording_inputs'], packageLabel='02 段感知')
        blocked = seg02_requirements_missing(methods, segment.key)
        if blocked:   # the 02 row is shown as needs_input; the 03 step is never added (no automatic relay)
            return dict(plan, steps=[step], requestedMethods=[SEG02_METHOD], segment=segment.identity(),
                        capability='missing_input', reason=blocked)
        return dict(plan, steps=[step], requestedMethods=[SEG02_METHOD],
                    segment=segment.identity(), capability='available')
    if not segment.legacy and not imported and stage in {'tracking', 'skeleton'}:
        from workflow_method_registry import segment_runner
        method = plan['selection'].get(stage)
        if stage == 'tracking' or segment_runner('skeleton', method) != 'hand03_segment':
            return dict(plan, segment=segment.identity(), capability='missing_input',
                        reason=f'{NO_RUNNER}：{method}')
    if not segment.legacy and stage in {'tracking', 'skeleton'}:
        step = dict(methodId=PERCEPTION_METHOD, dependsOn=[], automaticDependency=False,
                    packageIds=['recording_inputs'], packageLabel='同录制感知')
        return dict(plan, steps=[step], requestedMethods=[PERCEPTION_METHOD],
                    segment=segment.identity(), capability='available')
    if plan.get('reuseSource04'):
        return dict(plan, segment=segment.identity(), capability='available')
    if stage in {'objects','scene'}:
        return dict(plan, segment=segment.identity(), capability='configuration')
    if stage == 'output':
        return dict(plan, segment=segment.identity(), capability='export')
    if not segment.legacy:
        return dict(plan, segment=segment.identity(), capability='missing_input',
                    reason='此录制尚未生成当前方法所需的配准、追踪或物理输入。')
    return dict(plan, segment=segment.identity(), capability='available')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def save(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    try:
        for attempt in range(3):
            try:os.replace(tmp,path);return
            except PermissionError:
                if attempt==2:raise
                time.sleep(.05*(attempt+1))
    finally:
        if tmp.exists():tmp.unlink()


class BatchManager:
    def __init__(self, app):
        self.app=app;self.root=app.state_root/'_batches';self.root.mkdir(parents=True,exist_ok=True)
        self.lock=threading.RLock();self.batches={}
        # One ready pool for all batches (batch_scheduler): per-segment order, CPU slots, GPU via gpu_budget.
        self.scheduler=Scheduler()
        # Never restart a previously interrupted batch; its individual source
        # results remain available through the normal job/cache interfaces.
        for path in self.root.glob('*/batch.json'):
            try:
                item=json.loads(path.read_text(encoding='utf-8-sig'))
                if item.get('status') in ('queued','running'):
                    for row in item.get('entries',[]):
                        if row.get('artifactPid') and row.get('status')=='running':
                            import ctypes
                            if os.name=='nt':
                                ctypes.windll.kernel32.OpenProcess.restype=ctypes.c_void_p
                                ctypes.windll.kernel32.CloseHandle.argtypes=[ctypes.c_void_p]
                            handle=ctypes.windll.kernel32.OpenProcess(0x1000,False,int(row['artifactPid'])) if os.name=='nt' else None
                            if handle:
                                ctypes.windll.kernel32.CloseHandle(handle)
                                raise RuntimeError('An earlier pipeline worker needs process reconciliation; batch will not resume')
                    item['status']='interrupted';item['message']='服务重启后批次未自动继续；请检查后重新提交。'
                    for row in item.get('entries',[]):
                        if row.get('status') not in TERMINAL:row.update(status='cancelled',message='服务重启，未继续此批次。')
                    item['finishedAt']=time.time();save(path,item)
                if item.get('id')==path.parent.name:self.batches[item['id']]=item
            except (ValueError,OSError,TypeError):
                continue

    def persist(self, item):
        with self.lock:
            save(self.root/item['id']/'batch.json',item)

    def target(self, clip):
        selected=self.app.targets.current(clip)
        snap=selected.get('objectProfileSnapshot') if selected else None
        declared=selected.get('objectProfileId') if selected else None
        if declared is not None and (not isinstance(snap,dict) or snap.get('object_id')!=declared):
            raise ValueError('Saved object profile identity is missing or inconsistent')
        return dict(targetRevision=selected['revision'] if selected else 'default',
                    objectProfileId=snap.get('object_id','white_cup_2') if isinstance(snap,dict) else 'white_cup_2',
                    targetSpecSha256=sha(selected['specPath']) if selected else None)

    def _build_rows(self, clips, pipeline, methods, profile, track, references):
        """Plan every clip of a batch now (inputs, segment plans, 04 pins). Queued batches plan again when they
        start, so a batch waiting behind 02/03 sees their new results."""
        entries = self.app.segments.items() if references is not None else None
        rows=[]
        registry = getattr(self.app, 'segments', None)
        entries = entries if entries is not None else (registry.items() if registry else None)
        for clip in clips:
            segment = next((entry for entry in entries if entry.key == clip), None) if entries is not None else None
            if registry and references is None and segment:
                segment = registry.resolve(clip, entries)
            planned = segment_plan(pipeline, segment) if pipeline and segment else pipeline
            try:
                identity = (self.target(clip) if clip in self.app.allowed and (segment is None or segment.legacy)
                            else {} if segment and planned and planned.get('capability') in {'available', 'configuration', 'export'}
                            else None)
            except (ValueError,OSError,TypeError,KeyError) as error:identity={'error':str(error)}
            clip_methods = planned['requestedMethods'] if planned else methods
            for method in clip_methods:
                row=dict(clip=clip,methodId=method,status='queued',progress=0,
                         sessionId=segment.recording_id if segment else None)
                if segment:
                    row['segment'] = segment.identity()
                if pipeline:
                    declaration=next(s for s in planned['steps'] if s['methodId']==method)
                    row.update(dependsOn=declaration['dependsOn'],automaticDependency=declaration['automaticDependency'],packageIds=declaration.get('packageIds',[]),packageLabel=declaration.get('packageLabel'))
                if method in ROBOT_METHODS:row['retargetTrackId']=track
                if planned and planned.get('capability') == 'missing_input':
                    row.update(status='needs_input',message=planned['reason'])
                elif identity is None:
                    row.update(status='needs_input',message='此录制或片段尚未接入批量计算；不会借用其他会话数据。')
                elif 'error' in identity:
                    row.update(status='needs_input',message='无法读取该片段自己的目标配置：'+identity['error'])
                else:
                    row.update(identity)
                    if (profile!='per_clip' and identity.get('objectProfileId')!=profile
                            and not (planned and planned['stage'] in {'input','skeleton'})):
                        row.update(status='needs_input',message='该片段已保存的物体模型与批量选择不一致；请逐片段确认目标和模型。')
                    elif method=='robot_topo_emf' and track!='object_v5_posterior':
                        row.update(status='needs_input',message='EMF派生重定向目前只支持v5离线轨迹，未计算前向轨迹版本。')
                if method=='pipeline_source_physics' and pipeline and pipeline['selection'].get('sourceMethod')=='source04_abc':
                    row['sourceMethod']='source04_abc'
                    if row['status']=='queued':
                        try:
                            row['trackingGridSha256']=planned.get('trackingGridSha256') or pin_abc_source(clip,pipeline['selection'])
                        except (OSError,ValueError,KeyError) as exc:
                            row.update(status='needs_input',message=str(exc))
                rows.append(row)
        return rows

    def create(self, body):
        pipeline=expand_pipeline(body) if body.get('pipeline') is not None else None
        references = body.get('segments')
        entries = None
        if references is not None:
            if not isinstance(references, list) or not 1 <= len(references) <= MAX_CLIPS:
                raise ValueError('Select valid recording segments')
            entries = self.app.segments.items()
            keys = []
            for ref in references:
                if isinstance(ref, str) and ':' in ref:
                    # Historical picker can include unregistered rows. Preserve their
                    # identity and mark only these rows unavailable when building the batch.
                    recording, _, name = ref.partition(':')
                    if not recording or not name or len(ref) > 128:
                        raise ValueError('Invalid recording segment identity')
                    if any(seg.recording_id == recording and seg.segment_id == name for seg in entries):
                        raise ValueError('Registered segments require their canonical identity')
                    keys.append(ref)
                else:
                    keys.append(self.app.segments.resolve(ref, entries).key)
            if body.get('clips', keys) != keys:
                raise ValueError('Batch clip list disagrees with segment identities')
            body = dict(body, clips=keys)
        if pipeline:
            if pipeline['stage'] == 'input':
                pipeline = dict(pipeline, requestedMethods=[INPUT_METHOD])
            body=dict(body,methodIds=pipeline['requestedMethods'],retargetTrackId=pipeline['retargetTrackId'])
        clips=body.get('clips');methods=body.get('methodIds');profile=body.get('objectProfileId','per_clip')
        track=body.get('retargetTrackId','object_v5_posterior')
        if (not isinstance(clips,list) or not clips or len(clips)>MAX_CLIPS or
            any(not isinstance(x,str) or not x or len(x)>128 for x in clips)):
            raise ValueError('Choose 1–256 recording segments with valid IDs')
        if (not isinstance(methods,list) or not methods or len(methods)>(MAX_PIPELINE_METHODS if pipeline else MAX_METHODS) or
            any(not isinstance(x,str) or x not in (RECOMPUTABLE|ARTIFACT_METHODS|TRACKING_30HZ_STEPS.keys()|HAND_STEPS.keys()|{INPUT_METHOD, PERCEPTION_METHOD, SEG02_METHOD, EXPORT_METHOD}|CONFIG_METHODS if pipeline else RECOMPUTABLE) for x in methods)):
            raise ValueError('Choose a valid set of supported executable methods')
        if profile not in PROFILE_CHOICES:raise ValueError('Unsupported batch object profile')
        if track not in RETARGET_TRACKS and not pipeline:raise ValueError('该物体轨迹尚不能作为机械手重定向输入。')
        clips=list(dict.fromkeys(clips));methods=list(dict.fromkeys(methods))
        # Produce v5 first when explicitly selected; do not infer extra work.
        priority={'object_v5_posterior':0,'object_v5_forward':1,
                  **{mid:3 for mid in GENERIC_COMPARISONS},'human_emf':4,
                  'robot_direction':5,'robot_topo':6,'robot_topo_emf':7}
        if not pipeline:methods=sorted(methods,key=lambda mid:priority.get(mid,7))
        with self.lock:
            # Every batch joins the global ready pool at once; its segment groups wait only for earlier work on the
            # same segment and for a free CPU slot (batch_scheduler), not for other batches.
            ahead = [x for x in self.batches.values() if x.get('status') in ('queued', 'running')]
            rows = self._build_rows(clips, pipeline, methods, profile, track, references)
            force = body.get('force') is True
            if pipeline and not force:
                # Segments whose result is already current (same method, same inputs) are not computed again.
                now = time.time()
                for row in rows:
                    if row['status'] in TERMINAL:
                        continue
                    state = self.row_freshness(pipeline, row)
                    if state == 'current':
                        row.update(status='complete', progress=100, skippedCurrent=True, cached=True, finishedAt=now,
                                   message='已是最新，跳过')
                    elif state == 'rebound':
                        row.update(status='complete', progress=100, skippedCurrent=True, rebound=True, finishedAt=now,
                                   message='已重新绑定到当前交付（输入没变），未重算')
            ident=uuid.uuid4().hex[:16]
            item=dict(id=ident,status='queued',createdAt=time.time(),requestedProfileId=profile,retargetTrackId=track,
                      clips=clips,methodIds=list(dict.fromkeys(row['methodId'] for row in rows)),entries=rows,totalEntries=len(rows),
                      cancelRequested=False,message='批次已建立；逐项使用各片段自己的目标与模型。')
            # '发到远端' (2026-12-02): 02 / 03 segment work runs on idle remote GPUs (scripts/remote_compute.py);
            # results come back through the same pointer checks. Only the default methods are released remotely.
            item['target']='remote' if body.get('target')=='remote' else 'local'
            if pipeline:
                item['pipeline']=pipeline
                item['clipConcurrency']=min(REMOTE_CLIP_LIMIT if item['target']=='remote' else BATCH_CLIP_LIMIT,len(clips))
                item['force']=force
                skipped=sum(bool(r.get('skippedCurrent')) for r in rows)
                if skipped:
                    item['skippedCurrent']=skipped
            # Each segment is planned again when its group starts, so it sees the upstream results finished meanwhile.
            item['replan']=dict(clips=clips, methods=methods, profile=profile, track=track, references=references)
            if ahead:
                item['message']=f'已加入全局计算池：与其他 {len(ahead)} 个批次并行；同一片段按提交顺序衔接，开始时按最新的上游结果重新检查。'
            # Only segments with something left to run join the pool (skipped ones take no slot).
            groups=[(c, label) for c, label in self._groups(item)
                    if any(r['status'] not in TERMINAL for r in rows if r['clip'] in c)]
            item['_groups']=[dict(gid=self.scheduler.register(ident, clips_, label=label, ram_gb=group_ram_gb(item, clips_),
                                                              commit_gb=group_commit_gb(item, clips_),
                                                              **dict(zip(('limits', 'ramp_s'), group_limits(item, clips_)))), clips=clips_)
                             for clips_, label in groups]
            self.batches[ident]=item;self.persist(item)
            thread=threading.Thread(target=self.run,args=(ident,),name='review-batch-'+ident,daemon=True)
            thread.start()
            return self.public(item)

    def row_current(self, pipeline, row):
        return self.row_freshness(pipeline, row) in ('current', 'rebound')

    def row_freshness(self, pipeline, row):
        """'current' | 'rebound' | 'compute' for a row on a registered segment. 03 segment methods: the node's own
        workflow_03_seg.result_state; a 'rebindable' result is rebound (workflow_03_seg.rebind) instead of computed.
        02 run_segment rows: current only when every method of the chain is current (02 rebinds inside its run)."""
        return self._freshness(pipeline, row)

    def _freshness(self, pipeline, row):
        if not row.get('segment'):
            return 'compute'
        try:
            segment = self.app.segments.resolve(row['segment'])
            if segment.legacy:
                return False
            if row['methodId'] == SEG02_METHOD:
                methods = seg02_methods(pipeline['selection'].get('tracking'))
                states = seg02_states(segment.key, methods)
                return 'current' if states and all(states.get(m) == 'current' for m in methods) else 'compute'
            if row['methodId'] == PERCEPTION_METHOD and pipeline.get('stage') == 'skeleton':
                import workflow_03_seg as w3
                from workflow_method_registry import segment_pointer, segment_runner
                method = pipeline['selection'].get('skeleton')
                if segment_runner('skeleton', method) != 'hand03_segment':
                    return 'compute'
                folder = Path(__file__).resolve().parents[1] / 'computed' / segment.key
                pointer = folder / (segment_pointer('skeleton', method) or '')
                if not pointer.is_file():
                    return 'compute'
                manifest = json.loads((folder / 'manifest-01-delivery.json').read_text(encoding='utf-8'))
                row_ = json.loads(pointer.read_text(encoding='utf-8'))
                from workflow_freshness import method_version_changed
                if method_version_changed(row_):
                    return 'compute'                  # 方法已更新，需重算 (never current, never rebound)
                state = w3.result_state(segment, method, row_, manifest)['state']
                if state == 'current':
                    return 'current'
                if state == 'rebindable' and w3.rebind(segment, method) == 'rebound':
                    return 'rebound'
        except (OSError, ValueError, KeyError, TypeError, ImportError):
            return 'compute'
        return 'compute'

    def public(self, item):
        result=copy.deepcopy(item)
        rows=result['entries']
        for row in rows:
            if row['status'] not in TERMINAL and row.get('jobId'):
                job=self.app.get_job(row['jobId'])
                if job:
                    row['status']='cancelled' if job.get('errorCode')=='cancelled' else job['status']
                    row['progress']=job.get('progress',0)
                    row['message']=job.get('message','')
                    for key in ('progressPhase','frameCurrent','frameTotal','elapsedSeconds','cached'):
                        row[key]=job.get(key)
        now=time.time()
        for row in rows:
            if row.get('sourceMethod')=='source04_abc' and 'abcSteps' in row:
                from source04_abc_workbench import abc_node_output
                row.update(abc_node_output(row['abcSteps']))
                current=row.get('abcCurrentStep')
                if row['status']=='running' and current and row.get('abcStageWeights'):
                    from source04_abc_workbench import live_stage_percent
                    weights=row['abcStageWeights']
                    current['progress']=live_stage_percent(current,now)
                    row['progress']=(100*sum(weights[s['abcStage']] for s in row['abcSteps'])+
                                     weights[current['abcStage']]*current['progress'])/sum(weights.values())
            if row.get('methodId')=='pipeline_source_physics' and row['status']=='running':
                if isinstance(row.get('startedAt'),(int,float)):
                    row['elapsedSeconds']=max(0.,now-row['startedAt'])
                if isinstance(row.get('phaseStartedAt'),(int,float)):
                    row['phaseElapsedSeconds']=max(0.,now-row['phaseStartedAt'])
        processed=sum(row['status'] in TERMINAL for row in rows)
        successful=sum(row['status']=='complete' for row in rows)
        done=sum(1. if row['status'] in TERMINAL else
                 max(0.,min(100.,float(row.get('progress') or 0)))/100. for row in rows)
        if (item.get('pipeline') or {}).get('chainedTargetTask'):
            source = {r['clip']: r for r in result['entries'] if r['methodId']=='pipeline_source_physics'}
            target = {r['clip']: r for r in result['entries'] if r['methodId']=='pipeline_isaac_r0'}
            result['taskSummary'] = dict(total=len(item['clips']),
                sourceExecuted=sum(r.get('actualExecuted') is True for r in source.values()),
                sourceTaskPassed=sum(r.get('physicalPass') is True for r in source.values()),
                targetExecuted=sum(r.get('actualExecuted') is True for r in target.values()),
                targetTaskPassed=sum(r.get('physicalPass') is True for r in target.values()))
        result['completedEntries']=processed  # Legacy API field counted all terminal rows.
        result['processedEntries']=processed
        result['successfulEntries']=successful
        result['cachedEntries']=sum(row['status']=='complete' and bool(row.get('cached')) for row in rows)
        result['progressPct']=100.*done/max(1,len(rows))
        result['estimate']=batch_estimate(item,rows,now)
        if result['estimate']['progressPct'] is not None:
            result['progressPct']=result['estimate']['progressPct']
        if rows and all(r.get('methodId')=='pipeline_source_physics' and r.get('sourceMethod')=='source04_abc' for r in rows):
            from source04_abc_workbench import STAGE_SECONDS
            weights=[sum((r.get('abcStageWeights') or STAGE_SECONDS).values()) for r in rows]
            result['progressPct']=sum(w*min(100.,max(0.,float(r.get('progress') or 0))) for w,r in zip(weights,rows))/sum(weights)
        return result

    def get(self, ident):
        with self.lock:
            item=self.batches.get(ident)
            return self.public(item) if item else None

    def cancel(self, ident):
        with self.lock:
            item=self.batches.get(ident)
            if not item:return None
            if item['status'] not in ('queued','running'):return self.public(item)
            item['cancelRequested']=True;item['message']='正在停止批次中已启动的任务。';self.persist(item)
            owned=[r.get('jobId') for r in item['entries'] if r.get('jobId') and r.get('batchOwnsJob')]
        # Never cancel an existing interactive job attached by somebody else.
        for jobid in set(owned):self.app.cancel(jobid)
        return self.get(ident)

    def _groups(self, item):
        """[(clips, label)] work groups of a batch: one per segment for pipeline batches, one over all clips otherwise."""
        plan = item.get('pipeline') or {}
        label = '、'.join(item.get('methodIds') or [])[:80]
        if not plan:
            return [(list(item['clips']), label)]
        return [([clip], label) for clip in dict.fromkeys(r['clip'] for r in item['entries'])] or [(list(item['clips']), label)]

    def _gid(self, item, clips):
        for g in item.get('_groups') or []:
            if set(g['clips']) == set(clips):
                return g['gid']
        gid = self.scheduler.register(item['id'], clips, ram_gb=group_ram_gb(item, clips),
                                      commit_gb=group_commit_gb(item, clips),
                                      **dict(zip(('limits', 'ramp_s'), group_limits(item, clips))))
        item.setdefault('_groups', []).append(dict(gid=gid, clips=list(clips)))
        return gid

    def _replan_clip(self, item, clip):
        """Plan one segment of the batch again from the current upstream when its group starts."""
        replan = item.get('replan')
        if not replan or not item.get('pipeline'):
            return
        rows = self._build_rows([clip], item['pipeline'], replan['methods'], replan['profile'], replan['track'], replan['references'])
        with self.lock:
            # Rows of this segment the batch already finished (e.g. 04 source rows run before the segment groups) stay.
            done = {r['methodId']: r for r in item['entries'] if r['clip'] == clip and r['status'] in TERMINAL}
            rows = [done.get(r['methodId'], r) for r in rows]
            merged, placed = [], False                     # keep the segment's place in the batch's row order
            for r in item['entries']:
                if r['clip'] != clip:
                    merged.append(r)
                elif not placed:
                    merged.extend(rows); placed = True
            item['entries'] = merged if placed else merged + rows
            item['totalEntries'] = len(item['entries'])
            self.persist(item)

    def group_todo(self, item, clips):
        """{clip: methods that will compute} for the group's unfinished 02 run_segment rows (02's own plan states,
        seg02_expected); None when the group has no such row or the states cannot be read (then: the full plan)."""
        rows = [r for r in item.get('entries') or [] if r.get('clip') in set(clips)
                and r.get('methodId') == SEG02_METHOD and r.get('status') not in TERMINAL]
        if not rows:
            return None
        methods = seg02_methods((item.get('pipeline') or {}).get('selection', {}).get('tracking'))
        todo = {}
        for row in rows:
            try:
                segment = self.app.segments.resolve(row['segment'])
                states = seg02_states(segment.key, methods)
            except (OSError, ValueError, KeyError, TypeError):
                return None
            if states is None:
                return None
            todo[row['clip']] = seg02_expected(segment.key, methods, states)[1]
        return todo

    def run_group(self, item, clips, rows_of):
        """Plan what the group will really compute, wait for its turn (per-segment order, CPU slot, method limits,
        RAM / commit), re-plan and, when more must compute than was admitted, wait again with the larger needs; run,
        release."""
        gid = self._gid(item, clips)
        cancelled = lambda: item['cancelRequested'] or self.app.stopped
        try:
            todo = self.group_todo(item, clips)
            if todo is not None:
                self.scheduler.update_needs(gid, **group_needs(item, clips, todo))
            admitted = False
            for _ in range(3):
                if not self.scheduler.acquire(gid, cancelled):
                    break
                admitted = True
                todo = self.group_todo(item, clips)       # a prerequisite may have gone stale while waiting
                if todo is None or not self.scheduler.requeue_if_larger(gid, **group_needs(item, clips, todo)):
                    break
                admitted = False
            if not admitted:
                with self.lock:
                    for row in rows_of():
                        if row['status'] not in TERMINAL:
                            row.update(status='cancelled', message='批次在等待时已取消。')
                    self.persist(item)
                return
            waited = self.scheduler.waited(gid)
            for clip in clips:
                self._replan_clip(item, clip)
            for row in rows_of():          # after the replan, which rebuilds the unfinished rows
                if row['status'] not in TERMINAL:
                    row.update(poolWaitS=round(waited.get('seconds', 0.), 1), poolWaitReasons=waited.get('reasons', []))
            self.run_serial_rows(item, [r for r in rows_of() if r['status'] not in TERMINAL])
        finally:
            self.scheduler.release(gid)

    def queue_position(self, item):
        """Batches that run before this one (the running batch and earlier queued ones)."""
        return sum(1 for x in self.batches.values() if x is not item and (x.get('status') == 'running' or (
            x.get('status') == 'queued' and x.get('createdAt', 0) < item.get('createdAt', 0))))

    def run(self, ident):
        with self.lock:
            item=self.batches[ident]
            item['status']='running';item['startedAt']=time.time();self.persist(item)
        try:
            self._run_body(item)
        except Exception as error:      # e.g. the output drive vanished: the batch must still end, never hang
            with self.lock:
                for row in item['entries']:
                    if row['status'] not in TERMINAL:
                        row.update(status='needs_input', message='批次执行中断：' + str(error))
                item['runError'] = str(error)
        finally:
            self._finish(item)

    def _run_body(self, item):
        if not item.get('pipeline'):
            self.run_group(item, list(item['clips']), lambda: item['entries'])
        else:
            # The 04 source workers share a single admission to the device queue.
            # Source preparation / geometry can run concurrently across recordings.
            sources = [row for row in item['entries'] if row['methodId']=='pipeline_source_physics'
                       and row['status'] not in TERMINAL]
            if sources:
                self.run_source_rows(item, sources)
            by_clip = {}
            for row in item['entries']:
                if row['status'] not in TERMINAL:
                    by_clip.setdefault(row['clip'], []).append(row)
            for g in item.get('_groups') or []:
                if not set(g['clips']) & set(by_clip):
                    self.scheduler.release(g['gid'])      # nothing left to run there: do not hold its segment
            if by_clip:
                # Concurrency is the global pool's (CPU slots, per-segment order), not a per-batch cap.
                with ThreadPoolExecutor(max_workers=len(by_clip)) as workers:
                    for _ in workers.map(lambda clip: self.run_group(item, [clip],
                                                                     lambda: [r for r in item['entries'] if r['clip'] == clip]),
                                         list(by_clip)):
                        pass

    def _finish(self, item):
        """End the batch whatever happened: status from its rows, groups released, persisted when the drive allows."""
        with self.lock:
            for row in item['entries']:
                if row['status'] not in TERMINAL and not row.get('jobId'):
                    row.update(status='cancelled' if item['cancelRequested'] else 'needs_input',
                               message=row.get('message') or '批次结束时此项未启动。')
            if item['cancelRequested'] or self.app.stopped:item['status']='cancelled'
            elif any(row['status']!='complete' for row in item['entries']):item['status']='complete_with_errors'
            else:item['status']='complete'
            item['finishedAt']=time.time();item['message']='批次已结束；请查看每项状态。'+(
                '（执行中断：'+item['runError']+'）' if item.get('runError') else '')
            for g in item.pop('_groups', []):
                self.scheduler.release(g['gid'])
            try:
                self.persist(item)
            except OSError as error:
                item['persistError'] = str(error)       # in memory the batch has ended; the queue stays truthful
        try:
            self.refresh_review_indexes(item)
        except Exception:
            pass

    def run_serial_rows(self, item, rows):
        ident = item['id']
        chain = (item.get('pipeline') or {}).get('chainedTargetTask')
        for row in rows:
            with self.lock:
                if row['status'] in TERMINAL:continue
                group=[row]
                if row['methodId'] in GENERIC_COMPARISONS:
                    group=[r for r in item['entries'] if r['clip']==row['clip'] and
                           r['methodId'] in GENERIC_COMPARISONS and r['status']=='queued' and not r.get('jobId')]
                if item['cancelRequested'] or self.app.stopped:
                    for entry in group:entry.update(status='cancelled',message='批次已停止，未启动此项。')
                    self.persist(item);continue
                # A failed explicitly selected producer blocks its dependent
                # views; do not rerun the same expensive producer as "forward".
                prerequisites=list(row.get('dependsOn',[]))
                if not item.get('pipeline'):
                    if row['methodId']!='object_v5_posterior':prerequisites.append('object_v5_posterior')
                    if row['methodId'] in GENERIC_COMPARISONS:prerequisites.append('object_v5_forward')
                    if row['methodId'] in ROBOT_METHODS:prerequisites.append(row.get('retargetTrackId','object_v5_posterior'))
                    if row['methodId']=='robot_topo_emf':prerequisites.append('human_emf')
                blocked=next((r for r in item['entries'] if r['clip']==row['clip'] and
                    r['methodId'] in prerequisites and r['status'] in TERMINAL and r['status']!='complete'),None)
                if chain and row['methodId']=='pipeline_isaac_retarget' and not blocked:
                    source = next(r for r in item['entries'] if r['clip']==row['clip']
                                  and r['methodId']=='pipeline_source_physics')
                    if not (source.get('status')=='complete' and source.get('physicalPass') is True
                            and source.get('actualExecuted') is True and source.get('sourceWorkerReceiptSha256')
                            and source.get('eligibleFor05') is not False):
                        row.update(status='needs_input',blockedByMethod='pipeline_source_physics',
                                   message='04 未通过完整拿放验收，或当前执行回执尚未接入 05。')
                        self.persist(item)
                        continue
                if blocked:
                    for entry in group:entry.update(status='needs_input',blockedByMethod=blocked['methodId'],
                        blockedByJob=blocked.get('jobId'),message='依赖未完成：'+blocked['methodId']+'；'+blocked.get('message',''))
                    self.persist(item);continue
                merged = self.scheduler.merge_source(row['clip'], row['methodId'], selection_key(item), row.get('dependsOn'),
                                                     item.get('createdAt', 0), item['id'])
                if merged and len(group) == 1:
                    row.update(status='complete', progress=100, cached=True, mergedFrom=merged[1], finishedAt=time.time(),
                               message=f'与批次 {merged[1]} 的同一计算合并（该片段的上游此后未变），未重复计算。')
                    self.persist(item);continue
            try:
                if row.get('segment'):
                    segment = self.app.segments.resolve(row['segment'])
                    if row['methodId'] == SEG02_METHOD:
                        self.run_segment_02(item, row, segment)
                        continue
                    if row['methodId'] == PERCEPTION_METHOD:
                        from workflow_recorded_perception import run as perceive
                        plan = item['pipeline']
                        stage = plan['stage']
                        method = (plan['selection'].get('tracking','object_contact_s4_touch_v3') if stage == 'tracking'
                                  else plan['selection'].get('skeleton','human_sdk'))
                        if (stage == 'skeleton' and not segment.legacy
                                and segment.row.get('recording_format') != 'touchscale_rgbd'):
                            from workflow_03_seg import SEG_METHODS as HAND_SEG_METHODS
                            from workflow_method_registry import segment_runner
                            # Dispatched by the registry; the 03 runner must also know the method.
                            if segment_runner('skeleton', method) != 'hand03_segment' or method not in HAND_SEG_METHODS:
                                row.update(status='needs_input', progress=0, message=NOT_WIRED + '：' + method,
                                           errorCode='executor_not_wired', finishedAt=time.time())
                                self.persist(item)
                                continue
                        path = self.root / ident / 'perception' / segment.key / 'manifest.json'
                        def check():
                            if item['cancelRequested'] or self.app.stopped:
                                raise InterruptedError('已停止当前录制的感知计算。')
                        def progress():
                            row.update(status='running', progress=0, startedAt=time.time(), expectedSeconds=HAND03_EXPECTED_S,
                                       message='正在读取该录制的相机和手套原始输入。')
                            self.persist(item)
                        progress()
                        result = self.run_perception_child(item, row, segment, stage, method, path)
                        slow = [w for w in result.get('warnings') or [] if w.get('code') == 'slow']
                        row.update(status=result['status'], progress=100 if result['status']=='complete' else 0,
                                   perceptionManifest=str(path), finishedAt=time.time(),
                                   **({'warnings': result['warnings']} if result.get('warnings') else {}),
                                   message=result['reason'] or ('已保存与当前录制匹配的逐帧输出（较慢：' + slow[0]['message'] + '）'
                                                                if slow else '已保存与当前录制匹配的逐帧输出。'))
                        self.persist(item)
                        continue
                    if row['methodId'] == EXPORT_METHOD:
                        from workflow_downloads import bound_export
                        result = bound_export(segment, item['pipeline']['selection'])
                        row.update(status='complete', progress=100, **result)
                        self.persist(item)
                        continue
                    if row['methodId'] in CONFIG_METHODS:
                        from workflow_capture_inputs import configuration_receipt, publish_json
                        payload = configuration_receipt(segment, item['pipeline']['selection'], row['methodId'])
                        path = self.root / ident / 'configuration' / segment.key / (row['methodId'] + '.json')
                        publish_json(path, payload)
                        row.update(status='complete', progress=100, configurationManifest=str(path),
                                   message='配置已校验并保存。')
                        self.persist(item)
                        continue
                    if row['methodId'] == INPUT_METHOD:
                        from workflow_capture_inputs import prepared_interval, publish_json
                        payload = prepared_interval(segment)
                        path = self.root / ident / 'inputs' / segment.key / 'manifest.json'
                        publish_json(path, payload)
                        row.update(status='complete', progress=100, inputManifest=str(path),
                                   message='已核对当前录制、片段和采样时间。')
                        self.persist(item)
                        continue
                if row['methodId'] in ARTIFACT_METHODS:
                    plan = item.get('pipeline') or {}
                    if plan.get('reuseSource04'):
                        if not row.get('segment'):
                            raise ValueError('缺少当前录制与片段身份。')
                        from workflow_target_handoff import source_binding, target_physics
                        binding = source_binding(segment, plan['selection'])
                        prior = next((r.get('source04Execution') for r in item['entries'] if r['clip']==row['clip']
                                      and r.get('status')=='complete' and r['methodId']=='pipeline_isaac_retarget'), None)
                        if prior is not None and prior != binding:
                            raise ValueError('04 回执在批次期间已更换；请重新提交。')
                        row['source04Execution'] = binding
                        if plan.get('augmentationBaseline'):
                            baseline_path, _ = target_physics(segment.key, plan['augmentationBaseline'], binding,
                                                              segment=segment.identity(), augmentation=False)
                            row['augmentationBaseline'] = dict(path=str(baseline_path), sha256=sha(baseline_path))
                            other = next((r.get('augmentationBaseline') for r in item['entries']
                                          if r['clip']==row['clip'] and r.get('status')=='complete'
                                          and r['methodId']=='pipeline_isaac_retarget'), None)
                            if other is not None and other != row['augmentationBaseline']:
                                raise ValueError('05 基线在批次期间已更换；请重新提交。')
                    self.run_artifact(item,row)
                    continue
                self.run_queued_group(item, group)
            except Exception as error:
                with self.lock:
                    for entry in group:entry.update(status='needs_input',message=str(error))
                    self.persist(item)
            finally:
                for entry in group:
                    if entry.get('status') == 'complete' and not entry.get('mergedFrom'):
                        self.scheduler.done(entry['clip'], entry['methodId'], selection_key(item), item['id'])

    def _seg02_check(self, item):
        def check():
            if item['cancelRequested'] or self.app.stopped:
                raise RuntimeError('batch cancelled while waiting for the GPU budget')
        return check

    def run_segment_02(self, item, row, segment):
        """workflow_02_seg.run_segment in a child process, with the summed per-method time limit."""
        tracking = item['pipeline']['selection'].get('tracking')
        methods = seg02_methods(tracking)
        import workflow_02_seg
        unwired = [m for m in methods if m not in getattr(workflow_02_seg, 'RUN_ORDER', ())]
        if unwired:
            row.update(status='needs_input', progress=0, message=NOT_WIRED + '：' + '、'.join(unwired),
                       errorCode='executor_not_wired', finishedAt=time.time())
            self.persist(item)
            return
        limit = sum(method_timeout_s(m) for m in methods)
        expected, todo = seg02_expected(segment.key, methods)
        row.update(expectedSeconds=round(expected), willCompute=todo)
        exclusive_retry = False
        while True:
            outcome = self._run_segment_02_once(item, row, segment, methods, limit, exclusive_retry)
            if outcome != 'gpu_oom' or exclusive_retry:
                return
            # Several segments shared the GPU and one ran out of memory: run it again alone on the whole GPU.
            exclusive_retry = True
            row.update(status='running', progress=0, message='显存不足（与其他片段同时运行），改为独占 GPU 重新计算。',
                       gpuRetry='exclusive')
            self.persist(item)

    def run_perception_child(self, item, row, segment, stage, method, path):
        """workflow_recorded_perception.run (and publish_current) for one segment in a child process, so segments of
        one batch run in parallel instead of sharing this process's GIL. Returns {status, reason, warnings}."""
        workspace = Path(__file__).resolve().parents[4]
        log = self.root / item['id'] / 'perception' / (segment.key + '.log')
        log.parent.mkdir(parents=True, exist_ok=True)
        from workflow_recorded_perception import method_limit_s
        hard_limit = method_limit_s(stage, method) + PERCEPTION_GRACE_S
        remote = item.get('target') == 'remote' and stage == 'skeleton'
        if remote:
            hard_limit = max(hard_limit, REMOTE_MIN_LIMIT_S)
        row.update(childLog=str(log), timeoutS=hard_limit, **({'target': 'remote'} if remote else {}))
        command = ([sys.executable, '-u', str(workspace / 'scripts' / 'remote_compute.py'), 'perception03', segment.key, method]
                   if remote else [sys.executable, '-u', str(PERCEPTION_CHILD),
                                   str(workspace / 'scripts'), json.dumps(row['segment']), stage, method, str(path)])
        with log.open('w', encoding='utf-8') as out:
            process = subprocess.Popen(command,
                                       cwd=str(workspace), stdout=out, stderr=subprocess.STDOUT, env=child_env(),
                                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            started, stop = time.monotonic(), None
            from batch_scheduler import TreePeak
            peak = TreePeak(process.pid)
            while process.poll() is None:
                peak.sample()
                if item['cancelRequested'] or self.app.stopped:
                    stop = 'cancelled'
                elif time.monotonic() - started > hard_limit:
                    stop = 'time_limit'
                if stop:
                    if os.name == 'nt':
                        subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], capture_output=True, timeout=10)
                    else:
                        process.kill()
                    process.wait(timeout=10)
                    break
                time.sleep(.5)
            peak.record(row)
        text = log.read_text(encoding='utf-8', errors='replace')
        report = next((json.loads(line[len('PERCEPTION-REPORT '):]) for line in reversed(text.splitlines())
                       if line.startswith('PERCEPTION-REPORT ')), None)
        if stop == 'cancelled':
            return dict(status='cancelled', reason='已停止当前录制的感知计算。')
        if stop:
            return dict(status='needs_input', reason=f'感知计算超过上限 {hard_limit:.0f} s，已停止（日志 {log}）。')
        if not isinstance(report, dict) or report.get('status') not in ('complete', 'needs_input', 'failed'):
            return dict(status='failed', reason='感知子进程未返回结果：' + text[-300:])
        return report

    def _run_segment_02_once(self, item, row, segment, methods, limit, exclusive):
        script = ("import json,sys; sys.path.insert(0, sys.argv[1]); import workflow_02_seg as w; "
                  "print('SEG02-REPORT ' + json.dumps(w.run_segment(sys.argv[2], methods=tuple(sys.argv[3:]))), flush=True)")
        workspace = Path(__file__).resolve().parents[4]
        log = self.root / item['id'] / 'seg02' / (segment.key + '.log')
        log.parent.mkdir(parents=True, exist_ok=True)
        row.update(status='running', progress=0, startedAt=time.time(), timeoutS=limit, seg02Methods=list(methods),
                   message='正在运行 02 段感知：' + ' → '.join(methods))
        self.persist(item)
        # GPU admission by memory budget (compute/gpu_budget.py) instead of one global lock: undeclared methods
        # stay exclusive; methods with declared stages lease them themselves, so jobs can overlap safely.
        import sys as _sys
        compute = str(Path(__file__).resolve().parents[1] / 'compute')
        if compute not in _sys.path:
            _sys.path.insert(0, compute)
        from gpu_budget import gpu_lease
        from contextlib import nullcontext
        remote = item.get('target') == 'remote'
        request = None if remote else 'exclusive' if exclusive else seg02_gpu_request(methods)
        if remote:
            script = None
            limit = max(limit, REMOTE_MIN_LIMIT_S)
            row.update(target='remote', timeoutS=limit, message='正在发到远端计算 02：' + ' → '.join(methods))
        lease = (nullcontext() if request is None else
                 gpu_lease(None if request == 'exclusive' else request, owner='batch:' + segment.key,
                           stage='run_segment', check=self._seg02_check(item)))
        row.update(gpuAdmission='method_stage_leases' if request is None else request,
                   gpuWaitS=float(row.get('gpuWaitS') or 0.))
        from contextlib import ExitStack
        with ExitStack() as stack:
            waited = time.monotonic()
            if request is not None:
                row.update(progressPhase='waiting_for_gpu'); self.persist(item)
            stack.enter_context(lease)
            row.update(gpuWaitS=round(row['gpuWaitS'] + time.monotonic() - waited, 1), progressPhase=None)
            out = stack.enter_context(log.open('w', encoding='utf-8'))
            command = ([sys.executable, '-u', str(workspace / 'scripts' / 'remote_compute.py'), 'seg02', segment.key, *methods]
                       if remote else [sys.executable, '-u', '-c', script, str(workspace / 'scripts'), segment.key, *methods])
            process = subprocess.Popen(command,
                                       cwd=str(workspace), stdout=out, stderr=subprocess.STDOUT, env=child_env(),
                                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            stop = None
            started = time.monotonic()
            last_check = started
            from batch_scheduler import TreePeak
            peak = TreePeak(process.pid)
            while process.poll() is None:
                peak.sample()
                peak.record(row)
                now_m = time.monotonic()
                if now_m - last_check >= 5:
                    # A method's own stage lease waits inside the child: count it as GPU wait, not compute.
                    waiting = gpu_waiting(segment.key)
                    if waiting:
                        row['gpuWaitS'] = round(row['gpuWaitS'] + now_m - last_check, 1)
                    if waiting != (row.get('progressPhase') == 'waiting_for_gpu'):
                        row['progressPhase'] = 'waiting_for_gpu' if waiting else None
                        self.persist(item)
                    last_check = now_m
                if item['cancelRequested'] or self.app.stopped:
                    stop = 'cancelled'
                elif time.monotonic() - started > limit:
                    stop = 'time_limit'
                if stop:
                    if os.name == 'nt':
                        subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], capture_output=True, timeout=10)
                    else:
                        process.kill()
                    process.wait(timeout=10)
                    break
                time.sleep(1)
        text = log.read_text(encoding='utf-8', errors='replace')
        report = next((json.loads(line[len('SEG02-REPORT '):]) for line in reversed(text.splitlines())
                       if line.startswith('SEG02-REPORT ')), None)
        # ego-02-run-segment-v1: any failed selected method fails the job, any needs_input makes it needs_input.
        states = {m: ((report or {}).get('methods') or {}).get(m) or {} for m in methods}
        failed = [m for m, s in states.items() if s.get('status') == 'failed']
        pending = [m for m, s in states.items() if s.get('status') not in ('complete', 'current', 'rebound')]
        status = 'failed' if stop or failed or report is None else 'needs_input' if pending else 'complete'
        done = status == 'complete'
        detail = '；'.join(f"{m}: {states[m].get('message') or states[m].get('status') or 'missing'}" for m in (failed or pending))
        message = (f'02 段感知停止：{stop}（上限 {limit:.0f} s）' if stop else '02 段感知未返回结果：' + text[-300:] if report is None
                   else '02 段感知完成。' if done else '02 段感知未完成：' + detail)
        oom = (status == 'failed' and not stop and not exclusive
               and any(sign in (detail + text[-4000:]) for sign in GPU_OOM_SIGNS))
        if oom:
            return 'gpu_oom'
        row.update(status=status, progress=100 if done else 0, seg02Report=report, seg02Log=str(log),
                   finishedAt=time.time(), message=message, **({'errorCode': stop} if stop else {}))
        self.persist(item)
        return status

    def run_queued_group(self, item, group):
        row = group[0]
        job=None;created=False
        # Explicit batches never cancel an existing interactive job.
        # Hold the queue lock through the check and submit to avoid a
        # race with another same-clip request.
        while True:
            with self.lock:
                if item['cancelRequested'] or self.app.stopped:break
            with self.app.wake:
                now=self.target(row['clip'])
                if any(now[k]!=row[k] for k in ('targetRevision','objectProfileId','targetSpecSha256')):
                    raise ValueError('该片段目标或模型在批次建立后已改变；原选择保留，需重新提交。')
                busy=any(j['clip']==row['clip'] and j['status'] in ('queued','running') for j in self.app.jobs.values())
                capacity = self.app.config()['max_pending']
                if row['methodId'] in TRACKING_30HZ_STEPS or row['methodId'] in HAND_STEPS:
                    capacity = max(capacity, BATCH_CLIP_LIMIT)
                queue_full = len(self.app.pending) + len(self.app.active) >= capacity
                if row['methodId'] in HAND_STEPS:
                    # Old-clip 03 hand step: its executor ran on the V6 package (30 Hz acquisition worker), retired
                    # with V6. Registered segments never reach here (segment_plan gives them the 03 segment step).
                    raise ValueError('旧 clip 的 03 手 30 Hz 采集依赖 V6，已随 V6 退役；请对已登记片段用 03 片段计算。')
                if not busy and not queue_full:
                    request=dict(clip=row['clip'],stage='v5',methodIds=[r['methodId'] for r in group],retry=True)
                    if row.get('segment'):request['segment']=row['segment']
                    if row['methodId'] in ROBOT_METHODS:request['retargetTrackId']=row['retargetTrackId']
                    if row['methodId'] in TRACKING_30HZ_STEPS:
                        source_request=dict(clip=row['clip'],tracking=TRACKING_30HZ_STEPS[row['methodId']],samplingHz=30,
                                            targetRevision=row['targetRevision'])
                        job,created=self.app.submit_source30(source_request, batch_id=item['id'])
                    else:
                        job,created=self.app.submit(request,batch_id=item['id'])
                    break
            time.sleep(.5)
        with self.lock:
            if item['cancelRequested'] or self.app.stopped:
                if created:self.app.cancel(job['id'])
                for entry in group:entry.update(status='cancelled',message='批次已停止，未启动此项。')
                self.persist(item)
                return
            for entry in group:
                entry.update(jobId=job['id'],batchOwnsJob=bool(created),status=job['status'],message=job.get('message',''))
                if job.get('resultBundleUrl'):entry['resultBundleUrl']=job['resultBundleUrl']
            self.persist(item)
        while job['status'] in ('queued','running'):
            with self.lock:
                if item['cancelRequested'] and created:self.app.cancel(job['id'])
            if self.app.stopped:break
            time.sleep(.5);job=self.app.get_job(job['id'])
            if not job:raise ValueError('Batch job is no longer available')
        if self.app.stopped:
            with self.lock:
                for entry in group:entry.update(status='cancelled',message='服务停止，批次未续跑。')
                self.persist(item)
            return
        now=self.target(row['clip'])
        with self.lock:
            if any(now[k]!=row[k] for k in ('targetRevision','objectProfileId','targetSpecSha256')):
                for entry in group:entry.update(status='needs_input',message='计算期间该片段目标或模型已变化，结果未视为当前选择。')
            else:
                for entry in group:
                    state='cancelled' if job.get('errorCode')=='cancelled' else job['status']
                    entry.update(status=state,progress=job.get('progress',0),message=job.get('message',''),cached=bool(job.get('cached')))
                    for key in ('resultBundleUrl', 'elapsedSeconds', 'errorCode'):
                        if key in job:entry[key]=job[key]
            self.persist(item)

    def refresh_review_indexes(self,item):
        """Publish current file pointers once after a batch; never submit new work."""
        if (not self.app.config().get('refresh_review_indexes',False)
                or Path(getattr(self.app,'viewer','.')).resolve()!=Path(__file__).resolve().parent.parent
                or self.app.stopped or not any(row['status']=='complete' for row in item['entries'])):
            return
        root=Path(__file__).resolve().parents[4]
        started=time.monotonic()
        try:
            result=subprocess.run([sys.executable,'-B','-s',str(root/'scripts/build_ego_pipeline_index.py')],
                cwd=root,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=60,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            if result.returncode:
                raise RuntimeError((result.stderr or result.stdout)[-1000:])
            refresh=dict(status='complete',wallS=round(time.monotonic()-started,3))
        except Exception as error:
            refresh=dict(status='failed',wallS=round(time.monotonic()-started,3),message=str(error)[:1000])
        with self.lock:
            item['indexRefresh']=refresh
            self.persist(item)

    def claim_source_queue(self,item):
        while True:
            with self.app.wake:
                if item['cancelRequested'] or self.app.stopped:
                    return False
                if (not self.app.active and not self.app.pending
                        and not getattr(self.app, 'pipeline_artifact_active', False)):
                    self.app.pipeline_artifact_active=True
                    return True
            time.sleep(.25)

    def release_source_queue(self):
        with self.app.wake:
            self.app.pipeline_artifact_active=False
            self.app.wake.notify_all()

    def run_source_rows(self,item,rows):
        if not self.claim_source_queue(item):
            with self.lock:
                for row in rows:
                    row.update(status='cancelled',message='批次已停止，未启动04。')
                self.persist(item)
            return
        try:
            with ThreadPoolExecutor(max_workers=min(BATCH_CLIP_LIMIT,len(rows))) as workers:
                pending = {workers.submit(self.run_source_physics,item,row,claimed=True):row for row in rows}
                for future in as_completed(pending):
                    try:
                        future.result()
                    except Exception as error:
                        with self.lock:
                            pending[future].update(status='needs_input' if isinstance(error,ValueError) else 'failed',message=str(error))
                            self.persist(item)
        finally:
            self.release_source_queue()

    def run_source_physics(self,item,row,*,claimed=False):
        import source_batch
        if not claimed and not self.claim_source_queue(item):
            with self.lock:
                row.update(status='cancelled',message='批次已停止，未启动04。')
                self.persist(item)
            return
        def update(fields):
            with self.lock:row.update(fields);self.persist(item)
        try:
            if item['cancelRequested'] or self.app.stopped:
                update(dict(status='cancelled',message='批次已停止，未启动04。'))
                return
            if row.get('segment'):
                self.app.segments.resolve(row['segment'])
            pipeline = item['pipeline']
            continuation = pipeline.get('continueSource04JobID')
            arguments = {'batch_id': item['id']}
            if continuation is not None:
                arguments['continue_source04_job_id'] = continuation
            selection=dict(pipeline['selection'])
            if selection.get('sourceMethod')=='source04_abc' and item.get('clipConcurrency',1)>1:
                selection['abcParallelGeometry']=True
            if row.get('trackingGridSha256'):
                selection['trackingGridSha256']=row['trackingGridSha256']
            result=source_batch.run(row['clip'],selection,update,
                lambda:item['cancelRequested']or self.app.stopped,**arguments)
            update(result)
        finally:
            if not claimed:
                self.release_source_queue()

    def run_artifact(self,item,row):
        """Reuse the batch lifecycle while excluding the regular queue worker."""
        import subprocess
        project=Path(__file__).resolve().parents[4]
        while True:
            with self.app.wake:
                if item['cancelRequested'] or self.app.stopped:
                    row.update(status='cancelled',message='已停止，未启动此依赖。');self.persist(item);return
                if row.get('segment') and row.get('source04Execution'):
                    bound = self.app.segments.resolve(row['segment'])
                else:
                    bound = None
                if bound is None or bound.legacy:
                    now=self.target(row['clip'])
                    if any(now[k]!=row[k] for k in ('targetRevision','objectProfileId','targetSpecSha256')):
                        raise ValueError('上游计算前目标已变化；请按新选择重新提交。')
                if (not self.app.active and not self.app.pending
                        and not getattr(self.app, 'pipeline_artifact_active', False)):
                    if not self.app.config().get('worker_enabled',False):
                        raise ValueError('本地worker尚未启用。')
                    self.app.pipeline_artifact_active=True;break
            time.sleep(.25)
        process=None;isaac=False
        try:
            directory=self.root/item['id']/'artifacts'/row['clip']/row['methodId'];directory.mkdir(parents=True,exist_ok=True)
            context=dict(clip=row['clip'],methodId=row['methodId'],selection=item['pipeline']['selection'],methodScope=item['pipeline'].get('methodScope','selected'),outputCapBytes=self.app.config()['worker_output_cap_bytes'],
                         previousArtifacts=[r['artifactPath'] for r in item['entries'] if r['clip']==row['clip'] and r.get('artifactPath') and r['status']=='complete'],
                         unavailableSteps=[{k:r.get(k) for k in ('methodId','status','message','blockedByMethod')} for r in item['entries'] if r['clip']==row['clip'] and r['methodId']!=row['methodId'] and r['status'] in TERMINAL and r['status']!='complete'])
            if (item.get('pipeline') or {}).get('chainedTargetTask'):
                source = next(r for r in item['entries'] if r['clip']==row['clip']
                              and r['methodId']=='pipeline_source_physics')
                context['expectedSource04Execution'] = dict(jobID=source['sourceJobID'],
                    workerReceiptSha256=source['sourceWorkerReceiptSha256'])
            if row.get('source04Execution'):
                context['expectedSource04Execution'] = row['source04Execution']
                context['segment'] = row['segment']
            if row.get('augmentationBaseline'):
                context['augmentationBaseline'] = row['augmentationBaseline']
            save(directory/'context.json',context)
            env=os.environ.copy();env.update(PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
                TEMP=str(directory),TMP=str(directory),PYTHONPATH=';'.join(str(p) for p in [project/'runtime/retarget-dependencies',_data_root.data_dir(project)/'outputs/toporetarget-pilot-20261026/packages',_data_root.data_dir(project)/'outputs/toporetarget-pilot-20261026',project/'src/downloads/toporetarget-039c540',project/'scripts',project/'code',project/'outputs/toporetarget-human-pilot-20261026/contact-track-v5']))
            started=time.monotonic();cap=float(self.app.config()['worker_max_seconds'])
            with (directory/'worker.log').open('wb') as log:
                isaac=row['methodId'].startswith('pipeline_isaac_')
                worker='ego_isaac_bridge_worker.py' if isaac else 'ego_advanced_physics_worker.py' if row['methodId'] in {'pipeline_physics_contact','pipeline_physics_r3f','pipeline_physics_cem','pipeline_physics_world_model'} else 'ego_pipeline_fast_worker.py'
                process=subprocess.Popen([__import__('sys').executable,'-B',str(project/'scripts'/worker),
                    '--context',str(directory/'context.json'),'--result',str(directory/'result.json')],cwd=project,env=env,stdout=log,stderr=log,stdin=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                with self.lock:
                    row.update(status='running',artifactPid=process.pid,startedAt=time.time(),message='正在计算上游产物／物理步骤。');self.persist(item)
                last_update=0.
                while process.poll() is None:
                    # Physics writes into a previous retarget artifact; cap the
                    # incremental bytes of both directories, not source assets.
                    if (directory/'resource-path.json').exists():
                        resource=json.loads((directory/'resource-path.json').read_text(encoding='utf8'))
                        roots=[Path(p) for p in resource['roots']]
                        size=sum(p.stat().st_size for root in roots for p in root.rglob('*') if p.is_file())-resource['baselineBytes']
                        if size>self.app.config()['worker_output_cap_bytes']:
                            if isaac:subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=False)
                            else:process.kill()
                            process.wait(timeout=5)
                            row.update(status='failed',message='本步骤新增产物超过已配置字节上限。');self.persist(item);return
                        if time.monotonic()-last_update>1:
                            last_update=time.monotonic()
                            with self.lock:
                                row['elapsedSeconds']=last_update-started
                                for root in roots:
                                    progress=root/'source/progress.json'
                                    try:
                                        state=json.loads(progress.read_text(encoding='utf8'))
                                        row.update(progress=min(99,float(state.get('percent',0))),frameCurrent=state.get('current'),frameTotal=state.get('total'),progressPhase=state.get('stage'))
                                        if state.get('substage'):
                                            labels={'source_contact_roles':'读取源接触角色','nominal_initialization':'求解接触姿态','gravity_wrench':'检查重力与力矩平衡','wrench_least_squares':'分配接触力','closest_constraint_restoration':'修正接触姿态约束','pure_constraint_restoration':'恢复承载可行性','complete_path_sweep':'检查整段机械臂与手部碰撞'}
                                            detail=labels.get(state['substage'],state['substage'])
                                            if 'iteration' in state:detail+=' · 迭代 '+str(state['iteration'])
                                            if 'candidate' in state:detail+=' · 候选 '+str(state['candidate'])+'/'+str(state.get('maximumCandidates','?'))
                                            row.update(message=detail,progressDetail={k:state[k] for k in ('substage','iteration','minimumConstraintMargin','maximumConstraintViolation','phaseElapsedS','substageElapsedS','terminal') if k in state})
                                    except (OSError,ValueError):pass
                                self.persist(item)
                    if item['cancelRequested'] or self.app.stopped or time.monotonic()-started>cap:
                        if isaac:subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=False)
                        else:process.kill()
                        process.wait(timeout=5)
                        row.update(status='cancelled' if item['cancelRequested'] else 'failed',message='节点已停止或超过本步骤运行上限。');self.persist(item);return
                    time.sleep(.25)
            if process.returncode!=0 or not (directory/'result.json').exists():
                tail=(directory/'worker.log').read_text(encoding='utf-8',errors='replace').splitlines()[-1:]
                if tail and 'Current recording has no confirmed support profile' in tail[-1]:
                    raise ValueError('当前录制片段缺少经画面核对的支撑面配置，不能沿用其他片段的初态；此物理方法未启动。C1可使用标注为推测的支撑代理。')
                raise ValueError('依赖计算失败：'+''.join(tail)[-600:])
            result=json.loads((directory/'result.json').read_text(encoding='utf8'))
            now=self.target(row['clip'])
            if any(now[k]!=row[k] for k in ('targetRevision','objectProfileId','targetSpecSha256')):
                raise ValueError('计算期间目标已变化；旧结果保留但未作为当前输入。')
            with self.lock:
                row.update(status=result['status'],progress=100 if result['status']=='complete' else 0,
                    cached=bool(result.get('cached')),message=result.get('message') or ('已复用有效产物。' if result.get('cached') else '节点产物已完成。'),
                    elapsedSeconds=time.monotonic()-started)
                if row['methodId']=='pipeline_isaac_r0' and result['status']=='complete':
                    records=result.get('physicsRecords',[])
                    row.update(actualExecuted=bool(records),physicalPass=bool(records) and
                               all(r.get('physicalPass') is True for r in records),
                               source04Execution=result.get('source04Execution'))
                    row['message'] += ' · 实际拿放通过' if row['physicalPass'] else ' · 实际拿放未通过'
                for key in ('shortWindowExecuted', 'shortWindowCount', 'fullHorizon', 'executionStatus', 'contactSearchReport'):
                    if key in result:row[key]=result[key]
                if result.get('artifactPath'):row['artifactPath']=result['artifactPath']
                self.persist(item)
        finally:
            if process is not None and process.poll() is None:
                if isaac:subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=False)
                else:process.kill()
                process.wait(timeout=5)
            with self.app.wake:self.app.pipeline_artifact_active=False;self.app.wake.notify_all()
