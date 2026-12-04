"""Explicit node requests expanded into the existing serial batch queue."""
from __future__ import annotations
import math
from pathlib import Path
import re
import sys
from compute_packages import component_plan, EXECUTORS
SCRIPT_ROOT=Path(__file__).resolve().parents[4]/'scripts'
if str(SCRIPT_ROOT) not in sys.path:sys.path.insert(0,str(SCRIPT_ROOT))
from physics_method_contract import normalize_selection
from release_tracking_catalog import TRACKING_30HZ, _LiveMethods, _compute_methods
# Live views of the method registry: a newly registered 02 method needs no service restart.
_FIXED_TRACKS = {"object_v5_posterior", "object_v5_forward", "object_generic_contact_motion"}


# Default 02 selection (the published layered method); retired 02 ids are refused with a clear message.
DEFAULT_TRACKING = 'object_contact_s4_touch_v3'
RETIRED_TRACKING = "02 方法 {} 已退役（02 已从登记表移除）；请在流程节点里选择现行 02 方法，经批量计算（/api/batches）提交。"


def hand30_methods():
    """03 methods 04 can take its hand from: registry skeleton methods run by the 03 segment runner that output hand30
    and are not legacy (testing ones included: a node selection is explicit)."""
    from workflow_method_registry import nodes
    rows = (nodes().get('skeleton') or {}).get('methods') or {}
    return {m for m, row in rows.items() if row.get('segRunner') == 'hand03_segment' and 'hand30' in (row.get('outputs') or [])
            and not row.get('legacy') and row.get('role') not in ('legacy', 'prerequisite')}
TRACKS = _LiveMethods(lambda catalog: {m: True for m in (*_compute_methods(catalog), *_FIXED_TRACKS)})
TRACKING_30HZ_STEPS = _LiveMethods(lambda catalog: {f'source30_{m}': m for m in _compute_methods(catalog)})
# Both hand producers use the shared acquisition worker. These are its internal
# observation inputs, independent of the user's selection for the 02 result.
HAND_STEPS = {
    # Planner token only: registered segments replace it with the 03 segment step (batch_jobs.segment_plan). Its old-clip
    # executor (the 30 Hz acquisition worker on the V6 package) retired with V6; batch_jobs refuses it explicitly.
    'source30_human_emf': (None, 'human_emf', 30),
    # source8_human_emf_contact_8hz (8 Hz comparison) retired with V6, 2026-11-30.
}
# 03 methods computed by an existing 03 producer step. human_emf_clean_v2 is written by
# the same 30 Hz 03 run (run_source_30hz.hand03_clean_v2) from that run's human_emf reference.
# human_sdk_raw30 (raw SDK hand x 01 calibrated wrist, 30 Hz) is computed by the same 03 segment run.
# hand03_touch_fast (contact from the 01 touch port and the 03 touch map only) runs through the same 03 segment runner.
# Older planner aliases only. 03 methods that the registry runs with segRunner 'hand03_segment' are routed by
# the registry (see expand_pipeline, stage 'skeleton'); a new 03 method needs no entry here.
HAND_DERIVED_METHODS = {}
ARTIFACT_METHODS = {"pipeline_retarget_v6", "pipeline_preview", "pipeline_complete_motion", "pipeline_physics_c1", "pipeline_physics_r0", "pipeline_physics_r3", "pipeline_physics_r4", "pipeline_export"}
STAGES = {"input", "tracking", "skeleton"}
ADVANCED_METHODS={'pipeline_physics_contact','pipeline_physics_cem','pipeline_physics_world_model'}
ARTIFACT_METHODS |= ADVANCED_METHODS
ISAAC_METHODS = {'pipeline_isaac_retarget', 'pipeline_isaac_r0', 'pipeline_isaac_export'}
ARTIFACT_METHODS |= ISAAC_METHODS | {"pipeline_source_physics"}
IMPROVEMENT_VARIANTS = ('R0','contact','cem')
NATIVE_SCENES = {'baseline', 'near-left', 'near-tilt'}


LEGACY_02_RETIRED = '旧 clip 的 02 链已退役，请对已登记的 seg- 片段计算'


def dangling_dependencies(steps):
    """Dependencies that name no step of the plan (sorted). A plan must never be produced with one: the batch would
    wait on a step that does not exist."""
    ids = {step['methodId'] for step in steps}
    return sorted({d for step in steps for d in step.get('dependsOn', ()) if d not in ids})


def refuse_dangling(plan):
    """The plan unchanged when every dependency is a step of it; else the plan marked missing_input (needs_input
    rows), never silently queued. On an old canonical clip this happens when the selected 02 method has no old-clip
    producer step (e.g. S4 + touch v3 under retarget / physics): the old-clip 02 chain retired with V6."""
    dangling = dangling_dependencies(plan.get('steps') or [])
    if not dangling or plan.get('capability') == 'missing_input':
        return plan
    return dict(plan, capability='missing_input', danglingDependencies=dangling,
                reason=f"{LEGACY_02_RETIRED}（缺少的上游步骤：{'、'.join(dangling)}）")


def expand_pipeline(body):
    from workflow_method_registry import bind_selected_ports, method_contract
    request = body.get("pipeline")
    if isinstance(request, dict) and isinstance(request.get("selection"), dict):
        # Retired (alias) 02 / 03 ids resolve to their target methods before anything else reads the selection.
        from workflow_method_registry import canonical_selection
        request = dict(request, selection=canonical_selection(request["selection"]))
        body = dict(body, pipeline=request)
        method_contract(request.get("stage"), request["selection"])
    plan = _expand_pipeline(body)
    contract = method_contract(plan["stage"], plan["selection"])
    if contract is not None:
        # Registered seg- segments bind the 02 layer-2 support by default; old clips (or unknown) the 01 recording.
        refs = [body.get("segment")] + list(body.get("segments") or []) + list(body.get("clips") or [])
        segment = any(isinstance(r, str) and r.startswith("seg-") for r in refs) or None
        plan["methodInterface"] = dict(contract, producers=bind_selected_ports(plan["stage"], plan["selection"],
                                                                               contract, segment=segment))
    return refuse_dangling(plan)


def _expand_pipeline(body):
    request = body.get("pipeline")
    if not isinstance(request, dict) or request.get("stage") not in STAGES:
        raise ValueError("Invalid pipeline node")
    selection = request.get("selection")
    if not isinstance(selection, dict):
        raise ValueError("Pipeline selections are required")
    selection = {key: value for key, value in selection.items()
                 if key in {"tracking", "skeleton", "robot", "retarget", "sourceMethod", "sourceScene", "physics", "improve", "prefixPolicy", "referencePolicy", "correctionProfile", "proposal", "object", "sceneSet", "scene", "environment", "engine", "executionLocation", "isaacVersion", "outputHz", "trackingGridSha256", "placementVersion", "output", "seed", "sizeMin", "sizeMax", "augmentationEnabled", "augmentationVariant", "abcNativeMinutes", "abcNativeDeadlineEpoch", "abcStopAfter", "abcReuseBReportSha256", "abcFreshB", "abcSingleCAttempt", "forceFreshA", "abcRegionTrial", "abcArchiveReplay", "abcGeometryMethod", "upstreamModel", "upstreamSupport", "upstreamCamera"}}
    stage = request["stage"]
    # An upstream node receives only its own options and declared input pins.
    if stage in {'input', 'tracking', 'skeleton', 'source_physics'}:
        fields = {
            'input': set(),
            'tracking': {'tracking', 'outputHz'},
            'skeleton': {'skeleton', 'outputHz'},
            'source_physics': {'tracking', 'skeleton', 'sourceMethod', 'sourceScene',
                               'outputHz', 'trackingGridSha256', 'placementVersion',
                               'engine', 'isaacVersion', 'executionLocation', 'forceFreshA',
                               'upstreamModel', 'upstreamSupport', 'upstreamCamera'},
        }[stage]
        selection = {key: value for key, value in selection.items()
                     if key in fields or key.startswith('abc')}
    elif stage in {'retarget', 'physics', 'objects', 'scene'}:
        # 08 algorithms and their tuning are not inputs of 05 or scene configuration.
        for key in ('improve', 'correctionProfile', 'proposal'):
            selection.pop(key, None)
    for value in selection.values():
        if not isinstance(value, (str, int, float)) or len(str(value)) > 128 or isinstance(value, (int, float)) and not math.isfinite(value):
            raise ValueError("Invalid pipeline selection value")
    if stage == 'source_physics':
        selection.setdefault('engine', 'isaac')
        selection.setdefault('isaacVersion', '6.1.0')
    elif stage not in {'input', 'tracking', 'skeleton'}:
        selection.setdefault('robot', 'fr3_sharpa_right')
        selection.setdefault('engine', 'isaac' if selection['robot']=='fr3_sharpa_right' else 'mujoco')
    if selection.get('executionLocation','remote') not in ('local','remote'):raise ValueError('Unknown physics execution location')
    selection.setdefault('outputHz', 30)
    if type(selection['outputHz']) is not int or selection['outputHz'] != 30:
        raise ValueError('Stage04 and downstream outputs require the 30Hz output contract; source observation sampling is separate.')
    if stage not in {'input', 'tracking', 'skeleton', 'source_physics'}:
        if selection['robot']=='fr3_sharpa_right':selection.setdefault('improve', 'R0')
        selection=normalize_selection(selection)
    if 'abcArchiveReplay' in selection and (
            selection['abcArchiveReplay'] != 'patch_b23' or stage != 'source_physics'
            or selection.get('sourceMethod') != 'source04_abc' or selection.get('abcNativeMinutes') != 30
            or selection.get('executionLocation') != 'local'
            or any(k in selection for k in ('abcFreshB','abcRegionTrial','forceFreshA','abcReuseBReportSha256','abcStopAfter'))):
        raise ValueError('Frozen replay requires its own local ABC submission')
    # 04 Part A computation method inside source04_abc (joint solver default).
    if 'abcGeometryMethod' in selection and (selection['abcGeometryMethod'] not in ('joint', 'coarse_to_fine')
            or stage != 'source_physics' or selection.get('sourceMethod') != 'source04_abc'):
        raise ValueError('Unknown 04 Part A geometry method')
    if 'abcSingleCAttempt' in selection and (selection['abcSingleCAttempt'] is not True
            or stage!='source_physics' or selection.get('sourceMethod')!='source04_abc'):
        raise ValueError('A single C trial requires the 04 ABC entry')
    if 'forceFreshA' in selection and (type(selection['forceFreshA']) is not bool
            or stage != 'source_physics' or selection.get('sourceMethod') != 'source04_abc'
            or (selection['forceFreshA'] and 'abcReuseBReportSha256' in selection)):
        raise ValueError('Fresh A requires the 04 ABC entry and an unpinned B')
    if 'abcRegionTrial' in selection and (selection.get('forceFreshA') is not True
            or not isinstance(selection['abcRegionTrial'], str)
            or not re.fullmatch('[0-9a-f]{64}', selection['abcRegionTrial'])):
        raise ValueError('A registered contact-region trial requires fresh 04 ABC')
    if 'abcFreshB' in selection and (selection['abcFreshB'] is not True or stage!='source_physics' or selection.get('sourceMethod')!='source04_abc' or 'abcReuseBReportSha256' in selection):
        raise ValueError('Fresh B and reuse of a pinned B are mutually exclusive')
    if 'abcReuseBReportSha256' in selection:
        digest=selection['abcReuseBReportSha256']
        if stage!='source_physics' or selection.get('sourceMethod')!='source04_abc' or not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Expected an immutable B qualification digest for 04 ABC')
    if 'abcStopAfter' in selection and (selection['abcStopAfter'] not in ('A', 'B') or stage != 'source_physics' or selection.get('sourceMethod') != 'source04_abc'):
        raise ValueError('The A / B endpoint applies only to the unified 04 ABC method')
    if 'abcNativeDeadlineEpoch' in selection:
        end=selection['abcNativeDeadlineEpoch']
        if selection.get('abcNativeMinutes')!=30 or type(end) not in (int,float) or not math.isfinite(end) or end<=0:
            raise ValueError('Invalid shortened ABC execution deadline')
    if 'abcNativeMinutes' in selection and (type(selection['abcNativeMinutes']) is not int
            or selection['abcNativeMinutes'] != 30 or stage != 'source_physics'
            or selection.get('sourceMethod') != 'source04_abc' or selection.get('executionLocation') != 'local'
            or selection.get('engine') != 'isaac'):
        raise ValueError('一次 ABC 原生执行仅适用于所选的本地 04，物理阶段共用 30 分钟。')
    method_scope = request.get("methodScope", "selected")
    if not isinstance(method_scope, str) or method_scope not in {"selected", "all"} or method_scope == "all" and stage != "improve":
        raise ValueError("All-method execution is supported only for stage 08")
    continuation = request.get('continueSource04JobID')
    if 'continueSource04JobID' in request:
        if stage != 'source_physics':
            raise ValueError('继续修复只适用于 04 原动作物理还原。')
        if not isinstance(continuation, str) or not re.fullmatch(r'multifinger-[a-f0-9]{16}', continuation):
            raise ValueError('继续修复需要有效的 04 初次物理执行 ID。')
        clips = body.get('clips')
        if not isinstance(clips, list) or len(clips) != 1 or not isinstance(clips[0], str) or not clips[0]:
            raise ValueError('继续修复必须绑定一个录制片段。')
    all_methods = method_scope == "all"
    track = selection.get("tracking", DEFAULT_TRACKING)
    hand = selection.get("skeleton", "human_sdk")
    if (stage in {'source_physics','retarget','improve'} and selection.get('sourceMethod', PLACEMENT_METHOD)==PLACEMENT_METHOD
            and selection.get('placementVersion','current')!='current'):
        raise ValueError('历史放置版本仅供回放，不能作为新计算或 05 的输入。')
    robot = selection.get('robot')
    isaac = robot == 'fr3_sharpa_right' and selection['engine'] == 'isaac'
    if isaac:
        from isaac_runtime_contract import version
        selection['isaacVersion'] = version(selection)
    chained_target = (isaac and selection.get('executionLocation') == 'local'
                      and selection.get('isaacVersion') == '6.1.0'
                      and selection.get('sourceMethod') == PLACEMENT_METHOD
                      and stage == 'retarget')
    if stage == 'retarget' and 'sourceMethod' in selection:
        validate_source_method(selection['sourceMethod'])
    if continuation is not None:
        selection['sourceMethod'] = validate_source_selection(selection)
        selection.pop('sourceScene', None)
        method = 'pipeline_source_physics'
        return dict(stage=stage, methodScope=method_scope, selection=selection,
                    continueSource04JobID=continuation, chainedTargetTask=False, retargetTrackId=track,
                    steps=[dict(methodId=method, dependsOn=[], automaticDependency=False,
                                packageIds=[], packageLabel=None)], requestedMethods=[method],
                    packagePlan=[], selectedNodeInputs=dict(tracking=track,skeleton=hand))
    scoped = body.get('segment') is not None or body.get('segments') is not None
    if scoped and ((stage == 'tracking' and track == 'object_rgbd_mesh')
                   or (stage == 'skeleton' and hand == 'human_rgbd_landmarks')):
        method = 'pipeline_recording_perception'
        step = dict(methodId=method,dependsOn=[],automaticDependency=False)
        return dict(stage=stage,selection=selection,methodScope=method_scope,steps=[step],requestedMethods=[method],
                    retargetTrackId=track,packagePlan=[],executionKind='imported_rgbd')
    if scoped and isaac and selection.get('executionLocation') == 'local' and stage in {'retarget', 'improve'}:
        from workflow_target_handoff import variant_selection
        if (selection.get('isaacVersion') != '6.1.0' or selection.get('sourceMethod') != PLACEMENT_METHOD
                or selection.get('retarget','robot_topo') != 'robot_topo'
                or selection.get('object','recorded') != 'recorded'
                or selection.get('environment','normal') != 'normal'):
            raise ValueError('本地 05／08 需要 Isaac 6.1、匹配的 04 放置回执、录制原物体及 FR3＋Sharpa 功能重求解。')
        baseline = dict(selection, physics='R0', improve='R0')
        if stage == 'improve':
            if selection.get('augmentationEnabled') is not True:
                raise ValueError('08 增广已关闭。')
            if method_scope != 'selected':
                raise ValueError('本地 08 请单选一个场景增广，单次与批量使用同一入口。')
            if selection.get('sceneSet', 'deployment') not in ('native_local', 'deployment'):
                raise ValueError('所选 07 环境暂无本地增广执行器。')
            if selection.get('sceneSet') == 'native_local' and selection.get('scene') in ('near-left', 'near-tilt'):
                selection['augmentationVariant'] = selection['scene']
            baseline = dict(baseline, sceneSet='deployment', object='recorded', environment='normal', seed=26102901)
            baseline.pop('scene', None)
            selection = variant_selection(selection)
            if (selection['sceneSet'], selection['scene']) == (baseline.get('sceneSet'), baseline.get('scene')):
                raise ValueError('08 增广场景必须不同于 05 基线场景。')
        else:
            selection = baseline
        methods = ['pipeline_isaac_retarget', 'pipeline_isaac_r0']
        steps = [dict(methodId=key, dependsOn=methods[:i], automaticDependency=i == 0)
                 for i, key in enumerate(methods)]
        return dict(stage=stage, selection=selection, steps=steps, methodScope=method_scope,
                    requestedMethods=methods, retargetTrackId=track, packagePlan=[],
                    executionKind='native_target', reuseSource04=True,
                    augmentationBaseline=baseline if stage == 'improve' else None)
    if scoped and stage == 'output':
        if selection.get('augmentationEnabled') is False:
            selection['improve'] = 'R0'
        method = 'pipeline_bound_export'
        step = dict(methodId=method, dependsOn=[], automaticDependency=False)
        return dict(stage=stage, selection=selection, steps=[step], requestedMethods=[method],
                    retargetTrackId=track, packagePlan=[], executionKind='export')
    if scoped and stage in {'objects', 'scene'}:
        method = 'pipeline_object_config' if stage == 'objects' else 'pipeline_scene_config'
        step = dict(methodId=method, dependsOn=[], automaticDependency=False)
        return dict(stage=stage, selection=selection, steps=[step], requestedMethods=[method],
                    retargetTrackId=track, packagePlan=[], executionKind='configuration')
    if stage == 'skeleton':
        from workflow_method_registry import segment_runner
        # Every 03 method executed by the 03 segment runner plans as the 03 hand step (human_emf producer).
        producer_hand = ('human_emf' if isinstance(hand, str) and segment_runner('skeleton', hand) == 'hand03_segment'
                         else HAND_DERIVED_METHODS.get(hand, hand))
        for method, (_, produced_hand, hz) in HAND_STEPS.items():
            if produced_hand == producer_hand:
                return dict(stage=stage, selection=selection, methodScope=method_scope,
                            steps=[dict(methodId=method, dependsOn=[], automaticDependency=False,
                                        packageIds=[], packageLabel=f'03 · {hz} Hz')],
                            requestedMethods=[method], retargetTrackId=track, packagePlan=[],
                            selectedNodeInputs=dict(skeleton=hand))
    if stage == 'tracking' and selection.get('outputHz') == 30 and track in TRACKING_30HZ:
        # The selected method plans alone (the old-clip chain that started from V6 retired with V6; registered segments
        # replace this step with their own row in batch_jobs.segment_plan).
        steps = [dict(methodId='source30_'+track, dependsOn=[], automaticDependency=False, packageIds=[],
                      packageLabel='02 · 30 Hz')]
        return dict(stage=stage, selection=selection, methodScope=method_scope, steps=steps,
                    requestedMethods=[step['methodId'] for step in steps], retargetTrackId=track,
                    packagePlan=[], selectedNodeInputs=dict(tracking=track))
    arm = selection.get("retarget", "robot_topo")
    if selection.get('augmentationEnabled') is False and stage == 'output':
        selection['improve'] = 'R0'
    if stage == "output" and selection.get("output") == "workflow":
        return {"stage":stage,"selection":selection,"steps":[{"methodId":"pipeline_export","dependsOn":[],"automaticDependency":False}],
                "retargetTrackId":track,"requestedMethods":["pipeline_export"]}
    if selection.get('engine')=='mujoco' and selection.get('executionLocation')=='remote' and stage in {'retarget','physics','improve','scene','output'}:
        raise ValueError('远程MuJoCo执行器未接通；不会自动在本地执行。')
    if isaac and not chained_target and selection.get('executionLocation')=='local' and stage in {'retarget','physics','improve','scene','output'} and not (stage == 'output' and selection.get('output') == 'interaction'):
        raise ValueError('本地05／08目标手物理执行适配尚未接通；未改为远程执行。04请使用独立源手入口。')
    if stage not in {'input','skeleton'} and track not in TRACKS:
        raise ValueError("所选追踪方法尚无计算器，不能自动补造输入。")
    # 04 reads the selected 03 hand by port, not by method id: any 03 method run by the 03 segment runner that outputs
    # hand30 (per the registry) is accepted; its frozen source is built from that method's 30 Hz pointer
    # (source04_seg_source.pointers_for). The user's 03 selection picks it; clean_v2 is only the default.
    if stage not in {'input','tracking'} and hand not in {"human_sdk", "human_emf"} and not (
            stage == 'source_physics' and hand in hand30_methods()):
        raise ValueError("所选骨架来源尚未接入自动计算。")
    if stage in {'retarget','physics','improve','scene','output'} and arm not in {"robot_topo", "robot_direction"}:
        raise ValueError("Unsupported retarget solver")
    if stage == 'retarget' and selection.get('object', 'recorded') != 'recorded':
        raise ValueError('Target object replacement is not connected to retargeting; select the recorded object.')
    if stage in {"retarget", "physics", "improve", "objects", "scene", "output"} and robot not in {"wujihand2_left", "fr3_sharpa_right"}:
        raise ValueError("该本体尚未接入当前来源的重定向与物理计算。")
    if stage in {"retarget", "physics", "improve", "objects", "scene", "output"}:
        if (robot == 'fr3_sharpa_right' and not isaac) or (robot == 'wujihand2_left' and selection['engine'] != 'mujoco'):
            raise ValueError("FR3＋Sharpa requires Isaac; Wuji requires its explicit MuJoCo route. No embodiment or backend substitution is allowed.")
        if isaac and arm != 'robot_topo':
            raise ValueError('Isaac currently uses functional_object_relative_right_v1; the direction solver is not connected for Sharpa.')
    if stage in {"objects", "scene", "output"} and selection.get("object", "recorded") not in {"recorded", "white_cup_2"}:
        raise ValueError("替换对象尚缺匹配的碰撞网格／接触重解入口；配置可保存，不能假称已完成泛化。")
    if stage == "scene" and not (isaac and selection.get('sceneSet','deployment') in {'deployment','native_local'}):
        raise ValueError('Stage 07 currently executes the Isaac deployment baseline or native_local interface probes; source_scene and random100 remain preview-only.')
    if stage == "objects":
        raise ValueError("对象配置可保存；对象替换后的接触与动作泛化执行器尚未接入。")
    needs_robot = stage in {"retarget", "physics", "improve", "scene", "output"} and not (stage == "output" and selection.get("output") == "interaction")
    needs_physics = (chained_target or stage in {"physics", "improve", "scene", "output"}) and needs_robot
    if isaac and needs_robot and selection.get('sceneSet')=='native_local':
        if selection.get('scene') not in NATIVE_SCENES:
            raise ValueError('Select a connected native local scene: baseline, near-left or near-tilt.')
        seed=selection.get('seed')
        if isinstance(seed,bool) or not isinstance(seed,int) or not 0<=seed<=2**31-1:
            raise ValueError('Native local scenes require an integer seed from 0 to 2147483647.')
        if selection.get('environment','normal')!='normal' or selection.get('object','recorded')!='recorded':
            raise ValueError('Native local scenes currently execute the recorded cup in the normal environment only.')
    if needs_physics:
        if selection.get('sceneSet', 'deployment') not in ({'deployment', 'source_scene','native_local'} if isaac else {'deployment', 'source_scene'}):
            raise ValueError('Selected scene has not been executed; use the default model environment or connect its solver first.')
        if selection.get('object', 'recorded') != 'recorded':
            raise ValueError('Object replacement requires a new contact solve; select the recorded object.')
        if isaac and selection.get('environment', 'normal') != 'normal':
            raise ValueError('The selected environment has not been executed by the current Isaac route.')
    variant = "R0" if chained_target else selection.get("improve", "contact") if stage in {"improve", "output"} else selection.get("physics", "R0")
    if stage == 'physics' and variant != 'R0':
        raise ValueError('Stage 05 is the R0 baseline; select corrections or search in stage 08.')
    if selection.get('prefixPolicy','trim_preparation') not in {'keep_full','trim_preparation'}:
        raise ValueError('Invalid preparation-window policy')
    if selection.get('referencePolicy','bounded_completion') not in {'bounded_completion','observed_only','sparse_anchors'}:
        raise ValueError('Invalid simulation reference policy')
    if needs_physics and not all_methods and variant not in {"R0", *IMPROVEMENT_VARIANTS}:
        raise ValueError("该修复版本目前只有具名历史结果，尚无通用执行器；可查看缓存，不能自动套用专项。")
    if needs_physics and isaac and not all_methods and variant != 'R0':
        raise ValueError('Isaac currently executes R0 only. Bounded contact correction and CEM are not yet connected for FR3＋Sharpa.')
    if needs_robot and hand == "human_emf" and arm != "robot_topo":
        raise ValueError("缺少计算包：EMF手型的方向法求解器；请在04选择已接通的求解器。")
    steps = []
    selected_methods=([hand] if stage not in {'input','tracking'} else [])+([track] if stage not in {'input','skeleton'} else [])
    if needs_physics and not isaac:
        selected_methods += ['pipeline_physics_contact','pipeline_physics_cem'] if all_methods or variant=='cem' else ['pipeline_physics_contact'] if variant=='contact' else []
        if (all_methods or variant!='R0') and selection.get('referencePolicy','bounded_completion') in {'bounded_completion','sparse_anchors'}:selected_methods.append('pipeline_complete_motion')
        if (all_methods or variant=='cem') and selection.get('proposal')=='local_proxy':selected_methods.append('pipeline_physics_world_model')
    uses_frozen_30hz = stage == 'source_physics' or chained_target
    packages=[] if uses_frozen_30hz else component_plan(selected_methods)

    def add(mid, dependencies=()):
        if not any(step["methodId"] == mid for step in steps):
            produced=list(EXECUTORS.get(mid, ()))
            steps.append({"methodId": mid, "dependsOn": list(dependencies), "automaticDependency": True,
                "packageIds":produced,"packageLabel":'计算包 · '+ ' / '.join(produced) if produced else None})

    if stage != "input" and not uses_frozen_30hz:
        add("object_v5_posterior")
    if stage not in {"input", "skeleton"} and not uses_frozen_30hz:
        if track in {"object_v5_forward", "object_generic_contact_motion"}:
            add("object_v5_forward", ["object_v5_posterior"])
        if track == "object_generic_contact_motion":
            add(track, ["object_v5_posterior", "object_v5_forward"])
    if hand == "human_emf" and stage not in {"input", "tracking"} and not uses_frozen_30hz:
        # 03 is upstream of 02 (01 -> 03 -> 02 -> 04); the old-clip 02 chain it used to wait on retired with V6.
        add("human_emf", [])
    if stage == 'source_physics' or chained_target:
        selection['sourceMethod'] = validate_source_selection(selection)
        selection.pop('sourceScene', None)
        add('pipeline_source_physics')
    if needs_robot:
        dependencies = [] if uses_frozen_30hz else [track] + (["human_emf"] if hand == "human_emf" else [])
        if isaac:
            add('pipeline_isaac_retarget', dependencies + (['pipeline_source_physics'] if chained_target else []))
        else:
            add("pipeline_retarget_v6", dependencies)
            add("pipeline_preview", [steps[-1]["methodId"]])
    if needs_physics and isaac:
        add('pipeline_isaac_r0', ['pipeline_isaac_retarget'])
    elif needs_physics:
        dependencies = ["pipeline_retarget_v6", "pipeline_preview"]
        for current in IMPROVEMENT_VARIANTS if all_methods else (variant,):
            repair_dependencies=dependencies
            if current!='R0' and selection.get('referencePolicy','bounded_completion') in {'bounded_completion','sparse_anchors'}:
                add('pipeline_complete_motion',dependencies)
                repair_dependencies=['pipeline_complete_motion']
            if current in {'contact','cem'}:
                add('pipeline_physics_contact',repair_dependencies)
                if current=='cem':
                    add('pipeline_physics_cem',repair_dependencies+['pipeline_physics_contact'])
                    if selection.get('proposal')=='local_proxy':add('pipeline_physics_world_model',repair_dependencies+['pipeline_physics_cem'])
            else:
                add("pipeline_physics_r0", dependencies)
    # Export completed artifacts and missing-input receipts independently of
    # strict R0; failed measurements must remain visible without hiding repairs.
    if stage == 'output' or (not scoped and stage != 'source_physics' and not chained_target):
        add('pipeline_isaac_export' if isaac and needs_robot else 'pipeline_export')
    node_inputs = {key: selection[key] for key in ('tracking','skeleton','robot','retarget')
                   if key in selection}
    if steps:
        steps[-1]["automaticDependency"] = False
    return {"stage": stage, "methodScope": method_scope, "selection": selection, "steps": steps, "chainedTargetTask": chained_target,
            "packagePlan":packages,"selectedNodeInputs":node_inputs,
            "legacyBundledExecutor":dict(executor='object_v5_posterior',outputs=list(EXECUTORS['object_v5_posterior'])),
            "retargetTrackId": track, "requestedMethods": [step["methodId"] for step in steps]}
