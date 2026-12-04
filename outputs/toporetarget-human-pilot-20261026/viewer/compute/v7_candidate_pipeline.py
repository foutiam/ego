"""V7 source-only candidate-first review runner; never opens an old pose track."""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import threading
import time

V=Path(__file__).resolve().parents[1]
ROOT=V.parents[2]
sys.path[:0]=[str(V/'compute'),str(ROOT/'code'),str(ROOT/'scripts')]
import cv2
import numpy as np
import scipy
from ego_object_priors import resolve as resolve_object
from generic_cup_estimator import CupModel
from source_clock_30hz import source_clock_30hz,build_source_30hz
from v7_source_inputs import SourceInputs,NoOldObjectRead,digest
from v7_candidate_sequence import select,conditional_gaps,motion_audit,point,CONFIG as PATH_CONFIG
from v7_mask_annotations import source_mask_anomalies
from v7_depth_evidence import prepare as prepare_depth,assess as assess_depth,CONFIG as DEPTH_CONFIG
from v7_cloud_cache import source_key as cloud_source_key
from v7_repair_binding import bind_repairs,repaired_eyes
from v7_model_mask_binding import bind_model_masks,model_mask_eyes
from v7_stereo_pointcloud import StereoCloud
from anchored_contact_tracker import DEFAULTS as LIMITS
from contact_visual_v7 import write_progress

MID='object_contact_v7'
SOLVER_VERSION='candidate-first-joint-gap-v7p4'
MODEL_MASK_SOLVER_VERSION='candidate-first-model-mask-joint-v7p6'
HAND_JOINT_SOLVER_VERSION='candidate-first-visual-hand-grid-joint-v7p11'
SOURCE_MASK_JOINT_SOLVER_VERSION='candidate-first-visual-hand-grid-joint-v7p12'
AUTOMATIC_MASK_JOINT_SOLVER_VERSION='candidate-first-visual-hand-grid-joint-v7p13'
CONTACT_MEMORY_SOLVER_VERSION='candidate-first-local-wrist-contour-v7p48'
CACHE_COMPATIBLE_SOLVERS={CONTACT_MEMORY_SOLVER_VERSION,'candidate-first-single-eye-grasp-handoff-v7p47','candidate-first-stationary-pickup-boundary-v7p46','candidate-first-verified-precontact-rest-v7p45','candidate-first-phase-support-continuity-v7p44','candidate-first-witnessed-release-v7p43','candidate-first-phase-bound-release-v7p42','candidate-first-supported-release-v7p41','candidate-first-grasp-directed-axis-v7p40','candidate-first-directed-axis-v7p39','candidate-first-attributed-depth-mixed-window-v7p38','candidate-first-single-view-grasp-v7p37','candidate-first-midgrasp-stereo-v7p36','candidate-first-editor-stationary-v7p35','candidate-first-editor-model-v7p34','candidate-first-cross-release-v7p33','candidate-first-bracketed-release-v7p32','candidate-first-bracketed-wrist-grasp-v7p31','candidate-first-wrist-center-visual-axis-v7p30','candidate-first-wrist-center-visual-axis-v7p29','candidate-first-precontact-handoff-v7p28','candidate-first-precontact-handoff-v7p27','candidate-first-precontact-occlusion-v7p26','candidate-first-precontact-memory-v7p25','candidate-first-bilateral-cup-rim-v7p24','candidate-first-batched-motion-v7p23','candidate-first-boundary-stereo-v7p22','candidate-first-boundary-stereo-v7p21','candidate-first-release-bridge-v7p20','candidate-first-stereo-mask-rank-v7p19','candidate-first-stationary-joint-v7p18','candidate-first-forward-grasp-v7p17','candidate-first-contact-memory-v7p14','candidate-first-contact-memory-v7p15','candidate-first-contact-memory-v7p16','source-stereo-candidate-first-v5','source-stereo-candidate-first-v6',
                          'source-stereo-candidate-first-v7','candidate-first-bilateral-v7p1',
                          'candidate-first-temporal-mask-v7p2','candidate-first-stereo-supported-v7p3',
                          'candidate-first-model-mask-joint-v7p5','candidate-first-visual-hand-joint-v7p7',
                          'candidate-first-visual-hand-grid-joint-v7p8','candidate-first-visual-hand-grid-joint-v7p9',
                          'candidate-first-visual-hand-grid-joint-v7p10',
                          SOLVER_VERSION,MODEL_MASK_SOLVER_VERSION,HAND_JOINT_SOLVER_VERSION,SOURCE_MASK_JOINT_SOLVER_VERSION,
                          AUTOMATIC_MASK_JOINT_SOLVER_VERSION}


def jsonable(value):
    if isinstance(value,np.ndarray):return jsonable(value.tolist())
    if isinstance(value,np.generic):return jsonable(value.item())
    if isinstance(value,float) and not np.isfinite(value):return None
    if isinstance(value,dict):return {str(k):jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [jsonable(v) for v in value]
    if isinstance(value,Path):return str(value)
    return value


def save(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    if path.exists():raise FileExistsError(path)
    tmp.write_text(json.dumps(jsonable(value),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(path)


def accepted(candidate):
    value=candidate.get('accepted',candidate.get('preaccept',candidate.get('visual_supported',False)))
    return isinstance(value,(bool,np.bool_)) and bool(value)


def blank(i,t,reason):
    return dict(index=i,time_s=float(t),valid=False,center_reference_m=None,axis_reference=None,
        methodId=MID,mode='unknown',candidate_source=None,candidate_count=0,visual_update_accepted=False,
        visual_rejection_reason=reason,conditional_prediction=False,uses_future_observations=False,
        geometry_qualified=False,pose_valid_for_retargeting=False,axial_yaw_observable=False,
        old_object_pose_used=False,uncertainty_semantics='not_observed_unknown_no_invented_pose',
        confidence=dict(score=0.,calibrated=False,is_probability=False,grade='unknown'),
        actual_3d_error_mm=None,contact_mode_hypothesis='unknown',motion_check=None)


def source_quality(candidate):
    views=candidate.get('views') or []
    if isinstance(views,dict):
        values=[views.get(eye,{}).get('holdout',{}).get('contour_median_px') for eye in ('left','right')]
        metric='mean_of_each_eye_reserved_contour_median_px'
    else:
        values=[v.get('exposed_edge_rms_px',v.get('edge_rms_px')) for v in views]
        metric='mean_of_each_eye_edge_rms_px'
    valid=[float(x) for x in values if x is not None and np.isfinite(x)]
    average=float(np.mean(valid)) if valid else None
    score=float(1/(1+average/4.)) if average is not None and len(valid)==2 else 0.
    depth=candidate.get('stereo_depth_check') or {}
    if depth.get('status')=='screened':
        score*=1/(1+depth['weighted_q25_mm']/20.)
        if depth.get('gross_conflict'):score=min(score,.15)
    return dict(score=score,calibrated=False,is_probability=False,
        stereo_depth_conflict=bool(depth.get('gross_conflict',False)),
        grade='engineering_high' if score>=.6 else 'engineering_medium' if score>=.3 else 'low',
        semantics='same_observation_image_quality_not_accuracy_probability',
        both_eye_image_error_px=average,image_error_metric=metric,actual_3d_error_mm=None)


BOUNDARY_STEREO_LIMITS = dict(max_heldout_contour_median_px=4., min_heldout_foreground_overlap=.80,
                              max_depth_median_mm=12., min_depth_near_fraction=.50)


def boundary_stereo_supported(candidate, evidence):
    depth = evidence.get('weighted_median_mm')
    near = evidence.get('weighted_within_12mm')
    if (evidence.get('status') != 'screened' or evidence.get('gross_conflict') is not False or
            depth is None or not 0. <= depth <= BOUNDARY_STEREO_LIMITS['max_depth_median_mm'] or
            near is None or not BOUNDARY_STEREO_LIMITS['min_depth_near_fraction'] <= near <= 1.):
        return False
    views = candidate.get('views') or {}
    for eye in ('left', 'right'):
        holdout = views.get(eye, {}).get('holdout', {})
        contour = holdout.get('contour_median_px')
        overlap = holdout.get('foreground_within_4px_fraction')
        if (holdout.get('foreground_samples', 0) < 6 or
                contour is None or not 0. <= contour <= BOUNDARY_STEREO_LIMITS['max_heldout_contour_median_px'] or
                overlap is None or not BOUNDARY_STEREO_LIMITS['min_heldout_foreground_overlap'] <= overlap <= 1.):
            return False
    return True


def apply_depth_screen(model,candidates,context,strict=False,*,require_boundary_evidence=False):
    """Screen depth and require positive bilateral evidence for nominated edge masks."""
    output=[]
    for original in candidates:
        candidate=dict(original)
        image_ok=bool(candidate.get('image_accepted',accepted(candidate)))
        image_cost=float(candidate.get('image_cost',candidate.get('cost',0.)))
        image_reason=candidate.get('image_rejection_reason',candidate.get('rejection_reason'))
        image_causes=list(candidate.get('image_rejection_causes',candidate.get('rejection_causes') or []))
        candidate.update(image_accepted=image_ok,image_cost=image_cost,image_rejection_reason=image_reason,
                         image_rejection_causes=image_causes)
        evidence=assess_depth(model,point(candidate),context)
        candidate['stereo_depth_check']=evidence
        conflict=bool(evidence.get('status')=='screened' and evidence.get('gross_conflict'))
        # LR-consistent, textured stereo can still be a wrong correspondence or
        # attached support. Optional strict screening is explicitly disclosed.
        if strict and conflict:
            image_causes.append('strict_stereo_depth_conflict')
        boundary_ok = (not require_boundary_evidence or
                       (image_ok and boundary_stereo_supported(candidate, evidence)))
        if require_boundary_evidence:
            candidate['boundary_same_exposure_stereo_supported'] = boundary_ok
            if not boundary_ok:
                image_causes.append('boundary_same_exposure_stereo_support_insufficient')
        else:
            candidate.pop('boundary_same_exposure_stereo_supported', None)
        candidate['accepted']=bool(image_ok and not (strict and conflict) and boundary_ok)
        candidate['preaccept']=candidate['accepted']
        candidate['depth_conflict_warning']=conflict
        candidate['rejection_causes']=image_causes
        candidate['rejection_reason']='; '.join(candidate['rejection_causes']) or image_reason
        candidate['cost']=image_cost+(evidence.get('candidate_cost_addition',0.) if evidence.get('status')=='screened' else 0.)
        output.append(candidate)
    return output


def enrich_grid(frame,rows,first,last,annotation_slots):
    left,right=frame['source_left_index'],frame['source_right_index'];a,b=rows[left],rows[right]
    score=min(a['confidence']['score'],b['confidence']['score']) if frame['valid'] else 0.
    gap=frame['source_right_time_s']-frame['source_left_time_s']
    if frame['interpolated']:score*=max(0.,1.-gap/.2)
    def evidence(row):
        return dict(source_index=row['index'],mode=row['mode'],candidate_source=row['candidate_source'],
                    visual_update_accepted=row.get('visual_update_accepted'),
                    visual_rejection_reason=row.get('visual_rejection_reason'),
                    conditional_prediction=row.get('conditional_prediction'),
                    hand_attachment_used=row.get('hand_attachment_used'), memory_anchor_indices=row.get('memory_anchor_indices'),
                    precontact_stationary=row.get('precontact_stationary',False),
                    contact_axis_source=row.get('contact_axis_source'),
                    grasp_support_indices=row.get('grasp_support_indices'),
                    release_observed_position=row.get('release_observed_position'),
                    stationary_joint_anchor_indices=row.get('stationary_joint_anchor_indices'),
                    stereo_depth_check=row.get('stereo_depth_check'),
                    tracking_quality_state=row.get('tracking_quality_state'),
                    temporal_mask_conditioned=row.get('mode')=='v7_temporal_mask_conditioned_stereo_candidate',
                    human_reported_mask_issue=row.get('human_reported_mask_issue',False),
                    confidence=row.get('confidence'),actual_3d_error_mm=None)
    frame.update(methodId=MID,coverage_status='attempted' if first<=left<=right<=last else 'outside_requested_scope',
        old_object_pose_used=False,uses_future_observations=bool(frame['valid'] and
            (frame['interpolated'] or a['uses_future_observations'] or b['uses_future_observations'])),
        conditional_prediction=bool(frame['valid'] and (frame['interpolated'] or
            a['conditional_prediction'] or b['conditional_prediction'])),
        confidence=dict(score=score,calibrated=False,is_probability=False,
            semantics='weaker_anchor_engineering_quality_with_interpolation_gap_penalty_not_probability'),
        left_candidate_evidence=evidence(a),right_candidate_evidence=evidence(b),
        user_reported_mask_issue_at_grid=frame['index']+1 in annotation_slots,
        actual_3d_error_mm=None,new_human_observation=False,axial_yaw_observable=False)
    return frame


def cached_repair_cloud(previous,applied,cached_audit):
    detail=(previous or {}).get('temporal_mask_repair') or {}
    old={x['eye']:x for x in detail.get('repairs',[])}
    current={x['eye']:x for x in applied}
    if set(old)!=set(current):return None
    for eye in current:
        if any(old[eye][k]['sha256']!=current[eye][k]['sha256'] for k in ('mask','visible_boundary','unknown_cut')):
            return None
    path_value=(detail.get('stereo_depth_evidence') or {}).get('cloud_path')
    if not path_value:return None
    path=Path(path_value).resolve()
    proof={str(_data_root.resolve(x['path']).resolve()):x['sha256'] for x in cached_audit.get('sourceBindings',[])}
    if not path.is_file() or str(path) not in proof or digest(path)!=proof[str(path)]:return None
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!={'points','report_json'}:raise ValueError('Cached repaired cloud contains non-raw data')
        points=z['points'];report=json.loads(str(z['report_json'].item()))
    return points,report,path,proof[str(path)]


def cached_repair_candidates(previous,applied,cached_audit,corrected,edge_code_hash):
    detail=(previous or {}).get('temporal_mask_repair') or {};edge=detail.get('stereo_supported_edges') or {}
    if edge.get('code_sha256')!=edge_code_hash:return None
    saved={x['eye']:x for x in detail.get('repairs',[])};current={x['eye']:x for x in applied}
    if set(saved)!=set(current):return None
    if any(saved[e][k]['sha256']!=current[e][k]['sha256'] for e in current for k in ('mask','visible_boundary','unknown_cut')):return None
    proof={str(_data_root.resolve(x['path']).resolve()):x['sha256'] for x in cached_audit.get('sourceBindings',[])}
    derived=[dict(e) for e in corrected]
    for decision in edge.get('eyes',[]):
        generated=decision.get('generated')
        if not generated:continue
        p=_data_root.resolve(generated['path']).resolve()
        if not p.is_file() or proof.get(str(p))!=generated['sha256'] or digest(p)!=generated['sha256']:return None
        if decision['eye'] in current:
            record=next(e for e in derived if e['eye']==decision['eye'])
            record.update(visible_boundary_path=str(p),visible_boundary_sha256=generated['sha256'])
    candidates=[dict(c) for c in previous['candidates'] if c.get('mask_repair_conditioned')]
    if len(candidates)!=detail.get('candidate_count') or not candidates:return None
    return derived,candidates,edge,detail.get('generation',{}),proof


def stereo_cloud_input(points,eyes):
    return dict(points_reference_m=points,coordinate_system='recording_reference',inferred_correspondence=True,
                device_ns=[e['device_ns'] for e in eyes],source_paths=[e['source_image'] for e in eyes],
                source_image_sha256=[digest(e['source_image']) for e in eyes],
                source_mask_sha256=[digest(e['mask_path']) for e in eyes])


def bind_edge_outputs(src,original,derived,only_eyes):
    output=[]
    if len(original)!=len(derived):raise ValueError('Stereo-supported eyes changed')
    for before,after in zip(original,derived):
        if before['eye']!=after['eye']:raise ValueError('Stereo-supported eye order changed')
        eye=dict(after) if before['eye'] in only_eyes else dict(before)
        if eye.get('visible_boundary_path')!=before.get('visible_boundary_path'):
            p=_data_root.resolve(eye['visible_boundary_path']).resolve(strict=True)
            sha=eye.get('visible_boundary_sha256')
            if not sha or digest(p)!=sha:raise ValueError('Stereo-supported edge checksum mismatch')
            src.proof[str(p)]=sha
        output.append(eye)
    return output


def selection_bank(candidates,user_reported_mask_issue,repair_eyes):
    """Keep original proposals for audit; annotated masks need conditional replacements."""
    if not user_reported_mask_issue:return list(candidates)
    fully_repaired=set(repair_eyes)=={0,1}
    selected=[]
    for candidate in candidates:
        item=dict(candidate)
        if not fully_repaired or not candidate.get('mask_repair_conditioned'):
            item.update(accepted=False,preaccept=False,selection_block_reason='user_reported_unreliable_mask')
        selected.append(item)
    return selected


def grid_motion_guard(frames):
    rejected=[]
    for _ in frames:
        conflicts=[m for m in motion_audit(frames) if not m['passed']]
        if not conflicts:return rejected
        m=conflicts[0];involved=[x for x in (m['previous_index'],m['left_index'],m['right_index']) if x is not None]
        i=min(involved,key=lambda j:(frames[j]['confidence']['score'],-j));old=frames[i]
        old['motion_rejected_candidate']=dict(center_reference_m=old['center_reference_m'],axis_reference=old['axis_reference'],motion=m)
        old.update(valid=False,center_reference_m=None,axis_reference=None,interpolated=False,sample_origin='unknown',
                   conditional_prediction=False,visual_rejection_reason='30hz_motion_veto',
                   confidence=dict(score=0.,calibrated=False,is_probability=False,grade='unknown'))
        rejected.append(dict(index=i,conflict=m))
    raise RuntimeError('Grid motion reconciliation failed')


def input_cache_key(row,eyes,model_shape,calibration_sha,code_hashes,proof,*,cup_support=None):
    files={}
    for e in eyes:
        for name in ('source_image','mask_path','occluder_path','marker_exclusion_path',
                     'visible_boundary_path','unknown_cut_boundary_path','known_background_path',
                     'unknown_mask_path','support_exclusion_path'):
            if e.get(name):
                path=str(Path(e[name]).resolve())
                if path not in proof:raise ValueError('Source was not checked before candidate cache lookup')
                files[path]=proof[path]
    payload=dict(row=row,eyes=eyes,sourceHashes=files,fixedShape=model_shape,calibrationSha256=calibration_sha,
                 candidateCodeHashes=code_hashes,runtime=dict(python=sys.version,opencv=cv2.__version__,
                 numpy=np.__version__,scipy=scipy.__version__))
    if cup_support is not None:
        payload['cupSupport'] = cup_support
    return hashlib.sha256(json.dumps(jsonable(payload),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def editor_anchor_candidates(model, row, eyes, pose, audit, support):
    # The editor pose proposes a local solution. The image and depth gates
    # decide whether it can be used on the tracking timeline.
    from v7_visual_candidates import _fit, evaluate, extract_features
    center, axis = pose
    radius = .5 * max(model.height, 2. * model.rt, 2. * model.rb)
    fits = [('given_pose', pose)]
    if audit.get('cup_support_evidence'):
        from v7_cup_evidence import prepare, evaluate as evaluate_cup
        features, _ = prepare(model, row, eyes, support)
        def assess(candidate):
            return evaluate_cup(model, candidate, features) if features else None
    else:
        features, observation = extract_features(model, row, eyes)
        if observation['status'] != 'usable_stereo_raw_masks':
            return []
        fitted, status, _ = _fit(model, dict(center=center, axis=axis), features,
                                 time.monotonic() + 3., radius)
        if status != 'finite_iterate_after_fit_interruption':
            offset = fitted[0] - center
            fitted_center = center + offset / max(1., np.linalg.norm(offset) / radius)
            fits.append(('stereo_refined', (fitted_center, fitted[1])))
        def assess(candidate):
            return evaluate(model, candidate, features)
    proposals = []
    for name, candidate in fits:
        if float(candidate[1] @ axis) < np.cos(np.pi / 4):
            continue
        evidence = assess(candidate)
        if evidence is not None:
            proposals.append(dict(evidence, point=candidate, candidate_id='editor-model:' + name,
                source='saved_editor_model_with_same_exposure_stereo_check', fit_eye='both',
                initialization_source='saved_editor_model_pose'))
    return proposals


def restrict_editor_anchor(model, proposals, pose):
    center, axis = pose
    radius = .5 * max(model.height, 2. * model.rt, 2. * model.rb)
    for candidate in proposals:
        position, direction = point(candidate)
        if np.linalg.norm(position - center) > radius + 1e-9 or float(direction @ axis) < np.cos(np.pi / 4):
            candidate.update(accepted=False, preaccept=False,
                             editor_prior_rejection='inconsistent_with_saved_editor_model_pose')


def run(clip,job,progress=None,first_slot=1,last_slot=None,context=3,candidate_cache=None,
        cloud_cache=None,mask_issue_slots=None,mask_repair_manifest=None,strict_depth=False,
        model_mask_manifest=None,model_mask_validation=None,joint_attachment=False,source_stereo=False,
        automatic_mask_manifest=None,visual_workers=1,contact_memory=False,depth_workers=1):
    from v7_visual_candidates import generate,extract_features,evaluate,VERSION as CANDIDATE_VERSION
    if type(visual_workers) is not int or not 1<=visual_workers<=8:
        raise ValueError('V7 accepts one to eight visual workers')
    if type(depth_workers) is not int or not 1<=depth_workers<=3:
        raise ValueError('V7 accepts one to three depth workers')
    if bool(model_mask_manifest)!=bool(model_mask_validation):
        raise ValueError('A model-mask manifest and its validation must be supplied together')
    if model_mask_manifest and (cloud_cache or mask_repair_manifest):
        raise ValueError('Model masks cannot share a cloud or repair cache bound to other masks')
    if source_stereo and (model_mask_manifest or cloud_cache):
        raise ValueError('Choose one source of stereo depth for the candidate masks')
    if joint_attachment and (not (model_mask_manifest or source_stereo) or not strict_depth):
        raise ValueError('Joint attachment requires validated model masks and strict depth checks, or source masks with strict stereo depth')
    if automatic_mask_manifest and (not source_stereo or not joint_attachment or mask_repair_manifest):
        raise ValueError('Automatic masks require the source-stereo joint solver')
    if contact_memory and not joint_attachment:
        raise ValueError('Contact memory requires the joint hand and visual source binding')
    if joint_attachment:
        solver_version=(AUTOMATIC_MASK_JOINT_SOLVER_VERSION if automatic_mask_manifest else
                        SOURCE_MASK_JOINT_SOLVER_VERSION if source_stereo else HAND_JOINT_SOLVER_VERSION)
    else:
        solver_version=MODEL_MASK_SOLVER_VERSION if model_mask_manifest else SOLVER_VERSION
    if contact_memory:
        solver_version=CONTACT_MEMORY_SOLVER_VERSION
    if not re.fullmatch(r'[a-z][a-z0-9_-]{0,47}',clip) or not re.fullmatch(r'[a-f0-9]{16}',job):
        raise ValueError('Bad clip or job identifier')
    if not 2<=context<=10:raise ValueError('Need between2 and10 context exposures')
    if shutil.disk_usage(ROOT).free<10*1024**3:raise ValueError('Output drive must retain at least10GiB free')
    parent=_data_root.viewer_data()/'computed'/clip;pointer=parent/'manifest-v7-30hz.json'
    pointer_before=digest(pointer) if pointer.is_file() else None
    folder=parent/'versions'/(job+'-v7-30-source-candidates');folder.mkdir(parents=True,exist_ok=False)
    (folder/'code').mkdir();start=time.perf_counter();cv2.setNumThreads(1)
    stage_seconds={}
    code_paths=[Path(__file__),V/'compute/contact_visual_v7.py',V/'compute/v7_source_inputs.py',
                V/'compute/v7_visual_candidates.py',V/'compute/v7_candidate_sequence.py',
                V/'compute/v7_depth_evidence.py',V/'compute/v7_cloud_cache.py',V/'compute/v7_stereo_pointcloud.py',
                V/'compute/v7_mask_annotations.py',V/'compute/v7_repair_binding.py',
                V/'compute/generic_cup_estimator.py',V/'compute/source_clock_30hz.py',
                V/'compute/anchored_contact_tracker.py',ROOT/'scripts/ego_object_priors.py',
                ROOT/'code/ego_capture/hand_openxr_tracking.py']
    if mask_repair_manifest:
        code_paths.extend([V/'compute/v7_temporal_mask_repair.py',V/'compute/v7_stereo_supported_edges.py'])
    if model_mask_manifest:
        code_paths.extend([V/'compute/v7_model_mask_binding.py',V/'compute/v7_model_guided_masks.py',
                           V/'compute/v7_target_selection.py',V/'compute/v7_model_temporal.py',
                           V/'compute/v7_temporal_mask_repair.py',V/'compute/validate_v7_model_masks.py'])
    if automatic_mask_manifest:
        from v7_automatic_masks import bind as bind_automatic_masks, PRODUCERS
        code_paths.extend(V/'compute'/name for name in ('v7_automatic_masks.py','v7_model_mask_binding.py',*PRODUCERS))
        code_paths=list(dict.fromkeys(code_paths))
    if joint_attachment:
        code_paths.extend([V/'compute/v7_joint_attachment.py',V/'compute/sequence_contact_tracker.py',
                           V/'compute/visual_pose_multistart.py'])
    if contact_memory:
        from v7_cup_evidence import evaluate as evaluate_cup, filter_depth as filter_cup_depth, prepare as prepare_cup
        from v7_parallel_candidates import generate_for_exposure
        from v7_target_selection import resolve_selection
        code_paths.extend(V/'compute'/name for name in ('v7_stationary_memory.py','v7_forward_grasp.py',
            'v7_stationary_joint.py','v7_bracketed_grasp.py','v7_bracketed_release.py','v7_cross_release.py','v7_grasp_fit.py','v7_editor_stationary.py','v7_midgrasp_memory.py','v7_monocular_grasp.py','v7_depth_attribution.py','v7_mixed_window.py','v7_directed_axis.py','v7_released_support.py','v7_cup_evidence.py','object_observation_separation.py',
            'shared_v2_pilot.py','v7_target_selection.py','v7_parallel_candidates.py'))
    if visual_workers>1:
        from v7_parallel_candidates import fit_pool, map_exposures, worker_count
        code_paths.extend([V/'compute/v7_parallel_candidates.py',V/'compute/parallel_visual_fits.py'])
    code_paths=list(dict.fromkeys(code_paths))
    code={str(p.resolve()):digest(p) for p in code_paths}
    guard=NoOldObjectRead(folder)
    with guard, ExitStack() as resources:
        src=SourceInputs(clip,allow_target_mismatch=bool(model_mask_manifest));clock=source_clock_30hz(src.times)
        model_masks,model_mask_provenance=(bind_model_masks(src,model_mask_manifest,model_mask_validation)
                                            if model_mask_manifest else ({},None))
        target_selection, editor_anchor = None, None
        if contact_memory:
            mode='automatic' if src.revision=='default' else 'target-editor'
            selected=resolve_selection(src,mode)
            if selected['human_selected_target']:
                src.checked(selected['selection_path'])
            target_selection={k:selected.get(k) for k in ('mode','target_revision','selection_sha256',
                'anchor_index','anchor_eye','positive_point','human_selected_target','source')}
            if selected.get('editor_pose_cam0'):
                from v7_target_selection import editor_pose_in_reference
                anchor_index = selected['anchor_index']
                center, orientation = editor_pose_in_reference(src.rows[anchor_index], selected['editor_pose_cam0'])
                editor_anchor = (anchor_index, (center, orientation[:, 2]))
                target_selection.update(editor_pose_cam0=selected['editor_pose_cam0'],
                                        editor_model=selected['editor_model'])
        cup_support=src.geometry.get('support') if contact_memory else None
        if automatic_mask_manifest:
            model_masks,model_mask_provenance=bind_automatic_masks(src,automatic_mask_manifest)
        hand_sensor,hand_sensor_provenance=None,None
        if joint_attachment:
            from v7_joint_attachment import load_sensor_evidence,recover as recover_joint,CONFIG as JOINT_CONFIG
            hand_sensor,hand_sensor_provenance=load_sensor_evidence(src)
        last_slot=len(clock['time_s']) if last_slot is None else last_slot
        if not 1<=first_slot<=last_slot<=len(clock['time_s']):raise ValueError('Bad one-based 30Hz range')
        begin,end=first_slot-1,last_slot
        anchors=np.r_[clock['left_index'][begin:end],clock['right_index'][begin:end]]
        clock['source_time_s']=src.times
        annotations=source_mask_anomalies(clock,mask_issue_slots or [])
        reported_bad={x['source_exposure_index'] for x in annotations}
        first=max(0,int(np.min(anchors))-context);last=min(len(src.times)-1,int(np.max(anchors))+context)
        profile=resolve_object(src.shape['object_id'],src.shape)
        profile_path=ROOT/'outputs/toporetarget-human-pilot-20261026/viewer/object-priors.js'
        src.proof[str(profile_path.resolve())]=digest(profile_path)
        first_row,first_eyes=src.exposure(first);image=cv2.imread(first_eyes[0]['source_image'])
        if image is None:raise ValueError('Missing source image')
        model=CupModel(src.shape,src.calibration,image.shape[1]);banks=[];audits=[];timings=[]
        repair_eyes_by_frame=[];candidate_eyes_by_frame=[];depth_contexts=[]
        source_cloud=StereoCloud(model,image.shape[1::-1]) if source_stereo else None
        repairs,repair_provenance=bind_repairs(src,mask_repair_manifest) if mask_repair_manifest else ({},None)
        if repair_provenance and set(repair_provenance['mask_issue_slots'])!=set(mask_issue_slots or []):
            raise ValueError('Mask-repair and V7 user issue annotations differ')
        repair_stereo=StereoCloud(model,image.shape[1::-1]) if repairs else None
        if repairs:
            from v7_stereo_supported_edges import filter_edges
            (folder/'repair-clouds').mkdir();(folder/'stereo-supported-edges').mkdir()
        calibration_file=next(k for k in src.proof if Path(k).name=='calibration.json')
        candidate_code={str(p.resolve()):code[str(p.resolve())] for p in code_paths if p.name in
                        ('v7_visual_candidates.py','generic_cup_estimator.py','hand_openxr_tracking.py') or
                         (cup_support and p.name in ('v7_cup_evidence.py','object_observation_separation.py',
                        'shared_v2_pilot.py','sequence_contact_tracker.py','visual_pose_multistart.py',
                        'anchored_contact_tracker.py','v7_parallel_candidates.py'))}
        cached={};cached_candidate_audit={}
        if candidate_cache:
            candidate_cache=Path(candidate_cache).resolve(strict=True)
            cache_receipt=json.loads((candidate_cache/'manifest-v7-review.json').read_text(encoding='utf8'))
            if cache_receipt.get('status')!='complete' or cache_receipt.get('oldObjectPoseInputs') is not False:
                raise ValueError('Candidate cache is not an independent completed V7 review')
            artifact=next((b for b in cache_receipt['artifacts'] if _data_root.resolve(b['path']).name=='visual-candidates.json'),None)
            path=candidate_cache/'visual-candidates.json'
            if artifact is None or digest(path)!=artifact['sha256']:
                raise ValueError('Candidate cache hash mismatch')
            src.proof[str(path)]=artifact['sha256']
            cache_manifest=candidate_cache/'manifest-v7-review.json'
            src.proof[str(cache_manifest)]=digest(cache_manifest)
            audit_path=candidate_cache/'source-audit.json'
            audit_binding=next((b for b in cache_receipt['artifacts'] if _data_root.resolve(b['path']).name=='source-audit.json'),None)
            if audit_binding and audit_path.is_file() and digest(audit_path)==audit_binding['sha256']:
                cached_candidate_audit=json.loads(audit_path.read_text(encoding='utf8'))
                src.proof[str(audit_path)]=audit_binding['sha256']
            previous=json.loads(path.read_text(encoding='utf8'))
            if previous.get('old_object_poses_used') is not False or previous.get('solverVersion') not in CACHE_COMPATIBLE_SOLVERS:
                raise ValueError('Candidate cache method identity mismatch')
            cached={x['index']:x for x in previous['frames']}
        cloud_bindings={}
        if cloud_cache:
            cloud_manifest=Path(cloud_cache).resolve(strict=True)
            saved=json.loads(cloud_manifest.read_text(encoding='utf8'))
            if (saved.get('schema')!='v7-source-only-stereo-cloud-cache-v1' or
                    saved.get('clip')!=clip or saved.get('samplingIdentitySha256')!=src.sampling_identity or
                    saved.get('sourceIndexSha256')!=digest(src.index_path) or saved.get('old_object_pose_inputs') is not False):
                raise ValueError('Source stereo cloud cache identity mismatch')
            src.proof[str(cloud_manifest)]=digest(cloud_manifest)
            cloud_bindings={x['index']:x for x in saved['clouds']}
        depth_local = threading.local()
        depth_futures = {}
        depth_pool = (resources.enter_context(ThreadPoolExecutor(max_workers=depth_workers))
                      if depth_workers > 1 else None)

        def exposure_depth(i, row, eyes, model_record):
            use_model_mask = bool(model_record and model_record.get('eligible_for_v7'))
            depth_context={'status':'unknown'}
            depth_report=dict(status='unknown',reason='source_cloud_not_requested',independent_ground_truth=False)
            model_cloud=(model_record.get('stereo') or {}).get('cloud') if use_model_mask else None
            if model_cloud:
                path=_data_root.resolve(model_cloud['path']).resolve(strict=True)
                if src.proof.get(str(path))!=model_cloud['sha256'] or digest(path)!=model_cloud['sha256']:
                    raise ValueError('Validated model-mask stereo cloud changed')
                with np.load(path,allow_pickle=False) as z:
                    if set(z.files)!={'points','report_json'}:raise ValueError('Cloud cache contains non-raw data')
                    cloud=z['points'];cloud_report=json.loads(str(z['report_json'].item()))
                depth_context,depth_report=prepare_depth(model,row['camera'],eyes,cloud)
                depth_report.update(source_cloud=cloud_report,
                                    mask_source='automatic_model_guided_masks' if automatic_mask_manifest else 'validated_model_guided_masks',
                                    independent_ground_truth=False)
            elif i in cloud_bindings:
                binding=cloud_bindings[i];path=_data_root.resolve(binding['path']).resolve(strict=True)
                if digest(path)!=binding['sha256'] or binding['source_input_key']!=cloud_source_key(src,row,eyes):
                    raise ValueError('Source stereo cloud was changed or belongs to another exposure')
                with np.load(path,allow_pickle=False) as z:
                    if set(z.files)!={'points','report_json'}:raise ValueError('Cloud cache contains non-raw data')
                    cloud=z['points'];cloud_report=json.loads(str(z['report_json'].item()))
                depth_context,depth_report=prepare_depth(model,row['camera'],eyes,cloud)
                depth_report['source_cloud']=cloud_report
            elif source_cloud is not None and not use_model_mask:
                stereo = source_cloud
                if depth_workers > 1:
                    if not hasattr(depth_local, 'stereo'):
                        depth_local.stereo = StereoCloud(model, image.shape[1::-1])
                    stereo = depth_local.stereo
                cloud,cloud_report=stereo.reconstruct(eyes,row['camera'])
                depth_report.update(reason=cloud_report.get('reason'),source_cloud=cloud_report)
                if cloud is not None:
                    depth_context,depth_report=prepare_depth(model,row['camera'],eyes,cloud)
                    depth_report.update(source_cloud=cloud_report,mask_source='source_observations',
                                        independent_ground_truth=False)
            elif model_mask_manifest or use_model_mask:
                depth_report['reason']='model_mask_stereo_cloud_unavailable'
            return depth_context, depth_report

        def exposure_inputs():
            for index in range(first,last+1):
                row,eyes=src.exposure(index)
                model_record=model_masks.get(index)
                if model_mask_manifest or (model_record and model_record.get('eligible_for_v7')):
                    if model_record is None:raise ValueError('Validated model mask omitted a source exposure')
                    eyes=model_mask_eyes(eyes,model_record)
                if editor_anchor and index == editor_anchor[0]:
                    center, axis = editor_anchor[1]
                    row = dict(row, geometry_initialization=dict(center_reference_m=center, axis_reference=axis),
                               editor_pose_input=target_selection['editor_pose_cam0'],
                               editor_model_input=target_selection['editor_model'])
                key=input_cache_key(row,eyes,src.shape,src.proof[calibration_file],candidate_code,src.proof,
                                    cup_support=cup_support)
                hit=index in cached and cached[index].get('input_cache_key')==key
                binding = cloud_bindings.get(index)
                if binding:
                    src.proof[str(_data_root.resolve(binding['path']).resolve(strict=True))] = binding['sha256']
                if depth_pool:
                    depth_futures[index] = depth_pool.submit(exposure_depth, index, row, eyes, model_record)
                yield index,row,eyes,model_record,key,hit

        workers=worker_count(visual_workers,last-first+1) if visual_workers>1 else 1
        fit_pids=set()
        fit_cpu_s=0.
        stage_seconds['sourceAndMaskBinding']=time.perf_counter()-start
        stage_start=time.perf_counter()
        jobs=((item,None) for item in exposure_inputs())
        if workers == 1 and depth_pool:
            from collections import deque
            def prefetch_depth():
                pending = deque()
                for item in exposure_inputs():
                    pending.append((item, None))
                    if len(pending) >= 2 * depth_workers:
                        yield pending.popleft()
                yield from pending
            jobs = prefetch_depth()
        if workers>1:
            pool=resources.enter_context(fit_pool(workers,src.shape,src.calibration,image.shape[1],folder,cup_support))
            jobs=map_exposures(exposure_inputs(),pool,workers)
        for (i,row,eyes,model_record,key,hit),future in jobs:
            t=time.perf_counter()
            use_model_mask=bool(model_record and model_record.get('eligible_for_v7'))
            candidate_eyes_by_frame.append(eyes)
            if hit:
                previous=cached[i];proposals=[c for c in previous['candidates'] if not c.get('mask_repair_conditioned') and not c.get('stereo_edge_conditioned')]
                audit={k:v for k,v in previous.items() if k not in ('index','time_s','candidates','input_cache_key',
                                                                     'temporal_mask_repair','repaired_candidate_count')}
            elif future is not None:
                proposals,audit,pid,cpu_s,read_paths=future.result()
                fit_pids.add(pid)
                fit_cpu_s+=cpu_s
                guard.reads.update(read_paths)
            elif contact_memory:
                support=None if (model_record or {}).get('boundary_mask_requires_stereo') else cup_support
                proposals,audit=generate_for_exposure(model,row,eyes,support)
            else:
                proposals,audit=generate(model,row,eyes)
            at_editor_anchor = editor_anchor is not None and i == editor_anchor[0]
            if at_editor_anchor:
                proposals = [c for c in proposals if not c.get('candidate_id', '').startswith('editor-model:')]
                proposals.extend(editor_anchor_candidates(model, row, eyes, editor_anchor[1], audit, cup_support))
            for candidate in proposals:
                if point(candidate) is None:raise ValueError('Candidate producer returned malformed point')
            depth_context, depth_report = (depth_futures.pop(i).result() if depth_pool else
                                           exposure_depth(i, row, eyes, model_record))
            if audit.get('cup_support_evidence'):
                depth_context=filter_cup_depth(depth_context,audit['cup_support_evidence'])
                depth_report['attached_support_excluded']=True
            depth_contexts.append(depth_context)
            boundary_stereo = bool(use_model_mask and model_record.get('boundary_mask_requires_stereo'))
            proposals=apply_depth_screen(model,proposals,depth_context,strict_depth,
                                         require_boundary_evidence=boundary_stereo)
            corrected_eyes,applied=repaired_eyes(eyes,repairs,i)
            repair_eyes_by_frame.append(corrected_eyes if applied else None)
            repair_detail=None
            if applied:
                cached_cloud=cached_repair_cloud(cached.get(i),applied,cached_candidate_audit)
                if cached_cloud:
                    cloud,cloud_report,cloud_path,cloud_sha=cached_cloud;src.proof[str(cloud_path)]=cloud_sha
                else:
                    cloud,cloud_report=repair_stereo.reconstruct(corrected_eyes,row['camera'])
                    cloud=np.empty((0,3)) if cloud is None else cloud
                    cloud_path=folder/'repair-clouds'/f'{i:05d}.npz'
                    np.savez_compressed(cloud_path,points=cloud,report_json=np.array(json.dumps(cloud_report)))
                    src.proof[str(cloud_path.resolve())]=digest(cloud_path)
                edge_hash=code[str((V/'compute/v7_stereo_supported_edges.py').resolve())]
                cached_alternatives=cached_repair_candidates(cached.get(i),applied,cached_candidate_audit,corrected_eyes,edge_hash) if cached_cloud else None
                if cached_alternatives:
                    filtered,alternatives,edge_audit,alternative_audit,_=cached_alternatives
                else:
                    edge_dir=folder/'stereo-supported-edges'/f'{i:05d}';edge_dir.mkdir()
                    filtered,edge_audit=filter_edges(model,row,corrected_eyes,cloud,edge_dir)
                    filtered=bind_edge_outputs(src,corrected_eyes,filtered,{x['eye'] for x in applied})
                    cloud_metadata=stereo_cloud_input(cloud,filtered) if len(cloud)>=60 else None
                    alternatives,alternative_audit=generate(model,row,filtered,cloud=cloud_metadata)
                    for candidate in alternatives:
                        candidate['candidate_id']='temporal-mask:'+candidate['candidate_id']
                        candidate['mask_repair_conditioned']=True;candidate['stereo_edge_conditioned']=True
                        candidate['uses_future_mask_observations']=True;candidate['repair_eyes']=[x['eye'] for x in applied]
                for decision in edge_audit.get('eyes',[]):
                    generated=decision.get('generated')
                    if generated:
                        p=_data_root.resolve(generated['path']).resolve(strict=True)
                        if digest(p)!=generated['sha256']:raise ValueError('Generated stereo edge changed')
                        src.proof[str(p)]=generated['sha256']
                repair_eyes_by_frame[-1]=filtered
                repair_context,repair_depth=prepare_depth(model,row['camera'],filtered,cloud)
                repair_depth.update(source_cloud=cloud_report,cloud_path=str(cloud_path),cache_hit=bool(cached_cloud),
                    semantics='stereo_conditioned_on_temporally_repaired_mask_not_independent_truth')
                alternatives=apply_depth_screen(model,alternatives,repair_context,strict_depth)
                proposals.extend(alternatives)
                repair_detail=dict(applied_eyes=[x['eye'] for x in applied],repairs=applied,
                    stereo_supported_edges=edge_audit,candidate_count=len(alternatives),candidate_cache_hit=bool(cached_alternatives),
                    qualified_candidate_count=sum(accepted(c) for c in alternatives),
                    generation=alternative_audit,stereo_depth_evidence=repair_depth,
                    conditional=True,new_human_observation=False)
            if at_editor_anchor:
                restrict_editor_anchor(model, proposals, editor_anchor[1])
            entry=dict(index=i,time_s=float(src.times[i]),**audit)
            if at_editor_anchor:
                entry['editor_model_pose_prior_used'] = True
            entry['stereo_depth_evidence']=depth_report
            entry['temporal_mask_repair']=repair_detail
            entry['repaired_candidate_count']=repair_detail['candidate_count'] if repair_detail else 0
            entry['human_reported_mask_issue']=i in reported_bad
            if automatic_mask_manifest:
                entry['mask_input']='automatic_model_guided' if use_model_mask else 'source_observations'
            if model_record is not None:
                entry['model_mask_evidence']=dict(eligible_for_v7=model_record['eligible_for_v7'],
                    stereo=model_record['stereo'],
                    boundaryMaskRequiresStereo=boundary_stereo,
                    eyes=[dict(eye=e['eye'],status=e['status'],mask=e.get('mask'),
                               conditional=e.get('conditional',False),
                               uses_future_observations=e.get('uses_future_observations',False),
                               temporal_recovery=e.get('temporal_recovery')) for e in model_record['eyes']])
            entry.update(candidate_count=len(proposals),qualified_candidate_count=sum(accepted(c) for c in proposals),
                         input_cache_key=key,candidate_cache_hit=hit,
                         old_object_pose_required=False,material_separation_required=False)
            banks.append(proposals);audits.append(entry)
            timings.append(dict(index=i,seconds=time.perf_counter()-t,candidate_count=len(proposals),
                                qualified_candidate_count=entry['qualified_candidate_count'],candidate_cache_hit=hit))
            print(json.dumps(dict(stage='v7_current_visual_candidate',index=i,candidates=len(proposals),
                                  qualified=entry['qualified_candidate_count'],candidate_cache_hit=hit)),flush=True)
            if progress and ((i-first+1)%5==0 or i+1==last):
                write_progress(Path(progress),'running',int(8+75*(i-first+1)/(last-first+1)),
                               f'V7 正在处理来源曝光 {i-first+1}/{last-first+1}。')
        stage_seconds['visualCandidatesAndDepth']=time.perf_counter()-stage_start
        # Save actual image-only proposals BEFORE motion selection; no previous
        # V6/V7 outputs can affect generation or this frozen candidate list.
        preselection=[]
        for entry,bank in zip(audits,banks):
            row=dict(entry,candidates=[])
            for candidate in bank:
                c,a=point(candidate);item={k:v for k,v in candidate.items() if k!='point'}
                item.update(center_reference_m=c.tolist(),axis_reference=a.tolist())
                row['candidates'].append(jsonable(item))
            preselection.append(row)
        save(folder/'visual-candidates.json',dict(methodId=MID,solverVersion=solver_version,
            old_object_poses_used=False,frames=preselection,referenceOnly=True))
        selection_banks=[selection_bank(bank,i in reported_bad and not model_mask_manifest,
            [x['eye'] for x in (audit.get('temporal_mask_repair') or {}).get('repairs',[])])
            for i,bank,audit in zip(range(first,last+1),banks,audits)]
        visual_feature_cache={}
        def exposure_features(i):
            if i not in visual_feature_cache:
                if audits[i-first].get('cup_support_evidence'):
                    features,_=prepare_cup(model,src.rows[i],candidate_eyes_by_frame[i-first],cup_support)
                    if not features:
                        raise ValueError('Previously qualified bilateral cup observations changed')
                    visual_feature_cache[i]=(features,dict(status='usable_bilateral_cup_rim'))
                else:
                    visual_feature_cache[i]=extract_features(model,src.rows[i],candidate_eyes_by_frame[i-first])
            return visual_feature_cache[i]
        released_report = None
        if contact_memory:
            from v7_released_support import release_candidates
            def release_features(i):
                return extract_features(model,src.rows[i],candidate_eyes_by_frame[i-first])[0]
            released_candidates,released_report = release_candidates(model,src.rows[first:last+1],
                selection_banks,release_features,hand_sensor,src.geometry.get('support'),first)
            from v7_joint_attachment import _axis_angle
            for event in released_report['windows']:
                start=event['source_indices'][0]-first
                end=event['source_indices'][-1]-first
                axis=np.asarray(event['axis'])
                for j in range(start,end+1):
                    selection_banks[j]=[
                        dict(c,accepted=False,preaccept=False,
                             selection_block_reason='conflicts_with_confirmed_supported_release')
                        if c.get('accepted') and _axis_angle(point(c)[1],axis) > 1.05 else c
                        for c in selection_banks[j]]
            for j,candidate in released_candidates.items():
                banks[j].append(candidate)
                selection_banks[j].append(candidate)
        direction_audit = None
        if contact_memory:
            from v7_directed_axis import screen_banks
            selection_banks,direction_audit = screen_banks(src.times[first:last+1],selection_banks,audits,
                                                            sensor=hand_sensor,first_index=first)
        editor_stationary_report = None
        stage_start=time.perf_counter()
        if editor_anchor and first <= editor_anchor[0] <= last:
            from v7_editor_stationary import build_stationary_candidates
            anchor_index, anchor_pose = editor_anchor
            stationary, editor_stationary_report = build_stationary_candidates(
                src.rows[first:last+1], candidate_eyes_by_frame, selection_banks, hand_sensor, source_cloud,
                anchor_index-first, anchor_pose, first_index=first)
            for j, candidate in stationary.items():
                # Keep the same candidate index in the image-only bank and the path bank.
                # Other branches remain eligible once stereo or tactile ends the stationary span.
                banks[j].append(candidate)
                selection_banks[j] = [dict(c, accepted=False, preaccept=False) for c in selection_banks[j]] + [candidate]
        stage_seconds['savedEditorStationaryStereo']=time.perf_counter()-stage_start
        stage_start=time.perf_counter()
        route,path_report=select(src.times[first:last+1],selection_banks)
        stage_seconds['trajectorySelection']=time.perf_counter()-stage_start
        path_report['user_mask_issue_exposures']=sorted(reported_bad)
        result=[blank(i,t,'outside_requested_scope') for i,t in enumerate(src.times)]
        local=[]
        for j,i in enumerate(range(first,last+1)):
            record=blank(i,src.times[i],'no_qualified_current_visual_candidate')
            record['candidate_count']=len(banks[j]);record['candidate_generation']=audits[j]
            record['source_eyes']=src.records[i]['eyes'];record['camera']=src.rows[i]['camera']
            record['identity_status']='recorded_target_mask_candidate_not_independently_verified'
            record['human_reported_mask_issue']=i in reported_bad
            uses_model=bool(model_mask_manifest or audits[j].get('mask_input')=='automatic_model_guided')
            if automatic_mask_manifest:
                record['mask_input']=audits[j]['mask_input']
            if uses_model:
                record['candidate_input_eyes']=candidate_eyes_by_frame[j]
                record['model_mask_evidence']=audits[j]['model_mask_evidence']
                record['mask_conditioned_on_model_initialization']=True
            if src.sensor is not None:
                age=float(src.sensor['pressure_age_s'][i]);values=np.asarray(src.sensor['finger_delta_counts'][i],float)
                fresh=bool(np.isfinite(age) and 0<=age<=.12 and np.isfinite(values).all())
                tag=float(src.sensor['tag_source_age_s'][i]) if 'tag_source_age_s' in src.sensor else None
                record['contact_evidence']=dict(pressure_age_s=age if np.isfinite(age) else None,
                    pressure_fresh=fresh,tag_source_age_s=tag if tag is not None and np.isfinite(tag) else None,
                    used_for_pose=False,semantics='raw_contact_evidence_not_object_pose')
            choice=route[j]
            if choice is not None:
                candidate=banks[j][choice];c,a=point(candidate)
                repair_conditioned=bool(candidate.get('mask_repair_conditioned'))
                model_temporal=bool(uses_model and any(e.get('mask_uses_future_observations') for e in candidate_eyes_by_frame[j]))
                mask_conditioned=repair_conditioned or model_temporal
                confidence=source_quality(candidate)
                if mask_conditioned:
                    confidence.update(score=min(.3,confidence['score']*.5),grade='conditional',
                        semantics=('current_stereo_fit_with_bidirectionally_inferred_mask_not_observed_pose'
                                   if repair_conditioned else 'current_stereo_with_future_conditioned_mask_not_independent_pose_truth'))
                mode=('v7_model_temporal_mask_candidate' if model_temporal else 'v7_model_mask_current_stereo_candidate') if uses_model else (
                     'v7_temporal_mask_conditioned_stereo_candidate' if repair_conditioned else 'v7_current_stereo_visual_candidate')
                reason=('model_mask_selected_using_neighbor_observations' if model_temporal else
                        'original_mask_issue_temporally_repaired' if repair_conditioned else None)
                record.update(valid=True,center_reference_m=c.tolist(),axis_reference=a.tolist(),mode=mode,
                    candidate_source=candidate.get('candidate_id'),initial_pose_source=candidate.get('initialization_source'),
                    fit_eye=candidate.get('fit_eye'),visual_update_accepted=not mask_conditioned,
                    visual_rejection_reason=reason,visual_metrics=candidate.get('views'),
                    stereo_depth_check=candidate.get('stereo_depth_check'),
                    boundary_same_exposure_stereo_supported=candidate.get('boundary_same_exposure_stereo_supported'),
                    source_observation_provisional=bool(candidate.get('source_observation_provisional')),
                    cup_support_separated=bool(candidate.get('cup_support_separated')),
                    tracking_quality_state='stereo_depth_conflict' if candidate.get('depth_conflict_warning') else 'source_visual_candidate',
                    human_reported_mask_issue=i in reported_bad,conditional_prediction=mask_conditioned,uses_future_observations=True,
                    uncertainty_semantics=('current_stereo_with_temporally_repaired_mask_conditional_not_new_human_observation'
                                           if repair_conditioned else 'current_stereo_with_future_conditioned_mask_not_new_human_observation'
                                           if model_temporal else 'offline_stereo_visual_candidate_not_independent_metric_truth_or_probability'),
                    confidence=confidence,candidate_score=candidate.get('cost'),candidate_score_is_probability=False)
                editor_evidence = candidate.get('editor_stationary_evidence')
                if editor_evidence is not None:
                    record.update(mode='v7_stationary_memory_prediction',
                        candidate_source='saved_editor_model_stationary_stereo_bracket',
                        visual_update_accepted=False, conditional_prediction=True, new_human_observation=False,
                        tracking_quality_state='conditional_stationary_memory',
                        memory_anchor_indices=candidate['editor_stationary_witnesses'],
                        hand_attachment_used=False, precontact_stationary=True,
                        precontact_projection_corroborated=editor_evidence['confirmed'],
                        conditional_visual_check=editor_evidence,
                        contact_mode_hypothesis='stationary_while_pressure_gate_quiet',
                        uncertainty_semantics='saved_model_pose_supported_by_stereo_and_bracketed_quiet_tactile',
                        confidence=dict(score=.25 if editor_evidence['confirmed'] else .15,
                                        grade='conditional', calibrated=False, is_probability=False))
                released = candidate.get('supported_release')
                if released is not None:
                    record.update(mode='v7_stationary_joint_candidate',conditional_prediction=True,
                        visual_update_accepted=False,tracking_quality_state='conditional_stationary_multiview',
                        stationary_joint_anchor_indices=released['visual_anchor_indices'],
                        supported_release=released if not record.get('human_reported_mask_issue') else None,
                        confidence=dict(score=.28,grade='conditional',calibrated=False,is_probability=False))
                if repair_conditioned:
                    record['candidate_input_eyes']=repair_eyes_by_frame[j]
                    record['mask_repair_evidence']=audits[j]['temporal_mask_repair']
            elif i in reported_bad and not model_mask_manifest:
                record['visual_rejection_reason']='user_reported_mask_issue_not_used_as_visual_observation'
            elif audits[j]['qualified_candidate_count']:
                record['visual_rejection_reason']='motion_veto_or_global_trajectory_selection'
            elif audits[j].get('model_mask_evidence', {}).get('boundaryMaskRequiresStereo') and banks[j]:
                record['visual_rejection_reason']='boundary_same_exposure_stereo_support_insufficient'
            elif audits[j].get('reason'):
                record['visual_rejection_reason']=audits[j]['reason']
            local.append(record)
        repair_audits=[dict(a,qualified_candidate_count=sum(accepted(c) for c in selection))
                       for a,selection in zip(audits,selection_banks)]
        @lru_cache(maxsize=4096)
        def check_image_pose(i, center, axis):
            pose = (np.asarray(center), np.asarray(axis))
            features,observation=exposure_features(i)
            if observation['status']=='usable_bilateral_cup_rim':
                scored=evaluate_cup(model,pose,features)
                status='supported' if scored['accepted'] else 'conflict'
                consistency=dict(state='geometrically_consistent' if scored['accepted'] else 'inconsistent')
            elif observation['status']=='usable_stereo_raw_masks':
                scored=evaluate(model,pose,features)
                consistency=scored.get('paired_eye_consistency') or {}
                state=consistency.get('state')
                status='supported' if state=='geometrically_consistent' else 'conflict' if state=='inconsistent' else 'unknown'
            else:
                return dict(status='unknown',reason=observation.get('reason'),independent_ground_truth=False)
            depth=assess_depth(model,pose,depth_contexts[i-first])
            depth_conflict=bool(strict_depth and depth.get('status')=='screened' and depth.get('gross_conflict'))
            if depth_conflict:status='conflict'
            quality=source_quality(dict(views=scored.get('views'),stereo_depth_check=depth))
            return dict(status=status,reason='strict_stereo_depth_conflict' if depth_conflict else scored.get('rejection_reason'),
                        image_cost=scored.get('cost'),image_cost_semantics='bilateral_reserved_pixel_equivalent_not_probability',
                        engineering_quality=quality,visual_metrics=scored.get('views'),paired_eye_consistency=consistency,
                        stereo_depth_check=depth,independent_ground_truth=False,
                        bilateral_cup_rim=observation['status']=='usable_bilateral_cup_rim')
        def check_conditional_image(proposal):
            center, axis = point(proposal)
            return dict(check_image_pose(proposal['index'], tuple(center), tuple(axis)))

        def check_joint_image(proposal):
            report=check_conditional_image(proposal)
            if report['status']=='supported' and report.get('stereo_depth_check',{}).get('status')!='screened':
                report.update(status='unknown',reason='joint_stereo_depth_support_unavailable')
            return report
        verify_gap_image=bool(model_mask_manifest or source_stereo)
        gap_config=dict(PATH_CONFIG,max_conditional_gap_frames=3,max_conditional_gap_s=.2) if verify_gap_image else PATH_CONFIG
        stage_start=time.perf_counter()
        conditional=conditional_gaps(local,repair_audits,banks=selection_banks,configuration=gap_config,
                                     proposal_check=check_conditional_image if verify_gap_image else None,
                                     joint_candidate_check=verify_gap_image)
        stage_seconds['gapInterpolation']=time.perf_counter()-stage_start
        for r in local:
            if r['mode']=='v7_short_gap_conditional_prediction':
                if r['index'] in reported_bad:r['visual_rejection_reason']='user_reported_mask_issue_conditional_neighbor_prediction'
                left,right=r['interpolation_bracket'];a=local[left-first]['confidence']['score'];b=local[right-first]['confidence']['score']
                r['confidence']=dict(score=min(a,b)*.5,grade='conditional',calibrated=False,is_probability=False,
                    semantics='neighbor_conditioned_not_current_observation_or_accuracy_probability')
        joint_reports,joint_summary=[],None
        memory_summary,stationary_summary,stationary_joint,precontact_summary,bracketed_grasp=None,None,None,None,None
        bracketed_release,cross_release,midgrasp_memory,monocular_grasp=None,None,None,None
        attributed_depth,mixed_windows=None,None
        stage_start=time.perf_counter()
        if contact_memory:
            from v7_stationary_memory import (precontact_image_support, recover_precontact_memory,
                stereo_hand_occlusion, stereo_source_disparities)
            def check_precontact_projection(row,pose):
                i=row['index']
                return precontact_image_support(model,src.rows[i],candidate_eyes_by_frame[i-first],pose)
            @lru_cache(maxsize=96)
            def source_disparities(i):
                return stereo_source_disparities(source_cloud,candidate_eyes_by_frame[i-first])
            def check_precontact_occlusion(row,pose,hand):
                i=row['index']
                disparities=source_disparities(i) if src.rows[i]['camera'].get('valid') else None
                if disparities is not None:
                    return stereo_hand_occlusion(source_cloud,src.rows[i],candidate_eyes_by_frame[i-first],
                        pose,hand,disparities=disparities)
            precontact_summary=recover_precontact_memory(local,hand_sensor,check_conditional_image,
                check_precontact_projection,grid_clock=clock,
                check_occlusion=check_precontact_occlusion if source_cloud is not None else None)
        if joint_attachment:
            joint_reports,joint_summary=recover_joint(local,hand_sensor,check_joint_image,grid_clock=clock)
        if contact_memory:
            from v7_forward_grasp import recover_forward_grasps
            from v7_stationary_memory import recover_stationary_memory
            stationary_summary=recover_stationary_memory(local,hand_sensor,check_conditional_image,grid_clock=clock)
            def check_visible_axis(row):
                i=row['index']
                features, observation=exposure_features(i)
                if observation['status']!='usable_stereo_raw_masks':
                    return False
                from object_observation_separation import observe_visible_rims
                from visual_pose_multistart import rim_residual
                eyes={eye['eye']:eye for eye in candidate_eyes_by_frame[i-first]}
                views=[dict(feature,mask=feature['possible_foreground'],source=eyes[feature['eye']])
                       for feature in features]
                observed,_=observe_visible_rims([views])
                center,axis=point(row)
                return (len(observed[0])==2 and all(view.get('rim_pixels') is not None
                    and np.sqrt(np.mean(rim_residual(model,center,axis,view)**2))<=2.5
                    for view in observed[0]))
            memory_summary=recover_forward_grasps(local,hand_sensor,check_joint_image,grid_clock=clock,
                check_occlusion=check_precontact_occlusion if source_cloud is not None else None,
                check_axis=check_visible_axis)
            from v7_bracketed_grasp import recover_bracketed_grasps
            bracketed_grasp=recover_bracketed_grasps(local,hand_sensor,memory_summary['windows'],
                check_joint_image,grid_clock=clock)
            from v7_stationary_joint import recover_stationary_joint
            stationary_joint=recover_stationary_joint(local,hand_sensor,model,
                lambda i: exposure_features(i)[0],check_conditional_image,grid_clock=clock)
            from v7_bracketed_release import recover_bracketed_releases
            bracketed_release=recover_bracketed_releases(local,hand_sensor,memory_summary['windows'],
                check_joint_image,check_visible_axis,grid_clock=clock,
                check_occlusion=check_precontact_occlusion if source_cloud is not None else None)
            from v7_visual_candidates import _target_mask_bound
            @lru_cache(maxsize=None)
            def single_view_features(i):
                record = model_masks.get(i)
                if record and not record.get('eligible_for_v7'):
                    entries = [eye for eye in record['eyes'] if eye.get('status') == 'candidate']
                    if len(entries) == 1 and not entries[0].get('uses_future_observations'):
                        row, eyes = src.exposure(i)
                        single = model_mask_eyes(eyes, dict(record, eligible_for_v7=True))
                        features, _ = extract_features(model, row, single)
                        if len(features) == 1 and _target_mask_bound(features[0]):
                            return features
                features, _ = exposure_features(i)
                if len(features) == 1 and _target_mask_bound(features[0]):
                    return features
                return ()
            from v7_cross_release import recover_cross_release
            cross_release=recover_cross_release(local,hand_sensor,memory_summary['windows'],model,
                lambda i: single_view_features(i) or exposure_features(i)[0],check_joint_image,
                grid_clock=clock,candidate_banks=selection_banks,release_candidates=released_candidates,
                check_occlusion=check_precontact_occlusion if source_cloud is not None else None)
            from v7_released_support import complete_supported_intervals
            released_report['continuity_recovered_indices']=complete_supported_intervals(
                local,released_candidates,clock)
            from v7_midgrasp_memory import recover_midgrasp
            midgrasp_memory=recover_midgrasp(local,hand_sensor,source_cloud,candidate_eyes_by_frame,
                selection_banks,check_joint_image,grid_clock=clock)
            from v7_monocular_grasp import recover_monocular_grasps
            monocular_grasp=recover_monocular_grasps(local,hand_sensor,model,selection_banks,
                single_view_features,check_joint_image,grid_clock=clock)
            from v7_depth_attribution import recheck_foreground
            from v7_joint_attachment import _as_row, _contact_hand
            from v7_mixed_window import recover as recover_mixed
            mixed_banks = [list(bank) for bank in selection_banks]
            attributed_depth = dict(proposed_exposures=0, screened_exposures=0, insufficient_exposures=0, frames=[])
            for j, row in enumerate(local):
                hand = _contact_hand(row,hand_sensor) if hand_sensor else None
                if row['valid'] or hand is None or row.get('human_reported_mask_issue'):
                    continue
                proposals = []
                for candidate in selection_banks[j]:
                    depth = candidate.get('stereo_depth_check') or {}
                    if (not candidate.get('image_accepted') or not depth.get('gross_conflict')
                            or candidate.get('mask_repair_conditioned') or candidate.get('source_observation_provisional')
                            or audits[j].get('model_mask_evidence',{}).get('boundaryMaskRequiresStereo')):
                        continue
                    attribution = recheck_foreground(model,point(candidate),depth_contexts[j],hand)
                    if attribution is None or attribution['filtered'].get('gross_conflict'):
                        continue
                    depth = attribution['filtered']
                    proposals.append(dict(candidate,accepted=True,preaccept=True,depth_attribution=attribution,
                        depth_conflict_warning=False,stereo_depth_check=depth,
                        cost=candidate.get('image_cost',candidate['cost'])+depth.get('candidate_cost_addition',2.)))
                if proposals:
                    attributed_depth['proposed_exposures'] += 1
                    screened = any(c['stereo_depth_check']['status']=='screened' for c in proposals)
                    attributed_depth['screened_exposures' if screened else 'insufficient_exposures'] += 1
                    attributed_depth['frames'].append(dict(index=row['index'],candidates=len(proposals),
                        remaining_depth_screened=screened,maximum_foreground_fraction=max(
                            c['depth_attribution']['removed_weight_fraction'] for c in proposals)))
                    mixed_banks[j].extend(proposals)

            def check_mixed(j,pose):
                row = local[j]
                hand = _contact_hand(row,hand_sensor)
                observed = check_conditional_image(_as_row(row,pose))
                occlusion = False
                confirmed_depth_conflict = bool(observed.get('stereo_depth_check',{}).get('gross_conflict'))
                if confirmed_depth_conflict and hand is not None:
                    attribution = recheck_foreground(model,pose,depth_contexts[j],hand)
                    if attribution is not None and not attribution['filtered'].get('gross_conflict'):
                        confirmed_depth_conflict = False
                        observed = dict(observed,status='unknown',reason='wrist_foreground_explains_stereo_conflict',
                                        stereo_depth_check=attribution['filtered'],depth_attribution=attribution)
                        occlusion = True
                if not occlusion and hand is not None and source_cloud is not None and observed['status']!='supported':
                    cover = check_precontact_occlusion(row,pose,hand)
                    occlusion = bool(cover and cover['status']=='supported')
                return dict(observed,target_depth_conflict=confirmed_depth_conflict),occlusion

            def grid_with(patch):
                combined = list(result)
                for j, row in enumerate(local):
                    combined[row['index']] = _as_row(row,patch[j]) if j in patch else row
                frames = build_source_30hz(combined,clip=clip,source_kind='object',
                                          sampling_identity=src.sampling_identity)['frames']
                for frame in frames:
                    enrich_grid(frame,combined,first,last,{x['slot_one_based'] for x in annotations})
                grid_motion_guard(frames)
                return {f['index'] for f in frames if f['valid']}

            protected_grid = grid_with({})
            def protect_grid(patch):
                covered = grid_with(patch)
                if not protected_grid.issubset(covered):
                    return False
                protected_grid.update(covered)
                return True

            mixed_windows=recover_mixed(local,hand_sensor,mixed_banks,check_mixed,
                grid_clock=clock,grid_safe=protect_grid)
            source_disparities.cache_clear()
        stage_seconds['jointMemoryAndStationaryFits']=time.perf_counter()-stage_start
        for r in local:result[r['index']]=r
        motion=motion_audit(result)
        if any(not m['passed'] for m in motion):raise RuntimeError('Source V7 motion cap violation')
        for m in motion:result[m['right_index']]['motion_check']=m
        side=build_source_30hz(result,clip=clip,source_kind='object',sampling_identity=src.sampling_identity)
        for frame in side['frames']:
            enrich_grid(frame,result,first,last,{x['slot_one_based'] for x in annotations})
        grid_rejected=grid_motion_guard(side['frames'])
        for p in code_paths:
            if digest(p)!=code[str(p.resolve())]:raise ValueError('V7 implementation changed during run')
            shutil.copyfile(p,folder/'code'/p.name)
        evidence=src.final_check();evidence['runtimeReadAudit']=guard.report()
        pointer_after=digest(pointer) if pointer.is_file() else None
        if pointer_after!=pointer_before:raise ValueError('Current V7 pointer changed during source-candidate review')
        parameters=dict(firstSlot=first_slot,lastSlot=last_slot,contextExposures=context,path=gap_config,
            userReportedMaskIssues=annotations,temporalMaskRepair=repair_provenance,
            targetSelection=target_selection, bilateralCupRimEnabled=bool(cup_support),
            modelMaskValidation=model_mask_provenance if model_mask_manifest else None,
            automaticModelMask=model_mask_provenance if automatic_mask_manifest else None,
            jointAttachmentConfig=JOINT_CONFIG if joint_attachment else None,
            sourceHandContactEvidence=hand_sensor_provenance,
            sourceStereoCloudEnabled=bool(cloud_cache or model_mask_manifest or source_stereo),
            sourceMaskPolicy=('automatic_model_guided_with_source_observation_fallback' if automatic_mask_manifest else
                              'source_observations' if source_stereo else 'verified_model_mask' if model_mask_manifest else None),
            stereoDepthScreen=DEPTH_CONFIG,strictStereoDepth=bool(strict_depth),
            boundaryStereoAcceptance=BOUNDARY_STEREO_LIMITS,
            motionLimits={k:LIMITS[k] for k in ('max_speed_m_s','max_acceleration_m_s2','max_angular_speed_rad_s','max_angular_acceleration_rad_s2')})
        parameters_hash=hashlib.sha256(json.dumps(parameters,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        provenance=dict(clip=clip,methodId=MID,solverVersion=solver_version,candidateVersion=CANDIDATE_VERSION,
            jobId=job,targetRevision=src.revision,samplingIdentitySha256=src.sampling_identity,
            sourceIndexSha256=digest(src.index_path),fixedDimensionsMeters=src.shape,node07Profile=profile,
            parameters=parameters,parametersSha256=parameters_hash,codeHashes=code,
            sourceBindings=evidence['sourceBindings'],oldObjectPoseInputs=False,oldObjectValidityInputs=False,
            oldObjectTrajectoryAnchors=False,materialSeparationRequired=False,
            calibrationIndependentlyQualified=False,identityIndependentlyVerified=False,
            independentGroundTruth=False,doesNotChange04=True,doesNotModifyWeb=True,referenceOnly=True)
        save(folder/'contact-v7.json',dict(clip=clip,methodId=MID,frames=result,provenance=provenance))
        save(folder/'contact-v7-30hz.json',side);save(folder/'source-audit.json',evidence)
        elapsed=time.perf_counter()-start
        report=dict(schema='ego-v7-source-candidate-review-v1',status='complete',clip=clip,jobId=job,
            solverVersion=solver_version,sourceExposureFrames=len(src.times),outputFrames=len(side['frames']),
            firstSlot=first_slot,lastSlot=last_slot,sourceExposureScope=[first,last],
            candidatesGenerated=sum(len(b) for b in banks),exposuresWithCandidates=sum(bool(b) for b in banks),
            exposuresWithQualifiedCandidates=sum(a['qualified_candidate_count']>0 for a in audits),
            rawValid=sum(r['valid'] for r in result),gridValid=sum(r['valid'] for r in side['frames']),
            conditionalGaps=conditional,pathSelection=path_report,sourceMotion=motion,
            jointAttachmentWindows=joint_reports,jointAttachmentSummary=joint_summary,contactMemory=memory_summary,stationaryMemory=stationary_summary,
            stationaryJoint=stationary_joint,precontactMemory=precontact_summary,
            bracketedContactMemory=bracketed_grasp,bracketedReleaseMemory=bracketed_release,
            crossReleaseMemory=cross_release, editorStationaryMemory=editor_stationary_report,
            midgraspMemory=midgrasp_memory,monocularGraspMemory=monocular_grasp,
            attributedDepth=attributed_depth,mixedWindows=mixed_windows,axisDirectionSelection=direction_audit,releasedSupport=released_report,
            sourceHandContactEvidence=hand_sensor_provenance,
            userReportedMaskIssues=annotations,temporalMaskRepair=repair_provenance,
            targetSelection=target_selection,
            cupRimCandidateExposures=sum(bool(a.get('cup_support_evidence')) for a in audits),
            cupRimSelectedExposures=sum(bool(r.get('cup_support_separated')) for r in result),
            modelMaskValidation=parameters['modelMaskValidation'],
            automaticModelMask=parameters['automaticModelMask'],
            sourceMaskPolicy=parameters['sourceMaskPolicy'],
            automaticModelMaskExposures=sum(a.get('mask_input')=='automatic_model_guided' for a in audits),
            sourceStereoDepthFrames=sum(item.get('status')=='usable' for item in depth_contexts) if source_stereo else None,
            temporalMaskCandidates=sum(a.get('repaired_candidate_count',0) for a in audits),
            temporalMaskSelected=sum(r['valid'] and r.get('mode')=='v7_temporal_mask_conditioned_stereo_candidate' for r in result),
            stereoDepthGrossConflicts=sum(c.get('stereo_depth_check',{}).get('gross_conflict',False) for bank in banks for c in bank),
            stereoDepthPolicy=('qualified_gross_conflict_veto' if strict_depth else 'soft_candidate_cost_and_low_quality_warning_not_hard_visual_veto'),
            gridMotion=motion_audit(side['frames']),gridMotionVetoes=grid_rejected,
            timing=dict(wall_seconds=elapsed,perExposure=timings,stage_seconds=stage_seconds,
                        candidateCacheHits=sum(x['candidate_cache_hit'] for x in timings),
                        visualWorkersUsed=len(fit_pids),visualWorkerCpuSeconds=fit_cpu_s,
                        visualWorkerCapacity=workers,depthWorkerCapacity=depth_workers,
                        imageCheckCacheHits=check_image_pose.cache_info().hits),oldObjectPoseFilesRead=False,
            sameExposureValidationNotIndependentGroundTruth=True,referenceOnly=True,
            sourceBindingCount=len(evidence['sourceBindings']),no04Changes=True,noWebChanges=True)
        save(folder/'comparison.json',report)
        receipt=dict(schema='ego-source-v7-candidate-review-index-v1',status='complete',clip=clip,jobId=job,
            methodId=MID,solverVersion=solver_version,targetRevision=src.revision,
            samplingIdentitySha256=src.sampling_identity,outputHz=30,referenceOnly=True,
            sourceExposureFrames=len(src.times),outputFrames=len(side['frames']),objectValidFrames=report['gridValid'],
            artifacts=[dict(path=str(folder/name),sha256=digest(folder/name)) for name in
                ('visual-candidates.json','contact-v7.json','contact-v7-30hz.json','source-audit.json','comparison.json')],
            oldObjectPoseInputs=False,materialSeparationRequired=False,no04Changes=True,noWebChanges=True,
            notPublishedToCurrentV7Pointer=True,currentV7PointerSha256=pointer_before)
        save(folder/'manifest-v7-review.json',receipt);src.final_check()
    return folder,report
