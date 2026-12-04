"""Shared whole-recording producer for the existing local review interface.

The estimator is independent of clip names. This adapter resolves recorded
inputs, preserves SDK articulation, renders actual kinematic solutions and
publishes a source-bound version. No training or physical execution occurs.
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
from pathlib import Path
import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
from urllib.parse import unquote
import numpy as np

V = Path(__file__).resolve().parents[1]
PROJECT = Path(__file__).resolve().parents[4]
if str(V) not in sys.path:
    sys.path.insert(0,str(V))
import compute_clip as _bootstrap

METHOD_ID = 'shared-contact-visual-v1'
MIN_FREE = 10*1024**3
MAX_SECONDS = 900.

class ComputationUnavailable(Exception):
    """An explicit input/resource boundary; do not claim a new result."""


def estimate_or_needs_target(estimator, *args, **kwargs):
    """Classify only the estimator's explicit missing-initialization signal."""
    from generic_cup_estimator import NoVisualInitialization
    try:
        return estimator(*args, **kwargs)
    except NoVisualInitialization as exc:
        raise ComputationUnavailable(
            '没有足够的可用目标观测完成初始化。请展开“交互目标与物体模型”，'
            '在目标清晰可见的原始画面点击目标并保存，然后重新计算。'
        ) from exc


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    payload=json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)
    for attempt in range(3):
        try:
            temp.write_text(payload,encoding='utf-8')
            os.replace(temp,path)
            return
        except PermissionError:
            if attempt==2:raise
            time.sleep(.025*(attempt+1))


def publish_progress(path, value):
    """Telemetry sharing locks must not invalidate a successfully computed result."""
    try:
        write(path,value)
        return True
    except PermissionError:
        print('Progress file sharing lock after two retries; retaining previous telemetry.',flush=True)
        return False


def checked_path(path):
    path=Path(path).resolve(strict=True)
    if not _data_root.within(path, PROJECT) or not path.is_file():
        raise ValueError('Input is not an existing project file')
    return path


def fixed_geometry(metadata):
    profile=metadata['object_profile'];g=profile['geometry']
    result=dict(object_id=profile['object_id'],height_m=float(g['height_mm'])/1000,
                rim_diameter_m=float(g['rim_diameter_mm'])/1000,
                bottom_diameter_m=float(g['bottom_diameter_mm'])/1000,
                wall_thickness_m=float(g.get('wall_thickness_mm',0))/1000)
    if not all(np.isfinite(x) and 0<x<1 for k,x in result.items() if k not in ('object_id','wall_thickness_m')):
        raise ValueError('Recorded object dimensions are missing or invalid')
    return result


def sampling_for_rows(rows,operation,sampling_hz=8,*,legacy=False):
    """Bind the shared timeline to actual left/right source exposure IDs."""
    from prepare_raw import describe_sampling
    pairs=[]
    for row in rows:
        times=row.get('camera_times_s',[row['time_s'],row['time_s']])
        pairs.append(tuple(dict(time_s=float(times[e]),device_ns=int(Path(row['source_paths'][e]).stem))for e in (0,1)))
    return describe_sampling(pairs,operation,sampling_hz,legacy=legacy)


def require_isolated_sampling(sampling_hz=8,no_publish=False):
    """Nondefault CLI work cannot replace the default viewer cache pointer."""
    from prepare_raw import sampling_contract
    request=sampling_contract(sampling_hz)
    if request['requested_hz']!=8 and not no_publish:
        raise ValueError('Nondefault sampling requires --no-publish until the viewer selects a sampling contract')
    return request


def validate_sampling_source(manifest,sampling_hz=8,*,document=None,rows=None):
    """Verify one bound exposure schedule across tracking, hand and retarget jobs.

    Old unlabelled sources retain only the old default-8 path. A high-rate
    request requires an explicit contract, real exposure receipt and digest.
    """
    from prepare_raw import sampling_contract,describe_sampling
    requested=sampling_contract(sampling_hz)
    declared=manifest.get('samplingContract')
    if declared is None:
        if requested['requested_hz']!=8:
            raise ValueError('Source lacks the requested sampling contract; historical 8-Hz inputs cannot satisfy this request')
        if document is not None and document.get('samplingContract')is not None:
            raise ValueError('Bundle sampling contract is absent from its source manifest')
        return {}
    if declared!=requested:raise ValueError('Source sampling contract differs from the explicit request')
    path=checked_path(manifest['samplingPath']);receipt=read(path)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if not any(_data_root.resolve(b['path']).resolve()==path and b['sha256']==digest for b in manifest.get('source_bindings',[])):
        raise ValueError('Source exposure sampling receipt is not bound to the manifest')
    records=receipt['source_exposures']
    pairs=[(dict(time_s=r['time_s'],device_ns=r['left_device_ns']),
        dict(time_s=r['right_time_s'],device_ns=r['right_device_ns']))for r in records]
    actual=describe_sampling(pairs,receipt['operation'],sampling_hz)
    identity=actual['samplingIdentitySha256']
    if (receipt.get('samplingContract')!=requested or identity!=receipt.get('samplingIdentitySha256') or
            identity!=manifest.get('samplingIdentitySha256')):
        raise ValueError('Source exposure sampling identity differs')
    if rows is not None and sampling_for_rows(rows,receipt['operation'],sampling_hz)['samplingIdentitySha256']!=identity:
        raise ValueError('Geometry source exposures differ from the sampling receipt')
    if document is not None:
        if document.get('samplingContract')!=requested or document.get('samplingIdentitySha256')!=identity:
            raise ValueError('Bundle sampling contract or exposure identity differs')
        frames=document.get('frames',[])
        if len(frames)!=len(records):raise ValueError('Bundle sampling frame count differs')
        for frame,record in zip(frames,records):
            if (abs(float(frame['time_s'])-record['time_s'])>1e-6 or
                    any(int(frame['cameras'][e]['deviceNs'])!=record[key]for e,key in ((0,'left_device_ns'),(1,'right_device_ns')))):
                raise ValueError('Bundle source exposures differ from the sampling receipt')
    return dict(samplingContract=requested,samplingIdentitySha256=identity,samplingPath=str(path))


def resolve_inputs(clip, destination, progress, check, target=None,sampling_hz=8):
    """Reuse complete prepared inputs, otherwise invoke the existing decoder."""
    from prepare_raw import prepare,sampling_contract,target_seed_identity,validate_target_anchor_rows,PreparationMissing
    requested_sampling=sampling_contract(sampling_hz)
    requested_target=target_seed_identity(target)
    candidates=[]
    for path in (V/'prepared'/clip).glob('*/preparation.json'):
        try:
            item=read(path)
            if item.get('status')!='complete' or item.get('clip')!=clip:
                continue
            if item.get('samplingContract')!=requested_sampling:
                continue
            if item.get('targetSeedIdentitySha256','default')!=requested_target:
                continue
            paths=[checked_path(item[k]) for k in ('geometry','hand','bundle','markers')]
            rows=read(paths[0])['frames'];hand=read(paths[1])['clips'][clip]
            if len(rows)!=len(hand) or len(rows)!=int(item['frames']):
                continue
            if any(abs(float(r['time_s'])-float(h['time_s']))>1e-6 for r,h in zip(rows,hand)):
                continue
            sampling=read(checked_path(item['samplingPath']))
            actual=sampling_for_rows(rows,sampling['operation'],sampling_hz)
            if (sampling.get('samplingContract')!=requested_sampling or
                    actual['samplingIdentitySha256']!=sampling.get('samplingIdentitySha256') or
                    actual['samplingIdentitySha256']!=item.get('samplingIdentitySha256')):
                continue
            validate_target_anchor_rows(target,rows)
            candidates.append((len(rows),path.stat().st_mtime_ns,item))
        except (KeyError,TypeError,ValueError,OSError,PreparationMissing):
            continue
    if candidates:
        selected=max(candidates,key=lambda x:(x[0],x[1]))[2]
        return dict(selected,reusedExistingPreparation=True)
    hand=_data_root.data_workspace()/'outputs/whitecup-camera-registration-20261022/source-hand-track-refined.json'
    geometry=_data_root.data_workspace()/'outputs/whitecup-contact-alignment-20261022/geometry-selected'/clip/'trajectory.json'
    bundle=V / f'frames-{clip}.js'
    if target is None and requested_sampling['requested_hz']==8 and geometry.is_file() and bundle.is_file() and clip in read(hand)['clips']:
        return dict(status='complete',clip=clip,geometry=str(geometry),hand=str(hand),bundle=str(bundle),
                    markers=str(_data_root.data_workspace()/'outputs/retarget-whitecup-human-grounded-20261022/source/marker-motion.json'),
                    frames=len(read(geometry)['frames']),bundleIsClassicScript=True,reusedExistingPreparation=True,sources=[],
                    samplingContract=requested_sampling,legacyHistoricalPreparation=True)
    check()
    return prepare(clip,destination,progress,check,target=target,sampling_hz=sampling_hz)


def load_bundle(prepared):
    import pipeline
    return pipeline.bundle_from_js(prepared['bundle']) if prepared.get('bundleIsClassicScript') else read(prepared['bundle'])


def add_observed_hands(clip, rows, hand, bundle, evidence):
    """Add current marker candidates; never alter source articulation or old valid records."""
    from depth_vla.retargeting_bridge import SDK21
    from build_frame_bundles import project,EDGES
    mount=read(_data_root.data_workspace()/'outputs/whitecup-camera-registration-20261022/envelope-fit.json')
    rw=np.asarray(mount['rotation_marker_from_wrist']);tw=np.asarray(mount['translation_marker_from_wrist_m'])
    native_path=_data_root.data_workspace()/'outputs/retarget-human-contact-20261020/human/native-sensors.npz'
    ingest=read(_data_root.data_workspace()/'outputs/retarget-human-contact-20261020/human/ingest.json')
    mapping=[ingest['sdk_joint_names'].index(name)for name in SDK21]
    added=[]
    with np.load(native_path,allow_pickle=False)as native:
        for i,(row,h,f)in enumerate(zip(rows,hand,bundle['frames'])):
            local=native['pose_xyz_m'][int(h['pose_index'])]
            f.update(sdkLocalPoints=local.tolist(),sdkSourceIndex=int(h['pose_index']),
                     sdkSourceAvailableTime_s=float(native['pose_available_s'][int(h['pose_index'])]),
                     sdkCoordinateFrame='wrist_local')
            old_valid=h.get('xyz_cam0_m') is not None and h.get('global_pose_available') is not False
            if old_valid or not evidence['tag_valid'][i] or not row['camera'].get('valid',False):
                continue
            rc=np.asarray(row['camera']['R_cam_from_reference']);tc=np.asarray(row['camera']['t_cam_from_reference_m'])
            rt=evidence['tag_R_ref'][i];tt=evidence['tag_t_ref_m'][i]
            rotation=rc@rt@rw;translation=rc@(tt+rt@tw)+tc;xyz=local@rotation.T+translation
            h.update(global_pose_available=True,xyz_cam0_m=xyz.tolist(),rotation_cam_from_wrist=rotation.tolist(),
                     translation_cam_from_wrist_m=translation.tolist(),quality='derived_observed_tag_inherited_unqualified_bridge')
            f['overlays']['human_sdk'].update(available=True,valid=True,status=h['quality'],
                     handPoints2d=project(xyz[mapping]),handEdges=EDGES,qualifiedForPreciseRetargeting=False)
            added.append(i)
    return dict(addedCurrentObservedTagIndices=added,rawSDKModified=False,mountIndependentlyQualified=False)


def normalize_tracks(rows, frames, evidence, states):
    if len(rows)!=len(frames):
        raise ValueError('Estimator output frame count differs from source')
    result=[]
    for i,(row,value)in enumerate(zip(rows,frames)):
        r=copy.deepcopy(value)
        if abs(float(r.get('time_s',row['time_s']))-float(row['time_s']))>1e-6:
            raise ValueError('Estimator source timestamp differs')
        c=r.get('center_reference_m');a=r.get('axis_reference')
        evaluable=c is not None and a is not None and np.isfinite(np.asarray(c)).all() and np.isfinite(np.asarray(a)).all()
        r.update(frame_index=i,time_s=float(row['time_s']),trackingMethodId=METHOD_ID,
                 pose_valid_for_retargeting=bool(r.get('pose_valid_for_retargeting',evaluable) and evaluable and row['camera'].get('valid',False)))
        r.setdefault('contact_state',states[i]['state'])
        r.setdefault('finger_delta_counts',evidence['finger_delta_counts'][i].tolist())
        r.setdefault('position_model_scale_xyz_m',[.02,.02,.03])
        r.setdefault('mode',r.get('status','shared_full_sequence_estimate') if evaluable else 'unknown_object_pose')
        r.setdefault('visual_status','offline_shared_estimate')
        r.setdefault('visual_update_accepted',bool(r.get('visual_accepted',False)))
        r.setdefault('identity_status','automatic_target_candidate_not_independent_truth')
        r.setdefault('display_last_known_center_reference_m',None)
        r.setdefault('display_last_known_axis_reference',None)
        result.append(r)
    return result


def object_overlay(track, frame, geometry):
    from build_frame_bundles import project_reference
    dims=dict(topDiameter=geometry['rim_diameter_m']*1000,bottomDiameter=geometry['bottom_diameter_m']*1000,height=geometry['height_m']*1000)
    overlay=dict(available=True,valid=False,status=track['mode'],trackingMethodId=METHOD_ID,cupLines2d=[],
                 fixedGeometryMm=dims,scaleOptimized=False,metricGroundTruth=False,qualifiedForPreciseRetargeting=False,
                 contactState=track['contact_state'],graspHypothesis=track.get('phase',track.get('grasp_mode','unknown')),
                 tagObservationSource=track.get('tag_source','none'),usesFutureObservations=bool(track.get('uses_future_observations',True)),
                 cameraPoseObserved=bool(frame['cameraPose'].get('valid',False)),
                 orientationAmbiguous=bool(track.get('orientation_ambiguous',False)),identityStatus=track['identity_status'],
                 visualStatus=track['visual_status'],visualUpdateAccepted=track['visual_update_accepted'])
    if track.get('center_reference_m')is None or track.get('axis_reference')is None:
        return overlay
    c=np.asarray(track['center_reference_m']);a=np.asarray(track['axis_reference']);a=a/max(1e-12,np.linalg.norm(a))
    u=np.cross(a,[1.,0,0] if abs(a[0])<.8 else[0.,1,0]);u/=np.linalg.norm(u);v=np.cross(a,u)
    phase=np.linspace(0,2*np.pi,33);h=geometry['height_m']/2
    rings=[c+z*a+r*(np.cos(phase)[:,None]*u+np.sin(phase)[:,None]*v)for z,r in [(-h,geometry['bottom_diameter_m']/2),(h,geometry['rim_diameter_m']/2),(h,geometry['rim_diameter_m']/2-geometry.get('wall_thickness_m',0))]]
    segments=rings+[np.stack([rings[0][k],rings[1][k]])for k in(0,8,16,24)]
    r=np.asarray(frame['cameraPose']['R']);t=np.asarray(frame['cameraPose']['t'])
    overlay.update(valid=True,center_reference_m=c.tolist(),axis_reference=a.tolist(),
                   cupLines2d=[project_reference(x,r,t)for x in segments],center2d=project_reference([c],r,t)[0],axialYawObservable=False)
    return overlay


def preserve_previous_methods(bundle, clip):
    """Keep old data and actions as explicitly archived display comparisons."""
    import pipeline
    pointer=_data_root.viewer_data()/'computed'/clip/'manifest.json'
    if not pointer.is_file():
        return []
    previous=read(pointer);path=V.parent/previous.get('resultBundleUrl','missing')
    if not path.is_file():
        return []
    old=pipeline.bundle_from_js(path)
    if old.get('clip')!=clip:
        raise ValueError('Previous comparison belongs to a different recording')
    version=path.parent.name
    stable='object_saved_'+''.join(c if c.isalnum()else'_'for c in version)
    by_time={round(float(f['time_s']),6):f for f in old['frames']}
    methods=[]
    for oldid,meta in old.get('methods',{}).items():
        if not oldid.startswith('object_')or meta.get('available')is False:
            continue
        mid=stable if oldid=='object_v5_posterior'else oldid
        if mid in ('object_v5_posterior','object_v5_forward'):
            continue
        archived=copy.deepcopy(meta)
        archived.update(id=mid,group='tracking',status='saved_prior_version',archived=True,
                        displayLabel=meta.get('displayLabel',meta.get('label',oldid))+' · 历史保留')
        bundle['methods'][mid]=archived
        if mid not in bundle['methodOrder']:
            bundle['methodOrder'].append(mid)
        methods.append((oldid,mid))
    for frame in bundle['frames']:
        prior=by_time.get(round(float(frame['time_s']),6))
        same=prior is not None and str(prior['cameras'][0].get('deviceNs'))==str(frame['cameras'][0].get('deviceNs'))
        for oldid,mid in methods:
            frame['overlays'][mid]=copy.deepcopy(prior['overlays'].get(oldid,{}))if same else dict(available=True,valid=False,status='different_source_frame_no_history_overlay',cupLines2d=[])
    tracks=old.get('retargetTracks',{}).get('tracks',{})
    for oldid,mid in methods:
        if oldid not in tracks:
            continue
        track=copy.deepcopy(tracks[oldid]);track['label']=bundle['methods'][mid]['displayLabel']
        for frame in track.get('frames',[]):
            for robot in frame.get('overlays',{}).values():
                robot.update(conditionedObjectMethodId=mid,objectPoseUsedForRetargeting=mid)
        bundle['retargetTracks']['tracks'][mid]=track
    return [path]


def run(clip, output, progress, check, precomputed=None, target_spec=None, method_ids=None,sampling_hz=8):
    import pipeline
    import perception
    from generic_video_observations import build_observations
    from generic_cup_estimator import estimate_sequence
    from target_appearance import filter_appearance
    from refine_target_observations import refine
    from retarget import solve
    from render_retarget import render_retarget_frames
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if(output/'v5.js').exists():
        raise FileExistsError('Preserve an existing complete version')
    from workflow_segments import Segments
    recorded = next((s for s in Segments(V, PROJECT).items() if s.key == clip and s.legacy), None)
    if recorded is None:
        raise ValueError('No prepared solver input for the selected recording segment')
    target=read(checked_path(target_spec)) if target_spec else None
    if target and (target.get('clip')!=clip or target.get('schema')!='recorded-target-seed-v1'):
        raise ValueError('Target initialization belongs to a different recording/schema')
    if target and str(sampling_hz) == '30':
        from prepare_raw import active_target_asset
        for seed in target['initial_target'].get('eyes', {}).values():
            for key in ('source_image', 'mask_path'):
                if seed.get(key):
                    seed[key] = str(active_target_asset(seed[key]))
    selected=set(method_ids if method_ids is not None else ['object_v5_posterior','robot_direction','robot_topo'])
    if not selected.issubset({'object_v5_posterior','object_v5_forward','robot_direction','robot_topo'}):
        raise ValueError('Only current executable methods may be recomputed')
    if selected.intersection({'robot_direction','robot_topo'}):
        try:
            import daqp
            if not _data_root.within(Path(daqp.__file__).resolve(), PROJECT/'runtime/retarget-dependencies'):
                raise ImportError('DAQP did not resolve to the verified repaired runtime')
        except ImportError as error:
            raise ComputationUnavailable('Existing DAQP solver DLL cannot be loaded: '+str(error)+'. Object-only processing remains available.') from error
    progress('input_preflight',1)
    prepared=resolve_inputs(clip,V/'prepared'/clip/output.name,progress,check,target=target['initial_target']if target else None,sampling_hz=sampling_hz)
    geo=read(prepared['geometry']);rows=geo['frames'];handdoc=read(prepared['hand']);hand=copy.deepcopy(handdoc['clips'][clip]);bundle=copy.deepcopy(load_bundle(prepared))
    if len(rows)!=len(hand) or len(rows)!=len(bundle['frames']):
        raise ValueError('Registered source arrays differ in length')
    for row,h,f in zip(rows,hand,bundle['frames']):
        if abs(row['time_s']-h['time_s'])>1e-6 or abs(row['time_s']-f['time_s'])>1e-6:
            raise ValueError('Registered source arrays differ in time')
    operation=recorded.row
    sampling=sampling_for_rows(rows,operation,sampling_hz,legacy=prepared.get('legacyHistoricalPreparation',False))
    if prepared.get('samplingIdentitySha256')and prepared['samplingIdentitySha256']!=sampling['samplingIdentitySha256']:
        raise ValueError('Prepared exposure sampling identity differs from current source rows')
    write(output/'sampling.json',sampling)
    bundle.update(samplingContract=sampling['samplingContract'],samplingIdentitySha256=sampling['samplingIdentitySha256'])
    metadata_path=recorded.session/'metadata.json';calibration_path=recorded.session/'calibration.json'
    geometry=fixed_geometry(read(metadata_path));calibration=read(calibration_path)
    target_revision=target['revision'] if target else 'default'
    if target and precomputed is not None:
        raise ValueError('A new user seed cannot adopt an unrelated precomputed trajectory')
    adoption_bindings=[]
    if precomputed is None:
        evidence,states,tactilemeta=perception.tactile_and_tags(clip,rows,progress,check,read(prepared['markers'])['rows'], session=recorded.session)
    else:
        from contact_state import estimate_contact_states
        precomputed=checked_path(Path(precomputed)/'resolved-inputs.json').parent
        resolved=read(precomputed/'resolved-inputs.json')
        for key,path in [('geometry',prepared['geometry']),('calibration',calibration_path),('metadata',metadata_path)]:
            if pipeline.sha(checked_path(resolved[key]))!=pipeline.sha(checked_path(path)):
                raise ValueError('Precomputed candidate input identity differs: '+key)
        for binding in resolved['source_bindings']:
            source=checked_path(binding['path'])
            if pipeline.sha(source)!=binding['sha256']:
                raise ValueError('Precomputed source has changed')
            adoption_bindings.append(source)
        with np.load(checked_path(precomputed/'sensor-evidence.npz'),allow_pickle=False)as data:
            evidence={k:data[k].copy()for k in data.files}
        if not np.allclose(evidence['times'],[r['time_s']for r in rows],atol=1e-7,rtol=0):
            raise ValueError('Precomputed sensor sample times differ')
        states=estimate_contact_states(evidence)
        if isinstance(states,dict):states=states['frames']
        tactilemeta=dict(reusedExactRecordedEvidence=True,source=str(resolved['sensor_evidence']),rawPressureIsNotForce=True)
    np.savez_compressed(output/'sensor-evidence.npz',**evidence)
    write(output/'contact-states.json',dict(frames=states,provenance=tactilemeta))
    if precomputed is None:
        import torch
        device=None
        if torch.cuda.is_available():
            free,_=torch.cuda.mem_get_info()
            if free>3*1024**3:
                torch.cuda.set_per_process_memory_fraction(.16)
                device='cuda'
        if device is None:
            raise ComputationUnavailable('The profiled local GPU needs at least 3 GiB free memory; no CPU model inference is started')
        execution_config=dict(device=device,sam2_device=device,gpu_memory_fraction=.16,cpu_threads=4,wall_cap_seconds=MAX_SECONDS,
                              max_output_bytes=15_000_000)
        if target:execution_config['initial_target']=target['initial_target']
        def observation_check():
            check()
            if device=='cuda'and torch.cuda.mem_get_info()[0]<3*1024**3:
                raise RuntimeError('Available GPU memory reached the profiled safeguard')
        def observe_progress(item):
            current=int(item.get('completed_masks',item.get('completed',item.get('frameCurrent',0))))
            total=int(item.get('total',item.get('frameTotal',len(rows)*2)))
            extra={}
            if item.get('targetPreview'):
                from retarget_review_camera import ReviewCamera
                preview=item['targetPreview'];cam=ReviewCamera(calibration['reported']['/ego/camera/0/intrinsics'])
                outline=preview.get('outline_raw_px',[])
                projected=cam.points(outline) if outline else []
                index=int(preview['anchor_index']);point=target.get('point') if target else None
                if point is None:
                    valid=[p for p in projected if p is not None]
                    if valid:point=np.mean(valid,axis=0).tolist()
                extra['targetPreview']=dict(imageUrl=_data_root.rel((_data_root.join(V, unquote(bundle['frames'][index]['cameras'][0]['virtualUrl']))).resolve(), V.parent).as_posix(),
                    point=point,outline=projected,frameIndex=index,time_s=rows[index]['time_s'])
            progress('object_segmentation',20+25*min(1,current/max(1,total)),current,total,**extra)
        tracking_range=[45.,50.]
        def estimate_progress(item):
            current=int(item.get('frameCurrent',0));total=int(item.get('frameTotal',len(rows)))
            if item.get('stage')=='global_contact_visual':
                progress('global_contact_visual',tracking_range[1],0,0)
            else:
                progress('tracking',tracking_range[0]+(tracking_range[1]-tracking_range[0])*current/max(1,total),current,total)
        from observation_cache import find_recorded
        observations,observation_paths=find_recorded(V,clip,rows,geometry,target['initial_target'] if target else None)
        if observations is None:
            observations=build_observations(rows,evidence,geometry,output/'observations',progress=observe_progress,check=observation_check,config=execution_config)
        else:
            adoption_bindings.extend(observation_paths)
            progress('object_segmentation_cache',45,len(rows)*2,len(rows)*2)
        import gc
        gc.collect();torch.cuda.empty_cache()
        observations=filter_appearance(observations)
        solved=estimate_or_needs_target(estimate_sequence,rows,evidence,observations,geometry,calibration,support=geo.get('support'),progress=estimate_progress,check=check)
        tracking_range[:]=[50.,54.]
        recovered=refine(rows,observations,solved['forward_frames'],geometry,calibration,output/'visual-recovery',
            support=geo.get('support'),config=execution_config,check=observation_check,progress=estimate_progress)
        gc.collect();torch.cuda.empty_cache()
        if any(r.get('status')=='current_mask_candidate'for r in recovered['provenance']['recovery']['records']):
            observations=filter_appearance(recovered)
            tracking_range[:]=[54.,59.]
            solved=estimate_or_needs_target(estimate_sequence,rows,evidence,observations,geometry,calibration,support=geo.get('support'),progress=estimate_progress,check=check)
    else:
        # A completed development run can be adopted only after its input
        # identity is checked by the explicit publisher, never via an API body.
        solved=read(Path(precomputed)/'tracking-results.json')
        observations=read(Path(precomputed)/'source-observations.json')
        forward_path=Path(precomputed)/'forward-comparator.json'
        solved['forward_frames']=read(forward_path)['frames'] if forward_path.is_file()else []
    tracks=normalize_tracks(rows,solved['frames'],evidence,states)
    forward=normalize_tracks(rows,solved.get('forward_frames',[]),evidence,states)if solved.get('forward_frames')else []
    sampling_provenance=dict(samplingContract=sampling['samplingContract'],samplingIdentitySha256=sampling['samplingIdentitySha256'])
    tracking_provenance=dict(solved.get('provenance',{}),**sampling_provenance)
    observations.setdefault('provenance',{}).update(sampling_provenance)
    write(output/'tracking-results.json',dict(clip=clip,trackingMethodId=METHOD_ID,frames=tracks,source_geometry_qualified=False,uses_future_observations=True,provenance=tracking_provenance))
    write(output/'source-observations.json',observations)
    if forward:write(output/'forward-comparator.json',dict(frames=forward,uses_future_observations=False))
    handmeta=dict(add_observed_hands(clip,rows,hand,bundle,evidence),**sampling_provenance)
    write(output/'resolved-hand.json',dict(clips={clip:hand},provenance=handmeta))
    progress('retarget',60)
    # The existing solver's mesh is the recorded white-cup profile. Other
    # fixed shapes may still be tracked but must not silently use that mesh.
    mesh_matches=np.allclose([geometry['rim_diameter_m'],geometry['bottom_diameter_m'],geometry['height_m']],[.08,.048,.09],atol=1e-9)
    selected_arms=[a for a in ('direction','topo')if 'robot_'+a in selected]
    result=solve(clip,rows,hand,tracks,output,progress,check,'object_v5_posterior',arms=selected_arms)if mesh_matches else dict(status='needs_input',arms={},missingInputs=['Robot collision mesh matching this recorded fixed object geometry'])
    write(output/'retarget-results.json',result);ready=result['status']=='complete'
    for f,r in zip(bundle['frames'],tracks):
        if not f['cameraPose'].get('valid',False)and r.get('camera_model'):
            model=r['camera_model']
            f['cameraPose'].update(R=model['R_cam_from_reference'],t=model['t_cam_from_reference_m'],modelEstimated=True,valid=False)
    sources=[dict(index=i,time_s=f['time_s'],camera_image_path=str((_data_root.join(V, unquote(f['cameras'][0]['virtualUrl']))).resolve()),R_cam0_from_reference=f['cameraPose']['R'],t_cam0_from_reference_m=f['cameraPose']['t'],supportLines2d=f['context']['supportLines2d'])for i,f in enumerate(bundle['frames'])]
    diagnostics={arm:dict(diagnostics=r['diagnostics'],hand_config_path=result['handConfigPath'],object_mesh_paths=result['objectMeshPaths'])for arm,r in result['arms'].items()}
    meshdir=output/'mesh'
    rendered=render_retarget_frames(clip,sources,diagnostics,meshdir,progress_callback=lambda x:check())if ready else dict(frames=[])
    write(output/'render-receipt.json',rendered)
    rendered={r['index']:r for r in rendered['frames']}
    bundle.update(computed=True,computedMethod='Shared whole-recording fixed-geometry visual/contact/wrist estimation',trackingMethodId=METHOD_ID,frameCount=len(rows),usesFutureObservations=True,targetRevision=target_revision)
    meta=bundle['methods']['object_v5_posterior']
    meta.update(available=True,status='computed_candidate',trackingMethodId=METHOD_ID,displayLabel='全程视触追踪 · 固定尺寸与腕约束',usesFutureObservations=True,fixedGeometryMm=dict(topDiameter=geometry['rim_diameter_m']*1000,bottomDiameter=geometry['bottom_diameter_m']*1000,height=geometry['height_m']*1000),fixedDimensionsMeters=geometry,scaleOptimized=False)
    meta.pop('unavailableReason',None)
    if forward:
        bundle['methods']['object_v5_forward']=dict(available=True,status='computed_candidate',type='object',group='tracking',displayLabel='同算法 · 仅前向观测',usesFutureObservations=False,trackingMethodId=METHOD_ID)
        if 'object_v5_forward'not in bundle['methodOrder']:bundle['methodOrder'].insert(1,'object_v5_forward')
    for i,f in enumerate(bundle['frames']):
        f['overlays']['object_v5_posterior']=object_overlay(tracks[i],f,geometry)
        if forward:f['overlays']['object_v5_forward']=object_overlay(forward[i],f,geometry)
        for arm in('robot_direction','robot_topo'):
            requested=arm in selected
            robot=rendered.get(i,{}).get('overlays',{}).get(arm,dict(available=True,valid=False,status='no_saved_retarget_for_source_frame'if requested else'not_requested_for_current_target'))
            if robot.get('backgroundUrl'):
                robot['backgroundUrl']=pipeline.url(meshdir/unquote(robot['backgroundUrl']))
            robot.update(conditionedObjectMethodId='object_v5_posterior',objectPoseUsedForRetargeting='object_v5_posterior')
            f['overlays'][arm]=robot;bundle['methods'][arm].update(available=ready and requested,status='computed_candidate'if ready and requested else'needs_input'if requested else'not_requested')
    bundle['retargetTracks']=dict(defaultTrackId='object_v5_posterior',tracks={'object_v5_posterior':dict(label='全程视触追踪',status='ready'if ready else'needs_input',frames=[dict(index=i,time_s=f['time_s'],overlays={a:copy.deepcopy(f['overlays'][a])for a in('robot_direction','robot_topo')})for i,f in enumerate(bundle['frames'])])})
    archived_paths=preserve_previous_methods(bundle,clip)
    bundle['limits']+=['One shared estimator across the full recording; no frame-window patched targets.','Contact and object identity remain conditional estimates. Offline future information is explicitly marked.','Original SDK articulation is preserved; no calibrated contact force or physical execution is claimed.']
    computed=['object_v5_posterior']+(['object_v5_forward']if forward else[])+list(result['arms'])
    bundle['computedMethodIds']=computed
    progress('publish_verification',98)
    js=output/'v5.js';base=_data_root.relpath(V,output).replace('\\','/')+'/'
    js.write_text('(window.REVIEW_COMPUTED_CLIPS ||= {})['+json.dumps(clip)+']='+json.dumps(bundle,ensure_ascii=False,separators=(',',':'),allow_nan=False)+';\nwindow.REVIEW_COMPUTED_CLIPS['+json.dumps(clip)+'].assetBaseUrl=new URL('+json.dumps(base)+',document.currentScript.src).href;\n',encoding='utf-8')
    paths=[Path(__file__),V/'compute_clip.py',V/'compute/prepare_raw.py',V/'compute/generic_cup_estimator.py',V/'compute/generic_cup_observations.py',V/'compute/generic_video_observations.py',V/'compute/target_appearance.py',V/'compute/refine_target_observations.py',V/'compute/perception.py',V/'compute/retarget.py',V/'compute/render_retarget.py',metadata_path,calibration_path,_data_root.resolve(prepared['geometry']),_data_root.resolve(prepared['hand']),_data_root.resolve(prepared['bundle']),_data_root.resolve(prepared['markers']),recorded.session/'glove.bin',_data_root.data_workspace()/'outputs/whitecup-contact-alignment-20261022/raw-emf/sensors.npz',_data_root.data_workspace()/'outputs/retarget-human-contact-20261020/human/native-sensors.npz',_data_root.data_workspace()/'outputs/whitecup-camera-registration-20261022/envelope-fit.json',output/'resolved-hand.json',output/'sensor-evidence.npz',output/'source-observations.json',output/'tracking-results.json']
    if forward:paths.append(output/'forward-comparator.json')
    runtime_receipt=PROJECT/'runtime/retarget-dependencies/runtime-receipt.json'
    if runtime_receipt.is_file():paths.append(runtime_receipt)
    if target_spec:paths.append(Path(target_spec))
    paths += adoption_bindings+archived_paths+[V/'compute/observation_cache.py']
    paths.append(output/'sampling.json')
    if prepared.get('samplingPath'):paths.append(_data_root.resolve(prepared['samplingPath']))
    paths += [_data_root.join(PROJECT, p) for row in rows for key in('source_paths','source_masks')for p in row[key]]
    if precomputed is not None:paths.extend([precomputed/'resolved-inputs.json',precomputed/'tracking-results.json',precomputed/'source-observations.json',precomputed/'sensor-evidence.npz'])
    for f in observations['frames']:
        for eye in f['eyes']:
            paths.extend(Path(eye[k])for k in('mask_path','occluder_path','marker_exclusion_path','known_background_path','visible_boundary_path','unknown_cut_boundary_path','raw_selected_candidate_path')if eye.get(k))
    raw_observation=output/'observations'/'observations.json'
    if raw_observation.is_file():paths.append(raw_observation)
    bindings=[dict(path=str(checked_path(p)),sha256=pipeline.sha(p))for p in dict.fromkeys(paths)]
    manifest=dict(status='complete',clip=clip,stage='v5',trackingMethodId=METHOD_ID,targetRevision=target_revision,computedMethodIds=computed,resultBundleUrl=_data_root.rel(js, V.parent).as_posix(),scriptSha256=pipeline.sha(js),source_bindings=bindings,sourceBindings={},frameCount=len(rows),retargetFrameCount=len(result.get('validSourceFrameIndices',[])),actualRetargetTrackId='object_v5_posterior',physicsRollouts=0,trainingUpdates=0,remoteCalls=0,usesFutureObservations=True,sourceSDKModified=False,rawPreparation=prepared,componentStatus=dict(object_tracking='complete',robot_retarget=result['status']),fixedDimensionsMeters=geometry,handProvenance=handmeta)
    manifest.update(samplingContract=sampling['samplingContract'],samplingIdentitySha256=sampling['samplingIdentitySha256'],
        samplingPath=str(output/'sampling.json'),sourceSampling=sampling)
    write(output/'manifest.json',manifest);write(output/'completion.json',manifest)
    return manifest


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--clip',required=True);ap.add_argument('--output',required=True);ap.add_argument('--progress',required=True);ap.add_argument('--retarget-track-id',default='object_v5_posterior');ap.add_argument('--precomputed');ap.add_argument('--publish',action='store_true');ap.add_argument('--no-publish',action='store_true');ap.add_argument('--target-spec');ap.add_argument('--method-ids')
    ap.add_argument('--sampling-hz',choices=('8','15','30','native'),default='8',help='Real recorded exposure schedule; native retains every left exposure')
    a=ap.parse_args()
    # The default service has no sampling selector yet. Keep pilot versions
    # isolated so its 8-Hz request cannot accidentally adopt a new schedule.
    require_isolated_sampling(a.sampling_hz,a.no_publish)
    if a.retarget_track_id!='object_v5_posterior':
        raise ValueError('Only the shared default estimator is an executable producer')
    out=Path(a.output).resolve();progresspath=Path(a.progress).resolve()
    if not out.is_relative_to(_data_root.viewer_data()/'computed')or not _data_root.within(progresspath, V):
        raise ValueError('Worker output path is outside the existing review directories')
    start=time.monotonic();last_check=[0.]
    def check():
        now=time.monotonic()
        if now-start>MAX_SECONDS:
            raise TimeoutError('Finite whole-recording worker time exceeded')
        if now-last_check[0]>1:
            if shutil.disk_usage(V).free<MIN_FREE+1024**2:
                raise ComputationUnavailable('Active project-drive free space is below the project 10 GiB safeguard; existing results are preserved')
            last_check[0]=now
    def progress(stage,pct,current=0,total=0,**extra):
        check();publish_progress(progresspath,dict(clip=a.clip,status='running',stage=stage,progressPct=float(pct),frameCurrent=int(current),frameTotal=int(total),elapsedSeconds=time.monotonic()-start,trackingMethodId=METHOD_ID,**extra))
    try:
        methods=json.loads(a.method_ids)if a.method_ids is not None else None
        if methods is not None and(not isinstance(methods,list)or any(not isinstance(x,str)for x in methods)):
            raise ValueError('method-ids must be a JSON string array')
        manifest=run(a.clip,out,progress,check,precomputed=a.precomputed,target_spec=a.target_spec,method_ids=methods,sampling_hz=a.sampling_hz)
        check()
        if not a.no_publish and(a.precomputed is None or a.publish):
            current=V/'targets'/a.clip/'current.json'
            revision=read(current).get('revision','default')if current.is_file()else'default'
            if revision!=manifest['targetRevision']:
                raise RuntimeError('Newer target selection superseded this immutable job; version retained without publication')
            write(_data_root.viewer_data()/'computed'/a.clip/'manifest.json',manifest)
        publish_progress(progresspath,dict(clip=a.clip,status='complete',stage='complete',progressPct=100,resultBundleUrl=manifest['resultBundleUrl'],trackingMethodId=METHOD_ID))
        print(json.dumps(dict(status='complete',clip=a.clip,trackingMethodId=METHOD_ID,frames=manifest['frameCount'],retargetFrames=manifest['retargetFrameCount'])))
    except ComputationUnavailable as error:
        terminal=dict(clip=a.clip,status='needs_input',stage='needs_input',message=str(error),missingInputs=[str(error)],elapsedSeconds=time.monotonic()-start,trackingMethodId=METHOD_ID)
        write(out/'needs-input.json',terminal);publish_progress(progresspath,terminal)
        print(json.dumps(dict(status='needs_input',clip=a.clip,message=str(error))))
    except BaseException as error:
        terminal=dict(clip=a.clip,status='failed',stage='failed',error=str(error),message=str(error),elapsedSeconds=time.monotonic()-start,trackingMethodId=METHOD_ID)
        write(out/'failure.json',dict(terminal,traceback=traceback.format_exc()));publish_progress(progresspath,terminal);raise


if __name__=='__main__':
    main()
