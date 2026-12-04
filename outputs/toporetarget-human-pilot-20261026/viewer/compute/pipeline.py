"""Fail-stop per-clip producer using existing local registration and raw sensing."""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
from pathlib import Path
import argparse,json,os,re,time,hashlib,shutil,traceback
from urllib.parse import quote,unquote
import numpy as np
from perception import read,tactile_and_tags,fit_visuals,track
from retarget import solve

VIEWER=Path(__file__).resolve().parent.parent
ROOT=VIEWER.parent
PROJECT=Path(__file__).resolve().parents[4]
CAP=300.

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb')as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()
def write(path,doc):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    payload=json.dumps(doc,indent=2,ensure_ascii=False,allow_nan=False)
    for attempt in range(3):
        try:Path(path).write_text(payload,encoding='utf-8');return
        except PermissionError:
            if attempt==2:raise
            time.sleep(.025)
def url(path):return quote(_data_root.relpath(path,VIEWER).replace('\\','/'),safe='/._-')
def bundle_from_js(path):
    s=Path(path).read_text(encoding='utf-8');return json.JSONDecoder().raw_decode(s[s.index(']=')+2:].lstrip())[0]

def input_bindings(clip,rows,prepared=None):
    """Actual data/config inputs for backend cache invalidation; no credentials."""
    paths=[_data_root.data_workspace()/'outputs/whitecup-camera-registration-20261022/source-hand-track-refined.json',
        _data_root.data_workspace()/'outputs/whitecup-contact-alignment-20261022/geometry-selected'/clip/'trajectory.json',
        VIEWER / f'frames-{clip}.js',
        _data_root.data_workspace()/'outputs/whitecup-contact-alignment-20261022/raw-emf/sensors.npz',
        _data_root.data_workspace()/'outputs/retarget-human-contact-20261020/human/native-sensors.npz',
        _data_root.data_workspace()/'outputs/retarget-human-contact-20261020/human/ingest.json',
        _data_root.data_workspace()/'outputs/retarget-whitecup-human-grounded-20261022/source/marker-motion.json',
        _data_root.data_workspace()/'outputs/retarget-whitecup-human-grounded-20261022/source/qualified-support.json',
        _data_root.data_workspace()/'data/ego/raw/sessions/legacy-pilot/calibration.json',
        _data_root.data_workspace()/'data/ego/raw/sessions/legacy-pilot/glove.bin',
        PROJECT/'configs/glove-tactile-layout-v1.json',
        VIEWER/'compute_clip.py',VIEWER/'compute/pipeline.py',VIEWER/'compute/perception.py',
        VIEWER/'compute/retarget.py',VIEWER/'compute/render_retarget.py',
        ROOT/'contact-track-v5/contact_state.py',ROOT/'contact-track-v5/track_contact_visual.py',
        VIEWER/'compute/sync7-tag-repair/tag_continuation.py',
        _data_root.data_workspace()/'outputs/toporetarget-pilot-20261026/baseline_direction.py']
    paths.extend([VIEWER/'compute/prepare_raw.py',VIEWER/'compute/baselines.py'])
    if prepared is not None:
        paths[:3]=[Path(prepared[k])for k in ('hand','geometry','bundle')]
        paths.extend([_data_root.resolve(prepared['markers'])]+[Path(p)for p in prepared['sources']])
    paths.extend(_data_root.join(PROJECT, p) for r in rows for p in r['source_masks'])
    paths.extend(_data_root.join(PROJECT, p) for r in rows for p in r['source_paths'])
    image_bundle=read(prepared['bundle'])if prepared is not None else bundle_from_js(VIEWER / f'frames-{clip}.js')
    paths.extend((_data_root.join(VIEWER, unquote(cam['virtualUrl']))).resolve()for frame in image_bundle['frames']for cam in frame['cameras'])
    paths.extend(p for p in (ROOT/'dataset/assets/white_cup_2').rglob('*')if p.is_file())
    return [dict(path=str(p.resolve()),sha256=sha(p))for p in dict.fromkeys(paths)]

class NeedsInput(Exception):
    def __init__(self,items):self.items=items;super().__init__('; '.join(items))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--clip',required=True);ap.add_argument('--progress',required=True)
    ap.add_argument('--output',required=True);ap.add_argument('--retarget-track-id',default='object_v5_posterior');args=ap.parse_args()
    start=time.perf_counter();clip=args.clip;progresspath=Path(args.progress).resolve();output=Path(args.output).resolve()
    for path in (progresspath,output):
        if not _data_root.within(path, VIEWER):raise ValueError('Worker outputs must be under existing viewer directory')
    if not re.fullmatch(r'[A-Za-z0-9_-]+',clip):raise ValueError('Invalid canonical clip ID')
    output.mkdir(parents=True,exist_ok=True)
    if (output/'tracking-results.json').exists():raise FileExistsError('Fail-stop job output already contains a result')
    lastpct=0.;progressdoc={}
    def check():
        if time.perf_counter()-start>CAP:raise TimeoutError('300-second bounded clip job expired')
    def progress(stage,pct,current=0,total=0,**extra):
        nonlocal lastpct,progressdoc
        check();lastpct=max(lastpct,float(pct))
        progressdoc=dict(clip=clip,status='running',stage=stage,progressPct=round(lastpct,2),frameCurrent=int(current),frameTotal=int(total),
            elapsedSeconds=round(time.perf_counter()-start,3),maxSeconds=CAP,missingInputs=[],**extra)
        temp=progresspath.with_suffix('.tmp');write(temp,progressdoc)
        # Windows readers may briefly hold a sharing lock on the old progress
        # file. Progress is not a checkpoint: preserve the actual calculation
        # and publish its next update rather than failing a solve for a UI read.
        for attempt in range(3):
            try:temp.replace(progresspath);break
            except PermissionError:
                if attempt<2:time.sleep(.025)
                else:print('Transient progress-file sharing lock; next frame will republish.',flush=True)
    try:
        progress('input_preflight',1)
        catalog=read(VIEWER/'clip-catalog.json');canonical=catalog['clips']
        ids=[r.get('id',r.get('clip',r.get('clip_id')))for r in canonical]if isinstance(canonical,list)else list(canonical)
        if clip not in ids:raise NeedsInput(['Clip ID is not present in the canonical recorded-clip catalog'])
        handpath=_data_root.data_workspace()/'outputs/whitecup-camera-registration-20261022/source-hand-track-refined.json'
        geompath=_data_root.data_workspace()/'outputs/whitecup-contact-alignment-20261022/geometry-selected'/clip/'trajectory.json'
        bundlepath=VIEWER / f'frames-{clip}.js';handdoc=read(handpath)['clips'];missing=[];prepared=None
        if clip not in handdoc or not geompath.exists() or not bundlepath.exists():
            from prepare_raw import prepare,PreparationMissing
            revision=output.name if output.name!='output'else output.parent.name
            try:prepared=prepare(clip,VIEWER/'prepared'/clip/revision,progress,check)
            except PreparationMissing as ex:raise NeedsInput([str(ex)])from ex
            handpath=_data_root.resolve(prepared['hand']);geompath=_data_root.resolve(prepared['geometry']);bundlepath=_data_root.resolve(prepared['bundle'])
            handdoc=read(handpath)['clips']
        if args.retarget_track_id not in ('object_v5_posterior','object_historical'):
            missing.append('Requested object track is not available for generic computation: '+args.retarget_track_id)
        if missing:raise NeedsInput(missing)
        if shutil.disk_usage(_data_root.data_workspace()).free<10*1024**3:raise RuntimeError('Active project-drive free space below project safeguard')
        geo=read(geompath);rows=geo['frames'];hand=handdoc[clip];bundle=read(bundlepath)if prepared else bundle_from_js(bundlepath)
        if prepared:
            with np.load(_data_root.data_workspace()/'outputs/retarget-human-contact-20261020/human/native-sensors.npz',allow_pickle=False)as sdk:
                for f,h in zip(bundle['frames'],hand):
                    pi=int(h['pose_index']);f.update(sdkLocalPoints=sdk['pose_xyz_m'][pi].tolist(),sdkSourceIndex=pi,
                        sdkSourceAvailableTime_s=float(sdk['pose_available_s'][pi]),sdkSourceAge_s=float(f['time_s']-sdk['pose_available_s'][pi]),
                        sdkJointValid=sdk['pose_valid'][pi].tolist(),sdkCoordinateFrame='wrist_local')
        if len(rows)!=len(hand)or len(rows)!=len(bundle['frames']):raise NeedsInput(['Exact registered hand/camera/object frame correspondence'])
        for i,(r,h,f)in enumerate(zip(rows,hand,bundle['frames'])):
            if abs(r['time_s']-h['time_s'])>1e-6 or abs(r['time_s']-f['time_s'])>1e-6:raise ValueError('Source timestamp mismatch')
        available_masks=sum((_data_root.join(PROJECT, r['source_masks'][0])).exists()for r in rows)
        if available_masks<2:raise NeedsInput(['At least two existing CAM0 target masks for same-frame cup fitting'])
        bindings={url(p):sha(p)for p in (handpath,geompath,bundlepath,VIEWER/'compute_clip.py',Path(__file__))}
        source_bindings=input_bindings(clip,rows,prepared)
        progress('input_preflight',8,len(rows),len(rows),registeredFrames=len(rows))
        marker_rows=read(prepared['markers'])['rows']if prepared else None
        e,states,tactilemeta=tactile_and_tags(clip,rows,progress,check,marker_rows)
        np.savez_compressed(output/'sensor-evidence.npz',**e);write(output/'contact-states.json',dict(frames=states,provenance=tactilemeta))
        visuals,visualmeta=fit_visuals(rows,progress,check)
        write(output/'visual-observations.json',dict(frames=visuals,provenance=visualmeta))
        if not any(x['valid']for x in visuals):raise NeedsInput(['Current-frame target observation that passes same-frame silhouette/depth checks; no usable initialization was found'])
        tracks=track(rows,e,states,visuals,progress,check)
        from baselines import object_baselines,metadata as baseline_metadata
        comparators=object_baselines(e,tracks)
        write(output/'object-comparators.json',dict(methods=comparators,metadata=baseline_metadata()))
        write(output/'tracking-results.json',dict(clip=clip,frames=tracks,source_bindings=bindings,
            source_geometry_qualified=False,method='V5-style candidate contact/visual tracking on existing registered sources',
            object_identity_reviewed=False,future_object_target_used=False,pressure_units='counts, not N'))
        retarget_tracks=tracks
        if args.retarget_track_id=='object_historical':
            retarget_tracks=[dict(center_reference_m=r['center_reference_m'],axis_reference=r['axis_reference'],pose_valid_for_retargeting=r['camera'].get('valid',False))for r in rows]
        result=solve(clip,rows,hand,retarget_tracks,output,progress,check,args.retarget_track_id)
        write(output/'retarget-results.json',result)
        robot_ready=result['status']=='complete'
        progress('mesh_rendering',85,0,len(rows))
        from render_retarget import render_retarget_frames
        sources=[]
        for i,f in enumerate(bundle['frames']):
            sources.append(dict(index=i,time_s=f['time_s'],camera_image_path=str((_data_root.join(VIEWER, unquote(f['cameras'][0]['virtualUrl']))).resolve()),
                R_cam0_from_reference=f['cameraPose']['R'],t_cam0_from_reference_m=f['cameraPose']['t'],supportLines2d=f['context']['supportLines2d']))
        publish=output
        if (publish/'v5.js').exists():raise FileExistsError('Computed clip bundle already exists; preserve it and return cache through backend')
        meshdir=output/'mesh'
        dg={arm:dict(diagnostics=x['diagnostics'],hand_config_path=result['handConfigPath'],object_mesh_paths=result['objectMeshPaths'])for arm,x in result['arms'].items()}if robot_ready else {}
        render_count=0
        def render_progress(item):
            nonlocal render_count
            render_count+=1;progress('mesh_rendering',85+12*render_count/len(rows),render_count,len(rows))
        if robot_ready:
            rendered=render_retarget_frames(clip,sources,dg,meshdir,progress_callback=render_progress)
        else:
            rendered=dict(clip=clip,frameCount=len(rows),renderedMeshFrames=0,componentStatus='needs_input',
                missingInputs=result['missingInputs'],frames=[dict(index=i,overlays={arm:dict(available=False,valid=False,
                    status='no_observed_global_hand_or_object_for_retarget',backgroundUrl=None,robotPoints2d=[],robotEdges=[])
                    for arm in ('robot_direction','robot_topo')})for i in range(len(rows))])
        write(output/'render-receipt.json',rendered)
        # Reuse only pure projection helpers; module has a guarded main.
        import importlib.util
        spec=importlib.util.spec_from_file_location('saved_bundle_projection',VIEWER/'build_frame_bundles.py')
        helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
        bundle['computed']=True;bundle['defaultRetargetTrackId']=args.retarget_track_id
        bundle['computedMethod']='V5-style generalized geometric-candidate branch'
        bundle['qualification']='unqualified_candidate';bundle['sourceBindings']=bindings
        for mid in ('object_v5_posterior','robot_direction','robot_topo'):
            available=mid=='object_v5_posterior'or robot_ready
            bundle['methods'][mid].update(available=available,status='computed_candidate'if available else 'needs_input',qualifiedForPreciseRetargeting=False)
            bundle['methods'][mid].pop('unavailableReason',None)
        bundle['methods']['object_v5_posterior'].update(source='New same-frame silhouette fits + causal tactile contact states + direct TAG1 motion; object identity only geometrically gated',
            sourceUrl=url(output/'tracking-results.json'))
        for mid in comparators:
            bundle['methods'][mid].update(available=True,status='computed_conditional_comparator',
                source='Generic same-clip first-observation/contact/TAG1 conditional comparator; no subsequent visual updates or inherited normal8 labels',
                sourceUrl=url(output/'object-comparators.json'))
            bundle['methods'][mid].pop('unavailableReason',None)
        for mid in ('robot_direction','robot_topo'):
            if not robot_ready:
                bundle['methods'][mid].update(unavailableReason='; '.join(result['missingInputs']),conditionedObjectMethodId=args.retarget_track_id)
                continue
            bundle['methods'][mid].update(conditionedObjectMethodId=args.retarget_track_id,sourceUrl=url(_data_root.resolve(result['arms'][mid]['diagnostics'])),
                source='Actually recomputed left Wuji with unchanged SDK hand articulation, common wrist rotation anchor and cleanup; no dynamics')
        rendered_by_index={int(f['index']):f for f in rendered['frames']}
        for i,f in enumerate(bundle['frames']):
            r=tracks[i];R=np.asarray(f['cameraPose']['R']);t=np.asarray(f['cameraPose']['t'])
            overlay=helper.object_overlay(r['center_reference_m'],r['axis_reference'],R,t,r['mode'])
            overlay.update(contactState=r['contact_state'],visualStatus=r['visual_status'],visualUpdateAccepted=r['visual_update_accepted'],
                fingerDeltaCounts=r['finger_delta_counts'],modelScaleXYZ_m=r['position_model_scale_xyz_m'],identityStatus=r['identity_status'])
            if not r['pose_valid_for_retargeting'] and r['display_last_known_center_reference_m'] is not None:
                overlay['ghostCupLines2d']=helper.cup_lines(r['display_last_known_center_reference_m'],r['display_last_known_axis_reference'],R,t)
            f['overlays']['object_v5_posterior']=overlay
            for mid,comparison in comparators.items():
                br=comparison[i]
                bo=helper.object_overlay(br['center_reference_m'],br['axis_reference'],R,t,br['mode'])
                bo.update(contactState=br['contact_state'],modelScaleXYZ_m=br['position_model_scale_xyz_m'],
                    genericAdaptation=True,metricGroundTruth=False,subsequentVisualUpdatesUsed=False)
                if not br['pose_valid_for_retargeting']and br['display_last_known_center_reference_m']is not None:
                    bo['ghostCupLines2d']=helper.cup_lines(br['display_last_known_center_reference_m'],br['display_last_known_axis_reference'],R,t)
                f['overlays'][mid]=bo
            for arm in ('robot_direction','robot_topo'):
                ro=rendered_by_index[i]['overlays'][arm]
                if ro.get('backgroundUrl'):ro['backgroundUrl']=url(meshdir/unquote(ro['backgroundUrl']))
                ro.update(conditionedObjectMethodId=args.retarget_track_id,objectPoseUsedForRetargeting=args.retarget_track_id,
                    sourceTime_s=f['time_s'],qualifiedForPreciseRetargeting=False)
                f['overlays'][arm]=ro
        bundle['limits']+=['Computed branch uses geometric identity candidates, not transferred manual normal8 labels.',
            'SDK articulation is unchanged; hidden cup motion remains conditional and uncalibrated.',
            'No measured contact force, support, slip, robot execution or trained policy is claimed.']
        progress('publish_verification',98,len(rows),len(rows))
        publish.mkdir(parents=True,exist_ok=True)
        js=publish/'v5.js'
        encoded=json.dumps(bundle,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        viewer_base=_data_root.relpath(VIEWER,publish).replace('\\','/')+'/'
        js.write_text('(window.REVIEW_COMPUTED_CLIPS ||= {})['+json.dumps(clip)+']='+encoded+';\n'+
            'window.REVIEW_COMPUTED_CLIPS['+json.dumps(clip)+'].assetBaseUrl=new URL('+json.dumps(viewer_base)+',document.currentScript.src).href;\n',encoding='utf-8')
        decoded=bundle_from_js(js);assert decoded['frameCount']==len(rows)
        for f in decoded['frames']:
            for mid in ('robot_direction','robot_topo'):
                u=f['overlays'][mid].get('backgroundUrl')
                if u:assert (_data_root.join(VIEWER, unquote(u))).is_file()
        resulturl=_data_root.rel(js, ROOT).as_posix()
        manifest=dict(status='complete',clip=clip,stage='v5',resultBundleUrl=resulturl,
            sourceBindings=bindings,source_bindings=source_bindings,scriptSha256=sha(js),frameCount=len(rows),retargetFrameCount=len(result.get('validSourceFrameIndices',[])),
            acceptedVisualObservations=visualmeta['accepted_frames'],visualFitCalls=visualmeta['fits'],
            modelScaleNotAccuracy=True,objectIdentityIndependentlyReviewed=False,elapsedSeconds=time.perf_counter()-start,
            actualRetargetTrackId=args.retarget_track_id,artifactOutputUrl=url(output),physicsRollouts=0,trainingUpdates=0,remoteCalls=0,
            rawPreparation=prepared,componentStatus={'object_tracking':'complete','robot_retarget':'complete'if robot_ready else 'needs_input'},
            missingRobotInputs=[]if robot_ready else result['missingInputs'])
        write(publish/'manifest.json',manifest);write(output/'completion.json',manifest)
        assert read(publish/'manifest.json')['status']=='complete'
        current_manifest=_data_root.viewer_data()/'computed'/clip/'manifest.json'
        if current_manifest!=publish/'manifest.json':write(current_manifest,manifest)
        progress('complete',100,len(rows),len(rows),resultBundleUrl=resulturl)
        progressdoc['status']='complete';write(progresspath,progressdoc)
        assert read(progresspath)['status']=='complete'
        print(json.dumps({k:v for k,v in manifest.items()if k not in ('source_bindings','sourceBindings','rawPreparation')}),flush=True)
    except NeedsInput as ex:
        terminal={**progressdoc,'status':'needs_input','stage':'needs_input','missingInputs':ex.items,
            'elapsedSeconds':time.perf_counter()-start,'resultBundleUrl':None}
        write(progresspath,terminal);write(output/'needs-input.json',terminal);print(json.dumps(terminal),flush=True)
    except BaseException as ex:
        terminal={**progressdoc,'status':'failed','stage':'failed','error':str(ex),'elapsedSeconds':time.perf_counter()-start}
        write(progresspath,terminal);write(output/'failure.json',{**terminal,'traceback':traceback.format_exc()});raise
