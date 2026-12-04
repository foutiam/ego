"""Pure generic adapter for the existing paired left-Wuji kinematic solver."""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
from pathlib import Path
import json,shutil
import numpy as np
from scipy.spatial.transform import Rotation

def runs(mask):
    out=[];start=None
    for i,yes in enumerate(list(mask)+[False]):
        if yes and start is None:start=i
        if not yes and start is not None:
            if i-start>=2:out.append(list(range(start,i)))
            start=None
    return out

def cup_rotation(axis):
    a=np.asarray(axis,float);a/=np.linalg.norm(a)
    side=np.cross(a,[1.,0,0])
    if np.linalg.norm(side)<1e-8:side=np.cross(a,[0.,1,0])
    side/=np.linalg.norm(side)
    return Rotation.from_matrix(np.column_stack([side,np.cross(a,side),a])).as_quat()[[3,0,1,2]]

def solve(clip,source_rows,hand_rows,tracks,output,progress,check,track_id,arms=None,*,candidate_physics_diagnostic=False):
    selected=('direction','topo') if arms is None else tuple(arms)
    if any(a not in ('direction','topo') for a in selected):
        raise ValueError('Unsupported retarget arm')
    if not selected:
        return dict(status='not_requested',arms={},validSourceFrameIndices=[])
    import toporetarget as tr
    from toporetarget.solver import run
    from toporetarget.solver.clip import build_retarget_track
    from toporetarget.solver.session import FrameSolver
    from toporetarget.solver.sampling import resolve_sequence_object_points
    from toporetarget.solver.qp import configure_wrist_bounds
    from baseline_direction import fit_baseline
    from depth_vla.retargeting_bridge import SDK21
    project=Path(__file__).resolve().parents[4];root=project/'outputs/toporetarget-human-pilot-20261026'
    ingest=json.loads((_data_root.data_dir(project)/'outputs/retarget-human-contact-20261020/human/ingest.json').read_text())
    names=ingest['sdk_joint_names'];mapping=[names.index(n)for n in SDK21]
    native=np.load(_data_root.data_dir(project)/'outputs/retarget-human-contact-20261020/human/native-sensors.npz',allow_pickle=False)
    world=[];valid=[]
    for row,hand,track in zip(source_rows,hand_rows,tracks):
        assert hand['original_SDK_articulation_unchanged'] is True
        assert abs(row['time_s']-hand['time_s'])<1e-6
        if hand.get('xyz_cam0_m') is None or hand.get('global_pose_available') is False:
            world.append(np.full((21,3),np.nan));valid.append(False);continue
        xyz=np.asarray(hand['xyz_cam0_m']);Rw=np.asarray(hand['rotation_cam_from_wrist']);tw=np.asarray(hand['translation_cam_from_wrist_m'])
        local=native['pose_xyz_m'][int(hand['pose_index'])]
        assert np.max(abs(local@Rw.T+tw-xyz))<1e-7
        R=np.asarray(row['camera']['R_cam_from_reference']);t=np.asarray(row['camera']['t_cam_from_reference_m'])
        usable=track.get('valid',False) if candidate_physics_diagnostic else track.get('pose_valid_for_retargeting',False)
        world.append(((xyz-t)@R)[mapping]);valid.append(bool(usable and row['camera'].get('valid',False)))
    world=np.asarray(world);segments=runs(valid)
    if not segments:return {'status':'needs_input','missingInputs':['No two consecutive frames jointly have an observed ID1-based SDK global hand candidate, a registered camera, and a usable current object candidate; missing frames cannot be filled as robot commands'], 'arms':{}}
    dataset=output/'dataset';(dataset/'motions').mkdir(parents=True,exist_ok=True)
    shutil.copytree(root/'dataset/assets/white_cup_2',dataset/'assets/white_cup_2')
    native_solve=run.solve_clip; capture={}; total=sum(map(len,segments))*len(selected);done=0
    def wrapper(arm):
        def go(c,cfg,hand):
            nonlocal done
            track=build_retarget_track(c.landmarks_world,c.object_pose_world[...,:3],c.object_pose_world[...,[4,5,6,3]],c.wrist_pose_world[:,[4,5,6,3]],mesh_paths=[str(x)for x in c.object_meshes])
            objp=np.stack([o.pose.position for o in track.objects],axis=1);objq=np.stack([o.pose.quaternion_xyzw for o in track.objects],axis=1)
            points=resolve_sequence_object_points(track,cfg.object);solver=FrameSolver.from_paths(cfg,hand,c.object_meshes,object_points_local=points)
            rt=solver.retargeter.runtime;lo=rt.q_lb.copy();hi=rt.q_ub.copy();configure_wrist_bounds(lo,hi,cfg)
            previous=rt.hand.get_default_qpos().copy();solved=[];metrics=[]
            for i,lm in enumerate(track.landmarks):
                check()
                if arm=='direction':
                    count=cfg.solver.n_iter_first+cfg.warmup.iters_first if i==0 else cfg.solver.n_iter+cfg.warmup.iters
                    q,_=fit_baseline(rt.hand,lm,previous.copy(),previous.copy(),{'retarget_config':cfg,'q_lb':lo,'q_ub':hi,'n_iter':count,'step_size':cfg.solver.step_size},point_mapper=rt.point_mapper)
                    metrics.append({})
                else:q=solver.step_palm(lm,objp[i],objq[i]);metrics.append(dict(rt.optimizer.frame_np_metrics))
                previous=q.copy();solved.append(q.copy());done+=1
                progress('retarget_'+arm,63+22*done/total,done,total)
            result=np.stack(solved);capture.clear();capture.update(raw=result.copy(),lo=lo,hi=hi)
            return result,points,metrics,solver,objp,objq
        return go
    paths=[]
    for j,ix in enumerate(segments):
        cid=f'{clip}_computed_run{j}';times=np.array([source_rows[i]['time_s']for i in ix])
        poses=np.array([np.r_[tracks[i]['center_reference_m'],cup_rotation(tracks[i]['axis_reference'])]for i in ix])
        np.savez_compressed(dataset/'motions'/f'{cid}.npz',mediapipe_landmarks_w=world[ix,None],object_pose_w=poses[:,None],
            fps=np.asarray(1/np.median(np.diff(times))),source_times_s=times,source_frame_indices=np.array(ix))
        meta=dict(schema='toporetarget_canonical',clip_id=cid,frames=len(ix),hands=['left'],objects=['white_cup_2'],fps=float(1/np.median(np.diff(times))),
            input_qualification='unqualified_candidate',source_frame_indices=ix,object_trajectory_method_id=track_id)
        (dataset/'motions'/f'{cid}.meta.json').write_text(json.dumps(meta))
        paths.append((cid,ix))
    answer={'status':'complete','trackId':track_id,'validSourceFrameIndices':[i for seg in segments for i in seg],
        'invalidSourceFrameIndices':[i for i in range(len(valid))if not any(i in seg for seg in segments)],
        'arms':{},'handConfigPath':str(tr.example_robot_config('left')),
        'objectMeshPaths':[str(dataset/'assets/white_cup_2/mesh.stl')],
        'qualification':'unqualified_candidate','wristRotationLimit':0,'physicsExecution':False,
        'candidatePhysicsDiagnostic':bool(candidate_physics_diagnostic),'actionSupervisionQualified':False}
    for arm in selected:
        docs=[];records=[]
        for j,(cid,ix) in enumerate(paths):
            check();out=output/f'{arm}_run{j}.npz'
            try:
                run.solve_clip=wrapper(arm);tr.retarget(dataset,cid,hands=['left'],out=out,overrides=['wrist.rotation_limit=0'])
            finally:run.solve_clip=native_solve
            dp=tr.diagnostics_path(out)
            with np.load(dp,allow_pickle=False)as f:d={k:f[k]for k in f.files}
            q=d['qpos_solver'];assert np.isfinite(q).all() and np.max(abs(q[:,3:6]))<1e-10
            assert np.max(capture['lo'][None]-q)<1e-6 and np.max(q-capture['hi'][None])<1e-6
            assert np.array_equal(d['mediapipe_landmarks_w'],world[ix].astype(np.float32))
            d.update(source_frame_indices=np.array(ix),source_times_s=np.array([source_rows[i]['time_s']for i in ix]),
                qpos_before_common_cleanup=capture['raw'],object_trajectory_method_id=np.asarray(track_id),source_geometry_qualified=np.asarray(False))
            np.savez_compressed(dp,**d);docs.append(d);records.append(dict(result=str(out),diagnostics=str(dp),sourceFrameIndices=ix))
        aggregate={k:np.concatenate([d[k]for d in docs])for k in ('qpos_solver','input_wrist_pose_w','object_pose_w','link_pos_w','tips_world','reference_qpos','source_frame_indices','source_times_s','mediapipe_landmarks_w')}
        aggregate.update({k:docs[0][k]for k in ('hand_spec_json','hand_config_json','joint_names','link_names','object_meshes','object_names')})
        ap=output/f'{arm}_aggregate_diagnostics.npz';np.savez_compressed(ap,**aggregate)
        answer['arms']['robot_'+arm]=dict(diagnostics=str(ap),runs=records,frames=len(aggregate['source_frame_indices']),conditionedObjectMethodId=track_id)
    return answer
