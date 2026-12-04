"""Display measured EMF endpoints with explicitly derived fixed-length fingers.

The recorded OpenXR target hand is a retargeted skeleton, not a measurement of
the human joint centers. Its original arrays are preserved. Raw EMF sensor
origins are transformed independently; interior bones are constrained IK only.
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import argparse
import sys
from pathlib import Path
import copy
import hashlib

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from whitecup_alignment_package import ROOT, OUT, charge, read, write
from whitecup_pad_alignment import recover_marker
CODE = Path(__file__).resolve().parents[1] / 'code'
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from ego_hand.kinematics import CHAINS, TIPS, chain_angles, fabrik, unit

OLD = _data_root.data_workspace()/'outputs/whitecup-camera-registration-20261022'
RAW = OUT/'raw-emf/sensors.npz'
SDK = _data_root.data_workspace()/'outputs/retarget-human-contact-20261020/human/native-sensors.npz'
NAMES = ['thumb','index','middle','ring','little']


def bounded_wrist(local, measured, r0, t0):
    source=local[TIPS]
    u, singular, vt=np.linalg.svd((source-source.mean(0)).T@(measured-measured.mean(0)))
    candidate=vt.T@np.diag([1,1,np.linalg.det(vt.T@u.T)])@u.T
    delta=Rotation.from_matrix(r0.T@candidate).as_rotvec()
    angle=np.linalg.norm(delta)
    cap=np.deg2rad(35.)
    if angle>cap:delta*=cap/angle
    # A nearly collinear set does not independently determine rotation.
    degenerate=bool(singular[1]<max(singular[0]*.02,1e-10))
    if degenerate:delta*=0.
    rotation=r0@Rotation.from_rotvec(delta).as_matrix()
    translation=np.mean(measured-source@rotation.T,axis=0)
    shift=translation-t0;distance=np.linalg.norm(shift)
    if distance>.080:shift*=.080/distance
    return rotation,t0+shift,dict(rotation_delta_deg=float(np.rad2deg(np.linalg.norm(delta))),
        translation_delta_m=float(np.linalg.norm(shift)),rotation_bound_active=bool(angle>cap),
        translation_bound_active=bool(distance>.080),rotation_geometry_degenerate=degenerate)


def self_test():
    chain=np.array([[0.,0.,0.],[.02,.03,0.],[.04,.045,.01],[.06,.05,0.]])
    for target in [np.array([.055,.03,.015]),np.array([.3,0.,0.])]:
        points,result=fabrik(chain,target)
        assert result['max_bone_length_error_m']<1e-12
    assert not result['endpoint_reachable_by_chain_lengths']
    assert result['endpoint_error_m']>.2
    return dict(status='PASS',original_chain_lengths_preserved=True,unreachable_target_not_forced=True)


def render_preview(result, path):
    from whitecup_camera_registration import Cameras, SOURCE
    cam=Cameras();native=read(SOURCE/'native/frames.json')['rows'];images=[]
    for clip,rows in result['clips'].items():
        for row in rows:
            record=min([r for r in native if r['parent']==clip and r['camera']==0],key=lambda r:abs(r['time_s']-row['time_s']))
            image=cv2.imread(str(_data_root.join(ROOT, record['path'])));left=image.copy();right=image.copy()
            old=cam.project(np.array(row['original_target_fk_xyz_cam0_m']));new=cam.project(np.array(row['xyz_cam0_m']));raw=cam.project(np.array(row['raw_emf_tip_cam0_m']))
            for chain in CHAINS:
                cv2.polylines(left,[np.int32(old[chain])],False,(200,160,40),2)
                cv2.polylines(right,[np.int32(new[chain])],False,(30,160,240),2)
            for k,(p,q) in enumerate(zip(raw,new[TIPS])):
                cv2.circle(right,tuple(np.int32(p)),5,(255,230,80),1)
                cv2.line(right,tuple(np.int32(p)),tuple(np.int32(q)),(230,110,230),1)
                cv2.putText(right,NAMES[k][0].upper(),tuple(np.int32(p+[6,0])),0,.4,(255,255,255),1)
            header=np.zeros((50,1920,3),np.uint8)
            cv2.putText(header,f'{clip} {row["time_s"]:.3f}s | LEFT previous target FK | RIGHT orange=derived fixed-length IK; cyan circles=raw EMF sensor origins',(10,20),0,.5,(245,245,245),1)
            residual=[round(c['endpoint_error_m']*1000,1) for c in row['derived_geometry']['fingers']]
            cv2.putText(header,f'Derived endpoint error mm (thumb/index/middle/ring/little): {residual}; unknown sensor-to-skin offsets; interior joints are not measurements',(10,42),0,.5,(245,245,245),1)
            images.append(np.vstack([header,np.hstack([left,right])]))
    cv2.imwrite(str(path),np.vstack(images))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mount',default=str(OUT/'emf-mount-candidate.json'))
    parser.add_argument('--out',default=str(OUT/'source-hand-track-corrected.json'))
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--pilot',action='store_true',help='Three fixed representative source frames before full reconstruction')
    args=parser.parse_args()
    from pathlib import Path
    target=Path(args.out)
    checks=self_test()
    if args.self_test:
        print(checks);return
    if target.exists():
        raise FileExistsError('Preserve previously exported candidate: '+str(target))
    mount=read(args.mount);unrefined=read(OLD/'source-hand-track.json')
    before=read(OLD/'source-hand-track-refined.json');initial=read(OLD/'mount-fit.json')
    with np.load(RAW,allow_pickle=False)as z:raw={k:z[k].copy()for k in z.files}
    with np.load(SDK,allow_pickle=False)as z:sdk=z['pose_xyz_m'].copy()
    linear=np.array(mount['linear_tag_from_raw_emf']);translation=np.array(mount['translation_tag_from_canonical_emf_m'])
    assert np.linalg.det(linear)>.999999, 'Current raw coordinate basis must preserve proper rotation'
    output={};stats={};allchecks=[]
    for clip,prior_rows in before['clips'].items():
        if args.pilot:
            pilot_times={'normal-1':692.672,'normal-7':814.453,'miss-8':983.438}
            if clip not in pilot_times:continue
            prior_rows=[min(prior_rows,key=lambda r:abs(r['time_s']-pilot_times[clip]))]
        checkpoint=OUT/('emf-hand-pilot-checkpoints' if args.pilot else 'emf-hand-checkpoints')/(clip+'.json')
        if checkpoint.exists():
            saved=read(checkpoint);output[clip]=saved['rows'];stats[clip]=saved['statistics']
            allchecks.extend(c for row in saved['rows'] for c in row['derived_geometry']['fingers'])
            continue
        original={r['device_ns']:r for r in unrefined['clips'][clip]};rows=[]
        for prior in prior_rows:
            charge('CPU_registration_solves')
            stamp=prior['time_s'];idx=int(np.clip(np.searchsorted(raw['receipt_s'],stamp,side='right')-1,0,len(raw['receipt_s'])-1))
            if not raw['valid'][idx].all():raise ValueError('Invalid raw sensor sample; do not fill as measured')
            marker_r,marker_t=recover_marker(original[prior['device_ns']],initial)
            raw_tips=raw['positions_m'][idx]
            measured=(raw_tips@linear.T+translation)@marker_r.T+marker_t
            local=sdk[prior['pose_index']].astype(float)
            r,t,wrist_check=bounded_wrist(local,measured,np.array(prior['rotation_cam_from_wrist']),np.array(prior['translation_cam_from_wrist_m']))
            targets=(measured-t)@r
            derived=local.copy();finger_checks=[]
            for name,chain,endpoint in zip(NAMES,CHAINS,targets):
                points,check=fabrik(local[chain],endpoint)
                derived[chain]=points
                finger_checks.append(dict(finger=name,**check));allchecks.append(check)
            xyz=derived@r.T+t
            jaw=unit(measured[1]-measured[0])
            forward=unit(np.mean(xyz[[6,11,16,21]],axis=0)-xyz[0])
            approach=unit(forward-(forward@jaw)*jaw,unit(np.cross(jaw,r[:,0])))
            row=copy.deepcopy(prior)
            row.update(rotation_cam_from_wrist=r.tolist(),translation_cam_from_wrist_m=t.tolist(),
                xyz_cam0_m=xyz.tolist(),derived_xyz_local_m=derived.tolist(),
                original_sdk_xyz_local_m=local.tolist(),original_target_fk_xyz_cam0_m=prior['xyz_cam0_m'],
                raw_emf_tip_cam0_m=measured.tolist(),raw_emf_tip_source_m=raw_tips.tolist(),
                raw_emf_index=idx,raw_emf_receipt_s=float(raw['receipt_s'][idx]),
                raw_emf_estimated_sample_grid_s=float(raw['estimated_sample_grid_s'][idx]),
                raw_emf_sample_age_s=float(stamp-raw['receipt_s'][idx]),raw_emf_valid=raw['valid'][idx].tolist(),
                raw_emf_marker_rotation_cam0=marker_r.tolist(),raw_emf_marker_translation_cam0_m=marker_t.tolist(),
                raw_emf_camera_localization_quality=prior['quality'],
                raw_emf_positions_measured_in_local_sensor_frame_only=True,
                raw_emf_sensor_origins_are_anatomical_joint_centers=False,
                raw_emf_sensor_to_visible_pad_offset_qualified=False,
                derived_geometry=dict(method='Fixed original OpenXR target-chain lengths, bounded wrist Kabsch, FABRIK interior reconstruction to raw EMF sensor-origin endpoints',
                    measured_nodes='Five raw EMF sensor origins only; image localization still estimated through ID1',
                    interior_joints='Derived IK; not measured human joint centers',original_sdk_articulation_preserved_in_separate_field=True,
                    derived_joint_angles_changed=True,bone_lengths_changed=False,wrist_bounds=dict(rotation_deg=35,translation_m=.080),
                    wrist_check=wrist_check,fingers=finger_checks),
                raw_emf_gripper=dict(center_cam0_m=np.mean(measured[:2],axis=0).tolist(),jaw_axis_cam0=jaw.tolist(),
                    approach_axis_cam0=approach.tolist(),aperture_m=float(np.linalg.norm(measured[1]-measured[0])),
                    aperture_source='Unclipped raw thumb-index sensor-origin separation; not physical pad surface clearance',
                    approach_source='Derived palm direction orthogonalized against measured jaw axis',
                    source_pose_index=prior['pose_index'],source_emf_index=idx),
                original_SDK_articulation_unchanged=False,
                original_SDK_record_unchanged=True,anatomical_metric_calibration_qualified=False,
                independent_named_pad_gate_passed=bool(mount['qualified_named_image_point_gate']),
                displayed_measured_endpoints_are_sensor_origins=True)
            rows.append(row)
        output[clip]=rows
        stats[clip]=dict(frames=len(rows),coverage=before['statistics'][clip]['coverage'],
            longest_nearest_visual_gap_s=before['statistics'][clip]['longest_nearest_visual_gap_s'],
            endpoints_within_2mm=sum(c['endpoint_matches_within_2mm']for row in rows for c in row['derived_geometry']['fingers']),
            total_endpoints=len(rows)*5,unreachable_endpoints=sum(not c['endpoint_reachable_by_chain_lengths']for row in rows for c in row['derived_geometry']['fingers']))
        write(checkpoint,dict(rows=rows,statistics=stats[clip]))
        print(clip,stats[clip]['endpoints_within_2mm'],'/',stats[clip]['total_endpoints'],'derived endpoints within2mm',flush=True)
    result=dict(session=before['session'],clips=output,statistics=stats,
        method='Raw EMF sensor origins in CAM0 plus explicitly derived interior hand; original target SDK preserved separately',
        image_domain=before['image_domain'],source_clock_lag_s=0.,physical_exposure_clock_qualified=False,
        ID0_ID3_merged=False,teacher_motion_used=False,physical_anatomical_accuracy_qualified=False,
        independent_named_pad_gate_passed=bool(mount['qualified_named_image_point_gate']),all_source_frames_exported=True,
        mount_path=str(Path(args.mount).resolve()),mount_sha256=hashlib.sha256(Path(args.mount).read_bytes()).hexdigest(),
        raw_emf_sha256=hashlib.sha256(RAW.read_bytes()).hexdigest(),raw_sdk_record_unchanged=True,
        display_estimates_use_future_visual_anchors=True,
        independent_measurement_scope='Five sensor positions in their EMF coordinate frame; camera placement and sensor-to-pad anatomy remain qualified only as stated by mount checks',
        self_checks=checks,
        summary=dict(frames=sum(len(r)for r in output.values()),total_endpoints=len(allchecks),
            unreachable_endpoints=sum(not c['endpoint_reachable_by_chain_lengths']for c in allchecks),
            endpoints_within_2mm=sum(c['endpoint_matches_within_2mm']for c in allchecks),
            max_bone_length_error_m=max(c['max_bone_length_error_m']for c in allchecks),
            endpoint_error_m_percentiles_50_90_99=np.percentile([c['endpoint_error_m']for c in allchecks],[50,90,99]).tolist(),
            extreme_turn_above_150deg_endpoints=sum(c['extreme_turn_above_150deg']for c in allchecks)))
    write(target,result)
    write(OUT/('emf-hand-pilot-summary.json' if args.pilot else 'emf-hand-reconstruction-summary.json'),{k:v for k,v in result.items()if k!='clips'})
    if args.pilot:render_preview(result,target.with_suffix('.jpg'))
    print(result['summary'],flush=True)


if __name__=='__main__':main()
