"""Frame-matched EMF/FABRIK reconstruction, preserving the source SDK.

All inputs are supplied by the caller, which must verify source bindings and
publish a new version. This is not calibrated anatomical ground truth.
"""
from pathlib import Path
import copy
import sys
import numpy as np

PROJECT = Path(__file__).resolve().parents[4]
if str(PROJECT / 'scripts') not in sys.path:
    sys.path.insert(0, str(PROJECT / 'scripts'))
from workflow_hand_ik import bounded_wrist, fabrik, TIPS, CHAINS, NAMES
from whitecup_pad_alignment import recover_marker

ORIENTATION_VERSION='raw-emf-sensor-orientation-v1'


def sensor_orientation_channels(raw,samples,stamp,max_age_s,*,source=None,hand=None,linear=None,convention=None):
    """Preserve same-record sensor rotations independently of hand IK validity.

    Raw WXYZ values are unchanged. Matrix conversions require the caller's
    bound SDK convention evidence. Estimated mount/tag/camera/wrist rotations
    only transform sensor axes; they do not identify sensor-to-pad installation.
    """
    empty=[None]*5;false=[False]*5
    output=dict(raw_emf_orientation_schema=ORIENTATION_VERSION,raw_emf_orientation_finger_names=list(NAMES),
        raw_emf_quaternion_wxyz=empty.copy(),raw_emf_quaternion_norm=empty.copy(),raw_emf_orientation_valid=false.copy(),
        raw_emf_sensor_rotation_raw_frame=empty.copy(),raw_emf_sensor_rotation_cam0=empty.copy(),
        raw_emf_sensor_rotation_reference=empty.copy(),raw_emf_sensor_rotation_wrist=empty.copy(),
        raw_emf_orientation_cam0_valid=false.copy(),raw_emf_orientation_reference_valid=false.copy(),raw_emf_orientation_wrist_valid=false.copy(),
        raw_emf_orientation_frame_status='raw_sample_unavailable',raw_emf_sensor_to_pad_mount_known=False,
        raw_emf_orientation_anatomical_truth_qualified=False,raw_emf_orientation_observation_created=False,
        raw_emf_orientation_axis_semantics='Matrix columns are sensor-local XYZ axes in the named destination frame; not anatomical finger/pad axes',
        raw_emf_orientation_frame_chain='R_cam0_sensor=R_cam0_marker @ R_marker_raw @ R_raw_sensor; R_ref_sensor=R_cam0_ref.T @ R_cam0_sensor; R_wrist_sensor=R_cam0_wrist.T @ R_cam0_sensor')
    if not np.isfinite(stamp):return output
    index=int(np.searchsorted(samples,stamp,side='right')-1)
    if index<0 or not 0<=stamp-float(samples[index])<=max_age_s:return output
    output.update(raw_emf_index=index,raw_emf_orientation_record_index=index,
        raw_emf_orientation_receipt_s=float(samples[index]),raw_emf_orientation_sample_age_s=float(stamp-samples[index]))
    if 'quaternion_wxyz' not in raw:
        output['raw_emf_orientation_frame_status']='raw_quaternion_channel_missing';return output
    try:
        values=np.asarray(raw['quaternion_wxyz'][index],float);valid=np.asarray(raw['valid'][index],bool)
    except (IndexError,TypeError,ValueError):
        output['raw_emf_orientation_frame_status']='raw_quaternion_shape_invalid';return output
    if values.shape!=(5,4) or valid.shape!=(5,):
        output['raw_emf_orientation_frame_status']='raw_quaternion_shape_invalid';return output
    norms=np.linalg.norm(values,axis=1);mask=valid&np.isfinite(values).all(axis=1)&(abs(norms-1.)<=.01)
    output.update(raw_emf_quaternion_wxyz=[[float(value) if np.isfinite(value) else None for value in q]for q in values],
        raw_emf_quaternion_norm=[float(value)if np.isfinite(value)else None for value in norms],
        raw_emf_orientation_valid=mask.tolist(),raw_emf_orientation_frame_status='raw_only_convention_unverified',
        raw_emf_orientation_norm_tolerance=.01)
    if 'hand_side'in raw:output['raw_emf_hand_side_code']=int(raw['hand_side'][index])
    proven=bool(isinstance(convention,dict) and convention.get('status')=='PASS'
        and str(convention.get('convention','')).startswith('Active local-to-world rotation')
        and str(convention.get('raw_wire_quaternion_order','')).startswith('WXYZ'))
    output['raw_emf_orientation_convention_verified']=proven
    if not proven:return output
    from scipy.spatial.transform import Rotation
    rotations=[None]*5
    if mask.any():
        converted=Rotation.from_quat(values[mask][:,[1,2,3,0]]).as_matrix()
        for k,matrix in zip(np.flatnonzero(mask),converted):rotations[k]=matrix
    output['raw_emf_sensor_rotation_raw_frame']=[None if matrix is None else matrix.tolist() for matrix in rotations]
    output['raw_emf_orientation_frame_status']='raw_sensor_local_to_raw_emf_tracking_frame'
    def proper(value):
        try:value=np.asarray(value,float)
        except (TypeError,ValueError):return False
        return value.shape==(3,3) and np.isfinite(value).all() and np.allclose(value.T@value,np.eye(3),atol=1e-4) and abs(np.linalg.det(value)-1)<1e-4
    hand=hand or {};source=source or {}
    marker=hand.get('raw_emf_marker_rotation_cam0')
    if hand.get('valid') is not True or not proper(marker) or not proper(linear):return output
    camera=np.asarray(marker)@np.asarray(linear)
    for frame,transform in [('cam0',camera),
            ('reference',np.asarray(source.get('camera',{}).get('R_cam_from_reference',np.zeros((3,3)))).T@camera
             if proper(source.get('camera',{}).get('R_cam_from_reference')) and source.get('camera',{}).get('valid') is True else None),
            ('wrist',np.asarray(hand.get('rotation_cam_from_wrist')).T@camera if proper(hand.get('rotation_cam_from_wrist')) else None)]:
        if transform is None or not proper(transform):continue
        output['raw_emf_sensor_rotation_'+frame]=[None if matrix is None else (transform@matrix).tolist() for matrix in rotations]
        output['raw_emf_orientation_'+frame+'_valid']=mask.tolist()
    output.update(raw_emf_orientation_frame_status='conditional_estimated_camera_reference_wrist_chain',
        raw_emf_orientation_localization_source=hand.get('marker_localization_source','unknown'),
        raw_emf_orientation_global_frames_are_estimates=True,raw_emf_orientation_wrist_is_anatomical_truth=False)
    return output

def observed_marker_samples(source_rows,sdk_rows,evidence,max_age_s=.03):
    """Join direct decoded markers, independently of the SDK wrist estimate."""
    if len(source_rows)!=len(sdk_rows) or len(evidence['times'])!=len(source_rows):
        raise ValueError('Marker source frame counts differ')
    result={}
    for i,(row,hand) in enumerate(zip(source_rows,sdk_rows)):
        if abs(float(evidence['times'][i])-float(row['time_s']))>1e-6:raise ValueError('Marker source time differs')
        source=str(evidence['tag_source'][i]);age=float(evidence['tag_source_age_s'][i])
        if not bool(evidence['tag_valid'][i]) or source not in ('original_cam0_decoded','cam1_decoded') or not 0<=age<=max_age_s:
            continue
        if row['camera'].get('valid') is not True:continue
        rc=np.asarray(row['camera']['R_cam_from_reference'],float);tc=np.asarray(row['camera']['t_cam_from_reference_m'],float)
        rotation=rc@np.asarray(evidence['tag_R_ref'][i],float)
        translation=rc@np.asarray(evidence['tag_t_ref_m'][i],float)+tc
        if (not np.isfinite(rotation).all() or not np.isfinite(translation).all() or
                not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-4) or abs(np.linalg.det(rotation)-1)>1e-4):continue
        stamp=int(Path(row['source_paths'][0]).stem)
        result[stamp]=dict(device_ns=stamp,time_s=float(row['time_s']),pose_index=int(hand['pose_index']),
            rotation_cam_from_marker=rotation,translation_cam_from_marker_m=translation,source=source)
    return result


def reconstruct(clip, source_rows, sdk_rows, unrefined_document, mount, initial, raw, native_pose, *, max_age_s=.03,marker_samples=None,orientation_convention=None):
    """Actually recompute each matched hand in CAM0; unknown frames stay empty.

    ``sdk_rows`` contain the existing camera-to-wrist estimate. The EMF values
    are sensor origins, not calibrated pad points. No SDK data is mutated.
    """
    if not 0 <= max_age_s <= .03:
        raise ValueError('EMF age must be at most 30 ms')
    if len(source_rows) != len(sdk_rows):
        raise ValueError('Source and SDK frame counts differ')
    originals = unrefined_document.get('clips', {}).get(clip)
    by_id = {}
    for row in originals or []:
        key = int(row['device_ns'])
        if key in by_id: raise ValueError('Duplicate marker source device timestamp')
        by_id[key] = row
    samples = np.asarray(raw['receipt_s'], float)
    if samples.ndim != 1 or not len(samples) or not np.isfinite(samples).all() or np.any(np.diff(samples) < 0):
        raise ValueError('EMF receipt clock is unavailable or not monotonic')
    native_pose = np.asarray(native_pose)
    if native_pose.ndim != 3 or native_pose.shape[1:] != (25, 3):
        raise ValueError('SDK input must contain 25 local joints')
    linear = np.asarray(mount['linear_tag_from_raw_emf'], float)
    translation = np.asarray(mount['translation_tag_from_canonical_emf_m'], float)
    if linear.shape != (3,3) or translation.shape != (3,) or not np.isfinite(linear).all() or not np.isfinite(translation).all() or not np.allclose(linear.T@linear, np.eye(3), atol=1e-4) or abs(np.linalg.det(linear)-1)>1e-4:
        raise ValueError('Invalid EMF-to-marker transform')
    output=[]
    for index,(source,prior) in enumerate(zip(source_rows,sdk_rows)):
        row={'source_frame_index':index, 'time_s':source.get('time_s'), 'valid':False}
        try:
            stamp=float(source['time_s']); device=int(Path(source['source_paths'][0]).stem)
            direct=(marker_samples or {}).get(device)
            original=by_id.get(device,direct);pose_index=int(prior['pose_index'])
            if original is None:raise ValueError('No directly observed marker for this exposure')
            if (int(prior['device_ns'])!=device or int(original['device_ns'])!=device or
                abs(float(prior['time_s'])-stamp)>1e-6 or abs(float(original['time_s'])-stamp)>1e-6 or
                int(original['pose_index'])!=pose_index):
                raise ValueError('Source camera, SDK and marker frame identities disagree')
            if not 0 <= pose_index < len(native_pose): raise ValueError('Invalid SDK index')
            local=np.asarray(native_pose[pose_index], dtype=float).copy()
            if not np.isfinite(local).all(): raise ValueError('SDK joints unavailable')
            sample=int(np.searchsorted(samples,stamp,side='right')-1)
            if sample<0: raise ValueError('No earlier EMF receipt')
            age=stamp-float(samples[sample])
            if not 0 <= age <= max_age_s: raise ValueError('EMF receipt is stale or in the future')
            raw_positions=np.asarray(raw['positions_m'][sample],float)
            valid=np.asarray(raw['valid'][sample],bool)
            if raw_positions.shape!=(5,3) or valid.shape!=(5,) or not valid.all() or not np.isfinite(raw_positions).all():
                raise ValueError('Missing five EMF sensor origins')
            if prior.get('global_pose_available',True) is False: raise ValueError('Camera wrist pose unavailable')
            r0=np.asarray(prior['rotation_cam_from_wrist'],float); t0=np.asarray(prior['translation_cam_from_wrist_m'],float)
            if r0.shape!=(3,3) or t0.shape!=(3,) or not np.isfinite(r0).all() or not np.isfinite(t0).all() or not np.allclose(r0.T@r0,np.eye(3),atol=1e-4) or abs(np.linalg.det(r0)-1)>1e-4:
                raise ValueError('Camera wrist transform invalid')
            if direct is not None:
                marker_r=np.asarray(direct['rotation_cam_from_marker']);marker_t=np.asarray(direct['translation_cam_from_marker_m'])
            else:marker_r,marker_t=recover_marker(original,initial)
            measured=(raw_positions@linear.T+translation)@marker_r.T+marker_t
            if not np.isfinite(measured).all(): raise ValueError('EMF camera transformation unavailable')
            r,t,wrist=bounded_wrist(local,measured,r0,t0)
            targets=(measured-t)@r; derived=local.copy(); finger_checks=[]
            for name,chain,endpoint in zip(NAMES,CHAINS,targets):
                points,check=fabrik(local[chain],endpoint);derived[chain]=points
                finger_checks.append(dict(finger=name,**check))
            xyz=derived@r.T+t
            row.update(valid=True,device_ns=device,pose_index=pose_index,
                original_sdk_xyz_local_m=local.tolist(),derived_xyz_local_m=derived.tolist(),xyz_cam0_m=xyz.tolist(),
                rotation_cam_from_wrist=r.tolist(),translation_cam_from_wrist_m=t.tolist(),
                raw_emf_index=sample,raw_emf_receipt_s=float(samples[sample]),raw_emf_sample_age_s=float(age),
                raw_emf_valid=valid.tolist(),raw_emf_tip_source_m=raw_positions.tolist(),raw_emf_tip_cam0_m=measured.tolist(),
                raw_emf_marker_rotation_cam0=np.asarray(marker_r).tolist(),raw_emf_marker_translation_cam0_m=np.asarray(marker_t).tolist(),
                marker_localization_source=direct['source'] if direct else 'historical_independent_marker',
                original_SDK_record_unchanged=True,derived_joint_angles_changed=True,bone_lengths_changed=False,
                wrist_check=wrist,fingers=finger_checks,anatomical_metric_calibration_qualified=False,
                raw_emf_sensor_origins_are_anatomical_joint_centers=False,physical_exposure_sync_qualified=False)
        except (KeyError,IndexError,TypeError,ValueError,OverflowError,np.linalg.LinAlgError) as error:
            row['reason']=str(error)
        # Orientation is a separate raw observation channel. Missing markers or
        # failed Kabsch/FABRIK must not erase a valid recorded sensor quaternion.
        try:orientation_time=float(source.get('time_s',float('nan')))
        except (TypeError,ValueError):orientation_time=float('nan')
        row.update(sensor_orientation_channels(raw,samples,orientation_time,max_age_s,
            source=source,hand=row,linear=linear,convention=orientation_convention))
        output.append(row)
    valid=[row['source_frame_index'] for row in output if row['valid']]
    return dict(status='ready' if valid else 'needs_input',clip=clip,frames=output,
        validSourceFrameIndices=valid,missingInputs=[] if valid else ['No same-frame valid EMF, SDK and wrist localization'],
        method='EMF sensor origins + bounded Kabsch wrist + fixed-chain FABRIK',
        sensor_orientation_schema=ORIENTATION_VERSION,
        raw_orientation_valid_frames=sum(any(row['raw_emf_orientation_valid'])for row in output),
        transformed_orientation_valid_frames=sum(any(row['raw_emf_orientation_wrist_valid'])for row in output),
        sensor_to_pad_mount_known=False,orientation_changes_hand_geometry=False,
        original_sdk_modified=False,anatomical_metric_calibration_qualified=False,
        visual_pose_may_use_future_anchors=True,physical_exposure_sync_qualified=False)
