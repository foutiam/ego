from collections import deque
from pathlib import Path
import struct
import sys
import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'tests')]
from visuotactile.ego_imu import decode
from visuotactile.protocol import field,unsigned
from ego_capture.ego_imu_fusion import OrientationAssist,direction_check,interpolate_quaternion
from ego_capture.hand_openxr_tracking import matrix_to_quaternion_xyzw
from ego_capture.world_space import rigid
from test_ego_head_world import reported
from ego_capture.ego_head_world import device_profile


def double(key,value):return unsigned(key*8+1)+struct.pack('<d',value)
def stamp(ns):return field(1,ns//10**9)+field(2,ns%10**9)


def test_actual_advertised_quaternion_raw_batch_and_calibration_layouts():
    schema='visio_schema.v1.ros.geometry_msgs.Quaternion'
    packet=double(4,1.)+field(5,stamp(1_234_567_890))
    q=decode('/ego/imu/0/quat',schema,packet,1)
    assert q['quaternion_xyzw']==[0,0,0,1] and q['device_ns']==1_234_567_890
    with pytest.raises(ValueError,match='单位'):decode('/ego/imu/0/quat',schema,b'',1)
    with pytest.raises(ValueError,match='有限'):decode('/ego/imu/0/quat',schema,double(4,float('nan')),1)
    gyro=double(1,.1)+double(3,-.2);accel=double(3,9.8)
    raw=field(1,stamp(1_000_000_000))+field(2,field(2,gyro)+field(3,accel))+field(2,field(1,2_000_000)+field(2,gyro))
    samples=decode('/ego/imu/0/raw','visio_schema.v1.sensor.ImuRaw',raw,1)['samples']
    assert [s['device_ns'] for s in samples]==[1_000_000_000,1_002_000_000]
    assert samples[0]['angular_velocity']==[.1,0,-.2] and samples[0]['linear_acceleration']==[0,0,9.8]
    info=decode('/ego/imu/0/info','visio_schema.v1.calibration.ImuCalibration',double(18,464)+double(21,.0028),1)
    assert info['update_rate_hz']==464 and info['time_offset_to_cam0_s']==.0028


def motion(inverse=False):
    qs=[];raw=[];R0=cv2.Rodrigues(np.array([.2,-.4,.1]))[0];omega=np.array([.10,.25,-.05])
    for i in range(501):
        ns=1_000_000_000+i*4_000_000;R=R0@cv2.Rodrigues(omega*i*.004)[0]
        qs.append(dict(device_ns=ns,host_mono_ns=ns,generation=0,epoch=0,
                       quaternion_xyzw=list(matrix_to_quaternion_xyzw(R.T if inverse else R))))
        raw.append(dict(device_ns=ns,angular_velocity=omega.tolist()))
    return qs,raw


@pytest.mark.parametrize('inverse',[False,True])
def test_direction_requires_motion_and_distinguishes_inverse_quaternions(inverse):
    qs,raw=motion(inverse)
    result=direction_check(qs,raw)
    assert result['ready'] and result['convention']==('imu_from_reference' if inverse else 'reference_from_imu')
    assert min(result['normalized_errors'])<1e-6
    for r in raw:r['angular_velocity']=[0,0,0]
    assert not direction_check(qs,raw)['ready']


def test_interpolation_handles_sign_equivalence_and_rejects_missing_time():
    qs,_=motion();a=dict(qs[0]);b=dict(qs[1]);b['quaternion_xyzw']=[-x for x in b['quaternion_xyzw']]
    q=interpolate_quaternion([a,b],1_002_000_000)
    assert np.linalg.norm(q)==pytest.approx(1)
    with pytest.raises(ValueError,match='匹配'):interpolate_quaternion([a,b],2_000_000_000)


def test_visual_reference_rotates_camera_but_never_integrates_position_and_expires():
    qs,raw=motion();c,t=reported();t['imu']['translation']=[.01,.02,-.01]
    profile=device_profile(c,t,{})
    f=OrientationAssist();f.configure((0,0,7),t,{'time_offset_to_cam0_s':0})
    assert f.sample(qs,raw,3_000_000_000) is None  # No visual anchor.
    visual=dict(T_world_from_cam0=rigid(np.eye(3),[.1,.2,.4]).tolist(),device_timestamp_ns=[2_000_000_000]*2,
                camera_mono_ns=2_000_000_000,table_anchor_id=7,available=True)
    f.observe_visual(visual,profile,qs)
    out=f.sample(qs,raw,3_000_000_000)
    assert not out['available'] and not out['position_valid'] and out['orientation_available']
    assert out['tracking_state']=='imu_orientation_only' and not out['imu_translation_integrated']
    np.testing.assert_allclose(out['camera_centers_world_m'][0],[.1,.2,.4],atol=1e-12)
    assert not np.allclose(np.array(out['T_world_from_cam0'])[:3,:3],np.eye(3))
    assert f.sample(qs,raw,3_121_000_000) is None  # Freshness is not extended by polling.
    # Fresh IMU alone cannot keep an old position alive indefinitely.
    late=[dict(q,host_mono_ns=q['host_mono_ns']+6_000_000_000) for q in qs]
    assert f.sample(late,raw,9_000_000_000) is None
    f.configure((0,1,7),t,{'time_offset_to_cam0_s':0})
    assert f.sample(qs,raw,3_000_000_000) is None  # Reconnect invalidates alignment.


def test_reader_keeps_sample_time_and_bad_imu_does_not_break_camera_stream():
    from visuotactile.devices import Devices
    from visuotactile.protocol import Message
    d=Devices.__new__(Devices);d.lock=threading.RLock();d.serial_generation={'camera':0};d.session=None
    d.state={'camera':{}};d.ego_imu_history=deque(maxlen=4096);d.ego_imu_raw_history=deque(maxlen=2048)
    d.ego_imu_calibration={};d.ego_imu_epoch=0;d.ego_imu_counts=dict(quaternion=0,raw=0,invalid=0)
    channel=dict(topic='/ego/imu/0/quat',schema='visio_schema.v1.ros.geometry_msgs.Quaternion')
    packets=[double(4,1)+field(5,stamp(1234)),b'']
    parser=SimpleNamespace(channels={20:channel},feed=lambda *a:[Message(20,i,1234,p,100,200,0) for i,p in enumerate(packets)])
    d.consume('camera',parser,b'',100,200)
    assert d.ego_imu_history[-1]['device_ns']==1234 and d.ego_imu_history[-1]['host_mono_ns']==200
    assert d.ego_imu_counts==dict(quaternion=1,raw=0,invalid=1)


def test_direction_reuse_is_bound_to_device_boot_and_never_restores_pose():
    from ego_capture.ego_imu_fusion import verified_direction
    identity=dict(serial='fixture',firmware='1',boot_unix_seconds=12)
    check=dict(ready=True,convention='reference_from_imu',normalized_errors=[.04,1.8],
               moving_samples=34,motion_rad=.34,source='gyro_quaternion_relative_motion')
    record=dict(camera_identity=identity,calibration_id='k1',device_ns=100,direction_check=check)
    restored=verified_direction(record,identity,'k1',101)
    assert restored['ready'] and restored['reused_same_device_boot']
    assert 'alignment' not in restored and 'visual' not in restored
    assert verified_direction(record,dict(identity,boot_unix_seconds=13),'k1',101) is None
    assert verified_direction(record,identity,'k2',101) is None
    assert verified_direction(record,identity,'k1',99) is None
    assert verified_direction(dict(record,direction_check=dict(check,normalized_errors=[.5,1.8])),identity,'k1',101) is None
