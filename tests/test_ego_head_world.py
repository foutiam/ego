"""Geometry/pairing contracts, not device calibration accuracy evidence."""
from copy import deepcopy
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'code'))
from ego_capture import ego_head_world as head, world_space as world, exo_stereo_world as stereo


def reported():
    calibration = {str(i):dict(frame_id=f'cam{i}', width=1920, height=1080,
                    distortion_model='kannala_brandt', K=[750.,0,960.,0,748.,540.,0,0,1],
                    D=[-.03,.003,-.001,.0001]) for i in range(2)}
    transforms = {'stereo':dict(parent_frame_id='cam0', child_frame_id='cam1',
                               translation=[-.062,0,0], rotation=[0,0,0,1]),
                  'imu':dict(parent_frame_id='cam0', child_frame_id='imu0',
                             translation=[10,0,0], rotation=[0,0,0,1])}
    return calibration, transforms


def test_device_profile_uses_frame_ids_and_foxglove_direction_not_imu():
    c,t=reported();p=head.device_profile(c,t,{'serial':'synthetic'})
    assert p['T_b_from_a'][0][3]==.062
    assert p['T_cam0_from_cam1'][0][3]==-.062
    assert p['calibration_source']=='device_reported' and not p['independently_verified']
    t['stereo'].update(parent_frame_id='cam1',child_frame_id='cam0',translation=[.062,0,0])
    assert head.device_profile(c,t,{})['T_b_from_a']==p['T_b_from_a']
    t.pop('stereo')
    with pytest.raises(ValueError,match='双目外参'):head.device_profile(c,t,{})
    c,t=reported();c['0']['distortion_model']='unknown'
    with pytest.raises(ValueError,match='鱼眼'):head.device_profile(c,t,{})


def test_pairing_matches_capture_times_in_history_and_rejects_stale_generation():
    now=1_000_000_000
    def frame(stamp,generation=4,age_ms=40):
        return dict(device_ns=stamp,generation=generation,host_mono_ns=now-int(age_ms*1e6))
    a=[frame(100_000_000),frame(133_000_000)]
    b=[frame(100_000_000),frame(166_000_000)]
    x,y=head.select_pair([a,b],4,now)
    assert x['device_ns']==y['device_ns']==100_000_000
    with pytest.raises(ValueError,match='5 ms'):
        head.select_pair([[a[-1]],[b[-1]]],4,now)
    with pytest.raises(ValueError,match='新鲜'):
        head.select_pair([[frame(1,generation=3)],[frame(1)]],4,now)
    with pytest.raises(ValueError,match='新鲜'):
        head.select_pair([[frame(1,age_ms=600)],[frame(1)]],4,now)


def test_fisheye_rectification_and_two_camera_world_poses_share_table_frame():
    raw=head.device_profile(*reported(),{})
    obj=world.exo_calibration._board(34).getChessboardCorners().astype(float)
    camera_from_board=world.rigid(cv2.Rodrigues(np.array([.35,-.2,.12]))[0],[-.10,-.07,.8])
    xyz=obj@camera_from_board[:3,:3].T+camera_from_board[:3,3]
    T=np.array(raw['T_b_from_a'])
    observations=[];eyes=[]
    for points,eye in zip((xyz,xyz@T[:3,:3].T+T[:3,3]),('eye_a','eye_b')):
        original=stereo.project(points,raw[eye])
        maps,rectified=head.rectified_view(raw[eye]);eyes.append(rectified)
        assert maps[0].shape[:2]==(1080,1920)
        pixels=cv2.fisheye.undistortPoints(original.reshape(-1,1,2),np.array(raw[eye]['K']),
                                         np.array(raw[eye]['D']),P=np.array(rectified['K'])).reshape(-1,2)
        observations.append(dict(board={i:p.tolist() for i,p in enumerate(pixels)},tags={}))
    p=dict(raw,eye_a=eyes[0],eye_b=eyes[1])
    result=head.estimate(observations,p,34)
    expected=world.inverse(camera_from_board@world.BOARD_FROM_WORLD)
    np.testing.assert_allclose(result['T_world_from_cam0'],expected,atol=1e-6)
    np.testing.assert_allclose(result['T_world_from_cam1'],expected@np.array(raw['T_cam0_from_cam1']),atol=1e-6)
    centers=np.array(result['camera_centers_world_m'])
    assert np.linalg.norm(centers[1]-centers[0])==pytest.approx(.062)
    assert result['common_board_corners']==28 and result['quality']['reprojection_rms_px']<1e-5
    assert result['reference_frame']=='cam0_optical'
    observations[1]['board']={}
    with pytest.raises(ValueError,match='共同桌面角点'):head.estimate(observations,p,34)


def test_snapshot_never_reuses_head_pose_after_timeout_or_table_relock():
    tracker=head.LiveEgoHead.__new__(head.LiveEgoHead);tracker.lock=threading.RLock()
    tracker.result=dict(available=True,camera_mono_ns=time.monotonic_ns(),table_anchor_id=8,
                        T_world_from_cam0=np.eye(4).tolist(),frusta_world_m=[[[0,0,0]]])
    config=dict(ego_enabled=True)
    assert tracker.snapshot(config,dict(locked_host_ns=8))['available']
    out=tracker.snapshot(config,dict(locked_host_ns=9))
    assert not out['available'] and 'T_world_from_cam0' not in out
    tracker.result['camera_mono_ns']-=1_000_000_000
    out=tracker.snapshot(config,dict(locked_host_ns=8))
    assert not out['available'] and 'frusta_world_m' not in out
    assert not tracker.snapshot(dict(ego_enabled=False),None)['enabled']


def test_cropped_board_keeps_full_image_coordinates_and_reacquires():
    # Identity map isolates the crop/K shift from fisheye remapping.
    w,h=1920,1080
    u,v=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
    maps=cv2.convertMaps(u,v,cv2.CV_16SC2)
    eye=dict(K=[[900.,0,960.],[0,900.,540.],[0,0,1.]])
    board=world.exo_calibration._board(34).generateImage((480,300))
    def image(x,y):
        gray=np.full((h,w),255,np.uint8);gray[y:y+300,x:x+480]=board
        return cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
    region={}
    first,_=head.observe_board(image(650,350),maps,eye,34,region,False)
    assert len(first['board'])==28 and region['bounds']
    moved,_=head.observe_board(image(670,360),maps,eye,34,region,False)
    np.testing.assert_allclose(np.array(list(moved['board'].values()))-list(first['board'].values()),
                               np.tile([20,10],(28,1)),atol=.2)
    jumped,_=head.observe_board(image(50,50),maps,eye,34,region,False)
    assert len(jumped['board'])==28
    empty,_=head.observe_board(np.full((h,w,3),255,np.uint8),maps,eye,34,region,False)
    assert not empty['board'] and region['bounds'] is None

def test_native_fisheye_board_recovers_corners_outside_rectified_preview():
    raw = head.device_profile(*reported(), {})['eye_a']
    K, D = np.asarray(raw['K']), np.asarray(raw['D'])
    virtual_K = K.copy()
    virtual_K[0, 2] += 2000
    eye = dict(K=virtual_K.tolist())
    size = tuple(raw['image_size'])
    maps = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), virtual_K, size, cv2.CV_16SC2)
    pattern = world.exo_calibration._board(34).generateImage((480, 300))
    gray = np.full(size[::-1], 255, np.uint8)
    gray[390:690, 720:1200] = pattern
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    cropped, _ = head.observe_board(rgb, maps, eye, 34, preview_due=False)
    assert not cropped['board']
    native, preview = head.observe_board(rgb, maps, eye, 34, native_lens=raw)
    assert len(native['board']) == 28 and preview
    pixels = np.array(list(native['board'].values()))
    assert np.isfinite(pixels).all()
    assert pixels[:, 0].min() > size[0]

def test_table_fit_filters_bad_stereo_corners_without_relaxing_threshold():
    raw = head.device_profile(*reported(), {})
    eyes = [head.rectified_view(raw[key])[1] for key in ('eye_a', 'eye_b')]
    profile = dict(raw, eye_a=eyes[0], eye_b=eyes[1])
    obj = world.exo_calibration._board(34).getChessboardCorners()
    R = cv2.Rodrigues(np.array([.35, -.2, .12]))[0]
    xyz = obj @ R.T + [-.1, -.07, .8]
    T = np.asarray(profile['T_b_from_a'])
    good = [stereo.project(xyz, eyes[0]), stereo.project(xyz @ T[:3,:3].T + T[:3,3], eyes[1])]
    good[1][[0,3,20]] += [35., -65.]
    observations = [dict(board={i: uv.tolist() for i, uv in enumerate(eye)}) for eye in good]
    with pytest.raises(ValueError, match='重投影'):
        head.estimate(observations, profile, 34)
    result = head.estimate(observations, profile, 34, reject_outliers=True)
    assert result['quality']['rejected_board_corners'] == 3
    assert result['quality']['reprojection_rms_px'] < 1e-4
