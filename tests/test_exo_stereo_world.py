"""Synthetic numerical tests; these are not this device's calibration evidence."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'code'))
from ego_capture import exo_stereo_world as stereo, world_space as world
from ego_capture.hand_openxr_tracking import quaternion_xyzw_to_matrix
from ego_capture.fiducial_registration import marker_object_points


def profile(model='pinhole'):
    eye = dict(model=model, image_size=[1920, 1200],
               K=[[1050., 0, 960.], [0, 1060., 600.], [0, 0, 1.]],
               D=[-.04, .005, 0., 0.] if model=='fisheye' else [-.04, .005, 0., 0., 0.])
    T = world.rigid(cv2.Rodrigues(np.array([.002, -.008, .001]))[0], [-.075, .0003, .0001])
    return stereo.validate_profile(dict(schema=stereo.SCHEMA, source_id='fixture-device',
                                        layout=stereo.DEFAULT_LAYOUT, eye_a=eye, eye_b=deepcopy(eye), T_b_from_a=T.tolist()))


def project_pair(points, p):
    T = np.asarray(p['T_b_from_a'])
    return (stereo.project(points, p['eye_a']),
            stereo.project(points @ T[:3, :3].T+T[:3, 3], p['eye_b']))


def test_prefix_and_eye_boundaries_not_a_naive_half_split():
    frame = np.zeros((1200, 4000), np.uint8)
    frame[:, :160] = 99
    frame[:, 160:2080] = 11
    frame[:, 2080:] = 22
    a, b = stereo.split_frame(frame, stereo.DEFAULT_LAYOUT)
    assert a.shape == b.shape == (1200, 1920)
    assert np.all(a == 11) and np.all(b == 22)
    with pytest.raises(ValueError, match='分辨率改变'):
        stereo.split_frame(frame[:, :3840], stereo.DEFAULT_LAYOUT)


def test_native_gray_preserves_luma_and_row_padding():
    import av
    f=av.VideoFrame(322,240,'yuv420p')
    plane=f.planes[0]
    values=np.arange(plane.height*plane.line_size,dtype=np.uint8).reshape(plane.height,plane.line_size)
    plane.update(values.tobytes())
    gray=world.native_gray(f)
    assert gray.shape==(240,322) and gray.flags.c_contiguous
    np.testing.assert_array_equal(gray,values[:240,:322])
    gray[0,0]=255
    assert np.frombuffer(plane,dtype=np.uint8)[0]==0  # Owned copy, safe across capture threads.


def test_bad_profile_and_overlap_rejected():
    p = profile()
    p['T_b_from_a'][0][3] *= 1000
    with pytest.raises(ValueError, match='基线'):
        stereo.validate_profile(p)
    bad = deepcopy(stereo.DEFAULT_LAYOUT);bad['eye_b_roi'][0] = 2000
    with pytest.raises(ValueError, match='重叠'):
        stereo.validate_layout(bad)
    with pytest.raises(ValueError, match='单目内参'):
        stereo.validate_profile(dict(schema='ego-exo-calibration-v1'))
    with pytest.raises(ValueError, match='固定 EXO'):
        world.validate_config(dict(camera='cam0'))


def test_tag_only_frame_avoids_table_detector_at_native_resolution(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('locked-table fast frame must skip ChArUco')
    monkeypatch.setattr(cv2.aruco, 'CharucoDetector', forbidden)
    gray=np.full((1200,1920),255,np.uint8)
    dictionary=cv2.aruco.DICT_APRILTAG_36h11
    gray[500:600,900:1000]=cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(dictionary),1,100)
    result=stereo.observe(gray,34,dictionary,detect_board=False)
    assert not result['board_checked'] and result['board']=={}
    assert set(result['tags'])=={1}
    np.testing.assert_allclose(result['tags'][1][0],[900,500],atol=1)


def test_tag_roi_native_coordinates_motion_loss_and_full_reacquisition():
    dictionary=cv2.aruco.DICT_APRILTAG_36h11
    tracker=stereo.TagRegion(dictionary, [1,2,3,4,5])
    tag=cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(dictionary),1,100)
    def frame(x,y):
        gray=np.full((1200,1920),255,np.uint8)
        gray[y:y+100,x:x+100]=tag
        return gray
    first=tracker.observe(frame(900,500))
    assert first['search_mode']=='full'
    moved=tracker.observe(frame(925,510))
    assert moved['search_mode']=='roi'
    np.testing.assert_allclose(moved['tags'][1][0], [925,510], atol=1)
    jump=tracker.observe(frame(100,100))
    assert jump['search_mode']=='reacquire'
    np.testing.assert_allclose(jump['tags'][1][0], [100,100], atol=1)
    lost=tracker.observe(np.full((1200,1920),255,np.uint8))
    assert lost['tags']=={} and tracker.bounds is None


@pytest.mark.parametrize('model', ['pinhole','fisheye'])
def test_triangulation_and_metric_rigid_fit(model):
    p = profile(model)
    obj = np.array([[x, y, 0.] for x in [0., .04, .08] for y in [0., .04, .08]])
    R = cv2.Rodrigues(np.array([.3, -.2, .1]))[0];t=np.array([-.04, -.03, .7])
    actual = obj@R.T+t
    a,b = project_pair(actual,p)
    points,error = stereo.triangulate(a,b,p)
    np.testing.assert_allclose(points,actual,atol=1e-8)
    T,q = stereo.stereo_pose(obj,a,b,p)
    np.testing.assert_allclose(T,world.rigid(R,t),atol=1e-8)
    assert q['rigid_fit_rms_mm']<1e-5 and error<1e-5
    with pytest.raises(ValueError):
        stereo.stereo_pose(obj,a,b+[0,40],p)


def test_distant_small_tag_uses_depth_noise_but_keeps_pixel_correspondence_gate():
    p=profile()
    for eye in ('eye_a','eye_b'):
        p[eye]['K'][0][0]=p[eye]['K'][1][1]=600.
    obj=np.array([[-.024,.024,0],[.024,.024,0],[.024,-.024,0],[-.024,-.024,0]])
    a,b=project_pair(obj+[0,0,.8],p)
    rng=np.random.default_rng(21)
    a+=rng.normal(0,.45,a.shape);b+=rng.normal(0,.45,b.shape)
    with pytest.raises(ValueError,match='刚体几何'):
        stereo.stereo_pose(obj,a,b,p)
    T,q=stereo.stereo_pose(obj,a,b,p,adaptive_metric=True)
    assert 8<q['rigid_fit_rms_mm']<q['rigid_fit_limit_mm']<=30
    assert q['assumed_corner_noise_px']==.5 and q['reprojection_rms_px']<1
    np.testing.assert_allclose(T[:3,3],[0,0,.8],atol=.004)
    with pytest.raises(ValueError,match='重投影'):
        stereo.stereo_pose(obj,a,b+[0,40],p,adaptive_metric=True)


@pytest.mark.parametrize('model',['pinhole','fisheye'])
def test_analytic_stereo_jacobian_matches_finite_differences(monkeypatch,model):
    original=stereo.least_squares
    def checked(fun,x0,**kwargs):
        analytic=kwargs['jac'](x0)
        eps=1e-6
        numerical=np.column_stack([(fun(x0+np.eye(6)[j]*eps)-fun(x0-np.eye(6)[j]*eps))/(2*eps)
                                   for j in range(6)])
        np.testing.assert_allclose(analytic,numerical,rtol=2e-5,atol=2e-5)
        return original(fun,x0,**kwargs)
    monkeypatch.setattr(stereo,'least_squares',checked)
    p=profile(model)
    obj=np.array([[x,y,z] for x in [0.,.04] for y in [0.,.04] for z in [0.,.025]])
    R=cv2.Rodrigues(np.array([.4,-.2,.15]))[0]
    a,b=project_pair(obj@R.T+[.1,-.1,.7],p)
    rng=np.random.default_rng(19)
    a+=rng.normal(0,.1,a.shape);b+=rng.normal(0,.1,b.shape)
    _,quality=stereo.stereo_pose(obj,a,b,p,adaptive_metric=True)
    assert quality['reprojection_rms_px']<.3


def test_source_never_accesses_head_even_when_exo_missing():
    class Devices:
        lock=threading.RLock()
        exo=SimpleNamespace(feeds={})
        @property
        def latest(self):
            raise AssertionError('head camera must not be accessed')
        @property
        def calibration(self):
            raise AssertionError('head calibration must not be accessed')
    tracker=world.LiveWorld.__new__(world.LiveWorld)
    tracker.lock=threading.RLock();tracker.anchor=None;tracker.anchor_samples=[]
    tracker.app=SimpleNamespace(devices=Devices())
    with pytest.raises(ValueError,match='不会切换到头戴'):
        tracker.source(world.default_config())


def observations(config,p,camera_from_board,camera_from_block):
    board=world.exo_calibration._board(config['table_square_mm']).getChessboardCorners()
    points=board@camera_from_board[:3,:3].T+camera_from_board[:3,3]
    a,b=project_pair(points,p)
    out=[dict(board={i:v.tolist() for i,v in enumerate(uv)},tags={}) for uv in (a,b)]
    row=config['markers'][0]
    obj=marker_object_points(row['side_m'])@quaternion_xyzw_to_matrix(row['quaternion_xyzw']).T+row['position_m']
    xyz=obj@camera_from_block[:3,:3].T+camera_from_block[:3,3]
    for eye,uv in zip(out,project_pair(xyz,p)):
        eye['tags'][1]=uv.tolist()
    return out


def test_fixed_anchor_survives_hidden_board_but_invalidates_visible_movement():
    p=profile()
    c=world.validate_config(json.loads((ROOT/'configs/world-space-left.example.json').read_text()))
    c['exo_profile']='fixture.json'
    tracker=world.LiveWorld.__new__(world.LiveWorld)
    tracker.lock=threading.RLock()
    tracker.collecting=tracker.calibrating=False
    tracker.anchor_requested=True;tracker.anchor=None;tracker.anchor_samples=[]
    camera_from_board=world.rigid(cv2.Rodrigues(np.array([.3,-.2,.1]))[0],[-.1,-.08,.8])
    camera_from_block=world.rigid(cv2.Rodrigues(np.array([.5,.2,.1]))[0],[.1,.02,.7])
    obs=observations(c,p,camera_from_board,camera_from_block)
    for _ in range(12):result=tracker.locate(obs,p,c)
    assert tracker.anchor is not None and not tracker.anchor_requested
    expected=np.linalg.inv(camera_from_board@world.BOARD_FROM_WORLD)@camera_from_block
    np.testing.assert_allclose(result['T_world_from_block'],expected,atol=1e-5)
    # Rough mounting enables the full wrist transform without claiming that the
    # installation is measured; it still requires genuine stereo tag geometry.
    c.update(mount_preview=True, mount_note='20/60 mm estimate; zero tilt assumption',
             T_wrist_from_block=world.rigid(np.eye(3), [.020, 0, .060]).tolist())
    result=tracker.locate(obs,p,c)
    np.testing.assert_allclose(result['T_world_from_wrist'],
                               expected@world.inverse(np.asarray(c['T_wrist_from_block'])),atol=1e-5)
    assert result['mount_quality']=='rough_preview' and not result['mount_calibration_confirmed']
    no_tags=deepcopy(obs)
    for eye in no_tags:eye['tags']={}
    assert 'T_world_from_wrist' not in tracker.locate(no_tags,p,c)
    hidden=deepcopy(obs)
    for eye in hidden:eye['board']={}
    assert 'T_world_from_block' in tracker.locate(hidden,p,c)
    for eye in hidden:eye['board_checked']=False
    assert 'T_world_from_wrist' in tracker.locate(hidden,p,c)
    shifted=camera_from_board.copy();shifted[0,3]+=.08
    moved=tracker.locate(observations(c,p,shifted,camera_from_block),p,c)
    assert tracker.anchor is None and 'T_world_from_block' not in moved
    assert '位置变化' in moved['reason']


def test_multiview_stereo_calibration_recovers_independent_holdout_geometry():
    p=profile()
    obj=world.exo_calibration._board(34).getChessboardCorners()
    samples=[]
    for i in range(28):
        r=np.array([.45*np.sin(i*.7),.40*np.cos(i*.5),.12*np.sin(i*.4)])
        t=np.array([-.12+.16*np.sin(i*.8),-.07+.13*np.cos(i*.6),.60+.12*np.cos(i*.3)])
        xyz=obj@cv2.Rodrigues(r)[0].T+t
        a,b=project_pair(xyz,p)
        samples.append(dict(obj=obj.tolist(),a=a.tolist(),b=b.tolist()))
    fitted=stereo.calibrate(samples,stereo.DEFAULT_LAYOUT,'fixture-device',34)
    np.testing.assert_allclose(fitted['T_b_from_a'],p['T_b_from_a'],atol=1e-4)
    assert fitted['quality']['held_out_samples']==7
    assert fitted['quality']['held_out_max_rms_px']<.01
    with pytest.raises(ValueError,match='倾斜或画面位置'):
        stereo.calibrate([samples[0]]*20,stereo.DEFAULT_LAYOUT,'fixture-device',34)
