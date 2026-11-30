"""Metric registration and live-data gates; synthetic geometry is not hardware evidence."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from ego_capture import world_space as ws
from ego_capture.fiducial_registration import marker_object_points
from ego_capture.hand_openxr_tracking import quaternion_xyzw_to_matrix
from visuotactile.skeleton_stream import NODE_NAMES


def config():
    return ws.validate_config(json.loads((ROOT / 'configs/world-space-left.example.json').read_text()))


def test_print_geometry_and_no_unmeasured_wrist_defaults():
    c = config()
    assert c['table_square_mm'] == 34 and c['table_confirmed']
    assert c['T_wrist_from_block'] is None and not c['mount_confirmed']
    rows = c['markers']
    assert [r['idx'] for r in rows] == [1, 2, 3, 4, 5]  # ID 6 is a separate wrist patch.
    normals = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, -1, 0], [0, 0, -1]]
    for row, normal in zip(rows, normals):
        R = quaternion_xyzw_to_matrix(row['quaternion_xyzw'])
        np.testing.assert_allclose(-R[:, 2], normal, atol=1e-12)
        assert row['side_m'] == (.048 if row['idx'] == 1 else .035)
    c['mount_confirmed'] = True
    with pytest.raises(ValueError, match='安装变换'):
        ws.validate_config(c)


def test_transform_rotates_both_positions_and_orientations_and_never_scales():
    R = cv2.Rodrigues(np.array([0., 0., np.pi/2]))[0]
    T = ws.rigid(R, [.1, .2, .3])
    points = [[0., 0., 0.]] + [[.01*i, 0., 0.] for i in range(1, 25)]
    sk = dict(coordinate_frame='wrist_local', names=list(NODE_NAMES), positions_local=points,
              orientations_local_xyzw=[[0., 0., 0., 1.]]*25)
    result = ws.transform_skeleton(sk, T)
    np.testing.assert_allclose(result['positions_world_m'][4], [.1, .24, .3])
    np.testing.assert_allclose(quaternion_xyzw_to_matrix(result['orientations_world_xyzw'][4]), R, atol=1e-12)
    np.testing.assert_allclose(ws.inverse(T) @ T, np.eye(4), atol=1e-12)
    with pytest.raises(ValueError):
        ws.rigid(R*2, [0, 0, 0])
    sk['positions_local'][3][1] = float('nan')
    with pytest.raises(ValueError, match='有限'):
        ws.transform_skeleton(sk, T)


def test_rough_mount_is_explicit_and_never_claims_confirmed_calibration():
    c = config()
    c.update(mount_preview=True, mount_note='20/60 mm 粗量；Y 与旋转估计为零')
    with pytest.raises(ValueError, match='安装变换'):
        ws.validate_config(c)
    c['T_wrist_from_block'] = ws.rigid(np.eye(3), [.020, 0, .060]).tolist()
    c = ws.validate_config(c)
    assert ws.mount_enabled(c)
    assert ws.mount_status(c)['mount_quality'] == 'rough_preview'
    assert not ws.mount_status(c)['mount_calibration_confirmed']
    c['mount_note'] = ''
    with pytest.raises(ValueError, match='注明'):
        ws.validate_config(c)
    c.update(mount_note='estimate', mount_confirmed=True)
    with pytest.raises(ValueError, match='不能同时'):
        ws.validate_config(c)


def test_mount_update_preserves_table_anchor_but_geometry_change_clears_it(tmp_path):
    tracker = ws.LiveWorld.__new__(ws.LiveWorld)
    tracker.lock = threading.RLock()
    tracker.app = SimpleNamespace(devices=SimpleNamespace(lock=threading.RLock(), session=None))
    tracker.path = tmp_path / 'world-space.json'
    tracker.config = config()
    tracker.collecting = tracker.calibrating = tracker.anchor_requested = False
    tracker.anchor_samples = []
    tracker.anchor = {'T_world_from_camera': np.eye(4).tolist()}
    tracker.snapshot = lambda: dict(config=tracker.config, anchor=tracker.anchor)
    c = deepcopy(tracker.config)
    c.update(mount_preview=True, mount_note='estimate',
             T_wrist_from_block=ws.rigid(np.eye(3), [.020, 0, .060]).tolist())
    assert tracker.save(c)['anchor'] is not None
    assert json.loads(tracker.path.read_text())['mount_preview']
    c['table_square_mm'] = 35
    assert tracker.save(c)['anchor'] is None


def test_temporal_pairing_selects_matching_side_and_rejects_stale_input():
    history = [dict(hand_side='left', bridge_timestamp_sec=1.020),
               dict(hand_side='right', bridge_timestamp_sec=1.000),
               dict(hand_side='left', bridge_timestamp_sec=float('nan'))]
    c = config()
    sample, delta = ws.pair_skeleton(history, 1_000_000_000, c)
    assert sample is history[0] and delta == pytest.approx(20.)
    c['glove_time_offset_ms'] = -20
    assert ws.pair_skeleton(history, 1_000_000_000, c)[1] == pytest.approx(0.)
    with pytest.raises(ValueError, match='超出配对'):
        ws.pair_skeleton(history, 2_000_000_000, c)


@pytest.mark.parametrize('model', ['pinhole', 'fisheye'])
@pytest.mark.parametrize('planar', [True, False])
def test_metric_pose_recovery_with_distortion(model, planar):
    points = np.array([[x, y, 0.] for y in [0., .04, .08] for x in [0., .04, .08]])
    if not planar:
        points[::2, 2] = .03
    K = np.array([[900., 0, 640], [0, 890., 360], [0, 0, 1]])
    D = np.array([-.03, .001, .0001, -.0001])
    rvec, tvec = np.array([.4, -.25, .1]), np.array([-.05, -.04, .6])
    project = cv2.fisheye.projectPoints if model == 'fisheye' else cv2.projectPoints
    pixels = project(points.reshape(-1, 1, 3), rvec, tvec, K, D)[0]
    result, quality = ws.solve_pose(points, pixels, K, D, model)
    np.testing.assert_allclose(result, ws.rigid(cv2.Rodrigues(rvec)[0], tvec), atol=1e-7)
    assert quality['reprojection_rms_px'] < 1e-7 and not quality['ambiguous']


def synthetic_scene(c):
    """Render the actual dictionaries and metric board/tag corners into one exposure."""
    K = np.array([[1200., 0, 640], [0, 1200., 480], [0, 0, 1]])
    D = np.zeros(5)
    camera_from_board = ws.rigid(cv2.Rodrigues(np.array([.4, -.2, .1]))[0], [-.17, -.08, .65])
    world_from_block = ws.rigid([[0, 0, 1], [0, -1, 0], [1, 0, 0]], [.32, -.08, .015])
    camera_from_block = camera_from_board @ ws.BOARD_FROM_WORLD @ world_from_block
    canvas = np.full((960, 1280), 255, np.uint8)

    def paste(image, obj, pose):
        nonlocal canvas
        r = cv2.Rodrigues(pose[:3, :3])[0]
        uv = cv2.projectPoints(np.array(obj, dtype=float), r, pose[:3, 3], K, D)[0].reshape(4, 2)
        h, w = image.shape
        source = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
        H = cv2.getPerspectiveTransform(source, uv.astype(np.float32))
        rendered = cv2.warpPerspective(image, H, (1280, 960), borderValue=255)
        canvas = np.minimum(canvas, rendered)

    s = c['table_square_mm']/1000
    board = ws.exo_calibration._board(c['table_square_mm']).generateImage((1600, 1000))
    paste(board, [[0, 0, 0], [8*s, 0, 0], [8*s, 5*s, 0], [0, 5*s, 0]], camera_from_board)
    row = c['markers'][0]
    tag = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), 1, 300)
    corners = marker_object_points(row['side_m']) @ quaternion_xyzw_to_matrix(row['quaternion_xyzw']).T + row['position_m']
    paste(tag, corners, camera_from_block)
    return canvas, K, D, world_from_block


def test_real_detectors_composition_and_mount_gate():
    c = config()
    image, K, D, expected_block = synthetic_scene(c)
    result = ws.detect_scene(image, K, D, 'pinhole', c)
    assert result['board_corner_count'] >= 8 and result['used_marker_ids'] == [1]
    assert 'T_world_from_wrist' not in result
    np.testing.assert_allclose(np.array(result['T_world_from_block'])[:3, 3], expected_block[:3, 3], atol=.003)
    mount = ws.rigid(cv2.Rodrigues(np.array([.1, .2, -.15]))[0], [.02, .003, .06])
    c.update(mount_confirmed=True, T_wrist_from_block=mount.tolist())
    result = ws.detect_scene(image, K, D, 'pinhole', c)
    expected_wrist = expected_block @ np.linalg.inv(mount)
    np.testing.assert_allclose(np.array(result['T_world_from_wrist'])[:3, 3], expected_wrist[:3, 3], atol=.004)
    # No stale-table fallback when a moving camera loses the table.
    blank = ws.detect_scene(np.full_like(image, 255), K, D, 'pinhole', c)
    assert 'T_world_from_wrist' not in blank and 'T_world_from_block' not in blank


def test_snapshot_hides_all_stale_geometry():
    tracker = ws.LiveWorld.__new__(ws.LiveWorld)
    tracker.lock = threading.RLock()
    tracker.config = config()
    tracker.app = SimpleNamespace(exo_intrinsics=lambda: {})
    tracker.path = ROOT / 'work-test-not-existing/world-space.json'
    tracker.collecting = tracker.calibrating = tracker.anchor_requested = False
    tracker.calibration_samples = []
    tracker.calibration_message = 'test'
    tracker.saved_quality = None
    tracker.anchor = None
    tracker.result = dict(available=True, camera_mono_ns=time.monotonic_ns()-2_000_000_000,
                          skeleton={'old': True}, T_world_from_block=np.eye(4).tolist(),
                          T_world_from_wrist=np.eye(4).tolist())
    old = tracker.snapshot()
    assert not old['available'] and not old['tracking_fresh']
    assert not {'skeleton', 'T_world_from_block', 'T_world_from_wrist'} & old.keys()
    tracker.result['camera_mono_ns'] = time.monotonic_ns()
    assert tracker.snapshot()['tracking_fresh']


def test_disabled_cam0_pose_does_not_initialize_inference(monkeypatch):
    from visuotactile import devices
    def forbidden(*args, **kwargs):
        raise AssertionError('disabled pose must not initialize a detector')
    monkeypatch.setattr(devices, 'HandPose', forbidden)
    d = devices.Devices.__new__(devices.Devices)
    d.config = {'pose_fps': 10}
    d.lock = threading.RLock()
    d.vision_sides = ()
    d.state = {'pose': {'enabled': False, 'model_ready': False}}
    d.latest = [None, None]
    d.stop = threading.Event()
    waits = iter([False, True])
    monkeypatch.setattr(d.stop, 'wait', lambda seconds: next(waits))
    d._pose()
    assert d.state['pose']['enabled'] is False
    assert d.state['pose']['model_ready'] is False
