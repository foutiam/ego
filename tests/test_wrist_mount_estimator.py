import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from ego_capture.hand_openxr_tracking import FisheyeCamera, StereoGeometry, project_points
from ego_capture import wrist_calibration as editor
from ego_capture.wrist_mount_estimator import PALM, TRAIN, HOLDOUT, MountEstimator, fit_mount, palm_pose
from ego_capture.world_space import rigid


class MountEstimatorTests(unittest.TestCase):
    def test_two_eyes_recover_mount_in_wrist_frame(self):
        lens = FisheyeCamera('eye', 960, 600, (590, 0, 480, 0, 590, 300, 0, 0, 1), (.01, 0, 0, 0))
        stereo = StereoGeometry(lens, lens, tuple(np.eye(3).flat), (.064, 0, 0))
        palm = np.array([[0, 0, 0], [-.030, .071, .004], [-.010, .078, .006],
                         [.011, .074, .007], [.031, .061, .005]])
        mount = rigid(Rotation.from_euler('xyz', [80, 11, -21], degrees=True).as_matrix(), [.024, .037, -.013])
        for sign in (-1, 1):
            local = palm * [sign, 1, 1]
            skeleton = dict(names=PALM[::-1], positions_local=local[::-1].tolist())
            estimates = []
            for i in range(TRAIN + HOLDOUT):
                wrist = rigid(Rotation.from_euler('xyz', [5*i, -8*i, 3*i], degrees=True).as_matrix(),
                              [.012*i, -.05, .36+.009*i])
                xyz = local @ wrist[:3, :3].T + wrist[:3, 3]
                pixels = [project_points(xyz, lens), project_points(stereo.to_cam1(xyz), lens)]
                measured = palm_pose(stereo, pixels, skeleton)
                estimates.append(np.linalg.solve(measured, wrist @ mount))
            candidate, error = fit_mount(estimates)
            np.testing.assert_allclose(candidate, mount, atol=1e-7)
            self.assertEqual(error, {'mm': 0, 'deg': 0})
            estimates[-1][0, 3] += .03
            with self.assertRaisesRegex(ValueError, '独立核验'):
                fit_mount(estimates)

    def test_one_stationary_view_cannot_fill_collection(self):
        run = MountEstimator()
        run.begin('profile')
        with patch.object(run, 'observe', return_value=(np.eye(4), np.eye(4))) as observe:
            for stamp in (1, 1, 2, 3, 4):
                run.collect({'pair': [dict(device_ns=stamp * 300_000_000)]}, None, 'left', {}, {})
        self.assertEqual(observe.call_count, 4)
        self.assertEqual(len(run.samples), 1)

    def test_automatic_routes_are_disabled_for_old_and_new_clients(self):
        for action in ('auto_mount_start', 'auto_mount_step'):
            for params in ({'hand_side': 'left'}, {'profile_id': '@right', 'idx': 1}):
                with self.assertRaisesRegex(ValueError, '已关闭'):
                    editor.handle(None, dict(action=action, **params))

    def test_printed_faces_recover_same_block_and_exclude_separate_wrist_patch(self):
        from ego_capture.fiducial_registration import marker_object_points
        from ego_capture.wrist_mount_estimator import locate_block
        targets = editor.standard_block()
        self.assertEqual({i: round(s * 1000) for i, (s, _) in targets.items()},
                         {1: 48, 2: 35, 3: 35, 4: 35, 5: 35})
        lens = FisheyeCamera('eye', 960, 600, (590, 0, 480, 0, 590, 300, 0, 0, 1), (.01, 0, 0, 0))
        stereo = StereoGeometry(lens, lens, tuple(np.eye(3).flat), (.064, 0, 0))
        block = rigid(Rotation.from_euler('xyz', [15, 37, -23], degrees=True).as_matrix(), [.02, .03, .45])
        for idx, (size, face) in targets.items():
            tag = block @ face
            xyz = marker_object_points(size) @ tag[:3, :3].T + tag[:3, 3]
            eyes = [[dict(id=idx, corners_px=project_points(points, lens))] for points in (xyz, stereo.to_cam1(xyz))]
            found, measured = locate_block(eyes, targets, stereo, [None, None])
            self.assertEqual(found, idx)
            np.testing.assert_allclose(measured, block, atol=1e-6)
        with self.assertRaisesRegex(ValueError, '重复'):
            locate_block([eyes[0] * 2, eyes[1]], targets, stereo, [None, None])
        with self.assertRaisesRegex(ValueError, '同一个面'):
            locate_block([[dict(eyes[0][0], id=6)], eyes[1]], targets, stereo, [None, None])

    def test_manual_translation_flip_and_side_specific_reload(self):
        from tempfile import TemporaryDirectory
        devices = SimpleNamespace(lock=threading.RLock(), session=None)
        with TemporaryDirectory() as tmp:
            app = SimpleNamespace(devices=devices, root=Path(tmp), recording_world=lambda:
                                  SimpleNamespace(wrist_profile_changed=lambda: None))
            for side, axis, offset in [('left', 'y', [17, 12, 65]), ('right', 'x', [10, -15, 43])]:
                base = editor.handle(app, dict(action='manual_block_setup', hand_side=side))
                self.assertIsNone(base['sha256'])
                params = dict(hand_side=side, offsetMm=offset, flip=axis, sha256=base['sha256'])
                with patch.object(editor, 'editor_preview', return_value={}) as preview:
                    editor.handle(app, dict(params, action='manual_block_frame', baseRotationDeg=base['baseRotationDeg']))
                preview_rows = preview.call_args.args[3]
                saved = editor.handle(app, dict(params, action='manual_block_save'))
                pose = rigid(Rotation.from_euler(axis, 180, degrees=True).as_matrix(), np.array(offset) / 1000)
                rows = editor.handle(app, dict(action='markers', profile_id=saved['active']))
                expected_ids = {1, 2, 3, 4, 5} if side == 'left' else {7, 8, 9, 10, 11}
                self.assertEqual(set(preview_rows), expected_ids)
                self.assertEqual({row['idx'] for row in rows['markers']}, expected_ids)
                for row in rows['markers']:
                    expected = pose @ editor.standard_block(side)[row['idx']][1]
                    np.testing.assert_allclose(editor.apply_values(row), expected, atol=1e-8)
                    np.testing.assert_allclose(editor.apply_values(editor.editor_values(preview_rows[row['idx']])),
                                               expected, atol=1e-8)
                with self.assertRaisesRegex(ValueError, '已更新'):
                    editor.handle(app, dict(params, action='manual_block_save'))
            left = editor.handle(app, dict(action='manual_block_setup', hand_side='left'))
            np.testing.assert_allclose(left['offsetMm'], [17, 12, 65])
            rotation = Rotation.from_euler('xyz', left['baseRotationDeg'], degrees=True).as_matrix()
            np.testing.assert_allclose(rotation, np.diag([-1, 1, -1]), atol=1e-8)

    def test_right_print_fold_relative_to_top_tag(self):
        faces = editor.standard_block('right')
        size, top = faces[7]
        self.assertAlmostEqual(size, .048)
        for idx, axis, degrees, position in (
                (8, 'x', -90, [0, -.030, .0225]), (9, 'y', -90, [.030, 0, .0225]),
                (10, 'x', 90, [0, .030, .0225]), (11, 'y', 90, [-.030, 0, .0225])):
            size, face = faces[idx]
            self.assertAlmostEqual(size, .035)
            relative = np.linalg.solve(top, face)
            np.testing.assert_allclose(relative[:3, 3], position, atol=1e-8)
            np.testing.assert_allclose(relative[:3, :3],
                                       Rotation.from_euler(axis, degrees, degrees=True).as_matrix(), atol=1e-8)
        self.assertNotIn(12, faces)
