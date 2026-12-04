"""Regression for DECXIN's missing factory K and the left-20-degree capture goal."""
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from ego_capture import head_stereo_calibration as hc, head_stereo_progress as hp


class UvcStereoTest(unittest.TestCase):
    def test_losing_board_preserves_samples_and_capture_resumes(self):
        obj = hc.object_points(34)
        corners = {i: (100 + x * 2500, 100 + y * 2500) for i, (x, y, _) in enumerate(obj)}
        short = dict(list(corners.items())[:hp.MIN_CORNERS - 1])
        views = iter([corners, corners, corners, short, {}, {}, corners, corners])
        progress = hp.Progress()
        progress.start(34, 120)
        update = progress.callback(lambda _: next(views), obj, estimate_intrinsics=True)
        frame = np.zeros((600, 960), np.uint8)
        for index, expected_kept in enumerate((1, 1, 1, 2)):
            update(frame, frame, {'deviceNs': str(index)}, 100)
            status = progress.snapshot()
            self.assertEqual(status['state'], 'capturing')
            self.assertEqual(status['kept'], expected_kept)
            self.assertEqual(status['latest']['both'], index in (0, 3))

    def test_board_centered_tilts(self):
        board = hc.object_points(34)
        K = np.array([[1150., 0, 960], [0, 1150., 600], [0, 0, 1]])

        def observation(yaw, pitch, roll):
            x, y = np.tan(np.radians([yaw, pitch]))
            center = board.mean(axis=0)
            camera = center + .48 * np.array([x, y, -1])
            forward = center - camera
            forward /= np.linalg.norm(forward)
            right = np.cross([0, 1, 0], forward)
            right /= np.linalg.norm(right)
            axes = np.array([right, np.cross(forward, right), forward])
            R = cv2.Rodrigues(np.array([0., 0., np.radians(roll)]))[0] @ axes
            px, _ = cv2.projectPoints(board, cv2.Rodrigues(R)[0], -R @ camera, K, np.zeros(5))
            return dict(enumerate(px.reshape(-1, 2).tolist()))

        guide = hp.BoardGuide(board)
        for pose in [(0, 0, 0), (20, 0, 40), (-25, 8, -25), (5, -30, 30), (-17, 35, 24)]:
            guide.observe(observation(*pose), (1920, 1200))
        self.assertIsNotNone(guide.model)
        for yaw in (-17, -26, 26):
            measured, pitch, _ = hp.board_tilt(observation(yaw, 5, 35), board, *guide.model, pinhole=True)
            self.assertAlmostEqual(yaw, measured, delta=.5)
            self.assertAlmostEqual(5, pitch, delta=.5)

    def test_windows_camera_identity(self):
        identity = dict(role='uvc_stereo', serial=r'@device_pnp_\\?\usb#camera')
        self.assertRegex(hc.profile_serial(identity), r'^uvc-[a-f0-9]{24}$')
        self.assertIsNone(hc.capture_intrinsics(dict(camera_identity=identity)))
        self.assertEqual(hc.profile_serial(dict(serial='headset-1')), 'headset-1')
