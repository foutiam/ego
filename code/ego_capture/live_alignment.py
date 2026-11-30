"""Live view of the unified hand/camera coordinate frames while recording.

One snapshot = the newest CAM0 (and paired CAM1) exposure at the recorded resolution, run through
the same chain 01 uses offline (world_frame.locate_wrists with the wrist tag layout). The result is
returned as a 3-D scene in the CAM0 frame (x right, y down, z forward, metres):

  * CAM0 and CAM1 (from the device-reported stereo extrinsics),
  * the wrist_local frame (X back of the hand, Y thumb, Z fingertips) and each detected tag's pose,
  * the glove's 25-node SDK skeleton (bridge skeleton_pose, wrist_local) placed by cameraFromWrist,
  * the table frame from the fixed ChArUco table board when it is in view (the same
    table_pose_from_image fit the board-mode world frame uses; holdout RMS <= 3 px).

The page draws it in its own panel next to the two camera feeds. Display only: nothing here is
written or used as an input to computation.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

STEREO_PAIR_NS = 8_000_000  # CAM1 exposure counts as the CAM0 pair within 8 ms (recorded pairs use 5 ms).


def _matrix(pose):
    m = np.eye(4)
    m[:3, :3] = np.asarray(pose['rotation'] if 'rotation' in pose else pose['matrix'], float)
    m[:3, 3] = np.asarray(pose['translationM'] if 'translationM' in pose else pose['translation_m'], float)
    return m


def _frame(m):
    """A pose as origin plus the three unit axes (columns), rounded for transport."""
    return dict(origin=np.round(m[:3, 3], 4).tolist(), axes=np.round(m[:3, :3].T, 4).tolist())


def _cam1(cal):
    from .hand_openxr_tracking import quaternion_xyzw_to_matrix
    ext = (cal.get('reported_transforms') or {}).get('/ego/camera/1/extrinsics') or {}
    if (ext.get('parent_frame_id'), ext.get('child_frame_id')) != ('cam0', 'cam1'):
        return None
    try:
        m = np.eye(4)
        m[:3, :3] = quaternion_xyzw_to_matrix(ext['rotation'])
        m[:3, 3] = ext['translation']
    except (KeyError, TypeError, ValueError):
        return None
    return _frame(m)


def _table(gray, lens, square_mm):
    """cameraFromTable from the ChArUco table board in this exposure, or None when it is not seen."""
    from .exo_calibration import BOARD, _board, table_pose_from_image
    if square_mm is None or 'kannala' not in str(lens.get('distortion_model')).lower():
        return None
    board = _board(square_mm)
    fit = table_pose_from_image(gray, lens, board, cv2.aruco.CharucoDetector(board))
    if not fit:
        return None
    m = np.eye(4)
    m[:3, :3] = np.asarray(fit['R_camera_from_table'], float)
    m[:3, 3] = np.asarray(fit['t_camera_from_table_m'], float).ravel()
    size = float(square_mm) / 1000
    return dict(_frame(m), sizeM=[BOARD['width'] * size, BOARD['height'] * size], squareMm=float(square_mm),
                holdoutRmsPx=round(float(fit['holdout_rms_px']), 2))


def hand_scene(gray, gray1, cal, layouts, skeletons, target_from_cam0=None, *, observations=None):
    from .world_frame import locate_wrists

    wrists = locate_wrists(gray, cal, layouts, gray1, observations=observations)
    return place_hands(wrists, layouts, skeletons, target_from_cam0)


def place_hands(wrists, layouts, skeletons, target_from_cam0=None):
    from .marker_layout import marker_in_wrist

    target = np.eye(4) if target_from_cam0 is None else target_from_cam0
    hands = {}
    for side, wrist in wrists.items():
        row = dict(status=wrist.get('status'), markerIds=wrist.get('markerIds', []),
                   rejectedMarkerIds=wrist.get('rejectedMarkerIds', []), observedIdsByEye=wrist.get('observedIdsByEye', []))
        if wrist.get('markerAgreement'):
            row['markerAgreement'] = wrist['markerAgreement']
        pose = wrist.get('cameraFromWrist')
        if pose:
            frame = target @ _matrix(pose)
            row['wrist'] = _frame(frame)
            row['tags'] = [dict(idx=m['idx'], sideM=next(tag['side_m'] for tag in layouts[side]['markers']
                                                       if tag['idx'] == m['idx']),
                                **_frame(target @ _matrix(m['cameraFromMarker'])))
                           for m in wrist.get('markers', [])] if target_from_cam0 is not None else [
                               dict(idx=m['idx'], sideM=m['side_m'], **_frame(frame @ _matrix(marker_in_wrist(m))))
                               for m in layouts[side]['markers'] if m['idx'] in row['markerIds']]
            skeleton = skeletons.get(side)
            if skeleton and skeleton.get('positions_local'):
                local = np.asarray(skeleton['positions_local'], float)
                positions = local @ frame[:3, :3].T + frame[:3, 3]
                row['skeleton'] = dict(names=skeleton.get('names'), points=np.round(positions, 4).tolist(),
                                       timestampS=skeleton.get('timestamp_sec', skeleton.get('bridge_timestamp_sec')))
        hands[side] = row
    return hands


def snapshot(devices, layouts, *, layout_source, square_mm=None):
    """The current scene, or a status explaining why there is none."""
    started = time.perf_counter()
    with devices.lock:
        left, right = devices.latest[0], devices.latest[1]
        skeleton = (devices.state.get('glove') or {}).get('skeleton_pose')
    if not left or time.monotonic() - left['arrived'] > 3:
        return dict(status='waiting', message='等待 CAM0 画面')
    cal = devices.calibration_record()
    lens = (cal.get('reported') or {}).get('/ego/camera/0/intrinsics') or {}
    if not lens.get('width'):
        return dict(status='waiting', message='尚未收到相机自报内参')
    if not layouts:
        return dict(status='no_layout', message='没有腕部标签表')
    gray = cv2.cvtColor(left['rgb'], cv2.COLOR_RGB2GRAY)
    paired = (right is not None and abs(int(right['device_ns']) - int(left['device_ns'])) <= STEREO_PAIR_NS)
    gray1 = cv2.cvtColor(right['rgb'], cv2.COLOR_RGB2GRAY) if paired else None
    try:
        table = _table(gray, lens, square_mm)
    except (cv2.error, ValueError, KeyError):
        table = None
    hands = hand_scene(gray, gray1, cal, layouts,
                       {(skeleton.get('hand_side') or 'left'): skeleton} if skeleton else {})
    return dict(status='ok', frame='cam0', units='m', convention='x 右 / y 下 / z 前（CAM0）',
                deviceNs=str(left['device_ns']), stereoPaired=bool(paired), layoutSource=layout_source,
                cam1=_cam1(cal), table=table, hands=hands, skeletonLive=bool(skeleton and skeleton.get('positions_local')),
                note='显示用：与 01 对齐同一算法（原图找标签、同一标签表），不写入任何结果',
                elapsedMs=round((time.perf_counter() - started) * 1000))
