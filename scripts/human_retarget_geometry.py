"""Recover static-scene camera motion and audit real stereo fiducials and cup candidates.

Cup silhouettes are explicitly unvalidated candidates, not material-point correspondences
or certified 6D poses. The output cannot authorize a successful training-data export.
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from ego_capture import hand_openxr_tracking as tracking
from depth_vla.resident_queue import atomic_write_json

OUT = _data_root.data_workspace() / 'outputs/human-executable-retarget-20261016'
SESSIONS = _data_root.data_workspace() / 'outputs/capture-station/sessions'
TOOL = ROOT / 'code/ego_capture/tools/openxr_stereo_tracking_experiment.py'
spec = importlib.util.spec_from_file_location('real_stereo_tool', TOOL)
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


def matches(first, second):
    if first is None or second is None or len(second) < 2:
        return []
    return [a for pair in cv2.BFMatcher().knnMatch(first, second, k=2)
            if len(pair) == 2 for a, b in [pair] if a.distance < 0.7 * b.distance]


def triangulate(p0, p1, stereo):
    result = tracking.triangulate_landmarks(p0, p1, stereo, [str(i) for i in range(len(p0))])
    xyz = np.asarray(result.points_cam0_m)
    error = np.maximum(result.residual_px_cam0, result.residual_px_cam1)
    valid = np.asarray(result.valid) & (error < 1.5) & (xyz[:, 2] > .15) & (xyz[:, 2] < 3.)
    return xyz, valid, error


def tag_corners(image):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(image)
    result = {}
    if ids is not None:
        for tag, c in zip(ids.ravel(), corners):
            result.setdefault(int(tag), []).append(c.reshape(4, 2))
    return result


def stereo_tag_records(tags, stereo):
    records = []
    for tag in sorted(set(tags[0]) & set(tags[1])):
        if len(tags[0][tag]) != 1 or len(tags[1][tag]) != 1:
            records.append({'id': tag, 'eligible_marker_pose': False,
                            'reason': 'duplicate ID: physical instance correspondence is ambiguous',
                            'instance_counts': [len(t[tag]) for t in tags]})
            continue
        points, valid, residual = triangulate(tags[0][tag][0], tags[1][tag][0], stereo)
        sides = np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1)
        square = bool(min(sides) > .001 and max(sides) / min(sides) < 1.15)
        record = {'id': tag, 'corners_cam0_m': points.tolist(),
                  'valid_corners': valid.tolist(), 'max_residual_px': float(max(residual)),
                  'side_lengths_m': sides.tolist(), 'square_side_consistency': square,
                  'metric_from': 'stereo rays; no assumed printed tag side',
                  'is_measured_wrist_mount': False, 'eligible_wrist_pose': False,
                  'eligible_marker_pose': bool(all(valid) and square)}
        if record['eligible_marker_pose']:
            x = points[1] - points[0]
            x /= np.linalg.norm(x)
            y = points[3] - points[0]
            y -= x * (x @ y)
            y /= np.linalg.norm(y)
            rotation = np.column_stack([x, y, np.cross(x, y)])
            record['R_cam0_from_marker'] = rotation.tolist()
            record['marker_centre_cam0_m'] = points.mean(axis=0).tolist()
        records.append(record)
    return records


def cup_candidates(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 115), (180, 115, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = float(cv2.contourArea(contour))
        if not (180 < area < 5000 and 12 < w < 105 and 15 < h < 125 and .35 < w / h < 1.7):
            continue
        if not (150 < x < 600 and 130 < y < 490):
            continue
        result.append({'bbox': [x, y, w, h], 'area_px': area,
                       'centre_px': [x + w / 2, y + h / 2]})
    return result


def choose_cup(candidates, previous):
    centre = np.asarray(previous['centre_px'])
    scored = []
    for row in candidates:
        distance = float(np.linalg.norm(np.asarray(row['centre_px']) - centre))
        ratio = row['area_px'] / previous['area_px']
        if distance > 65 or not (.35 < ratio < 2.3):
            continue
        scored.append((distance / 35 + abs(np.log(ratio)), row))
    scored.sort(key=lambda pair: pair[0])
    if not scored or (len(scored) > 1 and scored[1][0] - scored[0][0] < .2):
        return None
    return dict(scored[0][1], heuristic_score=scored[0][0])


def solve_camera(world, pixels, stereo):
    normalized = tracking.undistort_to_normalized(pixels, stereo.camera0)
    good, rotation_vector, translation, inliers = cv2.solvePnPRansac(
        world, normalized, np.eye(3), None, iterationsCount=300,
        reprojectionError=.004, confidence=.999, flags=cv2.SOLVEPNP_EPNP)
    if not good or inliers is None or len(inliers) < 20:
        return {'valid': False, 'reason': 'fewer than 20 static scene inliers'}
    idx = inliers.ravel()
    rotation_vector, translation = cv2.solvePnPRefineLM(
        world[idx], normalized[idx], np.eye(3), None, rotation_vector, translation)
    rotation = cv2.Rodrigues(rotation_vector)[0]
    predicted = tracking.project_points((rotation @ world.T).T + translation.ravel(), stereo.camera0)
    error = np.linalg.norm(predicted - pixels, axis=1)
    # Split-fit disagreement is a repeatability diagnostic, never independent metric accuracy.
    centres = []
    for split in (idx[::2], idx[1::2]):
        ok, rv, tv = cv2.solvePnP(world[split], normalized[split], np.eye(3), None,
                                 flags=cv2.SOLVEPNP_EPNP)
        if ok:
            centres.append(-cv2.Rodrigues(rv)[0].T @ tv.ravel())
    split_delta = float(np.linalg.norm(centres[0] - centres[1])) if len(centres) == 2 else None
    return {'valid': True, 'R_cam_from_reference': rotation.tolist(),
            't_cam_from_reference_m': translation.ravel().tolist(),
            'camera_centre_reference_m': (-rotation.T @ translation.ravel()).tolist(),
            'inliers': len(idx), 'matches': len(world),
            'median_inlier_residual_px': float(np.median(error[idx])),
            'split_fit_camera_position_disagreement_m': split_delta,
            'is_independent_accuracy_measurement': False}


def run(session, *, camera=True):
    directory = SESSIONS / session
    rows = tool.read_stereo_pairs(directory)
    stereo = tool.stereo_from_session(directory, scale=.5)
    sift = cv2.SIFT_create(nfeatures=2500)
    first = cv2.imread(str(directory / 'derived' / rows[0]['image']))
    other = cv2.imread(str(directory / 'derived' / rows[0]['image1']))
    mask = np.full(first.shape[:2], 255, np.uint8)
    mask[280:, :330] = 0  # Initial human hand/arm, declared image exclusion.
    mask[:260, 400:] = 0  # Changing monitors, not static background geometry.
    key0, desc0 = sift.detectAndCompute(first, mask)
    key1, desc1 = sift.detectAndCompute(other, None)
    initial = matches(desc0, desc1)
    p0 = np.asarray([key0[m.queryIdx].pt for m in initial])
    p1 = np.asarray([key1[m.trainIdx].pt for m in initial])
    xyz, good, error = triangulate(p0, p1, stereo)
    world = xyz[good]
    reference_desc = np.asarray([desc0[m.queryIdx] for m, flag in zip(initial, good) if flag])
    # Explicit image-review seed for the SMALL white cup behind the stationary tall cup.
    # It is an initialization, not a reviewed segmentation or ground-truth object pose.
    previous = [{'centre_px': [450., 316.], 'area_px': 1200.},
                {'centre_px': [496., 316.], 'area_px': 1200.}]
    frames = []
    video = cv2.VideoWriter(str(OUT / f'{session}-geometry-preview.mp4'),
                            cv2.VideoWriter_fourcc(*'mp4v'), 5., (960, 540))
    try:
        for row in rows:
            images = [cv2.imread(str(directory / 'derived' / row[k])) for k in ('image', 'image1')]
            tags = [tag_corners(im) for im in images]
            tag_records = stereo_tag_records(tags, stereo)
            record = {'t_s': row['t_s'], 'device_ns': row['device_ns'],
                      'host_mono_ns': row['host_mono_ns'], 'image': row['image'], 'image1': row['image1'],
                      'tags_cam0': list(tags[0]), 'tags_cam1': list(tags[1]), 'stereo_tags': tag_records,
                      'duplicate_ids': [sorted(tag for tag, instances in view.items() if len(instances) > 1)
                                        for view in tags]}
            if camera:
                key, desc = sift.detectAndCompute(images[0], None)
                matched = matches(reference_desc, desc)
                record['camera'] = solve_camera(
                    np.asarray([world[m.queryIdx] for m in matched]),
                    np.asarray([key[m.trainIdx].pt for m in matched]), stereo) if len(matched) >= 20 else {'valid': False}
                selected = []
                for view, image in enumerate(images):
                    candidate = choose_cup(cup_candidates(image), previous[view])
                    selected.append(candidate)
                    if candidate:
                        previous[view] = candidate
                record['cup_candidates'] = selected
                if all(selected):
                    points, valid, residual = triangulate(
                        [selected[0]['centre_px']], [selected[1]['centre_px']], stereo)
                    record['cup_silhouette_diagnostic'] = {
                        'point_cam0_m': points[0].tolist(), 'front_facing_and_low_residual': bool(valid[0]),
                        'max_residual_px': float(residual[0]), 'eligible_as_object_pose': False,
                        'reason': 'silhouette centres are not guaranteed corresponding material points; no orientation/shape fit'}
                for candidate in cup_candidates(images[0]):
                    x, y, w, h = candidate['bbox']
                    cv2.rectangle(images[0], (x, y), (x + w, y + h), (0, 150, 180), 1)
                if selected[0]:
                    x, y, w, h = selected[0]['bbox']
                    cv2.rectangle(images[0], (x, y), (x + w, y + h), (0, 255, 0), 2)
            for tag, instances in tags[0].items():
                for corners in instances:
                    cv2.polylines(images[0], [corners.astype(np.int32)], True, (255, 0, 255), 1)
                    cv2.putText(images[0], f'tag {tag}', tuple(corners[0].astype(int)),
                                cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 0, 255), 1)
            cv2.putText(images[0], f'{row["t_s"]:.2f}s  candidates, NOT accepted object poses',
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 255), 1)
            video.write(images[0])
            frames.append(record)
    finally:
        video.release()
    valid_cameras = [r['camera'] for r in frames if r.get('camera', {}).get('valid')]
    result = {'session': session, 'source_evidence': 'real_devices', 'static_reference_points': len(world),
              'static_reference_frame': rows[0]['image'], 'frames': frames,
              'camera_valid_frames': len(valid_cameras),
              'camera_median_residual_px': float(np.median([r['median_inlier_residual_px'] for r in valid_cameras])) if valid_cameras else None,
              'accepted_object_pose_frames': 0,
              'object_track_status': 'CANDIDATES_ONLY_NOT_A_VALIDATED_6D_TRACK',
              'stereo_geometry': stereo.as_record()}
    atomic_write_json(OUT / f'{session}-geometry.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', default='20261012-013914-8e4a7f')
    parser.add_argument('--tags-only', action='store_true')
    parser.add_argument('--attempt-dir', default='geometry-v2')
    args = parser.parse_args()
    OUT = OUT / args.attempt_dir
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / f'{args.session}-geometry.json').exists():
        raise FileExistsError('Preserve the consumed geometry attempt')
    run(args.session, camera=not args.tags_only)
