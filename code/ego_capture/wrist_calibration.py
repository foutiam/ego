"""Estimate a tag installation relative to a known wrist tag; keep validation separate."""
import base64
from collections import Counter
from itertools import combinations
from copy import deepcopy
from datetime import datetime, timezone
from functools import lru_cache
import json
from pathlib import Path
import time
import warnings

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from . import ego_head_world, fiducial_registration, head_stereo_profiles, marker_layout, world_frame, wrist_graph, wrist_profiles
from .hand_openxr_tracking import FisheyeCamera, StereoGeometry, project_points
from .live_alignment import _frame, _matrix
from .world_space import pair_skeleton


NEW_PROFILES = {'@left': 'left', '@right': 'right'}
MAX_EDITS = 32
TAG_ID_MAX = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11).bytesList.shape[0] - 1


def setup(root):
    rows = []
    if marker_layout.layout_path(root).is_file():
        rows.append(dict(id='', label='工作站标签位置表 · 左手'))
    current = wrist_profiles.current(root)
    labels = {'draft':'草稿', 'archived':'已归档'}
    for name, entry in wrist_profiles.profiles(root).items():
        profile = entry['profile']
        side = '左手' if profile['markers'][0].get('side', 'left') == 'left' else '右手'
        status = labels.get(profile['status'], '')
        label = (profile.get('label') or name) + f" · {side} · v{profile['version']}"
        rows.append(dict(id=name, label=label + (' · ' + status if status else '')))

    return dict(profiles=rows, active=current['activeProfileId'] if current else None, maxTagId=TAG_ID_MAX,
                graph=wrist_graph.collection_options())


def select_layout(root, profile_id):
    if profile_id in NEW_PROFILES:
        return NEW_PROFILES[profile_id], dict(frame=marker_layout.LAYOUT_FRAME, markers=[]), None, None
    if profile_id:
        entry = wrist_profiles.profiles(root).get(profile_id)
        if entry is None:
            raise ValueError('所选腕部档案已不可用，请重开工具')
        profile = entry['profile']
        side, layout = next(iter(wrist_profiles.layouts(dict(activeProfileId=profile_id, profile=profile)).items()))
        return side, layout, entry['sha256'], profile
    layout = marker_layout.load_layout(root)
    if not layout.get('from_disk'):
        raise ValueError('请先在 00 保存实际安装的标签位置表，或选择已有腕部档案')
    layout = {k: layout[k] for k in ('frame', 'markers')}
    return 'left', layout, wrist_profiles.canonical_sha256(layout), None


def live_head_stereo(identity):
    serial = head_stereo_profiles.profile_serial(identity)
    if not serial:
        return None
    try:
        return head_stereo_profiles.latest(str(serial))
    except (OSError, KeyError, ValueError) as error:
        raise ValueError(f'无法读取当前头戴双目标定档：{error}') from error


def normalized_cameras(reported, transforms, identity, head_stereo=None):
    if head_stereo is not None:
        resolved = head_stereo_profiles.apply_profile(
            dict(reported=reported, reported_transforms=transforms, camera_identity=identity), head_stereo)
        reported, transforms = resolved['reported'], resolved['reported_transforms']
    profile = ego_head_world.device_profile(reported, transforms, identity)
    stereo = np.asarray(profile['T_cam0_from_cam1'])
    calibration = dict(
        reported={'/ego/camera/' + c['frame_id'][-1] + '/intrinsics': c
                  for c in reported.values() if c.get('frame_id') in ('cam0', 'cam1')},
        reported_transforms={'/ego/camera/1/extrinsics': dict(
            parent_frame_id='cam0', child_frame_id='cam1',
            rotation=Rotation.from_matrix(stereo[:3, :3]).as_quat().tolist(), translation=stereo[:3, 3].tolist())})
    return profile, calibration


def editor_values(row):
    return values_from_mount(row['idx'], row['side_m'], _matrix(marker_layout.marker_in_wrist(row)))


def values_from_mount(idx, size_m, mount):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Gimbal lock detected')
        angles = Rotation.from_matrix(mount[:3, :3]).as_euler('xyz', degrees=True)
    return dict(idx=idx, sizeMm=size_m * 1000,
                offsetMm=(mount[:3, 3] * 1000).tolist(), rotationDeg=angles.tolist())


def apply_values(values):
    if not isinstance(values, dict):
        raise ValueError('请填写腕部安装偏移')
    offset, angles = values.get('offsetMm'), values.get('rotationDeg')
    if any(not isinstance(v, list) or len(v) != 3 or
           any(type(item) not in (int, float) or not np.isfinite(item) for item in v) for v in (offset, angles)):
        raise ValueError('请输入有效的 X/Y/Z 位置和旋转')
    if max(map(abs, offset)) > marker_layout.POSITION_LIMIT_M * 1000 or max(map(abs, angles)) > 360:
        raise ValueError('腕部偏移超出范围，请检查单位')
    transform = np.eye(4)
    transform[:3, 3] = np.asarray(offset) / 1000
    transform[:3, :3] = Rotation.from_euler('xyz', angles, degrees=True).as_matrix()
    return transform


def edited_rows(rows, edits):
    if not isinstance(edits, list) or len(edits) > MAX_EDITS or not all(isinstance(v, dict) for v in edits):
        raise ValueError('标签修改格式无效')
    ids = [value.get('idx') for value in edits]
    if (any(type(idx) is not int or not 0 <= idx <= TAG_ID_MAX for idx in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError('标签编号重复或超出 AprilTag 范围')
    output = dict(rows)
    for edit in edits:
        idx = edit['idx']
        previous = rows.get(idx)
        size = edit.get('sizeMm', previous['side_m'] * 1000 if previous else None)
        if type(size) not in (int, float) or not 5 <= size <= 500:
            raise ValueError(f'ID {idx} 的黑框边长须为 5–500 mm')
        mount = apply_values(edit)
        if np.max(np.abs(mount[:3, 3])) > .5:
            raise ValueError(f'ID {idx} 的腕部偏移须在 ±500 mm 内')
        output[idx] = dict(previous or {}, idx=idx, side_m=size / 1000,
                           position_m=mount[:3, 3].tolist(), rotation=mount[:3, :3].flatten().tolist(),
                           quaternion_xyzw=Rotation.from_matrix(mount[:3, :3]).as_quat().tolist())
    return output


class EditorFrameUnavailable(ValueError):
    """No fresh camera frame is available yet."""


def frame_for_editor(app, *, latest_stereo=False, position=False, use_world_cache=True):
    devices = app.devices
    with devices.lock:
        if devices.session or devices.state['mode'] != 'live':
            raise ValueError('请在实时录制开始前调整标定')
        generation = devices.serial_generation['camera']
    frame = app.recording_world().wrist_editor_frame() if use_world_cache else None
    if frame and frame['generation'] == generation and not (latest_stereo or position):
        return frame
    with devices.lock:
        histories = [list(history) for history in devices.world_camera_history]
        reported, transforms, identity = deepcopy((devices.calibration, devices.transforms, devices.identity))
        skeletons = list(devices.skeleton_history)
    now = time.monotonic_ns()
    if position:
        left = next((row for row in reversed(histories[0]) if row['generation'] == generation), None)
        if left is None or now - left['host_mono_ns'] > 500_000_000:
            raise EditorFrameUnavailable('等待头戴相机画面')
        # Reuse a very recent processed stereo exposure when available. A
        # delayed world solve must not block adjusting from the live camera.
        if (frame and frame['generation'] == generation and frame.get('tags') is not None
                and left['host_mono_ns'] - frame['pair'][0]['host_mono_ns'] <= 65_000_000):
            return frame
        return dict(pair=(left, None), generation=generation, reported=reported, transforms=transforms,
                    identity=identity, world=None, skeletons=skeletons)
    try:
        pair = ego_head_world.select_pair(histories, generation, now)
    except ValueError as error:
        if latest_stereo:
            raise EditorFrameUnavailable(str(error)) from None
        left = next((row for row in reversed(histories[0]) if row['generation'] == generation), None)
        if not left or (now - left['host_mono_ns']) / 1e6 > 500:
            raise EditorFrameUnavailable('等待头戴相机画面') from None
        pair = (left, None)
    if frame and frame['generation'] == generation and all(
            cached is live for cached, live in zip(frame['pair'], pair, strict=True)):
        return frame
    return dict(pair=pair, generation=generation, reported=reported, transforms=transforms, identity=identity,
                world=None, skeletons=skeletons)


def compare_marker_poses(markers, rows):
    """Compare independent tag-derived wrist poses on one exposure in CAM0."""
    poses = {}
    for idx, marker in markers.items():
        mount = _matrix(marker_layout.marker_in_wrist(rows[idx]))
        poses[idx] = _matrix(marker['cameraFromMarker']) @ np.linalg.inv(mount)
    results = {}
    for a, b in combinations(sorted(poses), 2):
        error = difference(poses[a], poses[b])
        results[a, b] = dict(**error, stereo=markers[a]['stereo'] and markers[b]['stereo'],
                            agrees=error['mm'] <= marker_layout.AGREEMENT_TRANSLATION_M * 1000
                            and error['deg'] <= marker_layout.AGREEMENT_ROTATION_DEG)
    return poses, results


def align_mounts_from_exposure(measured, rows, reference_id, *, pending=None):
    """Anchor this exposure to one trusted mount and recompute the other stereo mounts."""
    if reference_id not in rows:
        raise ValueError('请先选择要作为参考的标签')
    stereo = {idx: marker for idx, marker in measured.items() if marker['stereo']}
    targets = rows.keys() - {reference_id} if pending is None else pending
    eligible = targets & stereo.keys()
    result = dict(referenceId=reference_id, suggestions=[], matchingIds=[],
                  skippedIds=sorted(targets - stereo.keys()), outlierIds=[])
    if reference_id not in stereo:
        if pending is not None:
            return dict(result, state='waiting_reference')
        raise ValueError(f'参考标签 ID {reference_id} 未通过双目拟合，请让两眼都看见它')
    if not eligible:
        if pending is not None:
            return dict(result, state='waiting_target')
        raise ValueError(f'请让 ID {reference_id} 和至少另一枚已登记标签同时进入双目画面')
    reference_mount = _matrix(marker_layout.marker_in_wrist(rows[reference_id]))
    camera_from_wrist = _matrix(stereo[reference_id]['cameraFromMarker']) @ np.linalg.inv(reference_mount)
    wrist_from_camera = np.linalg.inv(camera_from_wrist)
    for idx in sorted(eligible):
        row = rows[idx]
        mount = _matrix(marker_layout.marker_in_wrist(row))
        camera_from_marker = _matrix(stereo[idx]['cameraFromMarker'])
        error = difference(camera_from_wrist, camera_from_marker @ np.linalg.inv(mount))
        if error['mm'] <= .01 and error['deg'] <= .01:
            result['matchingIds'].append(idx)
            continue
        values = values_from_mount(idx, row['side_m'], wrist_from_camera @ camera_from_marker)
        if max(map(abs, values['offsetMm'])) > 500:
            result['outlierIds'].append(idx)
            continue
        result['suggestions'].append(values)
    return dict(result, state='sampled')


def solve_stereo_tags(rows, cal, observations, grays):
    """Fit physical tag corners directly, without requiring a monocular wrist pose."""
    try:
        cameras = []
        for eye, image in enumerate(grays):
            lens = cal['reported'][f'/ego/camera/{eye}/intrinsics']
            scale = image.shape[1] / lens['width']
            if abs(scale - image.shape[0] / lens['height']) >= .001:
                return {}, set()
            cameras.append(FisheyeCamera.from_intrinsics(f'cam{eye}', lens, scale=scale))
        stereo = StereoGeometry.from_device_transform(
            *cameras, cal['reported_transforms']['/ego/camera/1/extrinsics'])
    except (KeyError, ValueError, cv2.error):
        return {}, set()
    left, right = ({tag['id']: tag['corners_px'] for tag in eye} for eye in observations)
    measured, rejected = {}, set()
    for idx in rows.keys() & left.keys() & right.keys():
        try:
            fit = world_frame.stereo_marker(left[idx], right[idx], rows[idx]['side_m'], stereo)
        except (ValueError, cv2.error, np.linalg.LinAlgError):
            fit = None
        if fit is None:
            rejected.add(idx)
        else:
            measured[idx] = dict(stereo=True, eye=0, cameraFromMarker=world_frame.pose(
                fit['matrix'], fit['translation_m'], 'detected_tag'))
    return measured, rejected


def reanchor_mounts(rows, value):
    """Move the full installation with the selected tag and preserve tag-to-tag geometry."""
    idx = value.get('idx') if isinstance(value, dict) else None
    if type(idx) is not int or idx not in rows:
        raise ValueError('请选择腕部标签')
    changed = edited_rows(rows, [value])[idx]
    previous = _matrix(marker_layout.marker_in_wrist(rows[idx]))
    target = _matrix(marker_layout.marker_in_wrist(changed))
    # Changing the printed size alone never moves the other tags.
    if np.allclose(target, previous, rtol=0., atol=1e-10):
        return [editor_values(changed)]
    shift = target @ np.linalg.inv(previous)
    values = [value if key == idx else values_from_mount(key, row['side_m'],
        shift @ _matrix(marker_layout.marker_in_wrist(row))) for key, row in rows.items()]
    edited_rows(rows, values)
    return values


def position_tags(gray, *, full_scan=False):
    """Find tags on a small image and refine corner locations on native pixels."""
    height, width = gray.shape
    if full_scan or width <= 720:
        return fiducial_registration.detect_marker(gray, refine=True)
    small = cv2.resize(gray, (720, round(height * 720 / width)), interpolation=cv2.INTER_AREA)
    detections = fiducial_registration.detect_marker(small, refine=True)
    scale = np.array([width / small.shape[1], height / small.shape[0]])
    for tag in detections:
        corners = np.float32((np.asarray(tag['corners_px']) + .5) * scale - .5)
        if (corners.min(axis=0) >= 4).all() and (corners.max(axis=0) <= [width - 5, height - 5]).all():
            cv2.cornerSubPix(gray, corners, (3, 3), (-1, -1),
                             (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 16, .05))
        tag['corners_px'] = corners.tolist()
    return detections


def editor_preview(app, side, saved, edited, idx, *, full_scan=False, align_reference=None, watch=None,
                   graph=False, position=False, include_image=True):
    try:
        if position:
            frame = frame_for_editor(app, position=True)
        else:
            frame = frame_for_editor(app, latest_stereo=True) if graph else frame_for_editor(app)
    except EditorFrameUnavailable as error:
        if watch is None:
            raise
        alignment = dict(state='waiting_camera')
        if graph or position:
            alignment['reason'] = str(error)
        return dict(alignment=alignment)
    left, right = frame['pair']
    head_stereo = live_head_stereo(frame['identity'])
    camera_calibration = dict(source='factory_reported')
    calibration = frame.get('calibration')
    if head_stereo is not None:
        # Cached world poses and detections may have used factory optics. Reuse the
        # pixels, but solve and draw wrist poses with the current station profile.
        _, calibration = normalized_cameras(frame['reported'], frame['transforms'], frame['identity'], head_stereo)
        camera_calibration = dict(source='station_profile', version=head_stereo['version'], sha256=head_stereo['sha256'])
    if watch is not None:
        cursor = dict(generation=frame['generation'], deviceNs=str(left['device_ns']))
        if head_stereo is not None:
            cursor['headStereoSha256'] = head_stereo['sha256']
        after = watch['after']
        if after is not None:
            if after['generation'] != cursor['generation']:
                return dict(alignment=dict(state='camera_changed'))
            if after.get('headStereoSha256') != cursor.get('headStereoSha256'):
                return dict(alignment=dict(state='calibration_changed'))
        if (after is None and not position) or (after and int(cursor['deviceNs']) <= int(after['deviceNs'])):
            return dict(alignment=dict(state='waiting_frame'), cursor=after or cursor,
                        cameraCalibration=camera_calibration)
    raw = left['rgb']
    grays = frame.get('grays')
    if not grays:
        grays = [cv2.cvtColor(row['rgb'], cv2.COLOR_RGB2GRAY) if row else None for row in (left, right)]
    gray, gray_right = grays
    # The tracking cache deduplicates IDs. Calibration looks for duplicate
    # prints and new combinations on the full frame even when tracks exist.
    tags = frame.get('tags') if position or not full_scan else None
    if tags is None:
        tags = [position_tags(gray, full_scan=full_scan), []] if position else [
            fiducial_registration.detect_marker(image, refine=True) if image is not None else []
            for image in grays]
    seen = [Counter(tag['id'] for tag in eye) for eye in tags]
    duplicates = {idx for eye in seen for idx, count in eye.items() if count > 1}
    unique = [[tag for tag in eye if tag['id'] not in duplicates] for eye in tags]
    if right is not None and calibration is None:
        try:
            _, calibration = normalized_cameras(frame['reported'], frame['transforms'], frame['identity'])
        except (KeyError, ValueError):
            pass
    lenses = calibration['reported'] if calibration is not None else frame['reported']
    lens = next((c for c in lenses.values() if c.get('frame_id') == 'cam0'), None)
    stereo_ready = right is not None and bool(calibration and calibration.get('reported_transforms'))
    cal = calibration if stereo_ready else dict(reported={'/ego/camera/0/intrinsics': lens or {}})

    def solve(rows):
        if not rows or not lens:
            return {}, set()
        if graph or position:
            measured, rejected = solve_stereo_tags(rows, cal, unique, grays) if stereo_ready else ({}, set())
            if position:
                try:
                    scale = gray.shape[1] / lens['width']
                    if abs(scale - gray.shape[0] / lens['height']) >= .001:
                        return measured, rejected
                    camera = FisheyeCamera.from_intrinsics('cam0', lens, scale=scale)
                except (KeyError, ValueError):
                    return measured, rejected
                for tag in unique[0]:
                    key = tag['id']
                    if key not in rows or key in measured or key in rejected:
                        continue
                    try:
                        pose = fiducial_registration.marker_pose_cam(tag['corners_px'], camera, rows[key]['side_m'])
                    except (ValueError, cv2.error):
                        continue
                    if pose['translation_m'][2] > 0 and pose['reprojection_error_px'] <= 4:
                        measured[key] = dict(stereo=False, eye=0, cameraFromMarker=world_frame.pose(
                            pose['matrix'], pose['translation_m'], 'detected_tag'))
            return measured, rejected

        def locate(markers):
            layout = {side: dict(frame=marker_layout.LAYOUT_FRAME, markers=markers)}
            return world_frame.locate_wrists(gray, cal, layout, gray_right if stereo_ready else None,
                                             observations=unique, right_mono=True).get(side, {})

        hand = locate(list(rows.values()))
        reports = [hand]
        if hand.get('status') == 'unresolved' and len(rows) > 1:
            reports = [locate([row]) for key, row in rows.items() if key in seen[0] or key in seen[1]]
        return ({m['idx']: m for report in reports for m in report.get('markers', [])},
                {key for report in reports for key in report.get('rejectedMarkerIds', [])})

    measured, rejected = solve(edited)
    # Installation offsets don't change observed tag pose. Solve again only if the printed size changed.
    resized = {key: row for key, row in saved.items() if edited[key]['side_m'] != row['side_m']}
    before_measured = {key: value for key, value in measured.items() if key in saved and key not in resized}
    if resized:
        old_sizes, _ = solve(resized)
        before_measured.update(old_sizes)
    before_poses, before = compare_marker_poses(before_measured, saved)
    alignment = None
    before_alignment = {}
    if align_reference is not None:
        alignment = align_mounts_from_exposure(measured, edited, align_reference,
                                               pending=watch['pending'] if watch is not None else None)
        if alignment['suggestions']:
            _, before_alignment = compare_marker_poses(measured, edited)
            edited = edited_rows(edited, alignment['suggestions'])
    after_poses, after = compare_marker_poses(measured, edited)
    pairs = [dict(a=a, b=b, saved=before.get((a, b)), edited=after.get((a, b)),
                  **({'beforeAlignment': before_alignment[a, b]} if (a,b) in before_alignment else {}))
             for a, b in sorted(before.keys() | after.keys())]
    checks = []
    for key in sorted(set(edited) | seen[0].keys() | seen[1].keys()):
        observation = measured.get(key)
        if key in duplicates:
            state = 'duplicate'
        elif key not in edited:
            state = 'undeclared'
        elif observation:
            state = 'stereo' if observation['stereo'] else 'monocular'
        elif key in rejected:
            state = 'stereo_rejected'
        else:
            state = 'no_pose' if key in seen[0] or key in seen[1] else 'no_tag'
        checks.append(dict(idx=key, declared=key in edited, eyes=[key in eye for eye in seen],
                           status=state, poseEye=observation and observation.get('eye')))

    if position and idx not in after_poses and after_poses:
        idx = min(after_poses, key=lambda key: (not measured[key]['stereo'], key))
    width = min(raw.shape[1], 720 if graph or position else 960)
    height = round(raw.shape[0] * width / raw.shape[1])
    selected = next((item for item in checks if item['idx'] == idx), {})
    result = dict(size=[width, height],
                  status=selected.get('status', 'no_tag'), eye=selected.get('poseEye'), markerId=idx, side=side,
                  deviceNs=str(left['device_ns']), cameraGeneration=frame.get('generation'),
                  paired=right is not None, stereoReady=stereo_ready, lensReady=bool(lens),
                  cameraCalibration=camera_calibration,
                  markers=checks, pairs=pairs, origin=frame.get('origin'), anchor=frame.get('anchor'),
                  thresholds=dict(mm=marker_layout.AGREEMENT_TRANSLATION_M * 1000, deg=marker_layout.AGREEMENT_ROTATION_DEG),
                  detections=[dict(idx=tag['id'], corners=(np.asarray(tag['corners_px']) *
                                   [width / raw.shape[1], height / raw.shape[0]]).round(2).tolist()) for tag in tags[0]])
    if alignment is not None:
        result['alignment'] = alignment
    if watch is not None:
        result['cursor'] = cursor
    if graph:
        result['graphMarkers'] = {key: observation['cameraFromMarker'] for key, observation in measured.items()
                                  if observation['stereo']}
    if include_image:
        image = cv2.resize(raw, (width, height), interpolation=cv2.INTER_AREA)
        ok, buffer = cv2.imencode('.jpg', cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                                 [cv2.IMWRITE_JPEG_QUALITY, 78 if graph or position else 85])
        if not ok:
            raise ValueError('相机画面编码失败')
        result['image'] = base64.b64encode(buffer.tobytes()).decode('ascii')
    if not include_image or idx not in before_poses and idx not in after_poses:
        return result
    camera = FisheyeCamera.from_intrinsics('cam0', lens, scale=width / lens['width'])
    try:
        skeleton, _ = pair_skeleton(frame['skeletons'], left['host_ns'],
                                    dict(hand_side=side, glove_time_offset_ms=0, max_pair_delta_ms=50.))
    except ValueError:
        skeleton = None
    bones = np.asarray(skeleton['positions_local'], float) if skeleton else None
    axis_points = np.vstack(([0., 0., 0.], np.eye(3) * .04))

    def place(points, t):
        return points @ t[:3, :3].T + t[:3, 3]

    def project(points):
        visible = points[:, 2] > 0
        pixels = [None] * len(points)
        if visible.any():
            for i, p in zip(np.flatnonzero(visible), project_points(points[visible], camera)):
                if np.isfinite(p).all():
                    pixels[i] = np.round(p, 2).tolist()
        return pixels

    def overlay(t):
        if t is None:
            return None
        out = dict(axes=project(place(axis_points, t)))
        if bones is not None:
            out['points'] = project(place(bones, t))
        if frame['world'] is not None:
            world = np.asarray(frame['world']) @ t
            out['world'] = dict(wrist=_frame(world), points=place(bones, world).tolist() if bones is not None else None)
        return out

    result.update(saved=overlay(before_poses.get(idx)), edited=overlay(after_poses.get(idx)))
    return result


def save_editor(app, data, rows, signature, side, parent, *, activate=False):
    if data.get('sha256') != signature:
        raise ValueError('档案已改动，请重新读取')
    if activate and not wrist_profiles.can_activate(parent):
        raise ValueError('请选择可用于工作站的档案')
    edits = [] if activate else data.get('edits')
    revised = edited_rows(rows, edits)
    if not activate and not edits:
        raise ValueError('请先新增或修改至少一个标签')
    ids = [edit['idx'] for edit in edits]
    markers = []
    originals = {row['idx']: row for row in (parent or {}).get('markers', [])}
    for idx, row in revised.items():
        if idx in originals and idx not in ids:
            markers.append(deepcopy(originals[idx]))
            continue
        t = _matrix(marker_layout.marker_in_wrist(row))
        markers.append(dict(idx=idx, side=side, sizeMm=row['side_m'] * 1000,
                            wrist_from_marker=dict(rotation=t[:3, :3].tolist(), translationM=t[:3, 3].tolist())))
    with app.devices.lock:
        if app.devices.session:
            raise ValueError('请先停止录制，再保存腕部标定')
        current = wrist_profiles.current(app.root)
        active = current and current['activeProfileId']
        if data.get('active_id') != active:
            raise ValueError('在用档案已变更，请重新打开腕部标定')
        if activate and parent['profileId'] == active:
            return dict(active=active, sha256=current['sha256'])
        body = dict(schema=wrist_profiles.SCHEMA, profileId=f'wrist-{side}-{time.time_ns()}',
                    status='validated' if activate and parent['status'] == 'validated' else 'operator_adjusted',
                    version=max((parent or {}).get('version', 0),
                                                           (current or {}).get('version', 0)) + 1,
                    label=(parent or {}).get('label') or ('工作站腕部标定 · ' + ('左手' if side == 'left' else '右手')),
                    source='station_profile_selection' if activate else 'live_operator_wrist_offset',
                    effectiveFrom=datetime.now(timezone.utc).isoformat(),
                    parentSha256=signature if parent else None, markers=markers,
                    provenance=dict(editedMarkerIds=[idx for idx in ids if idx in rows],
                                    addedMarkerIds=[idx for idx in ids if idx not in rows],
                                    baseProfileId=(parent or {}).get('profileId')))
        if parent:
            for member in ('cameraExtrinsics', 'notes'):
                if member in parent:
                    body[member] = deepcopy(parent[member])
        if activate:
            body['provenance'] = {**(parent.get('provenance') or {}), **body['provenance']}
        saved = wrist_profiles.import_profile(body, app.root)
    app.recording_world().wrist_profile_changed()
    return dict(active=saved['profileId'], sha256=saved['sha256'])


def measured_sample(app, side, layout, signature, ids):
    devices = app.devices
    with devices.lock:
        if devices.state['mode'] != 'live' or devices.session:
            raise ValueError('请在录制开始前用实时双目采样')
        generation = devices.serial_generation['camera']
        history = [list(h) for h in devices.world_camera_history]
        intrinsics, transforms, identity = deepcopy((devices.calibration, devices.transforms, devices.identity))
    a, b = ego_head_world.select_pair(history, generation, time.monotonic_ns())
    head_stereo = live_head_stereo(identity)
    profile, calibration = normalized_cameras(intrinsics, transforms, identity, head_stereo)
    left, right = (cv2.cvtColor(row['rgb'], cv2.COLOR_RGB2GRAY) for row in (a, b))
    selected = dict(layout, markers=[row for row in layout['markers'] if row['idx'] in ids])
    observations_by_eye = [fiducial_registration.detect_marker(gray, refine=True) for gray in (left, right)]
    for eye in observations_by_eye:
        counts = Counter(tag['id'] for tag in eye)
        if any(counts[idx] > 1 for idx in ids):
            raise ValueError('同一画面出现重复标签编号，请移开重复标签后重采')
    result = world_frame.locate_wrists(left, calibration, {side: selected}, right,
                                      observations=observations_by_eye).get(side, {})
    observations = {row['idx']: row['cameraFromMarker'] for row in result.get('markers', []) if row['stereo']}
    missing = set(ids) - observations.keys()
    if missing:
        raise ValueError('左右眼都要看清参考和待修正标签，当前未通过双目检查：' +
                         '、'.join('ID ' + str(idx) for idx in sorted(missing)))
    with devices.lock:
        if devices.session or generation != devices.serial_generation['camera']:
            raise ValueError('录制或设备状态已变化，请重新采样')
    camera_id = head_stereo['sha256'] if head_stereo is not None else profile['calibration_id']
    return dict(deviceNs=str(a['device_ns']), camera=camera_id, generation=generation,
                layout=signature, ids=ids, reference=observations[ids[0]], target=observations[ids[1]])


def as_pose(matrix):
    return dict(matrix=matrix[:3, :3], translation_m=matrix[:3, 3])


def difference(a, b):
    return dict(mm=float(np.linalg.norm(a[:3, 3] - b[:3, 3]) * 1000),
                deg=float(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude() * 180 / np.pi))


def check_samples(samples, signature, ids):
    if not isinstance(samples, list) or not 1 <= len(samples) <= 4 or not all(isinstance(s, dict) for s in samples):
        raise ValueError('腕部采样格式无效')
    keys = {(sample['camera'], sample['generation'], sample['layout'], tuple(sample['ids'])) for sample in samples}
    if len(keys) != 1 or next(iter(keys))[2:] != (signature, tuple(ids)):
        raise ValueError('相机、标签表或编号已变化，请重新采样')
    exposures = [int(sample['deviceNs']) for sample in samples]
    if any(b <= a for a, b in zip(exposures, exposures[1:])):
        raise ValueError('请移动手腕后再采样，每组画面须来自不同曝光')
    refs = [_matrix(sample['reference']) for sample in samples]
    for i, ref in enumerate(refs):
        distances = [difference(ref, pose) for pose in refs[:i]]
        if any(d['mm'] < 20 and d['deg'] < 10 for d in distances):
            raise ValueError('此姿态太接近之前的画面，请改变距离或倾角后重采这一组')
    return refs


def fit_samples(samples, reference, target, signature, ids):
    if not isinstance(samples, list) or len(samples) != 4:
        raise ValueError('需要三组拟合画面和一组独立核对画面')
    refs = check_samples(samples, signature, ids)
    targets = [_matrix(sample['target']) for sample in samples]
    mount = _matrix(marker_layout.marker_in_wrist(reference))
    wrists = [ref @ np.linalg.inv(mount) for ref in refs]
    fit = fiducial_registration.install_transform_from_samples(
        [as_pose(p) for p in targets[:3]], [as_pose(p) for p in wrists[:3]])
    suggestion = np.linalg.inv(_matrix(fit))
    baseline = _matrix(marker_layout.marker_in_wrist(target))
    before = difference(wrists[-1], targets[-1] @ np.linalg.inv(baseline))
    after = difference(wrists[-1], targets[-1] @ np.linalg.inv(suggestion))
    changes = difference(suggestion, baseline)
    max_mm = 1000 * marker_layout.AGREEMENT_TRANSLATION_M
    max_deg = marker_layout.AGREEMENT_ROTATION_DEG
    consistent = after['mm'] <= max_mm and after['deg'] <= max_deg
    # Avoid proposing a move when the existing declaration agrees better on the holdout.
    improves = (after['mm'] / max_mm)**2 + (after['deg'] / max_deg)**2 < (before['mm'] / max_mm)**2 + (before['deg'] / max_deg)**2
    return suggestion, dict(before=before, after=after, change=changes, usable=consistent and improves,
                            trainingPoseCount=3, heldOutPoseCount=1)


def exposure_cursor(after):
    if after is not None and (not isinstance(after, dict) or type(after.get('generation')) is not int
                              or not isinstance(after.get('deviceNs'), str)
                              or not after['deviceNs'].isdigit() or len(after['deviceNs']) > 20):
        raise ValueError('曝光记录格式无效，请重新开始校正')
    return after


@lru_cache(maxsize=2)
def standard_block(side='left'):
    path = Path(__file__).resolve().parents[2] / 'configs' / 'world-space-left.example.json'
    block = json.loads(path.read_text(encoding='utf-8'))
    if block['marker_frame'] != 'block_local' or block['marker_dictionary'] != 'APRILTAG_36h11':
        raise ValueError('标准标定块的标签字典或坐标系不符')
    faces = {row['idx']: (row['side_m'], _matrix(marker_layout.marker_in_wrist(row)))
             for row in block['markers']}
    if side == 'left':
        return faces
    if side != 'right':
        raise ValueError('请选择左手或右手')
    # Same folded shell. Match the two print nets by position (centre, top,
    # right, bottom, left), including each face's printed orientation.
    return {right: faces[left] for right, left in ((7, 1), (8, 4), (9, 3), (10, 2), (11, 5))}


def manual_block_base(root, side):
    known = {key: entry for key, entry in wrist_profiles.profiles(root).items()
             if entry['profile']['markers'][0].get('side', 'left') == side}
    profile = wrist_profiles.station_profile_at(known, datetime.now(timezone.utc))
    mount = np.eye(4)
    if profile:
        rows = wrist_profiles.layouts(profile)[side]['markers']
        faces = standard_block(side)
        # Earlier right-hand manual profiles stored the left print IDs. Recover
        # their block offset for editing only; live detection uses the right net.
        if side == 'right' and not any(r['idx'] in faces for r in rows):
            faces = standard_block('left')
        for idx, (size, block_from_tag) in faces.items():
            row = next((r for r in rows if r['idx'] == idx and np.isclose(r['side_m'], size)), None)
            if row is not None:
                mount = _matrix(marker_layout.marker_in_wrist(row)) @ np.linalg.inv(block_from_tag)
                break
    return profile, mount


def manual_block_edits(side, offset, angles, flip):
    mount = apply_values(dict(offsetMm=offset, rotationDeg=angles))
    if flip not in ('none', 'x', 'y', 'z'):
        raise ValueError('请选择有效的翻转方向')
    if flip != 'none':
        # Rotate around a wrist-local axis through the block origin. Its offset stays fixed.
        half_turn = Rotation.from_euler(flip, 180, degrees=True).as_matrix()
        mount[:3, :3] = half_turn @ mount[:3, :3]
    return [values_from_mount(idx, size, mount @ block_from_tag)
            for idx, (size, block_from_tag) in standard_block(side).items()]


def manual_block(app, data):
    side = data.get('hand_side')
    if side not in ('left', 'right'):
        raise ValueError('请选择左手或右手')
    action = data['action']
    if action == 'manual_block_frame':
        edits = manual_block_edits(side, data.get('offsetMm'), data.get('baseRotationDeg'), data.get('flip'))
        rows = edited_rows({}, edits)
        frame = editor_preview(app, side, {}, rows, next(iter(rows)), position=True,
                              full_scan=data.get('full_scan') is True,
                              watch=dict(after=exposure_cursor(data.get('after'))))
        if not frame.get('edited'):
            seen = {m['idx'] for m in frame.get('markers', []) if any(m['eyes'])}
            if seen and not seen.intersection(rows):
                if (12 if side == 'right' else 6) in seen:
                    frame['hint'] = '已看到腕贴，请让相机也看清手背标定块的顶面或侧面。'
                elif seen.intersection(standard_block('left' if side == 'right' else 'right')):
                    frame['hint'] = '画面里是另一只手的标定块，请核对所选手套。'
        return frame
    current = wrist_profiles.current(app.root) if action == 'manual_block_save' else None
    profile, mount = manual_block_base(app.root, side)
    sha = profile and profile['sha256']
    pose = values_from_mount(0, 0, mount)
    if action == 'manual_block_setup':
        return dict(hand_side=side, sha256=sha, offsetMm=pose['offsetMm'], baseRotationDeg=pose['rotationDeg'])
    if 'sha256' not in data or sha != data['sha256']:
        raise ValueError('这只手的档案已更新，请重新载入后再调整')
    edits = manual_block_edits(side, data.get('offsetMm'), pose['rotationDeg'], data.get('flip'))
    return save_editor(app, dict(edits=edits, sha256=sha, active_id=current and current['activeProfileId']),
                       {}, sha, side, profile and profile['profile'])


def handle(app, data):
    action = data.get('action')
    if action == 'setup':
        return setup(app.root)
    if action in ('auto_mount_start', 'auto_mount_step'):
        raise ValueError('视觉关键点自动标定已关闭，请刷新页面并使用手动标定')
    if action in ('manual_block_setup', 'manual_block_frame', 'manual_block_save'):
        return manual_block(app, data)
    profile_id = data.get('profile_id') or ''
    if not isinstance(profile_id, str):
        raise ValueError('请选择有效的腕部档案')
    side, layout, signature, parent = select_layout(app.root, profile_id)
    rows = {row['idx']: row for row in layout['markers']}
    if action == 'markers':
        return dict(side=side, sha256=signature, markers=[editor_values(row) for row in rows.values()])
    if action == 'reanchor':
        draft = edited_rows(rows, data.get('edits', []))
        return dict(edits=reanchor_mounts(draft, data.get('value')))
    if action == 'position_frame':
        idx = data.get('idx')
        draft = edited_rows(rows, data.get('edits', []))
        if type(idx) is not int or idx not in draft:
            raise ValueError('请选择要调整的标签')
        return editor_preview(app, side, rows, draft, idx, position=True,
            full_scan=data.get('full_scan') is True, watch=dict(after=exposure_cursor(data.get('after'))))
    if action in ('graph_frame', 'fit_graph'):
        idx = data.get('idx')
        draft = edited_rows(rows, data.get('edits', []))
        if type(idx) is not int or idx not in draft or len(draft) < 2:
            raise ValueError('请选择一个参考标签，档案至少需要两个标签')
        if action == 'graph_frame':
            return editor_preview(app, side, rows, draft, idx, full_scan=True,
                                  watch=dict(after=exposure_cursor(data.get('after'))), graph=True,
                                  include_image=data.get('image', True) is not False)
        with app.devices.lock:
            camera_identity = dict(app.devices.identity or {})
        head_stereo = live_head_stereo(camera_identity)
        head_stereo_sha = head_stereo['sha256'] if head_stereo is not None else None
        mounts, report = wrist_graph.fit(draft, idx, data.get('relations'), head_stereo_sha=head_stereo_sha)
        report['suggestions'] = [values_from_mount(tag, draft[tag]['side_m'], matrix)
                                 for tag, matrix in mounts.items() if tag != idx]
        return report
    if action in ('preview', 'review', 'align_frame'):
        idx = data.get('idx')
        if action == 'preview':
            if type(idx) is not int or idx not in rows:
                raise ValueError('请选择腕部标签')
            values = data.get('values')
            if not isinstance(values, dict):
                raise ValueError('请填写腕部安装参数')
            changes = [dict(values, idx=idx)]
        else:
            changes = data.get('edits', [])
        draft = edited_rows(rows, changes)
        if action == 'align_frame':
            if type(idx) is not int or idx not in draft:
                raise ValueError('请先选择要作为参考的标签')
            watch = data.get('watch')
            if watch is not None:
                if not isinstance(watch, dict):
                    raise ValueError('校正进度格式无效，请重新开始校正')
                pending, after = watch.get('pending'), watch.get('after')
                if (not isinstance(pending, list) or not pending or
                        any(type(key) is not int or key == idx or key not in draft for key in pending)):
                    raise ValueError('目标标签已变更，请重新开始校正')
                watch = dict(pending=set(pending), after=exposure_cursor(after))
            return editor_preview(app, side, rows, draft, idx, full_scan=True, align_reference=idx, watch=watch)
        return editor_preview(app, side, rows, draft, idx, full_scan=data.get('full_scan') is True)
    if action in ('save', 'activate'):
        return save_editor(app, data, rows, signature, side, parent, activate=action == 'activate')
    parent_signature = signature
    edits = data.get('edits', [])
    rows = edited_rows(rows, edits)
    if edits:
        layout = dict(layout, markers=list(rows.values()))
        signature = wrist_profiles.canonical_sha256(dict(base=signature, edits=edits))
    ids = [data.get('reference_id'), data.get('target_id')]
    if any(type(i) is not int or i not in rows for i in ids) or ids[0] == ids[1]:
        raise ValueError('请分别选择已核对的参考标签和待修正标签')
    if action == 'sample':
        previous = data.get('samples', [])
        if not isinstance(previous, list) or len(previous) > 3:
            raise ValueError('四组采样已满，请重新采样')
        sample = measured_sample(app, side, layout, signature, ids)
        check_samples([*previous, sample], signature, ids)
        return sample
    if action != 'fit':
        raise ValueError('未知腕部辅助标定操作')
    suggestion, result = fit_samples(data.get('samples'), rows[ids[0]], rows[ids[1]], signature, ids)
    if result['usable']:
        result['suggestion'] = values_from_mount(ids[1], rows[ids[1]]['side_m'], suggestion)
        markers = []
        for row in layout['markers']:
            transform = suggestion if row['idx'] == ids[1] else _matrix(marker_layout.marker_in_wrist(row))
            markers.append(dict(idx=row['idx'], side=side, sizeMm=row['side_m'] * 1000,
                                wrist_from_marker=dict(rotation=transform[:3, :3].tolist(),
                                                       translationM=transform[:3, 3].tolist())))
        result['profile'] = dict(schema=wrist_profiles.SCHEMA, profileId=f'wrist-assist-{side}-{time.time_ns()}',
                                 status='draft', version=(parent or {}).get('version', 0) + 1,
                                 label=f'腕部校正 ID {ids[1]}（参考 ID {ids[0]}）',
                                 source='stereo_wrist_tag_assist', parentSha256=parent_signature if parent else None,
                                 markers=markers, provenance=dict(referenceId=ids[0], targetId=ids[1],
                                     cameraId=data['samples'][0]['camera'], layoutSignature=signature, validation={
                                         key: value for key, value in result.items() if key != 'suggestion'}),
                                 notes='相对参考标签的一致性核对。参考标签须独立测量安装位置。')
    return result
