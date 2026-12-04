"""Offline table-surface diagnostics and separately identified temporal estimates."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.linalg import solve
from scipy.spatial import ConvexHull, geometric_slerp

from retarget_timeline_compute import OUT, ROOT, SESSION, read, save, sha, stereo_geometry
from retarget_temporal_compute import CAMERA, camera_pose
from ego_capture import hand_openxr_tracking as tracking

REVIEW = OUT / 'support-continuity-review'
# Image-reviewed visible tabletop only, excluding the clock, cups, phone and laptop.
TABLE_POLYGONS = [
    [[245, 386], [330, 388], [329, 420], [257, 440]],
    [[468, 383], [499, 387], [500, 415], [468, 414]],
    [[466, 417], [515, 417], [514, 460], [466, 467]],
    [[300, 470], [455, 470], [490, 493], [367, 493]],
]


def unit(value):
    value = np.asarray(value, float)
    return value / np.linalg.norm(value)


def plane_fit(points):
    centre = points.mean(axis=0)
    _, singular, vt = np.linalg.svd(points - centre, full_matrices=False)
    normal = vt[-1]
    if normal @ centre > 0:
        normal = -normal
    return normal, float(-normal @ centre), singular


def dense_table(prepared, cameras, stereo):
    """Reuse OpenCV fisheye rectification/SGBM with bidirectional disparity checks."""
    row = prepared['analysis_frames'][0]
    images = [cv2.imread(str(SESSION / 'derived' / row[k])) for k in ('image', 'image1')]
    size = (960, 540)
    k0, k1 = [np.array(c.K).reshape(3, 3) for c in (stereo.camera0, stereo.camera1)]
    d0, d1 = [np.array(c.D) for c in (stereo.camera0, stereo.camera1)]
    # OpenCV takes cam1 <- cam0, opposite to the recorded child-in-parent transform.
    r = stereo.rotation.T
    t = -r @ stereo.translation
    r0, r1, _, _, _, _, _ = cv2.stereoRectify(
        k0, None, k1, None, size, r, t, flags=cv2.CALIB_ZERO_DISPARITY)
    # Choose a finite common pinhole crop; the very wide device model makes automatic
    # fisheye balance selection degenerate. Original pixels still use the fisheye maps.
    rect_k = np.array([[420., 0, 480.], [0, 420., 270.], [0, 0, 1.]])
    tx = (r1 @ t)[0]
    q = np.array([[1., 0, 0, -480.], [0, 1., 0, -270.],
                  [0, 0, 0, 420.], [0, 0, -1 / tx, 0]])
    maps = [cv2.fisheye.initUndistortRectifyMap(k, d, rr, pp[:, :3], size, cv2.CV_32FC1)
            for k, d, rr, pp in [(k0, d0, r0, rect_k), (k1, d1, r1, rect_k)]]
    rect = [cv2.remap(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), *m, cv2.INTER_LINEAR)
            for im, m in zip(images, maps)]
    common = dict(numDisparities=128, blockSize=7, P1=8 * 49, P2=32 * 49,
                  uniquenessRatio=12, speckleWindowSize=80, speckleRange=2,
                  disp12MaxDiff=1, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    left_min, right_min = (-128, 0) if tx > 0 else (0, -128)
    disp = cv2.StereoSGBM_create(minDisparity=left_min, **common).compute(*rect).astype(float) / 16
    reverse = cv2.StereoSGBM_create(minDisparity=right_min, **common).compute(*rect[::-1]).astype(float) / 16
    yy, xx = np.indices(disp.shape)
    xr = np.rint(xx - disp).astype(int)
    valid = (np.abs(disp) > 1) & (disp > left_min) & (xr >= 0) & (xr < 960)
    valid &= np.abs(disp + reverse[yy, np.clip(xr, 0, 959)]) < 1
    mask = np.zeros((540, 960), np.uint8)
    cv2.fillPoly(mask, [np.array(poly, np.int32) for poly in TABLE_POLYGONS], 255)
    mask = cv2.remap(mask, *maps[0], cv2.INTER_NEAREST)
    texture = cv2.Laplacian(rect[0], cv2.CV_32F)
    texture = cv2.boxFilter(texture * texture, -1, (7, 7))
    valid &= (mask > 0) & (texture > 12) & (xx % 5 == 0) & (yy % 5 == 0)
    rect_xyz = cv2.reprojectImageTo3D(disp.astype(np.float32), q)
    cam_xyz = rect_xyz[valid] @ r0
    pixels = np.column_stack([maps[0][0][valid], maps[0][1][valid]])
    sane = np.isfinite(cam_xyz).all(axis=1) & (cam_xyz[:, 2] > .2) & (cam_xyz[:, 2] < 1.5)
    cam_xyz, pixels = cam_xyz[sane], pixels[sane]
    np.savez(REVIEW / 'dense-table-points.npz', points_cam0_m=cam_xyz, pixels=pixels)
    diagnostic = dict(source='initial stereo pair; hand-reviewed tabletop ROI; OpenCV SGBM',
                      source_t_s=row['t_s'], source_frame=row, polygons_cam0_px=TABLE_POLYGONS,
                      candidate_points=len(cam_xyz), independently_validated=False,
                      status='INSUFFICIENT_POINTS', available=False)
    canvas = images[0].copy()
    for poly in TABLE_POLYGONS:
        cv2.polylines(canvas, [np.array(poly, np.int32)], True, (255, 180, 0), 1)
    if len(cam_xyz) >= 18:
        # Spatial-block holdout avoids treating adjacent disparity pixels as independent tests.
        cells = (np.floor(pixels[:, 0] / 20) + 3 * np.floor(pixels[:, 1] / 20)).astype(int)
        held = cells % 4 == 0
        train = cam_xyz[~held]
        rng = np.random.default_rng(17)
        best = np.zeros(len(train), bool)
        for _ in range(1200):
            sample = train[rng.choice(len(train), 3, replace=False)]
            cross = np.cross(sample[1] - sample[0], sample[2] - sample[0])
            if np.linalg.norm(cross) < 1e-6:
                continue
            normal = unit(cross)
            residual = np.abs((train - sample[0]) @ normal)
            selected = residual < .0075
            if selected.sum() > best.sum():
                best = selected
        if best.sum() >= 12 and held.sum() >= 4:
            normal, offset, singular = plane_fit(train[best])
            residual = np.abs(cam_xyz @ normal + offset)
            # Held-out error includes ALL held-out ROI points, not only fitted inliers.
            hold_rms = float(np.sqrt(np.mean(residual[held] ** 2)))
            inliers = residual < .010
            rc, tc = camera_pose(cameras[0])
            nref = rc.T @ normal
            dref = offset + normal @ tc
            anchor = -dref * nref
            u = unit(np.cross(nref, [1, 0, 0]))
            v = np.cross(nref, u)
            ref = (cam_xyz[inliers] - tc) @ rc
            uv = np.column_stack([(ref - anchor) @ u, (ref - anchor) @ v])
            hull = ConvexHull(uv)
            vertices = anchor + uv[hull.vertices, :1] * u + uv[hull.vertices, 1:] * v
            extent = np.ptp(uv, axis=0)
            accepted = hold_rms < .015 and min(extent) > .06 and best.sum() / len(train) > .65
            diagnostic.update(status='STEREO_TABLE_PLANE_CANDIDATE' if accepted else 'PLANE_SCREEN_FAILED',
                              available=bool(accepted), normal_reference=nref.tolist(), offset_reference_m=float(dref),
                              anchor_reference_m=anchor.tolist(), axis_u_reference=u.tolist(), axis_v_reference=v.tolist(),
                              vertices_reference_m=vertices.tolist(), extent_m=extent.tolist(),
                              inlier_points=int(inliers.sum()), training_points=len(train), heldout_points=int(held.sum()),
                              training_inlier_rms_m=float(np.sqrt(np.mean(residual[~held][best] ** 2))),
                              heldout_all_roi_rms_m=hold_rms, source_uses_future_frames=False,
                              support_contact_verified=False, automatic_cup_constraint_applied=False,
                              calibration_source='device-reported stereo, not independently verified')
            for pix, distance in zip(pixels, residual):
                cv2.circle(canvas, tuple(np.int32(pix)), 2, (0, 230, 0) if distance < .010 else (0, 60, 255), -1)
            if accepted:
                projected = tracking.project_points(vertices @ rc.T + tc, stereo.camera0)
                cv2.polylines(canvas, [np.int32(projected)], True, (255, 230, 0), 2)
    cv2.imwrite(str(REVIEW / 'table-support-evidence.png'), canvas)
    save(REVIEW / 'table-plane.json', diagnostic)
    return diagnostic


def observations_from_original(frames, cameras):
    """Restore independent image fits saved before future-window refinement."""
    result = []
    for frame, camera in zip(frames, cameras):
        cup = frame.get('cup_fit_before_static_window', frame.get('cup_fit'))
        if not cup or not cup.get('fit_screen_pass') or not camera['camera'].get('valid'):
            result.append(None)
            continue
        if cup.get('uses_offline_window'):
            raise ValueError('Future-window observations cannot enter causal replay')
        rc, tc = camera_pose(camera)
        result.append(dict(centre_reference_m=(rc.T @ (np.array(cup['centre_cam0_m']) - tc)).tolist(),
                           axis_reference=unit(rc.T @ cup['axis_cam0']).tolist(),
                           edge_rms_px=cup['visible_edge_rms_px'], source='independent per-frame stereo model fit',
                           uses_future_frames=False, independently_validated=False))
    return result


def forward_filter(times, observations):
    """OpenCV Kalman replay; damped velocity and acceleration uncertainty, no future data."""
    kf = cv2.KalmanFilter(6, 3, 0, cv2.CV_64F)
    kf.measurementMatrix = np.c_[np.eye(3), np.zeros((3, 3))]
    initialized = False
    output = []
    axis = None
    last_visual = None
    for i, (timestamp, observation) in enumerate(zip(times, observations)):
        dt = timestamp - times[i - 1] if i else 0.
        transition = np.eye(6)
        decay = np.exp(-dt / .5)
        transition[:3, 3:] = np.eye(3) * .5 * (1 - decay)
        transition[3:, 3:] *= decay
        noise = .3 ** 2 * np.block([[np.eye(3) * dt ** 4 / 4, np.eye(3) * dt ** 3 / 2],
                                   [np.eye(3) * dt ** 3 / 2, np.eye(3) * dt ** 2]])
        noise += np.eye(6) * 1e-10
        kf.transitionMatrix = transition
        kf.processNoiseCov = noise
        if initialized:
            kf.predict()
        accepted = False
        innovation = None
        if observation:
            z = np.array(observation['centre_reference_m']).reshape(3, 1)
            # Device/calibration and model-fit errors dominate tiny image residuals.
            sigma = .012 + .003 * observation['edge_rms_px']
            kf.measurementNoiseCov = np.eye(3) * sigma ** 2
            if not initialized:
                kf.statePost = np.r_[z.ravel(), [0., 0., 0.]].reshape(6, 1)
                kf.errorCovPost = np.diag([sigma ** 2] * 3 + [.1 ** 2] * 3)
                kf.statePre = kf.statePost.copy()
                kf.errorCovPre = kf.errorCovPost.copy()
                initialized = accepted = True
            else:
                delta = z - kf.measurementMatrix @ kf.statePre
                covariance = kf.measurementMatrix @ kf.errorCovPre @ kf.measurementMatrix.T + kf.measurementNoiseCov
                innovation = float((delta.T @ solve(covariance, delta, assume_a='pos')).item())
                accepted = innovation <= 25
                if accepted:
                    kf.correct(z)
            if accepted:
                axis = np.array(observation['axis_reference'])
                last_visual = timestamp
        output.append(dict(available=initialized, t_s=float(timestamp), visual_observation_used=accepted,
                           observation_present=observation is not None, innovation_squared=innovation,
                           visual_age_s=None if last_visual is None else float(timestamp - last_visual),
                           axis_reference=None if axis is None else axis.tolist(),
                           x=kf.statePost.ravel().copy() if initialized else None,
                           covariance=kf.errorCovPost.copy() if initialized else None,
                           predicted_x=kf.statePre.ravel().copy() if initialized else None,
                           predicted_covariance=kf.errorCovPre.copy() if initialized else None,
                           transition=transition))
    return output


def backward_smooth(forward):
    """Fixed-interval Rauch--Tung--Striebel recursion, distinct from forward filtering."""
    result = copy.deepcopy(forward)
    for i in range(len(result) - 2, -1, -1):
        current, later = result[i], result[i + 1]
        if not current['available'] or not later['available']:
            continue
        source = forward[i + 1]
        cross = current['covariance'] @ source['transition'].T
        gain = solve(source['predicted_covariance'], cross.T, assume_a='pos').T
        current['x'] += gain @ (later['x'] - source['predicted_x'])
        current['covariance'] += gain @ (later['covariance'] - source['predicted_covariance']) @ gain.T
        current['covariance'] = (current['covariance'] + current['covariance'].T) / 2
    observed = [i for i, row in enumerate(forward) if row['visual_observation_used']]
    for left, right in zip(observed[:-1], observed[1:]):
        a, b = [np.array(forward[j]['axis_reference']) for j in (left, right)]
        if a @ b < -.95:
            continue  # The axis branch is ambiguous; do not invent an interpolation.
        for i in range(left + 1, right):
            fraction = (forward[i]['t_s'] - forward[left]['t_s']) / (forward[right]['t_s'] - forward[left]['t_s'])
            result[i]['axis_reference'] = geometric_slerp(a, b, np.array([fraction]))[0].tolist()
    return result


def publish_states(rows, cameras, branch, plane):
    observed = [row['t_s'] for row in rows if row['visual_observation_used']]
    result = []
    for row, camera in zip(rows, cameras):
        state = {k: row[k] for k in ['available', 't_s', 'visual_observation_used', 'visual_age_s',
                                     'observation_present', 'innovation_squared', 'axis_reference']}
        state.update(branch=branch, uses_future_frames=branch == 'offline',
                     yaw_observable=False, eligible_for_training=False, usable_for_mapping=False,
                     global_pose_validated=False, physical_execution=False,
                     mode='visual_observation' if row['visual_observation_used'] else 'uncertain_motion_prediction',
                     carrier_used=False, uncertainty_is_heuristic_not_calibrated_confidence=True,
                     covariance_is_model_conditional_not_calibrated=True)
        if row['available']:
            centre = row['x'][:3]
            rc, tc = camera_pose(camera)
            distance = min(abs(row['t_s'] - value) for value in observed) if branch == 'offline' else row['visual_age_s']
            covariance = row['covariance'][:3, :3]
            # An explicit additional gap floor prevents false certainty across long occlusions.
            radius = max(3 * np.sqrt(max(0, np.linalg.eigvalsh(covariance).max())), .015 + .04 * distance)
            state.update(centre_reference_m=centre.tolist(), centre_cam0_m=(rc @ centre + tc).tolist(),
                         axis_cam0=unit(rc @ row['axis_reference']).tolist(), velocity_reference_m_s=row['x'][3:].tolist(),
                         uncertainty_radius_m=float(radius), position_covariance_m2=covariance.tolist(),
                         distance_to_used_anchor_s=float(distance), orientation_gap_uncertain=distance > 1.,
                         reason='Damped-motion estimate, not a new visual measurement; no verified tactile attachment')
            if plane.get('available'):
                n = np.array(plane['normal_reference'])
                axis = np.array(row['axis_reference'])
                height = float(centre @ n + plane['offset_reference_m'])
                projection = float(axis @ n)
                # Lowest point of the COMPLETE frustum, rather than just the cup-bottom centre.
                radial = np.sqrt(max(0., 1 - projection ** 2))
                lower = min(-.049 * projection - .0275 * radial, .049 * projection - .04 * radial)
                state['lowest_surface_clearance_m'] = height + lower
                state['clearance_is_contact_measurement'] = False
        result.append(state)
    return result


def validate(times, observations, forward):
    # Prefix replays exercise the actual OpenCV filter, not a second copied implementation.
    tested = [1, 9, 26, 55, 84, len(times)]
    max_error = 0.
    for size in tested:
        prefix = forward_filter(times[:size], observations[:size])
        for expected, actual in zip(forward, prefix):
            if expected['available']:
                max_error = max(max_error, float(np.max(np.abs(expected['x'] - actual['x']))))
    if max_error > 1e-12:
        raise AssertionError('Causal prefix invariance failed')
    available = [i for i, observation in enumerate(observations) if observation]
    # Fixed observation-order blocks, declared before comparing results. No tuning on results.
    blocks = [available[start:start + 3] for start in [3, 9, 15, 21, 27] if start + 3 < len(available)]
    probes = []
    for block in blocks:
        masked = copy.deepcopy(observations)
        # Remove every observation throughout the full contiguous time interval.
        for i in range(min(block), max(block) + 1):
            masked[i] = None
        causal = forward_filter(times, masked)
        offline = backward_smooth(causal)
        previous = max((i for i in available if i < min(block)), default=None)
        for i in block:
            target = np.array(observations[i]['centre_reference_m'])
            if previous is None:
                continue
            probes.append(dict(index=i, t_s=times[i], masked_interval_s=[times[min(block)], times[max(block)]],
                               static_hold_error_m=float(np.linalg.norm(np.array(observations[previous]['centre_reference_m']) - target)),
                               causal_error_m=float(np.linalg.norm(causal[i]['x'][:3] - target)),
                               offline_error_m=float(np.linalg.norm(offline[i]['x'][:3] - target))))
    summary = {}
    for method in ['static_hold', 'causal', 'offline']:
        errors = np.array([row[method + '_error_m'] for row in probes])
        summary[method] = dict(median_mm=float(np.median(errors) * 1000), max_mm=float(errors.max() * 1000),
                               over_50mm=int(sum(errors > .05)))
    gaps = np.diff([times[i] for i in available])
    return dict(prefix_invariance_max_absolute_error=max_error, prefix_lengths=tested,
                masked_contiguous_blocks=blocks, heldout_probes=probes, summary=summary,
                max_direct_observation_gap_s=float(max(gaps)), independent_metric_ground_truth=False,
                interpretation='Same-clip consistency against imperfect per-frame fits; not physical accuracy or tactile utility',
                excluded_inputs=['future-window cup fits', 'offline marker rig', 'rejected global hand installation',
                                 'held-out object coordinates', 'failed table plane constraint'])


def main():
    REVIEW.mkdir(parents=True, exist_ok=True)
    prepared = read(OUT / 'prepared.json')
    cameras = read(CAMERA)['frames']
    frames = read(OUT / 'computed.json')['frames']
    plane = dense_table(prepared, cameras, stereo_geometry())
    observations = observations_from_original(frames, cameras)
    times = [frame['t_s'] for frame in frames]
    forward = forward_filter(times, observations)
    offline = backward_smooth(forward)
    validation = validate(times, observations, forward)
    save(REVIEW / 'validation.json', validation)
    data = dict(session=prepared['session'], computed_sha256=sha(OUT / 'computed.json'),
                camera_source_sha256=sha(CAMERA), source_class='real recordings; unvalidated geometric model fits',
                camera_algorithm='initial stereo map plus current-frame static-feature PnP; no future-frame bundle adjustment',
                causal_scope='Forward-only estimation on image-reviewed per-frame inputs, not autonomous live perception',
                source_has_manual_instance_and_visibility_annotations=True,
                observations=observations, support_plane=plane,
                cameras=[row['camera'] for row in cameras], validation=validation,
                causal=publish_states(forward, cameras, 'causal', plane),
                offline=publish_states(offline, cameras, 'offline', plane),
                algorithms=dict(filter='OpenCV cv2.KalmanFilter, damped velocity, acceleration sigma 0.3 m/s^2',
                                smoothing='RTS fixed-interval backward recursion; future observations allowed',
                                orientation='causal last-observed axis; offline SciPy geometric_slerp between accepted axes; no yaw',
                                source_links=['https://docs.opencv.org/4.x/dd/d6a/classcv_1_1KalmanFilter.html',
                                              'https://github.com/rlabbe/filterpy/blob/master/filterpy/kalman/kalman_filter.py']))
    save(REVIEW / 'object-tracking.json', data)
    print(json.dumps(dict(plane_status=plane['status'], observations=sum(o is not None for o in observations),
                          causal_updates=sum(row['visual_observation_used'] for row in forward), validation=validation['summary'],
                          prefix_error=validation['prefix_invariance_max_absolute_error'])))


if __name__ == '__main__':
    main()
