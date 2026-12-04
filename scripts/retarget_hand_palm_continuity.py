"""Fit a bounded shared hand correction with a camera-compensated palm prior.

This local review uses a user-confirmed no-standing interval. It does not turn
that interval annotation into a global upright rule or accepted calibration.
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import argparse
import hashlib
from pathlib import Path

import av
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from retarget_continuous_compute import project
from retarget_review_events import read, write
from retarget_rigid_session import OUT, ROOT, decode, geometry, load_data


def unit(value):
    return np.asarray(value)/np.linalg.norm(value)


def palm_normal(local):
    # MCP spread and wrist-to-middle-MCP define the SDK palm plane by name.
    return unit(np.cross(local[6]-local[21], local[11]-local[0]))


def align_normal(source, destination):
    source, destination = unit(source), unit(destination)
    axis = np.cross(source, destination)
    sine, cosine = np.linalg.norm(axis), float(source @ destination)
    if sine < 1e-9:
        if cosine < 0:
            raise ValueError('Opposite normal anchor requires explicit disambiguation')
        return np.eye(3)
    return Rotation.from_rotvec(axis/sine*np.arctan2(sine, cosine)).as_matrix()


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip(unit(a) @ unit(b), -1, 1))))


def distinct_pad_association(evidence):
    for points in np.array(evidence['observed_native_px']):
        distances = np.linalg.norm(points[:, None]-points[None, :], axis=2)
        np.fill_diagonal(distances, np.inf)
        if np.min(distances) < 12:
            return False
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    old = read(args.source/'before/tracks.json')
    image_review = read(args.source/'image-hand-review.json')
    rejected_associations = [r['index'] for r in image_review['frames'] if not distinct_pad_association(r)]
    valid_evidence = [r for r in image_review['frames'] if distinct_pad_association(r)]
    config = read(args.source/'visible-pad-observations.json')
    data = load_data(config['session'])
    if data['cache_revision'] != config['replay_revision'] or old['session'] != data['session']:
        raise ValueError('Hand source/session mismatch')
    if config.get('confirmed_physical_identity', {}).get('D') != 'thumb':
        raise ValueError('Confirmed thumb identity is required for this local review')
    camera_report = read(OUT/'static-support'/data['session']/'report.json')
    if camera_report['session'] != data['session']:
        raise ValueError('Camera-motion source/session mismatch')
    stereo, cameras = geometry(_data_root.data_workspace()/'outputs/capture-station/sessions'/data['session'])
    indices = list(config['indices'])
    seed = config['seed_index']
    rows = {}
    for index in indices:
        frame = data['computed']['frames'][index]
        sample = min(data['skeleton'], key=lambda s: abs(s['source_t_s']-frame['t_s']))
        local = np.array(sample['positions_local'])
        h = old['frames'][index]['hand']
        camera = camera_report['frames'][index]
        rows[index] = dict(index=index, t_s=frame['t_s'], local=local, sample=sample,
                           R=np.array(h['rotation_cam_from_wrist']), t=np.array(h['translation_cam_m']),
                           camera=np.array(camera['camera_pose']), camera_mode=camera['camera_mode'])
    anchor = rows[indices[0]]
    normal_reference = anchor['camera'][:3, :3].T @ anchor['R'] @ palm_normal(anchor['local'])
    for row in rows.values():
        target = row['camera'][:3, :3] @ normal_reference
        row['target_normal'] = target
        row['Rprior'] = align_normal(row['R'] @ palm_normal(row['local']), target) @ row['R']
    normal_local = palm_normal(rows[seed]['local'])
    basis_u = unit(np.cross(normal_local, [0., 0., 1.]))
    basis_v = unit(np.cross(normal_local, basis_u))
    limit = np.deg2rad(18)/np.sqrt(2)

    def correction(parameters):
        swing = Rotation.from_rotvec(basis_u*parameters[0]+basis_v*parameters[1]).as_matrix()
        twist = Rotation.from_rotvec(normal_local*parameters[2]).as_matrix()
        return swing @ twist

    def placement(row, parameters):
        return row['Rprior'] @ correction(parameters), row['t']+row['Rprior'] @ parameters[3:]

    def pixels(row, parameters, eye):
        rotation, translation = placement(row, parameters)
        points = row['local'] @ rotation.T+translation
        if eye:
            points = (points-np.array(stereo.translation)) @ stereo.rotation
        return project(points, cameras[eye])

    seed_evidence = next(r for r in valid_evidence if r['index'] == seed)
    observed = np.array(seed_evidence['observed_native_px'])/2
    tips = config['sdk_tip_indices']

    def residual(parameters):
        image = [(pixels(rows[seed], parameters, eye)[tips]-observed[eye]).ravel() for eye in (0, 1)]
        # Normal/twist bounds reject standing solutions before image-score ranking.
        prior = np.r_[parameters[:3]/np.deg2rad(15)*2, parameters[3:]/.08*.5]
        return np.r_[np.concatenate(image), prior]

    low = np.r_[[-limit, -limit, -np.deg2rad(25)], [-.10]*3]
    high = -low
    fits = []
    for twist in [0., -.2, .2]:
        initial = np.array([0., 0., twist, 0., 0., 0.])
        fit = least_squares(residual, initial, bounds=(low, high), loss='soft_l1', f_scale=2, max_nfev=200)
        if fit.success and np.isfinite(fit.cost):
            fits.append(fit)
    if not fits:
        raise RuntimeError('No bounded local fit converged')
    fitted = min(fits, key=lambda r: r.cost)
    result, frames, panels = [], [], []
    old_bad = read(args.source/'before/four-tip-only-review.json')['frames'][0]['hand']
    default_seed = old['frames'][seed]['hand']
    bad_rotation = np.array(old_bad['rotation_cam_from_wrist'])
    bad_angle = angle(bad_rotation @ normal_local, rows[seed]['target_normal'])
    if bad_angle <= 20:
        raise AssertionError('The known standing counterexample was not rejected')
    for index, row in rows.items():
        rotation, translation = placement(row, fitted.x)
        normal_cam = rotation @ palm_normal(row['local'])
        normal_world = row['camera'][:3, :3].T @ normal_cam
        deviation = angle(normal_cam, row['target_normal'])
        if deviation > 20:
            raise AssertionError('The fitted palm leaves the declared local normal cone')
        evidence = next((r for r in valid_evidence if r['index'] == index), None)
        errors = None if evidence is None else np.linalg.norm(np.array([
            pixels(row, fitted.x, eye)[tips]-np.array(evidence['observed_native_px'][eye])/2
            for eye in (0, 1)]), axis=2)*2
        quaternion = Rotation.from_matrix(rotation).as_quat()
        hand = dict(rotation_cam_from_wrist=rotation.tolist(), translation_cam_m=translation.tolist(),
                    quaternion_xyzw=quaternion.tolist(), mode='bounded_palm_continuity_candidate',
                    installation_qualified=False)
        result.append(dict(index=index, t_s=row['t_s'], hand=hand,
                           source_glove_index=data['skeleton'].index(row['sample']),
                           source_glove_time_s=row['sample']['source_t_s'],
                           palm_normal_cam0=normal_cam.tolist(), palm_normal_reference=normal_world.tolist(),
                           palm_reference_deviation_deg=deviation, camera_mode=row['camera_mode'],
                           evidence='fit_visible_pad_proxies' if index == seed else 'tracked_pad_development_check' if evidence else 'camera_and_neighbor_orientation_prediction',
                           point_rms_native_px=None if errors is None else float(np.sqrt(np.mean(errors**2))),
                           original_sdk_articulation_unchanged=True, anatomical_accuracy_qualified=False))
        views = []
        for eye in (0, 1):
            # Left is the original published candidate; right is the bounded pilot.
            for title, h in [('ORIGINAL', old['frames'][index]['hand']), ('PALM CONTINUITY', hand)]:
                im = decode(data['images'][index][eye])
                points = row['local'] @ np.array(h['rotation_cam_from_wrist']).T+h['translation_cam_m']
                transformed = points if not eye else (points-np.array(stereo.translation)) @ stereo.rotation
                uv = project(transformed, cameras[eye])
                for digit, (start, count) in enumerate([(1, 4), (5, 5), (10, 5), (15, 5), (20, 5)]):
                    color = [(80, 210, 255), (80, 230, 80), (255, 180, 70), (220, 100, 220), (180, 240, 240)][digit]
                    for a, b in zip([0]+list(range(start, start+count-1)), range(start, start+count)):
                        cv2.line(im, tuple(np.rint(uv[a]).astype(int)), tuple(np.rint(uv[b]).astype(int)), color, 2)
                palm = np.mean(points[[6, 11, 16, 21]], axis=0)
                n = np.array(h['rotation_cam_from_wrist']) @ palm_normal(row['local'])
                displayed_deviation = angle(n, row['target_normal'])
                arrow = np.array([palm, palm+.04*n])
                if eye:
                    arrow = (arrow-np.array(stereo.translation)) @ stereo.rotation
                pa = project(arrow, cameras[eye])
                cv2.arrowedLine(im, tuple(np.rint(pa[0]).astype(int)), tuple(np.rint(pa[1]).astype(int)), (255, 255, 0), 2)
                cv2.rectangle(im, (0, 0), (960, 48), (10, 15, 22), -1)
                cv2.putText(im, f'{title} CAM{eye} t={row["t_s"]:.3f} / unchanged25joints', (10, 19), 0, .6, (80, 220, 255), 1)
                cv2.putText(im, f'Normal continuity prior; metric/anatomical accuracy NOT qualified; deviation {displayed_deviation:.1f}deg', (10, 39), 0, .48, (80, 150, 255), 1)
                views.append(im)
        canvas = np.vstack([np.hstack(views[:2]), np.hstack(views[2:])])
        cv2.imwrite(str(args.out/f'comparison-{index}.jpg'), canvas)
        panels.append(cv2.resize(canvas, (960, 540)))
        frames.append(cv2.resize(canvas, (1440, 810)))
    # A real turn is allowed by changing the neighboring evidence/prior, rather
    # than clamping the hand against a global camera/world vertical direction.
    turn_axis = unit(np.cross(normal_reference, [0., 0., 1.]))
    turn = Rotation.from_rotvec(turn_axis*np.deg2rad(75)).as_matrix()
    supported_turn = turn @ normal_reference
    test_row = rows[seed]
    turned_target = test_row['camera'][:3, :3] @ supported_turn
    turned_prior = align_normal(test_row['R'] @ normal_local, turned_target) @ test_row['R']
    turn_world_normal = test_row['camera'][:3, :3].T @ turned_prior @ normal_local
    assert angle(turn_world_normal, supported_turn) < 1e-5
    assert angle(turn_world_normal, normal_reference) > 74.9
    normal_motion = [angle(a['palm_normal_reference'], b['palm_normal_reference']) for a, b in zip(result, result[1:])]
    world_rotations = [rows[r['index']]['camera'][:3, :3].T @ np.array(r['hand']['rotation_cam_from_wrist']) for r in result]
    speeds = [float(np.degrees(Rotation.from_matrix(b @ a.T).magnitude())/(result[i+1]['t_s']-result[i]['t_s'])) for i, (a,b) in enumerate(zip(world_rotations, world_rotations[1:]))]
    if max(speeds) > 120:
        raise AssertionError('Unexplained whole-hand rotation exceeds the local review speed gate')
    payload = dict(schema='palm-continuity-local-review-v1', session=data['session'], replay_revision=data['cache_revision'],
                   indices=indices, fitted_frame=seed, frames=result, parameters=fitted.x.tolist(),
                   rotation_bound_active=bool(np.any(np.isclose(fitted.x[:3], low[:3], atol=1e-4)) or np.any(np.isclose(fitted.x[:3], high[:3], atol=1e-4))),
                   palm_cone_limit_deg=20, swing_parameter_limit_deg=18, twist_limit_deg=25,
                   old_standing_normal_deviation_deg=bad_angle, old_standing_rejected=True,
                   maximum_new_normal_deviation_deg=max(r['palm_reference_deviation_deg'] for r in result),
                   maximum_adjacent_world_normal_change_deg=max(normal_motion),
                   maximum_world_rotation_speed_deg_s=max(speeds),
                   rejected_duplicate_pad_associations=rejected_associations,
                   valid_pad_observation_frames=[r['index'] for r in valid_evidence],
                   supported_new_prior_rotation_synthetic_deg=angle(turn_world_normal, normal_reference),
                   explicit_interval_prior='User confirms the palm stays down through the neighboring interval',
                   camera_compensated=True, whole_hand_accuracy_qualified=False, default_adopted=False,
                   real_turn_policy='A supported new orientation anchor may rotate the prior; no global upright clamp',
                   uses_future_observations=True, original_sdk_articulation_unchanged=True,
                   source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [args.source/'before/tracks.json', args.source/'image-hand-review.json', args.source/'visible-pad-observations.json', OUT/'static-support'/data['session']/'report.json']},
                   limitations=['Local user-reviewed orientation prior, not independently measured palm orientation',
                                'Only the seed has distinct valid pad observations; other states are prior-driven predictions',
                                'Surface pads are approximate SDK-tip proxies; other identities and FK remain unqualified'])
    write(args.out/'report.json', payload)
    cv2.imwrite(str(args.out/'sequence-comparison.jpg'), np.vstack(panels))
    video = av.open(str(args.out/'comparison.mp4'), 'w')
    stream = video.add_stream('libx264', rate=5)
    stream.width, stream.height, stream.pix_fmt = 1440, 810, 'yuv420p'
    stream.options = {'crf':'20', 'preset':'fast'}
    # Hold each source time for one second for inspection; not a real-time replay.
    for canvas in frames:
        for _ in range(5):
            for packet in stream.encode(av.VideoFrame.from_ndarray(canvas, format='bgr24')):
                video.mux(packet)
    for packet in stream.encode():
        video.mux(packet)
    video.close()
    print({k:payload[k] for k in ['old_standing_normal_deviation_deg', 'maximum_new_normal_deviation_deg', 'maximum_adjacent_world_normal_change_deg']})


if __name__ == '__main__':
    main()
