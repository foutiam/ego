"""Joint wrist-tag installation from stereo co-observations and disjoint holdouts."""
from itertools import combinations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from . import marker_layout
from .live_alignment import _matrix


FIT_MIN = 3
FIT_MAX = 5
HOLDOUT_MIN = 2
POSE_MM = 15
POSE_DEG = 7
TOL_M = marker_layout.AGREEMENT_TRANSLATION_M
TOL_RAD = np.deg2rad(marker_layout.AGREEMENT_ROTATION_DEG)


def collection_options():
    return dict(fitMin=FIT_MIN, fitMax=FIT_MAX, holdoutMin=HOLDOUT_MIN,
                poseMm=POSE_MM, poseDeg=POSE_DEG)


def pose_loss(expected, observed):
    """Pose difference in the axes of the named parent, with human-facing units."""
    mm = np.linalg.norm(expected[:3, 3] - observed[:3, 3]) * 1000
    deg = np.rad2deg(Rotation.from_matrix(expected[:3, :3].T @ observed[:3, :3]).magnitude())
    return dict(mm=float(mm), deg=float(deg))


def stereo_pose(value):
    try:
        transform = _matrix(value)
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError('双目位姿格式无效') from error
    rotation = transform[:3, :3]
    if (not np.isfinite(transform).all() or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(rotation), 1., atol=1e-5)):
        raise ValueError('双目位姿含无效旋转')
    return transform


def checked_edges(payload, rows, *, head_stereo_sha=None):
    if not isinstance(payload, list) or len(payload) > len(rows) * (len(rows) - 1) // 2:
        raise ValueError('标签关系格式无效')
    edges, splits, generations = {}, {}, set()
    for edge in payload:
        if not isinstance(edge, dict):
            raise ValueError('标签关系格式无效')
        a, b = edge.get('a'), edge.get('b')
        if type(a) is not int or type(b) is not int or a >= b or a not in rows or b not in rows or (a, b) in edges:
            raise ValueError('标签关系重复或不属于所选档案')
        edge_samples, all_poses = {}, []
        for role, low, high in (('fit', FIT_MIN, FIT_MAX), ('holdout', HOLDOUT_MIN, HOLDOUT_MIN)):
            samples = edge.get(role)
            if not isinstance(samples, list) or not low <= len(samples) <= high:
                raise ValueError(f'ID {a} / {b} 的不同姿态数量不足或超过上限')
            measurements = []
            for sample in samples:
                if not isinstance(sample, dict):
                    raise ValueError('双目曝光记录无效')
                stamp, generation = sample.get('deviceNs'), sample.get('generation')
                if type(generation) is not int or not isinstance(stamp, str) or not stamp.isdigit() or len(stamp) > 20:
                    raise ValueError('双目曝光记录无效')
                if sample.get('headStereoSha256') != head_stereo_sha:
                    raise ValueError('双目标定档已切换，请重新开始校正')
                exposure = generation, int(stamp)
                if splits.setdefault(exposure, role) != role:
                    raise ValueError('拟合与核验必须使用不同曝光')
                generations.add(generation)
                first, second = stereo_pose(sample.get('aPose')), stereo_pose(sample.get('bPose'))
                for previous, previous_pose in all_poses:
                    diff = pose_loss(previous_pose, first)
                    if previous == exposure or (diff['mm'] < POSE_MM - 1e-6 and diff['deg'] < POSE_DEG - 1e-6):
                        raise ValueError(f'ID {a} / {b} 的曝光重复或姿态过近')
                all_poses.append((exposure, first))
                measurements.append((first, second))
            edge_samples[role] = measurements
        edges[a, b] = edge_samples
    if len(generations) > 1:
        raise ValueError('采样期间相机已切换，请重新校正')
    return edges


def initial_mounts(reference, mount, measurements):
    representatives = {}
    for pair, poses in measurements.items():
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_matrix(poses[:, :3, :3]).mean().as_matrix()
        transform[:3, 3] = np.median(poses[:, :3, 3], axis=0)
        representatives[pair] = transform
    result = {reference: mount}
    while True:
        before = len(result)
        for (a, b), transform in representatives.items():
            if a in result and b not in result:
                result[b] = result[a] @ transform
            elif b in result and a not in result:
                result[a] = result[b] @ np.linalg.inv(transform)
        if len(result) == before:
            return result


def measure_holdout(edges, mounts):
    evaluated = {}
    for (a, b), samples in edges.items():
        wrist_from_first = np.linalg.inv(mounts[a])
        wrist_from_second = np.linalg.inv(mounts[b])
        evaluated[a, b] = [pose_loss(first @ wrist_from_first, second @ wrist_from_second)
                           for first, second in samples['holdout']]
    return evaluated


def passes(errors):
    return all(error['mm'] <= TOL_M * 1000 and error['deg'] <= np.rad2deg(TOL_RAD)
               for values in errors.values() for error in values)


def score(errors):
    return np.mean([(error['mm'] / (TOL_M * 1000))**2 + (error['deg'] / np.rad2deg(TOL_RAD))**2
                    for values in errors.values() for error in values])


def summarize(errors):
    return dict(mm=float(np.median([value['mm'] for value in errors])),
                deg=float(np.median([value['deg'] for value in errors])),
                maxMm=max(value['mm'] for value in errors), maxDeg=max(value['deg'] for value in errors))


def fit(rows, reference, payload, *, head_stereo_sha=None):
    if type(reference) is not int or reference not in rows or len(rows) < 2:
        raise ValueError('请选择一个参考标签，档案至少需要两个标签')
    edges = checked_edges(payload, rows, head_stereo_sha=head_stereo_sha)
    baseline = {key: _matrix(marker_layout.marker_in_wrist(row)) for key, row in rows.items()}
    learned = {key: np.stack([np.linalg.inv(a) @ b for a, b in entry['fit']]) for key, entry in edges.items()}
    start = initial_mounts(reference, baseline[reference], learned)
    if start.keys() != rows.keys():
        return {}, dict(state='disconnected', connectedIds=sorted(start), relations=len(edges))

    tags = sorted(rows.keys() - {reference})
    flat = np.concatenate([np.r_[Rotation.from_matrix(start[key][:3, :3]).as_rotvec(), start[key][:3, 3]]
                           for key in tags])
    ordered = [reference, *tags]
    indices = {key: index for index, key in enumerate(ordered)}
    first, second, observations = [], [], []
    for (a, b), poses in learned.items():
        first.extend([indices[a]] * len(poses))
        second.extend([indices[b]] * len(poses))
        observations.extend(poses)
    observations = np.stack(observations)
    anchor = baseline[reference]

    def decode(parameters):
        parameters = parameters.reshape(-1, 6)
        return (np.concatenate((anchor[None, :3, :3], Rotation.from_rotvec(parameters[:, :3]).as_matrix())),
                np.vstack((anchor[:3, 3], parameters[:, 3:])))

    def residual(parameters):
        rotations, translations = decode(parameters)
        inverse = rotations[first].transpose(0, 2, 1)
        predicted_rotation = inverse @ rotations[second]
        predicted_translation = (inverse @ (translations[second] - translations[first])[..., None])[..., 0]
        angle = Rotation.from_matrix(observations[:, :3, :3].transpose(0, 2, 1) @ predicted_rotation).as_rotvec()
        return np.column_stack(((predicted_translation - observations[:, :3, 3]) / TOL_M, angle / TOL_RAD)).ravel()

    fit_result = least_squares(residual, flat, loss='soft_l1', max_nfev=100)
    rotations, translations = decode(fit_result.x)
    proposal = {reference: anchor}
    for idx, rotation, translation in zip(tags, rotations[1:], translations[1:], strict=True):
        transform = np.eye(4)
        transform[:3, :3], transform[:3, 3] = rotation, translation
        proposal[idx] = transform
    before, after = measure_holdout(edges, baseline), measure_holdout(edges, proposal)
    original_passed = passes(before)
    # Keep an already consistent profile when the fit fails to improve its withheld poses.
    if original_passed and (not passes(after) or score(after) >= score(before) * .95):
        proposal, after, state = {}, before, 'unchanged'
    else:
        bounded = all(np.max(np.abs(matrix[:3, 3])) <= .5 for matrix in proposal.values())
        state = 'accepted' if fit_result.success and bounded and passes(after) else 'rejected'
    diagnostics = [dict(a=a, b=b, before=summarize(before[a, b]), after=summarize(after[a, b]),
                        passed=passes({(a, b): after[a, b]}), fitCount=len(entry['fit']),
                        holdoutCount=len(entry['holdout'])) for (a, b), entry in sorted(edges.items())]
    # A connected graph defines the mount for every pair. Keep inferred pairs
    # explicit so their geometry is never treated as direct holdout evidence.
    pair_geometry = []
    active = proposal if state == 'accepted' else baseline
    for a, b in combinations(sorted(rows), 2):
        relation = np.linalg.solve(active[a], active[b])
        pair_geometry.append(dict(a=a, b=b, measured=(a, b) in edges,
            translationMm=(relation[:3, 3] * 1000).tolist(),
            rotationDeg=float(np.rad2deg(Rotation.from_matrix(relation[:3, :3]).magnitude()))))
    return (proposal if state == 'accepted' else {}), dict(state=state, relations=len(edges), pairs=diagnostics,
        pairGeometry=pair_geometry,
        fitExposureCount=len({(sample['generation'], sample['deviceNs']) for edge in payload for sample in edge['fit']}),
        holdoutExposureCount=len({(sample['generation'], sample['deviceNs']) for edge in payload for sample in edge['holdout']}))
