"""Constrained short-window refinement of stereo-checked review poses."""

import numpy as np
from scipy.optimize import minimize

from object_identity_support import holdout, verify_both
from sequence_contact_tracker import pose

LOOKBACK_SECONDS = 1.12
MAX_GAP_SECONDS = .14
MAX_GAP_FRAMES = 2
FULL_STEREO = 'stereo_fit_1'
IMAGE_PASS = {'motion_veto', 'selected', 'qualified_alternative'}
MIN_EDGE_GAIN = .20
MODE = 'v7_joint_window_refit'
INFERRED = 'v7_joint_window_inferred'
LIMIT_KEYS = ('max_speed_m_s', 'max_angular_speed_rad_s',
              'max_acceleration_m_s2', 'max_angular_acceleration_rad_s2')


def solve_window(indices, times, frames, first_pass, target_index, target, limits, rates, frozen=(), audit=None):
    """Fix the target and two frames at either end; fit all remaining 5-DoF poses jointly."""
    def reject(gate, **details):
        if audit is not None:
            audit.update(gate=gate, **details)
        return None

    dt = np.diff(times)
    points = [pose(frames[i]) if frames[i]['valid'] else None for i in indices]
    observed = np.array([p is not None for p in points])
    if not observed[[0, 1, -2, -1]].all() or (dt <= 0).any():
        return reject('boundary_or_clock')
    for left, right in zip(np.flatnonzero(observed)[:-1], np.flatnonzero(observed)[1:]):
        if right-left > 1 and (right-left-1 > MAX_GAP_FRAMES or times[right]-times[left] > MAX_GAP_SECONDS):
            return reject('gap', gapBounds=[indices[left], indices[right]])
    target_slot = target_index - indices[0]
    locked = [i-indices[0] for i in frozen if indices[0]<i<indices[-1] and i!=target_index]
    if any(not observed[i] for i in locked):
        return reject('missing_locked_frame')
    fixed = np.unique([0, 1, target_slot, len(indices)-2, len(indices)-1, *locked])
    free = np.setdiff1d(np.arange(len(indices)), fixed)
    if not len(free):
        return reject('no_free_frames')
    scale = np.array([.04]*3 + [.35]*3)
    offset = np.r_[points[0][0], np.zeros(3)]
    raw = np.array([np.r_[*point] if point is not None else np.full(6, np.nan) for point in points])
    normalized = (raw-offset)/scale
    seed = np.column_stack([np.interp(times, times[observed], x[observed]) for x in normalized.T])
    seed[target_slot] = (np.r_[*target]-offset)/scale

    difference = np.zeros((len(dt)-1, len(indices)))
    for j, (d0, d1) in enumerate(zip(dt[:-1], dt[1:])):
        difference[j, j:j+3] = np.array([1/d0, -1/d0-1/d1, 1/d1])/((d0+d1)*.5)
    weights = .65*scale/np.repeat(limits[2:], 3)
    matrices = [np.kron(difference, np.diag(weights))]
    targets = [np.zeros(6*len(difference))]
    fields = np.eye(seed.size).reshape(len(indices), 6, seed.size)
    for j in free:
        i = indices[j]
        row = frames[i]
        if observed[j]:
            weight = 1.8 if row.get('visual_update_accepted') and row.get('mode') != 'v7_stereo_checked_identity_refit' else .75
            matrices.append(fields[j]*weight)
            targets.append(normalized[j]*weight)
        candidate = first_pass.get(i)
        if candidate and candidate['status'] in IMAGE_PASS:
            edge = max(view['exposed_edge_rms_px'] for view in candidate['views'])
            weight = 1.65 if edge <= 4 else .90
            matrices.append(fields[j]*weight)
            targets.append(weight*(np.r_[*pose(candidate)]-offset)/scale)
    matrix = np.vstack(matrices)
    b = np.concatenate(targets) - matrix.reshape(len(matrix), len(indices), 6)[:, fixed].reshape(len(matrix), -1)@seed[fixed].ravel()
    matrix = matrix.reshape(len(matrix), len(indices), 6)[:, free].reshape(len(matrix), -1)
    hessian = matrix.T@matrix
    linear = matrix.T@b

    def trajectory(x):
        fitted = np.broadcast_to(seed, x.shape[:-1]+seed.shape).copy()
        fitted[..., free, :] = x.reshape(x.shape[:-1]+(len(free), 6))
        world = fitted*scale+offset
        axis = world[..., 3:]
        axis /= np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1e-10)
        return world

    def slack(x):
        world = trajectory(x)
        velocity = np.diff(world[..., :3], axis=-2)/dt[:, None]
        a0, a1 = world[..., :-1, 3:], world[..., 1:, 3:]
        cross = np.cross(a0, a1)
        sine = np.linalg.norm(cross, axis=-1)
        cosine = np.sum(a0*a1, axis=-1)
        nonzero = sine >= 1e-9
        rotation = cross*np.divide(np.arctan2(sine, cosine), np.maximum(sine, 1e-12))[..., None]/dt[:, None]
        rotation = np.where(nonzero[..., None], rotation, np.where(cosine[..., None] > 0, 0., 1e6))
        intervals = (dt[1:]+dt[:-1])[:, None]*.5
        motion = (velocity[..., 1:-1, :], rotation[..., 1:-1, :],
                  np.diff(velocity, axis=-2)/intervals, np.diff(rotation, axis=-2)/intervals)
        return np.concatenate([1-1e-6-np.sum(np.square(values/limit), axis=-1)
                               for values, limit in zip(motion, limits)], axis=-1)

    start = np.linalg.lstsq(matrix, b, rcond=None)[0]
    steps = np.eye(len(start))*1e-6
    try:
        solved = minimize(lambda x: .5*x@hessian@x-linear@x, start, method='SLSQP',
                          jac=lambda x: hessian@x-linear,
                          constraints=[dict(type='ineq', fun=slack,
                                           jac=lambda x: ((slack(x+steps)-slack(x-steps))/2e-6).T)],
                          options=dict(maxiter=100, ftol=1e-9))
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        return reject('numerical_error', message=str(error))
    if not solved.success:
        return reject('solver', solverStatus=int(solved.status), solverMessage=str(solved.message),
                      minimumSlack=float(np.min(slack(solved.x))))
    path = trajectory(solved.x)
    if not np.isfinite(path).all() or not np.allclose(path[fixed], seed[fixed]*scale+offset, atol=1e-9):
        return reject('fixed_pose')
    poses = [(p[:3], p[3:]) for p in path]
    steps = np.array([rates(a, b, interval) for a, b, interval in zip(poses[:-1], poses[1:], dt)])
    acceleration = np.diff(steps, axis=0)/((dt[1:]+dt[:-1])*.5)[:, None, None]
    peak = np.r_[np.linalg.norm(steps[1:-1], axis=-1).max(0),
                 np.linalg.norm(acceleration, axis=-1).max(0)]
    if not np.isfinite(peak).all() or not (peak <= limits).all():
        return reject('motion')
    return poses, peak


def rank_candidates(frames, raw_options, model):
    """Evaluate every saved proposal; keep verified inputs and rank feasible anchor alternatives."""
    preferred, heldout_by_frame, anchors = {}, {}, []
    counts = dict(proposals=0, imageQualified=0, betterAnchors=0)
    for i, value in raw_options.items():
        candidates = value['audit']
        counts['proposals'] += len(candidates)
        usable = [c for c in candidates if c['status'] in IMAGE_PASS and c.get('views')]
        counts['imageQualified'] += len(usable)
        if not usable:
            continue
        # A joint stereo fit has a held-out contour in both eyes. It is a
        # stronger neighbourhood target than a one-eye fit or a V6 seed.
        preferred[i] = min(usable, key=lambda c: (
            c['candidate_id'] != FULL_STEREO, not bool(c.get('reserved_boundary_views')),
            max(v['exposed_edge_rms_px'] for v in c['views'])))
        split = holdout(value['compact'])
        if split is None:
            continue
        heldout_by_frame[i] = split[1]
        old = verify_both(model, pose(frames[i]), split[1])
        if old is None:
            continue
        selected = frames[i].get('identity_refinement', {}).get('selected_candidate_id')
        for candidate in usable:
            key = candidate['candidate_id']
            if key == selected:
                continue
            checked = verify_both(model, pose(candidate), split[1])
            if checked is None:
                continue
            gains = edge_gain(old, checked)
            if min(gains) < MIN_EDGE_GAIN:
                continue
            if candidate.get('fit_eye') is not None and min(gains) < .4:
                # The reserved contour from the fitted eye is also involved
                # in the single-eye fit. Require a stronger cross-eye gain.
                continue
            stereo_upgrade = key == FULL_STEREO and selected in ('stereo_fit_0.5', 'stereo_fit_0.75')
            priority = (stereo_upgrade, bool(candidate.get('reserved_boundary_views')), sum(gains))
            anchors.append((priority, i, candidate))
    counts['betterAnchors'] = len(anchors)
    return preferred, heldout_by_frame, sorted(anchors, key=lambda x: (x[0], -x[1]), reverse=True), counts


def edge_gain(old, new):
    return [a['exposed_edge_rms_px']-b['exposed_edge_rms_px'] for a, b in zip(old['views'], new['views'])]


def window_bounds(frames, times, anchor, occupied):
    low = max(2, int(np.searchsorted(times, times[anchor]-LOOKBACK_SECONDS)))
    high = min(anchor+7, len(frames)-2)
    # Leave two fixed neighbours on both sides and keep earlier accepted
    # windows fixed. Reuse the remaining region if a long window overlaps.
    preceding = max((i for i in occupied if i < anchor), default=-1)
    following = min((i for i in occupied if i > anchor), default=len(frames))
    low = max(low, preceding+3)
    high = min(high, following-2)
    start = next((i for i in range(low, anchor-3) if frames[i-2]['valid'] and frames[i-1]['valid']), None)
    stop = next((i for i in range(anchor+3, high)
                 if all(row['valid'] for row in frames[i:i+3])), None)
    if start is None or stop is None:
        return None
    return start, stop


def check_path(model, path, window, anchor, camera_rows, frames, heldout, audit):
    for i, point in zip(window[2:-2], path[2:-2]):
        camera = camera_rows[i]['camera']
        transform = dict(R=np.asarray(camera['R_cam_from_reference']),
                         t=np.asarray(camera['t_cam_from_reference_m']))
        if not all(model.projection_possible(*point, dict(eye=eye, **transform)) for eye in (0, 1)):
            audit.update(gate='projection', frame=i)
            return None, []
    comparisons = {}
    for i in range(anchor-4, anchor+1):
        features = heldout.get(i)
        if features is None or not frames[i]['valid']:
            continue
        new = verify_both(model, path[i-window[0]], features)
        old = verify_both(model, pose(frames[i]), features)
        if old and new:
            comparisons[i] = (old, new)
    if anchor not in comparisons or len(comparisons) < 3:
        audit.update(gate='coverage', compared=list(comparisons))
        return None, []
    gains = np.array([edge_gain(old, new) for old, new in comparisons.values()])
    regressions = [(i, eye, float(gain)) for i, row in zip(comparisons, gains)
                   for eye, gain in enumerate(row) if gain < -.25]
    mean = gains.mean(0)
    if regressions or (mean <= .20).any():
        audit.update(gate='visual', regressions=regressions, meanGain=mean.tolist())
        # If only neighbouring frames worsened, solve again with those
        # original observations fixed and run the same acceptance checks.
        locks = sorted({i for i, _, _ in regressions})
        return None, locks if anchor not in locks else []
    audit['gate'] = 'accepted'
    return comparisons, []


def refine_windows(frames, fit_audit, raw_options, model, times, camera_rows, limits, rates, progress=None):
    """Scan the full clip and optimize bounded windows for image-supported alternatives."""
    preferred, heldout_by_frame, proposals, counts = rank_candidates(frames, raw_options, model)
    stereo_priors = {i: c for i, c in preferred.items() if c['candidate_id'] == FULL_STEREO}
    by_index = {r['index']: r for r in fit_audit}
    caps = np.array([limits[k] for k in LIMIT_KEYS])
    result = list(frames)
    reports = []
    occupied = set()
    attempted = set()
    attempt_details = []
    for rank, (priority, anchor, candidate) in enumerate(proposals):
        if progress and rank % max(1, len(proposals)//12) == 0:
            progress(rank, len(proposals))
        if anchor in occupied:
            continue
        bounds = window_bounds(frames, times, anchor, occupied)
        if bounds is None:
            continue
        start, stop = bounds
        window = list(range(start-2, stop+3))
        # Several fractional variants can describe effectively the same
        # pose. Skip identical effective tests after screening their image scores.
        target = pose(candidate)
        key = (start, stop, anchor, *np.round(np.r_[*target], decimals=5))
        if key in attempted or not all(camera_rows[i]['camera'].get('valid') for i in window[2:-2]):
            continue
        attempted.add(key)
        # The best supported full-stereo upgrades retain the strictly
        # stereo neighbourhood fit. Other anchors can draw on every class
        # of candidate that passed the image check.
        priors = stereo_priors if priority[0] else preferred
        detail = dict(start=start, stop=stop, target=anchor, candidate=candidate['candidate_id'])
        attempt_details.append(detail)
        fitted = solve_window(window, times[window], frames, priors, anchor, target, caps, rates, audit=detail)
        if fitted is None:
            continue
        path, peak = fitted
        comparisons, locked = check_path(model, path, window, anchor, camera_rows, frames, heldout_by_frame, detail)
        if comparisons is None and locked:
            retry = dict(frozen=locked)
            detail['retry'] = retry
            fitted = solve_window(window, times[window], frames, priors, anchor, target, caps, rates,
                                  frozen=locked, audit=retry)
            if fitted is not None:
                path, peak = fitted
                comparisons, _ = check_path(model, path, window, anchor, camera_rows, frames, heldout_by_frame, retry)
        if comparisons is None:
            continue
        inferred = []
        for i, (center, axis) in zip(window[2:-2], path[2:-2]):
            if i in locked:
                continue
            missing = not frames[i]['valid']
            report = dict(start=start, stop=stop, target=anchor, inferred=missing)
            visual = verify_both(model, (center, axis), raw_options[i]['compact']) if i in raw_options else None
            row = dict(frames[i], center_reference_m=center.tolist(), axis_reference=axis.tolist(), methodId='object_contact_v7',
                       valid=True, mode=INFERRED if missing else MODE, joint_window=report, geometry_qualified=False,
                       pose_valid_for_retargeting=False, conditional_prediction=True, uses_future_observations=True,
                       visual_update_accepted=bool(not missing and visual and visual['rejection'] is None),
                       visual_metrics=visual['views'] if visual else None,
                       candidate_source=candidate['candidate_id'] if i == anchor else 'joint_window')
            if missing:
                inferred.append(i)
            if i == anchor:
                row['identity_refinement'] = dict(by_index[i], selected_candidate_id=candidate['candidate_id'],
                                                  accepted_clean_mask_views=visual['views'])
            result[i] = row
        reports.append(dict(start=start, stop=stop, target=anchor, candidate=candidate['candidate_id'], inferred=inferred, frozen=locked,
                            maximumMotion=dict(zip(LIMIT_KEYS, peak.tolist())),
                            heldOutEdges=[dict(frame=i, before=old['views'], after=new['views'])
                                          for i, (old, new) in comparisons.items()]))
        occupied.update(window[2:-2])
    counts['attemptedWindows'] = len(attempted)
    counts['acceptedWindows'] = len(reports)
    counts['attemptDetails'] = attempt_details
    return result, reports, counts
