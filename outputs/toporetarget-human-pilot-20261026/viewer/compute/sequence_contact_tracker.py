"""Offline object hypotheses with source-image costs and contact-mode paths.

Uses a fixed measured cup shape. Hand transforms are observations supplied by
the caller, never optimized into self-confirming calibration. SDK records and
shape are immutable. Scores and mode labels are uncalibrated hypotheses.
"""
from __future__ import annotations

import copy
import math
import time
from collections import Counter

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from generic_cup_estimator import _edge_distance, unit, CupModel
from visual_pose_multistart import semantic_image_residual as _image_residual, rim_residual

DEFAULTS = dict(max_candidates=9, edge_scale_px=4., outside_scale_px=4.,
                min_edges=6, max_edge_rms_px=16., unknown_cost=4.5,
                propagation_seconds=1., max_tag_age_s=.12, max_pressure_age_s=.12,
                contact_on=8., contact_off=4., max_target_hand_distance_m=.30,
                max_link_gap_s=.3, center_scale_m=.025, center_speed_m_s=.5,
                axis_scale_rad=.35, max_refine_nfev=12, refine_radius_m=.025,
                max_refine_seconds=100., max_containment_px=8.,
                max_motion_speed_m_s=1.5, max_free_speed_m_s=.8, stationary_seconds=.5,
                refit_seconds=110., refit_starts=5, refit_nfev=32,
                exact_refine_cache=True, exact_geometry_cache=True, visual_fit_workers=4)


class ExactGeometryCache:
    """Per-call immutable-model cache; parameter bytes are never rounded."""
    def __init__(self, model):
        self.model = model
        self.camera_cache, self.polygon_cache = {}, {}
        self.camera_evaluations = self.camera_hits = self.polygon_hits = 0

    def __getattr__(self, name):
        return getattr(self.model, name)

    @staticmethod
    def key(center, axis, feature):
        arrays = [np.asarray(x) for x in (center, axis, feature['R'], feature['t'])]
        return (feature['eye'], *( (a.dtype.str, a.shape, a.tobytes()) for a in arrays ))

    @staticmethod
    def store(cache, key, value):
        if len(cache) >= 64:
            cache.pop(next(iter(cache)))
        cache[key] = value
        return value

    def camera_points(self, center, axis, feature):
        key = self.key(center, axis, feature)
        if key in self.camera_cache:
            self.camera_hits += 1
            return self.camera_cache[key]
        self.camera_evaluations += 1
        return self.store(self.camera_cache, key, self.model.camera_points(center, axis, feature))

    def polygon(self, center, axis, feature):
        key = self.key(center, axis, feature)
        if key in self.polygon_cache:
            self.polygon_hits += 1
            return self.polygon_cache[key]
        # Same projection and float32 hull convention as CupModel.polygon.
        import cv2
        from ego_capture.hand_openxr_tracking import project_points
        xyz = self.camera_points(center, axis, feature)
        uv = project_points(xyz, self.model.cams[feature['eye']])
        ids = cv2.convexHull(uv.astype(np.float32), returnPoints=False).ravel()
        return self.store(self.polygon_cache, key, uv[ids])


def pose(row):
    try:
        p = np.asarray(row['center_reference_m'], float)
        a = np.asarray(row['axis_reference'], float)
        if p.shape != (3,) or a.shape != (3,) or not np.isfinite(p).all() or not np.isfinite(a).all() or np.linalg.norm(a) < 1e-8:
            return None
        return p, a / np.linalg.norm(a)
    except (KeyError, ValueError, TypeError):
        return None


def huber(value):
    value = abs(float(value))
    return .5 * value * value if value <= 1.5 else 1.5 * (value - .75)


def angle(a, b):
    # The rim and base differ, so a directed cup axis is retained. Axial yaw
    # remains unobservable and is never invented by this representation.
    return float(np.arccos(np.clip(a @ b, -1., 1.)))


def contact_evidence(evidence, n, cfg):
    fingers = np.asarray(evidence['finger_delta_counts'], float)
    ages = np.asarray(evidence['pressure_age_s'], float)
    if fingers.shape != (n, 5) or ages.shape != (n,):
        raise ValueError('Sensor shape does not match source frames')
    fresh = np.isfinite(fingers).all(1) & np.isfinite(ages) & (ages >= 0) & (ages <= cfg['max_pressure_age_s'])
    state = False
    output = []
    for i, values in enumerate(fingers):
        if not fresh[i]:
            state = False
            output.append(dict(known=False, opposed=False, loaded=0))
            continue
        opposed = min(values[0], np.max(values[1:]))
        state = bool(opposed >= (cfg['contact_off'] if state else cfg['contact_on']))
        output.append(dict(known=True, opposed=state, loaded=int(np.sum(values >= cfg['contact_on']))))
    return output


def hand_evidence(evidence, n, cfg):
    rotations = np.asarray(evidence['tag_R_ref'], float)
    positions = np.asarray(evidence['tag_t_ref_m'], float)
    valid = np.asarray(evidence['tag_valid'], bool)
    ages = np.asarray(evidence.get('tag_source_age_s', np.full(n, np.inf)), float)
    if rotations.shape != (n, 3, 3) or positions.shape != (n, 3) or valid.shape != (n,) or ages.shape != (n,):
        raise ValueError('Hand evidence shape does not match source frames')
    result = []
    for i in range(n):
        r, p = rotations[i], positions[i]
        good = (valid[i] and np.isfinite(r).all() and np.isfinite(p).all() and
                np.isfinite(ages[i]) and 0 <= ages[i] <= cfg['max_tag_age_s'] and
                np.allclose(r.T @ r, np.eye(3), atol=1e-4) and abs(np.linalg.det(r) - 1.) <= 1e-4)
        result.append((r, p) if good else None)
    return result


def score_pose(model, candidate, features, cfg):
    """Score visible edges and containment, not an assumed complete silhouette."""
    point = pose(candidate)
    if point is None:
        return None
    views = []
    for feature in features:
        if not model.projection_possible(*point, feature):
            return None
        polygon = model.polygon(*point, feature)
        foreground = _edge_distance(feature['points'], polygon, True)
        edges = _edge_distance(feature['exposed'], polygon)
        outside = float(np.sqrt(np.mean(np.maximum(foreground, 0.) ** 2))) if len(foreground) else math.inf
        rms = float(np.sqrt(np.mean(edges ** 2))) if len(edges) else None
        rim=rim_residual(model,*point,feature)
        views.append(dict(eye=int(feature['eye']), outside_rms_px=outside,
                          exposed_edge_rms_px=rms, exposed_count=int(len(edges)),
                          rim_rms_px=float(np.sqrt(np.mean(rim**2))) if len(rim) else None))
    informative = [v for v in views if v['exposed_count'] >= cfg['min_edges']]
    if not informative:
        return dict(cost=None, views=views, visual_supported=False, rejection='no_visible_boundary_support')
    if any(v['rim_rms_px'] is not None and v['rim_rms_px']>5. for v in views) or any(v['outside_rms_px'] > cfg['max_containment_px'] for v in views) or any(
           v['exposed_edge_rms_px'] > cfg['max_edge_rms_px'] for v in informative):
        return dict(cost=None, views=views, visual_supported=False, rejection='current_image_conflict')
    cost = float(np.mean([huber(v['exposed_edge_rms_px'] / cfg['edge_scale_px']) +
                           huber(v['outside_rms_px'] / cfg['outside_scale_px']) for v in informative]))
    # A single partial view cannot independently establish metric depth.
    cost += .55 if len(informative) == 1 else 0.
    cost += sum(huber(v['rim_rms_px']/2.) for v in views if v['rim_rms_px'] is not None)
    return dict(cost=cost, views=views, visual_supported=True, rejection=None)


def contact_motion_seeds(times, anchors, contacts, hands, index, max_seconds=1.5):
    if hands[index] is None or not contacts[index]['opposed']:
        return []
    output=[]
    for step in (-1,1):
        j=index+step
        while 0<=j<len(times) and abs(times[j]-times[index])<=max_seconds:
            if hands[j] is None or not contacts[j]['opposed'] or abs(times[j]-times[j-step])>.3:
                break
            if anchors[j]:
                r0,h0=hands[j];r,h=hands[index];c,a=pose(anchors[j][0]);delta=r@r0.T
                output.append(dict(name='past_contact_anchor' if step<0 else 'future_contact_anchor_offline',
                    center=delta@(c-h0)+h,axis=delta@a,anchor_index=j))
                break
            j+=step
    return output


def refit_separated_observations(rows, tracks, features, model, support, cfg, check, contacts, hands, progress=None, parallel=None):
    """Regenerate poses when an old fit used merged object/hand/support pixels."""
    from object_initial_seeds import initial_seeds
    from visual_pose_multistart import fit_visual_frame
    start = time.monotonic(); n = len(rows)
    regenerated = {f'separated_refit_{k}': [dict(time_s=float(r['time_s']), valid=False) for r in rows]
                   for k in range(cfg['refit_starts'])}
    reports = []
    from anchored_contact_tracker import stereo_candidates, DEFAULTS as ANCHOR_CONFIG
    anchors=[];times=np.array([r['time_s'] for r in rows])
    for i,fs in enumerate(features):
        candidates=[]
        for track in tracks.values():
            for q in (track[i],track[i].get('visual_candidate',{})):
                s=score_pose(model,q,fs,cfg)
                if s and s['cost'] is not None:
                    candidates.append(dict(q,emission_cost=s['cost'],per_view=s['views'],
                                           visual_supported=True,conditional_prediction=False))
        anchors.append(stereo_candidates(candidates,fs,model,ANCHOR_CONFIG))
    for i, fs in enumerate(features):
        check()
        if progress: progress(dict(stage='v6_candidate_refit', frameCurrent=i+1, frameTotal=n,
                                   fitWorkers=parallel.workers if parallel is not None else 1))
        if not fs or sum(len(f['exposed']) for f in fs) < cfg['min_edges']:
            continue
        if time.monotonic()-start > cfg['refit_seconds']:
            reports.append(dict(index=i, status='bounded_refit_time_limit')); break
        seeds = []; costs = []
        for name, track in tracks.items():
            p = pose(track[i])
            if p is None:
                continue
            score = score_pose(model, track[i], fs, cfg)
            if score and score['cost'] is not None:
                costs.append(score['cost'])
            if not any(np.linalg.norm(p[0]-s['center']) < .003 and angle(p[1], s['axis']) < .1 for s in seeds):
                seeds.append(dict(name=name, center=p[0], axis=p[1]))
        changed = any(f.get('separation', {}).get('material_removed_pixels', 0) /
                      max(1, f.get('separation', {}).get('source_pixel_count', 1)) > .08 for f in fs)
        if costs and min(costs) < .6:
            continue
        # Keep unconstrained depth/rim-up and rim-down seeds. A coarse table
        # plane must not consume all starts with grounded depth guesses.
        from shared_v2_pilot import multiaxis_seeds
        geometric = multiaxis_seeds(model, fs[0], None, support)[:2]
        temporal=contact_motion_seeds(times,anchors,contacts,hands,i)
        previous=[]
        if i:
            for track in regenerated.values():
                q=pose(track[i-1])
                if q is not None:
                    previous=[dict(name='previous_refit_seed',center=q[0],axis=q[1])];break
        seeds = (geometric+previous+temporal[:1]+seeds[:1])[:cfg['refit_starts']]
        if not seeds:
            continue
        if parallel is not None and parallel.executor is not None:
            fit = parallel.fit(i, seeds[:cfg['refit_starts']], max_nfev=cfg['refit_nfev'], max_rms_px=8., check=check)
        else:
            fit = fit_visual_frame(model, fs, seeds[:cfg['refit_starts']], max_starts=cfg['refit_starts'],
                                   max_nfev=cfg['refit_nfev'], max_rms_px=8., check=check)
        candidates = []
        for candidate in fit['candidates']:
            score = score_pose(model, candidate, fs, cfg)
            if score is not None and score['cost'] is not None:
                candidates.append((score['cost'], candidate))
        candidates.sort(key=lambda pair: pair[0])
        for k, (_, candidate) in enumerate(candidates[:cfg['refit_starts']]):
            regenerated[f'separated_refit_{k}'][i] = dict(candidate, valid=True, time_s=float(rows[i]['time_s']),
                solver_converged=bool(candidate.get('success')), geometry_qualified=False)
        reports.append(dict(index=i, status='regenerated_conditional_candidates',
                            starts=len(seeds), seed_names=[s['name'] for s in seeds],
                            usable_candidates=len(candidates)))
    return regenerated, dict(elapsed_seconds=time.monotonic()-start, frames=reports,
                              same_image_fits_not_independent_pose_accuracy=True)


def build_candidates(times, tracks, features, model, contacts, hands, cfg, check, alternate_hands=None):
    n = len(times)
    pools = [[] for _ in times]
    def add(i, value, source, anchor=None, direction=None):
        point = pose(value)
        if point is None:
            return
        for prior in pools[i]:
            previous = pose(prior)
            if np.linalg.norm(point[0] - previous[0]) < .001 and angle(point[1], previous[1]) < .03:
                return
        score = score_pose(model, value, features[i], cfg)
        if score is None:
            return
        inherited = anchor is not None
        if score['cost'] is None and not inherited:
            return
        # Visible contradictions veto a rigid prediction as well. Missing
        # boundaries can support a conditional, time-limited propagated pose.
        if score['rejection'] == 'current_image_conflict':
            return
        base_cost = score['cost'] if score['cost'] is not None else 1.5 + abs(times[i] - times[anchor])
        pools[i].append(dict(center_reference_m=point[0].tolist(), axis_reference=point[1].tolist(),
            source=source, anchor_index=anchor, propagation_direction=direction,
            emission_cost=float(base_cost), per_view=score['views'],
            visual_supported=score['visual_supported'], conditional_prediction=inherited,
            identity_independently_verified=False))
    for i in range(n):
        check()
        for name, track in tracks.items():
            row = track[i]
            if row.get('valid'):
                add(i, row, name)
            # Fitted-but-filter-rejected poses remain hypotheses. Image costs,
            # mode path and continuity decide their fate, not the old filter.
            nested = row.get('visual_candidate')
            if isinstance(nested, dict):
                add(i, nested, name + '_visual_fit')
    seeds = [copy.deepcopy(pool) for pool in pools]
    # A short supported/static alternative competes with motion; absence of
    # opposed pressure does not establish that the object is actually static.
    for anchor, pool in enumerate(seeds):
        visual = [p for p in pool if p['visual_supported'] and
                  sum(v['exposed_count'] >= cfg['min_edges'] for v in p['per_view']) == 2]
        if not visual:
            continue
        seed = min(visual, key=lambda p: p['emission_cost'])
        for step in (-1, 1):
            j = anchor + step
            while 0 <= j < n and abs(times[j]-times[anchor]) <= cfg['stationary_seconds']:
                if not contacts[j]['known'] or contacts[j]['opposed']:
                    break
                add(j, seed, 'stationary_hypothesis', anchor, 'backward_offline' if step < 0 else 'forward')
                j += step
    for anchor, pool in enumerate(seeds):
        if hands[anchor] is None or not contacts[anchor]['opposed']:
            continue
        visual = [p for p in pool if p['visual_supported']]
        if not visual:
            continue
        seed = min(visual, key=lambda p: p['emission_cost'])
        c0, a0 = pose(seed)
        r0, h0 = hands[anchor]
        if np.linalg.norm(c0 - h0) > cfg['max_target_hand_distance_m']:
            continue
        for step in (-1, 1):
            j = anchor + step
            while 0 <= j < n and abs(times[j] - times[anchor]) <= cfg['propagation_seconds']:
                if not contacts[j]['known'] or not contacts[j]['opposed'] or hands[j] is None:
                    break
                previous = j - step
                if abs(times[j] - times[previous]) > cfg['max_link_gap_s']:
                    break
                r, h = hands[j]
                delta = r @ r0.T
                add(j, dict(center_reference_m=(delta @ (c0 - h0) + h).tolist(),
                            axis_reference=(delta @ a0).tolist()),
                    'contact_rigid_hypothesis', anchor, 'backward_offline' if step < 0 else 'forward')
                j += step
    for i, pool in enumerate(pools):
        pool.sort(key=lambda p: p['emission_cost'])
        pools[i] = pool[:cfg['max_candidates']]
    if alternate_hands is not None:
        # Anchors and destinations stay within ACE's own palm frame. An ACE
        # palm is never substituted directly into the marker transform array.
        for anchor, pool in enumerate(seeds):
            if alternate_hands[anchor] is None or not contacts[anchor]['opposed']:
                continue
            visual = [p for p in pool if p['visual_supported']]
            if not visual:
                continue
            seed = min(visual, key=lambda p: p['emission_cost']); c0, a0 = pose(seed)
            r0, h0 = alternate_hands[anchor]
            if np.linalg.norm(c0-h0) > cfg['max_target_hand_distance_m']:
                continue
            for step in (-1, 1):
                j = anchor + step
                while 0 <= j < n and abs(times[j]-times[anchor]) <= cfg['propagation_seconds']:
                    if not contacts[j]['opposed'] or alternate_hands[j] is None or abs(times[j]-times[j-step]) > cfg['max_link_gap_s']:
                        break
                    r, h = alternate_hands[j]; delta = r @ r0.T
                    add(j, dict(center_reference_m=(delta@(c0-h0)+h).tolist(), axis_reference=(delta@a0).tolist()),
                        'ace_palm_contact_hypothesis', anchor, 'backward_offline' if step < 0 else 'forward')
                    j += step
        for pool in pools:
            pool.sort(key=lambda p: p['emission_cost']); del pool[cfg['max_candidates']:]
    return pools


def candidate_modes(contact, hand):
    if not contact['known']:
        return ['free']
    if contact['opposed'] and hand is not None:
        # Counts do not certify force closure or a known pivot axis. Even a
        # multi-finger grasp retains a slip hypothesis; pinch relaxes rotation.
        return ['rigid_hypothesis', 'pinch_hypothesis', 'slip_hypothesis']
    return ['free', 'supported_hypothesis']


def transition(prior, current, dt, prior_hand, current_hand, cfg):
    if prior is None and current is None:
        return 0.
    if prior is None or current is None:
        return 1.
    p0, a0 = pose(prior['candidate']); p1, a1 = pose(current['candidate'])
    distance = float(np.linalg.norm(p1-p0))
    limit = cfg['max_free_speed_m_s'] * dt + .015
    if (current['mode'] in ('rigid_hypothesis', 'pinch_hypothesis') and
            prior_hand is not None and current_hand is not None):
        r0, h0 = prior_hand; r1, h1 = current_hand
        if np.linalg.norm(p1-(r1 @ r0.T @ (p0-h0)+h1)) < .035:
            limit = cfg['max_motion_speed_m_s'] * dt + .015
    if distance > limit:
        return math.inf
    value = .8 * huber(distance / (cfg['center_scale_m'] + .15 * dt))
    value += .25 * huber(angle(a0, a1) / (cfg['axis_scale_rad'] + 3 * dt))
    mode = current['mode']
    if mode == 'supported_hypothesis':
        value += .5 * huber(np.linalg.norm(p1 - p0) / .02)
    if mode in ('rigid_hypothesis', 'pinch_hypothesis', 'slip_hypothesis'):
        if prior_hand is None or current_hand is None:
            return math.inf
        r0, h0 = prior_hand; r1, h1 = current_hand
        delta = r1 @ r0.T; expected = delta @ (p0 - h0) + h1
        scale = .02 if mode == 'rigid_hypothesis' else .035 if mode == 'pinch_hypothesis' else .08
        value += .6 * huber(np.linalg.norm(p1 - expected) / scale)
        if mode == 'rigid_hypothesis':
            value += .5 * huber(angle(a1, delta @ a0) / .3)
        elif mode == 'pinch_hypothesis':
            value += .04 * huber(angle(a1, delta @ a0) / .9)
        # A flexible slip mode pays a modest complexity cost instead of being
        # a free way to ignore every measured hand motion.
        if mode == 'slip_hypothesis':
            value += .35
    if prior['mode'] != mode:
        value += .2
    return float(value)


def choose_path(times, pools, contacts, hands, cfg):
    states = [[dict(candidate=p, mode=m) for p in pool
               for m in candidate_modes(contacts[i], hands[i])] + [None] for i, pool in enumerate(pools)]
    emission = [np.asarray([cfg['unknown_cost'] if s is None else s['candidate']['emission_cost']
                           + (.15 if s['mode'] == 'pinch_hypothesis' else .2 if s['mode'] == 'slip_hypothesis' else 0.)
                           for s in row]) for row in states]
    values = [emission[0].copy()]; back = [None]; matrices = [None]
    for i in range(1, len(times)):
        dt = times[i] - times[i-1]
        matrix = np.asarray([[0. if dt > cfg['max_link_gap_s'] else transition(a, b, dt, hands[i-1], hands[i], cfg)
                              for b in states[i]] for a in states[i-1]])
        total = values[-1][:, None] + matrix
        back.append(np.argmin(total, axis=0)); values.append(emission[i] + np.min(total, axis=0)); matrices.append(matrix)
    selected = [int(np.argmin(values[-1]))]
    for i in range(len(times)-1, 0, -1):
        selected.append(int(back[i][selected[-1]]))
    selected.reverse()
    backward = [np.zeros(len(row)) for row in states]
    for i in range(len(times)-2, -1, -1):
        backward[i] = np.min(matrices[i+1] + emission[i+1][None, :] + backward[i+1][None, :], axis=1)
    output = []
    for i, index in enumerate(selected):
        scores = values[i] + backward[i]
        alternatives = sorted(float(x) for x in scores if np.isfinite(x))
        margin = alternatives[1] - alternatives[0] if len(alternatives) > 1 else None
        output.append(dict(state=states[i][index], min_marginal_gap=margin,
                           candidate_count=len(pools[i]), mode_scores_are_probabilities=False))
    return output


def refine_path(times, chosen, features, hands, model, support, cfg, check, progress=None):
    """Sparse robust full-segment refinement; unsupported frames stay unknown."""
    start = time.monotonic()
    output = [None if x['state'] is None else pose(x['state']['candidate']) for x in chosen]
    segments = []; i = 0
    while i < len(times):
        if output[i] is None:
            i += 1; continue
        first = i
        while i + 1 < len(times) and output[i+1] is not None and times[i+1] - times[i] <= cfg['max_link_gap_s']:
            i += 1
        segments.append((first, i)); i += 1
    reports = []
    for first, last in segments:
        check()
        if progress: progress(dict(stage='v6_path_refinement', frameCurrent=first, frameTotal=len(times), residualCalls=0))
        if time.monotonic() - start > cfg['max_refine_seconds']:
            reports.append(dict(first=first, last=last, status='time_limit_kept_selected_path')); continue
        ids = list(range(first, last+1)); n = len(ids)
        if n < 2 or not any(features[j] for j in ids):
            continue
        centers = np.asarray([output[j][0] for j in ids]); axes = np.asarray([output[j][1] for j in ids])
        image_cache = [{} for _ in ids]
        image_evaluations = cache_hits = 0
        bases = []
        for a in axes:
            u = unit(np.cross(a, [1., 0., 0.] if abs(a[0]) < .8 else [0., 1., 0.]))
            bases.append((u, np.cross(a, u)))
        def unpack(q):
            q = q.reshape(n, 5)
            return centers + q[:, :3], np.asarray([unit(a + x[3]*u + x[4]*v) for a, x, (u, v) in zip(axes, q, bases)])
        def terms(q):
            nonlocal image_evaluations, cache_hits
            c, a = unpack(q); result = []
            parameters = q.reshape(n, 5)
            for k, j in enumerate(ids):
                key = parameters[k].tobytes()
                residual = image_cache[k].get(key) if cfg['exact_refine_cache'] else None
                if residual is None:
                    residual = np.concatenate([_image_residual(model, c[k], a[k], f) for f in features[j]]) if features[j] else np.zeros(0)
                    image_evaluations += 1
                    if cfg['exact_refine_cache']:
                        if len(image_cache[k]) >= 16:
                            image_cache[k].pop(next(iter(image_cache[k])))
                        image_cache[k][key] = residual
                else:
                    cache_hits += 1
                result.append((residual, [k]))
                result.append((np.r_[(c[k]-centers[k])/.035, (a[k]-axes[k])/.6] * .2, [k]))
                if support:
                    result.append((np.asarray([max(0., -model.gap(c[k], a[k], support)-.015)/.015]), [k]))
                if k:
                    dt = times[j]-times[ids[k-1]]; mode = chosen[j]['state']['mode']
                    delta = np.eye(3); expected = c[k-1]
                    if mode.endswith('_hypothesis') and mode != 'supported_hypothesis' and hands[j] is not None and hands[ids[k-1]] is not None:
                        r0, p0 = hands[ids[k-1]]; r1, p1 = hands[j]
                        delta = r1 @ r0.T; expected = delta @ (c[k-1]-p0) + p1
                    scale = .025 if mode in ('rigid_hypothesis', 'supported_hypothesis') else .045 if mode == 'pinch_hypothesis' else .08 + .3*dt
                    result.append((np.r_[(c[k]-expected)/scale,
                        (a[k]-delta@a[k-1])/(.4 if mode == 'rigid_hypothesis' else 1.2)] * .4, [k-1, k]))
            return result
        zero = np.zeros(n*5); initial = terms(zero); total = sum(len(x) for x, _ in initial)
        sparsity = lil_matrix((total, n*5), dtype=int); offset = 0
        for residual, dependencies in initial:
            for k in dependencies:
                sparsity[offset:offset+len(residual), k*5:(k+1)*5] = 1
            offset += len(residual)
        def residual(q):
            check()
            if progress: progress(dict(stage='v6_path_refinement', frameCurrent=first, frameTotal=len(times), residualCalls=image_evaluations+cache_hits))
            if time.monotonic()-start > cfg['max_refine_seconds']:
                raise TimeoutError('Bounded path refinement time limit')
            return np.concatenate([x for x, _ in terms(q)])
        bound = np.tile([cfg['refine_radius_m']]*3 + [.35, .35], n)
        try:
            fit = least_squares(residual, zero, jac_sparsity=sparsity.tocsr(), bounds=(-bound, bound),
                                loss='soft_l1', f_scale=1., max_nfev=cfg['max_refine_nfev'])
            c, a = unpack(fit.x)
            for k, j in enumerate(ids):
                score = score_pose(model, dict(center_reference_m=c[k], axis_reference=a[k]), features[j], cfg)
                if score is not None and score['rejection'] != 'current_image_conflict':
                    output[j] = c[k], a[k]
            motion_valid = True
            for k in range(1, n):
                before = dict(candidate=dict(center_reference_m=output[ids[k-1]][0], axis_reference=output[ids[k-1]][1]),
                              mode=chosen[ids[k-1]]['state']['mode'])
                after = dict(candidate=dict(center_reference_m=output[ids[k]][0], axis_reference=output[ids[k]][1]),
                             mode=chosen[ids[k]]['state']['mode'])
                if not math.isfinite(transition(before, after, times[ids[k]]-times[ids[k-1]], hands[ids[k-1]], hands[ids[k]], cfg)):
                    motion_valid = False; break
            if not motion_valid:
                for k, j in enumerate(ids): output[j] = centers[k], axes[k]
            reports.append(dict(first=first, last=last, status='refined', nfev=int(fit.nfev),
                                refinement_motion_bounds_preserved=motion_valid,
                                initial_objective=float(np.sum(np.log1p(residual(zero)**2))),
                                final_objective=float(np.sum(np.log1p(residual(fit.x)**2))),
                                image_evaluations=image_evaluations, exact_cache_hits=cache_hits))
            if progress: progress(dict(stage='v6_path_refinement', frameCurrent=last+1, frameTotal=len(times), residualCalls=image_evaluations+cache_hits))
        except TimeoutError:
            reports.append(dict(first=first, last=last, status='time_limit_kept_selected_path'))
    return output, reports


def estimate_path(rows, tracks, features, model, evidence, *, support=None, config=None, check=None, alternate_hands=None, progress=None):
    cfg = {**DEFAULTS, **(config or {})}; check = check or (lambda: None); start = time.monotonic()
    if cfg['exact_geometry_cache'] and isinstance(model, CupModel):
        model = ExactGeometryCache(model)
    times = np.asarray([float(r['time_s']) for r in rows]); n = len(rows)
    if n < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0) or len(features) != n:
        raise ValueError('Need matching increasing source frames')
    for name, track in tracks.items():
        if len(track) != n or any(abs(float(r['time_s'])-times[i]) > 1e-6 for i, r in enumerate(track)):
            raise ValueError('Cross-frame trajectory candidate: ' + name)
    contacts = contact_evidence(evidence, n, cfg); hands = hand_evidence(evidence, n, cfg)
    from parallel_visual_fits import ParallelVisualFits
    base_model = model.model if isinstance(model, ExactGeometryCache) else model
    with ParallelVisualFits(base_model, features, workers=cfg['visual_fit_workers'], geometry_cache=isinstance(model, ExactGeometryCache)) as parallel:
        regenerated, refit_report = refit_separated_observations(rows, tracks, features, model, support, cfg, check, contacts, hands, progress, parallel)
        refit_report['parallel_runtime'] = parallel.report()
    tracks = {**tracks, **regenerated}
    if alternate_hands is not None and len(alternate_hands) != n:
        raise ValueError('Alternate hand candidates do not match source frames')
    if progress: progress(dict(stage='v6_candidate_path', frameCurrent=0, frameTotal=n))
    pools = build_candidates(times, tracks, features, model, contacts, hands, cfg, check, alternate_hands)
    chosen = choose_path(times, pools, contacts, hands, cfg)
    refined, reports = refine_path(times, chosen, features, hands, model, support, cfg, check, progress)
    output = []
    for i, (selection, point) in enumerate(zip(chosen, refined)):
        state = selection['state']; candidate = state['candidate'] if state else None
        allowed = bool(rows[i]['camera'].get('valid')) and point is not None
        if allowed:
            camera = rows[i]['camera']
            allowed = all(model.projection_possible(*point, dict(eye=eye,
                R=np.asarray(camera['R_cam_from_reference']),
                t=np.asarray(camera['t_cam_from_reference_m']))) for eye in (0, 1))
        score = score_pose(model, dict(center_reference_m=point[0], axis_reference=point[1]), features[i], cfg) if allowed else None
        if score is not None and score['rejection'] == 'current_image_conflict':
            allowed = False
        visible = score['visual_supported'] if score else False
        output.append(dict(index=i, frame_index=i, time_s=float(times[i]), valid=allowed,
            center_reference_m=point[0].tolist() if allowed else None,
            axis_reference=point[1].tolist() if allowed else None,
            mode='offline_mode_path_visual_candidate' if allowed and visible else 'offline_mode_path_contact_prediction' if allowed else 'unknown',
            contact_mode_hypothesis=state['mode'] if allowed else 'unknown',
            contact_state='pressure_unknown' if not contacts[i]['known'] else 'opposed_contact_candidate' if contacts[i]['opposed'] else 'no_opposed_contact_evidence',
            pressure_observed=contacts[i]['known'], tag_measured=hands[i] is not None,
            visual_update_accepted=False, visual_rejection_reason=score.get('rejection') if score else 'no_selected_supported_path',
            visual_metrics=score['views'] if score else [],
            candidate_source=candidate['source'] if candidate else None,
            attachment_anchor_index=candidate.get('anchor_index') if candidate else None,
            candidate_count=selection['candidate_count'], min_marginal_gap=selection['min_marginal_gap'],
            uncertainty_semantics='uncalibrated_path_gap_not_probability_or_metric_accuracy',
            conditional_prediction=bool(candidate and candidate['conditional_prediction']),
            pose_valid_for_retargeting=False, geometry_qualified=False, axial_yaw_observable=False,
            uses_future_observations=True, source_sdk_modified=False,
            fusion_decision='sequence_mode_path', identity_status='automatic_target_candidate'))
    from anchored_contact_tracker import apply_to_path
    output, attachment_report = apply_to_path(rows, output, pools, features, model, contacts, hands, check)
    for row in output:
        if row['valid']:
            score = score_pose(model, row, features[row['index']], cfg)
            row['visual_metrics'] = score['views'] if score else []
    return dict(frames=output, candidate_pools=pools, provenance=dict(algorithm='offline-contact-mode-path-v1',
                config=cfg, mode_counts=dict(Counter(r['contact_mode_hypothesis'] for r in output)),
                refinement=reports, elapsed_seconds=time.monotonic()-start,
                visual_regeneration=refit_report,
                anchored_contact=attachment_report,
                hand_source='same_frame_recorded_marker_not_anatomical_wrist_truth',
                sparse_depth_semantics='fixed_shape_stereo_projection_no_new_measured_depth',
                hand_calibration_optimized=False, source_sdk_modified=False,
                qualified_for_precise_retargeting=False, scores_are_probabilities=False))
