"""Share V6's visible cup-body and rim observations with V7."""
import numpy as np

from anchored_contact_tracker import DEFAULTS as STEREO_LIMITS, stereo_candidates
from object_observation_separation import observe_visible_rims, separate_attached_supports, separated_features
from sequence_contact_tracker import DEFAULTS as IMAGE_LIMITS, score_pose
from shared_v2_pilot import multiaxis_seeds
from v7_visual_candidates import _calibration, _stereo_seed
from visual_pose_multistart import fit_visual_frame


def prepare(model, row, eyes, support):
    """Keep the artificial cup/support cut outside all image residuals."""
    camera = row.get('camera') or {}
    eyes = sorted(eyes, key=lambda eye: eye['eye'])
    if (not support or not camera.get('valid') or [eye['eye'] for eye in eyes] != [0, 1]
            or not all(eye.get('valid') and eye.get('mask_path') for eye in eyes)
            or abs(int(eyes[0]['device_ns']) - int(eyes[1]['device_ns'])) > 5_000_000):
        return [], None
    rotation = np.asarray(camera['R_cam_from_reference'], float)
    translation = np.asarray(camera['t_cam_from_reference_m'], float)
    views = [[dict(eye=eye['eye'], R=rotation, t=translation, source=eye) for eye in eyes]]
    views, _ = separated_features([row], views, model)
    views, split = separate_attached_supports([row], views, model, support)
    if len(split['frames']) != 2:
        return [], None
    views, rims = observe_visible_rims(views)
    if len(rims['frames']) != 2:
        return [], None
    features = sorted(views[0], key=lambda feature: feature['eye'])
    cutoffs = []
    for feature in features:
        direction = -np.asarray(feature['support_separation']['axis_up_px'])
        y, x = np.nonzero(feature['mask'])
        cutoff = float(np.max(x * direction[0] + y * direction[1]))
        cutoffs.append(dict(eye=feature['eye'], direction=direction.tolist(), max_projection_px=cutoff))
    return features, dict(method='bilateral_cup_support_separation_and_image_rims',
                          support=split['frames'], rims=rims['frames'], cutoffs=cutoffs,
                          independent_ground_truth=False)


def evaluate(model, pose, features):
    """Use the same bilateral edge, containment and rim gates as V6."""
    center, axis = pose
    candidate = dict(center_reference_m=center, axis_reference=axis)
    result = score_pose(model, candidate, features, IMAGE_LIMITS)
    if result is None:
        return dict(accepted=False, views=[], cost=1e6, rejection_reason='projection_unavailable')
    views = result['views']
    usable = (result['visual_supported'] and
              all(view['rim_rms_px'] is not None and view['rim_rms_px'] <= 2.5 for view in views)
              and bool(stereo_candidates([dict(candidate, visual_supported=True,
                         per_view=views, emission_cost=result['cost'])], features, model, STEREO_LIMITS)))
    # Average observed edge error in pixels so V7's motion cost sees its usual scale.
    cost = float(np.mean([v['exposed_edge_rms_px'] + v['rim_rms_px'] for v in views])) if usable else 1e6
    return dict(accepted=usable, cost=cost, views=views,
                rejection_reason=None if usable else 'bilateral_cup_rim_or_visible_edge_conflict')


def fit(model, row, eyes, support):
    features, evidence = prepare(model, row, eyes, support)
    if not features:
        return [], None
    seeds = multiaxis_seeds(model, features[0], None, support)[:2]
    calibration, reason = _calibration(model)
    if reason is None:
        rim_features = [dict(f, samples={'train': {'foreground': f['rim_pixels']}}) for f in features]
        rim_center, triangulation = _stereo_seed(rim_features, calibration)
        if rim_center is not None:
            evidence['rim_triangulation'] = triangulation
            for seed in seeds:
                seed['center'] = rim_center - seed['axis'] * model.height / 2.
    fitted = fit_visual_frame(model, features, seeds, max_starts=2, max_nfev=32, max_rms_px=8.)
    candidates = []
    for solved in fitted['candidates']:
        if not solved.get('eligible'):
            continue
        pose = tuple(np.asarray(solved[key]) for key in ('center_reference_m', 'axis_reference'))
        evaluation = evaluate(model, pose, features)
        if evaluation['accepted']:
            candidates.append(dict(evaluation, point=pose, preaccept=True,
                candidate_id='cup-rim:' + solved['seed'], source='source_cup_body_and_bilateral_rim',
                fit_eye='both', initialization_source='same_exposure_rims_or_fixed_geometry',
                cup_support_separated=True, rejection_causes=[], optimizer_status=solved))
    # Either both eyes support the separated cup, or the caller uses the existing detector.
    return sorted(candidates, key=lambda candidate: candidate['cost']), evidence


def filter_depth(context, evidence):
    """Exclude points in the attached support before applying the existing depth veto."""
    if context.get('status') != 'usable':
        return context
    weights = context['weights'].copy()
    for cut, uv in zip(evidence['cutoffs'], context['uv']):
        weights *= (uv @ np.asarray(cut['direction'])) <= cut['max_projection_px'] + .5
    return dict(context, weights=weights)

