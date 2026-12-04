"""Keep a bounded, current-run world-frame object memory through no-contact occlusion."""
import math

import numpy as np

from v7_candidate_sequence import motion_audit, point
from v7_joint_attachment import _as_row, _axis_angle, _checked_stereo_contour, _direct_visual
from v7_joint_attachment import _memory_motion, _unit, _verified_visual_depth

VERSION = 'v7-stationary-memory-v1'
CONFIG = dict(anchor_window_s=.45, anchor_max_age_s=.18, min_anchor_span_s=.08,
              anchor_min_frames=3, anchor_distance_m=.025, anchor_axis_rad=.30,
              memory_seconds=1.05, max_exposure_gap_s=.12, relocation_distance_m=.08,
              relocation_frames=3, relocation_step_m=.06, disjoint_mask_distance_px=30.)


def _no_grasp(row, sensor):
    status = sensor['contacts'][int(row['index'])]
    return status['known'] and not status['opposed']


def _stationary_anchor(rows, first, sensor, check_visual, *, require_latest=False):
    t = rows[first]['time_s']
    samples = []
    for j in range(first-1, -1, -1):
        row = rows[j]
        if t-row['time_s'] > CONFIG['anchor_window_s'] or not _no_grasp(row, sensor):
            break
        if _direct_visual(row) and _verified_visual_depth(check_visual(j)):
            samples.append((j,point(row)))
    if require_latest and samples:
        latest = samples[0][1]
        for offset, (_, sample) in enumerate(samples):
            if (np.linalg.norm(sample[0]-latest[0]) > CONFIG['anchor_distance_m']
                    or _axis_angle(sample[1],latest[1]) > CONFIG['anchor_axis_rad']):
                samples = samples[:offset]
                break
    groups = [[(j,p) for j,p in samples
               if np.linalg.norm(p[0]-base[0]) <= CONFIG['anchor_distance_m']
               and _axis_angle(p[1],base[1]) <= CONFIG['anchor_axis_rad']]
              for _,base in samples]
    eligible = [group for group in groups if len(group) >= CONFIG['anchor_min_frames']
                and t-rows[group[0][0]]['time_s'] <= CONFIG['anchor_max_age_s']
                and rows[group[0][0]]['time_s']-rows[group[-1][0]]['time_s'] >= CONFIG['min_anchor_span_s']]
    if not eligible:
        return None, []
    recent = max(eligible, key=lambda group: (len(group), group[0][0]))
    centers, axes = zip(*(pose for _,pose in recent))
    center, axis = np.median(centers, axis=0), _unit(np.mean(axes, axis=0))
    anchors = [j for j,pose in recent if np.linalg.norm(pose[0]-center) <= CONFIG['anchor_distance_m']
               and _axis_angle(pose[1],axis) <= CONFIG['anchor_axis_rad']]
    if (len(anchors) < CONFIG['anchor_min_frames']
            or t-rows[anchors[0]]['time_s'] > CONFIG['anchor_max_age_s']
            or rows[anchors[0]]['time_s']-rows[anchors[-1]]['time_s'] < CONFIG['min_anchor_span_s']):
        return None, []
    return (center,axis), sorted(anchors)


def _confirmed_relocation(rows, start, sensor, check_visual):
    end = start + CONFIG['relocation_frames']
    if end > len(rows):
        return False
    previous = None
    for j in range(start,end):
        row = rows[j]
        if (not _no_grasp(row,sensor) or not _direct_visual(row)
                or j>start and row['time_s']-rows[j-1]['time_s']>CONFIG['max_exposure_gap_s']):
            return False
        evidence = check_visual(j)
        if not (_verified_visual_depth(evidence) or _checked_stereo_contour(evidence)):
            return False
        pose = point(row)
        if previous is not None and (np.linalg.norm(pose[0]-previous[0])>CONFIG['relocation_step_m']
                                     or _axis_angle(pose[1],previous[1])>CONFIG['anchor_axis_rad']):
            return False
        previous = pose
    return True


def _stationary_image_evidence(check):
    depth = check.get('stereo_depth_check') or {}
    if depth.get('gross_conflict') or check.get('reason') in {'strict_stereo_depth_conflict','projection_unavailable'}:
        return None
    status = check.get('status')
    if status in {'supported','unknown'}:
        return status
    # A geometrically separate mask with unverified depth/identity may belong to another
    # region of the image. It cannot confirm relocation or contradict the hidden target.
    if status != 'conflict' or depth.get('status')!='unknown' or depth.get('gross_conflict') is not False:
        return None
    views = check.get('visual_metrics') or {}
    if not isinstance(views, dict):
        return None
    for side in ('left','right'):
        holdout = views.get(side,{}).get('holdout',{})
        distance = holdout.get('foreground_outside_median_px')
        overlap = holdout.get('foreground_within_4px_fraction')
        if not (isinstance(distance,(int,float)) and math.isfinite(distance)
                and distance>=CONFIG['disjoint_mask_distance_px']
                and isinstance(overlap,(int,float)) and 0.<=overlap<=.10):
            return None
    return 'unconfirmed_disjoint_masks'


def _unconfirmed(row):
    return dict(row, valid=False, center_reference_m=None, axis_reference=None,
                visual_update_accepted=False, conditional_prediction=False, mode='unknown',
                candidate_source=None, uses_future_observations=True,
                visual_rejection_reason='unconfirmed_relocation_from_stationary_memory',
                tracking_quality_state='unconfirmed_target_identity',
                confidence=dict(score=0.,grade='unknown',calibrated=False,is_probability=False))


def _longest_motion_span(rows, proposals, pose, clock):
    for length in range(len(proposals),0,-1):
        for first in range(len(proposals)-length+1):
            selected = {j:pose for j in proposals[first:first+length]}
            if _memory_motion(rows,selected,clock):
                return selected
    return {}


def recover_stationary_memory(rows, sensor, check_pose, *, grid_clock):
    """Preserve identity across brief visual occlusion without copying any other track."""
    windows = []
    if sensor is None:
        return dict(version=VERSION, config=CONFIG, windows=windows, recovered_exposures=0)
    verified = {}
    def check_visual(j):
        if j not in verified:
            verified[j] = check_pose(rows[j])
        return verified[j]
    i = 0
    while i < len(rows):
        first = i
        i += 1
        if rows[first]['valid'] or not _no_grasp(rows[first],sensor):
            continue
        pose, anchors = _stationary_anchor(rows,first,sensor,check_visual)
        if pose is None:
            continue
        last_anchor_time = rows[anchors[-1]]['time_s']
        trial = list(rows)
        displaced, proposals, checks, image_states, vetoed = [], [], {}, {}, []
        for j in range(first,len(rows)):
            row = rows[j]
            if (not _no_grasp(row,sensor) or row['time_s']-last_anchor_time>CONFIG['memory_seconds']
                    or j>0 and row['time_s']-rows[j-1]['time_s']>CONFIG['max_exposure_gap_s']):
                break
            if row['valid']:
                found = point(row)
                if (found is None or row.get('hand_attachment_used')
                        or np.linalg.norm(pose[0]-found[0])<CONFIG['relocation_distance_m']
                        or _confirmed_relocation(rows,j,sensor,check_visual)):
                    break
                trial[j] = _unconfirmed(row)
                displaced.append(j)
            if row.get('camera',{}).get('valid') is True:
                check = check_pose(_as_row(row,pose))
                kind = _stationary_image_evidence(check)
                if kind is None:
                    vetoed.append(rows[j]['index'])
                else:
                    proposals.append(j);checks[j]=check;image_states[j]=kind
            i = j+1
        chosen = _longest_motion_span(trial,proposals,pose,grid_clock)
        if not chosen:
            continue
        anchor_indices = [rows[j]['index'] for j in anchors]
        anchor_score = min(float(rows[j]['confidence']['score']) for j in anchors)
        for j in chosen:
            row = _as_row(trial[j],pose)
            age = row['time_s']-last_anchor_time
            score = min(.25, .5*anchor_score) * (1.-.5*age/CONFIG['memory_seconds'])
            row.update(mode='v7_stationary_memory_prediction', candidate_source='same_run_multiview_stationary_memory',
                       conditional_prediction=True, visual_update_accepted=False,
                       visual_rejection_reason='current_target_not_reconfirmed',
                       uses_future_observations=True, new_human_observation=False,
                       conditional_visual_check=checks[j], memory_image_evidence=image_states[j],
                       tracking_quality_state='conditional_stationary_memory',
                       memory_anchor_indices=anchor_indices, contact_mode_hypothesis='object_memory_hypothesis',
                       hand_attachment_used=False, pose_valid_for_retargeting=False, geometry_qualified=False,
                       uncertainty_semantics='previous_stable_multiview_pose_under_occlusion_not_measured_pose',
                       confidence=dict(score=score,grade='conditional',calibrated=False,is_probability=False))
            trial[j] = row
        if any(not check['passed'] for check in motion_audit(trial)):
            continue
        rows[:] = trial
        windows.append(dict(anchor_indices=anchor_indices, first=rows[first]['index'],
                            recovered_indices=[rows[j]['index'] for j in chosen], image_veto_indices=vetoed,
                            unconfirmed_relocation_indices=[rows[j]['index'] for j in displaced]))
    return dict(version=VERSION, config=CONFIG, windows=windows,
                recovered_exposures=sum(len(w['recovered_indices']) for w in windows))


PRECONTACT_VERSION = 'v7-precontact-stationary-v5'
PRECONTACT = dict(max_seconds=2., max_blind_seconds=.18,
                  max_anchor_depth_mm=12., min_anchor_depth_support=.50, max_anchor_center_span_m=.012,
                  min_visible_rim_points=12, min_rim_edge_fraction=.65,
                  min_visible_mask_fraction=.55, min_local_depth_support=.50,
                  min_occlusion_matches=60, min_foreground_margin_m=.035,
                  max_foreground_hand_offset_m=.20, min_occluder_match_fraction=.50,
                  min_occluder_rim_fraction=.20)


def precontact_image_support(model, row, eyes, pose):
    """Test the remembered projection against current imagery near the target."""
    import cv2
    from ego_capture.hand_openxr_tracking import project_points

    camera = row.get('camera') or {}
    if (not camera.get('valid') or len(eyes) != 2
            or abs(int(eyes[0]['device_ns']) - int(eyes[1]['device_ns'])) > 5_000_000):
        return []
    rotation = np.asarray(camera['R_cam_from_reference'])
    translation = np.asarray(camera['t_cam_from_reference_m'])
    estimates = []
    center, axis = pose
    for ob in eyes:
        eye = int(ob['eye'])
        feature = dict(eye=eye, R=rotation, t=translation)
        if not model.projection_possible(center, axis, feature):
            return []
        image = cv2.imread(str(ob['source_image']), cv2.IMREAD_GRAYSCALE)
        if image is None:
            return []
        polygon = np.rint(model.polygon(center, axis, feature)).astype(np.int32)
        rim = model.camera_points(center, axis, feature)[32:]
        pixels = np.rint(project_points(rim, model.cams[eye])).astype(np.int32)
        left, top = np.maximum(0, np.minimum(polygon.min(0), pixels.min(0)) - 5)
        right, bottom = np.minimum(image.shape[::-1], np.maximum(polygon.max(0), pixels.max(0)) + 6)
        if (right <= left or bottom <= top or np.any(pixels < (left, top))
                or np.any(pixels >= (right, bottom))):
            return []
        region = np.s_[top:bottom, left:right]
        crop = image[region]
        polygon = polygon - (left, top)
        x, y = (pixels - (left, top)).T
        projected = cv2.fillConvexPoly(np.zeros(crop.shape, np.uint8), polygon, 1) > 0
        if not projected.any():
            return []
        hidden = np.zeros(crop.shape, bool)
        for key in ('occluder_path', 'marker_exclusion_path'):
            path = ob.get(key)
            mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path else None
            if mask is not None:
                hidden |= mask[region] > 0
        foreground_path = ob.get('mask_path')
        foreground = cv2.imread(str(foreground_path), cv2.IMREAD_GRAYSCALE) if foreground_path else None
        visible = projected & ~hidden
        rim_visible = ~hidden[y, x]
        distance = cv2.distanceTransform(np.uint8(cv2.Canny(crop, 45, 110) == 0), cv2.DIST_L2, 3)
        aligned = (distance[y, x] <= 2.5) & rim_visible
        estimates.append(dict(eye=eye, visible_rim_points=int(rim_visible.sum()),
            rim_edge_match=float(aligned.sum()/max(1, rim_visible.sum())),
            projected_visible_fraction=float(visible.sum()/projected.sum()),
            visible_mask_support=float(np.count_nonzero((foreground[region] > 0) & visible)
                / max(1, visible.sum())) if foreground is not None else 0.))
    return estimates


def stereo_source_disparities(stereo, eyes):
    """Compute raw stereo once per exposure, independent of any cup hypothesis."""
    import cv2

    eyes = sorted(eyes, key=lambda eye: eye['eye'])
    if ([eye['eye'] for eye in eyes] != [0, 1]
            or abs(int(eyes[0]['device_ns']) - int(eyes[1]['device_ns'])) > 5_000_000):
        return None
    images = []
    for eye, observation in enumerate(eyes):
        gray = cv2.imread(str(observation['source_image']), cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.shape[::-1] != stereo.size:
            return None
        images.append(cv2.remap(gray, *stereo.maps[eye], cv2.INTER_LINEAR))
    return stereo.left.compute(*images), stereo.right.compute(*images[::-1])


def stereo_hand_occlusion(stereo, row, eyes, pose, hand, *, disparities=None):
    """Look for independently matched foreground in front of the remembered rim."""
    import cv2
    from ego_capture.hand_openxr_tracking import project_points

    camera = row.get('camera') or {}
    eyes = sorted(eyes, key=lambda eye: eye['eye'])
    if (not camera.get('valid') or [eye['eye'] for eye in eyes] != [0, 1]
            or abs(int(eyes[0]['device_ns']) - int(eyes[1]['device_ns'])) > 5_000_000):
        return None
    model = stereo.model
    rotation = np.asarray(camera['R_cam_from_reference'])
    translation = np.asarray(camera['t_cam_from_reference_m'])
    center, axis = pose
    if disparities is None:
        disparities = stereo_source_disparities(stereo, eyes)
    if disparities is None:
        return None
    dl, dr = disparities
    regions = []
    for eye in range(2):
        feature = dict(eye=eye, R=rotation, t=translation)
        if not model.projection_possible(center, axis, feature):
            return None
        rim = model.camera_points(center, axis, feature)[32:]
        rim_px = np.rint(project_points(rim, model.cams[eye])).astype(np.int32)
        mask = cv2.fillConvexPoly(np.zeros(dl.shape, np.uint8), cv2.convexHull(rim_px), 1)
        regions.append(cv2.remap(mask, *stereo.maps[eye], cv2.INTER_NEAREST) > 0)
    y, x = np.nonzero(regions[0])
    if len(x) < PRECONTACT['min_occlusion_matches']:
        return None
    left = dl[y, x].astype(np.float32) / 16.
    xr = np.rint(x-left).astype(np.int32)
    inside = (xr >= 0) & (xr < dr.shape[1])
    xr = np.clip(xr, 0, dr.shape[1]-1)
    right = dr[y,xr].astype(np.float32) / 16.
    matched = inside & (left*stereo.sign > 0) & regions[1][y,xr] & (np.abs(left+right) <= 1.)
    coords = np.column_stack((x[matched], y[matched], left[matched])).astype(np.float32)
    if len(coords) < PRECONTACT['min_occlusion_matches']:
        return None
    points = cv2.perspectiveTransform(coords[:, None, :], stereo.Q)[:, 0, :]
    valid = np.isfinite(points).all(1) & (points[:,2] > .15) & (points[:,2] < 1.5)
    world = (points[valid] @ stereo.R0 - translation) @ rotation
    origin = -rotation.T @ translation
    rays = world-origin
    # A rim-plane intersection per viewing ray avoids equating the entire
    # image footprint with one depth on an oblique projection.
    with np.errstate(divide='ignore',invalid='ignore'):
        rim_center = center + model.height*.5*axis
        scale = ((rim_center-origin) @ axis) / (rays @ axis)
    front_margin = (scale-1.) * np.linalg.norm(rays, axis=1)
    occluder = (np.isfinite(front_margin) & (front_margin >= PRECONTACT['min_foreground_margin_m'])
                & (np.linalg.norm(world-hand[1], axis=1) <= PRECONTACT['max_foreground_hand_offset_m']))
    count = int(np.count_nonzero(occluder))
    matched_fraction = count/max(1,len(world))
    rim_fraction = count/len(x)
    return dict(status='supported' if count >= PRECONTACT['min_occlusion_matches']
                and matched_fraction >= PRECONTACT['min_occluder_match_fraction']
                and rim_fraction >= PRECONTACT['min_occluder_rim_fraction'] else 'weak',
                matched_pixels=len(world), closer_hand_near_pixels=count,
                closer_match_fraction=matched_fraction, projected_rim_fraction=rim_fraction,
                independent_ground_truth=False)


def _strong_pose_depth(check):
    depth = check.get('stereo_depth_check') or {}
    return (_verified_visual_depth(check)
            and depth.get('weighted_median_mm', float('inf')) <= PRECONTACT['max_anchor_depth_mm']
            and depth.get('weighted_within_12mm', 0.) >= PRECONTACT['min_anchor_depth_support'])


def _bilateral_precontact(evidence, check):
    if len(evidence) != 2:
        return False
    rim = all(e['visible_rim_points'] >= PRECONTACT['min_visible_rim_points']
              and e['rim_edge_match'] >= PRECONTACT['min_rim_edge_fraction'] for e in evidence)
    masks = all(e['visible_mask_support'] >= PRECONTACT['min_visible_mask_fraction'] for e in evidence)
    depth = check.get('stereo_depth_check') or {}
    local_depth = (depth.get('status') == 'screened' and depth.get('gross_conflict') is False
                   and depth.get('weighted_within_12mm', 0.) >= PRECONTACT['min_local_depth_support'])
    return rim and (masks or local_depth)


def recover_precontact_memory(rows, sensor, check_pose, check_projection, *, grid_clock, check_occlusion=None):
    """Track a single supported world pose while tactile evidence remains quiet."""
    windows = []
    if sensor is None:
        return dict(version=PRECONTACT_VERSION, config=PRECONTACT, windows=windows, recovered_exposures=0)
    pressure = sensor['raw']['finger_delta_counts']
    # The sensor's own hysteresis band distinguishes a rising load from a held offset.
    rise_limit = np.maximum(1., sensor['raw']['primary_on_counts'] - sensor['raw']['primary_off_counts'])
    verified = {}

    def check_visual(j):
        if j not in verified:
            result = check_pose(rows[j])
            verified[j] = result if _strong_pose_depth(result) else {}
        return verified[j]

    first = 1
    next_start = 0
    while first < len(rows):
        if not _no_grasp(rows[first], sensor):
            next_start = first + 1
            first += 1
            continue
        pose, anchors = _stationary_anchor(rows, first, sensor, check_visual, require_latest=True)
        if pose is None or anchors[0] < next_start:
            first += 1
            continue
        centers = np.array([point(rows[k])[0] for k in anchors])
        if np.linalg.norm(centers[:, None] - centers[None, :], axis=2).max() > PRECONTACT['max_anchor_center_span_m']:
            first += 1
            continue
        last_confirmed = rows[anchors[-1]]['time_s']
        pressure_baseline = np.median([pressure[rows[k]['index']] for k in anchors], axis=0)

        def quiet(j):
            row = rows[j]
            return (_no_grasp(row, sensor)
                    and not np.any(pressure[row['index']] - pressure_baseline >= rise_limit))

        start = anchors[0]
        if not all(quiet(k) for k in range(start, first)):
            first += 1
            continue
        trial, observations, discarded = list(rows), {}, []
        checks = {}

        def fixed_evidence(j):
            if j not in checks:
                row = rows[j]
                checked = check_pose(_as_row(row, pose))
                projection = check_projection(row, pose)
                depth_conflict = bool((checked.get('stereo_depth_check') or {}).get('gross_conflict'))
                supported = (_strong_pose_depth(checked)
                             or (_bilateral_precontact(projection, checked) and not depth_conflict))
                checks[j] = (checked, projection, supported, depth_conflict)
            return checks[j]

        stop = 'end_of_source'
        for j in range(start, len(rows)):
            row = rows[j]
            index, t = row['index'], row['time_s']
            if not quiet(j):
                stop = 'fresh_contact_or_rising_pressure'
                break
            if (t-last_confirmed > PRECONTACT['max_seconds']
                    or j>start and t-rows[j-1]['time_s'] > CONFIG['max_exposure_gap_s']):
                stop = 'time_or_source_gap'
                break
            if not row.get('camera', {}).get('valid'):
                if row.get('valid'):
                    trial[j] = _unconfirmed(row)
                    discarded.append(j)
                continue
            checked, projection, supported, depth_conflict = fixed_evidence(j)
            observed = point(row)
            near = (observed is not None and np.linalg.norm(pose[0]-observed[0]) <= CONFIG['anchor_distance_m']
                    and _axis_angle(pose[1], observed[1]) <= CONFIG['anchor_axis_rad'])
            if (j >= first and not supported and not near and _direct_visual(row) and check_visual(j)
                    and _confirmed_relocation(rows, j, sensor, check_visual)):
                relocation = range(j, j+CONFIG['relocation_frames'])
                if all(quiet(k) and not fixed_evidence(k)[2] and
                       (np.linalg.norm(pose[0]-point(rows[k])[0]) > CONFIG['anchor_distance_m']
                        or _axis_angle(pose[1], point(rows[k])[1]) > CONFIG['anchor_axis_rad'])
                       for k in relocation):
                    stop = 'confirmed_visual_relocation'
                    break
            occlusion = None
            hand = sensor['hands'][index]
            if (not supported and check_occlusion is not None and hand is not None
                    and np.linalg.norm(hand[1]-pose[0]) <= .30):
                occlusion = check_occlusion(row, pose, hand)
            occluded = bool(occlusion and occlusion['status']=='supported')
            if supported or occluded:
                last_confirmed = max(last_confirmed, t)
            if supported or occluded or (not depth_conflict and t-last_confirmed <= PRECONTACT['max_blind_seconds']):
                observations[j] = (checked, projection, supported, occlusion, last_confirmed)
            if row.get('valid') and j not in observations:
                # An isolated conflicting fit cannot serve as a motion boundary or revive a hidden target.
                trial[j] = _unconfirmed(row)
                discarded.append(j)
        else:
            j = len(rows)

        chosen = {k: pose for k in observations}
        handoff_discarded = []
        if chosen and not _memory_motion(trial, chosen, grid_clock):
            last = next(reversed(observations))
            _, _, supported, occlusion, _ = observations[last]
            handoff = (stop == 'fresh_contact_or_rising_pressure' and
                       rows[j]['time_s'] - rows[last]['time_s'] <= CONFIG['max_exposure_gap_s'] and
                       (supported or (occlusion and occlusion['status'] == 'supported')))
            if handoff:
                # A stale stereo fit at pickup cannot veto a supported stationary interval.
                # Retain the earliest contact-side fit that can join it under both motion audits.
                boundary = list(trial)
                removed = []
                for k in range(j, len(rows)):
                    if (rows[k]['time_s']-rows[j]['time_s'] > CONFIG['memory_seconds'] or
                            k > j and rows[k]['time_s']-rows[k-1]['time_s'] > CONFIG['max_exposure_gap_s'] or
                            quiet(k)):
                        break
                    if not boundary[k].get('valid'):
                        continue
                    boundary[k] = _unconfirmed(rows[k])
                    boundary[k]['visual_rejection_reason'] = 'incompatible_with_stationary_pickup_boundary'
                    removed.append(k)
                    if _memory_motion(boundary, chosen, grid_clock):
                        trial = boundary
                        handoff_discarded = removed
                        break
            if not handoff_discarded:
                chosen = _longest_motion_span(trial, list(observations), pose, grid_clock)
        if chosen:
            anchor_indices = [rows[k]['index'] for k in anchors]
            for k in chosen:
                row = _as_row(rows[k], pose)
                checked, projection, supported, occlusion, confirmed = observations[k]
                row.update(mode='v7_stationary_memory_prediction', candidate_source='precontact_world_pose_memory',
                    conditional_prediction=True, visual_update_accepted=False, uses_future_observations=True,
                    new_human_observation=False, hand_attachment_used=False, pose_valid_for_retargeting=False,
                    geometry_qualified=False, contact_mode_hypothesis='stationary_while_pressure_gate_quiet',
                    visual_rejection_reason='stationary_pose_conditioned_on_visual_and_tactile_evidence',
                    tracking_quality_state='conditional_stationary_memory', memory_anchor_indices=anchor_indices,
                    stereo_depth_check=checked.get('stereo_depth_check'), precontact_stationary=True,
                    precontact_visual_support=projection, precontact_projection_corroborated=supported,
                    precontact_hand_occlusion=occlusion, precontact_last_confirmation_s=confirmed,
                    conditional_visual_check=checked, uncertainty_semantics='stationary_world_pose_hypothesis_before_contact',
                    confidence=dict(score=.25 if supported else .15,grade='conditional',
                                    calibrated=False,is_probability=False))
                trial[k] = row
            rows[:] = trial
        windows.append(dict(first_index=rows[start]['index'],
                            anchor_indices=[rows[k]['index'] for k in anchors],
                            proposed_indices=[rows[k]['index'] for k in observations],
                            recovered_indices=[rows[k]['index'] for k in chosen],
                            unconfirmed_relocation_indices=[rows[k]['index'] for k in discarded] if chosen else [],
                            pickup_boundary_rejected_indices=[rows[k]['index'] for k in handoff_discarded],
                            stopped_at=rows[j]['index'] if j < len(rows) else None, stop_reason=stop))
        next_start = j
        first = max(first+1, j)
    return dict(version=PRECONTACT_VERSION, config=PRECONTACT, windows=windows,
                recovered_exposures=sum(len(w['recovered_indices']) for w in windows))
