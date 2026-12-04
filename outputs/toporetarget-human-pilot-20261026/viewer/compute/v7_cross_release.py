"""Recover a terminal grasp outage bracketed by pickup and post-release stereo."""

import numpy as np
from scipy.optimize import least_squares

from v7_bracketed_grasp import _fit_centers, _motion_safe
from v7_bracketed_release import CONFIG as RELEASE, _release_continuous
from v7_candidate_sequence import point
from v7_grasp_fit import fit_attachment
from v7_forward_grasp import CONFIG as GRASP, _release_end, _release_image_evidence
from v7_joint_attachment import (CONFIG as JOINT, MEMORY_LIMITS, _as_row, _axis_angle,
                                 _basis, _contact_hand, _direct_visual, _memory_motion, _slerp, _smooth_memory,
                                 _unit, _verified_visual_depth)
from v7_stationary_memory import CONFIG as STATIONARY, _stationary_image_evidence, _strong_pose_depth
from v7_visual_candidates import _residual_for_feature, _summary, _target_mask_bound

VERSION = 'v7-cross-release-phase-separated-v4'
SUPPORT_GAP_S = .20
MAX_VISUAL_SAMPLES = 15
LOCAL_WINDOW = dict(seconds=.62, stride_s=.24, min_exposures=6, train_exposures=9,
                    max_center_m=.025, max_axis_rad=.35, min_mean_improvement_px=.12,
                    max_frame_regression_px=.6)


def _return_anchor(rows, sensor, last, check_pose):
    """Confirm the return of a single model pose using separate exposures."""
    end = _release_end(rows, last + 1, sensor)
    supported = [j for j in range(last+1,end) if rows[j]['valid'] and rows[j].get('supported_release')
                 and rows[j]['time_s']-rows[last]['time_s']>=.30]
    if len(supported)>=2 and _release_continuous(rows,sensor,last,supported[1]):
        # This pose has already been fitted and validated on distinct stereo
        # exposures in the released phase. It is a world-pose anchor only.
        return tuple(supported[:2])
    for j in range(last + 1, end):
        row = rows[j]
        if not _direct_visual(row):
            continue
        if not _release_continuous(rows, sensor, last, j):
            break
        if not _strong_pose_depth(check_pose(row)):
            # Do not cross an existing direct pose or conflate two tracks.
            break
        center, axis = point(row)
        for k in range(j + 1, end):
            nxt = rows[k]
            if (nxt['time_s'] - row['time_s'] > RELEASE['confirm_span_s']
                    or not _release_continuous(rows, sensor, last, k)):
                break
            if not _direct_visual(nxt):
                continue
            other_center, other_axis = point(nxt)
            if (np.linalg.norm(other_center - center) <= RELEASE['max_position_difference_m']
                    and _axis_angle(other_axis, axis) <= RELEASE['max_axis_difference_rad']
                    and _strong_pose_depth(check_pose(nxt))):
                return j, k
            break
        break
    return None


def _held_out_projection(model, pose, features):
    for feature in features:
        holdout = _summary(model, *pose, feature, 'holdout')
        if (holdout.get('foreground_samples', 0) >= 6
                and holdout['foreground_within_4px_fraction'] >= .50
                and holdout['contour_median_px'] is not None
                and holdout['contour_median_px'] <= 8.):
            return dict(holdout, eye=feature['eye'])
    return None


def _window_trajectory(rows, hands, left, last, right, attachment):
    start_c,start_a=point(rows[left])
    end_c,end_a=point(rows[right])
    r0,t0=hands[left]
    local0=r0.T@(start_c-t0)
    if attachment is None:
        local,axis=r0.T@(start_c-t0),r0.T@start_a
    else:
        local,axis,_=attachment
    held={}
    for j in range(left+1,last+1):
        u=min(1.,(rows[j]['time_s']-rows[left]['time_s'])/.55)
        blend=u*u*(3.-2.*u)
        rot,tr=hands[j]
        held[j]=rot@((1.-blend)*local0+blend*local)+tr,_slerp(start_a,rot@axis,blend)
    smoothed=_smooth_memory(rows,held,list(held),[left])
    for j in held:
        if j in smoothed:
            held[j]=smoothed[j]
    held_c,held_a=held[last]
    # The final world pose can correct a released object only after contact
    # ends. Carry no rotation from this endpoint into the grip window.
    span=rows[right]['time_s']-rows[last]['time_s']
    if span<=0 or np.linalg.norm(held_c-end_c)>.10 or _axis_angle(held_a,end_a)>1.2:
        return None
    for j in range(last+1,right):
        u=(rows[j]['time_s']-rows[last]['time_s'])/span
        blend=u*u*(3.-2.*u)
        held[j]=(1.-blend)*held_c+blend*end_c,_slerp(held_a,end_a,blend)
    return held


def _image_checks(rows, poses, hands, last, model, features, check_pose, check_occlusion):
    checks, support = {}, set()
    for j, pose in poses.items():
        check = check_pose(_as_row(rows[j], pose))
        evidence = _stationary_image_evidence(check)
        if j > last and evidence is None:
            evidence = _release_image_evidence(check)
        if evidence is None or not rows[j].get('camera', {}).get('valid'):
            continue
        projection = _held_out_projection(model, pose, features[j])
        if evidence == 'supported' or projection is not None:
            support.add(j)
        elif j in hands and check_occlusion is not None:
            occlusion = check_occlusion(rows[j], pose, hands[j])
            if occlusion and occlusion.get('status') == 'supported':
                support.add(j)
                check = dict(check, held_occlusion=occlusion)
        if projection is not None:
            check = dict(check, bound_model_projection=projection)
        checks[j] = check
    return checks, support


def _refine_held_windows(rows, poses, checks, support, hands, last, model, features,
                         check_pose, check_occlusion, grid_clock):
    """Use visible contours to adjust a shared wrist-local correction within each window."""
    cfg = LOCAL_WINDOW
    original = dict(poses)
    runs = []
    for j in sorted(poses):
        projection = checks[j].get('bound_model_projection') or {}
        if (j > last or j not in hands or len(features[j]) != 1
                or _direct_visual(rows[j]) or rows[j].get('human_reported_mask_issue')
                or projection.get('visible_boundary_samples', 0) < 6):
            continue
        if (not runs or j != runs[-1][-1]+1 or
                rows[j]['time_s']-rows[runs[-1][-1]]['time_s'] > MEMORY_LIMITS['max_exposure_gap_s']):
            runs.append([])
        runs[-1].append(j)
    reports = []
    for run in runs:
        next_time = -np.inf
        for first, start in enumerate(run):
            start_time = rows[start]['time_s']
            if start_time < next_time:
                continue
            window = [j for j in run[first:] if rows[j]['time_s']-start_time <= cfg['seconds']]
            if len(window) < cfg['min_exposures']:
                break
            next_time = start_time+cfg['stride_s']
            duration = rows[window[-1]]['time_s']-start_time
            envelope = {j: np.sin(np.pi*(rows[j]['time_s']-start_time)/duration)**2 for j in window}
            active = window[1:-1]
            sample = [active[k] for k in np.linspace(0,len(active)-1,min(cfg['train_exposures'],len(active)),dtype=int)]
            mid = window[len(window)//2]
            tangent = np.column_stack(_basis(hands[mid][0].T@poses[mid][1]))
            before = np.array([checks[j]['bound_model_projection']['cost_px_equivalent'] for j in active])

            def proposal(j, delta):
                rotation = hands[j][0]
                center, axis = poses[j]
                weight = envelope[j]
                center = center + weight*cfg['max_center_m']*(rotation@delta[:3])
                axis = _unit(axis + weight*np.tan(cfg['max_axis_rad'])*(rotation@tangent@delta[3:]))
                return center, axis

            def residual(delta):
                pieces = [.24*delta]
                for j in sample:
                    values = _residual_for_feature(model, *proposal(j,delta), features[j][0])
                    pieces.append(values/np.sqrt(len(values)))
                return np.concatenate(pieces)

            fit = least_squares(residual,np.zeros(5),bounds=(-1.,1.),loss='soft_l1',max_nfev=22)
            delta = fit.x.copy()
            for section in (slice(0,3),slice(3,5)):
                delta[section] /= max(1.,np.linalg.norm(delta[section]))
            for scale in (1.,.65,.35):
                patch = {j: proposal(j,scale*delta) for j in active}
                if any(np.linalg.norm(patch[j][0]-original[j][0]) > cfg['max_center_m']
                       or _axis_angle(patch[j][1],original[j][1]) > cfg['max_axis_rad'] for j in patch):
                    continue
                holdout = [_held_out_projection(model,patch[j],features[j]) for j in active]
                if any(score is None or score.get('cost_px_equivalent') is None for score in holdout):
                    continue
                after = np.array([score['cost_px_equivalent'] for score in holdout])
                improvement = before-after
                if (improvement.mean() < cfg['min_mean_improvement_px']
                        or np.min(improvement) < -cfg['max_frame_regression_px']
                        or np.count_nonzero(improvement > 0.) <= len(active)//2):
                    continue
                if not _memory_motion(rows,poses|patch,grid_clock):
                    continue
                checked, witnessed = _image_checks(rows,patch,hands,last,model,features,check_pose,check_occlusion)
                if witnessed != set(patch):
                    continue
                poses.update(patch)
                checks.update(checked)
                support.update(witnessed)
                reports.append(dict(first_index=rows[window[0]]['index'],last_index=rows[window[-1]]['index'],
                                    refined_indices=[rows[j]['index'] for j in active],
                                    before_mean_px=float(before.mean()),after_mean_px=float(after.mean())))
                break
    return reports


def _pickup_support(row, start_time, episode, check_pose):
    if _direct_visual(row) and _verified_visual_depth(check_pose(row)):
        return 'direct_stereo'
    anchors = row.get('memory_anchor_indices') or []
    check = row.get('conditional_visual_check') or {}
    depth = check.get('stereo_depth_check') or {}
    if (row.get('valid') and row.get('precontact_stationary')
            and row.get('precontact_projection_corroborated')
            and anchors == episode.get('visual_anchor_indices')
            and len(set(anchors)) >= STATIONARY['anchor_min_frames']
            and all(index < row['index'] for index in anchors)
            and 0. < start_time - row['time_s'] <= GRASP['direct_anchor_age_s']
            and depth.get('gross_conflict') is not True):
        return 'corroborated_stationary_pose'
    return None


def recover_cross_release(rows, sensor, episodes, model, get_features, check_pose, *, candidate_banks=None, release_candidates=None,
                          grid_clock, check_occlusion=None):
    """Fill missing tail-of-grasp poses without overriding measured stereo."""
    results = dict(version=VERSION, windows=[], recovered_exposures=0)
    if sensor is None:
        return results
    locations = {row['index']: j for j, row in enumerate(rows)}
    committed=rows
    for episode in episodes:
        rows=list(committed)
        start = locations[episode['pickup_index']]
        last = locations[episode['last_grasp_index']]
        if rows[last]['valid'] or last + 1 >= len(rows):
            continue
        pickup = locations[episode['pre_pickup_pose_index']]
        left = next((j for j in range(last - 1, start - 1, -1) if rows[j]['valid']), None)
        event = dict(last_grasp_index=rows[last]['index'], recovered_indices=[])
        results['windows'].append(event)
        pickup_support = _pickup_support(rows[pickup], rows[start]['time_s'], episode, check_pose)
        if left is None or pickup_support is None:
            event['reason'] = 'pickup_pose_or_initial_grasp_support_unavailable'
            continue
        event['pickup_support'] = pickup_support
        event['pickup_evidence_indices'] = episode.get('visual_anchor_indices', [rows[pickup]['index']])
        sources = sorted(j for j,c in (release_candidates or {}).items()
                         if j>last and c.get('release_anchor_bilateral')
                         and .30<=rows[j]['time_s']-rows[last]['time_s']<=GRASP['max_release_memory_s'])
        if (len(sources)>=2 and _release_continuous(rows,sensor,last,sources[1])
                and all(not _direct_visual(rows[j]) for j in sources[:2])):
            anchors=tuple(sources[:2])
            right,confirmation=anchors
            for j in range(last+1,right):
                if rows[j]['valid'] and rows[j].get('mode')=='v7_release_memory_prediction':
                    rows[j]=dict(rows[j],valid=False,center_reference_m=None,axis_reference=None,
                                 mode='unknown',visual_rejection_reason='superseded_release_memory')
            for j in anchors:
                candidate=release_candidates[j]
                rows[j]=dict(_as_row(rows[j],point(candidate)),mode='v7_stationary_joint_candidate',
                   visual_update_accepted=False,conditional_prediction=True,uses_future_observations=True,
                   supported_release=candidate['supported_release'],tracking_quality_state='conditional_stationary_multiview',
                   candidate_source=candidate['candidate_id'],visual_rejection_reason=None,
                   confidence=dict(score=.28,grade='conditional',calibrated=False,is_probability=False))
        else:
            anchors = _return_anchor(rows, sensor, last, check_pose)
        if anchors is None:
            event['reason'] = 'no_repeated_stereo_pose_after_verified_release'
            continue
        right, confirmation = anchors
        event['visual_anchor_indices'] = [rows[j]['index'] for j in (pickup, right, confirmation)]
        hands = {j: _contact_hand(rows[j], sensor) for j in range(left, last + 1)}
        if (any(hand is None for hand in hands.values()) or
                any(rows[j]['time_s'] - rows[j-1]['time_s'] > MEMORY_LIMITS['max_exposure_gap_s']
                    for j in range(left + 1, right + 1))):
            event['reason'] = 'wrist_contact_or_exposure_continuity_unavailable'
            continue
        features = {j: [f for f in get_features(rows[j]['index']) if _target_mask_bound(f)]
                    for j in range(left + 1, right)}
        attachment = fit_attachment(candidate_banks,hands,features,left,last,model,point(rows[right])) if candidate_banks is not None else None
        event['held_attachment_witnesses'] = [rows[j]['index'] for j in attachment[2]] if attachment else []
        poses = _window_trajectory(rows,hands,left,last,right,attachment)
        if poses is None:
            event['reason'] = 'no_bounded_wrist_and_model_fit'
            continue
        # Correct translational seams under exactly the existing source/grid
        # motion constraints, then validate the final fit on withheld pixels.
        fitted = _fit_centers(rows, poses, grid_clock)
        candidates = (fitted, poses) if fitted is not poses else (poses,)
        selected = {}
        for candidate in candidates:
            if not candidate:
                continue
            checks, support = _image_checks(rows, candidate, hands, last, model, features,
                                             check_pose, check_occlusion)
            witnesses = [rows[j]['time_s'] for j in support]
            if len(support.intersection(hands)) < RELEASE['confirm_views']:
                continue
            witnesses.extend(rows[j]['time_s'] for j in (left, right))
            compatible = {j: candidate[j] for j in checks
                          if min(abs(rows[j]['time_s'] - t) for t in witnesses) <= SUPPORT_GAP_S}
            if not _memory_motion(rows,compatible,grid_clock):
                compatible,_=_motion_safe(rows,compatible,grid_clock,locations)
            if not any(not rows[j]['valid'] and j <= last for j in compatible):
                continue
            selected = compatible
            break
        if not selected:
            event['reason'] = 'vision_or_original_source_and_grid_motion_limits_rejected_fit'
            continue

        local_refinements = _refine_held_windows(rows,selected,checks,support,hands,last,model,features,
                                                 check_pose,check_occlusion,grid_clock)
        refined_indices = {idx for item in local_refinements for idx in item['refined_indices']}
        for j, pose in selected.items():
            held = j <= last
            row = _as_row(rows[j], pose)
            if not rows[j]['valid']:
                event['recovered_indices'].append(row['index'])
            row.update(mode='v7_cross_release_grasp_prediction' if held else 'v7_cross_release_world_prediction',
                candidate_source='phase_separated_wrist_fit_and_release_stereo',
                conditional_prediction=True, visual_update_accepted=False, new_human_observation=False,
                uses_future_observations=True, hand_attachment_used=held,
                contact_axis_source=('locally_refined_wrist_attachment' if row['index'] in refined_indices
                                     else 'in_grasp_visual_wrist_attachment' if held else 'released_world_pose'),
                visual_rejection_reason=None,
                tracking_quality_state='conditional_cross_release_memory',
                pose_valid_for_retargeting=False, geometry_qualified=False, axial_yaw_observable=False,
                memory_anchor_indices=event['visual_anchor_indices'], grasp_pickup_index=rows[start]['index'],
                contact_mode_hypothesis='fresh_opposed_contact_and_hand_marker' if held else 'released_world_pose',
                conditional_visual_check=checks[j],
                uncertainty_semantics='two_sided_stereo_and_contact_gated_wrist_model_estimate',
                confidence=dict(score=.15, grade='conditional', calibrated=False, is_probability=False))
            if 'contact_evidence' in row:
                row['contact_evidence'] = dict(row['contact_evidence'], used_for_attachment_gate=held,
                                               used_for_pose=False)
            rows[j] = row
        committed[:]=rows
        event.update(status='accepted', local_wrist_refinements=local_refinements, image_supported_indices=[rows[j]['index'] for j in sorted(support)],
                     single_view_supported=[
                         dict(index=rows[j]['index'], eye=checks[j]['bound_model_projection']['eye'])
                         for j in sorted(selected)
                         if len(features[j]) == 1 and 'bound_model_projection' in checks[j]],
                     fitted_indices=[rows[j]['index'] for j in sorted(selected)])
    results['recovered_exposures'] = sum(len(event['recovered_indices']) for event in results['windows'])
    return results

