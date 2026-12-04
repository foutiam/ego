"""Resolve the direction of the mouth-to-bottom axis using independent stereo exposures."""

import numpy as np

from v7_candidate_sequence import motion, point
from v7_joint_attachment import CONFIG as JOINT, _axis_angle
from v7_monocular_grasp import _depth_verified

VERSION = 'bilateral-stereo-axis-branch-v1'
NEIGHBOR_AGE_S = .12
OPPOSITE_DOT = -.5
DIRECTION_MARGIN = .35
MIN_HINT_DOT = .25
CANDIDATE_CAP = 12


def stereo_witnesses(bank):
    """Fit initialization is irrelevant after cross-eye evidence is checked."""
    return sorted((c for c in bank if _depth_verified(c) and
                   not c.get('source_observation_provisional') and point(c) is not None and
                   isinstance(c.get('cost'), (int, float)) and np.isfinite(c['cost'])),
                  key=lambda c: (c['cost'], c.get('candidate_id', '')))[:CANDIDATE_CAP]


def _has_opposite(candidates):
    axes = [point(c)[1] for c in candidates]
    return any(float(a @ b) <= OPPOSITE_DOT for i,a in enumerate(axes) for b in axes[i+1:])


def grasp_hint(times, banks, sensor, j, *, first_index=0):
    """Carry a pre-contact axis only through the same recorded grasp."""
    if sensor is None:
        return None
    contacts, hands = sensor['contacts'], sensor['hands']
    hand = hands[j+first_index]
    if hand is None or not contacts[j+first_index]['opposed']:
        return None
    start = j
    while start > 0 and contacts[start-1+first_index]['opposed']:
        if times[start]-times[start-1] > .12:
            return None
        start -= 1
    pickup = hands[start+first_index]
    if pickup is None:
        return None
    for k in range(start-1,-1,-1):
        if times[start]-times[k] > .35 or not contacts[k+first_index]['known']:
            break
        witnesses = stereo_witnesses(banks[k])
        if not witnesses:
            continue
        axis = point(witnesses[0])[1]
        if any(float(axis @ point(c)[1]) < MIN_HINT_DOT for c in witnesses[1:]):
            return None
        return hand[0] @ pickup[0].T @ axis, k+first_index
    return None


def resolve_bracket(left_bank, right_bank, dt, *, left_hand=None, right_hand=None,
                    hints=None, preferred=None):
    """Select one signed branch only if two independent windows support it."""
    left, right = stereo_witnesses(left_bank), stereo_witnesses(right_bank)
    if not left or not right or not (_has_opposite(left) or _has_opposite(right)):
        return None, {'status': 'unambiguous_or_insufficient_stereo'}
    use_hand = left_hand is not None and right_hand is not None
    pairs = []
    for a in left:
        c0,d0 = point(a)
        for b in right:
            c1,d1 = point(b)
            angle = _axis_angle(d0,d1)
            if (angle > JOINT['max_relative_axis_drift_rad']
                    or not motion((c0,d0),(c1,d1),dt)['passed']):
                continue
            drift = 0.
            if use_hand:
                r0,t0 = left_hand
                r1,t1 = right_hand
                drift = float(np.linalg.norm(r0.T@(c0-t0)-r1.T@(c1-t1)))
                if drift > 2.*JOINT['max_relative_center_drift_m']:
                    continue
            score = a['cost'] + b['cost'] + angle + drift/JOINT['max_relative_center_drift_m']
            pairs.append((score,a,b))
    hint_used = False
    if hints and all(h is not None for h in hints):
        anchored = [x for x in pairs if all(float(point(c)[1] @ h[0]) >= MIN_HINT_DOT
                                           for c,h in zip(x[1:],hints))]
        if anchored:
            pairs = anchored
            hint_used = True
    if not pairs:
        return None, {'status': 'no_motion_compatible_stereo_bracket'}
    score,a,b = min(pairs,key=lambda x:x[0])
    opposite = [x[0] for x in pairs if float(point(x[1])[1] @ point(a)[1]) <= OPPOSITE_DOT]
    margin = min(opposite)-score if opposite else None
    if margin is not None and margin < DIRECTION_MARGIN:
        return None, {'status': 'opposite_branch_unresolved', 'margin': margin}
    # Keep the existing fit when it agrees on direction and motion.
    if preferred is not None:
        for _,first,last in pairs:
            if (first is preferred[0] and last is preferred[1]
                    and float(point(first)[1] @ point(a)[1]) >= MIN_HINT_DOT
                    and float(point(last)[1] @ point(b)[1]) >= MIN_HINT_DOT):
                a,b = first,last
                break
    return (a,b), {'status': 'signed_branch_supported_by_two_exposures',
                   'candidate_ids': [a.get('candidate_id'),b.get('candidate_id')],
                   'margin': margin, 'used_wrist_translation': use_hand,
                   'pickup_hint_indices':[h[1] for h in hints] if hint_used else []}


def screen_banks(times, banks, exposure_audits, *, sensor=None, first_index=0):
    """Remove isolated opposed proposals that violate signed bridge motion."""
    witnesses = []
    for bank,audit in zip(banks,exposure_audits):
        eyes = (audit.get('model_mask_evidence') or {}).get('eyes', [])
        witnesses.append([] if any(e.get('uses_future_observations') for e in eyes) else stereo_witnesses(bank))
    out = list(banks)
    events = []
    for j,bank in enumerate(banks):
        if (sensor is None or not sensor['contacts'][j+first_index]['opposed']
                or not _has_opposite(witnesses[j])):
            continue
        a = next((k for k in range(j-1,-1,-1)
                  if times[j]-times[k] <= NEIGHBOR_AGE_S and witnesses[k]), None)
        b = next((k for k in range(j+1,len(banks))
                  if times[k]-times[j] <= NEIGHBOR_AGE_S and witnesses[k]), None)
        if a is None or b is None:
            continue
        if not all(sensor['contacts'][i+first_index]['opposed'] and
                   sensor['hands'][i+first_index] is not None for i in range(a,b+1)):
            continue
        hand_a,hand_b = [sensor['hands'][i+first_index] for i in (a,b)]
        hints = [grasp_hint(times,witnesses,sensor,i,first_index=first_index) for i in (a,b)]
        dt0,dt1 = times[j]-times[a],times[b]-times[j]
        pair,evidence = resolve_bracket(witnesses[a],witnesses[b],dt0+dt1,
                                        left_hand=hand_a,right_hand=hand_b,hints=hints)
        if pair is None:
            continue
        p0,p1 = (point(c) for c in pair)
        def compatible(candidate):
            p = point(candidate)
            return motion(p0,p,dt0)['passed'] and motion(p,p1,dt1,p0,dt0)['passed']
        if not any(compatible(c) for c in witnesses[j]):
            continue
        replaced = []
        rejected = []
        for candidate in bank:
            pose = point(candidate)
            if (candidate.get('accepted') and pose is not None and
                    float(pose[1] @ p0[1]) <= OPPOSITE_DOT and not compatible(candidate)):
                rejected.append(candidate.get('candidate_id'))
                replaced.append(dict(candidate,accepted=False,preaccept=False,
                    selection_block_reason='opposed_direction_conflicts_with_supported_stereo_bracket'))
            else:
                replaced.append(candidate)
        if rejected:
            out[j] = replaced
            events.append(dict(index=j+first_index,witness_indices=[a+first_index,b+first_index],
                               rejected_candidate_ids=rejected,**evidence))
    return out, dict(version=VERSION, screened_exposures=len(events), exposures=events)
