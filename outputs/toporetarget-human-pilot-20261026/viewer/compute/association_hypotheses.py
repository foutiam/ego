"""Offline development hypotheses for object association; not a pose estimator.

All coordinates passed to this module must already share a documented reference
frame. Inputs and thresholds are experimental, not calibrated probabilities.
Nothing here changes SDK data, selects a target for the user, or estimates force.
"""
from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass(frozen=True)
class Config:
    max_sensor_age_s: float = 0.12
    max_stereo_gap_ms: float = 5.0
    touch_on_counts: float = 8.0
    max_hand_speed_m_s: float = 1.0
    max_hand_rotation_rad_s: float = 4.0
    visual_jump_m: float = 0.08
    candidate_consistency_m: float = 0.03
    reacquire_frames: int = 2
    max_unobserved_s: float = 0.5
    max_contact_prediction_s: float = 1.0


@dataclass
class State:
    frame_index: int = -1
    time_s: Optional[float] = None
    # Both are candidates, never an independently measured object pose.
    stationary: Optional[dict] = None
    attached: Optional[dict] = None
    last_tag: Optional[dict] = None
    last_visual_time_s: Optional[float] = None
    pending: Optional[dict] = None
    pending_count: int = 0
    pending_frame: Optional[int] = None


def _vec(value, n):
    a = np.asarray(value, dtype=float)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError('Expected finite vector')
    return a


def _pose(center, axis):
    c = _vec(center, 3)
    a = _vec(axis, 3)
    norm = np.linalg.norm(a)
    if norm < 1e-8:
        raise ValueError('Object axis is undefined')
    return {'center_reference_m': c.tolist(), 'axis_reference': (a / norm).tolist()}


def _tag(tag, now, cfg):
    if not isinstance(tag, dict) or tag.get('observed') is not True:
        return None
    try:
        stamp = float(tag['time_s'])
        if not 0 <= now - stamp <= cfg.max_sensor_age_s:
            return None
        r = np.asarray(tag['R_ref'], dtype=float)
        t = _vec(tag['t_ref_m'], 3)
        if r.shape != (3, 3) or not np.isfinite(r).all() or not np.allclose(r.T @ r, np.eye(3), atol=1e-4) or np.linalg.det(r) < 0.999:
            return None
        return {'R': r, 't': t, 'time_s': stamp}
    except (ValueError, TypeError, KeyError):
        return None


def _tactile(tactile, now, cfg):
    """Return freshness/contact evidence, never an object-specific measurement."""
    if not isinstance(tactile, dict):
        return 'missing', False
    try:
        age = now - float(tactile['time_s'])
        counts = _vec(tactile['finger_counts'], 5)
        if not 0 <= age <= cfg.max_sensor_age_s:
            return 'time_mismatch', False
        contact = counts[0] >= cfg.touch_on_counts and np.any(counts[1:] >= cfg.touch_on_counts)
        return ('contact_candidate' if contact else 'no_contact_evidence'), bool(contact)
    except (ValueError, TypeError, KeyError):
        return 'missing', False


def _visual(visual, frame, now, cfg):
    """Assess identity and timestamp; the numerical fit alone does not identify an object."""
    if not isinstance(visual, dict):
        return None, 'missing'
    try:
        if visual.get('frame_index') != frame or abs(float(visual['time_s']) - now) > 1e-6:
            return None, 'frame_time_mismatch'
        if float(visual.get('available_time_s', visual['time_s'])) > now + 1e-6:
            return None, 'future_observation'
        eye = int(visual['eye'])
        if eye not in (0, 1):
            return None, 'invalid_eye'
        if eye == 1 and (not np.isfinite(float(visual['stereo_gap_ms'])) or not 0 <= float(visual['stereo_gap_ms']) <= cfg.max_stereo_gap_ms):
            return None, 'stereo_time_mismatch'
        if visual.get('fit_ok') is not True:
            return None, 'fit_rejected'
        identity = visual.get('identity', 'unknown')
        if identity not in ('consistent', 'unknown', 'conflict'):
            return None, 'invalid_identity_status'
        if identity == 'conflict':
            return None, 'identity_conflict'
        return _pose(visual['center_reference_m'], visual['axis_reference']), identity
    except (ValueError, TypeError, KeyError):
        return None, 'malformed_observation'


def step(state, frame_index, time_s, *, visual=None, tactile=None, tag=None,
         target_association='unknown', corroborated=False, config=Config()):
    """Advance exactly one source frame and return non-probabilistic hypotheses.

    ``target_association='supported'`` must come from a separate same-target
    cue, not pressure alone. ``corroborated`` is an independently checked cue,
    not a second evaluation of the same segmentation. A result is still a
    candidate and is not evidence of actual force closure or accurate 6-D pose.
    Caller must externally calibrate clock offsets and specify fresh times.
    """
    now = float(time_s)
    if not np.isfinite(now) or not isinstance(frame_index, int) or frame_index <= state.frame_index or (state.time_s is not None and now <= state.time_s):
        raise ValueError('Frames and times must strictly increase')
    if target_association not in ('supported', 'unknown', 'conflict'):
        raise ValueError('Invalid association')
    if config.reacquire_frames < 2 or config.visual_jump_m <= 0 or config.candidate_consistency_m <= 0:
        raise ValueError('Invalid candidate gating configuration')
    dt = 0.0 if state.time_s is None else now - state.time_s
    prev_frame = state.frame_index
    current_tag = _tag(tag, now, config)
    touch_status, touching = _tactile(tactile, now, config)
    view, visual_status = _visual(visual, frame_index, now, config)
    held_supported = touching and target_association == 'supported'
    hand_status = 'unavailable'
    previous_attached = state.attached or state.stationary
    if held_supported and current_tag and state.last_tag and previous_attached and dt > 0:
        rp, rn = state.last_tag['R'], current_tag['R']
        delta = rn @ rp.T
        angle = np.arccos(np.clip((np.trace(delta) - 1.0) / 2.0, -1, 1))
        speed = np.linalg.norm(current_tag['t'] - state.last_tag['t']) / dt
        if speed <= config.max_hand_speed_m_s and angle / dt <= config.max_hand_rotation_rad_s:
            center = rn @ (rp.T @ (_vec(previous_attached['center_reference_m'], 3) - state.last_tag['t'])) + current_tag['t']
            axis = delta @ _vec(previous_attached['axis_reference'], 3)
            state.attached = _pose(center, axis)
            hand_status = 'bounded_soft_follow_candidate'
        else:
            state.attached = None
            hand_status = 'hand_motion_out_of_bounds'
    else:
        state.attached = None
        if touching and target_association != 'supported':
            hand_status = 'object_association_unconfirmed'
        elif held_supported:
            hand_status = 'tag_or_history_unavailable'
    if state.last_visual_time_s is not None and now - state.last_visual_time_s > config.max_unobserved_s:
        # An old contact-only estimate is not silently presented as current truth.
        state.stationary = None
        if hand_status != 'bounded_soft_follow_candidate':
            state.attached = None
    if state.last_visual_time_s is not None and now - state.last_visual_time_s > config.max_contact_prediction_s:
        state.stationary = None
        state.attached = None
        hand_status = 'unobserved_horizon_exceeded'

    reference = state.attached or state.stationary
    visual_action = visual_status
    if view is not None:
        if visual_status != 'consistent':
            visual_action = 'identity_unconfirmed'
        elif reference is None and state.last_visual_time_s is None:
            state.stationary = dict(view); state.attached = dict(view)
            state.last_visual_time_s = now
            state.pending = None; state.pending_count = 0; state.pending_frame = None
            visual_action = 'initial_candidate'
        elif reference is not None and np.linalg.norm(_vec(view['center_reference_m'], 3) - _vec(reference['center_reference_m'], 3)) <= config.visual_jump_m:
            state.stationary = dict(view); state.attached = dict(view)
            state.last_visual_time_s = now
            state.pending = None; state.pending_count = 0; state.pending_frame = None
            visual_action = 'consistent_visual_candidate'
        else:
            consistent = state.pending is not None and state.pending_frame == prev_frame and np.linalg.norm(_vec(view['center_reference_m'], 3) - _vec(state.pending['center_reference_m'], 3)) <= config.candidate_consistency_m
            state.pending_count = state.pending_count + 1 if consistent else 1
            state.pending = dict(view); state.pending_frame = frame_index
            if state.pending_count >= config.reacquire_frames and corroborated is True:
                state.stationary = dict(view); state.attached = dict(view)
                state.last_visual_time_s = now
                state.pending = None; state.pending_count = 0; state.pending_frame = None
                visual_action = 'corroborated_reacquisition_candidate'
            else:
                visual_action = 'large_jump_unconfirmed'
    else:
        state.pending = None; state.pending_count = 0; state.pending_frame = None

    state.last_tag = current_tag
    state.frame_index = frame_index; state.time_s = now
    return {'frame_index': frame_index, 'time_s': now, 'visual_status': visual_action,
            'tactile_status': touch_status, 'association_status': target_association,
            'hand_status': hand_status, 'stationary_candidate': state.stationary,
            'attached_candidate': state.attached, 'unconfirmed_visual_candidate': state.pending,
            'pending_count': state.pending_count, 'confirmed_pose': None,
            'qualified_for_precise_retargeting': False}
