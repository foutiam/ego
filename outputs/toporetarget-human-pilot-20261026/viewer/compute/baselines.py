"""Cheap causal object comparators for the generic viewer producer.

Pure import and pure functions: no IO, model inference, SDK changes or retargeting.
These are generic adaptations, not the manually reviewed normal-8 v4 experiment.
Only the first accepted *current-frame* visual estimate initializes the object.
Later visual positions are never read. Pressure is counts, not force; attachment
and stationary periods are hypotheses, not measured contact identity or support.
The cup axis is transported by full tag SE(3); unobserved axial yaw is not filled.
"""
from __future__ import annotations

import numpy as np

SCHEMA = 'generic-object-comparators-v1'
CONFIG = dict(pressure_max_age_s=.10, tag_max_age_s=.20,
              tag_corner_rms_max_px=2., static_valid_duration_s=.5,
              initial_position_scale_m=.015,
              stable_drift_m_per_sqrt_s=.008,
              weak_drift_m_per_sqrt_s=.035,
              unknown_drift_m_per_sqrt_s=.045)
METHODS = {
    'object_v5_contact_only': 'Generic v5-style motion/contact candidate with subsequent visual updates disabled',
    'object_v4_static': 'First visible pose retained under an explicit stationary hypothesis',
    'object_v4_blind_tag': 'Tag rigid-motion hypothesis without pressure gating',
    'object_v4_contact_tag': 'Pressure-gated tag motion with stationary hypotheses outside contact',
}


def _fresh(age, maximum):
    return bool(np.isfinite(age) and 0 <= age <= maximum)


def _vec(value):
    if value is None:
        return None
    out = np.asarray(value, dtype=float)
    return out.copy() if out.shape == (3,) and np.isfinite(out).all() else None


def _rotation(value):
    r = np.asarray(value, dtype=float)
    return bool(r.shape == (3, 3) and np.isfinite(r).all()
                and np.allclose(r.T @ r, np.eye(3), atol=1e-5)
                and abs(np.linalg.det(r) - 1) < 1e-5)


def _seed(row, index, stamp):
    # No nearest-frame matching, delayed observation, posterior lookahead, or
    # last-known display fallback may initialize these comparators.
    if not row.get('visual_update_accepted', False):
        return None
    if row.get('visual_source_frame_index') != index:
        return None
    if row.get('mode') == 'camera_reference_invalid':
        return None
    available = row.get('visual_latest_input_time_s', stamp)
    if not np.isfinite(available) or float(available) > stamp + 1e-8:
        return None
    if not str(row.get('visual_status', '')).startswith(('initialized', 'accepted', 'reinitialized')):
        return None
    center, axis = _vec(row.get('center_reference_m')), _vec(row.get('axis_reference'))
    if center is None or axis is None or np.linalg.norm(axis) < 1e-8:
        return None
    return center, axis / np.linalg.norm(axis)


def object_baselines(e, tracks, selected_methods=None):
    """Return ``{method_id: [JSON-ready rows]}`` for exact saved frame identities.

    ``e`` is a mapping (or safe np.load archive) containing generic
    sensor-evidence.npz fields. ``tracks`` is the saved frame list or its JSON
    document. Rows expose center_reference_m, axis_reference, valid,
    pose_valid_for_retargeting, status/mode for object_overlay. Null poses stay
    null; any ghost display pose has a separate field. Candidate validity only
    means that the declared model has an evaluable pose, never physical truth.
    """
    rows = tracks['frames'] if isinstance(tracks, dict) else tracks
    times = np.asarray(e['times'], dtype=float)
    n = len(times)
    if len(rows) != n or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('Evidence/track length or monotonic source-clock mismatch')
    required = ('tag_R_ref', 'tag_t_ref_m', 'tag_valid', 'tag_corner_rms_px',
                'tag_source_age_s', 'gate_primary', 'pressure_age_s', 'pressure_available_s')
    if any(len(e[k]) != n for k in required):
        raise ValueError('Evidence field length mismatch; no padding or nearest matching')
    for i, row in enumerate(rows):
        if row.get('frame_index') != i or abs(float(row['time_s'])-times[i]) > 1e-8:
            raise ValueError('Track must match exact saved evidence frame/time identity')
    selected = list(METHODS) if selected_methods is None else list(selected_methods)
    if not selected or len(selected)!=len(set(selected)) or any(key not in METHODS for key in selected):
        raise ValueError('Choose distinct known comparator methods')
    result = {key: [] for key in selected}
    memory = {key: dict(center=None, axis=None, binding=None, variance=0.) for key in selected}
    seed_index = None
    for i, row in enumerate(rows):
        stamp = float(times[i]); dt = 0. if i == 0 else float(times[i]-times[i-1])
        R = np.asarray(e['tag_R_ref'][i], float); T = _vec(e['tag_t_ref_m'][i])
        tag = bool(e['tag_valid'][i] and T is not None and _rotation(R)
                   and _fresh(float(e['tag_source_age_s'][i]), CONFIG['tag_max_age_s'])
                   and np.isfinite(e['tag_corner_rms_px'][i])
                   and 0 <= e['tag_corner_rms_px'][i] <= CONFIG['tag_corner_rms_max_px'])
        pressure = bool(_fresh(float(e['pressure_age_s'][i]), CONFIG['pressure_max_age_s'])
                        and np.isfinite(e['pressure_available_s'][i])
                        and float(e['pressure_available_s'][i]) <= stamp + 1e-8)
        for field in ('finger_delta_counts', 'touch_region_delta_counts'):
            if field in e:
                pressure = pressure and bool(np.isfinite(e[field][i]).all())
        gate = bool(e['gate_primary'][i] and pressure)
        camera = row.get('mode') != 'camera_reference_invalid'
        if 'camera_valid' in e:
            camera = camera and bool(e['camera_valid'][i])
        if 'R_cam0_from_reference' in e:
            camera = camera and _rotation(e['R_cam0_from_reference'][i])
        if 't_cam0_from_reference_m' in e:
            camera = camera and _vec(e['t_cam0_from_reference_m'][i]) is not None
        # A finite tag pose expressed through an invalid camera/reference fit
        # is not a valid carrier observation and must not update hidden memory.
        tag = bool(tag and camera)
        state = str(row.get('contact_state', 'unknown'))
        just_seeded = False
        if seed_index is None and camera:
            initial = _seed(row, i, stamp)
            if initial is not None:
                seed_index = i; just_seeded = True
                for mem in memory.values():
                    mem.update(center=initial[0].copy(), axis=initial[1].copy(),
                               variance=CONFIG['initial_position_scale_m']**2)
        for method, mem in memory.items():
            valid = False; status = 'uninitialized'; propagated = False
            reason = None; coupling = False
            if seed_index is not None:
                scale = CONFIG['unknown_drift_m_per_sqrt_s']
                if method == 'object_v4_static':
                    valid = True; status = 'stationary_hypothesis_from_first_visual'
                else:
                    coupling = tag and (method == 'object_v4_blind_tag' or gate)
                    if method != 'object_v4_blind_tag' and not gate:
                        mem['binding'] = None
                    if coupling:
                        if mem['binding'] is None:
                            mem['binding'] = (R.T @ (mem['center']-T), R.T @ mem['axis'])
                            reason = 'Conditional binding from last-known pose; joint visible grasp not established'
                        mem['center'] = R @ mem['binding'][0] + T
                        axis = R @ mem['binding'][1]
                        mem['axis'] = axis / np.linalg.norm(axis)
                        valid = True; propagated = True
                        status = ('ungated_tag_rigid_hypothesis' if method == 'object_v4_blind_tag'
                                  else 'contact_gated_tag_rigid_hypothesis')
                        scale = (CONFIG['stable_drift_m_per_sqrt_s']
                                 if state == 'stable_grasp_candidate' and gate
                                 else CONFIG['weak_drift_m_per_sqrt_s'])
                    elif method == 'object_v4_blind_tag' or gate:
                        status = 'tag_missing_or_invalid_pose_unknown'
                    elif not pressure:
                        status = 'pressure_stale_pose_unknown'
                    elif method == 'object_v4_contact_tag':
                        valid = True; status = 'outside_contact_stationary_hypothesis'
                    elif state == 'no_contact' and stamp-times[seed_index] <= CONFIG['static_valid_duration_s']:
                        valid = True; status = 'short_initial_static_hypothesis'
                    else:
                        status = 'unobserved_last_known_only'
                if not just_seeded:
                    mem['variance'] += scale**2 * dt
                else:
                    valid = True; status = 'initialized_first_current_visual_candidate'
                if not camera:
                    valid = False; status = 'camera_reference_invalid'
            result[method].append(dict(frame_index=i, time_s=stamp, valid=bool(valid),
                pose_valid_for_retargeting=bool(valid), status=status, mode=status,
                center_reference_m=mem['center'].tolist() if valid else None,
                axis_reference=mem['axis'].tolist() if valid else None,
                display_last_known_center_reference_m=None if mem['center'] is None else mem['center'].tolist(),
                display_last_known_axis_reference=None if mem['axis'] is None else mem['axis'].tolist(),
                initialization_frame_index=seed_index, visual_update_accepted=bool(just_seeded),
                subsequent_visual_updates_used=False, contact_gate=gate, pressure_fresh=pressure,
                tag_observed=tag, hand_motion_propagated=propagated, contact_state=state,
                binding_is_conditional=True, binding_note=reason,
                position_model_scale_xyz_m=None if seed_index is None else [float(np.sqrt(mem['variance']))]*3,
                uncertainty_is_calibrated=False, axial_yaw_observable=False,
                qualified_for_precise_retargeting=False, object_identity_verified=False,
                generic_adaptation=True, original_normal8_manual_qualification_inherited=False,
                pressure_units='baseline-subtracted counts, not force'))
    return result


def metadata():
    return dict(schema=SCHEMA, config=dict(CONFIG), methods=dict(METHODS),
                coordinate_frame='Existing scene reference in metres',
                visual_initialization='First accepted same-frame observation only',
                semantics='Conditional model comparisons, not new ground truth or physics execution',
                equivalent_pose_warning='Contact-only and contact-tag can share poses while validity/uncertainty semantics differ; this is not independent algorithmic evidence.')
