"""Shared, provenance-preserving 30 Hz source output for 02 and 03."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def source_clock_30hz(exposure_time_s, valid=None, *, max_gap_s=0.2):
    """Map a 30 Hz output grid to bracketing exposures, never inventing data."""
    times = np.asarray(exposure_time_s, dtype=float)
    if times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('At least two finite, strictly increasing source times are required')
    if not np.isfinite(max_gap_s) or max_gap_s <= 0:
        raise ValueError('max_gap_s must be finite and positive')
    good = np.ones(len(times), dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    if good.shape != times.shape:
        raise ValueError('Validity must match source times')
    clock = times[0] + np.arange(int(np.floor((times[-1] - times[0]) * 30 + 1e-8)) + 1) / 30.0
    right = np.minimum(np.searchsorted(times, clock, side='left'), len(times) - 1)
    left = np.maximum(0, right - 1)
    exact = np.isclose(times[right], clock, rtol=0., atol=1e-7)
    left[exact] = right[exact]
    interval = times[right] - times[left]
    valid_output = good[left] & good[right] & ((interval <= max_gap_s) | exact)
    alpha = np.divide(clock - times[left], interval, out=np.zeros(len(clock)), where=interval > 0)
    return dict(time_s=clock, left_index=left, right_index=right, interpolation_alpha=alpha,
                valid=valid_output, source_sample_exact=exact,
                interpolated=valid_output & ~exact)


def _numeric(row, name, shape):
    try:
        value = np.asarray(row.get(name), dtype=float)
        return value if value.shape == shape and np.isfinite(value).all() else None
    except (TypeError, ValueError):
        return None


def _interpolate(a, b, alpha, kind):
    if kind == 'rotation':
        if not all(np.allclose(v.T @ v, np.eye(3), atol=1e-3) and np.linalg.det(v) > 0 for v in (a, b)):
            return None
        value = Slerp([0., 1.], Rotation.from_matrix(np.stack([a, b])))([alpha]).as_matrix()[0]
    else:
        value = (1 - alpha) * a + alpha * b
        if kind == 'axis':
            norm = np.linalg.norm(value)
            if norm < 1e-8:
                return None
            value = value / norm
    return value.tolist()


def build_source_30hz(rows, *, clip, source_kind, sampling_identity):
    """Build a reference-only sidecar; metadata keeps observation distinct from inference."""
    if source_kind == 'object':
        fields = {'center_reference_m': ((3,), 'linear'), 'axis_reference': ((3,), 'axis')}
        primary = tuple(fields)
    elif source_kind == 'hand':
        fields = {'xyz_cam0_m': ((25, 3), 'linear'), 'derived_xyz_local_m': ((25, 3), 'linear'),
                  'translation_cam_from_wrist_m': ((3,), 'linear'), 'rotation_cam_from_wrist': ((3, 3), 'rotation')}
        primary = ('xyz_cam0_m',)
    else:
        raise ValueError('Unknown source kind')
    if not sampling_identity:
        raise ValueError('A source sampling identity is required')
    times = np.asarray([r['time_s'] for r in rows], dtype=float)
    valid = [r.get('valid') is True for r in rows]
    grid = source_clock_30hz(times, valid)
    frames = []
    for n, clock in enumerate(grid['time_s']):
        l, r, alpha = int(grid['left_index'][n]), int(grid['right_index'][n]), float(grid['interpolation_alpha'][n])
        item = dict(index=n, time_s=float(clock), source_left_index=l, source_right_index=r,
                    source_left_time_s=float(times[l]), source_right_time_s=float(times[r]),
                    interpolation_alpha=alpha, source_sample_exact=bool(grid['source_sample_exact'][n]),
                    interpolated=bool(grid['interpolated'][n]), valid=bool(grid['valid'][n]),
                    source_frame_status_left=rows[l].get('mode', rows[l].get('reason')),
                    source_frame_status_right=rows[r].get('mode', rows[r].get('reason')))
        for name, (shape, kind) in fields.items():
            a, b = _numeric(rows[l], name, shape), _numeric(rows[r], name, shape)
            camera_coordinate = source_kind == 'hand' and name != 'derived_xyz_local_m'
            # Camera motion changes the coordinate frame. Never interpolate
            # camera-space values without a qualified common reference frame.
            frame_ok = not camera_coordinate or item['source_sample_exact']
            item[name] = _interpolate(a, b, alpha, kind) if item['valid'] and frame_ok and a is not None and b is not None else None
        if source_kind == 'hand':
            item['local_valid'] = item['derived_xyz_local_m'] is not None
            item['local_interpolated'] = bool(item['local_valid'] and not item['source_sample_exact'])
            item['camera_frame_interpolation_forbidden'] = not item['source_sample_exact']
        item['valid'] = item['valid'] and all(item[k] is not None for k in primary)
        if not item['valid']:
            item['interpolated'] = False
            if source_kind == 'object':
                for name in fields:
                    item[name] = None
        item['sample_origin'] = ('source_estimate' if item['source_sample_exact'] else 'interpolated') if item['valid'] else 'unknown'
        # Preserve both source assessments; a 30 Hz candidate is not itself
        # independently qualified even when its anchors are available.
        item['independently_qualified'] = False
        quality_fields = ('pose_valid_for_retargeting', 'geometry_qualified',
                          'conditional_prediction', 'identity_status', 'reason',
                          'marker_localization_source',
                          'anatomical_metric_calibration_qualified',
                          'raw_emf_sensor_to_pad_mount_known')
        item['left_source_quality'] = {key: rows[l].get(key) for key in quality_fields}
        item['right_source_quality'] = {key: rows[r].get(key) for key in quality_fields}
        if source_kind == 'hand':
            # A separate nearest-exposure snapshot is useful for review. Its
            # timestamp stays explicit; it is not a target-time observation.
            j = l if abs(clock - times[l]) <= abs(times[r] - clock) else r
            distance = float(abs(clock - times[j]))
            xyz = _numeric(rows[j], 'xyz_cam0_m', (25, 3))
            item['nearest_source_candidate'] = None
            if rows[j].get('valid') is True and xyz is not None and distance <= .05:
                nearest = dict(source_index=j, time_s=float(times[j]), time_offset_s=float(times[j] - clock),
                               xyz_cam0_m=xyz.tolist(), marker_localization_source=rows[j].get('marker_localization_source'),
                               valid_at_target_time=False, source_kind='nearest_source_candidate')
                for name, shape in (('translation_cam_from_wrist_m', (3,)), ('rotation_cam_from_wrist', (3, 3))):
                    value = _numeric(rows[j], name, shape)
                    nearest[name] = value.tolist() if value is not None else None
                item['nearest_source_candidate'] = nearest
        item['left_visual_observation_accepted'] = rows[l].get('visual_update_accepted')
        item['right_visual_observation_accepted'] = rows[r].get('visual_update_accepted')
        item['left_marker_localization_source'] = rows[l].get('marker_localization_source')
        item['right_marker_localization_source'] = rows[r].get('marker_localization_source')
        frames.append(item)
    return dict(schema='ego-02-03-source-reference-30hz-v1', clip=clip, sourceKind=source_kind,
                samplingIdentitySha256=sampling_identity, outputHz=30,
                referenceOnly=True, newHumanObservation=False, physicalExposureSyncQualified=False,
                description='Actual exposure estimates at source timestamps; neighboring valid anchors within 0.2s support explicitly marked interpolation. Gaps remain unavailable.',
                frames=frames)