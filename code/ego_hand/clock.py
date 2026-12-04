"""Clock transforms and a bounded window of delivered tactile samples."""

def bridge_mono_ns(bridge_timestamp_sec, mapping):
    """bridge_timestamp_sec (host wall clock at the glove frame push) on the host mono clock."""
    wall = float(bridge_timestamp_sec) * 1e9
    mono = wall - mapping['wallMinusMonoNs']
    return int(round(mono - mapping['driftNsPerS'] * (mono - mapping['monoRefNs']) / 1e9))

def hand_shape_mono_ns(record, clock):
    """A skeleton record's time on the glove receipt mono clock (ns): bridge basis + offset under `clock`
    (a handShape.clockAlignment), else its host_mono_ns (old behaviour). None when neither is usable."""
    if clock and record.get('bridge_timestamp_sec') is not None:
        return bridge_mono_ns(record['bridge_timestamp_sec'], clock['wallToMono']) + int(round(clock['offsetMs'] * 1e6))
    return int(record['host_mono_ns']) if record.get('host_mono_ns') is not None else None

def hand_shape_time_s(record, start_mono_ns, clock):
    """Recording seconds of a skeleton record (see hand_shape_mono_ns); None when it has no usable stamp."""
    ns = hand_shape_mono_ns(record, clock)
    return None if ns is None else (ns - int(start_mono_ns)) / 1e9


def map_touch_time(time, model):
    if model.get('status') != 'applied':
        return time
    return model['visualOriginS'] + (time - model['rawOriginS']) * model['scale']

def raw_touch_time(time, model):
    if model.get('status') != 'applied':
        return time
    return model['rawOriginS'] + (time - model['visualOriginS']) / model['scale']


TACTILE_MAX_AGE_S = .1

TACTILE_KEYS = ('time_s', 'raw_values', 'score', 'byte_offsets', 'channel_labels', 'channel_map_source')

def tactile_window(path, start, end, *, include_arrays=False, timing=None):
    import numpy as np

    with np.load(path, allow_pickle=False) as source:
        clocks = np.asarray(source['time_s'], dtype=float)
        if (clocks.ndim != 1 or not np.isfinite(clocks).all() or (np.diff(clocks) < 0).any()
                or source['score'].shape != clocks.shape or len(source['raw_values']) != len(clocks)):
            raise ValueError('Invalid recorded glove clock or sample count')
        active = (timing or {}).get('status') == 'applied'
        corrected = map_touch_time(clocks, timing) if active else clocks
        first, stop = (int(np.searchsorted(corrected, t, side='left')) for t in (start, end))
        if active:
            lo, hi = map(int, np.searchsorted(clocks, timing['taskRangeS'], side='left'))
            first = min(hi, max(lo, first))
            stop = min(hi, max(first, stop))
        if not include_arrays:
            return first, corrected[first:stop]
        arrays = {key: source[key] for key in TACTILE_KEYS if key in source}
        for key in ('raw_values', 'score'):
            arrays[key] = arrays[key][first:stop]
        arrays['time_s'] = corrected[first:stop]
        if active:
            arrays['raw_time_s'] = clocks[first:stop]
        return first, arrays
