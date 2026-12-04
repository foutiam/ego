"""Full-rate continuity for suggestion padding, independent of plot decimation."""

# This exact report-only change leaves event IDs and source-bound human decisions
# compatible with its predecessor. Any later detector edit defaults to a new revision.
_REPORT_ONLY_REVISION = {
    '878360ae23bc8bc50e53cdc75b39232b67309c5bb38efe7ec5ad5325877fb2d9':
        'a27c41a758340fe4b158c7fcaaea8acfd0612031e0f2548c6829a8c402c93a80',
    '619b7865adc7df2fa282481dbfe99d16487a5c797b5d7ccd05b982dce663af52':
        'a7c487ef23f3655d7270e4edf7b71ee28b012ba7540b0eb14693313d5d860c61',
    '31a9a8c95501b803d460cc048433b0286ca4600804fca0e549ff33719f08677e':
        'a27c41a758340fe4b158c7fcaaea8acfd0612031e0f2548c6829a8c402c93a80',
    'd2839abe0d6037007f08a7a0d40d271705dcd1e2b85bf83af2dbb00cfc0e66f7':
        'a7c487ef23f3655d7270e4edf7b71ee28b012ba7540b0eb14693313d5d860c61',
}


def detector_revision(file_sha256):
    return _REPORT_ONLY_REVISION.get(file_sha256, file_sha256)


def observed_tactile_runs(times, valid, review_time, max_gap):
    """Contiguous known receipt times, in the same review coordinates as the events."""
    runs = []
    previous = None
    for stamp, known in zip(times, valid):
        if not known or stamp is None:
            previous = None
            continue
        if previous is None or stamp < previous or stamp - previous > max_gap:
            runs.append({'start': review_time(stamp), 'end': review_time(stamp)})
        else:
            runs[-1]['end'] = review_time(stamp)
        previous = stamp
    return runs
