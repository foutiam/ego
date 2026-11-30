"""One confirmed glove <-> video time model per recording (ego-time-model-v1), and its resolver (2026-12-01).

Sources of a glove -> video time mapping (contact_calibration, glove_clock):
  recording_calibration  the visual-tactile review of the calibration task set up at capture time
                         (contact-calibration-review.json; only when metadata.contact_calibration)
  post_hoc               the visual-tactile review done after the recording (contact-calibration-posthoc.json)
  station_default        the station glove offset (outputs/capture-station/glove-clock-station.json)

A review counts only when CONFIRMED: both parts pair_confirmed and the linear fit valid
(contact_calibration.tactile_alignment, host-receipt basis, as the 01 delivery uses it). A review that exists but is not
(yet) confirmed is reported as pending and is never used silently; the model then falls back to the station default with
that provenance.

effective(session) -> the model dict (no file is written here). PRECEDENCE:
  'recording_review_first'  (owner rule, default) the recording's value when non-zero, else an accepted post-hoc review
  'most_recent_confirmed'   the review confirmed last (max saved_at_ns of its parts) wins
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SCHEMA = 'ego-time-model-v1'
VERSION = 'time-model-20261201'
# Owner rule (2026-12-01): the value the recording gives (its capture-time review, else the station value recorded with
# it) is used when it is non-zero; when it is missing or 0, a CONFIRMED post-hoc review is used -- accepted by default,
# rejectable per recording in 01 (CHOICE_FILE acceptPostHoc). 'most_recent_confirmed' is the alternative rule.
PRECEDENCE = 'recording_review_first'         # one-line switch: 'most_recent_confirmed'
PRECEDENCES = ('most_recent_confirmed', 'recording_review_first')
ZERO_MS = 0.5                                 # |offset| below this counts as "0 / not given"
FILE = 'derived/time-model.json'              # where a confirmed model would be written (not written yet)
CHOICE_FILE = 'derived/time-model-choice.json'   # {acceptPostHoc, by, at} set in 01 (default: accept)


def _canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def _file_sha(path):
    path = Path(path)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _confirmed_at_ns(parts):
    stamps = [p.get('saved_at_ns') for p in (parts or {}).values() if isinstance(p, dict)]
    stamps = [int(s) for s in stamps if isinstance(s, (int, float))]
    return max(stamps) if stamps else None


def candidate(session, source, metadata=None):
    """{'source', 'state': confirmed|pending|none, 'fit'|'reason', 'confirmedAtNs', 'file', 'fileSha256'} for one
    review source ('recording_calibration' | 'post_hoc')."""
    from ego_capture import contact_calibration as cc
    from visuotactile.pipeline import read_json
    session = Path(session)
    meta = dict(metadata if metadata is not None else read_json(session / 'metadata.json'))
    if source == 'recording_calibration':
        name = cc.REVIEW
        if not meta.get('contact_calibration'):
            return dict(source=source, state='none', reason='no calibration task at capture time', file=name, fileSha256=None)
        parts = cc.review_notes(session)
    elif source == 'post_hoc':
        name = cc.POSTHOC_REVIEW
        meta.pop('contact_calibration', None)           # tactile_alignment then reads the post-hoc review
        parts = cc.posthoc_state(session)['parts']
    else:
        raise ValueError(f'unknown time-model source {source!r}')
    sha = _file_sha(session / name)
    if not parts:
        return dict(source=source, state='none', reason='no review', file=name, fileSha256=sha)
    fit = cc.tactile_alignment(session, meta)        # camera=None: host-receipt basis, as glove_clock.clock_alignment
    stamp = _confirmed_at_ns(parts)
    if fit.get('status') != 'applied':
        return dict(source=source, state='pending', reason=fit.get('status'), detail={k: v for k, v in fit.items() if k != 'status'},
                    confirmedAtNs=stamp, file=name, fileSha256=sha)
    return dict(source=source, state='confirmed', fit=fit, confirmedAtNs=stamp, file=name, fileSha256=sha)


def _offset_ms(c):
    fit = c.get('fit') or {}
    return (fit['visualOriginS'] - fit['rawOriginS']) * 1000 if fit else None


def choose(candidates, precedence=None, *, accept_post_hoc=True, station_offset_ms=None):
    """The winning confirmed candidate (or None = station default / nothing) by the precedence rule.
    recording_review_first (owner rule): the recording's value (confirmed capture-time review, else the station value)
    wins when non-zero; otherwise a confirmed post-hoc review, if accepted."""
    precedence = precedence or PRECEDENCE
    if precedence not in PRECEDENCES:
        raise ValueError(f'unknown precedence {precedence!r}')
    by = {c['source']: c for c in candidates if c['state'] == 'confirmed'}
    rec, post = by.get('recording_calibration'), by.get('post_hoc')
    if post is not None and not accept_post_hoc:
        post = None
    if precedence == 'recording_review_first':
        recorded = _offset_ms(rec) if rec is not None else station_offset_ms
        if recorded is not None and abs(recorded) >= ZERO_MS:
            return rec                          # None here means: the station value (non-zero) is the recording's value
        return post or rec
    confirmed = [c for c in (rec, post) if c is not None]
    if not confirmed:
        return None
    return max(confirmed, key=lambda c: (c.get('confirmedAtNs') or 0, c['source'] == 'post_hoc'))


def choice(session):
    """The 01 per-recording choice {acceptPostHoc (default True), by, at}."""
    path = Path(session) / CHOICE_FILE
    try:
        data = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
    except (OSError, ValueError):
        data = {}
    override = data.get('overrideMs')
    return dict(acceptPostHoc=data.get('acceptPostHoc') is not False, by=data.get('by'), at=data.get('at'),
                overrideMs=float(override) if isinstance(override, (int, float)) and not isinstance(override, bool) else None,
                useRecordingTaps=data.get('useRecordingTaps') is True, default=not path.is_file())


def set_choice(session, accept=None, *, by, now=None, override_ms=..., use_recording_taps=None):
    """Write the 01 choice (the caller backs up / confirms first). Fields not given keep their saved value;
    override_ms=None clears a manual override."""
    import datetime
    path = Path(session) / CHOICE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    old = choice(session)
    override = old['overrideMs'] if override_ms is ... else override_ms
    if override is not None and (isinstance(override, bool) or not isinstance(override, (int, float)) or not -1000 <= override <= 1000):
        raise ValueError('手动视触时间差需在 -1000..1000 ms')
    row = dict(schema='ego-time-model-choice-v1',
               acceptPostHoc=old['acceptPostHoc'] if accept is None else bool(accept),
               overrideMs=override,
               useRecordingTaps=old['useRecordingTaps'] if use_recording_taps is None else bool(use_recording_taps),
               by=str(by), at=now or datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(row, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)
    return row


def effective(session, metadata=None, *, precedence=None, station_path=None):
    """The time model a recording uses now: {schema, version, recordingId, state, source, precedence, glove, sdkHandShape,
    validity, candidates, inputs, sha256}. state: confirmed (a confirmed review applies) | station_default (no confirmed
    review; pending reviews are listed in candidates) | none (no review and no station file)."""
    from ego_capture import glove_clock
    session = Path(session)
    cands = [candidate(session, s, metadata) for s in ('recording_calibration', 'post_hoc')]
    station_path = Path(station_path or glove_clock.STATION_FILE)
    station = glove_clock.station_default(station_path)
    pick = choice(session)
    profile = _bound_profile(session)
    taps = recording_tap_check(session)
    win = choose(cands, precedence, accept_post_hoc=pick['acceptPostHoc'],
                 station_offset_ms=float(station['offsetMs']) if station else None)
    rec = next((c for c in cands if c['source'] == 'recording_calibration' and c['state'] == 'confirmed'), None)
    rec_nonzero = rec is not None and abs(_offset_ms(rec)) >= ZERO_MS
    sdk = (station or {}).get('sdkHandShape') or {}
    sdk_bound = glove_clock.bound_sdk_delay(session)          # 00 「SDK 手形延迟」 profile bound at capture start
    constant = None                     # (source, offsetMs, extra) of a constant-offset source that applies
    if pick['overrideMs'] is not None:
        constant = ('manual_override', pick['overrideMs'], dict(by=pick['by'], at=pick['at']))
    elif pick['useRecordingTaps'] and taps and taps.get('state') == 'confirmed':
        constant = ('recording_taps', taps['offsetMs'], dict(rmsMs=taps.get('rmsMs'), accepted=taps.get('accepted')))
    elif not rec_nonzero and profile is not None:
        b = profile['body']
        constant = ('tap_clock_profile', float(b['offsetMs']), dict(device=b['device'], profileVersion=b['version'],
                                                                     profileSha256=b['sha256'], rmsMs=b.get('rmsMs'),
                                                                     boundBy=profile['binding'].get('source')))
    if constant is not None:
        src, off, extra = constant
        glove = dict(method='constant_offset', scale=1.0, rawOriginS=0.0, visualOriginS=off / 1000, offsetMs=round(off, 3),
                     cameraClock='host_receipt', **extra)
        state, source = 'confirmed', src
        validity = dict(taskRangeS=None)
    elif win is not None:
        fit = win['fit']
        glove = dict(method=fit['method'], scale=fit['scale'], rawOriginS=fit['rawOriginS'], visualOriginS=fit['visualOriginS'],
                     offsetMs=round((fit['visualOriginS'] - fit['rawOriginS']) * 1000, 3), anchors=fit.get('anchors'),
                     cameraClock=fit.get('cameraClock'), physicallyVerified=bool(fit.get('physicallyVerified')))
        state, source = 'confirmed', win['source']
        validity = dict(taskRangeS=fit.get('taskRangeS'))
    elif station is not None:
        glove = dict(method='constant_offset', scale=float(station.get('scale', 1.0)), rawOriginS=0.0,
                     visualOriginS=float(station['offsetMs']) / 1000, offsetMs=float(station['offsetMs']),
                     sigmaMs=station.get('sigmaMs'), stationStatus=station.get('status'),
                     stationValidated=bool(station.get('validated', False)))
        state, source = 'station_default', 'station_default'
        validity = dict(taskRangeS=None)
    else:
        glove, state, source, validity = None, 'none', None, dict(taskRangeS=None)
    pending = [c['source'] for c in cands if c['state'] == 'pending']
    post = next((c for c in cands if c['source'] == 'post_hoc' and c['state'] == 'confirmed'), None)
    used = (glove or {}).get('offsetMs')
    if taps is not None and taps.get('offsetMs') is not None and used is not None:
        taps = dict(taps, differsMs=round(taps['offsetMs'] - used, 2),
                    warning=abs(taps['offsetMs'] - used) > TAP_CHECK_WARN_MS and source != 'recording_taps')
    model = dict(schema=SCHEMA, version=VERSION, recordingId=session.name, state=state, source=source,
                 precedence=precedence or PRECEDENCE, pendingReviews=pending,
                 acceptPostHoc=pick['acceptPostHoc'], choice={k: pick[k] for k in ('by', 'at', 'default')},
                 postHocCandidateMs=round(_offset_ms(post), 3) if post else None,
                 overrideMs=pick['overrideMs'], useRecordingTaps=pick['useRecordingTaps'],
                 tapClockProfile=(dict(device=profile['body']['device'], version=profile['body']['version'],
                                       sha256=profile['body']['sha256'], offsetMs=profile['body']['offsetMs'],
                                       rmsMs=profile['body'].get('rmsMs')) if profile else None),
                 recordingTapCheck=({k: v for k, v in taps.items() if k != 'taps'} if taps else None),
                 glove=glove,
                 sdkHandShape=(dict(offsetMs=sdk_bound['body']['offsetMs'], basis=sdk_bound['body']['basis'],
                                    sigmaMs=sdk_bound['body'].get('sigmaMs'),
                                    validated=sdk_bound['body'].get('state') == 'confirmed',
                                    profile=dict(device=sdk_bound['body']['device'], version=sdk_bound['body']['version'],
                                                 sha256=sdk_bound['body']['sha256']))
                               if sdk_bound else
                               dict(offsetMs=sdk.get('offsetMs'), basis=sdk.get('basis'), sigmaMs=sdk.get('sigmaMs'),
                                    validated=bool(sdk.get('validated', False))) if sdk else None),
                 validity=validity,
                 candidates=[{k: v for k, v in c.items() if k != 'fit'} for c in cands],
                 inputs=dict(station=dict(file=station_path.name, sha256=_file_sha(station_path)),
                             tapSync=dict(file=TAP_FILE, sha256=_file_sha(session / TAP_FILE)),
                             choice=dict(file=CHOICE_FILE, sha256=_file_sha(session / CHOICE_FILE)),
                             **{c['source']: dict(file=c['file'], sha256=c.get('fileSha256')) for c in cands}))
    if profile and profile.get('unified'):
        from ego_capture import timing_profiles
        model['inputs']['timingProfile'] = dict(file=timing_profiles.FILE, sha256=_file_sha(session / timing_profiles.FILE))
    model['sha256'] = _canonical({k: v for k, v in model.items() if k != 'sha256'})
    return model


TAP_FILE = 'tap-sync.jsonl'
TAP_CHECK_WARN_MS = 20.0          # a recording's own taps differing from the used offset by more -> QC warning


def _bound_profile(session):
    from ego_capture import visuotactile_clock_profiles as vcp, timing_profiles
    try:
        return timing_profiles.project(session, 'pressureToVideo') or vcp.resolve(Path(session).name)
    except (OSError, ValueError, KeyError):
        return None


def recording_tap_check(session):
    """tap_sync.session_fit of a recording with its own start/end taps (cached by file stamps), else None."""
    session = Path(session)
    path = session / TAP_FILE
    if not path.is_file():
        return None
    stamps = tuple((n, (session / n).stat().st_mtime_ns, (session / n).stat().st_size)
                   for n in (TAP_FILE, 'glove.bin', 'glove-reads.csv', 'metadata.json') if (session / n).is_file())
    key = (str(session), stamps)
    if key not in _TAP_CACHE:
        from ego_capture import tap_sync
        try:
            _TAP_CACHE[key] = tap_sync.session_fit(session)
        except (OSError, ValueError, KeyError) as error:
            _TAP_CACHE[key] = dict(state='none', reason=str(error))
        while len(_TAP_CACHE) > 16:
            _TAP_CACHE.pop(next(iter(_TAP_CACHE)))
    return _TAP_CACHE[key]


_TAP_CACHE = {}


def map_touch_time(time_s, model):
    """Glove receipt time -> video time under the model (identity without a glove mapping)."""
    g = (model or {}).get('glove')
    if not g:
        return time_s
    return g['visualOriginS'] + (time_s - g['rawOriginS']) * g['scale']


def timing_for_recording(session, metadata=None):
    """(timing, camera clock, camera clock path) in the shape of contact_calibration.timing_for_recording, from the
    effective model -- the drop-in for consumers (01 interval inputs, input details, events). A confirmed model is
    returned as status 'applied' on the axis the consumer uses: with a QR camera clock the host-receipt anchors are moved
    onto that camera axis (contact_calibration.review_camera_axes), so a post-hoc review is no longer rejected as
    'incompatible_clocks'. Otherwise status is the model state (identity mapping), with the model sha for binding."""
    from ego_capture import contact_calibration as cc
    from visuotactile.pipeline import read_json
    session = Path(session)
    meta = metadata if metadata is not None else read_json(session / 'metadata.json')
    model = effective(session, meta)
    camera, source = cc.capture_camera_clock(session)
    g = model.get('glove')
    base = dict(timeModelSha256=model['sha256'], timeModelSource=model['source'], timeModelState=model['state'])
    if model['state'] != 'confirmed' or not g:
        return dict(base, status=model['state'] if model['state'] != 'confirmed' else 'not_requested'), camera, source
    raw0, vis0, scale = g['rawOriginS'], g['visualOriginS'], g['scale']
    anchors = g.get('anchors') or []
    if camera is not None and g.get('cameraClock') == 'host_receipt' and len(anchors) >= 2:
        host_axis, camera_axis = cc.review_camera_axes(session, meta, camera)
        a, b = anchors[0], anchors[-1]
        va, vb = (float(cc.move_between_camera_axes(x['visualS'], host_axis, camera_axis)) for x in (a, b))
        scale = (vb - va) / (b['rawS'] - a['rawS'])
        raw0, vis0 = a['rawS'], va
    task = (model.get('validity') or {}).get('taskRangeS') or [0.0, float(meta.get('duration_s') or 0.0)]
    return dict(base, status='applied', method=g['method'], scale=scale, rawOriginS=raw0, visualOriginS=vis0,
                anchors=anchors, source=model['source'], taskRangeS=list(task),
                offsetMs=round((vis0 - raw0) * 1000, 3),
                cameraClock=source.name if (camera is not None and source is not None) else 'host_receipt',
                physicallyVerified=bool(g.get('physicallyVerified'))), camera, source
