"""Glove <-> camera clock alignment delivered by 01 (touch.clockAlignment / handSamples.clockAlignment).

Glove samples carry the recording computer's receipt time (serial), cameras their own device clock; nothing syncs
them in hardware. The mapping from glove raw time to the camera (visual) time line, by precedence:
  applied          recording-time contact calibration (task-boundary review, contact_calibration.tactile_alignment)
  post_hoc         事后校准 pairs confirmed after the recording (same manual_bracketing_linear_v1 fit)
  station_default  the station's default glove offset (STATION_FILE; validated = false)
  none             nothing known
01 delivers the mapping only; consumers apply visual_s = visualOriginS + (raw_s - rawOriginS) * scale
(station_default: visual_s = raw_s + offsetMs / 1000).
"""
from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATION_FILE = ROOT / 'outputs/capture-station/glove-clock-station.json'
SCHEMA = 'ego-glove-clock-station-v1'


def _canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def station_default(path=STATION_FILE):
    """The station default glove offset {offsetMs, scale, setBy, setAt, note} or None."""
    path = Path(path)
    if not path.is_file():
        return None
    value = json.loads(path.read_text(encoding='utf-8'))
    if value.get('schema') != SCHEMA or not isinstance(value.get('offsetMs'), (int, float)):
        raise ValueError('站点手套时间偏差文件格式不对')
    return value


def set_station_default(offset_ms, *, set_by, note='', path=STATION_FILE):
    if not isinstance(offset_ms, (int, float)) or not -1000 <= offset_ms <= 1000:
        raise ValueError('手套时间偏差需在 -1000..1000 ms')
    value = dict(schema=SCHEMA, offsetMs=float(offset_ms), scale=1.0, validated=False, setBy=set_by, note=note,
                 setAt=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding='utf-8')
    return value


def clock_alignment(session, metadata=None, *, station_path=STATION_FILE):
    """The glove clock mapping 01 delivers for a recording (see module docstring)."""
    from visuotactile.pipeline import read_json
    from . import time_model
    session = Path(session)
    metadata = metadata if metadata is not None else read_json(session / 'metadata.json')
    # 2026-12-01: the one per-recording time model (time_model.effective: capture-time review / accepted post-hoc review /
    # station value, owner rule) -- the same model 01's interval inputs, input details and events use
    try:
        model = time_model.effective(session, metadata, station_path=station_path)
    except (OSError, ValueError, KeyError):
        model = dict(state='unavailable', sha256=None)
    fit = dict(status='applied', source=model['source'], **(model.get('glove') or {})) if model['state'] == 'confirmed' else         {'status': 'awaiting_pairs' if model.get('pendingReviews') else 'not_requested'}   # as tactile_alignment reported
    if fit.get('status') == 'applied':
        post_hoc = fit.get('source') == 'post_hoc'
        entry = dict(status='post_hoc' if post_hoc else 'applied', method=fit.get('method'), scale=fit['scale'],
                     rawOriginS=fit['rawOriginS'], visualOriginS=fit['visualOriginS'],
                     offsetMs=round((fit['visualOriginS'] - fit['rawOriginS']) * 1000, 3), anchors=fit.get('anchors'),
                     source='contact-calibration-posthoc.json' if post_hoc else 'contact-calibration-review.json',
                     cameraClock=fit.get('cameraClock'), validated=False, timeModelSha256=model['sha256'])
    else:
        station = station_default(station_path)
        if station is not None:
            entry = dict(status='station_default', method='constant_offset', scale=float(station.get('scale', 1.0)),
                         offsetMs=float(station['offsetMs']), rawOriginS=0.0, visualOriginS=float(station['offsetMs']) / 1000,
                         anchors=None, source=dict(file=Path(station_path).name, setBy=station.get('setBy'),
                                                   setAt=station.get('setAt')),
                         validated=bool(station.get('validated', False)), recordingCalibration=fit.get('status'),
                         stationStatus=station.get('status'), sigmaMs=station.get('sigmaMs'))
        else:
            entry = dict(status='none', method=None, scale=None, offsetMs=None, anchors=None, source=None,
                         validated=False, recordingCalibration=fit.get('status'))
    entry['sha256'] = _canonical({k: v for k, v in entry.items() if k != 'sha256'})
    return entry


# ---- SDK hand shape (openxr_skeleton.jsonl) on the glove receipt clock ------------------------------------------
# host_mono_ns of a skeleton record is the bridge stdout arrival (visuotactile/devices.py:294), ~68 ms after the glove
# receipt. bridge_timestamp_sec is the host wall clock at the glove frame push (devices.py:814, passed through
# qnbot_retarget_bridge.py:529-534/:493). It is put on the host mono clock with the recording's own wall/mono pairs
# (glove-reads.csv, both taken at devices.py:486) and the station SDK filter lag (sdkHandShape.offsetMs) is removed.
# Every reader of SDK hand-shape times uses hand_shape_mono_ns / hand_shape_time_s; no copies of the formula.

def wall_to_mono(session, *, stream='glove', index_bytes=None):
    """wall_ns = mono_ns + wallMinusMonoNs + driftNsPerS * (mono_ns - monoRefNs) / 1e9, fitted on glove-reads.csv.
    Median based, so mapped times carry the same mean mono-tick bias as the glove receipts."""
    import numpy as np
    path = Path(session) / f'{stream}-reads.csv'
    if not path.is_file():
        return None
    if index_bytes is None:
        index = path
    else:
        from io import BytesIO
        with path.open('rb') as handle:
            index = BytesIO(handle.read(index_bytes))
    r = np.loadtxt(index, delimiter=',', skiprows=1, usecols=(0, 1), dtype=np.int64, ndmin=2)
    if len(r) < 10:
        return None
    d = r[:, 0] - r[:, 1]
    base = int(np.median(d))
    ref = int(r[0, 1])
    slope, c0 = np.polyfit((r[:, 1] - ref) / 1e9, (d - base).astype(float), 1)
    return dict(wallMinusMonoNs=base + int(round(c0)), driftNsPerS=float(slope), monoRefNs=ref, pairs=int(len(r)))


def bridge_mono_ns(bridge_timestamp_sec, mapping):
    """bridge_timestamp_sec (host wall clock at the glove frame push) on the host mono clock."""
    wall = float(bridge_timestamp_sec) * 1e9
    mono = wall - mapping['wallMinusMonoNs']
    return int(round(mono - mapping['driftNsPerS'] * (mono - mapping['monoRefNs']) / 1e9))


def hand_shape_alignment(session, *, station_path=STATION_FILE):
    """handShape.clockAlignment for any capture recording (no recording-id gate). None without a station
    sdkHandShape (basis bridge_timestamp_sec) or a wall/mono mapping: readers then keep host_mono_ns."""
    bound = bound_sdk_delay(session)
    mapping = wall_to_mono(session)
    if mapping is None and bound and bound.get('unified'):
        mapping = wall_to_mono(session, stream='glove_right')
    if bound is not None and mapping is not None:
        # 2026-12-01: the SDK 手形延迟 profile bound at capture start (00 card); unbound recordings keep the station value
        b = bound['body']
        entry = dict(status='profile', method='bridge_timestamp_constant_offset', basis='bridge_timestamp_sec',
                     offsetMs=float(b['offsetMs']), sigmaMs=b.get('sigmaMs'), wallToMono=mapping,
                     reference='glove receipt clock (touch / handSamples)', validated=b.get('state') == 'confirmed',
                     source=dict(profile='station-timing' if bound.get('unified') else 'sdk-hand-delay',
                                 device=b['device'], version=b['version'], sha256=b['sha256'],
                                 origin=b.get('origin'), state=b.get('state')))
        entry['sha256'] = _canonical({k: v for k, v in entry.items() if k != 'sha256'})
        return entry
    station = station_default(station_path)
    sdk = (station or {}).get('sdkHandShape')
    if not sdk or mapping is None or sdk.get('basis') != 'bridge_timestamp_sec':
        return None
    entry = dict(status='station_default', method='bridge_timestamp_constant_offset', basis='bridge_timestamp_sec',
                 offsetMs=float(sdk['offsetMs']), sigmaMs=sdk.get('sigmaMs'), wallToMono=mapping,
                 reference='glove receipt clock (touch / handSamples)', validated=bool(sdk.get('validated', False)),
                 source=dict(file=Path(station_path).name, setBy=station.get('setBy'), setAt=station.get('setAt')))
    entry['sha256'] = _canonical({k: v for k, v in entry.items() if k != 'sha256'})
    return entry


def bound_sdk_delay(session):
    """{body, binding} of the SDK 手形延迟 profile bound to the recording (sdk_hand_delay_profiles), else None."""
    from ego_capture import sdk_hand_delay_profiles as sdp, timing_profiles
    try:
        return timing_profiles.project(session, 'sdkToPressure') or sdp.resolve(Path(session).name)
    except (OSError, ValueError, KeyError):
        return None


_SESSION_CLOCKS = {}


def session_hand_shape_clock(session, *, station_path=STATION_FILE):
    """hand_shape_alignment(session), cached on the glove-reads.csv and station file stamps (for readers without a
    01 delivery: capture inputs, station review, ego export)."""
    session, station_path = Path(session), Path(station_path)
    from ego_capture import sdk_hand_delay_profiles as sdp, timing_profiles
    stamp = tuple(p.stat().st_mtime_ns if p.is_file() else None
                  for p in (session / 'glove-reads.csv', session / 'glove_right-reads.csv', session / timing_profiles.FILE,
                            station_path, sdp.bindings_path()))
    key = (str(session), str(station_path))
    hit = _SESSION_CLOCKS.get(key)
    if hit is None or hit[0] != stamp:
        hit = _SESSION_CLOCKS[key] = (stamp, hand_shape_alignment(session, station_path=station_path))
    return hit[1]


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
