"""01 delivery annotation exoCamera (ego-01-exo-camera-v1, 2026-11-30): the optional fixed EXO camera of a recording as
a camera input for downstream nodes - video, every EXO frame's time on the 01 grid clock, intrinsics and the
board-registered T_world_from_camera. It carries no wrist observations (those stay in exoObservations / fusedWrists).

Always written on a delivery: a recording without a usable EXO camera gets present=false with a reason, so a method
that declares the input 'exoCamera' always finds a block and a sha256 (an EXO camera added later moves that sha256 and
makes such a result stale, as it should). Like the other annotations it is excluded from deliverySha256; a method reads
it by declaring 'exoCamera' (workflow_freshness.ANNOTATION_INPUTS). Schema: tmp/exo-camera-port-schema.md."""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[2] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[2] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from . import exo_wrists

SCHEMA = 'ego-01-exo-camera-v1'


def canonical(value):
    data = json.dumps({k: v for k, v in value.items() if k != 'sha256'}, sort_keys=True, separators=(',', ':'),
                      allow_nan=False, ensure_ascii=False)
    return hashlib.sha256(data.encode('utf-8')).hexdigest()


def declared_cameras(session):
    """EXO camera roles the recording declares (capture sources / mono EXO profiles / saved live EXO videos)."""
    try:
        meta = json.loads((Path(session) / 'metadata.json').read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return []
    return sorted(set(((meta.get('capture_sources') or {}).get('exo') or {}))
                  | set(((meta.get('recording_world') or {}).get('mono_exo_profiles') or {}))
                  | {r for r, row in (meta.get('exo_live') or {}).items() if (row or {}).get('status') == 'saved'})


def video_info(path):
    """{width, height, fps, codec, durationS} of the EXO video from its container (no decoding)."""
    import av
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        rate = stream.average_rate
        duration = float(stream.duration * stream.time_base) if stream.duration else None
        return dict(width=int(stream.width), height=int(stream.height), fps=round(float(rate), 4) if rate else None,
                    codec=stream.codec_context.name, durationS=round(duration, 4) if duration else None)


def intrinsics_block(doc, project):
    ref = doc['intrinsics']
    path = _data_root.join(Path(project), ref['path'])
    body = json.loads(path.read_text(encoding='utf-8'))['intrinsics']
    if exo_wrists.sha256_file(path) != ref['sha256']:
        raise ValueError('EXO 内参文件与观测记录的 sha256 不一致')
    stamp = re.match(r'(\d{4}-\d\d-\d\d)_(\d\d)-(\d\d)-(\d\d)', path.name)
    return dict(model=body['model'], width=int(body['image_size'][0]), height=int(body['image_size'][1]),
                K=np.asarray(body['K'], float).reshape(3, 3).tolist(), D=[float(v) for v in body['D']],
                holdoutRmsPx=ref.get('holdoutRmsPx', body.get('holdout_rms_px')), fitSource=body.get('source'),
                path=ref['path'].replace('\\', '/'), sha256=ref['sha256'],
                calibratedAt=f'{stamp[1]}T{stamp[2]}:{stamp[3]}:{stamp[4]}' if stamp else None)


def absent(reason, declared):
    block = dict(schema=SCHEMA, present=False, reason=reason, declaredCameras=declared)
    block['sha256'] = canonical(block)
    return block


def delivery_exo_camera(manifest, session, *, project):
    """The exoCamera block for a delivery (never None; present=false with a reason when there is no EXO camera)."""
    session = Path(session)
    declared = declared_cameras(session)
    doc = exo_wrists.read(session)
    if doc is None:
        return absent('exo_not_integrated' if declared else 'no_exo_camera', declared)
    rel = lambda p: str(_data_root.rel(Path(p).resolve(), Path(project).resolve())).replace('\\', '/')
    video_path = session / doc['video']['path']
    basis = exo_wrists.grid_clock_basis(manifest)
    times, shift = exo_wrists.exo_match_times(doc, basis)
    clock = (doc.get('timestamps') or {}).get('clock')
    clock = clock if isinstance(clock, dict) else {}
    model = clock.get('mode') or ('qr_offset_and_drift' if clock.get('qr') else 'uncorrected_receipt')
    ext = doc['extrinsics']
    block = dict(
        schema=SCHEMA, present=True, role=doc['role'], camera=doc['camera'], declaredCameras=declared,
        video=dict(path=rel(video_path), sha256=doc['video']['sha256'], frames=int(doc['video']['frames']),
                   **video_info(video_path)),
        timestamps=dict(path=rel(session / doc['timestamps']['path']), sha256=doc['timestamps']['sha256']),
        clock=dict(model=model, gridBasis=basis, exoShiftMs=round(shift * 1000, 3),
                   sigmaMs=clock.get('sigmaMs'), latencyMs=clock.get('latencyMs'), qr=bool(clock.get('qr')),
                   source=clock.get('source'), measuredOn=clock.get('measuredOn'),
                   medianAbsResidualMs=clock.get('medianAbsResidualMs'),
                   rule='timeS[i] = EXO frame i on the 01 grid clock (sampling.frames[].time_s): exposure time on an '
                        'exposure grid, exposure + exoShiftMs on a receipt grid (exo_wrists.exo_match_times)'),
        frames=dict(count=len(doc['frames']),
                    timeS=[None if not np.isfinite(t) else round(float(t), 5) for t in times]),
        intrinsics=intrinsics_block(doc, project),
        extrinsics=dict(T_world_from_camera=ext['T_world_from_camera'], boardRmsPx=ext.get('boardRmsPx'),
                        source=ext.get('source'), status=ext.get('status'), samples=ext.get('samples'),
                        calibratedAt=dict(kind='recorded_live_anchor',
                                          anchorHostMonoNs=sorted(ext.get('anchorIds') or {})),
                        offlineBoardCheck=ext.get('offlineBoardCheck'), warnings=ext.get('warnings') or []),
        world='same as worldFrame (table ChArUco board)',
        convention='p_world = T_world_from_camera @ p_camera (OpenCV camera axes: x right, y down, z forward), metres')
    block['sha256'] = canonical(block)
    return block
