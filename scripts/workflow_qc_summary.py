"""QC evidence on the immutable node 01 frame grid, from already published indexes."""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
from pathlib import Path

from workflow_input_details import _artifact, _bound_matches, _head_frames
from workflow_segments import read

SCHEMA = 'ego-01-qc-summary-v1'
FILENAME = 'qc-summary.json'


def _world_coverage(manifest, frames, project):
    from workflow_alignment import _read
    from workflow_delivery import sha256_file

    world = manifest.get('worldFrame') or {}
    valid, source_sha, matches_delivery = set(), None, None
    if world.get('worldId') and world.get('status') == 'available':
        path = _data_root.join(project, world['path'])
        if path.is_file():
            value = _read(path)
            inputs = value.get('inputs') or {}
            same_capture = (
                value.get('worldId') == world['worldId']
                and (value.get('recordingId') or inputs.get('recordingId')) == manifest['recordingId']
                and all(inputs.get(key) == world.get(key) for key in ('calibrationSha256', 'pairsSha256', 'headStereoProfile'))
            )
            if same_capture:
                source_sha = sha256_file(path)
                matches_delivery = source_sha == world.get('sha256')
                valid = {str(row['leftDeviceNs']) for row in value['frames'] if row.get('cameraFromWorld')}
    mask = [str(row.get('left_device_ns')) in valid for row in frames]
    return dict(validFrames=sum(mask), totalFrames=len(frames), mask=mask, sourceSha256=source_sha,
                matchesDelivery=matches_delivery)

def _exo_cameras(segment, manifest, metadata, frames, display, project):
    from ego_capture.exo_review import views
    from ego_capture.qr_sync import AUTO_REPORT

    session = segment.session.resolve()
    selection = _artifact(session.parent.parent / 'intake' / (session.name + '.json'))
    imported = _artifact(session / 'derived/exo-session.json')
    if selection.get('exo_auto') and imported.get('selection_version') != selection.get('selection_saved_at_ns'):
        imported = {}
    live = _artifact(session / 'derived' / AUTO_REPORT)
    bound = manifest.get('exoCamera') or {}
    declared = set(((metadata.get('capture_sources') or {}).get('exo') or {})) | set(bound.get('declaredCameras') or [])
    if not declared and not imported and not metadata.get('exo_live'):
        return []
    grid = {int(row['left_device_ns']): row['time_s'] for row in frames if row.get('left_device_ns') is not None}
    exposures = None
    cameras = []
    for track in views(session, metadata, imported, live):
        indices = dict()
        source_id = getattr(track, 'version', None)
        sync = track.sync
        if track.path and track.index[1]:
            video = bound.get('video') or {}
            count = video.get('frames')
            fixed = None
            if (bound.get('present') and track.id == bound.get('role') and video.get('path')
                    and _data_root.join(project, video['path']).resolve() == track.path and type(count) is int and count > 0):
                fixed = _bound_matches(bound, range(count), grid, track.match_tolerance)
            if fixed is not None:
                indices = fixed
                source_id = video.get('sha256') or source_id
                sync = (bound.get('clock') or {}).get('model') or sync
            else:
                if exposures is None:
                    exposures, _ = _head_frames(segment, manifest['sampling'], display)
                for ns in grid:
                    i = track.frame_index(track.head_time(ns, exposures.get(ns), metadata))
                    if i is not None:
                        indices[ns] = track.source_frame_indices[i] if track.source_frame_indices else i
        matched = [indices.get(int(ns)) if ns is not None else None
                   for ns in (row.get('left_device_ns') for row in frames)]
        cameras.append(_exo_row(track.id, sync, source_id, matched))
        declared.discard(track.id)
    cameras.extend(_exo_row(role, 'unavailable', None, [None] * len(frames)) for role in sorted(declared))
    return cameras


def _exo_row(role, sync, source_id, indices):
    matched = [i for i in indices if i is not None]
    return dict(role=role, sync=sync, sourceId=source_id, matchedSlots=len(matched),
                uniqueSourceFrames=len(set(matched)), sourceFrameIndices=indices)


def build_summary(manifest, segment, project):
    from workflow_delivery import time_model_block
    from ego_capture.stereo_display import load_stereo_display

    frames = manifest['sampling']['frames']
    session = segment.session
    metadata = read(session / 'metadata.json')
    display = load_stereo_display(session)
    images = (manifest['ports'].get('images') or {})
    preview = images.get('previewIndex') or images
    eyes = (display or {}).get('eyes') or ({}, {})
    cache = any(str(row.get('left_device_ns')) in eyes[0] and str(row.get('right_device_ns')) in eyes[1] for row in frames)
    playable = bool(frames) and (cache or bool(images.get('status') == 'ready' and preview.get('path')
                                               and _data_root.join(project, preview['path']).is_file()))
    world = _world_coverage(manifest, frames, project)
    cameras = _exo_cameras(segment, manifest, metadata, frames, display, project)
    model = time_model_block(session)
    clock = {k: model[k] for k in ('state', 'source', 'sha256')}
    published = manifest.get('timeModel')
    clock['matchesDelivery'] = published.get('sha256') == clock['sha256'] if published else None
    return dict(schema=SCHEMA, **segment.identity(), samplingIdentitySha256=manifest['samplingIdentitySha256'],
                playback=dict(available=playable, source=('stereo_cache' if cache else 'recorded_images') if playable else None),
                timeModel=clock, world=world, exo=dict(cameras=cameras),
                nextAction='open_clip' if playable else 'prepare_playback')


def write_summary(manifest, segment, folder, project):
    from workflow_delivery import sha256_file
    from workflow_spatial_reference import publish

    project = Path(project).resolve()
    path = Path(folder).resolve() / FILENAME
    value = build_summary(manifest, segment, project)
    publish(path, value)
    ref = _data_root.rel(path, project) if _data_root.within(path, project) else path
    return dict(schema=SCHEMA, path=ref.as_posix(), sha256=sha256_file(path))
