"""Edit the workbench's registered capture intervals without changing recordings."""
from threading import Lock

from workflow_segments import Segments, _registry_lock, read


_EDIT_LOCK = Lock()


class _RevisedCatalog(Segments):
    """Let the usual 01 writer resolve the candidate before the catalog publishes it."""

    def __init__(self, segments, entries, previous, revised):
        super().__init__(segments.viewer, segments.project, segments.registry,
                         capture_root=segments.capture_root, standalone=segments.standalone)
        self._entries = [revised if row.key == previous.key else row for row in entries]

    def items(self, catalog=None):
        return list(self._entries)


def superseded_ranges(segments, recording_id):
    """Hide an edited range only while its replacement is still registered."""
    path = segments.registry / recording_id / 'segments.json'
    if not path.is_file():
        return []
    rows = read(path).get('segments', [])
    covered = {(row['id'], row['start_s'], row['end_s']) for row in rows
               if not row.get('deleted') and row.get('recorded_status') == 'recorded'}
    superseded = []
    for row in reversed(rows):
        replacement = row.get('reviewReplacementBounds')
        links = row.get('reviewReplacements') or ([[row['id'], *replacement]] if replacement else [])
        if not row.get('deleted') or not any(tuple(link) in covered for link in links):
            continue
        start, end = row['start_s'], row['end_s']
        covered.add((row['id'], start, end))
        superseded.append(dict(startS=start, endS=end))
    return superseded


def _prepare_revision(revised, catalog, preview_root):
    from workflow_capture_inputs import capture_inputs

    quality = read(revised.session / 'derived/quality.json')
    if quality.get('session_id') != revised.recording_id or not quality.get('stereo_pairs_paired'):
        raise ValueError('请先整理本次录制的双目数据')
    if catalog.standalone:
        capture_inputs(revised, project=preview_root)
        return 'observations_ready'

    from workflow_alignment import NOT_ALIGNED, RECORDING_WORLD, segment_world

    has_recording_world = (revised.session / 'derived' / RECORDING_WORLD).is_file()
    if has_recording_world:
        _, _, problem = segment_world(revised)
        stale = problem not in (None, NOT_ALIGNED)
    else:
        stale = capture_inputs(revised, project=preview_root).get('worldFrame', {}).get('status') == 'stale'
    if stale:
        raise ValueError('录制的标定或帧索引已更新，请先重新整理')
    if not has_recording_world or not (revised.session / 'derived/world-reference.json').is_file():
        return None

    from workflow_delivery import write_delivery

    _, delivery = write_delivery(revised.key, viewer=catalog.viewer, segments=catalog, project=catalog.project)
    if (delivery.get('sampling') or {}).get('gridSource') == 'full_rate_packets':
        from workflow_frame_cache import ensure_cache

        ensure_cache([revised.key], catalog, workers=1)
    return delivery.get('status')


def publish_timeline(segments, session, replacements, clips, publisher, *, nonoverlapping=False):
    """Commit a group of interval edits, then prepare their 01 deliveries asynchronously."""
    from workflow_capture_inputs import publish_json
    from workflow_segments import display_fields
    from .manual_events import copy_custom_events, copy_revised_events

    if (not isinstance(replacements, list) or not isinstance(clips, list)
            or not replacements and not clips or len(replacements) + len(clips) > 100
            or nonoverlapping and replacements):
        raise ValueError('请选择要交接的片段')
    if clips:
        quality = read(session / 'derived/quality.json')
        if quality.get('session_id') != session.name or not quality.get('stereo_pairs_paired'):
            raise ValueError('请先整理本次录制的双目数据')

    path = segments.registry / session.name / 'segments.json'
    with _registry_lock:
        entries = segments.items()
        old = {}
        for ref in replacements:
            if (not isinstance(ref, dict) or ref.get('recordingId') != session.name
                    or not ref.get('clip') or not ref.get('segmentRevision')):
                raise ValueError('请刷新并重新选择已登记片段')
            item = segments.resolve(ref, entries)
            if (item.legacy or item.session.resolve() != session.resolve()
                    or item.row.get('recording_format', 'capture') != 'capture' or item.key in old):
                raise ValueError('只能调整本次录制中的不同已登记片段')
            old[item.key] = item
        if segments.is_removed(session.name):
            raise ValueError('该录制已从工作流移除')

        existing = [row for row in entries if row.recording_id == session.name and row.key not in old]
        taken = {row.segment_id for row in existing}
        occupied = [(row.row['start_s'], row.row['end_s']) for row in existing] if nonoverlapping else []
        revised = []
        for clip in clips:
            if not isinstance(clip, dict):
                raise ValueError('无效的片段')
            name, category = clip.get('name'), clip.get('category', 'normal')
            if category not in ('normal', 'miss', 'adjust', 'abort', 'reference', 'sync', 'hand_identity'):
                raise ValueError('无效的片段类别')
            item = segments.row(session.name, dict(id=name, start_s=clip.get('start_s'), end_s=clip.get('end_s'),
                category=category, recorded_status='recorded', **display_fields(clip.get('label'), clip.get('source'))))
            if name in taken:
                raise ValueError(f'已有同名片段 {name}，请重新选段')
            start, end = item.row['start_s'], item.row['end_s']
            if nonoverlapping and any(start < hi and lo < end for lo, hi in occupied):
                raise ValueError('已有片段覆盖该区间，请刷新时间轴后重试')
            taken.add(name)
            occupied.append((start, end))
            revised.append(item)

        document = read(path) if path.is_file() else dict(schema='ego-workflow-segments-v1',
                                                         recordingId=session.name, segments=[])
        rows = document['segments']
        previous = {row.segment_id: row for row in old.values()}
        successors = [[item.segment_id, item.row['start_s'], item.row['end_s']] for item in revised]
        renewed = {item.key: item for item in revised}
        for index, row in enumerate(rows):
            original = previous.get(row.get('id'))
            if not original or row.get('deleted') or row.get('recorded_status') != 'recorded':
                continue
            if original.key in renewed:
                rows[index] = renewed[original.key].row
            else:
                row.update(deleted=True, retiredByReview=True)
                if successors:
                    row['reviewReplacements'] = successors

        pending = [(item, publisher.reserve(item, True)) for item in revised if item.key not in old]
        for item, _ in pending:
            rows.append(item.row)
        publish_json(path, document)

    for item, job in pending:
        publisher.enqueue(item, job)
    result = dict(clips=[item.identity() for item in revised], removed=len(set(old) - set(renewed)))
    try:
        for item, _ in pending:
            start, end = item.row['start_s'], item.row['end_s']
            copy_custom_events(session, item.segment_id, start, end)
            for source in old.values():
                copy_revised_events(session, source.segment_id, source.row, item.row, target_name=item.segment_id)
    except (OSError, ValueError, KeyError, TypeError):
        result['manualEventsWarning'] = '片段已更新，部分手动标注仍保存在原区间。'
    return result


def change_segment(segments, session, identity, action, *, start=None, end=None, preview_root=None):
    """Compare the active revision, stage its replacement, then atomically switch the catalog."""
    from workflow_capture_inputs import publish_json

    if action not in ('edit', 'delete') or not isinstance(identity, dict):
        raise ValueError('请选择要调整的已登记片段')
    if identity.get('recordingId') != session.name or not identity.get('clip') or not identity.get('segmentRevision'):
        raise ValueError('请刷新并重新选择片段')

    path = segments.registry / session.name / 'segments.json'
    with _EDIT_LOCK:
        with _registry_lock:
            entries = segments.items()
            previous = segments.resolve(identity, entries)
            if previous.legacy or previous.session.resolve() != session.resolve() or (
                    previous.row.get('recording_format', 'capture') != 'capture'):
                raise ValueError('只能修改本次录制的已登记片段')
            revised = None
            if action == 'edit':
                revised = segments.row(session.name, dict(previous.row, start_s=start, end_s=end))
                if revised.key == previous.key:
                    return dict(previous.identity(), unchanged=True)

        delivery_status = None
        if revised:
            pending = _RevisedCatalog(segments, entries, previous, revised)
            delivery_status = _prepare_revision(revised, pending, preview_root or segments.project)

        with _registry_lock:
            current = segments.resolve(identity)
            if current.row != previous.row or (revised and segments.row(session.name, revised.row).key != revised.key):
                raise ValueError('录制设置或片段已变化，请刷新重试')
            document = read(path)
            rows = document['segments']
            active = next(row for row in rows if row['id'] == previous.segment_id and not row.get('deleted')
                          and row.get('recorded_status') == 'recorded')
            active.update(deleted=True, retiredByReview=True)
            if revised:
                active['reviewReplacementBounds'] = [revised.row['start_s'], revised.row['end_s']]
                rows.append(revised.row)
            publish_json(path, document)

        if revised is None:
            return dict(previous.identity(), deleted=True)
        result = dict(revised.identity(), deliveryStatus=delivery_status)
        from .manual_events import copy_revised_events

        try:
            copy_revised_events(session, previous.segment_id, previous.row, revised.row)
        except (OSError, ValueError, KeyError, TypeError):
            result['manualEventsWarning'] = '已更新片段。原有手动标注仍保存在原区间。'
        return result
