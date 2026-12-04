"""Resolve a workflow segment and its reviewed recording without alias fallback."""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from threading import RLock

_registry_lock = RLock()
_ITEMS_CACHE = {}          # Segments.items() per (viewer, project, registry, ...) -> (file stamps, entries)

ROOT = Path(__file__).resolve().parents[1]
VIEWER = ROOT / 'outputs/toporetarget-human-pilot-20261026/viewer'
# 2026-12-01: Segments.row reads paused ranges from visuotactile (code); 8796 task subprocesses start with only
# scripts/ on sys.path, so make code/ importable here (idempotent) instead of in every caller.
if str(ROOT / 'code') not in __import__('sys').path:
    __import__('sys').path.append(str(ROOT / 'code'))
IDENTIFIER = re.compile(r'[a-z0-9][a-z0-9_-]{0,95}')
PUBLICATION_FILE = 'publication-01.json'


def publication_path(viewer, key):
    return _data_root.data_dir(Path(viewer)) / 'computed' / key / PUBLICATION_FILE


def input_publication(segment, viewer=VIEWER):
    try:
        state = read(publication_path(viewer, segment.key))
        if state.get('clip') == segment.key and state.get('segmentRevision') == segment.revision:
            return state
    except (OSError, ValueError, AttributeError):
        pass
    return None


def publication_block(segment, viewer=VIEWER):
    state = input_publication(segment, viewer)
    if state and state.get('state') != 'ready':
        if state['state'] in ('queued', 'running'):
            return '01 正在准备交付，请稍候'
        return state.get('reason') or '01 交付待就绪'
    return None


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def fingerprint(value):
    data = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def identifier(value):
    if not isinstance(value, str) or not IDENTIFIER.fullmatch(value):
        raise ValueError('Invalid recording or segment identifier')
    return value


@dataclass(frozen=True)
class Segment:
    key: str
    recording_id: str
    segment_id: str
    revision: str
    session: Path
    row: dict
    legacy: bool

    def identity(self):
        return dict(clip=self.key, recordingId=self.recording_id, segmentId=self.segment_id,
                    segmentRevision=self.revision)

    def public_row(self):
        return dict(self.row, **{**self.identity(), 'id': self.key, 'display_id': (
                                     'TouchScale · 白杯拿放' if self.row.get('recording_format')=='touchscale_rgbd'
                                     and self.row.get('label')=='Move the mug holding a small amount of water onto the coaster'
                                     else self.row.get('display_name', self.segment_id)),
                                 'session_id': self.recording_id, 'recording_id': self.recording_id,
                                 'registered_capture': not self.legacy})


class Segments:
    def __init__(self, viewer=VIEWER, project=ROOT, registry=None, *, capture_root=None, standalone=False):
        self.viewer = Path(viewer)
        self.project = Path(project).resolve()
        self.registry = Path(registry or _data_root.data_dir(self.project) / 'data/ego/derived')
        self.capture_root = Path(capture_root).resolve() if capture_root is not None else None
        self.standalone = standalone

    def removal_marker(self, recording):
        return self.registry / '.removed-recordings' / (identifier(recording) + '.json')

    def is_removed(self, recording):
        try:
            marker = read(self.removal_marker(recording))
        except FileNotFoundError:
            return False
        # Preparing the marker before moving the recording is safe on interruption.
        return marker['recordingId'] == recording and not _data_root.resolve(marker['sourcePath']).exists()

    def session(self, recording, source):
        identifier(recording)
        if self.is_removed(recording):
            raise ValueError('该录制已从工作流移除')
        if self.standalone and source != 'capture':
            raise ValueError('独立采集工作台只接受本站录制')
        if source == 'ego_raw':
            root = _data_root.data_dir(self.project) / 'data/ego/raw/sessions'
        elif source == 'touchscale_rgbd':
            root = _data_root.data_dir(self.project) / 'data/ego/external/touchscale'
        elif source == 'capture':
            if self.capture_root is None:
                root = _data_root.root() / 'sessions'          # capture_config output_root (mirror layout)
            else:
                root = self.capture_root / 'sessions'
        else:
            raise ValueError('Unknown recording origin')
        root = root.resolve()
        path = (root / recording).resolve()
        declared_root = (self.capture_root if source == 'capture' and self.capture_root
                         else _data_root.data_workspace().resolve())   # recordings are data (mirror layout)
        if not _data_root.within(root, declared_root) or path.parent != root:
            raise ValueError('Recording path escapes its declared source')
        metadata = read(path / 'metadata.json')
        if metadata.get('session_id') != recording:
            raise ValueError('Recording metadata identity differs')
        if metadata.get('status') not in {'saved', 'recorded', 'complete', 'completed', 'finished', 'closed'}:
            raise ValueError('Recording is not closed')
        return path, metadata

    def row(self, recording, row, *, legacy=False):
        name = identifier(row.get('id'))
        if row.get('deleted') or row.get('recorded_status') != 'recorded':
            raise ValueError('Segment is not published')
        for field in (('session_id',) if legacy else ('recording_id', 'session_id')):
            if row.get(field) not in (None, recording):
                raise ValueError('Segment belongs to a different recording')
        start, end = row.get('start_s'), row.get('end_s')
        if any(type(t) not in (int, float) or not math.isfinite(t) for t in (start, end)) or not 0 <= start < end:
            raise ValueError('Invalid recorded interval')
        source = 'ego_raw' if legacy else row.get('recording_format', 'capture')
        session, metadata = self.session(recording, source)
        if source == 'touchscale_rgbd' and metadata.get('recording_format') != source:
            raise ValueError('Imported recording format differs from the registered segment')
        if end > metadata['duration_s'] + .001:
            raise ValueError('Segment exceeds the original recording')
        if source == 'capture':
            from visuotactile.storage import paused_ranges

            if any(start < hi and end > lo for lo, hi in paused_ranges(metadata)):
                raise ValueError('片段跨越暂停区间，请在暂停前后分别选段。')
        if source == 'capture' and metadata.get('contact_calibration'):
            task = metadata['contact_calibration']
            lo, hi = task.get('task_start_s'), task.get('task_end_s')
            if not all(type(t) in (int, float) and math.isfinite(t) for t in (lo, hi)) or not lo <= start < end <= hi:
                raise ValueError('正式片段须位于开始任务与结束任务之间')
        # 2026-12-01: display-only fields (label, source) are not part of the segment identity, so naming or tagging a
        # segment never changes its key nor makes 02/03/04 results stale; rows without them hash exactly as before.
        keyed = {k: v for k, v in row.items() if k not in DISPLAY_FIELDS}
        revision = fingerprint(dict(recording=recording, segment=name, start=start, end=end,
                                   metadata=fingerprint(metadata), row=keyed))
        key = name if legacy else 'seg-' + revision[:32]
        return Segment(key, recording, name, revision, session, row, legacy)

    def catalog(self):
        if self.standalone:
            return {'clips': []}
        path = self.viewer / 'clip-catalog.json'
        return read(path) if path.is_file() else {'clips': []}

    def items(self, catalog=None):
        with _registry_lock:
            if catalog is not None:
                return self._items(catalog)
            # 2026-12-01 (load time): the index is rebuilt (catalog + every registry + every recording's metadata) on
            # each page request (75-120 ms); reuse it while none of the files it reads changed
            key = self._items_key()
            hit = _ITEMS_CACHE.get(key[0])
            if hit is not None and hit[0] == key[1]:
                return list(hit[1])
            entries = self._items(None)
            _ITEMS_CACHE[key[0]] = (key[1], entries)
            return list(entries)

    def _items_key(self):
        def stamp(path):
            try:
                st = path.stat()
                return (str(path), st.st_mtime_ns, st.st_size)
            except OSError:
                return (str(path), None, None)
        files = [self.viewer / 'clip-catalog.json', self.project / 'code/ego_capture/capture_config.json',
                 self.registry / '.removed-recordings']
        registries = sorted(self.registry.glob('*/segments.json'))
        files += registries
        roots = [_data_root.data_dir(self.project) / 'data/ego/raw/sessions', _data_root.data_dir(self.project) / 'data/ego/external/touchscale']
        try:
            config = read(self.project / 'code/ego_capture/capture_config.json')
            roots.append(self.capture_root / 'sessions' if self.capture_root else _data_root.join(self.project, config['output_root']) / 'sessions')
        except (OSError, ValueError, KeyError):
            pass
        names = {r.parent.name for r in registries}
        try:
            names.add(read(self.viewer / 'clip-catalog.json').get('primary_session') or '')
        except (OSError, ValueError):
            pass
        files += [root / name / 'metadata.json' for root in roots for name in sorted(names) if name]
        ident = (str(self.viewer), str(self.project), str(self.registry), str(self.capture_root), self.standalone)
        return ident, tuple(stamp(f) for f in files)

    def _items(self, catalog):
        catalog = self.catalog() if catalog is None else catalog
        entries = []
        primary = catalog.get('primary_session')
        if primary and self.is_removed(primary):
            primary = None
        for row in catalog['clips']:
            # Retired legacy clips stay in the catalog as history but are replaced by registered segments.
            if (row.get('session_id') == primary and not row.get('deleted') and not row.get('retired')
                    and row.get('recorded_status') == 'recorded'):
                entries.append(self.row(primary, row, legacy=True))
        for path in sorted(self.registry.glob('*/segments.json')):
            recording = identifier(path.parent.name)
            if self.is_removed(recording):
                continue
            if not _data_root.within(path.resolve(), self.registry.resolve()):
                raise ValueError('Segment registry path escapes its directory')
            data = read(path)
            if data.get('schema') != 'ego-workflow-segments-v1' or data.get('recordingId') != recording:
                raise ValueError('Segment registry identity differs')
            for row in data['segments']:
                if not row.get('deleted') and row.get('recorded_status') == 'recorded':
                    entries.append(self.row(recording, row))
        refs = {(s.recording_id, s.segment_id) for s in entries}
        if len(refs) != len(entries) or len({s.key for s in entries}) != len(entries):
            raise ValueError('Duplicate segment identity in workflow catalog')
        return entries

    def resolve(self, reference, entries=None):
        entries = self.items() if entries is None else entries
        if isinstance(reference, str):
            value = identifier(reference)
            result = [s for s in entries if s.key == value]
            # New names are reusable. A bare name may only resolve an
            # unambiguous historical URL or a canonical scoped key.
            if not value.startswith('seg-') and sum(s.segment_id == value for s in entries) > 1:
                raise ValueError('Ambiguous segment name. Select its recording.')
        elif isinstance(reference, dict):
            recording = identifier(reference.get('recordingId'))
            name = identifier(reference.get('segmentId'))
            result = [s for s in entries if s.recording_id == recording and s.segment_id == name]
            if result and (reference.get('clip', result[0].key) != result[0].key or
                           reference.get('segmentRevision', result[0].revision) != result[0].revision):
                raise ValueError('Segment revision or canonical key differs. Reload the recording.')
        else:
            raise ValueError('A recording segment identity is required')
        if len(result) != 1:
            raise ValueError('Unknown or unpublished recording segment')
        return result[0]

    def public_catalog(self):
        # 2026-12-01 (load time, 0.6-0.7 s per page load): reused while none of the files the rows read changed
        entries = self.items()                   # cached index (same catalog file, keyed by its mtime)
        key = (self._items_key(), tuple(self._row_stamps(s) for s in entries), self._recording_stamps())
        ident = ('public',) + key[0][0]
        hit = _ITEMS_CACHE.get(ident)
        if hit is not None and hit[0] == key:
            return hit[1]
        out = dict(self.catalog(), clips=[self.workflow_row(s) for s in entries], recordings=self.recordings(entries))
        _ITEMS_CACHE[ident] = (key, out)
        return out

    def _recording_stamps(self):
        """Every metadata.json recordings() lists (station captures, raw archives, TouchScale imports)."""
        try:
            config = read(self.project / 'code/ego_capture/capture_config.json')
            station = (self.capture_root / 'sessions') if self.capture_root else _data_root.join(self.project, config['output_root']) / 'sessions'
        except (OSError, ValueError, KeyError):
            station = None
        out = []
        for root in (station, _data_root.data_dir(self.project) / 'data/ego/raw/sessions', _data_root.data_dir(self.project) / 'data/ego/external/touchscale'):
            if root is None or not root.is_dir():
                continue
            for path in sorted(root.glob('*/metadata.json')):
                try:
                    st = path.stat()
                    out.append((str(path), st.st_mtime_ns, st.st_size))
                except OSError:
                    pass
        return tuple(out)

    def _row_stamps(self, segment):
        """File stamps behind workflow_row (alignment_state / delivery_status / frame_cache) and recordings()."""
        from workflow_alignment import slice_path, RECORDING_WORLD
        from workflow_frame_cache import cache_dir
        derived = segment.session / 'derived'
        files = [slice_path(segment), derived / RECORDING_WORLD, derived / 'recording-paired-frames.jsonl',
                 derived / 'world-reference.json', derived / 'world-frame.json', derived / 'paired_frames.jsonl',
                 derived / 'world-settings.json', segment.session / 'calibration.json', segment.session / 'metadata.json',
                 self.viewer / 'computed' / segment.key / 'manifest-01-delivery.json',
                 publication_path(self.viewer, segment.key),
                 cache_dir(segment) / 'preview.json', cache_dir(segment) / 'overlay.json',
                 _data_root.data_dir(self.project) / 'outputs/capture-station/calibration/head-stereo/bindings.json']
        out = []
        for path in files:
            try:
                st = path.stat()
                out.append((st.st_mtime_ns, st.st_size))
            except OSError:
                out.append(None)
        return segment.key, tuple(out)

    def workflow_row(self, segment):
        """Public row plus the backend's alignment and delivery state (the 01 picker does not infer them)."""
        from workflow_alignment import alignment_state, delivery_status
        row = segment.public_row()
        if segment.legacy:
            return row
        try:
            state = alignment_state(segment)
        except (OSError, ValueError, KeyError):
            state = dict(aligned=False, reason='世界系文件无法读取')
        publication = input_publication(segment, self.viewer)
        return dict(row, aligned=state['aligned'], alignmentReason=state.get('reason'),
                    deliveryStatus=delivery_status(segment, self.viewer), frameCache=self.frame_cache(segment),
                    **({'publication': publication} if publication else {}))

    def input_status(self, segment):
        from workflow_capture_inputs import capture_inputs

        try:
            payload = capture_inputs(segment, project=self.capture_root)
        except (OSError, ValueError, KeyError, TypeError) as error:
            return dict(aligned=False, reason=str(error), deliveryStatus=None)
        aligned = True if payload.get('worldFrame', {}).get('status') == 'available' else None
        return dict(aligned=aligned, reason=None, deliveryStatus='observations_ready')

    @staticmethod
    def frame_cache(segment):
        """Static URLs of the 01 segment display cache, versioned by file identity; None when absent."""
        from workflow_frame_cache import PURPOSE, URL_ROOT, cache_dir, load_index
        if load_index(segment) is None:
            return None
        folder = cache_dir(segment)
        try:
            stats = {name: (folder / name).stat() for name in ('preview.json', 'overlay.json')}
        except OSError:
            return None
        base = f'{URL_ROOT}/{segment.recording_id}/{segment.key}/'
        urls = {name.split('.')[0] + 'Url': f'{base}{name}?v={s.st_size:x}-{s.st_mtime_ns:x}' for name, s in stats.items()}
        return dict(urls, purpose=PURPOSE)

    def recordings(self, entries=None):
        """The single recording list shown by capture and by the 01 workflow source picker.

        Every closed station capture, archived raw session and imported TouchScale recording,
        plus any recording that owns a registered segment. Same id: the station copy wins and the
        raw archive is recorded as its archive.
        """
        entries = self.items() if entries is None else entries
        by_recording = {}
        for segment in entries:
            if not self.is_removed(segment.recording_id):
                by_recording.setdefault(segment.recording_id, []).append(segment.key)
        if self.capture_root is None:
            config = read(self.project / 'code/ego_capture/capture_config.json')
            station = _data_root.join(self.project, config['output_root']) / 'sessions'
        else:
            station = self.capture_root / 'sessions'
        roots = (('capture', station), ('ego_raw', _data_root.data_dir(self.project) / 'data/ego/raw/sessions'),
                 ('touchscale_rgbd', _data_root.data_dir(self.project) / 'data/ego/external/touchscale'))
        rows = {}
        for origin, root in roots:
            for path in sorted(root.glob('*/metadata.json')) if root.is_dir() else ():
                try:
                    recording = identifier(path.parent.name)
                    if self.is_removed(recording):
                        continue
                    meta = read(path)
                except (OSError, ValueError):
                    continue
                if meta.get('session_id') != recording or meta.get('status') == 'recording':
                    continue
                if recording in rows:
                    rows[recording].setdefault('archives', []).append(origin)
                    continue
                touchscale = meta.get('recording_format') == 'touchscale_rgbd'
                label = ('TouchScale · ' + str(meta.get('modelLabel') or meta.get('object_id'))) if touchscale else (
                    meta.get('name') or meta.get('display_name') or meta.get('object_id') or recording)
                rows[recording] = dict(recordingId=recording, origin='touchscale_rgbd' if touchscale else origin,
                                       label=label, objectId=meta.get('object_id'), sceneId=meta.get('scene_id'),
                                       split=meta.get('split'), durationS=meta.get('duration_s'))
        for recording in by_recording:
            rows.setdefault(recording, dict(recordingId=recording, origin='registry_only', label=recording))
        for recording, row in rows.items():
            row['segments'] = by_recording.get(recording, [])
            row['segmentCount'] = len(row['segments'])
        return sorted(rows.values(), key=lambda row: row['recordingId'], reverse=True)



def review_intervals(recording, duration, guided=None, *, registry=None):
    """Show recorded acquisition slots and already published workflow intervals."""
    registry = registry or Segments()
    items = {}
    if isinstance(guided, dict) and guided.get('session_id') == recording:
        for row in guided.get('segments', []):
            if row.get('deleted') or row.get('status') != 'recorded':
                continue
            start, end = row.get('start_s'), row.get('end_s')
            if not all(type(t) in (int, float) and math.isfinite(t) for t in (start, end)) or not 0 <= start < end <= duration + .001:
                continue
            name = identifier(row.get('key'))
            items[(name, round(start, 3), round(end, 3))] = dict(
                name=name, startS=start, endS=end, category=row.get('task_id'), guided=True,
                guidedSegmentId=row.get('id'), label=row.get('label') or None,
                outcome=row.get('operator_outcome'))
    for segment in registry.items():
        if segment.recording_id != recording:
            continue
        start, end = (segment.row[k] for k in ('start_s', 'end_s'))
        if end > duration + .001:
            continue
        key = (segment.segment_id, round(start, 3), round(end, 3))
        items[key] = dict(items.get(key, {}), name=segment.segment_id, startS=start, endS=end,
                          category=segment.row.get('category'), workflow=segment.identity(),
                          **{field:segment.row[field] for field in DISPLAY_FIELDS if field in segment.row})
    return sorted(items.values(), key=lambda row: (row['startS'], row['endS'], row['name']))

SEGMENT_SOURCES = ('auto', 'manual_mark', 'guided', 'manual')
DISPLAY_FIELDS = ('label', 'source')     # shown in the catalog / inspector; excluded from the segment key


def display_fields(label=None, source=None):
    """Optional segment label (operator text, <= 80 chars) and where the interval came from; {} when neither given."""
    out = {}
    if label is not None:
        if not isinstance(label, str) or len(label.strip()) > 80:
            raise ValueError('分段标签需为 80 字以内的文本')
        if label.strip():
            out['label'] = label.strip()
    if source is not None:
        if source not in SEGMENT_SOURCES:
            raise ValueError(f'分段来源只能是 {SEGMENT_SOURCES}')
        out['source'] = source
    return out


def register(recording, name, start, end, category='normal', *, label=None, source=None, segments=None,
             preview_root=ROOT, defer=None):
    if category not in {'normal', 'miss', 'adjust', 'abort', 'reference', 'sync', 'hand_identity'}:
        raise ValueError('Unsupported segment category')
    segments = segments or Segments()
    row = dict(id=name, start_s=start, end_s=end, category=category, recorded_status='recorded',
               **display_fields(label, source))
    item = segments.row(recording, row)
    quality = read(item.session / 'derived/quality.json')
    if quality.get('session_id') != item.recording_id or not quality.get('stereo_pairs_paired'):
        raise ValueError('First finish recording QC with a verified stereo pair index')
    from workflow_capture_inputs import capture_inputs, publish_json
    # The frame and its origin belong to the recording. Registration only exports this interval.
    whole = False
    if defer is not None:
        # The worker checks the source again before it builds the delivery.
        pass
    elif segments.standalone:
        capture_inputs(item, project=preview_root)
    else:
        from workflow_alignment import NOT_ALIGNED, RECORDING_WORLD, segment_world

        whole = (item.session/'derived'/RECORDING_WORLD).is_file()
        if whole:
            _, _, problem = segment_world(item)
            stale = problem not in (None, NOT_ALIGNED)
        else:
            stale = capture_inputs(item, project=preview_root).get('worldFrame', {}).get('status') == 'stale'
        if stale:
            raise ValueError('此录制的标定或帧索引已更新，请先重新整理世界坐标。')
    path = segments.registry / recording / 'segments.json'
    with _registry_lock:
        if segments.is_removed(recording):
            raise ValueError('该录制已从工作流移除')
        existing = next((s for s in segments.items() if s.recording_id==recording and s.segment_id==name),None)
        manifest = segments.viewer/'computed'/item.key/'manifest-01-delivery.json'
        if existing and (existing.key != item.key or (defer is None and (not whole or manifest.is_file()))):
            raise ValueError('该录制已有同名片段，请使用不同名称。')
        publication = defer(item, existing is None) if defer is not None else None
        if not existing:
            data = read(path) if path.exists() else dict(schema='ego-workflow-segments-v1',
                                                         recordingId=recording, segments=[])
            data['segments'].append(row)
            publish_json(path, data)
        if defer is not None:
            return dict(item.identity(), publication=publication)
        if whole and (item.session/'derived/world-reference.json').is_file():
            from workflow_delivery import write_delivery
            _, delivered = write_delivery(item.key,viewer=segments.viewer,segments=segments,project=segments.project)
            if (delivered.get('sampling') or {}).get('gridSource') == 'full_rate_packets':
                # 01 display cache on the new delivery grid (display only; the delivery never reads it). Without it
                # the page falls back to the ~5 Hz QC previews (009, 2026-11-29).
                from workflow_frame_cache import ensure_cache
                ensure_cache([item.key], segments, workers=1)
    node015_resolve(item.key)
    return item.identity()


NODE015_RUNNER = VIEWER / 'compute' / 's015_object_model.py'
NODE015_TIMEOUT_S = 60


def node015_resolve(key):
    """1.5 object model node (2026-12-01): a newly published segment gets its manifest-015 from 02's runner
    (`s015_object_model.py resolve --seg <key>`, its own process, 60 s); without the runner, or when it fails, the
    migration's generator writes it (migrate_node015.ensure_segment, never overwriting). Never raises: publication
    has already succeeded. Returns 'runner' | 'fallback' | None."""
    import subprocess
    import sys
    if NODE015_RUNNER.is_file():
        try:
            out = subprocess.run([sys.executable, '-B', str(NODE015_RUNNER), 'resolve', '--seg', key], cwd=str(ROOT),
                                 capture_output=True, text=True, encoding='utf-8', errors='replace',
                                 timeout=NODE015_TIMEOUT_S, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            if out.returncode == 0:
                return 'runner'
            print(f'[segments] s015 resolve {key} failed ({out.returncode}): {(out.stderr or out.stdout)[-300:]}',
                  file=sys.stderr)
        except (OSError, subprocess.TimeoutExpired) as error:
            print(f'[segments] s015 resolve {key} failed: {error}', file=sys.stderr)
    try:
        from migrate_node015 import ensure_segment
        ensure_segment(key)
        return 'fallback'
    except Exception as error:                     # noqa: BLE001 - publication already succeeded
        print(f'[segments] manifest-015 for {key} not written: {error}', file=sys.stderr)
        return None


def main():
    parser = argparse.ArgumentParser(description='Register a reviewed recording interval in the Ego workflow.')
    parser.add_argument('recording')
    parser.add_argument('segment')
    parser.add_argument('start', type=float)
    parser.add_argument('end', type=float)
    args = parser.parse_args()
    print(json.dumps(register(args.recording, args.segment, args.start, args.end)))


if __name__ == '__main__':
    main()

