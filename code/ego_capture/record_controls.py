"""Recording controls on the original acquisition clock."""
import json
import math
import time
from uuid import uuid4

from visuotactile.storage import dump_json, paused_ranges


def status(session, seconds):
    paused = session.metadata.get('pauseStartedAtS') is not None
    excluded = sum(end - start for start, end in paused_ranges(session.metadata, seconds))
    return dict(paused=paused, active_seconds=max(0., seconds - excluded),
                latestMark=getattr(session, 'latest_operator_mark', None))


def set_paused(session, paused, seconds):
    with session.lock:
        if session.closed:
            raise ValueError('录制已结束')
        start = session.metadata.get('pauseStartedAtS')
        if (start is not None) == paused:
            return
        updated = dict(session.metadata)
        if paused:
            updated['pauseStartedAtS'] = seconds
            updated.setdefault('excludedRanges', [])
        else:
            updated.pop('pauseStartedAtS')
            updated['excludedRanges'] = paused_ranges(updated, seconds) + (
                [[start, seconds]] if seconds > start else [])
        dump_json(session.path / 'metadata.json', updated)
        session.metadata = updated
        session.event('pause' if paused else 'resume', t_s=seconds)


def finish_pause(session, seconds):
    if session.metadata.get('pauseStartedAtS') is not None:
        with session.lock:
            updated = dict(session.metadata, excludedRanges=paused_ranges(session.metadata, seconds))
            updated.pop('pauseStartedAtS')
            dump_json(session.path / 'metadata.json', updated)
            session.metadata = updated


def choose_mark(session, action, seconds, label=None, mark_id=None):
    if label is not None and (not isinstance(label, str) or len(label.strip()) > 80
                              or any(ord(char) < 32 for char in label)):
        raise ValueError('标签需为 80 字以内的单行文字')
    with session.lock:
        if session.closed or session.metadata.get('pauseStartedAtS') is not None:
            raise ValueError('请在录制中标记')
        previous = getattr(session, 'latest_operator_mark', None)
        if action == 'point':
            mark = dict(markId=uuid4().hex, t_s=seconds)
        elif action == 'end':
            if not previous or previous['markId'] != mark_id:
                raise ValueError('请先记录区间起点')
            if 'end_s' in previous:
                return previous
            mark = dict(previous, end_s=seconds)
        else:
            raise ValueError('请选择打点或结束区间')
        if label and label.strip():
            mark['label'] = label.strip()
        session.event('operator_mark', **mark)
        session.latest_operator_mark = mark
        return mark


def change(devices, data, action):
    with devices.lock:
        session = devices.session
        if not session or session.id != data.get('session_id'):
            raise ValueError('当前录制已变更，请刷新后重试。')
        seconds = (time.monotonic_ns() - session.start_mono_ns) / 1e9
        if action == 'mark':
            choose_mark(session, data.get('action'), seconds, data.get('label'), data.get('mark_id'))
        else:
            set_paused(session, action == 'pause', seconds)
        return dict(session_id=session.id, **status(session, seconds))


def read_marks(folder, duration):
    path = folder / 'events.jsonl'
    if not path.is_file():
        return []
    marks = {}
    with path.open(encoding='utf-8') as stream:
        for line_id, line in enumerate(stream):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict) or row.get('kind') != 'operator_mark':
                continue
            start, end = row.get('t_s'), row.get('end_s')
            if type(start) not in (int, float) or not math.isfinite(start) or not 0 <= start < duration:
                continue
            key = row.get('markId')
            mark = dict(markId=key if isinstance(key, str) and key else str(line_id), t_s=start)
            if type(end) in (int, float) and math.isfinite(end) and start < end <= duration:
                mark['end_s'] = end
            if isinstance(row.get('label'), str) and row['label'].strip():
                mark['label'] = row['label'].strip()[:80]
            marks[mark['markId']] = mark
    return sorted(marks.values(), key=lambda row: row['t_s'])
