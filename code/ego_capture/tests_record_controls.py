import json
from types import SimpleNamespace
from threading import RLock

import pytest

from ego_capture.record_controls import choose_mark, finish_pause, read_marks, set_paused, status
from visuotactile.pipeline import pair_stereo_frames
from visuotactile.storage import active_ranges, paused_ranges
from workflow_segments import Segments


def test_mark_can_extend_point_and_pause_is_closed_when_stopping(tmp_path):
    events = tmp_path / 'events.jsonl'

    def event(kind, **row):
        with events.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(dict(kind=kind, **row)) + '\n')

    session = SimpleNamespace(path=tmp_path, lock=RLock(), metadata={}, closed=False, event=event)
    mark = choose_mark(session, 'point', 1.0, '  刚开始  ')
    set_paused(session, True, 2.0)
    set_paused(session, True, 2.5)
    assert status(session, 3.0)['active_seconds'] == 2.0
    with pytest.raises(ValueError):
        choose_mark(session, 'end', 3.0, mark_id=mark['markId'])
    set_paused(session, False, 4.0)
    choose_mark(session, 'end', 5.0, mark_id=mark['markId'])
    choose_mark(session, 'point', 5.5)
    set_paused(session, True, 6.0)
    finish_pause(session, 8.0)
    assert session.metadata == {'excludedRanges':[[2.0,4.0],[6.0,8.0]]}
    rows = read_marks(tmp_path, 8.0)
    assert rows[0] == dict(markId=mark['markId'], t_s=1.0, end_s=5.0, label='刚开始')
    assert len(rows) == 2 and 'label' not in rows[1]
    kinds = [json.loads(line)['kind'] for line in events.read_text(encoding='utf-8').splitlines()]
    assert kinds.count('pause') == 2 and kinds.count('resume') == 1


def test_active_timeline_is_a_subset_of_task_with_multiple_pauses():
    metadata = {'duration_s':12., 'excludedRanges':[[1.,3.],[5.,7.],[6.,8.]],
                'pauseStartedAtS':10., 'contact_calibration':dict(task_start_s=2.,task_end_s=11.)}
    assert paused_ranges(metadata) == [[1.,3.],[5.,8.],[10.,12.]]
    assert active_ranges(metadata) == [[3.,5.],[8.,10.]]


def test_stereo_pair_cannot_match_a_camera_across_a_short_pause():
    def row(ns, t):
        return dict(device_ns=ns, t_s=t, host_mono_ns=round(t*1e9), image=str(ns))

    left = [row(10_000_000,.99), row(40_000_000,1.02)]
    right = [row(10_100_000,1.01), row(40_200_000,1.02)]
    assert len(pair_stereo_frames(left, right)[0]) == 2
    kept, *_ = pair_stereo_frames(left, right, pauses=[[1.,1.005]])
    assert [pair['device_ns'] for pair in kept] == [40_000_000]


def test_registry_rejects_pause_overlap_and_preserves_label_identity(tmp_path, monkeypatch):
    metadata = dict(duration_s=10., excludedRanges=[[3.,5.]])
    monkeypatch.setattr(Segments, 'session', lambda self, recording, source: (tmp_path, metadata))
    segments = Segments()
    raw = dict(id='test-mark', recorded_status='recorded', start_s=1., end_s=3.)
    original = segments.row('recording-test', raw)
    tagged = segments.row('recording-test', dict(raw, label='动作',source='manual_mark'))
    assert tagged.key == original.key
    with pytest.raises(ValueError, match='暂停'):
        segments.row('recording-test', dict(raw, end_s=8.))
    assert segments.row('recording-test', dict(raw, start_s=5.,end_s=8.)).row['start_s'] == 5.
