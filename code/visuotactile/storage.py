from __future__ import annotations
import csv
import datetime as dt
import json
import math
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from .protocol import McapWriter
from .skeleton_stream import append_record


def dump_json(path, obj):
    path=Path(path); temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');temp.replace(path)


def safe_id(text):
    text=str(text).strip()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}',text):
        raise ValueError('物体编号请使用 1–64 位英文字母、数字、横线或下划线')
    return text


def recorded_task_range(metadata):
    duration = metadata['duration_s']
    calibration = metadata.get('contact_calibration')
    if not calibration:
        return 0., duration
    start, end = calibration.get('task_start_s'), calibration.get('task_end_s')
    if all(type(t) in (float, int) and math.isfinite(t) for t in (start, end)) and 0 <= start < end <= duration:
        return start, end
    return None


def paused_ranges(metadata, duration=None):
    """Resolve closed and interrupted pauses in original recording seconds."""
    saved = metadata.get('excludedRanges')
    rows = list(saved) if isinstance(saved, (list, tuple)) else []
    opened = metadata.get('pauseStartedAtS')
    if not rows and opened is None:
        return []
    end = float(metadata['duration_s'] if duration is None else duration)
    if opened is not None:
        rows.append([opened, end])
    valid = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            continue
        start, stop = row
        if not all(type(value) in (int, float) and math.isfinite(value) for value in row):
            continue
        start, stop = max(0., start), min(stop, end)
        if start < stop:
            valid.append((start, stop))
    merged = []
    for start, stop in sorted(valid):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(stop, merged[-1][1])
        else:
            merged.append([start, stop])
    return merged


def active_ranges(metadata):
    task = recorded_task_range(metadata)
    if not task:
        return []
    end = task[1]
    cursor = task[0]
    ranges = []
    for start, stop in paused_ranges(metadata):
        if start >= end:
            break
        if start > cursor:
            ranges.append([cursor, start])
        cursor = max(cursor, stop)
    if cursor < end:
        ranges.append([cursor, end])
    return ranges


def is_paused(time_s, ranges):
    return any(start <= time_s < end for start, end in ranges)


def contact_calibration_windows(metadata):
    if not metadata.get('contact_calibration'):
        return {}
    duration = metadata['duration_s']
    task = recorded_task_range(metadata)
    start, end = task if task else (duration, duration)
    windows = {'before': (0., start)}
    if duration > end:
        windows['after'] = (end, duration)
    return windows


class Session:
    def __init__(self, root, metadata, config, *, enforce_recording_limits=True):
        self.enforce_recording_limits = enforce_recording_limits
        if enforce_recording_limits and shutil.disk_usage(root.parent).free < config['minimum_free_bytes']:raise ValueError('录制目录可用空间低于工作站设置')
        self.id=dt.datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6]
        self.path=root/'sessions'/self.id;self.path.mkdir(parents=True)
        self.external_bytes = None
        self.config=config;self.lock=threading.RLock();self.closed=False;self.byte_count=0
        self.start_ns=time.time_ns();self.start_mono_ns=time.monotonic_ns()
        sides = metadata.get('glove_sides', ['left'])
        self.glove_streams = tuple('glove' if side == 'left' else 'glove_right' for side in sides)
        self.metadata=dict(metadata,session_id=self.id,created_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                           start_host_ns=self.start_ns,start_mono_ns=self.start_mono_ns,status='recording',
                           evidence='real_devices',hand='Left' if 'left' in sides else 'Right',
                           pose_source='vision_estimate' if 'left' in sides else 'unavailable',
                           clock_alignment='host_receipt_unverified',raw_glove_units='unknown',
                           glove_wire_protocol=config.get('glove_protocol', 'qnbot_legacy'),
                           glove_analysis_layout='legacy_qn_548_view',
                           pose_metric_world_valid=False,format_version=1)
        self.files={};self.csvs={}
        for kind in ('camera', 'glove', *(kind for kind in self.glove_streams if kind != 'glove')):
            self.files[kind]=open(self.path/f'{kind}.bin','xb')
            f=open(self.path/f'{kind}-reads.csv','w',newline='',encoding='utf-8');self.files[kind+'_csv']=f
            w=csv.writer(f);w.writerow(['host_ns','host_mono_ns','elapsed_s','offset','length']);self.csvs[kind]=w
        self.files['poses']=open(self.path/'hand_pose.jsonl','w',encoding='utf-8')
        # Raw capture of the bridge's OpenXR-25 wrist-local stream (visuotactile/skeleton_stream.py).
        # It is stored, not interpreted: the frame, unit, quaternion order and node names travel
        # inside each record so an offline reader cannot confuse them with the EMF block's w,x,y,z.
        self.files['skeleton']=open(self.path/'openxr_skeleton.jsonl','w',encoding='utf-8')
        self.files['events']=open(self.path/'events.jsonl','w',encoding='utf-8')
        self.mcap=McapWriter(self.path/'camera.mcap')
        dump_json(self.path/'metadata.json',self.metadata)
        dump_json(self.path/'annotations.json',{'reviewed':False,'sync_uncertainty_ms':None,'contact_intervals':[],
                                               'distance_queries':[],'note':'首次处理产生候选事件；必须结合录像复核。'})

    def raw(self, kind, data, host_ns, mono_ns):
        with self.lock:
            if self.closed:return
            f=self.files[kind];offset=f.tell();f.write(data);self.byte_count+=len(data)
            self.csvs[kind].writerow([host_ns,mono_ns,(mono_ns-self.start_mono_ns)/1e9,offset,len(data)])

    def message(self,msg,channel):
        with self.lock:
            if not self.closed:self.mcap.write(msg,channel)

    def pose(self, pose):
        with self.lock:
            if not self.closed:self.files['poses'].write(json.dumps(pose,allow_nan=False)+'\n')

    def skeleton(self, record):
        """Append one validated OpenXR-25 sample (see visuotactile/skeleton_stream.py).

        A record that does not match the schema raises in the caller, which counts and reports it
        rather than writing a line a later reader would have to guess about.
        """
        with self.lock:
            if not self.closed:append_record(self.files['skeleton'],record)

    def event(self, kind, **details):
        with self.lock:
            if self.closed:return
            now=time.monotonic_ns()
            self.files['events'].write(json.dumps(dict(kind=kind,host_ns=time.time_ns(),host_mono_ns=now,
                                                       elapsed_s=(now-self.start_mono_ns)/1e9,**details),ensure_ascii=False)+'\n')
            self.files['events'].flush()

    def limit_reason(self):
        if not self.enforce_recording_limits:
            return None
        if (time.monotonic_ns()-self.start_mono_ns)/1e9>=self.config['max_session_seconds']:return '达到本条录制时长上限'
        if self.byte_count + (self.external_bytes() if self.external_bytes else 0) >= self.config['max_session_bytes']:return '达到本条录制大小上限'
        if shutil.disk_usage(self.path).free<self.config['minimum_free_bytes']:return '录制目录可用空间低于工作站设置'
        return None

    def close(self, reason, quality=None):
        with self.lock:
            if self.closed:return
            self.event('recording_stop',reason=reason)
            self.closed=True
            for f in self.files.values():f.close()
            self.mcap.close()
            self.metadata.update(status='recorded',stop_reason=reason,duration_s=(time.monotonic_ns()-self.start_mono_ns)/1e9,
                                 raw_bytes=self.byte_count,quality=quality or {})
            dump_json(self.path/'metadata.json',self.metadata)


def session_path(root, session_id):
    # The API accepts identifiers, never an arbitrary filesystem path.
    if not re.fullmatch(r'[A-Za-z0-9_.-]{1,90}',str(session_id)):raise ValueError('Invalid session identifier')
    p=(root/'sessions'/session_id).resolve()
    if p.parent!=(root/'sessions').resolve() or not p.is_dir():raise ValueError('Session not found')
    return p
