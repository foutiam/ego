"""Import a user-selected browser glove + Seeker folder as one recording."""
import csv
import hashlib
import json
import shutil
import stat
import tempfile
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import data_root
from ego_capture import browser_chunks, seeker_import

SCHEMA = 'ego-paired-folder-import-v1'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')


def selected(value):
    raw = Path(str(value or ''))
    if not raw.is_absolute() or str(raw).startswith('\\\\') or raw == raw.parent or not raw.is_dir():
        raise ValueError('请选择一个本机素材文件夹')
    folder = raw.resolve(strict=True)
    if folder != raw:
        raise ValueError('请选择素材文件夹的实际路径')
    return folder


def local_file(path, base):
    if path.resolve() != path or not path.is_relative_to(base) or path.stat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError(f'素材目录中含有链接：{path.name}')
    return path


def inspect(value):
    folder = selected(value)
    children = [p for p in folder.iterdir() if p.is_dir()]
    browsers = [p for p in children if (p/'metadata.json').is_file() and (p/'segments').is_dir()]
    heads = [p for p in children if (p/'.session.json').is_file() and any(p.glob('*.mcap'))]
    if len(browsers) != 1 or len(heads) != 1:
        raise ValueError(f'请选择一对一的子目录。这里识别到 {len(browsers)} 份浏览器录制、{len(heads)} 份 Seeker 录制。')
    browser, head = [local_file(p, folder) for p in (browsers[0], heads[0])]
    meta, device = read(local_file(browser/'metadata.json', folder)), read(local_file(head/'.session.json', folder))
    if (meta.get('schema'), meta.get('storage'), meta.get('status')) != ('ego-browser-capture-v2','closed-segments-v1','complete'):
        raise ValueError('仅支持已关闭的浏览器 v2 分块录制')
    sid = str(UUID(meta['session_id']))
    if sid != meta['session_id'] or device.get('session') != head.name or device.get('state') not in ('closed','recovered'):
        raise ValueError('原始录制编号或头显状态无效')
    return dict(schema=SCHEMA, session_id=sid, source=str(folder), browser=browser.name, seeker=head.name,
                name=meta.get('name', sid), duration_s=meta['duration_s'], hands=meta['glove_sides'],
                chunks=meta['committed_segments'], device_status=device['state'], device_duration_s=device.get('duration_s'),
                browser_epoch_s=meta['browser_time_origin_ms']/1000 + meta['start_host_mono_ns']/1e9,
                seeker_epoch_s=device['start_realtime'], exo=bool(meta.get('exo')))


def source_files(folder, plan):
    roots = [folder/plan['browser'], folder/plan['seeker']]
    for root in roots:
        for p in sorted(root.rglob('*')):
            local_file(p, folder)
            if p.is_file():
                yield p
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in ('.json','.md','.txt','.csv','.jsonl'):
            yield local_file(p, folder)


def sha(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for buf in iter(lambda: f.read(2**20), b''):
            h.update(buf)
        return h.hexdigest()


def checked_copy(src, target):
    before = src.stat()
    target.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with src.open('rb') as fin, target.open('xb') as fout:
        for buf in iter(lambda: fin.read(2**20), b''):
            fout.write(buf)
            h.update(buf)
    if src.stat().st_mtime_ns != before.st_mtime_ns or target.stat().st_size != before.st_size or sha(target) != h.hexdigest():
        raise ValueError(f'原件复制校验失败：{src.name}')
    return dict(bytes=before.st_size, sha256=h.hexdigest())


def exo_pts(stage):
    import av
    path = stage/'exo-browser.webm'
    if not path.stat().st_size:
        return None
    count, first, last = 0, None, None
    with av.open(str(path)) as container, (stage/'exo-native-pts.csv').open('x', newline='', encoding='utf8') as f:
        stream = container.streams.video[0]
        writer = csv.writer(f)
        writer.writerow(('index','pts','time_base','keyframe'))
        for packet in container.demux(stream):
            if not packet.size:
                continue
            if packet.pts is None:
                raise ValueError('外拍原片载荷缺少 PTS')
            t = float(packet.pts * packet.time_base)
            if first is None:
                first = t
            last = t
            writer.writerow((count, packet.pts, str(packet.time_base), int(packet.is_keyframe)))
            count += 1
    if not count:
        raise ValueError('外拍原片没有可索引的视频包')
    return dict(file=path.name, index='exo-native-pts.csv', packets=count, firstPtsS=first, lastPtsS=last,
                averageFps=(count-1)/(last-first) if last > first else None)


def source_boundaries(stage, browser, head, meta):
    """Expose exported workbench intervals through capture 04's native recording-interval reader."""
    import math
    from workflow_segments import identifier
    sid = meta['session_id']
    guided = stage/'guided-capture.json'
    if guided.is_file():
        if read(guided).get('session_id') != sid:
            raise ValueError('原始采集分段属于另一条录制')
        return guided.name
    candidates = [p/'segments.json' for p in (browser, head, stage/'source') if (p/'segments.json').is_file()]
    if len({sha(p) for p in candidates}) > 1:
        raise ValueError('原始动作分段清单有冲突')
    if candidates:
        doc = read(candidates[0])
        if doc.get('schema') != 'ego-workflow-segments-v1' or doc.get('recordingId') != sid:
            raise ValueError('动作分段格式或对应的录制编号无效')
        segments = []
        keys = set()
        for row in doc['segments']:
            key = identifier(row['id'])
            start, end = row['start_s'], row['end_s']
            if (key in keys or not all(type(x) in (int,float) and math.isfinite(x) for x in (start,end))
                    or not 0 <= start < end <= meta['duration_s'] + .001):
                raise ValueError('原始动作分段重复或边界越界')
            keys.add(key)
            segments.append(dict(id=key, key=key, status='recorded', start_s=start, end_s=end,
                                 task_id=row.get('category'), label=row.get('label')))
        if segments:
            save(guided, dict(schema='guided-capture-v1', session_id=sid, status='complete',
                              segments=segments, active_id=None, source='segments.json'))
            return 'segments.json'
    from ego_capture.record_controls import read_marks
    return 'events.jsonl' if read_marks(stage, meta['duration_s']) else 'capture04'


def import_pair(value, root, minimum_free, progress=print, expected=None):
    plan = inspect(value)
    if expected is not None and any(plan[key] != expected.get(key) for key in ('session_id','browser','seeker')):
        raise ValueError('选择后来源已变化，请重新检查')
    folder = Path(plan['source'])
    target = data_root.layer('raw', root)/plan['session_id']
    target.parent.mkdir(parents=True, exist_ok=True)
    files = list(source_files(folder, plan))
    if target.exists():
        previous = target/'import-receipt.json'
        if previous.is_file():
            receipt = read(previous)
            originals = receipt.get('originals', {})
            if (receipt.get('schema') == SCHEMA and receipt.get('pair', {}).get('seeker') == plan['seeker']
                    and len(originals) == len(files) and all(originals.get(p.relative_to(folder).as_posix(), {}).get('sha256') == sha(p) for p in files)):
                return dict(session_id=target.name, reused=True, receipt=str(previous))
        raise ValueError('录制编号已存在且来源不一致，已保留现有资料')
    size = sum(p.stat().st_size for p in files)
    if shutil.disk_usage(root).free < minimum_free + 3*size:
        raise ValueError('存储空间不足以保留原件并生成工作台输入')
    with tempfile.TemporaryDirectory(prefix='folder-import-',dir=data_root.layer('tmp', root)) as scratch:
        stage = Path(scratch)/target.name
        stage.mkdir()
        originals = {}
        progress('校验并复制两份原始录制')
        for src in files:
            rel = src.relative_to(folder)
            originals[rel.as_posix()] = checked_copy(src, stage/'source'/rel)
        browser, head = (stage/'source'/plan[key] for key in ('browser','seeker'))
        meta = read(browser/'metadata.json')
        progress('按原始接收时间重建两只手套和 EXO')
        glove = browser_chunks.normalize(browser, stage, meta)
        exo = exo_pts(stage)
        progress('建立 Seeker 原始曝光索引和双目输入')
        seeker = seeker_import.convert(head, stage, meta, progress)
        # Native recording sidecars belong to this capture only. Storage chunks are never task intervals.
        for name in ('calibration.json','guided-capture.json','events.jsonl','annotations.json'):
            paths = [p/name for p in (browser, head, stage/'source') if (p/name).is_file()]
            if len({sha(p) for p in paths}) > 1:
                raise ValueError(f'存在互相冲突的 {name}')
            if paths:
                shutil.copyfile(paths[0], stage/name)
        boundaries = source_boundaries(stage, browser, head, meta)
        if not (stage/'annotations.json').is_file():
            save(stage/'annotations.json',dict(reviewed=False,intervals=[]))
        meta.update(recording_origin='browser_matrixhand_plus_seeker', source_capture_schema=meta['schema'],
                    paired_folder_import=SCHEMA, original_sources=[str(Path('source')/p) for p in (browser.name, head.name)],
                    capture_intake_required=True, start_mono_ns=meta['start_host_mono_ns'],
                    start_host_ns=int(meta['browser_time_origin_ms']*1e6)+meta['start_host_mono_ns'],
                    object_id=meta.get('object_id') or 'unassigned', hand=meta['glove_sides'][0],
                    clock_alignment='independent_device_wall_clocks_pending_qr', processed=False,
                    raw_bytes=sum((stage/name).stat().st_size for name in ('camera.bin','glove.bin','glove_right.bin')))
        save(stage/'metadata.json', meta)
        if exo:
            save(stage/'import-intake.json', dict(exo_video_files=[str(target/'exo-browser.webm')],
                cameras=[dict(role='exo-1', video='本次导入 1 · exo-browser.webm', time_only=True,
                              table_video=None, intrinsic_video=None, profile=None)],
                square_mm=25, selection_saved_at_ns=(stage/'exo-browser.webm').stat().st_mtime_ns))
        receipt=dict(schema=SCHEMA, pair=plan, originals=originals, browser=glove, exo=exo, seeker=seeker,
                     clockBasis='Native ROS exposure timestamps and browser monotonic timestamps. Camera CSV host columns project device wall time until a recording-specific clock is verified.',
                     actionBoundaries=boundaries,
                     calibrationSidecar=(stage/'calibration.json').is_file())
        save(stage/'import-receipt.json', receipt)
        stage.rename(target)
    return dict(session_id=target.name, reused=False, receipt=str(target/'import-receipt.json'))


def qc_requirement(session):
    from workflow_delivery import head_stereo_calibration
    if read(session/'metadata.json').get('paired_folder_import') != SCHEMA:
        return None
    try:
        cal = head_stereo_calibration(SimpleNamespace(session=session, recording_id=session.name))
    except (OSError, KeyError, ValueError, TypeError) as error:
        return f'原件已导入。03 无法使用这条录制的双目标定档：{error}'
    if cal['source'] == 'unavailable':
        return '原件已导入。03 整理需要与本条头显录制匹配的双目标定档（左右内参和双目外参）。'
    return None


def require_publishable(session):
    meta = read(session/'metadata.json')
    if meta.get('paired_folder_import') != SCHEMA:
        return
    issue = qc_requirement(session)
    if issue:
        raise ValueError(issue)
    if not (session/'derived/quality.json').is_file():
        raise ValueError('请先完成 03 整理与验收')
    from ego_capture.contact_calibration import capture_camera_clock
    clock, _ = capture_camera_clock(session)
    if not clock:
        raise ValueError('头显与浏览器使用独立时钟，交接前需完成本条录制的对时')
