"""8796 endpoints of the 1.5 object model node (2026-12-01; workflow owner). The computation belongs to 02:
compute/s015_object_model.py with three subcommands, called here as separate processes:

    s015_object_model.py set --seg <seg> --model-id <id> --scope segment|recording    (choose a library model)
    s015_object_model.py set --seg <seg> --clear --scope segment|recording            (drop the choice)
    s015_object_model.py resolve --seg <seg>                                          (rewrite manifest-015 for the seg)
    s015_object_model.py reconstruct --seg <seg> --source-seg <seg> --start <s> --end <s> [--prompt <json>]
                         [--stride N] [--label <name>] [--detection-text <english>]     (Point2Pose, 02's GPU job)

The runner writes viewer/computed/<seg>/manifest-015-object-model.json (ego-015-object-model-v1); this module only
validates requests, starts the runner, tracks running reconstructions (they count as queue jobs for the restart gate)
and reads the manifest back. While 02's runner is not installed every write answers 503 with the reason. What the runner
supports is read from its --help (and reconstruct --help for the optional flags), never from file names.

Prompts (pixels of the original left eye, camera 0; the page scales its 960x540 preview): {type: box, box: [x0,y0,x1,y1]},
{type: click, points: [[x,y]..], negative: [[x,y]..]} or {type: auto_wrist}. The prompt frame is the range start
(frame 0 of the kept frames); frameS (recording clock) is kept with the prompt for the record.
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import json
import os
import re
import subprocess
import sys
import threading
import tempfile
from contextlib import nullcontext
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
VIEWER = HERE.parent
WORKSPACE = VIEWER.parents[2]
RUNNER = VIEWER / 'compute' / 's015_object_model.py'
POINTER = 'manifest-015-object-model.json'
SEG = re.compile(r'seg-[0-9a-f]{32}')
SCOPES = ('segment', 'recording')
PROMPTS = ('auto_wrist', 'click', 'box')
COMMANDS = ('set', 'resolve', 'instance', 'reconstruct', 'import', 'library', 'library-import')
OBJECTS07 = _data_root.viewer_data() / 'objects07'
SET_TIMEOUT_S = 120
LOG_DIR = _data_root.viewer_data() / 'local-service' / 'jobs' / '_object_model'   # mirror layout

_lock = threading.Lock()
_running = {}          # seg -> {process, startedAt, log, request}


class Unavailable(Exception):
    """02's runner (or the subcommand) is not installed yet -> HTTP 503."""
    code = 'runner_unavailable'


RAW_SIZE = (1920, 1080)          # original left-eye frame when the calibration does not say
STRIDES = (1, 2, 3, 4, 6, 8)
MINUTES_PER_SECOND = {1: 1.2, 2: .6, 3: .4, 4: .3, 6: .2, 8: .15}     # 02's measured cost: ~0.6 min per s at stride 2
_finished = {}         # seg -> {code, message, returncode, at, result?, logTail} of the last reconstruction that ended


def reconstruct_ready():
    """(ready, reason): 02's runner offers reconstruct."""
    if 'reconstruct' not in runner_commands():
        return False, 'runner_unavailable'
    return True, None


def _tail(path, lines=12):
    try:
        text = Path(path).read_text(encoding='utf-8', errors='replace')
    except OSError:
        return []
    return [line[-300:] for line in text.strip().splitlines()[-lines:]]


def _last_json(text):
    for line in reversed(text.strip().splitlines()):
        line = line.strip()
        if line.startswith('{'):
            try:
                value = json.loads(line)
            except ValueError:
                continue
            if isinstance(value, dict):
                return value
    return {}


def _outcome(job):
    """{code, message, result?} of an ended reconstruction: the runner's last stdout JSON line
    {status, modelId, modelHash, quality} on success, else the reason from the end of the log (stderr is merged)."""
    rc = job['process'].returncode
    text = ''
    try:
        text = _data_root.resolve(job['log']).read_text(encoding='utf-8', errors='replace')
    except OSError:
        pass
    last = _last_json(text)
    tail = [line[-300:] for line in text.strip().splitlines()[-12:]]
    error = last.get('error')
    if rc == 0 and not error and last.get('status') not in ('failed', 'missing'):
        result = {k: last.get(k) for k in ('status', 'modelId', 'modelHash', 'quality')}
        if 'applied' in last:
            result['applied'] = last['applied']
        return dict(code='complete', message='重建完成' + (f'：{last["modelId"]}' if last.get('modelId') else ''),
                    returncode=rc, result=result, logTail=tail)
    reason = error or next((line for line in reversed(tail) if line.strip() and
                            not line.lstrip().startswith(('File ', '^', '~'))), None)
    return dict(code='failed', message=str(reason or f'重建失败（代码 {rc}）')[:400], returncode=rc, logTail=tail)


def _seg(value):
    if not isinstance(value, str) or not SEG.fullmatch(value):
        raise ValueError('片段编号无效（需要 seg- 开头的片段键）')
    return value


def _manifest(seg):
    path = _data_root.viewer_data() / 'computed' / seg / POINTER
    try:
        return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None
    except (OSError, ValueError):
        return dict(status='failed', error='manifest-015 无法读取')


_HELP = {}


def runner_commands():
    """Subcommands the installed runner offers (parsed from --help, cached on the file stamp); {} when absent."""
    if not RUNNER.is_file():
        return set()
    stamp = RUNNER.stat().st_mtime_ns
    if _HELP.get('stamp') != stamp:
        try:
            out = subprocess.run([sys.executable, '-B', str(RUNNER), '--help'], cwd=str(WORKSPACE), capture_output=True,
                                 text=True, timeout=60, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            text = out.stdout + out.stderr
        except (OSError, subprocess.TimeoutExpired):
            text = ''
        listed = re.search(r'\{([a-z_,-]+)\}', text)          # argparse usage: {resolve,set,reconstruct,import}
        names = set(listed.group(1).split(',')) if listed else {c for c in ('set', 'resolve', 'reconstruct')
                                                                 if re.search(rf'\b{c}\b', text)}
        _HELP.update(stamp=stamp, commands=names & set(COMMANDS))
    return _HELP['commands']


_FLAGS = {}


def reconstruct_flags():
    """Optional flags of `reconstruct` (from `reconstruct --help`, cached on the file stamp): a subset of
    {'stride', 'label', 'detection-text'}."""
    if 'reconstruct' not in runner_commands():
        return set()
    stamp = RUNNER.stat().st_mtime_ns
    if _FLAGS.get('stamp') != stamp:
        try:
            out = subprocess.run([sys.executable, '-B', str(RUNNER), 'reconstruct', '--help'], cwd=str(WORKSPACE),
                                 capture_output=True, text=True, timeout=60,
                                 creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            text = out.stdout + out.stderr
        except (OSError, subprocess.TimeoutExpired):
            text = ''
        _FLAGS.update(stamp=stamp, flags={f for f in ('stride', 'label', 'detection-text', 'library') if f'--{f}' in text})
    return _FLAGS['flags']


def _need(command):
    have = runner_commands()
    if command not in have:
        raise Unavailable('02 的 1.5 物体模型程序（compute/s015_object_model.py）' +
                          ('尚未安装' if not RUNNER.is_file() else f'还不支持 {command}') + '；请稍后再试')


def _run(args, timeout=SET_TIMEOUT_S, *, targets=None):
    out = subprocess.run([sys.executable, '-B', '-X', 'utf8', str(RUNNER), *args], cwd=str(WORKSPACE), capture_output=True,
                         text=True, encoding='utf-8', errors='replace', timeout=timeout,
                         input=json.dumps(targets) if targets is not None else None,
                         creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if out.returncode != 0:
        raise ValueError((out.stderr or out.stdout).strip().splitlines()[-1] if (out.stderr or out.stdout).strip()
                         else f's015_object_model.py {args[0]} 失败（代码 {out.returncode}）')


def state(seg):
    """GET /api/segments/<seg>/object-model: the manifest, the library, a running reconstruction and what the runner
    supports."""
    seg = _seg(seg)
    compute = str(VIEWER / 'compute')
    if compute not in sys.path:
        sys.path.insert(0, compute)
    try:
        import s02_object_model as om
        library = om.list_library()
    except (ImportError, OSError, ValueError) as error:
        library, library_error = [], str(error)
    else:
        library_error = None
    with _lock:
        job = _running.get(seg)
        running = None
        if job is not None:
            if job['process'].poll() is None:
                running = dict(startedAt=job['startedAt'], request=job['request'],
                               elapsedS=round(time.time() - job['startedAt'], 1), logTail=_tail(job['log']))
            else:
                _finished[seg] = dict(_outcome(job), at=time.time())
                _running.pop(seg, None)
        last = _finished.get(seg)
    ready, reason = reconstruct_ready()
    manifest = _manifest(seg)
    instances = {}
    if manifest is None or isinstance(manifest, dict) and manifest.get('schema') == 'ego-015-object-model-v1':
        from s015_object_model import instance_view
        manifest, instances = instance_view(seg, manifest)
    selection = (manifest or {}).get('selection') or (manifest or {}).get('previousSelection') or {}
    from s015_object_model import model_sources, reconstruction_output
    return dict(clip=seg, manifest=manifest, instances=instances, source=model_sources(),
                reconstructionAvailable=bool(reconstruction_output(seg)), library=enrich_library(library), libraryError=library_error,
                current=dict(modelId=selection.get('modelId'), source=selection.get('source'),
                             location=selection.get('location'), label=selection.get('label'),
                             imported=(selection.get('location') == 'library' if selection.get('location') in
                                       ('library', 'segment') else imported(selection.get('modelId')))
                             if selection.get('modelId') else None),
                reconstruction=running, lastReconstruction=last,
                runner=dict(installed=RUNNER.is_file(), commands=sorted(runner_commands()), reconstructReady=ready,
                            reconstructFlags=sorted(reconstruct_flags()), strides=list(STRIDES),
                            minutesPerSecond=MINUTES_PER_SECOND,
                            reconstructBlocked=None if ready else dict(code=reason,
                                                                       message='02 的 1.5 程序还不支持重建')))


def requested_targets(body):
    if 'targets' not in body:
        return None
    keys = body['targets']
    if not isinstance(keys, list) or not keys:
        raise ValueError('请选择至少一个片段')
    return list(dict.fromkeys(_seg(key) for key in keys))


def validate_target_recording(seg, targets, source=None):
    from workflow_segments import Segments
    recordings = {clip.key: clip.recording_id for clip in Segments().items() if not clip.legacy}
    for key in dict.fromkeys([seg, *targets, *([source] if source else [])]):
        if key not in recordings:
            raise ValueError(f'片段已移除或未登记：{key}')
        if recordings[key] != recordings[seg]:
            raise ValueError('只能设置当前录制内的片段，重建来源也必须在当前录制内')


def model_role(body):
    role = body.get('role', 'primary')
    if role not in ('primary', 'additional'):
        raise ValueError('物体用途应为主物体或附加物体')
    return role


def check_available(keys):
    wanted = set(keys)
    for owner, job in _running.items():
        if job['process'].poll() is None and wanted.intersection([owner, *job['request'].get('targets', [owner])]):
            raise ValueError('所选片段正在重建，完成后再应用')


def _instance_fields():
    compute = str(VIEWER / 'compute')
    if compute not in sys.path:
        sys.path.insert(0, compute)
    import s015_instances as fields
    return fields


def _instance_flags(values):
    flags = []
    for field, option in (('trackMode', 'track-mode'), ('label', 'label'), ('objectId', 'object-id')):
        if field in values:
            flags.append(f'--{option}={values[field] or ""}')
    if 'prompt' in values:
        flags.extend(['--prompt-json', json.dumps(values['prompt'], ensure_ascii=False)])
    return flags


def choose(seg, body):
    """Bind a model, or modify one segment's additional-instance binding."""
    seg = _seg(seg)
    if not isinstance(body, dict):
        raise ValueError('请求内容应为一个对象')
    if body.get('source') == '15-output':
        if set(body) != {'source'}:
            raise ValueError('选择已有 1.5 重建时无需指定模型库选项')
        _need('resolve')
        _run(['resolve', '--seg', seg, '--source', '15-output'])
        return state(seg)
    if body.get('source', '06-model') != '06-model':
        raise ValueError('从模型库选取时请选择 06 模型来源')
    fields = _instance_fields()
    for operation in ('updateInstance', 'removeInstance', 'removeAdditional'):
        if operation not in body:
            continue
        fields.known_keys(body, {operation} | (fields.FIELDS if operation == 'updateInstance' else set()))
        key = body[operation]
        if operation == 'removeAdditional':
            if not isinstance(key, str) or not LIBRARY_ID.fullmatch(key):
                raise ValueError('请选择本片段里要移除的附加物体')
            args = ['set', '--seg', seg, '--remove-additional', key]
        else:
            fields.checked_id(key)
            options = (['--remove'] if operation == 'removeInstance' else
                       _instance_flags(fields.clean_fields({k: v for k, v in body.items() if k != operation})))
            args = ['instance', '--seg', seg, '--instance-id', key, *options]
        _need(args[0])
        with _lock:
            check_available([seg])
            _run(args)
        return state(seg)

    scope = body.get('scope', 'segment')
    if scope not in SCOPES:
        raise ValueError('作用范围只能是 本片段（segment）或 整条录制（recording）')
    role = model_role(body)
    common = {'modelId', 'scope', 'clear', 'role', 'targets', 'source'}
    fields.known_keys(body, common | fields.FIELDS | {'instanceId'} if role == 'additional' else common)
    if 'clear' in body and type(body['clear']) is not bool:
        raise ValueError('clear 应为布尔值')
    if body.get('clear'):
        if 'modelId' in body:
            raise ValueError('清除绑定时不能同时设置模型')
        args = ['set', '--source', '06-model', '--seg', seg, '--clear', '--scope', scope]
    else:
        model = body.get('modelId')
        if not isinstance(model, str) or not LIBRARY_ID.fullmatch(model):
            raise ValueError('请选择模型库里的模型')
        args = ['set', '--source', '06-model', '--seg', seg, '--model-id', model, '--scope', scope]
    targets = requested_targets(body)
    if role == 'additional':
        if body.get('clear') or scope != 'segment':
            raise ValueError('请为本录制片段选择要添加的库模型')
        if not fields.MODEL_ID.fullmatch(model):
            raise ValueError('附加物体模型编号最多 80 字符')
        options = fields.clean_fields({k: v for k, v in body.items() if k in fields.FIELDS})
        args.extend(['--add-object', *_instance_flags(options)])
        if 'instanceId' in body:
            args.extend(['--instance-id', fields.checked_id(body['instanceId'], model)])
        targets = targets or [seg]
    if targets is not None:
        if body.get('clear') or scope != 'segment':
            raise ValueError('指定片段时请选择库模型')
        validate_target_recording(seg, targets)
    _need('set')
    _need('resolve')
    with _lock:
        check_available(targets or [seg])
        if targets is None:
            _run(args)
            _run(['resolve', '--seg', seg])
        else:
            _run(args + ['--targets-stdin'], targets=targets, timeout=max(SET_TIMEOUT_S, 5 * len(targets)))
    return state(seg)


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == value and abs(value) < 1e7


def _point(value, size):
    if not (isinstance(value, (list, tuple)) and len(value) == 2 and all(_number(v) for v in value)):
        raise ValueError('点坐标需为 [x, y]')
    x, y = float(value[0]), float(value[1])
    if not (0 <= x <= size[0] and 0 <= y <= size[1]):
        raise ValueError(f'点 ({x:.0f}, {y:.0f}) 超出原始画面 {size[0]}x{size[1]}')
    return [round(x, 1), round(y, 1)]


def clean_prompt(prompt, start, size=RAW_SIZE):
    """The prompt as 02's s015_prep reads it (original left-eye pixels, prompt frame 0 = the range start)."""
    prompt = prompt or dict(type='auto_wrist')
    if not isinstance(prompt, dict) or prompt.get('type') not in PROMPTS:
        raise ValueError(f'提示方式只能是 {PROMPTS}')
    kind = prompt['type']
    frame_s = prompt.get('frameS', start)
    if not _number(frame_s) or abs(float(frame_s) - float(start)) > .05:
        raise ValueError('提示画面必须是起点那一帧（起点会随时间滑块移动）')
    # imageSize: the pixel frame of box / points (original left eye); 02 rescales when its decoded frames differ
    out = dict(type=kind, frame=0, frameS=round(float(frame_s), 3), imageSize=[int(size[0]), int(size[1])])
    if kind == 'box':
        box = prompt.get('box')
        if not (isinstance(box, (list, tuple)) and len(box) == 4 and all(_number(v) for v in box)):
            raise ValueError('框选需为 [x0, y0, x1, y1]')
        (x0, y0), (x1, y1) = _point(box[:2], size), _point(box[2:], size)
        x0, x1, y0, y1 = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
        if x1 - x0 < 8 or y1 - y0 < 8:
            raise ValueError('框太小（至少 8 像素）')
        out['box'] = [x0, y0, x1, y1]
    elif kind == 'click':
        points = [_point(v, size) for v in prompt.get('points') or []]
        negative = [_point(v, size) for v in prompt.get('negative') or []]
        if not points:
            raise ValueError('点选至少需要一个正点（左键点在物体上）')
        if len(points) + len(negative) > 20:
            raise ValueError('点太多（最多 20 个）')
        out.update(points=points, negative=negative)
    return out


def frames(seg):
    """GET /api/segments/<seg>/object-model/frames: the segment's left-eye preview frames for the prompt picker
    {clip, rawSize, previewSize, startS, endS, frames:[{t, url}]} (from the 01 display cache overlay.json)."""
    seg = _seg(seg)
    from workflow_segments import Segments
    from workflow_frame_cache import cache_dir
    segment = Segments().resolve(seg)
    overlay = cache_dir(segment) / 'overlay.json'
    rows, doc = [], {}
    by_eye = [{}, {}]
    if overlay.is_file():
        doc = json.loads(overlay.read_text(encoding='utf-8'))
        unavailable = set()
        preview = overlay.with_name('preview.json')
        if preview.is_file() and not doc.get('recordingDisplayRevision'):
            index = json.loads(preview.read_text(encoding='utf-8'))
            unavailable = {(item['i'], item['eye']) for item in index.get('missingExposures', [])}
        for i, frame in enumerate(doc.get('frames') or []):
            cams = frame.get('cameras') or []
            url = (cams[0] or {}).get('rawUrl') if cams else None
            if url and _number(frame.get('time_s')):
                rows.append(dict(t=round(float(frame['time_s']), 4), url=url))
            for eye, cam in enumerate(cams[:2]):
                if cam and cam.get('deviceNs') is not None and cam.get('rawUrl') and (i, f'cam{eye}') not in unavailable:
                    by_eye[eye][str(cam['deviceNs'])] = cam['rawUrl']
    else:
        from ego_capture.stereo_display import load_stereo_display, segment_display_grid, stereo_frame_url
        display = load_stereo_display(Path(segment.session))
        if display is None:
            raise ValueError('这个片段还没有 01 画面缓存，录制的双目画面缓存也还没生成')
        for row in segment_display_grid(display, segment.row['start_s'], segment.row['end_s']):
            for eye, side in enumerate(('left', 'right')):
                ns = row[f'{side}_device_ns']
                url = stereo_frame_url(display, eye, ns) if ns is not None else None
                if url:
                    by_eye[eye][str(ns)] = url
                    if eye == 0:
                        rows.append(dict(t=round(float(row['time_s']), 4), url=url))
    raw_sizes = {side: list(RAW_SIZE) for side in ('left', 'right')}
    try:
        cal = json.loads((Path(segment.session) / 'calibration.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        cal = {}
    for eye, side in enumerate(raw_sizes):
        intr = (cal.get('reported') or {}).get(f'/ego/camera/{eye}/intrinsics') or {}
        if all(type(intr.get(k)) is int and intr[k] > 0 for k in ('width', 'height')):
            raw_sizes[side] = [intr['width'], intr['height']]
    fields = _instance_fields()
    delivery = _data_root.viewer_data() / 'computed' / seg / 'manifest-01-delivery.json'
    exact = fields.expose_rows(json.loads(delivery.read_text(encoding='utf-8'))) if delivery.is_file() else []
    instance_frames = []
    for i, frame in enumerate(exact):
        urls = {}
        for eye, side in enumerate(raw_sizes):
            url = by_eye[eye].get(str(frame.get(f'{side}_device_ns')))
            if url:
                urls[side] = url
        if urls and _number(frame.get('time_s')):
            instance_frames.append(dict(frame=i, t=frame['time_s'], urls=urls))
    return dict(clip=seg, recordingId=segment.recording_id, rawSize=raw_sizes['left'], rawSizeByEye=raw_sizes,
                previewSize=doc.get('previewSize') or [960, 540], instanceFrames=instance_frames,
                startS=rows[0]['t'] if rows else None, endS=rows[-1]['t'] if rows else None, frames=rows)


def enrich_library(models):
    """list_library rows plus what the model's descriptor.json says about where it came from: origin, source
    {recordingId, segment, startS, endS}, descriptorLabel / descriptorDetectionText and quality of a reconstruction."""
    out = []
    for m in models or []:
        m = dict(m)
        path = (m.get('mesh') or {}).get('descriptor')
        if path:
            try:
                d = json.loads((_data_root.join(VIEWER.parent, path)).read_text(encoding='utf-8'))
            except (OSError, ValueError):
                d = {}
            if d.get('origin'):
                m['origin'] = d['origin']
            if isinstance(d.get('source'), dict):
                m['source'] = d['source']
            if d.get('origin') == 'reconstruction':
                if not imported(m.get('modelId')):
                    continue                      # a segment-only reconstruction is not part of the 06 library
                m['descriptorLabel'] = d.get('label')
                m['descriptorDetectionText'] = d.get('detectionText')
                rec = d.get('reconstruction') if isinstance(d.get('reconstruction'), dict) else {}
                q = rec.get('quality') if isinstance(rec.get('quality'), dict) else rec
                m['quality'] = {k: q.get(k) for k in ('frames', 'trackedFraction', 'extentM', 'depthResidualMm') if k in q}
        out.append(m)
    return out


def imported(model_id):
    """A reconstruction is in the 06 library when objects07/<modelId>/ holds a descriptor copy or import.json (02's
    rule, 2026-12-01: never read from the descriptor itself). Library (catalog) models count as imported."""
    if not isinstance(model_id, str) or not re.fullmatch(r'[A-Za-z0-9_.-]{1,120}', model_id):
        return False
    folder = OBJECTS07 / model_id
    return folder.is_dir() and (any(folder.glob('*/descriptor.json')) or (folder / 'import.json').is_file()
                                or any(folder.glob('*/import.json')))


def library():
    """GET /api/object-models: 02's library with origin / source from the descriptors."""
    compute = str(VIEWER / 'compute')
    if compute not in sys.path:
        sys.path.insert(0, compute)
    from s015_object_model import library_rows
    return dict(models=enrich_library(library_rows()))


def reconstruct(seg, body):
    """POST /api/segments/<seg>/object-model/reconstruct {sourceSeg, startS, endS, prompt, stride?, label?,
    detectionText?, rawSize?}: start 02's Point2Pose runner in its own process (it takes its own GPU lease); one
    reconstruction per target segment at a time. Optional flags are passed only when the runner lists them."""
    seg = _seg(seg)
    body = body or {}
    if body.get('source', '15-output') != '15-output':
        raise ValueError('重建时请选择 1.5 重建来源')
    source = _seg(body.get('sourceSeg', seg))
    start, end = body.get('startS'), body.get('endS')
    if not all(_number(t) for t in (start, end)) or not 0 <= start < end:
        raise ValueError('起止时间无效')
    if end - start > 120:
        raise ValueError('时间段太长（最多 120 s）')
    raw = body.get('rawSize')
    size = raw if isinstance(raw, list) and len(raw) == 2 and all(_number(v) and v > 0 for v in raw) else RAW_SIZE
    prompt = clean_prompt(body.get('prompt'), start, size)
    stride = body.get('stride', 2)
    if isinstance(stride, bool) or stride not in STRIDES:
        raise ValueError(f'抽帧间隔只能是 {STRIDES}')
    library_import = body.get('library', False)
    if not isinstance(library_import, bool):
        raise ValueError('「导入 06 模型库」只能是 true / false')
    label, text = body.get('label'), body.get('detectionText')
    for name, value, pattern in (('名称', label, None), ('英文检测词', text, r"[A-Za-z0-9 ,.'()-]*")):
        if value is None or value == '':
            continue
        if not isinstance(value, str) or len(value) > 80 or any(ord(c) < 32 for c in value) or \
                (pattern and not re.fullmatch(pattern, value)):
            raise ValueError(f'{name}无效' + ('（只用英文字母、数字和空格）' if pattern else '（最多 80 字）'))
    _need('reconstruct')
    flags = reconstruct_flags()
    targets = requested_targets(body)
    role = model_role(body)
    if targets or source != seg or role == 'additional':
        validate_target_recording(seg, targets or [seg], source=source)
    if role == 'additional':
        for key in targets or [seg]:
            doc = _manifest(key) or {}
            if not (doc.get('selection') or doc.get('previousSelection')):
                raise ValueError(f'请先为每个目标片段设置主物体：{key}')
    with _lock:
        check_available([seg, *(targets or [])])
        if any(job['process'].poll() is None and job['request'].get('sourceSeg') == source for job in _running.values()):
            raise ValueError('同一来源片段正在重建，完成后再使用此来源')
        job = _running.get(seg)
        if job is not None and job['process'].poll() is None:
            raise ValueError('这个片段已有一个重建在运行')
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_path = LOG_DIR / f'{seg}-{time.strftime("%Y%m%d-%H%M%S")}.log'
        log = log_path.open('wb')
        args = ['reconstruct', '--source', '15-output', '--seg', seg, '--source-seg', source, '--start', repr(float(start)),
                '--end', repr(float(end)), '--prompt', json.dumps(prompt, ensure_ascii=False)]
        if role == 'additional':
            args.append('--add-object')
        if 'library' in flags:
            args += ['--library', 'yes' if library_import else 'no']
        if 'stride' in flags:
            args += ['--stride', str(stride)]
        if label and 'label' in flags:
            args += ['--label', label.strip()]
        if text and 'detection-text' in flags:
            args += ['--detection-text', text.strip()]
        env = dict(os.environ, PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8')
        with log, (tempfile.TemporaryFile(dir=_data_root.layer('tmp')) if targets else nullcontext(None)) as target_input:
            if targets:
                args.append('--targets-stdin')
                target_input.write(json.dumps(targets).encode('ascii'))
                target_input.seek(0)
            process = subprocess.Popen([sys.executable, '-u', '-B', str(RUNNER), *args], cwd=str(WORKSPACE), env=env,
                                       stdout=log, stderr=subprocess.STDOUT, stdin=target_input or subprocess.DEVNULL,
                                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        _running[seg] = dict(process=process, startedAt=time.time(), log=str(log_path),
                             request=dict(targets=targets or [seg], role=role, sourceSeg=source, startS=start, endS=end, prompt=prompt, stride=stride,
                                          label=label or None, detectionText=text or None,
                                          library=library_import if 'library' in flags else None))
    return state(seg)


def active_jobs():
    """Running reconstructions as queue job rows (restart_services waits while any runs)."""
    with _lock:
        out = []
        for seg, job in list(_running.items()):
            if job['process'].poll() is None:
                out.append(dict(id='object-model-' + seg[4:16], clip=seg, status='running', kind='object_model_reconstruct'))
            else:
                _finished[seg] = dict(_outcome(job), at=time.time())
                _running.pop(seg, None)
        return out


LIBRARY_ID = re.compile(r'^[A-Za-z0-9_.-]{1,120}$')
LIBRARY_KEYS = {'label': str, 'object': str, 'objectLabel': str, 'recommend': bool, 'archive': bool, 'confirm': bool,
                'delete': bool}


class NotFound(LookupError):
    pass


def library_edit(model_id, body):
    """POST /api/object-models/<modelId>/library: edit the 06 library index (version name, object, recommended,
    archived) through 02's `s015_object_model.py library`, then the library. Unknown keys / wrong types -> ValueError
    (400); a model that is not in the library -> NotFound (404)."""
    if not isinstance(model_id, str) or not LIBRARY_ID.fullmatch(model_id):
        raise ValueError('模型编号无效')
    body = body if isinstance(body, dict) else None
    if body is None:
        raise ValueError('请求内容必须是 JSON 对象')
    extra = sorted(set(body) - set(LIBRARY_KEYS))
    if extra:
        raise ValueError('不支持的字段：' + '、'.join(extra))
    if not body:
        raise ValueError('没有要修改的字段')
    for key, kind in LIBRARY_KEYS.items():
        if key in body:
            value = body[key]
            if not isinstance(value, kind) or (kind is str and (len(value) > 120 or not value.strip())):
                raise ValueError(f'{key} 应为' + ('1–120 字的文字' if kind is str else 'true 或 false'))
    if body.get('recommend') is False:
        raise ValueError('暂不支持取消推荐：请推荐另一个版本')
    if 'delete' in body and (len(body) != 1 or body['delete'] is not True):
        raise ValueError('删除请求只能单独发送 {"delete": true}')
    if body.get('confirm') is False:
        raise ValueError('confirm 只能为 true（确认 1.5 结果入库）')
    if model_id not in {m.get('modelId') for m in library()['models']}:
        raise NotFound(f'模型库里没有 {model_id}')
    _need('library')
    args = ['library', '--model-id', model_id]
    for key, flag in (('label', '--label'), ('object', '--object'), ('objectLabel', '--object-label')):
        if key in body:
            args += [flag, body[key].strip()]
    if body.get('recommend') is True:
        args.append('--recommend')
    if 'archive' in body:
        args += ['--archive', 'yes' if body['archive'] else 'no']
    if body.get('confirm') is True:
        args.append('--confirm')
    if body.get('delete') is True:
        args.append('--delete')
    try:
        _run(args)
    except ValueError as error:
        print(f'[object-models] library edit {model_id} failed: {error}', file=sys.stderr, flush=True)
        raise
    return library()


IMPORT_SUFFIXES = ('.obj', '.stl', '.ply', '.glb', '.gltf', '.off')
IMPORT_UNITS = ('mm', 'cm', 'm', 'in')
IMPORT_MAX_BYTES = 50 * 2 ** 20            # decoded mesh file
IMPORT_MAX_BODY = 70 * 2 ** 20             # request body (base64 + fields); service.py checks Content-Length first
IMPORT_TIMEOUT_S = 600


def import_source_name(filename):
    """The user's file name as a model-id hint for s015 (--source-name): basename without the extension, only
    [A-Za-z0-9_.-] kept (others -> _), at most 60 characters; None when nothing is left. Never used in a path."""
    base = re.split(r'[/\\]', str(filename))[-1]
    stem = base.rsplit('.', 1)[0] if '.' in base else base
    clean = re.sub(r'[^A-Za-z0-9_.-]', '_', stem)[:60].strip('._')
    return clean or None


def library_import(body):
    """POST /api/object-models/import {filename, dataBase64, units, label, object?, objectLabel?}: a CAD / mesh file into
    the 06 library through 02's `s015_object_model.py library-import`, then the library. The file name is used only
    for its extension; the file is written into a fresh folder under the data root's tmp layer and removed after."""
    import base64
    import binascii
    import shutil
    import tempfile
    if not isinstance(body, dict):
        raise ValueError('请求内容必须是 JSON 对象')
    allowed = {'filename', 'dataBase64', 'units', 'label', 'object', 'objectLabel'}
    extra = sorted(set(body) - allowed)
    if extra:
        raise ValueError('不支持的字段：' + '、'.join(extra))
    for key in ('filename', 'dataBase64', 'units', 'label'):
        if not isinstance(body.get(key), str) or not body[key].strip():
            raise ValueError(f'缺少 {key}')
    for key in ('filename', 'label', 'object', 'objectLabel'):
        if key in body and (not isinstance(body[key], str) or len(body[key]) > 120 or not body[key].strip()):
            raise ValueError(f'{key} 应为 1–120 字的文字')
    suffix = os.path.splitext(body['filename'].strip())[1].lower()
    if suffix not in IMPORT_SUFFIXES:
        raise ValueError('只支持 ' + ' '.join(IMPORT_SUFFIXES) + ' 文件')
    if body['units'] not in IMPORT_UNITS:
        raise ValueError('units 应为 ' + '、'.join(IMPORT_UNITS))
    data = body['dataBase64'].strip()
    if len(data) * 3 // 4 > IMPORT_MAX_BYTES:
        raise ValueError(f'文件超过 {IMPORT_MAX_BYTES // 2 ** 20} MB')
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError('dataBase64 不是有效的 base64') from None
    if not raw:
        raise ValueError('文件是空的')
    if len(raw) > IMPORT_MAX_BYTES:
        raise ValueError(f'文件超过 {IMPORT_MAX_BYTES // 2 ** 20} MB')
    _need('library-import')
    sys.path.insert(0, str(VIEWER.parents[2] / 'scripts'))
    import data_root
    folder = Path(tempfile.mkdtemp(prefix='library-import-', dir=str(data_root.layer('tmp'))))
    try:
        path = folder / ('upload' + suffix)
        path.write_bytes(raw)
        args = ['library-import', '--file', str(path), '--units', body['units'], '--label', body['label'].strip()]
        if body.get('object'):
            args += ['--object', body['object'].strip()]
        if body.get('objectLabel'):
            args += ['--object-label', body['objectLabel'].strip()]
        source = import_source_name(body['filename'].strip())
        if source:
            args += ['--source-name', source]
        try:
            _run(args, timeout=IMPORT_TIMEOUT_S)
        except ValueError as error:
            print(f'[object-models] library import ({suffix}) failed: {error}', file=sys.stderr, flush=True)
            raise
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return library()


PACKAGE_RUNNER = VIEWER / 'compute' / 's015_library_package.py'
PACKAGE_MAX_BYTES = 200 * 2 ** 20          # decoded .zip
PACKAGE_MAX_BODY = 280 * 2 ** 20           # request body; service.py checks Content-Length first
PACKAGE_TIMEOUT_S = 600


def _data_root_module():
    scripts = str(VIEWER.parents[2] / 'scripts')
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import data_root
    return data_root


def _run_package(args):
    """02's s015_library_package.py (a separate script from the 1.5 runner); its last stdout line is JSON."""
    if not PACKAGE_RUNNER.is_file():
        raise Unavailable('02 的模型库打包程序（compute/s015_library_package.py）尚未安装；请稍后再试')
    out = subprocess.run([sys.executable, '-B', str(PACKAGE_RUNNER), *args], cwd=str(WORKSPACE), capture_output=True,
                         text=True, encoding='utf-8', errors='replace', timeout=PACKAGE_TIMEOUT_S,
                         creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    text = (out.stdout or '').strip()
    if out.returncode != 0:
        err = (out.stderr or out.stdout or '').strip()
        line = err.splitlines()[-1] if err else f's015_library_package.py {args[0]} 失败（代码 {out.returncode}）'
        print(f'[object-models] package {args[0]} failed: {line}', file=sys.stderr, flush=True)
        raise ValueError(line)
    try:
        return json.loads(text.splitlines()[-1]) if text else {}
    except ValueError:
        raise ValueError('打包程序没有返回可读的结果') from None


def library_remove(body):
    if not isinstance(body, dict) or set(body) != {'modelIds'} or not isinstance(body['modelIds'], list) or not body['modelIds']:
        raise ValueError('请选择要删除的模型')
    ids = body['modelIds']
    if any(not isinstance(i, str) or not LIBRARY_ID.fullmatch(i) for i in ids):
        raise ValueError('模型编号无效')
    _run(['library', '--delete-stdin'], targets=ids)
    return dict(models=library()['models'], removed=list(dict.fromkeys(ids)))


def library_export(body):
    """POST /api/object-models/export {modelIds:[...]} | {all:true}: a zip of the chosen library models under the data
    root's exports layer (kept 7 days), downloadable from 8793 at /data/exports/<file> (downloadUrl is relative, like workflow_downloads)."""
    import datetime
    if not isinstance(body, dict) or set(body) - {'modelIds', 'all'} or len(body) != 1:
        raise ValueError('请只发送 modelIds（列表）或 all: true 其中之一')
    if 'all' in body:
        if body['all'] is not True:
            raise ValueError('all 只能为 true')
        ids = None
    else:
        ids = body['modelIds']
        if not isinstance(ids, list) or not ids or len(ids) > 500:
            raise ValueError('modelIds 应为 1–500 个模型编号')
        if any(not isinstance(i, str) or not LIBRARY_ID.fullmatch(i) for i in ids):
            raise ValueError('modelIds 里有无效的模型编号')
        known = {m.get('modelId') for m in library()['models']}
        missing = [i for i in ids if i not in known]
        if missing:
            raise NotFound('模型库里没有 ' + '、'.join(missing[:5]))
        ids = list(dict.fromkeys(ids))
    name = f'model-library-{datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")}.zip'
    out = _data_root_module().layer('exports') / name
    result = _run_package(['export', '--out', str(out), *(['--all'] if ids is None else ['--model-id', *ids])])
    return dict(downloadUrl='data/exports/' + name, filename=name, models=result.get('models') or ids or [],
                bytes=result.get('bytes'))


def library_import_package(body):
    """POST /api/object-models/import-package {filename, dataBase64}: import a 06 library package (.zip) through
    s015_library_package.py import; the zip is written under a fresh folder in the data root's tmp layer and removed
    after. Returns {result, models}."""
    import base64
    import binascii
    import shutil
    import tempfile
    if not isinstance(body, dict) or set(body) - {'filename', 'dataBase64'}:
        raise ValueError('只接受 filename 和 dataBase64')
    name, data = body.get('filename'), body.get('dataBase64')
    if not isinstance(name, str) or len(name) > 120 or os.path.splitext(name.strip())[1].lower() != '.zip':
        raise ValueError('请选择 .zip 模型库包')
    if not isinstance(data, str) or not data.strip():
        raise ValueError('缺少 dataBase64')
    data = data.strip()
    if len(data) * 3 // 4 > PACKAGE_MAX_BYTES:
        raise ValueError(f'模型库包超过 {PACKAGE_MAX_BYTES // 2 ** 20} MB')
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError('dataBase64 不是有效的 base64') from None
    if not raw or len(raw) > PACKAGE_MAX_BYTES:
        raise ValueError('模型库包为空或过大')
    folder = Path(tempfile.mkdtemp(prefix='library-package-', dir=str(_data_root_module().layer('tmp'))))
    try:
        path = folder / 'package.zip'
        path.write_bytes(raw)
        result = _run_package(['import', '--file', str(path)])
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return dict(result=result, models=library()['models'])


def import_model(seg, body):
    """POST /api/segments/<seg>/object-model/import: copy the reconstruction the segment uses into the 06 library
    (02's `s015_object_model.py import --seg`; it writes objects07/<modelId>/ + import.json and keeps the descriptor
    bytes and the modelHash), then the state."""
    seg = _seg(seg)
    _need('import')
    _run(['import', '--seg', seg])
    return state(seg)
