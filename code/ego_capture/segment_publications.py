"""Prepare a registered capture clip's 01 inputs without holding the catalog lock."""

from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from time import perf_counter, time
from uuid import uuid4

from workflow_capture_inputs import capture_inputs, publish_json
from workflow_segments import _registry_lock, input_publication, node015_resolve, publication_path, read


PENDING = ('queued', 'running')
READY = ('complete', 'observations_ready')
PHASES = {
    'source': '核对整理结果',
    'recording_inputs': '读取录制缓存',
    'assemble': '组装 30 Hz 输入',
    'touch': '准备 30 Hz 触觉',
    'bind_touch': '绑定触觉交付',
    'write_delivery': '写入 01 交付',
    'spatial': '整理空间索引',
    'preview': '准备回放索引',
    'model': '准备 1.5 模型清单',
}
ERRORS = (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError)


class SegmentPublications:
    def __init__(self, registry, preview_root):
        self.registry = registry
        self.preview_root = preview_root
        self.prepare_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='ego-01')
        self.stereo_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='ego-01-stereo')
        self.scheduled = set()
        self.lock = Lock()

    def reserve(self, item, new):
        existing = input_publication(item, self.registry.viewer)
        if not new and existing:
            return existing
        state = dict(item.identity(), jobId=uuid4().hex, state='queued', queuedAt=time(),
                     phase='等待交付', stages=[])
        publish_json(publication_path(self.registry.viewer, item.key), state)
        return state

    def _current(self, item, job):
        saved = input_publication(item, self.registry.viewer)
        return saved is not None and saved['jobId'] == job['jobId']

    def _active(self, item, job):
        return self._current(item, job) and self.registry.resolve(item.identity()).key == item.key

    def _save(self, item, job, *, require_active=False):
        with _registry_lock:
            try:
                active = self._active(item, job) if require_active else self._current(item, job)
            except (OSError, ValueError, KeyError):
                return False
            if active:
                publish_json(publication_path(self.registry.viewer, item.key), job)
            return active

    def _schedule(self, item, job, kind, pool, action):
        key = job['jobId'], kind
        with self.lock:
            if key in self.scheduled:
                return
            self.scheduled.add(key)

        def run():
            try:
                action(item, dict(job))
            finally:
                with self.lock:
                    self.scheduled.discard(key)

        pool.submit(run)

    def enqueue(self, item, job):
        if job['state'] in PENDING:
            self._schedule(item, job, 'delivery', self.prepare_pool, self._prepare)
        elif job['state'] == 'ready' and (job.get('stereo') or {}).get('state') in PENDING:
            self._schedule(item, job, 'stereo', self.stereo_pool, self._measure_stereo)

    def recover(self):
        for item in self.registry.items():
            if not item.legacy and (job := input_publication(item, self.registry.viewer)):
                self.enqueue(item, job)

    def retry(self, item):
        with _registry_lock:
            self.registry.resolve(item.identity())
            existing = input_publication(item, self.registry.viewer)
            if not existing:
                raise ValueError('该片段未使用后台交付')
            job = self.reserve(item, new=existing['state'] in ('failed', 'needs_input'))
        self.enqueue(item, job)
        return dict(item.identity(), publication=job)

    def _prepare(self, item, job):
        job.update(state='running', startedAt=time(), stages=[])
        began = perf_counter()
        previous = None
        mark = began

        def step(name):
            nonlocal previous, mark
            now = perf_counter()
            if previous:
                job['stages'].append(dict(name=PHASES[previous], seconds=round(now - mark, 3)))
            previous, mark = name, now
            if name:
                job.update(phase=PHASES[name], phaseStartedAt=time())
                self._save(item, job)

        if not self._save(item, job, require_active=True):
            return
        try:
            step('source')
            status, manifest = self._write_inputs(item, step)
            if status in READY:
                if manifest and (manifest.get('sampling') or {}).get('gridSource') == 'full_rate_packets':
                    from workflow_frame_cache import ensure_cache

                    step('preview')
                    failures = [row['error'] for row in ensure_cache([item.key], self.registry, workers=1)
                                if row.get('error')]
                    if failures:
                        job['previewWarning'] = failures[0]
                if not self.registry.standalone:
                    step('model')
                    node015_resolve(item.key)
                job.update(state='ready', phase='01 已就绪', deliveryStatus=status)
                if manifest and manifest.get('stereoQuality'):
                    job['stereo'] = dict(state='complete', reused=True, result=manifest['stereoQuality'])
                elif manifest:
                    job['stereo'] = dict(state='queued')
            else:
                missing = [row.get('reason') for row in (manifest or {}).get('missing', []) if not row.get('optional')]
                job.update(state='needs_input', phase='01 缺少输入',
                           deliveryStatus=status, reason=next((reason for reason in missing if reason), '请先完成录制整理与空间对齐'))
        except ERRORS as error:
            job.update(state='failed', phase='01 交付失败', reason=str(error))
        step(None)
        job.update(finishedAt=time(), seconds=round(perf_counter() - began, 3))
        if self._save(item, job, require_active=True):
            self.enqueue(item, job)

    def _write_inputs(self, item, step):
        quality = read(item.session / 'derived/quality.json')
        if quality.get('session_id') != item.recording_id or not quality.get('stereo_pairs_paired'):
            raise ValueError('请先整理本次录制的双目数据')
        if self.registry.standalone:
            capture_inputs(item, project=self.preview_root)
            return 'observations_ready', None

        from workflow_delivery import external_browser_capture, recording_metadata, write_delivery
        from workflow_alignment import NOT_ALIGNED, RECORDING_WORLD, segment_world

        derived = item.session / 'derived'
        if (derived / RECORDING_WORLD).is_file():
            _, _, problem = segment_world(item)
            if problem not in (None, NOT_ALIGNED):
                raise ValueError(problem)
        if (not (derived / RECORDING_WORLD).is_file() or not (derived / 'world-reference.json').is_file()):
            if not external_browser_capture(recording_metadata(item.session)):
                return None, None

        _, manifest = write_delivery(item.key, viewer=self.registry.viewer, segments=self.registry,
                                     project=self.registry.project, defer_stereo=True, on_stage=step)
        return manifest['status'], manifest

    def _measure_stereo(self, item, job):
        from workflow_delivery import FILENAME, delivery_stereo_quality

        began = perf_counter()
        job['stereo'] = dict(state='running', startedAt=time())
        if not self._save(item, job, require_active=True):
            return
        try:
            path = publication_path(self.registry.viewer, item.key).with_name(FILENAME)
            manifest = read(path)
            measured = delivery_stereo_quality(manifest, item.session)
            current = read(path)
            if not measured or current.get('deliverySha256') != manifest.get('deliverySha256'):
                job['stereo'].update(state='unavailable')
            else:
                job['stereo'].update(state='complete', result=measured,
                                     deliverySha256=manifest['deliverySha256'])
        except ERRORS as error:
            job['stereo'].update(state='failed', reason=str(error))
        job['stereo']['seconds'] = round(perf_counter() - began, 3)
        self._save(item, job, require_active=True)
