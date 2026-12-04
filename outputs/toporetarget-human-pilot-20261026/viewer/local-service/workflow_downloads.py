"""Build explicit local downloads without launching model or physics workers."""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
from pathlib import Path
import re
import sys
import threading
import json
import os
import hashlib

ROOT = Path(__file__).resolve().parents[4]
SCRIPTS = ROOT / 'scripts'
_BUILD_LOCK = threading.Lock()
VIEWER = ROOT / 'outputs/toporetarget-human-pilot-20261026/viewer'


def native_episode(clip, selection, segment=None):
    """Serve an already exported native episode; never route it to MuJoCo."""
    from isaac_artifact_contract import asset_path, source_current, code_current, scene_current
    if selection.get('robot') != 'fr3_sharpa_right' or selection.get('engine') != 'isaac':
        raise ValueError('A native episode requires FR3＋Sharpa and Isaac together')
    if segment is not None and selection.get('executionLocation') == 'local':
        from workflow_target_handoff import target_physics, variant_selection
        variant = selection.get('augmentationEnabled') is True
        if variant:
            selection = variant_selection(selection)
        else:
            selection = dict(selection, improve='R0', physics='R0')
        receipt, result = target_physics(clip, selection, require_pass=False,
                                         segment=segment.identity(), augmentation=variant)
        return archive_native(segment, selection, receipt, result)
    if any(selection.get(k,'R0') != 'R0' for k in ('physics','improve')):
        raise ValueError('The current native Isaac export executes R0 only; correction and search exports are not connected')
    if (selection.get('object','recorded') != 'recorded' or
            selection.get('sceneSet','deployment') not in {'deployment','source_scene','native_local'} or
            selection.get('environment','normal') != 'normal'):
        raise ValueError('The selected native object or environment has no connected execution')
    if selection.get('sceneSet')=='native_local':
        if selection.get('scene') not in {'baseline','near-left','near-tilt'} or isinstance(selection.get('seed'),bool) or not isinstance(selection.get('seed'),int) or not 0<=selection['seed']<=2**31-1:
            raise ValueError('Select a connected native local scene and an integer seed from 0 to 2147483647')
    pointer = _data_root.viewer_data()/'computed'/clip/'manifest.json'
    if not pointer.is_file():raise ValueError('The selected clip has no current source manifest')
    raw = pointer.read_bytes()
    source = json.loads(raw)
    current = dict(sourceBundle=source.get('resultBundleUrl'), sourceManifestSha256=hashlib.sha256(raw).hexdigest(),
                   targetRevision=source.get('targetRevision','default'))
    keys = ('tracking','skeleton','robot','retarget','engine','isaacVersion','executionLocation','sourceMethod','object','sceneSet','environment')
    paths = sorted((VIEWER/'pipeline-artifacts'/clip).glob('pipeline_isaac_export-*/result.json'),
                   key=lambda p:p.stat().st_mtime, reverse=True)
    for path in paths:
        result = json.loads(path.read_text(encoding='utf8'))
        if result.get('status') != 'complete' or not source_current(result,current) or not code_current(result):continue
        if any(result.get('selection',{}).get(k) != selection.get(k) for k in keys if k in selection):continue
        if not scene_current(result,selection):continue
        if selection.get('sceneSet')=='native_local' and any(result.get('selection',{}).get(k)!=selection.get(k) for k in ('scene','seed')):continue
        if not result.get('exportPackage') or not result.get('exportManifest'):continue
        archive, manifest_path = asset_path(result['exportPackage']), asset_path(result['exportManifest'])
        if not archive.is_file() or not manifest_path.is_file():continue
        manifest = json.loads(manifest_path.read_text(encoding='utf8'))
        if manifest.get('missingPhysics') or not (manifest.get('physicalExecution') or {}).get('physicsRecords'):
            continue
        return dict(path=str(archive), manifest_path=str(manifest_path), downloadUrl=Path(_data_root.relpath(archive,VIEWER.parent)).as_posix(), manifestUrl=Path(_data_root.relpath(manifest_path,VIEWER.parent)).as_posix(), filename=archive.name,
                    manifest=manifest)
    raise ValueError('No current native Isaac export exists. Run stage 09 for the selected workflow first.')


def archive_native(segment, selection, receipt, result):
    from tempfile import NamedTemporaryFile
    from zipfile import ZipFile, ZIP_STORED
    from isaac_artifact_contract import asset_path, SOURCE_KEYS
    from workflow_capture_inputs import digest, publish_json
    from workflow_segments import fingerprint

    paths = list(dict.fromkeys([receipt, *[asset_path(p) for p in result['requiredFiles']]]))
    manifest = dict(schema='ego-workflow-native-episode-v1', **segment.identity(),
                    **{key:result[key] for key in SOURCE_KEYS}, selection=selection,
                    source04Execution=result.get('source04Execution'),
                    augmentationBaseline=result.get('augmentationBaseline'),
                    physicalExecution=dict(physicsRecords=result['physicsRecords']),
                    actualExecuted=True, missingPhysics=False,
                    physicalPass=all(r.get('physicalPass') is True for r in result['physicsRecords']),
                    qualifiedForTraining=False, policyExecution=False,
                    files=[dict(path='files/' + str(i) + '/' + path.name, sha256=digest(path))
                           for i, path in enumerate(paths)])
    output = _data_root.viewer_data() / 'ego-downloads' / segment.key / fingerprint(manifest)[:24]
    output.mkdir(parents=True, exist_ok=True)
    archive, sidecar = output/'robot-episode.zip', output/'manifest.json'
    if not archive.exists():
        with NamedTemporaryFile(dir=output, suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
        try:
            with ZipFile(temporary, 'w', compression=ZIP_STORED) as target:
                target.writestr('manifest.json', json.dumps(manifest, ensure_ascii=False))
                for entry, path in zip(manifest['files'], paths):
                    target.write(path, entry['path'])
                    if digest(path) != entry['sha256']:
                        raise ValueError('机器人产物在导出期间已变化。')
            os.replace(temporary, archive)
        finally:
            temporary.unlink(missing_ok=True)
    publish_json(sidecar, manifest)
    return dict(path=str(archive), manifest_path=str(sidecar),
                downloadUrl=_data_root.rel(archive, VIEWER.parent).as_posix(),
                manifestUrl=_data_root.rel(sidecar, VIEWER.parent).as_posix(), filename=archive.name, manifest=manifest)


def preview_manifest(kind, manifest):
    if kind == 'native':
        selection = manifest.get('selection', {})
        reference = manifest.get('reference', {})
        physical = manifest.get('physicalExecution') or {}
        records = physical.get('physicsRecords', [])
        paths = []
        for item in manifest.get('files', []):
            value = item if isinstance(item, str) else item.get('path') or item.get('archive_path')
            if value:paths.append(value)
        paths += [reference[k] for k in ('referenceFile', 'sourceMetadata') if reference.get(k)]
        paths += reference.get('requiredFiles', []) + physical.get('requiredFiles', [])
        paths = list(dict.fromkeys(paths))
        contracts = list(dict.fromkeys(r['controlContract'] for r in records if r.get('controlContract')))
        executions = [{k:r[k] for k in ('id', 'executionId', 'physicalPass', 'qualified', 'fullHorizon',
                      'frameCount', 'sourceReconstructionQualified', 'actionSupervisionQualified', 'metrics') if k in r}
                      for r in records]
        return dict(schema=manifest.get('schema'), clip=manifest.get('clip'),
                    source={**{k:manifest[k] for k in ('sourceBundle', 'sourceManifestSha256', 'targetRevision') if k in manifest},
                            **{k:selection[k] for k in ('tracking', 'skeleton') if k in selection},
                            **{k:reference[k] for k in ('referenceFile', 'sourceMetadata') if k in reference}},
                    target={**{k:selection[k] for k in ('robot', 'engine', 'retarget', 'object', 'sceneSet', 'scene', 'seed', 'environment') if k in selection},
                            **{k:manifest[k] for k in ('sceneConfig','sceneConfigHash','sceneId','sceneSeed') if k in manifest},
                            'controlContracts':contracts},
                    qualification=dict(qualifiedForTraining=manifest.get('qualifiedForTraining'),
                                       policyExecution=manifest.get('policyExecution'),
                                       missingPhysics=manifest.get('missingPhysics'), executions=executions),
                    tactile=dict(source='simulation',
                                 evidenceFiles=[p for p in paths if Path(p).name in {'trace.npz','physics-substeps.npz'}]),
                    counts=dict(controlSteps=reference.get('controlSteps'),
                                referenceDurationSeconds=reference.get('referenceDurationSeconds'),
                                physicalRecordCount=len(records),
                                uniqueExecutions=len({r['executionId'] for r in records if r.get('executionId')}),
                                fileCount=len(paths)),
                    files=[dict(path=p) for p in paths])
    keys = ('schema', 'clip', 'session', 'counts', 'interval', 'source_handedness',
            'physical_sync_verified', 'all_recorded_samples_in_interval_included', 'archive_bytes') if kind == 'ego' else (
            'schema', 'id', 'clip', 'source', 'target', 'environment', 'coverage', 'qualification', 'tactile')
    result = {key: manifest[key] for key in keys if key in manifest}
    result['files'] = [{key: item[key] for key in ('archive_path', 'path', 'bytes', 'sha256') if key in item}
                       for item in manifest.get('files', [])]
    if kind == 'episode':
        record = next((item for item in manifest.get('files', []) if item.get('project_path', '').endswith('/robot-tactile-diagnostic.npz')), None)
        if record:
            path = (_data_root.join(ROOT, record['project_path'])).resolve()
            if not _data_root.within(path, ROOT) or not path.is_file() or path.stat().st_size > 64 * 1024**2:
                raise ValueError('Invalid physical preview source')
            if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
                raise ValueError('Physical preview source changed since export')
            import numpy as np
            with np.load(path, allow_pickle=False) as data:
                fields = ('time_s', 'source_relative_s', 'measured_q', 'commanded_action', 'object_position_m', 'tactile_normal_N')
                count = len(data['time_s'])
                if not count or any(len(data[key]) != count or not np.isfinite(data[key]).all() for key in fields):
                    raise ValueError('Physical preview samples are not aligned and finite')
                indices = np.unique(np.linspace(0, count - 1, min(count, 240), dtype=int))
                result['robotTimeline'] = dict(jointNames=data['joint_names'].tolist(), sampleCount=count, subsampled=len(indices) < count,
                    samples=[{key: data[key][i].tolist() for key in fields} for i in indices])
    return result


def bound_export(segment, selection):
    from workflow_capture_inputs import publish_json
    from workflow_segments import fingerprint
    kind = selection.get('output', 'robot_episode')
    if kind == 'workflow':
        manifest = dict(schema='ego-pipeline-workflow-v1', segment=segment.identity(), selection=selection)
        path = _data_root.viewer_data() / 'ego-downloads' / segment.key / (fingerprint(manifest)[:24] + '-workflow.json')
        publish_json(path, manifest)
        return dict(downloadUrl=_data_root.rel(path, VIEWER.parent).as_posix(), message='流程配置已保存。')
    if kind == 'interaction':
        from run_source04_grasp_fidelity import source_for, BASE, OUTPUT, PLACEMENT_METHOD, sha, read
        from source04_methods import validate_source_selection
        validate_source_selection(selection)
        frozen = source_for(segment.key, create=False)
        row = read(BASE / 'comparisons' / (frozen.parent.name + '.json'))
        if row.get('sourceManifestSha256') != sha(frozen):
            raise ValueError('04 回执与当前录制来源不匹配')
        result = (row.get('methods') or {}).get(PLACEMENT_METHOD) or {}
        if result.get('actualExecuted') is not True:
            raise ValueError('当前选择暂无可导出的 04 实际执行记录')
        job = result.get('jobID')
        if not isinstance(job, str) or not re.fullmatch(r'multifinger-[a-f0-9]{16}', job):
            raise ValueError('04 执行版本无效')
        directory = (BASE / 'runs' / frozen.parent.name / job).resolve()
        launch = read(directory / 'local-launch.json')
        if (launch.get('sourceID') != frozen.parent.name or launch.get('engine') != selection.get('engine')
                or launch.get('version') != selection.get('isaacVersion') or launch.get('localGPUOnly') is not True):
            raise ValueError('04 的实际运行身份与当前选择不匹配')
        from zipfile import ZipFile, ZIP_DEFLATED
        from tempfile import NamedTemporaryFile
        from workflow_capture_inputs import digest
        files = [directory / 'report.json', directory / 'native/result.json', directory / 'native/physics.npz']
        if not all(path.is_file() for path in files):
            raise ValueError('04 执行包缺少报告或物理记录')
        actual = read(files[1])
        if actual.get('actualExecuted') is not True:
            raise ValueError('04 原生回执未证明实际执行')
        for name in ('video', 'tactile', 'density'):
            url = (result.get('assets') or {}).get(name)
            if url:
                path = (OUTPUT / url).resolve()
                if _data_root.within(path, directory) and path.is_file() and path not in files:
                    files.append(path)
        manifest = dict(schema='ego-source-physics-export-v1', **segment.identity(),
                        sourceID=frozen.parent.name, sourceManifestSha256=sha(frozen), sourceJobID=job,
                        actualExecuted=True, completedFullSource=actual.get('completedFullSource') is True,
                        qualified=result.get('qualified') is True,
                        files=[dict(path=_data_root.rel(path, directory).as_posix(), sha256=digest(path)) for path in files])
        output = _data_root.viewer_data() / 'ego-downloads' / segment.key / fingerprint(manifest)[:24]
        output.mkdir(parents=True, exist_ok=True)
        archive = output / 'source-physics.zip'
        with NamedTemporaryFile(dir=output, suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
        try:
            with ZipFile(temporary, 'w', compression=ZIP_DEFLATED) as target:
                for path, item in zip(files, manifest['files']):
                    target.write(path, item['path'])
                target.writestr('manifest.json', json.dumps(manifest, ensure_ascii=False))
            os.replace(temporary, archive)
        finally:
            temporary.unlink(missing_ok=True)
        return dict(downloadUrl=_data_root.rel(archive, VIEWER.parent).as_posix(), message='04 实际物理记录已打包。')
    if kind != 'robot_episode':
        raise ValueError('未知的导出类型')
    with _BUILD_LOCK:
        package = native_episode(segment.key, selection, segment)
    return dict(downloadUrl=package['downloadUrl'], message='已定位匹配的实际机器人产物包。')


def build_batch(segments, kind, selection):
    from tempfile import NamedTemporaryFile
    from zipfile import ZipFile, ZIP_STORED
    from workflow_segments import fingerprint
    from workflow_capture_inputs import digest, publish_json
    from export_aligned_ego_clip import build as ego
    records = []
    children = {}
    for segment in segments:
        try:
            if kind == 'episode' and selection.get('engine') != 'isaac':
                raise ValueError('该执行器尚未接入训练包导出')
            result = ego(segment.key) if kind == 'ego' else native_episode(segment.key, selection, segment)
            bundle = _data_root.resolve(result['path'])
            member = segment.recording_id + '/' + segment.key + '/' + bundle.name
            children[member] = bundle
            records.append(dict(**segment.identity(), status='complete', path=member,
                                sha256=digest(bundle), bytes=bundle.stat().st_size))
        except (OSError, ValueError, KeyError) as error:
            records.append(dict(**segment.identity(), status='unavailable', reason=str(error)))
    completed = len(children)
    if not completed:
        raise ValueError('没有可打包的产物：' + '；'.join(row['reason'] for row in records))
    manifest = dict(schema='ego-workflow-batch-export-v1', kind=kind, entries=records,
                    completedCount=completed, failedCount=len(records)-completed)
    key = fingerprint(manifest)[:24]
    output = _data_root.viewer_data() / 'ego-downloads' / 'batches' / key
    output.mkdir(parents=True, exist_ok=True)
    archive = output / (kind + '-batch.zip')
    sidecar = output / 'manifest.json'
    with NamedTemporaryFile(dir=output, suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with ZipFile(temporary, 'w', compression=ZIP_STORED) as target:
            for member, path in children.items():
                target.write(path, member)
            target.writestr('manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2))
        os.replace(temporary, archive)
        publish_json(sidecar, manifest)
    finally:
        temporary.unlink(missing_ok=True)
    return dict(downloadUrl=_data_root.rel(archive, VIEWER.parent).as_posix(), filename=archive.name,
                manifestUrl=_data_root.rel(sidecar, VIEWER.parent).as_posix(), **manifest)


def generate(body):
    from workflow_segments import Segments
    registry = Segments(VIEWER, ROOT)
    import importlib
    importlib.invalidate_caches()
    clip, kind = body.get('clip'), body.get('kind')
    if kind in {'ego_batch', 'episode_batch'}:
        references = body.get('segments', body.get('clips'))
        if not isinstance(references, list) or not 1 <= len(references) <= 256:
            raise ValueError('Choose 1–256 recording segments')
        entries = registry.items()
        segments = [registry.resolve(ref, entries) for ref in references]
        if body.get('clips', [s.key for s in segments]) != [s.key for s in segments]:
            raise ValueError('Download clip list disagrees with the selected recording segments')
        if len({s.key for s in segments}) != len(segments):
            raise ValueError('Duplicate segment in download request')
        selection = body.get('selection', {})
        if not isinstance(selection, dict) or len(selection) > 40:
            raise ValueError('Invalid workflow selection')
        with _BUILD_LOCK:
            return build_batch(segments, kind.removesuffix('_batch'), selection)
    segment = registry.resolve(body.get('segment', clip))
    if clip != segment.key:
        raise ValueError('Download clip disagrees with the selected recording segment')
    if not isinstance(clip, str) or not re.fullmatch(r'[a-z][a-z0-9_-]{0,79}', clip):
        raise ValueError('Invalid recording clip')
    if kind not in {'ego', 'episode'}:
        raise ValueError('Unknown download kind')
    selection = body.get('selection', {})
    if not isinstance(selection, dict) or len(selection) > 40:
        raise ValueError('Invalid workflow selection')
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    with _BUILD_LOCK:
        if kind == 'ego':
            from export_aligned_ego_clip import build
            result = build(clip)
        else:
            if selection.get('robot') == 'fr3_sharpa_right' or selection.get('engine') == 'isaac':
                result = native_episode(clip, selection, segment)
            else:
                raise ValueError('该执行器尚未接入训练包导出')
        path = VIEWER / 'download-packages.json'
        catalog = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'schema': 'workflow-downloads-v1', 'packages': []}
        entry = {key: result.get(key) for key in ('downloadUrl', 'manifestUrl', 'filename')}
        entry.update(**segment.identity(), kind=kind, selection=selection if kind == 'episode' else None,
                     sourceManifestSha256=result.get('manifest', {}).get('sourceManifestSha256') or result.get('manifest', {}).get('source', {}).get('manifest_sha256'),
                     preview=preview_manifest('native' if kind=='episode' and selection.get('engine')=='isaac' else kind, result.get('manifest', {})))
        result['preview'] = entry['preview']
        catalog['packages'] = [row for row in catalog['packages'] if not (row['clip'] == clip and row['kind'] == kind and row.get('selection') == entry['selection'])] + [entry]
        for name, text in [('download-packages.json', json.dumps(catalog, ensure_ascii=False)),
                           ('download-packages.js', 'window.EGO_DOWNLOAD_PACKAGES=' + json.dumps(catalog, ensure_ascii=False) + ';\n')]:
            temporary = VIEWER / (name + '.partial')
            temporary.write_text(text, encoding='utf-8')
            os.replace(temporary, _data_root.join(VIEWER, name))
        return result
