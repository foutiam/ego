"""Reversibly remove recordings and unpublish their scoped workflow segments."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import uuid

from workflow_segments import Segments, fingerprint, identifier, read, _registry_lock


def _plan(recording_id, *, segments):
    recording_id = identifier(recording_id)
    project = segments.project.resolve()
    source_root = (project / 'data/ego/external/touchscale').resolve()
    registry_root = segments.registry.resolve()
    if not source_root.is_relative_to(project) or not registry_root.is_relative_to(project):
        raise ValueError('导入素材目录超出项目范围')
    source = source_root / recording_id
    derived = registry_root / recording_id
    if source.is_symlink() or derived.is_symlink():
        raise ValueError('不支持移除符号链接录制')
    if not source.is_dir() or source.resolve().parent != source_root:
        raise ValueError('找不到指定的导入录制')
    if derived.exists() and (not derived.is_dir() or derived.resolve().parent != registry_root):
        raise ValueError('关联登记路径不安全')
    session, meta = segments.session(recording_id, 'touchscale_rgbd')
    if session != source.resolve() or meta.get('recording_format') != 'touchscale_rgbd':
        raise ValueError('导入录制身份不匹配')
    registry_path = derived / 'segments.json'
    if registry_path.is_symlink():
        raise ValueError('片段登记不能是符号链接')
    registry = read(registry_path) if registry_path.exists() else None
    rows = []
    if registry is not None:
        if registry.get('schema') != 'ego-workflow-segments-v1' or registry.get('recordingId') != recording_id:
            raise ValueError('片段登记身份不匹配')
        if not isinstance(registry.get('segments'), list):
            raise ValueError('片段登记格式无效')
        for row in registry['segments']:
            if row.get('recording_id') not in (None, recording_id) or row.get('session_id') not in (None, recording_id):
                raise ValueError('片段登记包含其他录制')
            if row.get('recording_format') != 'touchscale_rgbd':
                raise ValueError('片段登记来源不匹配')
            if not row.get('deleted') and row.get('recorded_status') == 'recorded':
                segment = segments.row(recording_id, row)
                public = segment.public_row()
                rows.append(dict(segmentId=segment.segment_id, clip=segment.key,
                                 displayName=public.get('display_id') or segment.segment_id))
    payload = dict(recordingId=recording_id, origin='touchscale_rgbd', metadata=meta,
                   registry=registry, source=str(source), derived=str(derived))
    signature = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'),
                                          ensure_ascii=False, allow_nan=False).encode('utf-8')).hexdigest()
    return dict(recordingId=recording_id, origin='touchscale_rgbd', segments=rows,
                segmentCount=len(rows), signature=signature), source, derived


def impact(recording_id, *, segments=None):
    segments = segments or Segments()
    with _registry_lock:
        return _plan(recording_id, segments=segments)[0]


def remove(recording_id, signature, *, segments=None):
    segments = segments or Segments()
    if not isinstance(signature, str):
        raise ValueError('缺少删除前预览，请刷新后重试')
    with _registry_lock:
        summary, source, derived = _plan(recording_id, segments=segments)
        if summary['signature'] != signature:
            raise ValueError('录制或关联片段已变化，请重新查看删除影响')
        archive_root = segments.project / 'data/ego/deleted-imported-recordings'
        if archive_root.is_symlink():
            raise ValueError('回收目录不能是符号链接')
        archive_root.mkdir(parents=True, exist_ok=True)
        if not archive_root.resolve().is_relative_to(segments.project):
            raise ValueError('回收目录超出项目范围')
        archive = archive_root / (recording_id + '-' + uuid.uuid4().hex)
        archive.mkdir()
        moved_registry = False
        try:
            # Unpublish the recording's scoped registry before moving its source.
            if derived.exists():
                derived.rename(archive / 'derived')
                moved_registry = True
            source.rename(archive / 'recording')
        except Exception:
            if moved_registry:
                (archive / 'derived').rename(derived)
            archive.rmdir()
            raise
        return dict(removed=recording_id, segmentCount=summary['segmentCount'],
                    archivePath=str(archive), retainedOutputs=True)


def _capture_plan(recording_id, segments):
    source, metadata = segments.session(recording_id, 'capture')
    if source != segments.capture_root / 'sessions' / recording_id:
        raise ValueError('录制目录超出当前采集目录')
    items = [segment.identity() for segment in segments.items() if segment.recording_id == recording_id]
    summary = dict(recordingId=recording_id, segmentCount=len(items),
                   signature=fingerprint(dict(source=str(source), metadata=metadata, segments=items)))
    return summary, source, items


def capture_impact(recording_id, *, segments):
    with _registry_lock:
        return _capture_plan(recording_id, segments)[0]


def remove_capture(recording_id, signature, *, segments):
    from workflow_capture_inputs import publish_json

    if not isinstance(signature, str):
        raise ValueError('缺少删除前预览，请刷新后重试')
    with _registry_lock:
        summary, source, items = _capture_plan(recording_id, segments)
        if summary['signature'] != signature:
            raise ValueError('录制或关联片段已变化，请重新确认删除')

        archive_root = segments.capture_root / 'deleted-recordings'
        marker = segments.removal_marker(recording_id)
        if (archive_root.resolve() != archive_root or
                marker.parent.resolve() != segments.registry.resolve() / marker.parent.name):
            raise ValueError('回收目录或片段登记目录超出配置路径')
        archive_root.mkdir(parents=True, exist_ok=True)
        archive = archive_root / (recording_id + '-' + uuid.uuid4().hex)
        publish_json(marker, dict(recordingId=recording_id, sourcePath=str(source),
                                  archivePath=str(archive), segments=items))
        source.rename(archive)
        return dict(removed=recording_id, segmentCount=summary['segmentCount'],
                    archivePath=str(archive), retainedOutputs=True)
