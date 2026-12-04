"""Run a 03 segment from the immutable 01 delivery and its prepared clock context."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import data_root
from workflow_perception_contract import PerceptionTimeout, finite_json, method_limit_s, publish_json

SCHEMA = 'ego-03-delivery-context-v1'
CONTEXT_DIR = 'remote-03-inputs'
CONTEXT_NAME = 'context.json'


@dataclass(frozen=True)
class DeliverySegment:
    key: str
    recording_id: str
    segment_id: str
    revision: str
    session: Path

    def identity(self):
        return dict(clip=self.key, recordingId=self.recording_id, segmentId=self.segment_id,
                    segmentRevision=self.revision)


def context_entry(snap, seg):
    """Select the content-addressed 03 context from this job's input manifest."""
    matches = []
    for rel, digest in snap.items():
        parts = PurePosixPath(rel).parts
        if parts[-4:] == (CONTEXT_DIR, seg, digest, CONTEXT_NAME):
            matches.append((rel, digest))
    if len(matches) != 1:
        raise ValueError('03 snapshot needs exactly one prepared context for its segment')
    return matches[0]


def _snapshot_path(rel, root):
    parts = PurePosixPath(rel).parts
    if not parts or '..' in parts or '\\' in rel or ':' in rel or PurePosixPath(rel).is_absolute():
        raise ValueError('03 snapshot contains an invalid relative path')
    path = root.joinpath(*parts).resolve()
    if not path.is_relative_to(root):
        raise ValueError('03 snapshot path leaves the data workspace')
    return path


def load_context(seg, snap):
    """Load and cross-check the context against the exact 01 delivery in this snapshot."""
    root = data_root.data_workspace().resolve()
    rel, digest = context_entry(snap, seg)
    raw = _snapshot_path(rel, root).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('03 context checksum does not match its snapshot')
    doc = json.loads(raw)
    if doc.get('schema') != SCHEMA or doc.get('clip') != seg:
        raise ValueError('03 context belongs to another segment or schema')
    from workflow_03_seg import delivery
    segment = DeliverySegment(seg, doc['recordingId'], doc['segmentId'], doc['segmentRevision'],
                              _snapshot_path(doc['session'], root))
    d = delivery(segment)
    if not d or d['manifest'].get('recordingId') != segment.recording_id:
        raise ValueError('03 context has no matching 01 delivery')
    if d['manifest']['deliverySha256'] != doc['deliverySha256'] or (
            hashlib.sha256(d['path'].read_bytes()).hexdigest() != doc['deliveryFileSha256']):
        raise ValueError('03 context was prepared from another 01 delivery revision')
    if d['manifest'].get('segmentRevision') not in (None, segment.revision):
        raise ValueError('03 context was prepared from another segment revision')
    # These are the source files that the host checked while deriving clock anchors.
    # Match the frozen blob index so a context and its transport cannot silently mix revisions.
    for path, expected in doc['sourceBindings'].items():
        if not _snapshot_path(path, root).is_file() or snap.get(path) != expected:
            raise ValueError(f'03 context and frozen input disagree: {path}')
    return segment, doc


def published_current(segment, method):
    """Whether 03 has a current pointer whose artifact checksums still agree."""
    from workflow_03_seg import delivery, result_state
    from workflow_method_registry import segment_pointer
    try:
        d = delivery(segment)
        if not d:
            return False
        folder = d['path'].parent
        name = segment_pointer('skeleton', method)
        if not name or not (folder / name).is_file():
            return False
        row = json.loads((folder / name).read_text(encoding='utf-8'))
        if row.get('status') not in (None, 'complete'):
            return False
        for key, value in row.items():
            expected = row.get(key[:-3] + 'Sha256')
            if key.endswith('Url') and isinstance(value, str) and isinstance(expected, str):
                path = data_root.join(data_root.code_root() / data_root.VIEWER_REL.parent, value)
                if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                    return False
        return result_state(segment, method, row, d['manifest'])['state'] == 'current'
    except (ImportError, OSError, ValueError, KeyError, TypeError):
        return False


def run_context(segment, doc, method, destination, *, check=lambda: None):
    """Publish the normal 03 artifacts and write its existing perception payload."""
    from workflow_03_seg import run
    started = time.monotonic()
    limit_s = method_limit_s('skeleton', method)
    warnings = []

    def limit():
        check()
        if time.monotonic() - started > limit_s:
            raise PerceptionTimeout(f'Perception interval exceeds the {limit_s:.0f} s limit of {method}')

    interval = doc['interval']
    status, reason, frames, extra = 'complete', None, [], {}
    try:
        frames, extra = run(segment, interval, method, doc['workflowCalibration'], limit)
    except PerceptionTimeout as error:
        if published_current(segment, method):
            warnings.append(dict(code='slow', message=str(error)))
        else:
            status, reason = 'needs_input', str(error)
    except (OSError, ValueError, KeyError) as error:
        status, reason = 'needs_input', str(error)

    files = {str(data_root.data_workspace() / path): expected for path, expected in doc['sourceBindings'].items()}
    check()
    elapsed = time.monotonic() - started
    if elapsed > limit_s and not warnings:
        warnings.append(dict(code='slow', message=f'took {elapsed:.0f} s, over the {limit_s:.0f} s limit of {method}'))
    payload = dict(schema='ego-workflow-perception-v1', **segment.identity(), stage='skeleton', method=method,
                   status=status, reason=reason, files=files, frames=frames, worldFrame=interval.get('worldFrame'),
                   sampleAssociation=doc['sampleAssociation'], tactileTiming=None,
                   physicalExposureSyncQualified=False, elapsedSeconds=round(elapsed, 1), limitSeconds=limit_s,
                   warnings=warnings, **extra)
    publish_json(destination, finite_json(payload))
    return payload
