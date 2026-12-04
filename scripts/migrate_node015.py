"""One-time migration to the 1.5 object model node (2026-12-01): write viewer/computed/<seg>/manifest-015-object-model.json
for every registered segment from 02's current selection (compute/s02_object_model.resolve), so 02 can read the node
instead of choosing the model itself.

Safety: --dry-run (default) writes nothing and lists, per segment, the selection, its modelHash and every 02 result that
recorded a 'model' input with another hash. Without --dry-run it writes only new files (an existing manifest-015 is
never overwritten) and refuses to write anything when any recorded 02 model hash differs from the new modelHash
(unless --allow-mismatch). modelHash = s02_object_model.model_hash(selection), the value 02 records as its 'model'
input, so an unchanged choice keeps every 02 result current.

    python scripts/migrate_node015.py [--dry-run | --write] [--json report.json]
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import argparse
import datetime
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIEWER = ROOT / 'outputs/toporetarget-human-pilot-20261026/viewer'
for p in (str(ROOT / 'scripts'), str(ROOT / 'code'), str(VIEWER / 'compute')):
    if p not in sys.path:
        sys.path.append(p)

from workflow_freshness import OBJECT_MODEL_POINTER, OBJECT_MODEL_SCHEMA  # noqa: E402

SOURCE = {'02_manual': 'library', '07_mesh': 'library', 'recording_target': 'recording_target'}


def selection_row(sel, scope):
    """02's resolve() result -> the 1.5 selection block."""
    if not sel or not sel.get('modelId'):
        return None
    src = sel.get('source', '02_manual')
    out = dict(modelId=sel['modelId'], modelSha256=sel['modelSha256'], source=SOURCE.get(src, 'library'),
               resolvedFrom='segment_override' if scope == 'segment' else
               'recording_target' if src == 'recording_target' else 'recording_default',
               migratedFrom=dict(source=src, appliedAt=sel.get('appliedAt')))
    for key in ('descriptorUrl', 'descriptorSha256'):
        if sel.get(key):
            out[key] = sel[key]
    return out


def recorded_02_hashes(seg_key, manifest):
    """{pointer file: normalised recorded 'model' hash} of every 02 result of the segment that recorded a model."""
    import s02_object_model as om
    from workflow_method_registry import nodes
    out = {}
    for method, row in nodes()['tracking']['methods'].items():
        pointer = row.get('segPointer')
        path = _data_root.viewer_data() / 'computed' / seg_key / pointer if pointer else None
        if not path or not path.is_file():
            continue
        result = json.loads(path.read_text(encoding='utf-8'))
        if 'model' in (result.get('inputPortsSha256') or {}):
            out[method] = om.normalise_recorded(result, manifest)
    return out


def plan(keys=None):
    import s02_object_model as om
    from workflow_segments import Segments
    segments = Segments()
    rows = []
    for seg in segments.items():
        if seg.legacy or (keys is not None and seg.key not in keys):
            continue
        delivery = _data_root.viewer_data() / 'computed' / seg.key / 'manifest-01-delivery.json'
        manifest = json.loads(delivery.read_text(encoding='utf-8')) if delivery.is_file() else None
        try:
            folder = om.recording_dir(seg.recording_id)
        except (ValueError, OSError):
            folder = None
        sel = om.resolve(manifest, folder, segment=seg.key)
        selection = selection_row(sel, (sel or {}).get('scope'))
        model_hash = om.model_hash(sel) if selection else None
        recorded = recorded_02_hashes(seg.key, manifest) if manifest else {}
        mismatches = {m: h for m, h in recorded.items() if h != model_hash}
        target = _data_root.viewer_data() / 'computed' / seg.key / OBJECT_MODEL_POINTER
        doc = dict(schema=OBJECT_MODEL_SCHEMA, clip=seg.key, recordingId=seg.recording_id,
                   status='selected' if selection else 'missing', selection=selection, modelHash=model_hash,
                   migrated=dict(by='scripts/migrate_node015.py',
                                 at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')))
        if not selection:
            doc['error'] = '没有选择物体模型（02 未选、01 也没有录制目标提示）'
        rows.append(dict(clip=seg.key, recordingId=seg.recording_id, segmentId=seg.segment_id, exists=target.is_file(),
                         status=doc['status'], modelId=(selection or {}).get('modelId'),
                         source=(selection or {}).get('source'), resolvedFrom=(selection or {}).get('resolvedFrom'),
                         modelHash=model_hash, recorded02=len(recorded), mismatches=mismatches, doc=doc, path=str(target)))
    return rows


def ensure_segment(key):
    """A newly published segment gets its manifest-015 (from 02's current selection, as the migration does); an
    existing one is never overwritten. Returns the written path or None. Callers treat any exception as non-fatal."""
    from workflow_capture_inputs import publish_json
    for r in plan({key}):
        if r['exists']:
            return None
        publish_json(_data_root.resolve(r['path']), dict(r['doc'], migrated=None, createdBy='workflow_segments.register'))
        return r['path']
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', default=True)
    mode.add_argument('--write', action='store_true')
    parser.add_argument('--allow-mismatch', action='store_true')
    parser.add_argument('--json', help='write the full report here')
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    rows = plan()
    bad = [r for r in rows if r['mismatches']]
    for r in rows:
        flag = 'MISMATCH ' + json.dumps({k: (v or '-')[:12] for k, v in r['mismatches'].items()}) if r['mismatches'] else ''
        print(f"{r['clip'][:12]} {r['recordingId'][:22]:22} {r['segmentId'][:16]:16} {r['status']:8} "
              f"{r['modelId'] or '-':14} {r['source'] or '-':16} {r['resolvedFrom'] or '-':18} "
              f"{(r['modelHash'] or '-')[:12]} 02:{r['recorded02']} {'exists ' if r['exists'] else ''}{flag}")
    print(f'segments {len(rows)}; with 02 model records {sum(1 for r in rows if r["recorded02"])}; mismatches {len(bad)}; '
          f'already present {sum(r["exists"] for r in rows)}')
    if args.json:
        Path(args.json).write_text(json.dumps([{k: v for k, v in r.items() if k != 'doc'} for r in rows],
                                              ensure_ascii=False, indent=1), encoding='utf-8')
    if not args.write:
        return 0
    if bad and not args.allow_mismatch:
        print('未写入：有 02 结果记录的模型哈希与新 modelHash 不一致（见上），请先核对')
        return 2
    from workflow_capture_inputs import publish_json
    written = 0
    for r in rows:
        if r['exists']:
            continue
        publish_json(_data_root.resolve(r['path']), r['doc'])
        written += 1
    print(f'written {written} new {OBJECT_MODEL_POINTER}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
