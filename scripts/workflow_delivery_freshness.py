"""One rule for whether a node result is still valid for the current 01 delivery of its segment.

Every reader of a 02/03 (and later) segment result asks judge() instead of comparing hashes itself:
the page (workflow_segment_view), the 02 runner (workflow_02_seg.pointer_state), 03, and the 04 gates
(source04_delivery, source04_upstream).

States
  missing      no result pointer
  incomplete   pointer exists but status is not 'complete', or it names another segment
  not_30hz     a non-static result that is not on the 01 delivery 30 Hz grid
  current      bound to this delivery: deliverySha256 and samplingIdentitySha256 both equal
  rebindable   the delivery fingerprint changed but nothing the method read did: same sampling identity and
               every input it recorded in inputPortsSha256 hashes the same now -> rebind, no recompute
  stale        anything else: the inputs changed, recompute

Input hashes follow the delivery's own table: portSha256[port], 'handSamples.wrists' = wristsSha256, a dotted field
'port.field' (e.g. 'touch.legacyChannels', 'touch.cells', 'touch.cells30', 'handSamples.emf') = the port's
fieldSha256[field], else the canonical hash of the port block. On a v1 port (no fieldSha256) the v1 field
(touch.legacyChannels, handSamples.base) is the whole port. A result that recorded a bare port before the port's v2
(touch, handSamples) read only the v1 content, so it is unchanged when its value equals the v1 field's sha256 now. Inputs that are not delivery ports (e.g. 03's touchMap) are passed by the
caller in `extra`; an input the caller cannot hash makes the result 'stale', never silently 'current'.
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import hashlib
import json

CURRENT, REBINDABLE = 'current', 'rebindable'
LABELS = {'missing': '未计算', 'incomplete': '结果未完成或不属于该片段', 'not_30hz': '不在 01 交付的 30 Hz 网格上',
          'current': '与当前 01 交付一致', 'rebindable': '01 交付指纹变了但方法读到的输入未变，可重新绑定（无需重算）',
          'stale': '结果绑定的 01 交付已更换且输入有变化，需要重算', 'no_delivery': '片段没有 01 交付清单'}


def canonical_sha256(value):
    """Same canonical JSON as workflow_delivery.canonical_sha256."""
    data = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False, ensure_ascii=False)
    return hashlib.sha256(data.encode('utf-8')).hexdigest()


V1_FIELD = {'touch': 'legacyChannels', 'handSamples': 'base'}   # field of a v2 port whose sha256 is the v1 portSha256


# Inputs whose content is a delivery annotation (excluded from deliverySha256, see workflow_delivery.ANNOTATIONS):
# 'handSamples.wristSigma' = the sha256 of manifest['wristSigma'][<handSamples side>], 'handSamples.fusedWrists' = the
# sha256 of manifest['fusedWrists'][<side>], 'exoObservations' = the sha256 of manifest['exoObservations'], 'exoCamera' =
# the sha256 of manifest['exoCamera'] (also on present=false; a delivery without the block hashes to None). Because the
# delivery fingerprint does not move when they change, a result that recorded one is also checked against it on an
# unchanged delivery.
ANNOTATION_INPUTS = ('handSamples.wristSigma', 'handSamples.fusedWrists', 'exoObservations', 'exoCamera')
SIDED_ANNOTATIONS = {'handSamples.wristSigma': 'wristSigma', 'handSamples.fusedWrists': 'fusedWrists'}


def port_hash(manifest, name):
    ports = manifest.get('ports') or {}
    if name in SIDED_ANNOTATIONS:
        side = str((ports.get('handSamples') or {}).get('side') or 'left').lower()
        return ((manifest.get(SIDED_ANNOTATIONS[name]) or {}).get(side) or {}).get('sha256')
    if name in ('exoObservations', 'exoCamera'):
        return (manifest.get(name) or {}).get('sha256')
    if name == 'boardAboveTableM':
        # 2026-11-30: top-level 01 block (board-face height above the table, no sha256 of its own); None when the
        # delivery has no block (02 declares this input only when the block is delivered; it does not read a missing
        # block as 0)
        value = manifest.get(name)
        return canonical_sha256(value) if value else None
    if name == 'handSamples.wrists':
        hand = ports.get('handSamples') or {}
        return hand.get('wristsSha256') or canonical_sha256(hand.get('wrists') or [])
    if '.' in name:
        port, field = name.split('.', 1)
        block = ports.get(port) or {}
        fields = block.get('fieldSha256')
        if fields is not None:
            return fields.get(field)                  # not delivered -> None -> cannot be confirmed
        if V1_FIELD.get(port) == field:               # a v1 port is exactly its v1 field
            return (manifest.get('portSha256') or {}).get(port) or canonical_sha256(block)
        value = block.get(field)                      # a field 01 delivers inline without fieldSha256
        if isinstance(value, dict) and value:         # (e.g. handShape.clockAlignment): its own sha256, else canonical
            return value.get('sha256') or canonical_sha256(value)
        return None
    return (manifest.get('portSha256') or {}).get(name) or canonical_sha256(ports.get(name) or {})


# Data-root relocation (2026-12-01, storage plan step 1). 01 writes file locations into the ports as workspace-relative
# strings (e.g. 'outputs/capture-station/sessions/<rec>/glove.bin') and every port / field fingerprint hashes those
# strings. When the data root (capture_config output_root) moves, 01 re-delivers with the new location and every
# fingerprint changes although no content did. relocated_hash() recomputes a fingerprint the way 01 does, after writing
# the location of this recording's session back to a root it had before (LEGACY_ROOTS): a result recorded under the
# old root then still matches (rebindable, no recompute). The rewrite touches only strings inside
# '<root>/sessions/<this recording>/'; locations outside the data root (archives, viewer results) are left as they are.
LEGACY_ROOTS = ('outputs/capture-station/',)
_HAND_V2_KEYS = ('portVersion', 'emf', 'fieldSha256', 'clockAlignment')


def _session_prefix(manifest):
    """The prefix 01 wrote before 'sessions/<recordingId>/' in this delivery (most common one), or None."""
    rec = manifest.get('recordingId')
    if not rec:
        return None
    marker = f'sessions/{rec}/'
    seen = {}

    def walk(v):
        if isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
        elif isinstance(v, str):
            s = v.replace('\\', '/')
            i = s.find(marker)
            if i >= 0:
                seen[s[:i]] = seen.get(s[:i], 0) + 1
    walk(manifest.get('ports') or {})
    return max(seen, key=seen.get) if seen else None


def _rewrite(value, old, new, rec):
    """value with every string '<old>sessions/<rec>/...' written as '<new>sessions/<rec>/...' (same separators as
    01 wrote: forward slashes)."""
    if isinstance(value, dict):
        return {k: _rewrite(v, old, new, rec) for k, v in value.items()}
    if isinstance(value, list):
        return [_rewrite(v, old, new, rec) for v in value]
    if isinstance(value, str):
        s = value.replace('\\', '/')
        head = old + f'sessions/{rec}/'
        if s.startswith(head) and value.replace('\\', '/') == s:
            return new + s[len(old):]
    return value


def _recompute(block, name):
    """A port / field fingerprint computed from the port block the way 01 computes it (workflow_delivery)."""
    if '.' not in name:
        return canonical_sha256(block)
    port_block, field = block, name.split('.', 1)[1]
    if field == 'legacyChannels':
        return canonical_sha256(port_block.get('legacyChannels')) if port_block.get('legacyChannels') else None
    if field == 'base':
        return canonical_sha256({k: v for k, v in port_block.items() if k not in _HAND_V2_KEYS})
    if field == 'wrists':
        return port_block.get('wristsSha256')
    entry = port_block.get(field)
    if isinstance(entry, dict) and entry:
        if field == 'clockAlignment':
            return entry.get('sha256') or canonical_sha256(entry)
        return canonical_sha256({k: v for k, v in entry.items() if k != 'sha256'})
    return None


def relocated_hashes(manifest, name):
    """Fingerprints of input `name` as they were before the data root moved: one per LEGACY_ROOTS entry that differs
    from the root this delivery was written with. Empty when the input is not a delivery port or nothing moved."""
    if name in ANNOTATION_INPUTS or name == 'boardAboveTableM' or name == 'handSamples.wrists':
        return []
    current = _session_prefix(manifest)
    if current is None:
        return []
    block = (manifest.get('ports') or {}).get(name.split('.', 1)[0])
    if not isinstance(block, dict):
        return []
    rec = manifest['recordingId']
    out = []
    for old in LEGACY_ROOTS:
        if old == current:
            continue
        moved = _rewrite(block, current, old, rec)
        if isinstance(moved.get('fieldSha256'), dict):        # the field fingerprints inside the port moved too
            port = name.split('.', 1)[0]
            moved['fieldSha256'] = {f: (_recompute(moved, f'{port}.{f}') or v) for f, v in moved['fieldSha256'].items()}
        names =[name] + ([f'{name}.{V1_FIELD[name]}'] if name in V1_FIELD else [])   # a v1 result of a v2 port
        for n in names:
            try:
                h = _recompute(moved, n)
            except (TypeError, ValueError):
                h = None
            if h:
                out.append(h)
    return out


def v1_hash(manifest, port):
    """sha256 of the v1 content of a v2 port (its V1_FIELD fingerprint), or None."""
    field = V1_FIELD.get(port)
    return (((manifest.get('ports') or {}).get(port) or {}).get('fieldSha256') or {}).get(field) if field else None


def input_hashes(manifest, names, extra=None):
    """{input name: sha256} for the named inputs (delivery ports, or values supplied in extra)."""
    extra = extra or {}
    return {name: extra[name] if name in extra else port_hash(manifest, name) for name in names}


def judge(row, manifest, *, clip, extra=None, static=False):
    """Check delivery, declared inputs, and the method registry version."""
    verdict = judge_delivery(row, manifest, clip=clip, extra=extra, static=static)
    if verdict['state'] in (CURRENT, REBINDABLE) and row:
        changed = method_version_changed(row)
        if changed:
            return dict(state='stale', reason=f'方法已更新，需重算（{changed[1]} → {changed[0]}）', changed=['methodVersion'])
    return verdict


def method_version_changed(row):
    """(registry methodVersion, recorded methodVersion) when the result was made by another version of its method,
    else None. Only judged when both are declared: the registry row's methodVersion and the result's methodVersion."""
    recorded = row.get('methodVersion')
    method = row.get('methodId') or row.get('method')
    if not recorded or not isinstance(method, str):
        return None
    try:
        from workflow_method_registry import canonical, nodes
        for node, spec in nodes().items():
            entry = (spec.get('methods') or {}).get(canonical(node, method))
            if entry and entry.get('methodVersion'):
                return (entry['methodVersion'], recorded) if entry['methodVersion'] != recorded else None
    except (ImportError, OSError, ValueError, KeyError):
        return None
    return None


def judge_delivery(row, manifest, *, clip, extra=None, static=False):
    """{'state', 'reason'[, 'missing' | 'changed']} of one result pointer row against the segment's current delivery.

    Missing records never count as unchanged: a result that does not record its 01 binding, the inputs it read,
    or one of the node's own inputs (extra) cannot be confirmed, and is 'stale' with the missing field named."""
    def out(state, reason=None, **detail):
        return dict(state=state, reason=reason or LABELS[state], **detail)
    if row is None:
        return out('missing')
    if manifest is None or not manifest.get('deliverySha256') or not manifest.get('samplingIdentitySha256'):
        return out('no_delivery')
    if row.get('status') != 'complete' or row.get('clip', clip) != clip:
        return out('incomplete')
    if not static and row.get('outputHz') not in (30, None):
        return out('not_30hz')
    unbound = [k for k in ('deliverySha256', 'samplingIdentitySha256') if not row.get(k)]
    if unbound:
        return out('stale', '结果没有记录绑定的 01 交付（' + '、'.join(unbound) + '），无法确认，需要重算', missing=unbound)
    identity = (manifest['deliverySha256'], manifest['samplingIdentitySha256'])
    recorded = row.get('inputPortsSha256')
    recorded = recorded if isinstance(recorded, dict) else None
    extra = extra or {}
    if (row['deliverySha256'], row['samplingIdentitySha256']) == identity:
        # Same delivery, but an annotation input it read may have changed (it is not in the delivery fingerprint).
        moved = [k for k in ANNOTATION_INPUTS if recorded and k in recorded and recorded[k] != port_hash(manifest, k)]
        if moved:
            return out('stale', '01 交付的标注输入已变化（' + '、'.join(moved) + '），需要重算', changed=moved)
        # Same delivery, but a node's own inputs (extra, e.g. 03's touch map) may have changed since the run.
        unrecorded = [k for k in extra if recorded is None or k not in recorded]
        if unrecorded:
            return out('stale', '结果没有记录方法自身的输入（' + '、'.join(unrecorded) + '），无法确认，需要重算',
                       missing=unrecorded)
        changed = [k for k in extra if recorded[k] != extra[k]]
        if changed:
            return out('stale', '方法自身的输入已变化（' + '、'.join(changed) + '），需要重算', changed=changed)
        return out(CURRENT)
    if row['samplingIdentitySha256'] != identity[1]:
        return out('stale', '01 采样网格（samplingIdentitySha256）已变化，需要重算', changed=['samplingIdentitySha256'])
    if not recorded:
        return out('stale', '01 交付已更换，结果没有记录读取的输入（inputPortsSha256），无法判断能否重新绑定，需要重算',
                   missing=['inputPortsSha256'])
    # Every recorded input must be hashable now: a delivery port, the wrist sub-key, or supplied in extra.
    unknown = [k for k in recorded if k not in extra and k not in ('handSamples.wrists', 'boardAboveTableM')
               and k not in ANNOTATION_INPUTS
               and k.split('.', 1)[0] not in (manifest.get('ports') or {})]
    if unknown:
        return out('stale', '记录的输入（' + '、'.join(unknown) + '）现在无法核对，需要重算', missing=unknown)
    unrecorded = [k for k in extra if k not in recorded]
    if unrecorded:
        return out('stale', '结果没有记录方法自身的输入（' + '、'.join(unrecorded) + '），无法确认，需要重算',
                   missing=unrecorded)
    try:
        now = input_hashes(manifest, list(recorded), extra)
    except (TypeError, ValueError):
        return out('stale', '输入哈希无法计算，需要重算')
    changed = [k for k in recorded if now.get(k) != recorded[k]
               and not (k in V1_FIELD and recorded[k] is not None and recorded[k] == v1_hash(manifest, k))
               and not (k not in extra and recorded[k] is not None and recorded[k] in relocated_hashes(manifest, k))]
    if changed:
        return out('stale', '01 交付已更换且输入有变化（' + '、'.join(changed) + '），需要重算', changed=changed)
    return out(REBINDABLE)


def require_current(row, manifest, *, clip, what):
    """For gates that need a result computed on this delivery (04): raise with the unified reason otherwise."""
    verdict = judge(row, manifest, clip=clip)
    if verdict['state'] != CURRENT:
        raise ValueError(f"{what}：{verdict['reason']}")
    return verdict


PAGE = __import__('pathlib').Path(__file__).resolve().parents[1] / 'outputs/toporetarget-human-pilot-20261026'


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def check_pointer(row, manifest, *, clip, static=False, root=None, judge_result=judge):
    """Problems that keep a newly written result pointer from replacing the old one ([] = may take effect).

    The new pointer must be a complete result of this segment, current for this delivery (judge), record the
    inputs it read (inputPortsSha256), and every file it names (*Url) must exist, with its *Sha256 if given."""
    root = __import__('pathlib').Path(root or PAGE)
    problems = []
    if not isinstance(row, dict):
        return ['指针不是 JSON 对象']
    if not isinstance(row.get('methodId'), str) or not row['methodId']:
        problems.append('缺少 methodId')
    if row.get('clip') != clip:
        problems.append(f"clip 为 {row.get('clip')!r}，应为 {clip}")
    verdict = judge_result(row, manifest, clip=clip, static=static)
    if verdict['state'] != CURRENT:
        problems.append(verdict['reason'])
    # inputPortsSha256 is recommended (without it a later delivery change can only mean 'stale'), not required.
    for key, value in row.items():
        if not key.endswith('Url') or not isinstance(value, str) or '://' in value:
            continue
        path = _data_root.join(root, value).resolve()   # stored page-relative URL (mirror layout)
        if not _data_root.within(path, root.resolve()) or not path.is_file():
            problems.append(f'{key} 指向的文件不存在：{value}')
            continue
        expected = row.get(key[:-3] + 'Sha256')
        if isinstance(expected, str) and len(expected) == 64 and _file_sha256(path) != expected:
            problems.append(f'{key} 的文件与 {key[:-3]}Sha256 不符')
    return problems


def replace_pointer(path, row, manifest, *, clip, static=False, root=None, judge_result=judge):
    """Check first, then replace atomically; a pointer that fails the check leaves the old one untouched."""
    problems = check_pointer(row, manifest, clip=clip, static=static, root=root, judge_result=judge_result)
    if problems:
        raise ValueError('新结果未通过检查，原结果保持不变：' + '；'.join(problems))
    path = __import__('pathlib').Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(row, ensure_ascii=False, indent=1), encoding='utf8')
    __import__('os').replace(tmp, path)
    return row
