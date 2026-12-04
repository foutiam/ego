"""Bindings shared by the workbench catalog, planning and batch submission.

Registry layout (docs/design/WORKFLOW_METHOD_REGISTRY.md):
  viewer/workflow-methods.json               index: version, ports, node -> workflow-methods/<node>.json
  viewer/workflow-methods/<node>.json        registered methods of one node
  viewer/workflow-methods/testing/<node>/<method>.json
                                             new testing methods: not registered, discovered automatically;
                                             a file that fails the format check is left out and reported.
"""
import json
import re
from functools import lru_cache
from pathlib import Path

import data_root

CATALOG = Path(__file__).resolve().parents[1] / "outputs/toporetarget-human-pilot-20261026/viewer/workflow-methods.json"
TESTING_DIR = CATALOG.parent / "workflow-methods" / "testing"
METHOD_KEYS = {"tracking": "tracking", "skeleton": "skeleton", "source_physics": "sourceMethod",
               "retarget": "retarget", "improve": "improve", "output": "output"}
FIXED_METHODS = {"input": "recorded", "objects": "pipeline_object_config", "scene": "pipeline_scene_config"}


CHANNELS = ("published", "testing")
MODES = ("compute", "derived", "auxiliary", "recorded", "configure", "export", "display")
FLAGS = ("legacy", "hidden", "static")
POINTER = re.compile(r"^manifest-[A-Za-z0-9_.-]+\.json$")
TEST_ID = re.compile(r"^[a-z][a-z0-9_]{2,63}$")
# Segment runner -> the node whose methods it executes (batches dispatch by this field).
RUNNERS = {"run_segment": "tracking", "hand03_segment": "skeleton"}


LAYER_FIELDS = ("layer", "layerOrder", "consumes", "produces")
LAYERS = ("perception", "support", "tracking")
# Display / contract roles (any node); dispatch ignores them. evidence: an evidence product other nodes consume
# (e.g. 02 objectEvidence); prior: still selectable and consumed (by 04) but superseded in part, see deprecation;
# baseline: kept as a comparison reference.
# Method panel role (2026-11-30, any node; the panel follows it, dispatch ignores it): "selectable" (default when no role:
# one of several algorithms for the same output, a comparison toggle), "prerequisite" (computed for every segment and
# read directly downstream: shown as a dependency chain with result status only, ordered by layerOrder, smaller first)
# or "legacy" (kept for comparison in one folded group that can still be toggled). evidence / prior / baseline (02) are
# selectable in the panel. An untagged 02 row with layer perception / support is a prerequisite (02's older field).
ROLES = ("selectable", "prerequisite", "legacy", "evidence", "prior", "baseline")


def kind(node, row):
    """'prerequisite' | 'legacy' | 'selectable' of a registry row for the method panel (= workflow-methods.js kind())."""
    role = row.get("role")
    if role in ("prerequisite", "legacy"):
        return role
    if role is None and node == "tracking" and row.get("layer") in ("perception", "support"):
        return "prerequisite"
    return "selectable"


# Optional per-method deprecation of a field during a compatibility period (method stays selectable / dispatched).
DEPRECATION_REQUIRED = ("field", "replacedBy", "until")
DEPRECATION_KEYS = DEPRECATION_REQUIRED + ("note",)


def validate(index, nodes_by_name):
    """Registry rules shared with viewer/workflow-methods.js validate(); raises ValueError naming every problem.

    index: the parsed workflow-methods.json; nodes_by_name: node -> parsed node spec (with or without 'node')."""
    problems = []
    if index.get("version") != 1 or not isinstance(index.get("ports"), dict) or not isinstance(index.get("nodes"), dict):
        raise ValueError("方法登记索引格式不匹配（需要 version 1、ports、nodes）")
    ports = index["ports"]
    owner, pointers = {}, {}
    # segmentDefaults: {node: {selection key: method id}} - the page's default for registered seg- segments.
    defaults = index.get("segmentDefaults", {})
    if not isinstance(defaults, dict):
        problems.append("segmentDefaults 必须是 节点→{选择项: 方法} 的对象")
        defaults = {}
    for node, choice in defaults.items():
        methods = ((nodes_by_name.get(node) or {}).get("methods") or {})
        if node not in index["nodes"] or not isinstance(choice, dict):
            problems.append(f"segmentDefaults: 未知节点 {node} 或格式不对")
            continue
        for key, method in choice.items():
            if key != "note" and method not in methods:
                problems.append(f"segmentDefaults: {node}.{key} 引用了节点里没有的方法 {method}")
    problems.extend(upstream_order_problems(list(index["nodes"]), nodes_by_name))
    for node, ref in index["nodes"].items():
        if isinstance(ref, str) and ref != f"workflow-methods/{node}.json":
            problems.append(f"{node}: 索引指向 {ref}，应为 workflow-methods/{node}.json")
        spec = nodes_by_name.get(node)
        if not isinstance(spec, dict):
            problems.append(f"{node}: 缺少节点文件")
            continue
        if spec.get("node", node) != node:
            problems.append(f"{node}: 文件里写的节点是 {spec.get('node')}")
        for key in ("inputs", "outputs"):
            # 'port.field' (e.g. touch.cells, handSamples.emf) names one field of a registered port.
            unknown = [p for p in spec.get(key) or [] if str(p).split('.', 1)[0] not in ports]
            if not isinstance(spec.get(key), list) or unknown:
                problems.append(f"{node}: {key} 含未登记端口 {unknown}")
        methods = spec.get("methods")
        if not isinstance(methods, dict):
            problems.append(f"{node}: methods 必须是对象")
            continue
        for method, row in methods.items():
            where = f"{node} / {method}"
            if not isinstance(row, dict):
                problems.append(f"{where}: 方法必须是对象")
                continue
            if method in owner:
                problems.append(f"{where}: 方法 id 与 {owner[method]} 重复")
            owner[method] = node
            if not isinstance(row.get("label"), str) or not row["label"].strip():
                problems.append(f"{where}: 缺少 label")
            if row.get("channel") not in CHANNELS:
                problems.append(f"{where}: channel 只能是 {CHANNELS}")
            if row.get("mode") not in MODES:
                problems.append(f"{where}: mode {row.get('mode')!r} 未知")
            for key, allowed in (("inputs", spec.get("inputs") or []), ("optionalInputs", spec.get("inputs") or []),
                                 ("outputs", spec.get("outputs") or [])):
                values = row.get(key, [])
                # a dotted field ('touch.cells') belongs to the node when its port ('touch') does
                bad = ([p for p in values if p not in allowed and str(p).split('.', 1)[0] not in allowed]
                       if isinstance(values, list) else values)
                if bad:
                    problems.append(f"{where}: {key} 不属于本节点 {bad}")
            for flag in FLAGS:
                if flag in row and not isinstance(row[flag], bool):
                    problems.append(f"{where}: {flag} 必须是 true/false")
            if "outputHz" in row and row["outputHz"] != 30 and not (row["outputHz"] is None and row.get("static")):
                problems.append(f"{where}: outputHz 只能是 30（01 交付网格），静态产物写 null 并标 static")
            for key in ("pointer", "segPointer"):
                name = row.get(key)
                if name is None:
                    continue
                if not isinstance(name, str) or not POINTER.match(name):
                    problems.append(f"{where}: {key} {name!r} 不是 manifest-*.json")
                elif pointers.setdefault(name, method) != method:
                    problems.append(f"{where}: {key} {name} 与 {pointers[name]} 重复")
            if row.get("outputHz") == 30 and not row.get("legacy") and not (row.get("segPointer") or row.get("pointer")):
                problems.append(f"{where}: 30 Hz 方法缺少结果指针（segPointer / pointer）")
            if row.get("hidden") and row.get("channel") == "published" and not row.get("legacy"):
                problems.append(f"{where}: 已发布的现行方法不能隐藏")
            if "segRunner" in row and RUNNERS.get(row["segRunner"]) != node:
                problems.append(f"{where}: segRunner {row['segRunner']!r} 不执行 {node} 节点"
                                f"（可选：{', '.join(k for k, v in RUNNERS.items() if v == node) or '无'}）")
            missing = [m for m in row.get("segDependsOn") or [] if m not in methods]
            if missing:
                problems.append(f"{where}: segDependsOn 引用了本节点没有的方法 {missing}")
            problems.extend(seg_requires_problems(where, node, row, nodes_by_name))
            if "resource" in row and row["resource"] not in ("gpu", "cpu"):
                problems.append(f"{where}: resource 只能是 gpu / cpu")
            if "timeoutS" in row and not (isinstance(row["timeoutS"], (int, float)) and row["timeoutS"] > 0):
                problems.append(f"{where}: timeoutS 必须是正数")
            if "role" in row and row["role"] not in ROLES:
                problems.append(f"{where}: role 只能是 {ROLES}")
            if "deprecation" in row:
                dep = row["deprecation"]
                if not isinstance(dep, dict):
                    problems.append(f"{where}: deprecation 必须是对象")
                else:
                    missing = [k for k in DEPRECATION_REQUIRED if not isinstance(dep.get(k), str) or not dep.get(k).strip()]
                    unknown = sorted(set(dep) - set(DEPRECATION_KEYS))
                    if missing or unknown or ("note" in dep and not isinstance(dep["note"], str)):
                        problems.append(f"{where}: deprecation 需要 {DEPRECATION_REQUIRED}（可选 note），"
                                        f"缺少 {missing}，未知 {unknown}")
            # 02 layer fields (display only; dispatch still follows segRunner / segDependsOn): tracking node only.
            # consumes / produces (provenance) are also declared by 03 methods (2026-11-30, e.g. human_mano_pose reads
            # the 03 tip_ik result); the 02 layer name stays 02-only. layerOrder (panel order of a role-"layer" row) is
            # allowed on any node (2026-11-30): the panel order of a prerequisite row.
            layered = [k for k in LAYER_FIELDS if k in row and k != "layerOrder"
                       and not (node == "skeleton" and k in ("consumes", "produces"))]
            if layered and node != "tracking":
                problems.append(f"{where}: {'、'.join(layered)} 只用于 02（tracking）节点")
            if "layer" in row and row["layer"] not in LAYERS:
                problems.append(f"{where}: layer 只能是 {LAYERS}")
            if "layerOrder" in row and not (isinstance(row["layerOrder"], int) and not isinstance(row["layerOrder"], bool)
                                            and row["layerOrder"] >= 1):
                problems.append(f"{where}: layerOrder 必须是正整数（从 1 开始，越小越靠上）")
            for key in ("consumes", "produces"):
                if key in row and not (isinstance(row[key], list) and all(isinstance(x, str) and x for x in row[key])):
                    problems.append(f"{where}: {key} 必须是非空字符串列表")
            stages = row.get("gpuStages")
            if stages is not None and not (isinstance(stages, dict) and stages and
                                           all(isinstance(v, (int, float)) and v > 0 for v in stages.values())):
                problems.append(f"{where}: gpuStages 必须是 阶段→显存GB 的正数表")
            # Peak resident RAM of one row of this method (GB); the batch pool admits rows within its RAM budget.
            if "ramGb" in row and not (isinstance(row["ramGb"], (int, float)) and not isinstance(row["ramGb"], bool)
                                       and row["ramGb"] > 0):
                problems.append(f"{where}: ramGb 必须是正数（一行任务的峰值内存 GB）")
            # Batch pool: at most maxConcurrent groups running this method at once (all batches), and the seconds
            # after admission during which its RAM lease counts as not yet committed (rampS, default 30).
            # Peak committed (private) memory of one row, GB (Windows commit; ~2x the resident RAM for 02 base,
            # measured 2026-11-30). Optional: undeclared = ramGb.
            if "commitGb" in row and not (isinstance(row["commitGb"], (int, float)) and not isinstance(row["commitGb"], bool)
                                          and row["commitGb"] > 0):
                problems.append(f"{where}: commitGb 必须是正数（一行任务的峰值提交内存 GB）")
            if "maxConcurrent" in row and not (type(row["maxConcurrent"]) is int and row["maxConcurrent"] >= 1):
                problems.append(f"{where}: maxConcurrent 必须是 ≥1 的整数（同时运行的批次组上限）")
            if "rampS" in row and not (isinstance(row["rampS"], (int, float)) and not isinstance(row["rampS"], bool)
                                       and 0 < row["rampS"] <= 3600):
                problems.append(f"{where}: rampS 必须是 0–3600 的正数（内存租约的加载预扣秒数）")
    problems += alias_problems(nodes_by_name, owner, pointers)
    if problems:
        raise ValueError("方法登记校验未通过：\n" + "\n".join(problems))


ALIAS_KEYS = ("id", "pointer", "until", "note")


# 01 -> 03 -> 02 -> 04 (owner rule, 2026-11-30): 03 (skeleton) is upstream of 02 (tracking) and 04 (source_physics).
UPSTREAM_ORDER = ("input", "skeleton", "tracking", "source_physics")
NODE_NUMBER = {"input": "01", "tracking": "02", "skeleton": "03", "source_physics": "04"}


def upstream_order_problems(order, nodes_by_name):
    """The index lists 01, 03, 02, 04 in that order, and no 03 method reads a 02 / 04 result: neither a consumes entry
    '02:...' / '04:...' (or one naming a tracking / source_physics method) nor a segRequires on those nodes."""
    problems = []
    present = [n for n in UPSTREAM_ORDER if n in order]
    if [n for n in order if n in UPSTREAM_ORDER] != present:
        problems.append("节点顺序必须是 01 → 03 → 02 → 04（input、skeleton、tracking、source_physics），现在是 "
                        + " → ".join(NODE_NUMBER.get(n, n) for n in order if n in UPSTREAM_ORDER))
    later = {"tracking", "source_physics"}
    later_methods = {m for n in later for m in (((nodes_by_name.get(n) or {}).get("methods")) or {})}
    for method, row in (((nodes_by_name.get("skeleton") or {}).get("methods")) or {}).items():
        if not isinstance(row, dict):
            continue
        bad = [c for c in row.get("consumes") or [] if isinstance(c, str) and (
            c.split(":", 1)[0] in ("02", "04") or c.split(":", 1)[-1].split("/", 1)[0] in later_methods)]
        bad += [f"segRequires {r.get('node')}/{r.get('method')}" for r in row.get("segRequires") or []
                if isinstance(r, dict) and r.get("node") in later]
        if bad:
            problems.append(f"skeleton / {method}: 03 是上游，不能读 02 / 04 的结果：{bad}")
    return problems


def seg_requires_problems(where, node, row, nodes_by_name):
    """segRequires (2026-11-30): results of another node a segment method needs before it can run, as
    [{node, method, port}]. The planner refuses (needs_input) while the required result is missing; it never queues
    the other node's step itself. The required method must run on registered segments (segRunner) and publish the
    port (outputs), with a segment pointer."""
    if "segRequires" not in row:
        return []
    reqs = row["segRequires"]
    if not isinstance(reqs, list) or not reqs:
        return [f"{where}: segRequires 必须是非空列表 [{{node, method, port}}]"]
    problems = []
    for req in reqs:
        if not isinstance(req, dict) or set(req) != {"node", "method", "port"} or not all(
                isinstance(req[k], str) and req[k] for k in ("node", "method", "port")):
            problems.append(f"{where}: segRequires 每项只能是 {{node, method, port}}：{req!r}")
            continue
        if req["node"] == node or req["node"] not in nodes_by_name:
            problems.append(f"{where}: segRequires 的节点 {req['node']!r} 必须是另一个已登记节点")
            continue
        other = ((nodes_by_name[req["node"]] or {}).get("methods") or {}).get(req["method"])
        if not isinstance(other, dict):
            problems.append(f"{where}: segRequires 引用了 {req['node']} 节点没有的方法 {req['method']!r}")
            continue
        if req["port"] not in (other.get("outputs") or []):
            problems.append(f"{where}: {req['node']} / {req['method']} 不输出端口 {req['port']!r}")
        if not other.get("segRunner") or not (other.get("segPointer") or other.get("pointer")):
            problems.append(f"{where}: {req['node']} / {req['method']} 不在登记片段上运行或没有结果指针")
    return problems


def alias_problems(nodes_by_name, owner, pointers):
    """aliases: [{id, pointer, until, note?}] on a target method row. A retired method id resolves to the target;
    its old pointer stays readable but no live method may write it. The id must not be any method id (so the old
    row must be removed in the same set) nor another alias; the pointer must not be any live method's pointer."""
    problems, seen = [], {}
    for node, spec in nodes_by_name.items():
        for method, row in ((spec or {}).get("methods") or {}).items():
            if not isinstance(row, dict) or "aliases" not in row:
                continue
            where = f"{node} / {method}"
            aliases = row["aliases"]
            if not isinstance(aliases, list) or not aliases:
                problems.append(f"{where}: aliases 必须是非空列表")
                continue
            for alias in aliases:
                if not isinstance(alias, dict):
                    problems.append(f"{where}: aliases 的每项必须是对象")
                    continue
                unknown = sorted(set(alias) - set(ALIAS_KEYS))
                missing = [k for k in ("id", "pointer", "until") if not isinstance(alias.get(k), str) or not alias.get(k).strip()]
                if unknown or missing or ("note" in alias and not isinstance(alias["note"], str)):
                    problems.append(f"{where}: alias 需要 id / pointer / until（可选 note），缺少 {missing}，未知 {unknown}")
                    continue
                aid, pointer = alias["id"], alias["pointer"]
                if aid in owner:
                    problems.append(f"{where}: alias {aid} 与 {owner[aid]} 的现有方法 id 冲突（旧方法需在同一组改动中移除）")
                if aid in seen:
                    problems.append(f"{where}: alias {aid} 已是 {seen[aid]} 的别名")
                seen[aid] = where
                if not POINTER.match(pointer):
                    problems.append(f"{where}: alias {aid} 的 pointer {pointer!r} 不是 manifest-*.json")
                elif pointer in pointers:
                    problems.append(f"{where}: alias {aid} 的 pointer {pointer} 仍是 {pointers[pointer]} 的现行指针（别名指针只读）")
    return problems


def canonical(node, method):
    """The method id a (possibly retired) id resolves to in a node: an alias resolves to its target method."""
    if not isinstance(method, str):
        return method
    rows = (nodes().get(node) or {}).get("methods") or {}
    if method in rows:
        return method
    for target, row in rows.items():
        if any(isinstance(a, dict) and a.get("id") == method for a in row.get("aliases") or ()):
            return target
    return method


def canonical_selection(selection):
    """A copy of a node selection with alias ids of the 02 / 03 picks resolved to their target methods."""
    if not isinstance(selection, dict):
        return selection
    out = dict(selection)
    for node in ("tracking", "skeleton"):
        if isinstance(out.get(node), str):
            out[node] = canonical(node, out[node])
    return out


def retired_pointers():
    """{pointer file: (node, alias id, target method)} of alias pointers: readable history, never written."""
    out = {}
    for node, spec in nodes().items():
        for target, row in (spec.get("methods") or {}).items():
            for alias in row.get("aliases") or ():
                if isinstance(alias, dict) and alias.get("pointer"):
                    out[alias["pointer"]] = (node, alias.get("id"), target)
    return out


def assert_writable_pointer(name):
    """Refuse writing a retired (alias) pointer; writers call this before publishing a pointer file."""
    got = retired_pointers().get(Path(str(name)).name)
    if got:
        raise ValueError(f"{Path(str(name)).name} 是 {got[0]} / {got[1]} 的别名指针（已并入 {got[2]}），只读，不能写入")


def check_testing_file(index, merged, node, method, row):
    """One discovered testing method, normalised; raises ValueError when it fails the format check."""
    if not isinstance(row, dict):
        raise ValueError("文件必须是 JSON 对象")
    if node not in merged:
        raise ValueError(f"没有节点 {node}")
    row = dict(row)
    if row.pop("node", node) != node or row.pop("id", method) != method:
        raise ValueError("文件里的 node / id 与所在目录、文件名不一致")
    taken = next((name for name, spec in merged.items() if method in spec["methods"]), None)
    if taken:
        raise ValueError(f"方法 id 与 {taken} 节点已有的方法同名")
    if not TEST_ID.match(method):
        raise ValueError("方法 id（文件名）只能用小写字母、数字和下划线，3–64 位，字母开头")
    if row.get("channel", "testing") != "testing":
        raise ValueError("测试目录里的方法 channel 只能是 testing")
    # The page groups methods by id prefix (review-model methodGroup): 03 human_*, retarget robot_*, 02 neither.
    prefix = {"skeleton": "human_", "retarget": "robot_"}.get(node)
    if prefix and not method.startswith(prefix) or node == "tracking" and method.startswith(("human_", "robot_", "physics_")):
        raise ValueError(f"{node} 节点的方法 id 前缀不对（03 用 human_，重定向用 robot_，02 不能用这两个前缀）")
    row.update(channel="testing", discovered=True, file=f"workflow-methods/testing/{node}/{method}.json")
    trial = {name: dict(spec, methods=dict(spec["methods"])) for name, spec in merged.items()}
    trial[node]["methods"][method] = row
    validate(index, trial)
    return row


LAST_GOOD = data_root.data_dir(CATALOG.parent) / "workflow-methods" / ".last-good"
_PERSIST_LAST_GOOD = False


def enable_persistence():
    global _PERSIST_LAST_GOOD
    _PERSIST_LAST_GOOD = True
    _load.cache_clear()


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _keep_last_good(name, value):
    """Store the version that passed the check (atomic), so a later bad edit falls back to it."""
    if not _PERSIST_LAST_GOOD:
        return
    LAST_GOOD.mkdir(parents=True, exist_ok=True)
    path = LAST_GOOD / f"{name}.json"
    text = json.dumps(value, ensure_ascii=False, indent=1)
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


@lru_cache(maxsize=1)
def _load(modified):
    """Check first, then take effect. Each node file is checked against the others; a file that fails keeps its
    node at the last version that passed (workflow-methods/.last-good/<node>.json) and is reported in
    rejectedNodes. Without any passing version of that node the load fails. Testing methods discovered under
    workflow-methods/testing are checked one file at a time and only that file is left out."""
    rejected_nodes = []
    try:
        index = _read_json(CATALOG)
        if index.get("version") != 1 or not isinstance(index.get("ports"), dict) or not isinstance(index.get("nodes"), dict):
            raise ValueError("方法登记索引格式不匹配（需要 version 1、ports、nodes）")
    except (OSError, ValueError) as error:
        if not (LAST_GOOD / "_index.json").is_file():
            raise
        index = _read_json(LAST_GOOD / "_index.json")
        rejected_nodes.append(dict(node="_index", file="workflow-methods.json", problem=str(error),
                                   using="last_good"))
    candidates, problems = {}, {}
    for node, ref in index["nodes"].items():
        try:
            spec = _read_json(CATALOG.parent / ref) if isinstance(ref, str) else dict(ref)
            if not isinstance(spec, dict):
                raise ValueError("节点文件必须是 JSON 对象")
            candidates[node] = spec
        except (OSError, ValueError) as error:
            problems[node] = f"读不出节点文件：{error}"
    last = {node: _read_json(LAST_GOOD / f"{node}.json") for node in index["nodes"]
            if (LAST_GOOD / f"{node}.json").is_file()}
    # Start from the last passing version of every node (else the candidate), then admit each candidate alone.
    base = {node: last.get(node, candidates.get(node)) for node in index["nodes"]}
    whole = None
    if not problems:
        # The current files as a whole come first: a coordinated change across nodes (a port renamed in the index
        # and in two node files together) passes here even though no single file passes against the others' old copies.
        try:
            validate(index, candidates)
            whole = True
        except ValueError:
            whole = False
    for node in index["nodes"]:
        if node in problems:
            continue
        if whole:
            base[node] = candidates[node]
            continue
        trial = dict(base, **{node: candidates[node]})
        try:
            validate(index, {n: s for n, s in trial.items() if s is not None})
        except ValueError as error:
            problems[node] = str(error)
            continue
        base[node] = candidates[node]
    for node, problem in problems.items():
        if node not in last:
            raise ValueError(f"方法登记：{node} 未通过校验且没有可退回的上一版：{problem}")
        base[node] = last[node]
        rejected_nodes.append(dict(node=node, file=f"workflow-methods/{node}.json", problem=problem,
                                   using="last_good"))
    validate(index, base)            # the combination that takes effect
    out = {}
    for node, spec in base.items():
        if node not in problems:
            _keep_last_good(node, spec)
        spec = dict(spec)
        spec.pop("node", None)
        out[node] = spec
    if not any(r["node"] == "_index" for r in rejected_nodes):
        _keep_last_good("_index", index)
    merged = {node: dict(spec, methods=dict(spec["methods"])) for node, spec in out.items()}
    discovered, rejected = [], []
    for path in sorted(TESTING_DIR.glob("*/*.json")) if TESTING_DIR.is_dir() else []:
        node, method = path.parent.name, path.stem
        try:
            row = check_testing_file(index, merged, node, method, json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError) as error:
            rejected.append(dict(file=f"workflow-methods/testing/{node}/{path.name}", node=node, method=method,
                                 problem=str(error)))
            continue
        merged[node]["methods"][method] = row
        discovered.append(dict(node=node, method=method, file=row["file"]))
    return dict(index=index, nodes=merged, discovered=discovered, rejected=rejected, rejectedNodes=rejected_nodes)


def _modified():
    files = [CATALOG, *sorted((CATALOG.parent / "workflow-methods").glob("*.json")),
             *(sorted(TESTING_DIR.glob("*/*.json")) if TESTING_DIR.is_dir() else [])]
    return tuple((path.as_posix(), path.stat().st_mtime_ns) for path in files)


def nodes():
    """node -> spec with registered methods and the discovered testing methods (discovered: true)."""
    return _load(_modified())["nodes"]


def testing_report():
    """Discovered testing methods, testing files left out by the format check, and registered node files that
    failed the check (their node is running on its last passing version)."""
    loaded = _load(_modified())
    return dict(discovered=loaded["discovered"], rejected=loaded["rejected"], rejectedNodes=loaded["rejectedNodes"])


def catalog():
    """The merged registry in the index shape the page reads (version, ports, nodes with methods)."""
    loaded = _load(_modified())
    return dict(version=loaded["index"]["version"], ports=loaded["index"]["ports"], nodes=loaded["nodes"],
                segmentDefaults=loaded["index"].get("segmentDefaults") or {},
                testing=dict(discovered=loaded["discovered"], rejected=loaded["rejected"]),
                rejectedNodes=loaded["rejectedNodes"])


def segment_runner(node, method):
    """The registry's segment runner for a 02/03 method, or None when it declares none."""
    row = nodes().get(node, {}).get("methods", {}).get(canonical(node, method)) or {}
    return row.get("segRunner")


LEGACY_ON_SEGMENT = '旧方法，仅旧片段可用'
SEGMENT_NODES = {'tracking': ('tracking',), 'skeleton': ('skeleton',)}


def segment_pointer(node, method):
    """Pointer file of a method's result on a registered segment (segPointer, else pointer)."""
    row = nodes()[node]["methods"].get(canonical(node, method)) or {}
    return row.get("segPointer") or row.get("pointer")


def segment_requirements_missing(methods, seg_dir, node="tracking"):
    """segRequires of the given methods (this node) whose result is not complete in seg_dir:
    [(method, {node, method, port}, pointer)]. A missing / unreadable / incomplete pointer counts as missing."""
    import json
    seg_dir = Path(seg_dir)
    rows = nodes()[node]["methods"]
    out = []
    for method in methods:
        for req in (rows.get(method) or {}).get("segRequires") or []:
            pointer = segment_pointer(req["node"], req["method"])
            try:
                ok = bool(pointer) and json.loads((seg_dir / pointer).read_text(encoding="utf-8")).get("status") == "complete"
            except (OSError, ValueError, AttributeError):
                ok = False
            if not ok:
                out.append((method, req, pointer))
    return out


def segment_method_block(stage, selection):
    """Why the selected 02/03 methods cannot run on a registered segment, or None.

    Legacy methods are for old clips only; every other compute/derived/auxiliary method must declare
    outputHz 30 on the 01 delivery grid (or be a static product).
    """
    checked = SEGMENT_NODES.get(stage, ('tracking', 'skeleton') if stage not in ('input',) else ())
    for node in checked:
        method = canonical(node, selection.get(node))
        row = nodes()[node]["methods"].get(method) if isinstance(method, str) else None
        if row is None:
            continue
        if row.get("legacy"):
            return f"{LEGACY_ON_SEGMENT}：{row.get('label', method)}"
        if row.get("outputHz") != 30 and not row.get("static"):
            return f"{row.get('label', method)} 未声明 01 交付网格上的 30 Hz 输出，不能在登记片段上运行"
    return None


def method_contract(stage, selection):
    if not isinstance(stage, str):
        return None
    method_id = selection.get(METHOD_KEYS.get(stage)) or FIXED_METHODS.get(stage)
    if not isinstance(method_id, str):
        return None
    method_id = canonical(stage, method_id)
    row = nodes().get(stage, {}).get("methods", {}).get(method_id)
    if row is None:
        return None
    if row.get("mode", "display") == "display":
        raise ValueError(f"{row['label']} 仅登记展示，尚无计算入口。")
    if stage == "output" and method_id == "robot_episode":
        port = "variantMotion" if selection.get("augmentationEnabled") else "targetMotion"
        return dict(method=method_id, inputs=[port], optionalInputs=[], possibleOutputs=row.get("outputs", []))
    return dict(method=method_id, inputs=row.get("inputs", []),
                optionalInputs=row.get("optionalInputs", []), possibleOutputs=row.get("outputs", []))


# 02 recording-side products that a downstream node may read in place of the raw 01
# recording. The selection names the 02 auxiliary method per port; "recorded" (or no
# key) keeps the 01 value. Only nodes listed here consume these choices.
UPSTREAM_PORT_KEYS = {"model": "upstreamModel", "support": "upstreamSupport", "camera": "upstreamCamera"}
UPSTREAM_PORT_CONSUMERS = {"source_physics"}


RETIRED_UPSTREAM = {"scene_support_s3_measured": "旧 clip 支撑面已随 S3 退役，请用 01 recorded support"}


def upstream_port_choice(port, selection, segment=None):
    """Return the 02 auxiliary method selected for a port, or None for the 01 recording.

    Default (no explicit selection): support on a registered seg- segment = the 02 layer-2 support
    (scene_support_02_base, what segment_support_choice reads); on an old canonical clip, or when the caller does not
    know the kind (segment=None), the 01 recording. S3 (scene_support_s3_measured) retired 2026-11-30."""
    default = "scene_support_02_base" if port == "support" and segment else "recorded"
    method = selection.get(UPSTREAM_PORT_KEYS[port], default)
    if method == "recorded":
        return None
    row = nodes()["tracking"]["methods"].get(method) if isinstance(method, str) else None
    if not row and method in RETIRED_UPSTREAM:
        raise ValueError(RETIRED_UPSTREAM[method])
    if not row or row.get("mode") != "auxiliary" or port not in row.get("outputs", []) or not upstream_pointer(row, segment):
        raise ValueError(f"所选 02 产物 {method!r} 不能提供 {port}。")
    return method


def upstream_pointer(row, segment=None):
    """Pointer file of a 02 auxiliary product: its pointer, or on a seg- segment its segPointer (layer-2 support)."""
    return row.get("pointer") or (row.get("segPointer") if segment else None)


# The one support rule for a registered segment, shared by 04 (scripts/source04_seg_source.py) and the page
# (workflow_segment_view), in this order:
#   1. the selected 02 tracking result's own measured support when complete (S4 touch v3 carries the layer-2
#      support, supportSource scene_support_02_base);
#   2. the 02 layer-2 support pointer (scene_support_02_base) when the segment has it.
# Nothing else: the S3 measured support (scene_support_s3_measured) retired 2026-11-30 (user-approved).
SEGMENT_SUPPORT_POINTERS = (("scene_support_02_base", "manifest-08-support-base-30hz.json"),)
SEGMENT_SUPPORT_POINTER = SEGMENT_SUPPORT_POINTERS[0][1]
SEGMENT_SUPPORT_MISSING = ("片段没有可用的支撑面：02 追踪结果没有自带完整的支撑面，"
                           "也没有 02 第二层支撑面（scene_support_02_base，manifest-08-support-base-30hz.json）")


def segment_support_choice(tracking_row, seg_dir=None):
    """-> ('tracking_result', None) when the 02 tracking result carries a complete support; else
    ('support_pointer', layer-2 pointer name) when seg_dir has it (or no seg_dir is given); else
    ('missing', SEGMENT_SUPPORT_MISSING)."""
    if ((tracking_row or {}).get("support") or {}).get("status") == "complete":
        return "tracking_result", None
    for _, pointer in SEGMENT_SUPPORT_POINTERS:
        if seg_dir is None or (Path(seg_dir) / pointer).is_file():
            return "support_pointer", pointer
    return "missing", SEGMENT_SUPPORT_MISSING


def segment_support_method(pointer):
    """The 02 method id of a segment support pointer name (None when unknown)."""
    return next((method for method, name in SEGMENT_SUPPORT_POINTERS if name == pointer), None)


def resolve_upstream_ports(clip_dir, selection):
    """Executor side: verify the selected 02 auxiliary products and pin their pointer hashes.

    Returns {port: {method, pointer, pointerSha256, manifest}} for every port whose
    selection names a 02 auxiliary method; ports left on the 01 recording are omitted.
    """
    import hashlib
    clip_dir = Path(clip_dir)
    resolved = {}
    for port in UPSTREAM_PORT_KEYS:
        method = upstream_port_choice(port, selection, segment=clip_dir.name.startswith("seg-"))
        if method is None:
            continue
        path = clip_dir / upstream_pointer(nodes()["tracking"]["methods"][method], clip_dir.name.startswith("seg-"))
        if not path.is_file():
            raise ValueError(f"{clip_dir.name} 尚未计算 02 产物 {method}，请先在 02 计算。")
        encoded = path.read_bytes()
        manifest = json.loads(encoded)
        if manifest.get("status") != "complete" or manifest.get("clip", clip_dir.name) != clip_dir.name:
            raise ValueError(f"{clip_dir.name} 的 02 产物 {method} 未完成或片段不符。")
        revision = selection.get("targetRevision")
        if revision and manifest.get("targetRevision", "default") != revision:
            raise ValueError(f"{clip_dir.name} 的 02 产物 {method} 与目标版本不一致，请重算。")
        resolved[port] = dict(method=method, pointer=path.name,
                              pointerSha256=hashlib.sha256(encoded).hexdigest(), manifest=manifest)
    return resolved


def bind_selected_ports(stage, selection, contract, segment=None):
    """Declare producer identities. The executor verifies actual files and sampling clocks."""
    producers = {"source_physics": ("tracking", "skeleton"),
                 "retarget": ("source_physics", "skeleton", "tracking"),
                 "improve": ("retarget", "objects", "scene"),
                 "output": ("improve", "retarget", "source_physics")}.get(stage, ())
    wanted = set(contract["inputs"] + contract["optionalInputs"])
    bindings = {}
    for node in producers:
        method = selection.get(METHOD_KEYS.get(node)) or FIXED_METHODS.get(node)
        row = nodes()[node]["methods"].get(method, {}) if isinstance(method, str) else {}
        for port in row.get("outputs", []):
            if port in wanted:
                bindings[port] = {"node": node, "method": method}
    if stage in UPSTREAM_PORT_CONSUMERS:
        for port in UPSTREAM_PORT_KEYS:
            method = upstream_port_choice(port, selection, segment=segment)
            if method is not None and port in wanted:
                bindings[port] = {"node": "tracking", "method": method,
                                  "pointer": upstream_pointer(nodes()["tracking"]["methods"][method], segment)}
    if stage != "input":
        recorded = nodes()["input"]["methods"]["recorded"].get("outputs", [])
        for port in recorded:
            if port in wanted and port not in bindings:
                bindings[port] = {"node": "input", "method": "recorded"}
    return bindings
