"""Loopback-only, serial, fail-stop compute queue for the local review page."""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import argparse
from collections import deque
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
from urllib.parse import parse_qs, unquote, urlsplit
import uuid

from target_controls import TargetControls, RECOMPUTABLE, LEGACY_RECOMPUTABLE, GENERIC_COMPARISONS, EMF_COMPUTATIONS
from batch_jobs import BatchManager, SOURCE30_PARALLELISM, V7_BATCH_PARALLELISM

HERE = Path(__file__).resolve().parent
VIEWER = HERE.parent
WORKSPACE = VIEWER.parents[2]
sys.path.insert(0,str(WORKSPACE/'scripts'))
from source_input_components import active_input
from workflow_segments import Segments
PYTHON = Path(sys.executable)
# 02 recording-side auxiliary methods (mesh, support, camera smoothing) come from the method
# registry; all of them run through compute/upstream_perception_job.py.
from workflow_method_registry import nodes as _registry_nodes
UPSTREAM_POINTERS = {}  # 07 / 08 compute engines are placeholders in this release.
TOKEN_HEADER = "Authorization"
# Long stereo clips can contain thousands of individually verified source
# files. Keep a finite read limit while allowing complete provenance records.
MAX_MANIFEST_BYTES = 16 * 1024 * 1024
STATUSES = {"queued", "running", "complete", "needs_input", "failed"}
SEGMENT_CLIP = re.compile(r"seg-[0-9a-f]{32}")
# 1.5 sends an explicit list of frozen segment IDs. 06 accepts up to 500 model IDs of 120 characters.
MODEL_LIST_BODY_BYTES = 128 * 1024
MODEL_CHOICE_PATH = re.compile(r"/api/segments/seg-[0-9a-f]{32}/object-model(?:/reconstruct)?")
TRACKS = {"object_historical", "object_v3", "object_v4_static", "object_v4_blind_tag",
          "object_v4_contact_tag", "object_v4_contact_proxy", "object_v5_contact_only",
          "object_v5_posterior"}


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def load_service_config(path):
    try:
        return load_json(path)
    except FileNotFoundError as exc:
        raise ValueError("复制 capture/configs/service-config.json.example 到工作台 local-service/service-config.json") from exc


def _config_path(value, *, data=False):
    path = Path(value)
    if path.is_absolute():
        return _data_root.resolve(path).resolve()
    return ((_data_root.data_workspace() if data else _data_root.code_root()) / path).resolve()


def load_progress(path):
    with Path(path).open("rb") as stream:
        data = stream.read(65537)
    # The file handle has closed before decoding or publishing the response.
    if len(data) > 65536:
        raise ValueError("Progress file is too large")
    return json.loads(data.decode("utf-8-sig"))


RETIRED_TRACKING = "02 方法 {} 已退役（02 已从登记表移除）；请在流程节点里选择现行 02 方法，经批量计算（/api/batches）提交。"
RETIRED_MESSAGE = "方法已退役，请用 /api/batches 和现行方法"


from isaac_runtime_contract import RetiredRuntime   # noqa: E402  (scripts/ is on sys.path above)


class RetiredMethod(ValueError):
    """A request for a retired method (v6 / v7 / v7-new / S1 / S2 / S12, 2026-11-29): HTTP 410 on every route."""


def retired_tracking(method):
    """True for an old 02 tracking id (or its job alias) that the registry no longer lists (e.g. v6 / v7 / S1 / S2 /
    S12 / S4 track, retired 2026-11-29); the old-clip /api/jobs and /api/source30 paths refuse them cleanly."""
    old = {'object_contact_v6': 'object_contact_v6_fused'}.get(method, method)
    if not isinstance(old, str) or not old.startswith('object_contact_'):
        return False
    try:
        from workflow_method_registry import nodes
        rows = nodes()['tracking']['methods']
    except (OSError, ValueError, KeyError, ImportError):
        return False
    return old not in rows and not any(any(a.get('id') == old for a in r.get('aliases') or ()) for r in rows.values())


RECORDING_ID = re.compile(r"\d{8}-\d{6}-[0-9a-f]{6}")


def object_model_api(kind, recording=None, body=None):
    """02 recording-level object model (owner 02: compute/s02_object_model.py): library, current selection, apply.
    apply computes nothing; it returns the segments whose 02 results become stale."""
    compute = str(VIEWER / "compute")
    if compute not in sys.path:
        sys.path.insert(0, compute)
    try:
        import s02_object_model as om
    except ImportError as error:
        raise ValueError("02 物体模型接口尚不可用：" + str(error))
    if kind == "library":
        return dict(models=om.list_library())
    if not isinstance(recording, str) or not RECORDING_ID.fullmatch(recording):
        raise ValueError("录制编号无效")
    if kind == "get":
        return om.get(recording)
    # body {modelId, source?, segment?} or {segment, clear: true}: recording default or one segment's override.
    # source '02_manual' (default) or '07_mesh'; 02 owns the validation and the rules (s02_object_model.apply_request).
    return om.apply_request(recording, body)


def _gpu_summary():
    """The GPU part of /api/queue (02's gpu_budget.status(): leases, waiting requests, physical reading).
    status() reads nvidia-smi and the Windows per-process GPU counters (~3-4 s), so /api/queue serves the copy a
    background thread refreshes every GPU_REFRESH_S (2026-12-01: the page timed out on a 4.9 s /api/queue)."""
    gpu = None
    try:
        import sys as _sys
        compute = str(VIEWER / 'compute')
        if compute not in _sys.path:
            _sys.path.insert(0, compute)
        # Read only (02's gpu_budget.status(): leases, waiting requests, physical state; writes nothing).
        from gpu_budget import status as gpu_status, physical_enabled
        g = gpu_status()
        phys = g.get('physical') or {}
        check = ('off' if not physical_enabled() else
                 'failed' if phys.get('error') or g.get('externalGb') is None else 'ok')
        gpu = dict(budgetGb=g.get('budgetGb'), reserveGb=g.get('reserveGb'), physicalCheck=check,
                   physicalUsedGb=phys.get('usedGb'), physicalTotalGb=phys.get('totalGb'),
                   externalGb=g.get('externalGb'), physicalStale=bool(phys.get('stale')),
                   leases=[dict(owner=l.get('owner'), stage=l.get('stage'), gb=l.get('gb'),
                                exclusive=l.get('exclusive'), since=l.get('since')) for l in g.get('leases') or []],
                   waiting=[dict(owner=w.get('owner'), stage=w.get('stage'), gb=w.get('gb'), exclusive=w.get('exclusive'),
                                 since=w.get('since'), reason=w.get('reason'), externalGb=w.get('externalGb'))
                            for w in g.get('waiting') or []])
    except (OSError, ValueError, ImportError, KeyError, TypeError):
        gpu = None
    return gpu


GPU_REFRESH_S = 5.0
GPU_MAX_AGE_S = 30.0
_gpu_cache = dict(at=0.0, value=None, thread=None)
_gpu_lock = threading.Lock()


def _gpu_refresher():
    while True:
        try:
            value = _gpu_summary()
        except Exception:                                  # noqa: BLE001 - keep refreshing
            value = None
        with _gpu_lock:
            _gpu_cache.update(at=time.time(), value=value)
        time.sleep(GPU_REFRESH_S)


def gpu_summary_cached():
    """The last background GPU summary (at most GPU_MAX_AGE_S old) plus its age; computed inline only before the
    first refresh or when the refresher stalled."""
    with _gpu_lock:
        if _gpu_cache['thread'] is None:
            _gpu_cache['thread'] = threading.Thread(target=_gpu_refresher, name='gpu-summary', daemon=True)
            _gpu_cache['thread'].start()
        at, value = _gpu_cache['at'], _gpu_cache['value']
    if time.time() - at > GPU_MAX_AGE_S:
        value = _gpu_summary()
        with _gpu_lock:
            _gpu_cache.update(at=time.time(), value=value)
        at = time.time()
    return (dict(value, ageS=round(time.time() - at, 1)) if isinstance(value, dict) else value)


def queue_wait_entry(w, segment_name):
    """One waitingFor entry of a pool group for /api/queue: an earlier batch on the same segments (dependency:
    batch, state, clips) or a method concurrency limit (method_limit: method, maxConcurrent)."""
    if 'method' in w:
        return dict(method=w.get('method'), maxConcurrent=w.get('maxConcurrent'))
    return dict(batch=w.get('batch'), state=w.get('state'),
                segments=[segment_name.get(c, c) for c in w.get('clips') or []])


def validate_method_ids(methods, *, allow_generic_group=False):
    """Reject unsupported methods instead of presenting an empty selection as success."""
    if not isinstance(methods, list) or len(methods) > 100 or any(not isinstance(mid, str) for mid in methods):
        raise ValueError("Selected methods are invalid")
    retired = [mid for mid in methods if retired_tracking(mid)]
    if retired:
        raise RetiredMethod(RETIRED_TRACKING.format('、'.join(retired)))
    unsupported = list(dict.fromkeys(mid for mid in methods if mid not in RECOMPUTABLE))
    if unsupported:
        raise ValueError("Unsupported calculation methods: " + ", ".join(unsupported))
    if set(methods) & LEGACY_RECOMPUTABLE and set(methods) & GENERIC_COMPARISONS:
        raise ValueError("Existing methods and independent comparison methods must be requested separately")
    if len(set(methods) & GENERIC_COMPARISONS) > 1 and not allow_generic_group:
        raise ValueError("Independent comparison methods must be requested one at a time")
    if set(methods) & EMF_COMPUTATIONS and (len(set(methods)) != 1):
        raise ValueError("Derived hand methods must be requested one at a time")
    return list(dict.fromkeys(methods))


def resolve_component_bindings(receipt, method):
    """Resolve a shared binding group without dropping any hash checks."""
    direct=receipt.get('componentSourceBindings',{}).get(method)
    if direct:return direct if isinstance(direct,list) else []
    reference=receipt.get('componentBindingGroupRefs',{}).get(method)
    group=receipt.get('componentBindingGroups',{}).get(reference) if isinstance(reference,str) else None
    return group if isinstance(group,list) else []


class JobService:
    def __init__(self, config_path, token):
        self.config_path = Path(config_path)
        self.token = token
        config = self.config()
        self.viewer = _config_path(config["viewer_root"])
        self.state_root = _config_path(config["state_root"], data=True)
        self.output_root = _config_path(config["output_root"], data=True)
        self.worker = _config_path(config["worker"])
        self.generic_worker = self.viewer / "compute/generic_comparison_worker.py"
        self.generic_batch_worker = self.viewer / "compute/generic_batch_comparison_worker.py"
        self.profile_worker = self.viewer / "compute/profile_cup_tracking_worker.py"
        self.single_arm_worker = self.viewer / "compute/single_arm_merge_worker_v3.py"
        self.forward_track_worker = self.viewer / "compute/forward_track_retarget_worker.py"
        self.emf_workers = {"human_emf": self.viewer / "compute/emf_reconstruct_worker.py",
                            "robot_topo_emf": self.viewer / "compute/emf_topo_worker.py"}
        self.allowed = frozenset(config["allowed_clips"])
        self.segments = Segments(self.viewer, WORKSPACE) if (self.viewer / 'clip-catalog.json').is_file() else None
        if any(not re.fullmatch(r"[a-z_]+-\d+", x) for x in self.allowed):
            raise ValueError("Expected declared imported clip IDs")
        self.targets = TargetControls(self.viewer, self.allowed)
        self.state_root.mkdir(parents=True, exist_ok=True)
        self.jobs, self.latest, self.pending = {}, {}, deque()
        self.binding_hashes = {}
        self.bundle_identities = {}
        self.lock = threading.RLock()
        self.wake = threading.Condition(self.lock)
        self.active = set()
        self.pipeline_artifact_active = False
        self.stopped = False
        self.load_saved_requests()
        self.batches = BatchManager(self)
        self.threads = [
            threading.Thread(target=self.run_queue, name=f"review-compute-{slot+1}", daemon=True)
            for slot in range(V7_BATCH_PARALLELISM)
        ]
        self.thread = self.threads[0]
        for thread in self.threads:
            thread.start()

    def load_saved_requests(self):
        """Preserve queued IDs and terminal history; never resume an execution."""
        saved = []
        for directory in self.state_root.iterdir():
            if not directory.is_dir() or not re.fullmatch(r"[0-9a-f]{16}", directory.name):
                continue
            path = directory / "status.json"
            if not path.is_file():
                continue
            job = load_json(path)
            # A registered seg- recording was validated at submission; a later registry
            # edit must not stop the service from reading its terminal history.
            saved_segment = (job.get("workerKind") == "source_30hz" and isinstance(job.get("clip"), str)
                             and SEGMENT_CLIP.fullmatch(job["clip"]))
            if job.get("id") != directory.name or (job.get("clip") not in self.allowed and not saved_segment) or job.get("stage") != "v5":
                raise ValueError("Saved job identity does not match its directory/allowlist")
            if job.get("status") == "running" or (job.get("status") == "queued" and job.get("startedAt")):
                raise RuntimeError("An earlier execution needs process reconciliation; it will not be resumed")
            if job.get("status") not in STATUSES:
                raise ValueError("Unknown saved job state")
            job.update(_directory=str(directory), _cancel=False)
            if job.get("batchId") and job.get("status")=="queued":
                job.update(status="failed", message="服务重启后批次未自动续跑。",errorCode="batch_interrupted",finishedAt=time.time())
                self.persist(job)
            saved.append(job)
        for job in sorted(saved, key=lambda value: value.get("createdAt", 0)):
            self.jobs[job["id"]] = job
            self.latest[(job["clip"], job["stage"])] = job["id"]
            if job["status"] == "queued":
                self.pending.append(job["id"])

    def config(self):
        config = load_service_config(self.config_path)
        for key in ("worker_max_seconds", "worker_output_cap_bytes", "max_pending"):
            if not isinstance(config[key], (int, float)) or not math.isfinite(config[key]) or config[key] <= 0:
                raise ValueError(f"Invalid finite resource setting: {key}")
        return config

    def worker_revision(self, methods=None):
        if methods and set(methods).issubset(EMF_COMPUTATIONS):
            paths = [self.emf_workers[methods[0]], self.viewer / "compute/emf_reconstruct.py",
                     self.viewer / "compute/emf_input_adapter.py", self.viewer / "compute/emf_topo_solve.py", self.viewer / "compute/emf_contact_fidelity.py",
                     self.viewer / "compute/generic_comparison_worker.py", self.viewer / "compute/unified_pipeline.py",
                     HERE / "reuse_precomputed.py"]
            identity = [(str(path), hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing") for path in paths]
            return hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode("utf-8")).hexdigest()
        if methods and set(methods).issubset(GENERIC_COMPARISONS):
            paths = [self.generic_batch_worker if len(set(methods))>1 else self.generic_worker,
                     self.viewer / "compute/generic_comparison_worker.py",
                     self.viewer / "compute/baselines.py", self.viewer / "compute/contact_only_baseline.py"]
            identity = [(str(path), hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing") for path in paths]
            return hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode("utf-8")).hexdigest()
        paths = [self.worker, self.viewer / "compute/pipeline.py", self.viewer / "compute/prepare_raw.py"]
        paths.extend(self.viewer / "compute" / name for name in (
            "unified_pipeline.py", "generic_cup_observations.py", "generic_video_observations.py",
            "generic_cup_estimator.py", "target_appearance.py", "refine_target_observations.py", "observation_cache.py"))
        identity = []
        for path in paths:
            digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing"
            identity.append((str(path), digest))
        return hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode("utf-8")).hexdigest()

    def profile_worker_revision(self):
        paths = [self.profile_worker, self.viewer / "compute/object_profiles.py",
                 self.viewer / "compute/unified_pipeline.py", self.viewer / "compute/generic_cup_estimator.py",
                 self.viewer / "compute/generic_video_observations.py"]
        identity = [(str(path), hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing") for path in paths]
        return hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode("utf-8")).hexdigest()

    def single_arm_worker_revision(self):
        paths = [self.single_arm_worker, HERE / "reuse_precomputed.py", self.viewer / "compute/unified_pipeline.py",
                 self.viewer / "compute/retarget.py", self.viewer / "compute/render_retarget.py"]
        identity = [(str(path), hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing") for path in paths]
        return hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode("utf-8")).hexdigest()

    def cached(self, clip, required_method_ids=None, *, strict=None, retarget_track_id=None):
        frozen=self.config().get('frozen_source_inputs',{}).get(clip)
        if frozen and required_method_ids and retarget_track_id!='object_v5_forward':
            selected=self.targets.current(clip) or {'revision':'default'}
            requested=set(required_method_ids)
            if requested.issubset(frozen['methods']) and selected['revision']==frozen['targetRevision']:
                files=frozen['files']
                if all(_data_root.within(_data_root.resolve(row['path']).resolve(), WORKSPACE) and _data_root.resolve(row['path']).is_file() and hashlib.sha256(_data_root.resolve(row['path']).read_bytes()).hexdigest()==row['sha256'] for row in files):
                    return dict(id='frozen-'+clip,clip=clip,stage='v5',status='complete',progress=100,cached=True,
                        message='复用本轮冻结的02/03输入；历史计算器版本独立保留，不声称已用当前代码重算。',
                        resultBundleUrl=frozen['sourceBundle'],targetRevision=frozen['targetRevision'],
                        affectedMethodIds=list(required_method_ids),retargetTrackId=retarget_track_id,
                        frozenSourceID=frozen['sourceID'],evidenceClass=frozen['evidenceClass'])
        if strict is None:
            strict=required_method_ids is not None
        preferred = self.config().get("preferred_tracking_method")
        selected = self.targets.current(clip) if clip in self.allowed else None
        target_revision = selected["revision"] if selected else "default"
        profile_snapshot=selected.get('objectProfileSnapshot') if selected else None
        profile_id=profile_snapshot.get('object_id','white_cup_2') if isinstance(profile_snapshot,dict) else 'white_cup_2'
        expected_method='shared-contact-visual-profile-v2' if profile_id=='white_cup_1' else 'shared-contact-visual-v1'
        if clip in self.allowed:
            directory = self.output_root / clip
            manifest = directory / "manifest.json"
            try:
                if manifest.is_file() and manifest.stat().st_size <= MAX_MANIFEST_BYTES:
                    receipt = load_json(manifest)
                    result_url = receipt.get("resultBundleUrl", f"viewer/computed/{clip}/v5.js")
                    bundle = self.bundle_path(clip, result_url)
                    strict_identity=(not strict or (receipt.get('trackingMethodId')==expected_method and
                        isinstance(receipt.get('computedMethodIds'),list) and
                        isinstance(receipt.get('source_bindings'),list) and bool(receipt['source_bindings']) and
                        isinstance(receipt.get('scriptSha256'),str) and
                        (profile_id!='white_cup_1' or (receipt.get('objectProfileId')==profile_id and
                         receipt.get('objectProfileSnapshotSha256')==profile_snapshot.get('snapshot_sha256')))))
                    components={mid:resolve_component_bindings(receipt,mid) for mid in (receipt.get('computedMethodIds') or [])}
                    component_ids=list(dict.fromkeys(required_method_ids or []))
                    component_bindings=[item for mid in component_ids for item in components.get(mid,[])]
                    checks=({'source_bindings':component_bindings} if component_ids and all(components.get(mid) for mid in component_ids) else receipt)
                    if (receipt.get("status") == "complete" and receipt.get("clip") == clip
                            and strict_identity
                            and receipt.get("stage") == "v5"
                            and receipt.get("targetRevision", "default") == target_revision
                            and (not required_method_ids or (set(component_ids).issubset(receipt.get('retargetTrackCoverage',{}).get(retarget_track_id,[])) if retarget_track_id == 'object_v5_forward' else set(component_ids).issubset(
                                receipt.get("computedMethodIds", LEGACY_RECOMPUTABLE if target_revision == "default" else []))))
                            and (not preferred or receipt.get("trackingMethodId") == preferred)
                            and receipt.get("actualRetargetTrackId", "object_v5_posterior") == "object_v5_posterior"
                            and bundle is not None and self.bundle_matches(bundle, clip, receipt.get("scriptSha256"), expected_method if strict else preferred)
                            and self.bindings_current(checks)):
                        cache_id = (f"cached-{clip}-forward-{required_method_ids[0].removeprefix('robot_')}-v5"
                                    if retarget_track_id == 'object_v5_forward' and required_method_ids else f"cached-{clip}-v5")
                        return dict(id=cache_id, clip=clip, stage="v5", status="complete",
                                    progress=100, message="已有完整缓存，可直接查看。", cached=True,
                                    resultBundleUrl=result_url, targetRevision=target_revision,
                                    affectedMethodIds=list(required_method_ids or []), retargetTrackId=retarget_track_id)
            except (OSError, ValueError, TypeError):
                pass
        # The embedded historical page must not outrank a current computed
        # result, or masquerade as the newly requested tracking method.
        if (not strict and not preferred and target_revision == "default" and clip == "normal-8"
                and set(required_method_ids or []).issubset(LEGACY_RECOMPUTABLE)
                and self.bundle_matches(self.viewer / "frames-normal-8.js", clip)):
            return dict(id="cached-normal-8-v5", clip=clip, status="complete", progress=100,
                        stage="v5", message="已有 v5 结果，可直接查看。", cached=True,
                        resultBundleUrl="viewer/frames-normal-8.js", targetRevision="default",
                        affectedMethodIds=list(required_method_ids or []))
        return None

    def bundle_path(self, clip, result_url):
        if not isinstance(result_url, str):
            return None
        parsed = urlsplit(result_url)
        relative = unquote(parsed.path)
        if (parsed.scheme or parsed.netloc or parsed.query or parsed.fragment
                or not relative.startswith(f"viewer/computed/{clip}/")
                or not relative.endswith("/v5.js") or ".." in Path(relative).parts):
            return None
        try:
            path = _data_root.join(self.viewer.parent, relative).resolve(strict=True)
            if _data_root.within(path, (self.output_root / clip).resolve()) and path.is_file():
                return path
        except OSError:
            pass
        return None

    def bundle_matches(self, path, clip, expected_sha=None, expected_tracking_method=None):
        """Read JSON data only; never evaluate a classic-script bundle."""
        try:
            path = Path(path)
            stat = path.stat()
            fingerprint = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)
            identity = self.bundle_identities.get(str(path))
            if identity is None or identity[0] != fingerprint:
                if stat.st_size > 64 * 1024 * 1024:
                    return False
                data = path.read_bytes()
                text = data.decode("utf-8-sig")
                prefix = re.match(r'\(window\.(?:REVIEW_COMPUTED_CLIPS|REVIEW_CLIPS)\s*\|\|=\s*\{\}\)\[("[^"\r\n]+")\]\s*=', text)
                if prefix is None:
                    return False
                key = json.loads(prefix.group(1))
                bundle, _ = json.JSONDecoder().raw_decode(text[prefix.end():])
                method = bundle.get("trackingMethodId") or bundle.get("methods", {}).get("object_v5_posterior", {}).get("trackingMethodId")
                identity = (fingerprint, key, bundle.get("clip"), hashlib.sha256(data).hexdigest(), method)
                self.bundle_identities[str(path)] = identity
            return (identity[1] == clip and identity[2] == clip
                    and (not expected_tracking_method or identity[4] == expected_tracking_method)
                    and (expected_sha is None or identity[3] == str(expected_sha).lower()))
        except (OSError, ValueError, AttributeError):
            return False

    def bindings_current(self, receipt):
        if "source_bindings" not in receipt:
            return True  # Compatibility for existing complete legacy caches.
        bindings = receipt["source_bindings"]
        if not isinstance(bindings, list):
            return False
        for binding in bindings:
            if not isinstance(binding, dict) or not isinstance(binding.get("path"), str):
                return False
            expected = binding.get("sha256", "")
            if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
                return False
            path = _data_root.resolve(binding["path"])
            try:
                if not path.is_absolute():
                    return False
                path = active_input(path)
                if not _data_root.within(path, WORKSPACE.resolve()) or not path.is_file():
                    return False
                stat = path.stat()
                fingerprint = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)
                saved = self.binding_hashes.get(str(path))
                if saved and saved[0] == fingerprint:
                    actual = saved[1]
                else:
                    digest = hashlib.sha256()
                    with path.open("rb") as handle:
                        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                            digest.update(chunk)
                    after = path.stat()
                    if fingerprint != (after.st_size, after.st_mtime_ns, after.st_ctime_ns, after.st_ino):
                        return False
                    actual = digest.hexdigest()
                    self.binding_hashes[str(path)] = (fingerprint, actual)
                if actual != expected.lower():
                    return False
            except OSError:
                return False
        return True

    def public(self, job, *, recover=True):
        result = {k: v for k, v in job.items() if not k.startswith("_")}
        issue_text=str(job.get("message", ""))+" "+" ".join(str(x)for x in(job.get("missingInputs")or[]))
        if (job["status"] in ("failed", "needs_input") and ("DAQP" in issue_text or "DLL" in issue_text)
                and job.get("worker_revision") and job["worker_revision"] != self.worker_revision(job.get("affectedMethodIds"))):
            # Keep the immutable failed attempt; distinguish it from the
            # current worker implementation without claiming a new success.
            result["implementationChanged"] = True
        if recover and job["status"] == "complete" and not job.get("seedOnly") and job.get("workerKind") != "source_30hz":
            pointer=self.output_root/job['clip']/'manifest.json'
            receipt=load_json(pointer) if pointer.is_file() else {}
            # Superseded versions cannot be current. Do not hash every old
            # image bundle while holding the live queue lock for a status UI.
            current = (self.cached(job["clip"], job.get("affectedMethodIds"), retarget_track_id=job.get('retargetTrackId'))
                       if receipt.get('resultBundleUrl')==job.get('resultBundleUrl') else None)
            if current is None or current["resultBundleUrl"] != job.get("resultBundleUrl"):
                result.update(status="needs_input", progress=0, message="缓存输入已变化、已被新版本替代或结果不完整，请重新计算。",
                              errorCode="stale_cache")
                result.pop("resultBundleUrl", None)
        if job["status"] == "running":
            progress = self.progress(job)
            for key in ("progress", "message", "frameCurrent", "frameTotal", "elapsedSeconds", "progressPhase", "targetPreview", "methodProgress"):
                if key in progress:
                    result[key] = progress[key]
        return result

    def progress(self, job):
        path = Path(job["_directory"]) / "progress.json"
        try:
            if not path.is_file() or path.stat().st_size > 65536:
                return {}
            value = load_progress(path)
            if job.get('workerKind') == 'source_30hz' and value.get('status') == 'running':
                reports=[]
                for key,label in (('base','共同输入'),('object','02 物体'),('hand','03 手型')):
                    branch=Path(job['_directory'])/(job['id']+'-30-'+key+'-progress.json')
                    try:
                        row=load_progress(branch)
                        pct=row.get('progressPct',row.get('progress',0))
                        if isinstance(pct,(int,float)) and math.isfinite(pct):
                            reports.append((key,label,max(0,min(100,float(pct))),row))
                    except (OSError,ValueError,TypeError):
                        pass
                active=[r for r in reports if r[0] in ('object','hand')]
                if active:
                    value['progressPct']=min(99, 30+0.7*sum(r[2] for r in active)/2)
                    value['message']='并行计算 · '+'；'.join(f"{r[1]} {int(r[2])}%" for r in active)
                    obj = next((r[3] for r in active if r[0] == 'object'), {})
                    for key in ('stage', 'frameCurrent', 'frameTotal'):
                        if key in obj:
                            value[key] = obj[key]
                elif reports:
                    value['progressPct']=0.3*reports[0][2]
                    value['message']='准备共同来源 · '+str(int(reports[0][2]))+'%'
            result = {}
            number = value.get("progress", value.get("progressPct"))
            if isinstance(number, (int, float)) and math.isfinite(number):
                result["progress"] = max(0, min(100, number))
            if isinstance(value.get("message"), str):
                result["message"] = value["message"][:500]
            if value.get("status") in STATUSES:
                result["status"] = value["status"]
            for key in ("frameCurrent", "frameTotal"):
                number = value.get(key)
                if isinstance(number, (int, float)) and math.isfinite(number) and number >= 0:
                    result[key] = int(number)
            elapsed=value.get("elapsedSeconds")
            if isinstance(elapsed,(int,float)) and not isinstance(elapsed,bool) and math.isfinite(elapsed) and elapsed>=0:
                result["elapsedSeconds"]=float(elapsed)
            if isinstance(value.get("stage"), str):
                result["progressPhase"] = value["stage"][:100]
            if isinstance(value.get("missingInputs"), list):
                result["missingInputs"] = [str(x)[:300] for x in value["missingInputs"][:20]]
            preview = value.get("targetPreview")
            if isinstance(preview, dict):
                clean = {}
                name = preview.get("imageUrl")
                if isinstance(name, str) and len(name) <= 1000:
                    parsed = urlsplit(name)
                    if not parsed.scheme and not parsed.netloc and ".." not in Path(unquote(parsed.path)).parts:
                        clean["imageUrl"] = name
                point = preview.get("point")
                if (isinstance(point, list) and len(point) == 2
                        and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in point)):
                    clean["point"] = point
                for key in ("outline", "targetOutline"):
                    if isinstance(preview.get(key), list) and len(preview[key]) <= 2000:
                        clean[key] = preview[key]
                for key in ("pointSource", "targetRevision"):
                    if isinstance(preview.get(key), str):
                        clean[key] = preview[key][:100]
                if clean:
                    result["targetPreview"] = clean
            method_progress = value.get("methodProgress")
            if isinstance(method_progress, dict):
                clean = {}
                for mid, item in method_progress.items():
                    if mid not in RECOMPUTABLE or not isinstance(item, dict):
                        continue
                    number = item.get("progress")
                    if isinstance(number, (int, float)) and math.isfinite(number):
                        clean[mid] = {"progress": max(0, min(100, number)),
                                      "status": item.get("status") if item.get("status") in STATUSES else "running"}
                if clean:
                    result["methodProgress"] = clean
            return result
        except (OSError, ValueError, TypeError):
            # A worker may be replacing its small progress file right now.
            return {}

    def persist(self, job):
        save_json(Path(job["_directory"]) / "status.json", self.public(job, recover=False))

    def submit(self, body, *, batch_id=None):
        clip, stage = body.get("clip"), body.get("stage")
        if "segment" in body:
            segment = self.segments.resolve(body["segment"])
            if not segment.legacy or clip != segment.key:
                raise ValueError("This method requires a verified solver input for the selected recording")
        if clip not in self.allowed or stage != "v5":
            raise ValueError("Unknown canonical clip or unsupported stage")
        track = body.get("retargetTrackId")
        if track is not None and track not in ("object_v5_posterior", "object_v5_forward"):
            raise ValueError("unsupported_track")
        if "retry" in body and not isinstance(body["retry"], bool):
            raise ValueError("retry must be boolean")
        methods = validate_method_ids(body.get("methodIds", sorted(LEGACY_RECOMPUTABLE)), allow_generic_group=batch_id is not None)
        if track == 'object_v5_forward' and (len(methods)!=1 or methods[0] not in ('robot_direction','robot_topo')):
            raise ValueError('前向轨迹仅支持方向法或 Topo 的单项重定向。')
        with self.wake:
            selected = self.targets.current(clip)
            target_revision = selected["revision"] if selected else "default"
            profile_snapshot = selected.get("objectProfileSnapshot") if selected else None
            declared_profile = selected.get("objectProfileId") if selected else None
            if declared_profile is not None and (not isinstance(profile_snapshot,dict) or profile_snapshot.get("object_id")!=declared_profile):
                raise ValueError("已保存物体模型身份不一致，请重新选择目标和模型。")
            selected_profile = profile_snapshot.get("object_id", "white_cup_2") if isinstance(profile_snapshot, dict) else "white_cup_2"
            profiled = selected_profile != "white_cup_2"
            if not methods:
                return dict(id="selection-only-" + clip + "-" + target_revision, clip=clip, stage=stage,
                            status="complete", progress=100, seedOnly=True, targetRevision=target_revision,
                            affectedMethodIds=[], message="当前未选择需要重算的方法，保留已显示画面。"), False
            if profiled and not set(methods).issubset({"object_v5_posterior", "object_v5_forward"}):
                raise ValueError("白杯1当前仅接入物体追踪；其他方法需要匹配的模型和来源，不能使用白杯2的机械手结果。")
            cached = self.cached(clip, methods, retarget_track_id=track)
            if cached:
                return cached, False
            if any(j.get('clip')==clip and j.get('status') in ('queued','running') and j.get('batchId') and j.get('batchId')!=batch_id for j in self.jobs.values()):
                raise ValueError('该片段正在批量计算；请等待或先停止批次，原任务不会被取消。')
            # A single-method request must not silently replace a different
            # already-published arm. A later merge mechanism can relax this.
            current = self.cached(clip, ["object_v5_posterior"])
            if current is None and set(methods).issubset(GENERIC_COMPARISONS | EMF_COMPUTATIONS):
                # Comparators and EMF workers consume saved trajectories as data. Old
                # producer source can change without rewriting its history;
                # all recorded data hashes and target identity still must pass.
                pointer=self.output_root/clip/'manifest.json'
                try:
                    old=load_json(pointer);source=self.bundle_path(clip,old.get('resultBundleUrl'))
                    data=[b for b in old.get('source_bindings',[]) if _data_root.resolve(b['path']).suffix.lower() not in ('.py','.ps1')]
                    if (old.get('status')=='complete' and old.get('clip')==clip and old.get('targetRevision','default')==target_revision
                            and old.get('trackingMethodId')=='shared-contact-visual-v1' and data and source is not None
                            and self.bundle_matches(source,clip,old.get('scriptSha256'),old['trackingMethodId'])
                            and self.bindings_current({'source_bindings':data})):
                        current=dict(resultBundleUrl=old['resultBundleUrl'],targetRevision=target_revision)
                except (OSError,ValueError,KeyError,TypeError):pass
            if track == 'object_v5_posterior' and set(methods) & {'robot_direction','robot_topo','robot_topo_emf'} and not current:
                raise ValueError('请先计算当前目标的来源可核验的 v5 物体轨迹。')
            reuse_hash = None
            merge_hash = None
            forward_hash = None
            if track == 'object_v5_forward':
                if profiled or target_revision != 'default':
                    raise ValueError('前向轨迹重定向当前仅支持默认目标的 white_cup_2。')
                forward=self.cached(clip,['object_v5_forward'])
                if not forward or '/versions/' not in forward.get('resultBundleUrl',''):
                    raise ValueError('请先计算当前目标的来源可核验的 v5 前向物体轨迹。')
                base_bundle=self.bundle_path(clip,forward['resultBundleUrl'])
                needed=('forward-comparator.json','resolved-hand.json')
                if base_bundle is None or any(not (base_bundle.parent/name).is_file() for name in needed):
                    raise ValueError('前向轨迹缺少来源可核验的完整输入；请重算物体轨迹。')
                forward_hash=hashlib.sha256((self.output_root/clip/'manifest.json').read_bytes()).hexdigest()
            if not forward_hash and not profiled and current and current.get("targetRevision") == "default" and "/versions/" in current.get("resultBundleUrl", "") and not set(methods).issubset(GENERIC_COMPARISONS | EMF_COMPUTATIONS):
                manifest = load_json(self.output_root / clip / "manifest.json")
                requested_arms = set(methods) & {"robot_direction", "robot_topo"}
                must_preserve = set(manifest.get("computedMethodIds", [])) - {"object_v5_posterior", "object_v5_forward"} - requested_arms
                if must_preserve:
                    if len(requested_arms)==1 and len(methods)==1:
                        cached_bundle=self.bundle_path(clip,current.get("resultBundleUrl"))
                        required=("tracking-results.json", "source-observations.json", "sensor-evidence.npz",
                                  "forward-comparator.json", "resolved-hand.json")
                        if cached_bundle is None or any(not (cached_bundle.parent/name).is_file() for name in required):
                            raise ValueError("当前缓存缺少可核验的完整追踪输入，不能安全复用以单独计算机械手；已有结果保留。")
                        merge_hash=hashlib.sha256((self.output_root / clip / "manifest.json").read_bytes()).hexdigest()
                    else:
                        raise ValueError("已有其他机械手结果；本次请求无法安全保留。请单独计算所需机械手。")
                if requested_arms:
                    bundle = self.bundle_path(clip, current["resultBundleUrl"])
                    version_manifest = bundle.parent / "manifest.json" if bundle else None
                    if version_manifest is None or not version_manifest.is_file():
                        raise ValueError("当前v5缺少不可变版本记录，不能安全复用；已有结果保持不变。")
                    if not merge_hash:
                        reuse_hash = hashlib.sha256(version_manifest.read_bytes()).hexdigest()
            key = (clip, stage)
            previous = self.jobs.get(self.latest.get(key))
            revision = hashlib.sha256(self.forward_track_worker.read_bytes()).hexdigest() if forward_hash else self.profile_worker_revision() if profiled else self.single_arm_worker_revision() if merge_hash else self.worker_revision(methods)
            if previous and (previous.get("targetRevision", "default") != target_revision
                             or previous.get('retargetTrackId','object_v5_posterior') != (track or 'object_v5_posterior')
                             or not set(methods).issubset(previous.get("affectedMethodIds", RECOMPUTABLE))):
                if previous["status"] in ("queued", "running"):
                    self.cancel(previous["id"])
                previous = None
            if previous and previous["status"] == "complete":
                # cached() already failed. A historical complete job must not
                # bypass changed/missing source bindings or a missing result.
                previous = None
            if (previous and previous["status"] in ("failed", "needs_input")
                    and previous.get("worker_revision") != revision):
                # A new source-preparation implementation can satisfy inputs
                # that the historical terminal could not. Preserve that result
                # and let this explicit new selection create one fresh job.
                previous = None
            if previous and (previous["status"] not in ("failed", "needs_input") or not body.get("retry", False)):
                return self.public(previous), False
            if len(self.pending) + len(self.active) >= self.config()["max_pending"]:
                raise OverflowError("The local queue is full")
            job_id = uuid.uuid4().hex[:16]
            directory = self.state_root / job_id
            directory.mkdir()
            job = dict(id=job_id, clip=clip, stage=stage, status="queued", progress=0,
                       message="已加入本机计算队列。", createdAt=time.time(),
                       worker_revision=revision, requested_worker_revision=revision,
                       targetRevision=target_revision, affectedMethodIds=methods,
                       _directory=str(directory), _cancel=False)
            if batch_id is not None:
                job["batchId"] = batch_id
            if forward_hash:
                job.update(workerKind='forward_track', comparisonBaseManifestSha256=forward_hash)
            elif profiled:
                job.update(workerKind="object_profile", objectProfileId=selected_profile)
            elif merge_hash:
                job.update(workerKind="single_arm_merge", comparisonBaseManifestSha256=merge_hash)
            if selected:
                job.update(targetSpecPath=selected["specPath"],
                           targetSpecSha256=hashlib.sha256(Path(selected["specPath"]).read_bytes()).hexdigest())
            job["resourceContract"] = {key: self.config()[key] for key in ("worker_max_seconds", "worker_output_cap_bytes")}
            if track:
                job["retargetTrackId"] = track
            if reuse_hash:
                job["reuseManifestSha256"] = reuse_hash
            if set(methods).issubset(GENERIC_COMPARISONS | EMF_COMPUTATIONS) and current:
                pointer = self.output_root / clip / "manifest.json"
                if pointer.is_file() and "/versions/" in current.get("resultBundleUrl", ""):
                    job["comparisonBaseManifestSha256"] = hashlib.sha256(pointer.read_bytes()).hexdigest()
            self.jobs[job_id] = job
            self.latest[key] = job_id
            self.pending.append(job_id)
            self.persist(job)
            self.wake.notify()
            return self.public(job), True

    def known_clip(self, clip):
        """Declared canonical clips plus currently registered workflow seg- recordings."""
        if clip in self.allowed:
            return True
        segments = getattr(self, 'segments', None)
        if not isinstance(clip, str) or not SEGMENT_CLIP.fullmatch(clip) or segments is None:
            return False
        try:
            return not segments.resolve(clip).legacy
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def source30_jobs(self, clip):
        if not JobService.known_clip(self, clip):
            raise ValueError('Unknown canonical clip or recording segment')
        with self.lock:
            selected = self.targets.current(clip) if clip in self.allowed else None
            revision = selected['revision'] if selected else 'default'
            latest = {}
            for job in self.jobs.values():
                if (job['clip'] == clip and job.get('workerKind') == 'source_30hz'
                        and job.get('samplingHz') == 30 and job.get('targetRevision') == revision):
                    method = job['affectedMethodIds'][0]
                    if method not in latest or job['createdAt'] >= latest[method]['createdAt']:
                        latest[method] = job
            jobs = {}
            for method, job in latest.items():
                status = self.public(job, recover=False)
                jobs[method] = {key: status[key] for key in ('id','status','message','progress','targetRevision')
                                if key in status}
            return dict(clip=clip,targetRevision=revision,jobs=jobs)

    def require_input_publication(self, clip):
        if not SEGMENT_CLIP.fullmatch(clip) or getattr(self, 'segments', None) is None:
            return
        from workflow_segments import publication_block

        reason = publication_block(self.segments.resolve(clip), self.segments.viewer)
        if reason:
            raise ValueError(reason)

    def submit_source30(self, body, *, batch_id=None):
        """Queue 02/03 computation for the current target revision."""
        clip = body.get('clip')
        hz = body.get('samplingHz', 30)
        pairs = {}
        tracking = body.get('tracking')
        if retired_tracking(tracking):
            raise RetiredMethod(RETIRED_TRACKING.format(tracking))
        if hz == 8:
            # 8 Hz comparison (object_cad_silhouette_8hz / human_emf_contact_8hz) served only the retired V6.
            raise RetiredMethod('02／03 8 Hz 对照（V6 接触候选）已随 V6 退役')
        # 30 Hz: only the registry's 02 auxiliary (upstream) methods; v6-fused / v7 / v7-new / S1 / S2 / S12 retired.
        v7 = type(hz) is int and hz == 30 and tracking in UPSTREAM_POINTERS
        pair = (tracking, None) if v7 else (pairs.get(hz) if type(hz) is int else None)
        if not JobService.known_clip(self, clip) or pair is None or (body.get('tracking'),body.get('skeleton')) != pair:
            raise ValueError('所选 02／03 方法组合没有接入该采样率。')
        JobService.require_input_publication(self, clip)
        with self.wake:
            # Target selections exist only for declared clips; seg- recordings use the default revision.
            selected = self.targets.current(clip) if clip in self.allowed else None
            revision = selected['revision'] if selected else 'default'
            if body.get('targetRevision', revision) != revision:
                raise ValueError('目标选点已改变，请刷新当前目标后重新计算。')
            prior = next((j for j in self.jobs.values() if j.get('clip') == clip and j.get('workerKind') == 'source_30hz' and j.get('samplingHz',30) == hz and j.get('targetRevision') == revision and j.get('affectedMethodIds') == [method for method in pair if method] and j.get('status') in ('queued','running')), None)
            if prior: return self.public(prior), False
            if any(j.get('clip') == clip and j.get('status') in ('queued','running') for j in self.jobs.values()):
                raise ValueError('当前片段已有计算，请等待完成后再启动 30 Hz。')
            capacity = self.config()['max_pending']
            if batch_id:
                capacity = max(capacity, SOURCE30_PARALLELISM)
            if len(self.pending) + len(self.active) >= capacity:
                raise OverflowError('本机计算队列已满。')
            ident = uuid.uuid4().hex[:16]
            directory = self.state_root / ident
            directory.mkdir()
            job = dict(id=ident, clip=clip, stage='v5', workerKind='source_30hz', status='queued', progress=0,
                       message='已加入 02 上游感知计算队列。' if v7 else f'已加入 02／03 {hz} Hz 计算队列。',
                       samplingHz=hz, v7=v7, createdAt=time.time(), targetRevision=revision,
                       affectedMethodIds=[method for method in pair if method], _directory=str(directory), _cancel=False)
            if batch_id is not None:
                job['batchId'] = batch_id
            if hz == 30 and selected:
                job['_targetSpecSha256'] = hashlib.sha256(Path(selected['specPath']).read_bytes()).hexdigest()
            self.jobs[ident] = job
            self.pending.append(ident)
            self.persist(job)
            self.wake.notify_all()
            return self.public(job), True

    def execute_source30(self, job):
        directory = Path(job['_directory'])
        progress = directory / 'progress.json'
        hz=job.get('samplingHz',30)
        upstream = next(iter(job.get('affectedMethodIds') or []), None) if (job.get('affectedMethodIds') or [None])[0] in UPSTREAM_POINTERS else None
        if upstream:
            runner = self.viewer/'compute'/'upstream_perception_job.py'
        else:
            # v6-fused / v7 / v7-new / S1 / S2 / S12 30 Hz jobs: retired 2026-11-29 (a job saved before then)
            with self.lock: self.finish(job, 'needs_input', RETIRED_MESSAGE, errorCode='retired_method')
            return
        if not runner.is_file():
            with self.lock: self.finish(job, 'needs_input', '30 Hz 执行程序缺失。')
            return
        env = {key: os.environ[key] for key in ('SystemRoot','WINDIR','COMSPEC','PATH','PATHEXT','NUMBER_OF_PROCESSORS','PROCESSOR_ARCHITECTURE') if key in os.environ}
        env.update(PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        cache=directory/'runtime-cache'; cache.mkdir()
        for key in ('TEMP','TMP','TMPDIR','HF_HOME','TORCH_HOME','MPLCONFIGDIR','XDG_CACHE_HOME'):
            path=cache/key.lower();path.mkdir();env[key]=str(path)
        cmd = [str(PYTHON), '-u', str(runner), '--clip', job['clip'], '--job-id', job['id'], '--progress', str(progress)]
        if hz == 30:
            cmd += ['--target-revision', job['targetRevision']]
        if upstream:
            cmd += ['--method', upstream]
        start=time.monotonic()
        with (directory/'worker.log').open('xb') as log:
            process=subprocess.Popen(cmd, cwd=str(WORKSPACE), env=env, stdout=log, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            with self.lock:
                message = '正在计算 02 上游感知。' if upstream else f'正在计算 02／03 {hz} Hz。'
                job.update(status='running', message=message, startedAt=time.time(), _process=process)
                self.persist(job)
            stop=None
            while process.poll() is None:
                if job['_cancel']: stop='cancelled'
                elif time.monotonic()-start > self.config()['worker_max_seconds']: stop='time_limit'
                elif shutil.disk_usage(self.viewer).free < 10*1024**3: stop='disk_space_floor'
                if stop:
                    if os.name == 'nt':
                        subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'], capture_output=True, timeout=10)
                    else: process.terminate()
                    try: process.wait(timeout=10)
                    except subprocess.TimeoutExpired: process.kill();process.wait(timeout=5)
                    break
                time.sleep(.5)
            code=process.wait()
        with self.lock:
            job.pop('_process',None);job['elapsedSeconds']=round(time.monotonic()-start,3)
            state=self.progress(job)
            if stop: self.finish(job,'failed',f'{hz} Hz 计算停止：'+stop,errorCode=stop)
            elif code != 0 or state.get('status') != 'complete':
                self.finish(job,'failed',state.get('message') or f'{hz} Hz 计算未完成，请查看日志。',errorCode='worker_failed')
            elif upstream:
                receipt = load_json(self.output_root/job['clip']/UPSTREAM_POINTERS[upstream])
                if (receipt.get('clip'), receipt.get('jobId'), receipt.get('status'), receipt.get('targetRevision')) != (job['clip'], job['id'], 'complete', job['targetRevision']):
                    self.finish(job, 'failed', '上游感知结果来源不一致。', errorCode='result_identity_mismatch')
                else:
                    self.finish(job, 'complete', '上游感知方法已保存。', result=receipt)

    def select_target(self, body):
        """Save one immutable identity seed, then update only dependent methods."""
        if not self.config().get("target_editing_enabled", False):
            raise ValueError("Target editing is not enabled by the current worker configuration")
        validate_method_ids(body.get("methodIds", []))
        with self.wake:
            if any(j.get('clip')==body.get('clip') and j.get('status') in ('queued','running') and j.get('batchId') for j in self.jobs.values()):
                raise ValueError('该片段正在批量计算；请等待或先停止批次，目标尚未修改。')
            selected = self.targets.save(body)
            clip = selected["clip"]
            for job in list(self.jobs.values()):
                if job["clip"] == clip and job["status"] in ("queued", "running"):
                    self.cancel(job["id"])
            methods = selected["affectedMethodIds"]
            if not methods:
                return dict(id="seed-" + selected["revision"], clip=clip, stage="v5", status="complete",
                            progress=100, seedOnly=True, targetRevision=selected["revision"], affectedMethodIds=[],
                            message="目标点已保存；当前勾选方法不依赖物体跟踪，无需重算。"), False
            return self.submit(dict(clip=clip, stage="v5", retry=True, methodIds=methods))

    def queue_state(self):
        """Jobs and batches still queued or running (scripts/restart_services.py waits until both are empty)."""
        active = ('queued', 'running')
        with self.lock:
            jobs = [dict(id=j.get('id'), clip=j.get('clip'), status=j['status']) for j in self.jobs.values()
                    if j.get('status') in active]
        import object_model_node                   # 1.5 reconstructions count as running jobs (restart gate)
        jobs += object_model_node.active_jobs()
        scheduler = getattr(self.batches, 'scheduler', None)
        pool = scheduler.snapshot() if scheduler else dict(cpuSlots=None, running=0, groups=[])
        segment_name = {}
        with self.batches.lock:
            for b in self.batches.batches.values():
                for r in b.get('entries') or []:
                    segment_name.setdefault(r.get('clip'), (r.get('segment') or {}).get('segmentId') or r.get('clip'))
        groups_of = {}
        for g in pool['groups']:
            groups_of.setdefault(g['batch'], []).append(dict(
                segments=[segment_name.get(c, c) for c in g['clips']], state=g['state'], reason=g['reason'], ramGb=g.get('ramGb'),
                since=g['since'], waitingFor=[queue_wait_entry(w, segment_name) for w in g['waitingFor']]))
        with self.batches.lock:
            live = sorted((b for b in self.batches.batches.values() if b.get('status') in active),
                          key=lambda b: (b.get('status') != 'running', b.get('createdAt', 0)))
            batches = []
            for position, b in enumerate(live):
                pub = self.batches.public(b)
                rows = pub.get('entries') or []
                pipeline = b.get('pipeline') or {}
                selection = pipeline.get('selection') or {}
                batches.append(dict(
                    id=b['id'], status=b.get('status'), position=position, createdAt=b.get('createdAt'),
                    startedAt=b.get('startedAt'), stage=pipeline.get('stage'),
                    methods={k: selection.get(k) for k in ('tracking', 'skeleton', 'sourceMethod', 'abcStopAfter') if selection.get(k)},
                    clips=len(b.get('clips') or []), progressPct=pub.get('progressPct'), estimate=pub.get('estimate'),
                    running=[dict(segment=(r.get('segment') or {}).get('segmentId') or r['clip'], methodId=r['methodId'],
                                  elapsedSeconds=r.get('elapsedSeconds'), expectedSeconds=r.get('expectedSeconds'),
                                  gpuWaitSeconds=r.get('gpuWaitS'), poolWaitSeconds=r.get('poolWaitS'),
                                  progressSource=r.get('progressSource'),
                                  phase=(r.get('abcCurrentStep') or {}).get('progressPhase') or r.get('progressPhase'),
                                  message=r.get('message')) for r in rows if r.get('status') == 'running'],
                    waiting=sum(r.get('status') == 'queued' for r in rows),
                    # Global pool: each segment group of the batch, running or waiting (dependency / cpu_slot).
                    groups=groups_of.get(b['id'], [])))
        gpu = gpu_summary_cached()
        return dict(idle=not jobs and not batches, jobs=jobs, batches=batches, gpu=gpu,
                    pool=dict(cpuSlots=pool['cpuSlots'], runningGroups=pool['running'],
                              ramBudgetGb=pool.get('ramBudgetGb'), ramReservedGb=pool.get('ramReservedGb'),
                              commitReservedGb=pool.get('commitReservedGb'),
                              ramLeases=pool.get('ramLeases'),
                              waitingGroups=sum(g['state'] != 'running' for g in pool['groups'])))

    def list_jobs(self, clip):
        if clip is not None and clip not in self.allowed:
            raise ValueError("Unknown canonical clip")
        with self.lock:
            rows = [self.public(j,recover=clip is not None) for j in self.jobs.values() if clip is None or j["clip"] == clip]
            cached = self.cached(clip) if clip else None
            if cached:
                rows.append(cached)
            return dict(jobs=rows, latest=(rows[-1] if rows else None))

    def get_job(self, job_id):
        with self.lock:
            forward=re.fullmatch(r'cached-(.+)-forward-(direction|topo)-v5',job_id)
            if forward:
                return self.cached(forward.group(1), ['robot_'+forward.group(2)], retarget_track_id='object_v5_forward')
            if job_id.startswith("cached-") and job_id.endswith("-v5"):
                return self.cached(job_id[len("cached-"):-len("-v5")])
            return self.public(self.jobs[job_id]) if job_id in self.jobs else None

    def cancel(self, job_id):
        with self.lock:
            if job_id not in self.jobs:
                return None
            job = self.jobs[job_id]
            if job["status"] in ("queued", "running"):
                job["_cancel"] = True
                job["message"] = "正在停止本次计算。"
                if job["status"] == "queued" and job_id in self.pending:
                    self.pending.remove(job_id)
                    self.finish(job, "failed", "本次排队计算已取消。", errorCode="cancelled")
            return self.public(job)

    def finish(self, job, status, message, **extra):
        job.update(status=status, message=message, finishedAt=time.time(), **extra)
        if status == "complete":
            job["progress"] = 100
        self.persist(job)

    def run_queue(self):
        while not self.stopped:
            with self.wake:
                if not self.pending or self.pipeline_artifact_active:
                    self.wake.wait(timeout=1)
                    continue
                if not self.config().get("worker_enabled", False):
                    self.wake.wait(timeout=1)
                    continue
                job = self.jobs[self.pending[0]]
                active = [self.jobs[ident] for ident in self.active]
                if active:
                    parallel = self.parallel_tracking_job(job) and all(map(self.parallel_tracking_job, active))
                    limit = SOURCE30_PARALLELISM
                    if not parallel or len(active) >= limit:
                        self.wake.wait(timeout=1)
                        continue
                self.pending.popleft()
                self.active.add(job["id"])
            try:
                with self.lock:
                    if job["_cancel"]:
                        self.finish(job, "failed", "本次排队计算已取消。", errorCode="cancelled")
                        continue
                self.execute(job)
            except Exception:
                # A filesystem/progress error must not leave a live worker
                # behind when the queue advances to its next job.
                process = job.pop("_process", None)
                if process is not None and process.poll() is None:
                    process.kill()
                    process.wait(timeout=5)
                with self.lock:
                    self.finish(job, "failed", "本机计算服务发生错误；详细信息保留在项目日志。", errorCode="service_error")
                import traceback
                with (Path(job["_directory"]) / "service-error.log").open("a", encoding="utf-8") as handle:
                    traceback.print_exc(file=handle)
            finally:
                with self.wake:
                    self.active.remove(job["id"])
                    self.wake.notify_all()

    @staticmethod
    def parallel_tracking_job(job):
        return (job.get("workerKind") == "source_30hz" and job.get("samplingHz") == 30
                and bool(job.get("batchId")))

    def execute(self, job):
        if job.get("workerKind") == "source_30hz":
            return self.execute_source30(job)
        config = self.config()
        config.update(job.get("resourceContract", {}))
        floor=int(config.get("minimum_free_disk_bytes",10*1024**3))
        if shutil.disk_usage(self.viewer).free<floor:
            with self.lock:
                self.finish(job,"needs_input","D盘可用空间低于10 GiB，尚未启动计算；旧结果保留。",missingInputs=["D盘需恢复至少10 GiB可用空间，并留出本次结果所需余量。"],errorCode="disk_space_floor")
            return
        directory = Path(job["_directory"])
        output = self.output_root / job["clip"] / "versions" / job["id"]
        if output.exists():
            raise FileExistsError("The fresh job version already exists; preserve prior evidence")
        methods = job.get("affectedMethodIds", sorted(LEGACY_RECOMPUTABLE))
        generic = bool(methods) and set(methods).issubset(GENERIC_COMPARISONS)
        emf = bool(methods) and set(methods).issubset(EMF_COMPUTATIONS)
        profiled = job.get("workerKind") == "object_profile"
        merge_arm = job.get("workerKind") == "single_arm_merge"
        forward_arm = job.get('workerKind') == 'forward_track'
        worker = self.forward_track_worker if forward_arm else self.profile_worker if profiled else self.single_arm_worker if merge_arm else self.emf_workers[methods[0]] if emf else self.generic_batch_worker if generic and len(methods)>1 else self.generic_worker if generic else self.worker
        if not worker.is_file():
            with self.lock:
                self.finish(job, "needs_input", "计算脚本尚未就绪。", missingInputs=[str(worker)])
            return
        selected = self.targets.current(job["clip"])
        if job.get("targetRevision", "default") != (selected["revision"] if selected else "default"):
            with self.lock:
                self.finish(job, "failed", "目标点已更新，本次旧目标计算已停止。", errorCode="superseded_target")
            return
        if job.get("targetSpecPath"):
            snapshot = Path(job["targetSpecPath"]).resolve(strict=True)
            if (not _data_root.within(snapshot, self.targets.root / job["clip"])
                    or hashlib.sha256(snapshot.read_bytes()).hexdigest() != job.get("targetSpecSha256")):
                raise ValueError("Immutable target selection changed")
        cache = directory / "runtime-cache"
        cache.mkdir()
        # Only the ordinary OS launch environment is inherited; no account or
        # service credential variables are forwarded to the worker.
        env = {key: os.environ[key] for key in ("SystemRoot", "WINDIR", "COMSPEC", "PATH", "PATHEXT",
               "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE") if key in os.environ}
        env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
                   CUDA_VISIBLE_DEVICES="0" if config.get("worker_device")=="profiled_cuda" else "", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
        for key in ("TEMP", "TMP", "TMPDIR", "HF_HOME", "TORCH_HOME", "MPLCONFIGDIR", "XDG_CACHE_HOME"):
            folder = cache / key.lower()
            folder.mkdir()
            env[key] = str(folder)
        command = [str(PYTHON), "-u", str(worker), "--clip", job["clip"],
                   "--progress", str(directory / "progress.json"), "--output", str(output)]
        if job.get("retargetTrackId"):
            command += ["--retarget-track-id", job["retargetTrackId"]]
        if job.get("targetSpecPath"):
            command += ["--target-spec", job["targetSpecPath"]]
        if generic or emf or merge_arm or forward_arm or job.get("targetSpecPath") or self.config().get("target_editing_enabled", False):
            command += ["--method-ids", json.dumps(methods, separators=(",", ":"))]
        if (generic or emf or merge_arm or forward_arm) and job.get("comparisonBaseManifestSha256"):
            command += ["--base-manifest", str(self.output_root / job["clip"] / "manifest.json"),
                        "--base-manifest-sha256", job["comparisonBaseManifestSha256"]]
        if merge_arm:
            command += ["--publish"]
        if job.get("reuseManifestSha256"):
            try:
                from reuse_precomputed import prepare
                adopted = prepare(self, job)
            except (OSError,ValueError,KeyError,TypeError,IndexError) as error:
                with self.lock:
                    self.finish(job,"needs_input","已保存的v5轨迹未通过复用校验，原结果保留。",
                                missingInputs=[str(error)],errorCode="precomputed_identity_mismatch")
                return
            command += ["--precomputed",str(adopted),"--publish"]
            job["reusedV5"] = True
        start = time.monotonic()
        with (directory / "worker.log").open("xb") as log:
            process = subprocess.Popen(command, cwd=str(WORKSPACE), env=env, stdout=log,
                                       stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            with self.lock:
                job.update(status="running", message="正在本机计算。", startedAt=time.time(), _process=process,
                           worker_revision=hashlib.sha256(self.forward_track_worker.read_bytes()).hexdigest() if forward_arm else self.profile_worker_revision() if profiled else self.single_arm_worker_revision() if merge_arm else self.worker_revision(methods))
                self.persist(job)
            stop_reason = None
            while process.poll() is None:
                if job["_cancel"]:
                    stop_reason = "cancelled"
                elif time.monotonic() - start > config["worker_max_seconds"]:
                    stop_reason = "time_limit"
                elif shutil.disk_usage(self.viewer).free<floor:
                    stop_reason = "disk_space_floor"
                else:
                    total = sum(p.stat().st_size for p in output.rglob("*") if p.is_file()) if output.is_dir() else 0
                    if total > config["worker_output_cap_bytes"] or log.tell() > config["worker_output_cap_bytes"]:
                        stop_reason = "output_limit"
                if stop_reason:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5)
                    break
                time.sleep(.5)
            returncode = process.wait()
        with self.lock:
            job.pop("_process", None)
            job["elapsedSeconds"] = round(time.monotonic() - start, 3)
            progress = self.progress(job)
            # Progress is telemetry. Use the closed-file terminal record if
            # Windows prevented the final UI progress replacement.
            if returncode == 0 and not stop_reason and progress.get('status') not in {'complete','needs_input'}:
                terminal_path=output/'completion.json'
                if not terminal_path.is_file():terminal_path=output/'needs-input.json'
                if terminal_path.is_file():
                    terminal=load_json(terminal_path)
                    if terminal.get('clip')==job['clip'] and terminal.get('status') in {'complete','needs_input'}:
                        progress.update(terminal)
                        if terminal['status']=='complete':progress['progress']=100
            job["progress"] = progress.get("progress", job["progress"])
            for key in ("frameCurrent", "frameTotal", "progressPhase", "targetPreview", "methodProgress"):
                if key in progress:
                    job[key] = progress[key]
            if stop_reason:
                messages = {"cancelled": "本次计算已取消。", "time_limit": "本次计算达到时间上限，已停止。",
                            "output_limit": "本次计算达到输出大小上限，已停止。", "disk_space_floor":"D盘空间低于10 GiB，本次计算已停止；旧结果保留。"}
                self.finish(job, "failed", messages[stop_reason], errorCode=stop_reason)
            elif returncode != 0:
                self.finish(job, "failed", progress.get("message") or f"计算进程退出（代码 {returncode}）；详细信息保留在项目日志。", errorCode="worker_failed")
            elif progress.get("status") == "needs_input":
                self.finish(job, "needs_input", progress.get("message", "缺少本片段所需输入。"),
                            missingInputs=progress.get("missingInputs", []))
            elif progress.get("status") == "complete":
                cached = self.cached(job["clip"], job.get("affectedMethodIds"), retarget_track_id=job.get('retargetTrackId'))
                expected_url = _data_root.rel((output / "v5.js"), self.viewer.parent).as_posix()
                if cached is not None and cached["resultBundleUrl"] == expected_url:
                    self.finish(job, "complete", progress.get("message", "计算完成，可以查看结果。"),
                                resultBundleUrl=expected_url)
                else:
                    self.finish(job, "failed", "完成文件的片段、版本或输入指纹不一致。", errorCode="result_identity_mismatch")
            else:
                self.finish(job, "failed", "计算未提供完整结果文件及完成状态。", errorCode="incomplete_result")


def make_handler(service):
    class Handler(BaseHTTPRequestHandler):
        server_version = "LocalReview/1"

        def allowed_origin(self):
            origin = self.headers.get("Origin")
            port = self.server.server_port
            return origin is None or origin in {"null", f"http://127.0.0.1:{port}", f"http://localhost:{port}", "http://127.0.0.1:8793", "http://localhost:8793"}

        def guard(self, authentication=True):
            port = self.server.server_port
            if self.headers.get("Host") not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
                self.respond(403, {"error": "invalid_host"}, cors=False)
                return False
            if not self.allowed_origin():
                self.respond(403, {"error": "origin_not_allowed"}, cors=False)
                return False
            if authentication and not hmac.compare_digest(self.headers.get(TOKEN_HEADER, ""), "Bearer " + service.token):
                self.respond(401, {"error": "authentication_required"})
                return False
            return True

        def respond(self, status, value, cors=True):
            body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8") if value is not None else b""
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if cors and self.allowed_origin() and self.headers.get("Origin"):
                self.send_header("Access-Control-Allow-Origin", self.headers["Origin"])
                self.send_header("Vary", "Origin")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
                self.send_header("Access-Control-Max-Age", "600")
                if self.headers.get("Access-Control-Request-Private-Network") == "true":
                    self.send_header("Access-Control-Allow-Private-Network", "true")
            self.end_headers()
            if body:
                self.wfile.write(body)

        def do_OPTIONS(self):
            if not self.guard(authentication=False):
                return
            if self.headers.get("Access-Control-Request-Method") not in {"GET", "POST"}:
                self.respond(405, {"error": "method_not_allowed"})
                return
            self.respond(204, None)

        def do_GET(self):
            parsed = urlsplit(self.path)
            if not self.guard(authentication=parsed.path != "/api/health"):
                return
            if parsed.path == "/api/health":
                self.respond(200, {"service": "local-review-compute", "version": 1,
                                   "status": "ok", "pid": os.getpid()})
            elif parsed.path == "/api/object-models":
                # 02's library plus origin / source from each model's descriptor (1.5 reconstructions show their segment)
                import object_model_node
                try:
                    self.respond(200, object_model_node.library())
                except (ValueError, OSError, KeyError) as error:
                    self.respond(400, {"error": str(error)})
            elif re.fullmatch(r"/api/recordings/[^/]+/object-model", parsed.path):
                try:
                    self.respond(200, object_model_api("get", unquote(parsed.path.split("/")[3])))
                except (ValueError, OSError, KeyError) as error:
                    self.respond(400, {"error": str(error)})
            elif re.fullmatch(r"/api/segments/seg-[0-9a-f]{32}/object-model", parsed.path):
                # 1.5 object model node (2026-12-01): the segment's manifest-015, the library, a running reconstruction
                import object_model_node
                try:
                    self.respond(200, object_model_node.state(parsed.path.split("/")[3]))
                except (ValueError, OSError) as error:
                    self.respond(400, {"error": str(error)})
            elif re.fullmatch(r"/api/segments/seg-[0-9a-f]{32}/object-model/frames", parsed.path):
                # left-eye preview frames of a segment for the 1.5 reconstruct prompt picker
                import object_model_node
                try:
                    self.respond(200, object_model_node.frames(parsed.path.split("/")[3]))
                except (ValueError, OSError, KeyError) as error:
                    self.respond(400, {"error": str(error)})
            elif parsed.path == "/api/queue":
                # Restart gate: idle only when no job or batch is queued or running. A failure answers 500 with the
                # reason instead of dropping the connection (2026-11-30: KeyError on a method_limit wait entry).
                try:
                    state = service.queue_state()
                except Exception as error:     # noqa: BLE001 - the page and the restart gate must get an answer
                    self.respond(500, {"error": f"queue_state failed: {type(error).__name__}: {error}"})
                else:
                    self.respond(200, state)
            elif parsed.path == "/api/jobs":
                try:
                    clip = parse_qs(parsed.query).get("clip", [None])[0]
                    self.respond(200, service.list_jobs(clip))
                except ValueError as error:
                    self.respond(400, {"error": str(error)})
            elif parsed.path == "/api/source30/jobs":
                # Same read-only view the independent 30 Hz service exposes to the workbench.
                try:
                    clip = parse_qs(parsed.query).get("clip", [None])[0]
                    self.respond(200, service.source30_jobs(clip))
                except (OSError, ValueError, KeyError) as error:
                    self.respond(400, {"error": str(error)})
            elif parsed.path == "/api/upstream/status":
                try:
                    clip = parse_qs(parsed.query).get("clip", [None])[0]
                    if clip not in service.allowed:
                        raise ValueError("Unknown clip")
                    compute = str(service.viewer/"compute")
                    if compute not in sys.path:
                        sys.path.insert(0, compute)
                    from upstream_bindings import status as upstream_status
                    self.respond(200, upstream_status(clip))
                except (ValueError, TypeError, OSError, KeyError, ImportError) as error:
                    self.respond(400, {"error": str(error)})
            elif parsed.path == "/api/target-preview":
                try:
                    query = parse_qs(parsed.query)
                    clip = query.get("clip", [None])[0]
                    frame = int(query.get("frameIndex", ["0"])[0])
                    preview, _ = service.targets.preview(clip, frame, query.get("sourceDeviceNs", [None])[0])
                    self.respond(200, preview)
                except (ValueError, TypeError, OSError, KeyError, ImportError) as error:
                    self.respond(400, {"error": str(error)})
            elif re.fullmatch(r"/api/batches/[a-f0-9]{16}", parsed.path):
                batch=service.batches.get(parsed.path.rsplit('/',1)[1])
                self.respond(200 if batch else 404,batch or {"error":"batch_not_found"})
            elif parsed.path.startswith("/api/hand03/touch-map/"):
                self.touch_map(unquote(parsed.path.removeprefix("/api/hand03/touch-map/")), None)
            elif parsed.path == "/api/calibration/profiles":
                self.calibration("profiles", None, None)
            elif re.fullmatch(r"/api/calibration/recordings/[^/]+/profile", parsed.path):
                self.calibration("profile", unquote(parsed.path.split("/")[4]), None)
            elif re.fullmatch(r"/api/jobs/[a-z0-9-]+", parsed.path):
                job = service.get_job(parsed.path.rsplit("/", 1)[1])
                self.respond(200 if job else 404, job or {"error": "job_not_found"})
            else:
                self.respond(404, {"error": "route_not_found"})

        def do_POST(self):
            if not self.guard():
                return
            if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
                self.respond(415, {"error": "application_json_required"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                path = urlsplit(self.path).path
                model_list = bool(MODEL_CHOICE_PATH.fullmatch(path)) or path in ("/api/object-models/export", "/api/object-models/delete")
                limit = (280 * 1024 * 1024 if path == "/api/object-models/import-package" else
                         70 * 1024 * 1024 if path == "/api/object-models/import" else
                         MODEL_LIST_BODY_BYTES if model_list else
                         65536 if path == "/api/batches" else
                         8 * 1024 * 1024 if path.startswith("/api/hand03/touch-map/") else
                         32768 if path.startswith("/api/calibration/") else 4096)
                if model_list and length > limit:
                    self.respond(413, {"error": f"所选列表超过请求上限（{length:,} 字节，上限 {limit:,} 字节），请减少本次选择数量。", "limitBytes": limit})
                    return
                if length < 2 or length > limit:
                    raise ValueError("JSON body exceeds the bounded endpoint limit")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("Expected a JSON object")
                if path == "/api/pipeline/plan":
                    from pipeline_dependencies import expand_pipeline
                    plan = expand_pipeline(body)
                    if body.get('segment') is not None:
                        from batch_jobs import segment_plan
                        segment = service.segments.resolve(body['segment'])
                        plan = segment_plan(plan, segment)
                    self.respond(200, plan)
                elif path == "/api/downloads":
                    from workflow_downloads import generate
                    self.respond(200, generate(body))
                elif path == "/api/source30":
                    job, created = service.submit_source30(body)
                    self.respond(202 if created else 200, job)
                elif path == "/api/jobs":
                    self.respond(404, {"error": "请通过 01、02、03 或 1.5 提交片段任务"})
                elif path == "/api/batches":
                    pipeline = body.get("pipeline")
                    if not isinstance(pipeline, dict) or pipeline.get("stage") not in {"input", "tracking", "skeleton"}:
                        self.respond(404, {"error": "此节点待接入"})
                    else:
                        self.respond(202, service.batches.create(body))
                elif path == "/api/target-selection":
                    self.respond(404, {"error": "历史目标执行器待接入"})
                elif re.fullmatch(r"/api/jobs/[a-z0-9-]+/cancel", path):
                    job = service.cancel(path.split("/")[3])
                    self.respond(200 if job else 404, job or {"error": "job_not_found"})
                elif path.startswith("/api/hand03/touch-map/"):
                    self.touch_map(unquote(path.removeprefix("/api/hand03/touch-map/")), body)
                elif re.fullmatch(r"/api/calibration/recordings/[^/]+/issues", path):
                    self.calibration("issue", unquote(path.split("/")[4]), body)
                elif re.fullmatch(r"/api/recordings/[^/]+/object-model", path):
                    self.respond(200, object_model_api("apply", unquote(path.split("/")[3]), body))
                elif path == "/api/object-models/delete":
                    import object_model_node
                    self.respond(200, object_model_node.library_remove(body))
                elif path in ("/api/object-models/export", "/api/object-models/import-package"):
                    # 06 library packages (02's s015_library_package.py): export to the data root's exports layer, or
                    # import a .zip package
                    import object_model_node
                    try:
                        self.respond(200, object_model_node.library_export(body) if path.endswith("/export")
                                     else object_model_node.library_import_package(body))
                    except object_model_node.NotFound as error:
                        self.respond(404, {"error": str(error)})
                    except object_model_node.Unavailable as error:
                        self.respond(503, {"error": str(error), "code": error.code})
                elif path == "/api/object-models/import":
                    # 06 library: import a CAD / mesh file (02's s015 library-import), then the library
                    import object_model_node
                    try:
                        self.respond(200, object_model_node.library_import(body))
                    except object_model_node.Unavailable as error:
                        self.respond(503, {"error": str(error), "code": error.code})
                elif re.fullmatch(r"/api/object-models/[A-Za-z0-9_.-]{1,120}/library", path):
                    # 06 library index edit (version name, object, recommended, archived) via 02's s015 library
                    import object_model_node
                    try:
                        self.respond(200, object_model_node.library_edit(path.split("/")[3], body))
                    except object_model_node.NotFound as error:
                        self.respond(404, {"error": str(error)})
                    except object_model_node.Unavailable as error:
                        self.respond(503, {"error": str(error), "code": error.code})
                elif re.fullmatch(r"/api/segments/seg-[0-9a-f]{32}/object-model/import", path):
                    # 1.5: import the segment's reconstruction into the 06 library (02's s015 import)
                    import object_model_node
                    try:
                        self.respond(200, object_model_node.import_model(path.split("/")[3], body))
                    except object_model_node.Unavailable as error:
                        self.respond(503, {"error": str(error), "code": error.code})
                elif MODEL_CHOICE_PATH.fullmatch(path):
                    # 1.5 object model node: choose a library model (set + resolve) or start a Point2Pose
                    # reconstruction; 503 while 02's runner (compute/s015_object_model.py) is not installed
                    import object_model_node
                    try:
                        seg = path.split("/")[3]
                        service.require_input_publication(seg)
                        result = (object_model_node.reconstruct(seg, body) if path.endswith("/reconstruct")
                                  else object_model_node.choose(seg, body))
                        self.respond(202 if path.endswith("/reconstruct") else 200, result)
                    except object_model_node.Unavailable as error:
                        self.respond(503, {"error": str(error), "code": error.code})
                elif re.fullmatch(r"/api/batches/[a-f0-9]{16}/cancel", path):
                    batch=service.batches.cancel(path.split('/')[3])
                    self.respond(200 if batch else 404,batch or {"error":"batch_not_found"})
                else:
                    self.respond(404, {"error": "route_not_found"})
            except RetiredMethod as error:
                self.respond(410, {"error": RETIRED_MESSAGE, "detail": str(error), "code": "retired_method"})
            except RetiredRuntime as error:       # Isaac Sim 5.1, retired 2026-11-30
                self.respond(410, {"error": str(error), "code": "retired_runtime"})
            except (ValueError, TypeError, OSError, KeyError, ImportError) as error:
                self.respond(400, {"error": str(error)})
            except OverflowError as error:
                self.respond(429, {"error": str(error)})

        def calibration(self, kind, recording_id, body):
            """01 wrist tag calibration archive: profile list, a recording's profile, issues raised by 03."""
            code = str(WORKSPACE / "code")
            if code not in sys.path:
                sys.path.insert(0, code)
            from ego_capture import wrist_profiles as archive
            try:
                if kind == "profiles":
                    rows = [dict(id=k, version=v["profile"]["version"], status=v["profile"]["status"],
                                 label=v["profile"].get("label"), effectiveFrom=v["profile"].get("effectiveFrom"),
                                 recordingIds=v["profile"].get("recordingIds"),
                                 source=v["profile"]["source"], sha256=v["sha256"])
                            for k, v in archive.profiles().items()]
                    self.respond(200, {"profiles": rows, "bindings": archive.bindings()["recordings"]})
                    return
                segments = service.segments or Segments(service.viewer, WORKSPACE)
                session = next((s.session for s in segments.items() if s.recording_id == recording_id), None)
                if session is None:
                    self.respond(404, {"error": "recording_not_found"})
                elif kind == "issue":
                    self.respond(200, archive.add_issue(recording_id, body.get("issue")))
                else:
                    found = archive.resolve(session)
                    if found is None:
                        self.respond(404, {"error": "profile_not_found",
                                           "message": "标定档案中没有适用于该录制的腕部标签档案"})
                    else:
                        self.respond(200, dict({k: v for k, v in found.items() if k != "path"},
                                               path=archive.identity(found)["path"]))
            except (ValueError, TypeError, OSError, KeyError) as error:
                self.respond(400, {"error": str(error)})

        def touch_map(self, recording_id, body):
            """GET (body None) or compare-and-swap POST of viewer/hand03-touch-map/<recordingId>.json."""
            import touch_map_store as store
            segments = service.segments or Segments(service.viewer, WORKSPACE)
            known = lambda: {row['recordingId'] for row in segments.recordings()}
            try:
                path = store.map_path(service.viewer, recording_id, known)
                if body is None:
                    self.respond(200, store.read_map(path))
                    return
                # Check first: the map must pass the same check a 03 run applies (hand03_touch._map_sites against
                # the recording calibration); otherwise the saved map stays as it was.
                session = next((s.session for s in getattr(segments, 'items', list)() if s.recording_id == recording_id), None)
                calibration = json.loads((session / 'calibration.json').read_text(encoding='utf-8-sig')) if session else {}
                from hand03_touch import _map_sites
                def check(value):
                    try:
                        _map_sites(value, recording_id, calibration)
                    except (KeyError, TypeError, AttributeError) as error:
                        raise ValueError(f'触觉映射未通过检查：{error}') from error
                self.respond(200, store.write_map(path, body, check=check if session else None))
            except store.NotFound as error:
                self.respond(404, {"error": str(error)})
            except store.Conflict as error:
                self.respond(409, {"error": str(error), "currentSha256": error.current})
            except (ValueError, TypeError, OSError) as error:
                self.respond(400, {"error": str(error)})

        def log_message(self, format, *args):
            # Do not log request headers, bodies, query strings, or auth tokens.
            pass
    return Handler


class ReviewHTTPServer(ThreadingHTTPServer):
    # The page opens a new connection per request (HTTP/1.0); the default backlog of 5 refused connections while the
    # accept loop was busy (2026-12-01 'Failed to fetch').
    request_queue_size = 128

    def server_bind(self):
        # On Windows SO_REUSEADDR can bind two different workers on one URL.
        if os.name=='nt':
            self.allow_reuse_address=False
            self.socket.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
        super().server_bind()


def main():
    from workflow_method_registry import enable_persistence
    enable_persistence()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(HERE / "service-config.json"))
    parser.add_argument("--port", type=int, default=8788)
    parser.add_argument("--exact-port", action="store_true", help="Do not bind a fallback port")
    args = parser.parse_args()
    try:                                   # temp / pure caches under the data root; children inherit os.environ
        sys.path.insert(0, str(HERE.parents[4] / "scripts"))
        import data_root
        data_root.apply()
    except (ImportError, OSError) as error:
        print(f"data root not applied: {error}", file=sys.stderr, flush=True)
    state_dir = _data_root.data_dir(HERE)
    state_dir.mkdir(parents=True, exist_ok=True)
    token_path = state_dir / "token.txt"
    if token_path.exists():
        token = token_path.read_text(encoding="utf-8").strip()
    else:
        token = secrets.token_urlsafe(32)
        token_path.write_text(token, encoding="utf-8")
    if len(token) < 32:
        raise ValueError("Invalid local API token")
    service = JobService(args.config, token)
    ports = (args.port,) if args.exact_port else range(args.port, args.port + 10)
    for port in ports:
        try:
            server = ReviewHTTPServer(("127.0.0.1", port), make_handler(service))
            break
        except OSError:
            continue
    else:
        raise RuntimeError("No available loopback port in the requested range")
    server.daemon_threads = True
    api_config = dict(baseUrl=f"http://127.0.0.1:{server.server_port}", token=token, pollMs=1000)
    api_config["targetEditing"] = bool(service.config().get("target_editing_enabled", False))
    if service.config().get("preferred_tracking_method"):
        api_config["preferredTrackingMethod"] = service.config()["preferred_tracking_method"]
    viewer_data = _data_root.viewer_data()
    viewer_data.mkdir(parents=True, exist_ok=True)
    (viewer_data / "api-config.js").write_text("window.REVIEW_COMPUTE_API=" + json.dumps(api_config) + ";\n", encoding="utf-8")
    save_json(state_dir / "service-pid.json", dict(pid=os.getpid(), port=server.server_port,
              baseUrl=api_config["baseUrl"], startedAt=time.time(), script=str(Path(__file__).resolve()),
              config=str(Path(args.config).resolve())))
    print(json.dumps({"service": "ready", "port": server.server_port, "pid": os.getpid()}), flush=True)
    try:
        server.serve_forever(poll_interval=.5)
    finally:
        service.stopped = True
        server.server_close()


if __name__ == "__main__":
    main()
