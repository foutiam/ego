"""Remote compute packages (2026-12-02): send one segment's default-method computation to an idle remote GPU.

  python scripts/remote_compute.py inputs <seg>                 list the files the package needs (with sha256)
  python scripts/remote_compute.py push-code                    upload the release set (configs/remote-release.json)
  python scripts/remote_compute.py push-inputs <seg>            upload the segment's inputs (only missing blobs)
  python scripts/remote_compute.py run <seg> --node 02|03 [--dev] [--gpu N]   execute remotely, pull results back
  python scripts/remote_compute.py gpus                         idle remote GPUs

Content-addressed: every file goes to R/blobs/<sha256> once and is hard-linked into R/code or R/data at its relative
path, so a recording shared by several segments, or code that did not change, is never sent twice. Results come
back into <data root> (or, with --dev, into <data root>/experiments/remote-dev/<job>) and a receipt is written to
<data root>/logs/remote/<job>.json. Only default methods run (configs/remote-release.json); see docs/remote.md.
"""
import hashlib
import json
import os
import re
from functools import lru_cache
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import data_root  # noqa: E402

@lru_cache(maxsize=1)
def remote_profile():
    profile_path = ROOT / 'configs' / 'server-execution.json'
    try:
        doc = json.loads(profile_path.read_text(encoding='utf-8'))
    except FileNotFoundError as error:
        raise ValueError('Copy configs/server-execution.json.example to configs/server-execution.json and fill in your SSH details.') from error
    host, user, root = (str(doc.get(k, '')) for k in ('host', 'user', 'project_root'))
    if not re.fullmatch(r'[A-Za-z0-9.-]+', host) or not re.fullmatch(r'[a-z_][a-z0-9_-]*', user):
        raise ValueError('Invalid SSH host or username in the local SSH profile')
    if not re.fullmatch(r'/[A-Za-z0-9_./-]+', root) or any(x in ('.', '..') for x in root.split('/')):
        raise ValueError('Set project_root to an absolute POSIX path on the SSH host')
    try:
        port = int(doc.get('port'))
    except (TypeError, ValueError) as error:
        raise ValueError('Set port to a valid SSH port') from error
    if not 1 <= port <= 65535:
        raise ValueError('Set port to a valid SSH port')
    key = str(doc.get('ssh_key_name', ''))
    if key and (key in ('.', '..') or not re.fullmatch(r'[A-Za-z0-9_.-]+', key)):
        raise ValueError('ssh_key_name must be a filename in the local SSH directory')
    return dict(host=host, user=user, port=str(port), root=root.rstrip('/'),
                key=str(Path.home() / '.ssh' / key) if key else None,
                reference=doc.get('reference_segment'))


def remote_root():
    return remote_profile()['root']


def reference_segment():
    seg = os.environ.get('EGO_REMOTE_REFERENCE_SEGMENT') or remote_profile()['reference']
    if not isinstance(seg, str) or not re.fullmatch(r'seg-[a-fA-F0-9]{32}', seg):
        raise ValueError('Set reference_segment to a registered 01 segment in the SSH profile')
    return seg


def current_release():
    doc = json.loads((ROOT / 'configs' / 'remote-release.json').read_text(encoding='utf-8'))
    if not doc.get('releaseId') or not doc.get('files'):
        raise ValueError('Missing code fingerprint. Run python scripts/remote_release.py.')
    drift = [name for name, expected in doc['files'].items()
             if not (ROOT / name).is_file() or sha256(ROOT / name) != expected]
    if drift:
        raise ValueError('Remote release differs from this checkout; sync an accepted worker release before dispatch: ' + drift[0])
    return doc


PAGE_REL = 'outputs/toporetarget-human-pilot-20261026'
PARALLEL = 4                      # >6 parallel ssh connections get cut; 6 still dropped some at times
SHA_CACHE = None


def ssh_options(tool):
    profile = remote_profile()
    options = [tool, '-P' if tool == 'scp' else '-p', profile['port'],
               '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
               '-o', 'ForwardAgent=no', '-o', 'ConnectTimeout=12', '-o', 'ServerAliveInterval=30']
    if profile['key']:
        options.extend(('-o', 'IdentitiesOnly=yes', '-i', profile['key']))
    return options, f"{profile['user']}@{profile['host']}"


def ssh_base():
    options, target = ssh_options('ssh')
    return options + [target]


_CONNECT_FAIL = ('Connection closed by', 'kex_exchange_identification', 'Connection reset by', 'Connection timed out')


def ssh(cmd, *, input=None, check=True, timeout=None):
    for attempt in range(6):
        r = subprocess.run(ssh_base() + [cmd], input=input, capture_output=True, text=True, timeout=timeout)
        # the server drops new connections when many open at once (2026-12-04): retry only failures that happen while
        # connecting (before the command runs), so a retried command never runs twice
        if r.returncode == 255 and any(m in r.stderr for m in _CONNECT_FAIL) and attempt < 5:
            time.sleep(3 * (attempt + 1))
            continue
        break
    if check and r.returncode:
        raise RuntimeError(f'ssh failed ({r.returncode}): {cmd[:120]}\n{r.stderr[-800:]}')
    return r.stdout


def scp_to(local, remote):
    options, target = ssh_options('scp')
    r = subprocess.run(options + ['-q', str(local), f'{target}:{remote}'], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f'scp upload failed: {r.stderr[-400:]}')


def scp_from(remote, local):
    Path(local).parent.mkdir(parents=True, exist_ok=True)
    options, target = ssh_options('scp')
    r = subprocess.run(options + ['-q', f'{target}:{remote}', str(local)], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f'scp download failed: {r.stderr[-400:]}')


# ---- sha256 with a (size, mtime) cache under <data root>/cache
def _cache():
    global SHA_CACHE
    if SHA_CACHE is None:
        p = data_root.layer('cache') / 'remote-compute-sha.json'
        try:
            SHA_CACHE = json.loads(p.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            SHA_CACHE = {}
    return SHA_CACHE


def _save_cache():
    if SHA_CACHE is not None:
        p = data_root.layer('cache') / 'remote-compute-sha.json'
        tmp = p.with_suffix('.tmp')
        tmp.write_text(json.dumps(SHA_CACHE), encoding='utf-8')
        os.replace(tmp, p)


def sha256(path):
    path = Path(path)
    st = path.stat()
    key = str(path.resolve())
    hit = _cache().get(key)
    if hit and hit[0] == st.st_size and hit[1] == st.st_mtime_ns:
        return hit[2]
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    _cache()[key] = [st.st_size, st.st_mtime_ns, h.hexdigest()]
    return h.hexdigest()


# ---- inputs of a segment package
def _paths_in(doc):
    if isinstance(doc, dict):
        for v in doc.values():
            yield from _paths_in(v)
    elif isinstance(doc, list):
        for v in doc:
            yield from _paths_in(v)
    elif isinstance(doc, str) and ('/' in doc or '\\' in doc) and len(doc) < 400 and not doc.startswith('http'):
        yield doc


def _resolve(text):
    s = text.replace('\\', '/')
    if s.startswith('viewer/'):
        return data_root.join(ROOT / PAGE_REL, s)
    if s.startswith(('outputs/', 'data/')) or (len(s) > 2 and s[1] == ':'):
        return data_root.resolve(s)
    return None


UPSTREAM = {'02': ['manifest-01-delivery.json', 'manifest-01-spatial.json', 'manifest-015-object-model.json',
                   'manifest-03-hand03_touch_fast-30hz.json', 'manifest-03-human_emf_tip_ik-30hz.json'],
            '03': ['manifest-01-delivery.json', 'manifest-01-spatial.json']}


def inputs(seg, node='02'):
    """{relative path under the data workspace or code root: (absolute path, sha256, 'data'|'code')}"""
    dw, code = data_root.data_workspace().resolve(), data_root.code_root().resolve()
    seg_dir = data_root.viewer_data() / 'computed' / seg
    files = {}

    def add(p):
        p = Path(p)
        if not p.is_file():
            return
        rp = p.resolve()
        for base, kind in ((dw, 'data'), (code, 'code')):
            try:
                rel = rp.relative_to(base).as_posix()
            except ValueError:
                continue
            files[rel] = (rp, kind)
            return

    for f in seg_dir.iterdir():                     # segment-level inputs (pointers, touch cells, reports)
        if f.is_file() and not f.name.endswith(('.bak', '.tmp')) and '.bak' not in f.name:
            add(f)
    names = UPSTREAM.get(node, [])
    if node == '02':   # 02 steps also read earlier 02 / 08 results (e.g. the support surfaces): every current pointer
        names = sorted({*names, *(f.name for f in seg_dir.glob('manifest-*.json'))})
    for name in names:
        p = seg_dir / name
        if not p.is_file():
            continue
        doc = json.loads(p.read_text(encoding='utf-8'))
        for s in _paths_in(doc):
            q = _resolve(s)
            if q is None:
                continue
            if q.is_dir() and seg in q.as_posix():       # a result folder named by a pointer (e.g. segmentationDir)
                for f in q.rglob('*'):
                    add(f)
            else:
                add(q)
    frames = seg_dir / 'perception-cache' / 'frames'  # decoded frames (saves a remote decode of camera.bin)
    if frames.is_dir():
        for f in frames.rglob('*'):
            add(f)
    delivery = json.loads((seg_dir / 'manifest-01-delivery.json').read_text(encoding='utf-8'))
    session = delivery.get('recordingId') or delivery.get('recording', {}).get('id') if isinstance(delivery.get('recording'), dict) else delivery.get('recordingId')
    if session:
        # the whole recording (raw + derived) except the duplicate MCAP container; shared by every segment of it,
        # so after the first package it costs nothing (content-addressed)
        sess = data_root.root() / 'sessions' / session
        for f in sess.rglob('*') if sess.is_dir() else []:
            if f.is_file() and f.suffix != '.mcap' and 'deleted-recordings' not in f.parts:
                add(f)
        for f in (dw / 'data/ego/derived' / session).rglob('*'):
            if f.is_file():
                add(f)
        # migrated recordings keep their stereo previews in the old raw copy (ego_capture.world_frame.preview_archive):
        # its identity files plus the preview pairs inside this segment's time range
        arch = dw / 'data/ego/raw/sessions' / session
        if (arch / 'derived/paired_frames.jsonl').is_file():
            for name in ('metadata.json', 'calibration.json', 'derived/paired_frames.jsonl'):
                add(arch / name)
            try:
                from workflow_segments import Segments
                seg_obj = Segments().resolve(seg)
                t0, t1 = float(seg_obj.row['start_s']), float(seg_obj.row['end_s'])
            except Exception:  # noqa: BLE001 -- no range: send every preview
                t0, t1 = float('-inf'), float('inf')
            for line in (arch / 'derived/paired_frames.jsonl').read_text(encoding='utf-8').splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if t0 - 1 <= float(row.get('t_s', 0)) <= t1 + 1:
                    for k in ('image', 'image1'):
                        if row.get(k):
                            add(arch / 'derived' / row[k])
        st = data_root.root()                             # station-level calibration (touch maps, wrist tags, EXO)
        for sub in ('calibration', 'exo-calibrations', 'qnbot-calibration'):
            for f in (st / sub).rglob('*') if (st / sub).is_dir() else []:
                if f.is_file():
                    add(f)
        for name in ('glove-clock-station.json', 'exo-clock-station.json', 'capture-sequence.json'):
            add(st / name)
        reg = dw / 'data/ego/derived'                      # segment registry (workflow_segments.Segments)
        add(reg / session / 'segments.json')
        add(reg / '.removed-recordings')
    om = seg_dir / 'manifest-015-object-model.json'
    if om.is_file():                                 # the selected library model
        model = (json.loads(om.read_text(encoding='utf-8')).get('selection') or {}).get('modelId')
        lib = data_root.viewer_data() / 'objects07'
        add(lib / 'library.json')
        if model and (lib / model).is_dir():
            for f in (lib / model).rglob('*'):
                add(f)
        # 07 recorded-cup profile (object_profiles: model kind -> detection text) and its source capture record
        assets = dw / PAGE_REL / 'dataset/assets' / (model or '')
        if model and assets.is_dir():
            for f in assets.rglob('*'):
                add(f)
        for f in (dw / 'data/ego/raw/sessions').glob('*/guided-capture.json'):
            add(f)
    if node == '02':
        for f in (dw / 'outputs/retarget-cup-motion-20261018/vendor/sam2-source').rglob('*'):
            add(f)
    with ThreadPoolExecutor(8) as ex:
        shas = dict(zip(files, ex.map(lambda k: sha256(files[k][0]), files)))
    _save_cache()
    return {k: (str(files[k][0]), shas[k], files[k][1]) for k in sorted(files)}


# ---- content-addressed upload
REMOTE_PKG_TOOL = r"""
import hashlib, json, os, shutil, sys, tarfile
R, pkg, mode, want = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]   # mode: data (add-only) | code
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 22), b''): h.update(c)
    return h.hexdigest()
out = dict(ok=False, placed=0, same=0, conflicts=[], bad=[])
if sha(pkg) != want:
    out['bad'].append('package sha256 mismatch'); print(json.dumps(out)); sys.exit(0)
tmp = pkg + '.d'
with tarfile.open(pkg) as tf:
    tf.extractall(tmp)
manifest = json.load(open(os.path.join(tmp, 'MANIFEST.json'), encoding='utf-8'))
for e in manifest:
    blob = os.path.join(R, 'blobs', e['sha256'])
    if os.path.exists(blob):
        continue
    src = os.path.join(tmp, 'files', e['sha256'])
    if not os.path.exists(src) or sha(src) != e['sha256']:
        out['bad'].append(e['rel']); continue
    os.replace(src, blob)
for e in manifest:
    blob = os.path.join(R, 'blobs', e['sha256'])
    if e['rel'] in out['bad'] or not os.path.exists(blob):
        continue
    dst = os.path.join(R, e['kind'], e['rel'])
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        if os.path.samefile(blob, dst) or sha(dst) == e['sha256']:
            out['same'] += 1; continue
        if mode != 'code':
            out['conflicts'].append(e['rel']); continue            # data is add-only: never overwritten
        os.unlink(dst)
    os.link(blob, dst); out['placed'] += 1
shutil.rmtree(tmp, ignore_errors=True); os.remove(pkg)
out['ok'] = not out['bad']
print(json.dumps(out))
"""


def _upload_file(local, remote, parallel=PARALLEL):
    """One file to the remote: a single scp when small; 64 MB parts over a few connections otherwise (one stream is
    slow on this link). Every part is retried until it arrives; parts are joined remotely."""
    size = Path(local).stat().st_size
    if size <= 64 * 2 ** 20:
        for attempt in range(8):
            try:
                return scp_to(local, remote)
            except RuntimeError:
                if attempt == 7:
                    raise
                time.sleep(10 * (attempt + 1))
    part_size = 64 * 2 ** 20
    n = (size + part_size - 1) // part_size
    tmp = data_root.layer('tmp') / 'remote-parts'
    tmp.mkdir(parents=True, exist_ok=True)

    def one(i):
        part = tmp / f'{Path(local).name}.part{i:05d}'
        with open(local, 'rb') as f:
            f.seek(i * part_size)
            part.write_bytes(f.read(part_size))
        for attempt in range(8):
            try:
                scp_to(part, f'{remote}.part{i:05d}')
                break
            except RuntimeError:
                if attempt == 7:
                    raise
                time.sleep(10 * (attempt + 1))
        part.unlink()
    with ThreadPoolExecutor(parallel) as ex:
        list(ex.map(one, range(n)))
    ssh(f'cat $(printf "{remote}.part%05d " $(seq 0 {n - 1})) > {remote} && rm -f {remote}.part*')


def push(entries, label, mode=None):
    """entries: {rel: (abs, sha, kind)} -> ONE package (2026-12-02, owner: pack and upload whole). Only files the remote
    lacks (by sha256) go into a tar with MANIFEST.json (rel, kind, sha256); the package is uploaded (big ones in 64 MB
    parts), checked by its sha256, unpacked into a temp folder, every file checked against the manifest, then placed
    at the same relative path: data is add-only (an existing different file is a conflict, never overwritten), code
    may be replaced by a new release. Temp packages are removed after the check. Returns stats."""
    import io
    import tarfile
    t = time.perf_counter()
    have = set(ssh(f'cd {remote_root()}/blobs 2>/dev/null && ls', check=False).split())
    missing, plan = {}, []
    for rel, (abs_, sha, kind) in entries.items():
        plan.append(dict(rel=rel, kind=kind, sha256=sha))
        if sha not in have:
            missing[sha] = abs_
    mode = mode or ('code' if all(e['kind'] == 'code' for e in plan) else 'data')
    tmp = data_root.layer('tmp') / 'remote-packages'
    tmp.mkdir(parents=True, exist_ok=True)
    name = f'pkg-{os.getpid()}-{time.time_ns()}.tar'
    pkg = tmp / name
    with tarfile.open(pkg, 'w') as tf:
        man = json.dumps(plan).encode('utf-8')
        info = tarfile.TarInfo('MANIFEST.json')
        info.size = len(man)
        tf.addfile(info, io.BytesIO(man))
        for sha, src in missing.items():
            tf.add(src, arcname=f'files/{sha}')
    size = pkg.stat().st_size
    pkg_sha = sha256(pkg)
    rtmp = f'{remote_root()}/data/outputs/capture-station/tmp/packages'
    ssh(f'mkdir -p {remote_root()}/blobs {rtmp} {remote_root()}/tools')
    t_up = time.perf_counter()
    _upload_file(pkg, f'{rtmp}/{name}')
    up_s = time.perf_counter() - t_up
    ssh(f'cat > {remote_root()}/tools/unpack_pkg.py', input=REMOTE_PKG_TOOL)
    out = ssh(f'{remote_root()}/runtime/envs/ego-main/bin/python {remote_root()}/tools/unpack_pkg.py {remote_root()} {rtmp}/{name} {mode} {pkg_sha} 2>&1 '
              f'|| python3 {remote_root()}/tools/unpack_pkg.py {remote_root()} {rtmp}/{name} {mode} {pkg_sha}')
    res = json.loads(out.strip().splitlines()[-1])
    pkg.unlink()
    return dict(label=label, files=len(entries), uploaded=len(missing), bytesSent=size, uploadSeconds=round(up_s, 1),
                seconds=round(time.perf_counter() - t, 1), placed=res['placed'], same=res['same'],
                conflicts=res['conflicts'], problems=res['bad'])




def push_code():
    rel = current_release()
    entries = {k: (str(ROOT / k), v, 'code') for k, v in rel['files'].items()}
    for k, (path, expected, _) in entries.items():
        if sha256(path) != expected:
            raise ValueError(f'Code changed: {k}. Rebuild with python scripts/remote_release.py.')
    _save_cache()
    stats = push(entries, f"code {rel['releaseId']}")
    ssh(f"echo {rel['releaseId']} > {remote_root()}/code/RELEASE")
    return stats


def claim_gpu(prefer=None):
    """Atomically claim one idle remote GPU for this job (mkdir R/jobs/gpu-claims/<n> is atomic), so parallel local
    dispatchers (8796 batch groups, the CLI) never pick the same card. Returns the GPU index or None."""
    order = ([prefer] if prefer is not None else []) + [g for g in idle_gpus() if g != prefer]
    ssh(f'mkdir -p {remote_root()}/jobs/gpu-claims')
    for g in order:
        out = ssh(f'mkdir {remote_root()}/jobs/gpu-claims/{g} 2>/dev/null && echo claimed || echo busy', check=False).strip()
        if out.endswith('claimed'):
            return g
    return None


def release_gpu(g):
    ssh(f'rmdir {remote_root()}/jobs/gpu-claims/{g} 2>/dev/null; true', check=False)


def idle_gpus():
    out = ssh("nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits; echo ---; "
              "nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader")
    gpus, apps = out.split('---')
    busy = {line.split(',')[0].strip() for line in apps.strip().splitlines() if line.strip()}
    idle = []
    for line in gpus.strip().splitlines():
        idx, uuid, used = [x.strip() for x in line.split(',')]
        if uuid not in busy and float(used) < 500:
            idle.append(int(idx))
    return idle


HF_MODELS = ['models--timm--edgenext_small.usi_in1k']    # pretrained backbones loaded through the HF cache (FoundationStereo)


def push_models_cache():
    """Upload the HF-cache entries the default methods load (to R/models/hf-cache/hub; the executor sets HF_HOME there,
    offline)."""
    hub = Path(os.environ.get('HF_HOME', '')) / 'hub'
    entries = {}
    for name in HF_MODELS:
        for f in (hub / name).rglob('*'):
            if f.is_file():
                entries[f'hf-cache/hub/{f.relative_to(hub).as_posix()}'] = (str(f), sha256(f), 'models')
    _save_cache()
    return push(entries, 'hf-cache')


DEFAULT_METHODS = {'02': ['object_perception_base', 'scene_support_02_base', 'object_pose_measure_02',
                          'object_evidence_02', 'object_contact_s4_touch_v3'],
                   '03': ['human_emf_tip_ik', 'hand03_touch_fast']}


NODE_OF = {'02': 'tracking', '03': 'skeleton'}


def states(seg):
    """{method: status} of the segment's default methods as the page shows them (workflow_segment_view)."""
    import workflow_segment_view as v
    from workflow_segments import Segments
    segments = Segments()
    r = v._results(segments.resolve(seg))
    return {(m['node'], m['method']): m['status'] for m in r['methods']}


def needs(seg, node):
    """Default methods of `node` that are not complete-and-current for this segment (empty: skip the package)."""
    st = states(seg)
    return [m for m in DEFAULT_METHODS[node] if st.get((NODE_OF[node], m)) not in ('complete', 'current')]


def publish(seg, pulled_dir, written, target=None):
    """Place a remote run's files into the segment folder: version folders first, then every pointer through the same
    check the local runners use (workflow_freshness.check_pointer); a pointer that fails is left out and reported.
    target: segment folder to publish into (default: the live one)."""
    import shutil
    import workflow_freshness as wf
    seg_dir = Path(target) if target else data_root.viewer_data() / 'computed' / seg
    manifest = json.loads((seg_dir / 'manifest-01-delivery.json').read_text(encoding='utf-8'))
    placed, refused = [], {}
    pointers = [f['rel'] for f in written if '/' not in f['rel'] and f['rel'].startswith('manifest-')]
    for f in written:
        if f['rel'] in pointers:
            continue
        dst = seg_dir / f['rel']
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(Path(pulled_dir) / f['rel'], dst)
            placed.append(f['rel'])
    for rel in pointers:
        row = json.loads((Path(pulled_dir) / rel).read_text(encoding='utf-8'))
        problems = wf.check_pointer(row, manifest, clip=seg, static=bool(row.get('static')),
                                    root=data_root.code_root() / PAGE_REL if not target else Path(target).parents[2])
        if problems:
            refused[rel] = problems
            continue
        tmp = seg_dir / (rel + '.remote-tmp')
        shutil.copy2(Path(pulled_dir) / rel, tmp)
        os.replace(tmp, seg_dir / rel)
        placed.append(rel)
    return dict(placed=len(placed), pointers=[r for r in pointers if r not in refused], refused=refused)


FREEZE_NODES = ('02', '03')      # their closures include the 1.5 modules 02 / 03 import (s015_*, s02_object_model)


def code_freeze():
    """{rel: sha256} of every file in the 02 / 03 code closures as the code is now (the 1.5 modules they import are
    part of them). Taken before a job is submitted and again after it ended: a difference voids the run."""
    import remote_release
    files = set()
    registered = current_release()['nodes']
    for n in FREEZE_NODES:                     # the same closures the per-node codeSha is computed over
        got, _third = remote_release.closure(registered[n]['entries'])
        files |= {f.relative_to(ROOT).as_posix() for f in got}
    files = sorted(files)
    out = {}
    for f in files:
        p = ROOT / f
        out[f] = sha256(p) if p.is_file() else None
    return out


def freeze_changes(before, after=None):
    """Files that differ between two code_freeze() maps, with their modification times (empty: code unchanged)."""
    after = code_freeze() if after is None else after
    changed = []
    for f in sorted(set(before) | set(after)):
        if before.get(f) != after.get(f):
            p = ROOT / f
            changed.append(dict(file=f, mtime=time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(p.stat().st_mtime))
                                if p.is_file() else None, before=before.get(f), after=after.get(f)))
    return changed


def run(seg, node, *, dev=False, gpu=None, methods=None, poll_s=20, publish_to=None, stage_only=False, entries=None):
    """Execute one package on an idle remote GPU and bring the written files back. Returns the receipt.
    2026-12-04: the job gets its own input snapshot (jobs/<job>/inputs.json, relative path -> sha256 of the local file
    at submit time, selection files included); the code closures of 02 / 03 are fingerprinted before submitting and
    after the job ended, and the receipt is marked void (status 'void-code-changed', changed files listed) when they
    differ. Nothing of a void run is published."""
    frozen = code_freeze()
    rel = current_release()
    remote_release = ssh(f'cat {remote_root()}/code/RELEASE 2>/dev/null', check=False).strip()
    if remote_release != rel['releaseId']:          # code changed locally: send the new release (only changed files)
        push_code()
    entries = inputs(seg, node) if entries is None else entries
    push(entries, f'inputs {seg}')                  # only blobs the remote lacks are sent
    snap = {r: v[1] for r, v in entries.items() if v[2] == 'data'}
    claimed = claim_gpu(gpu)
    if claimed is None:
        raise RuntimeError('no idle remote GPU')
    gpu = claimed
    try:
        receipt = _run_on(seg, node, rel, gpu, dev=dev, methods=methods, poll_s=poll_s, publish_to=publish_to,
                          stage_only=True, snapshot=snap)
    finally:
        release_gpu(gpu)
    changed = freeze_changes(frozen)
    receipt['codeFreeze'] = dict(files=len(frozen), changed=changed)
    if changed:
        receipt['status'] = 'void-code-changed'
        receipt['error'] = f'{len(changed)} code files of 02/03 changed while the job ran: ' +             ', '.join(f"{c['file']} ({c['mtime']})" for c in changed[:5])
    elif not dev and not stage_only and receipt['status'] == 'complete' and not receipt['badFiles']:
        receipt['published'] = publish(seg, Path(receipt['localDir']), json.loads(
            (Path(receipt['localDir']) / 'remote-written.json').read_text(encoding='utf-8')), target=publish_to)
    (data_root.layer('logs') / 'remote' / f"{receipt['job']}.json").write_text(json.dumps(receipt, indent=1, default=str),
                                                                            encoding='utf-8')
    return receipt


def _run_on(seg, node, rel, gpu, *, dev, methods, poll_s, publish_to, stage_only=False, snapshot=None):
    job = f"{time.strftime('%Y%m%d-%H%M%S')}-{node}-{seg[4:12]}-g{gpu}"
    spec = dict(job=job, seg=seg, node=node, methods=methods or DEFAULT_METHODS[node], gpu=gpu, dev=dev,
                release=rel['releaseId'])
    t0 = time.perf_counter()
    ssh(f'mkdir -p {remote_root()}/jobs/{job} && cat > {remote_root()}/jobs/{job}/job.json', input=json.dumps(spec))
    if snapshot is not None:
        ssh(f'cat > {remote_root()}/jobs/{job}/inputs.json', input=json.dumps(snapshot))
    ssh(f'cd {remote_root()}/jobs/{job} && nohup {remote_root()}/runtime/envs/ego-main/bin/python {remote_root()}/code/scripts/remote_compute_exec.py '
        f'job.json > exec.log 2>&1 &')
    while True:
        time.sleep(poll_s)
        out = ssh(f'cat {remote_root()}/jobs/{job}/result.json 2>/dev/null', check=False)
        if out.strip():
            result = json.loads(out)
            break
    local_base = data_root.layer('experiments') / ('remote-dev' if dev else 'remote-runs') / job   # staging
    pulled, bad = 0, []
    if result['written']:
        # one package back (same transfer rule): the remote tars the files this run wrote, we fetch it, check the
        # package and every file against its sha256, and unpack add-only into the staging folder
        import tarfile
        names = json.dumps([f['rel'] for f in result['written']])
        rpkg = f'{remote_root()}/jobs/{job}/result.tar'
        packer = ('import json,sys,tarfile\n'
                  't = tarfile.open(sys.argv[1], "w")\n'
                  'for n in json.load(sys.stdin):\n'
                  '    t.add(n)\n'
                  't.close()\n')
        ssh(f'cat > {remote_root()}/tools/pack_result.py', input=packer)
        ssh(f"cd {result['segDir']} && python3 {remote_root()}/tools/pack_result.py {rpkg}", input=names)
        rsha = ssh(f'sha256sum {rpkg}').split()[0]
        lpkg = data_root.layer('tmp') / 'remote-packages' / f'{job}.tar'
        lpkg.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(6):
            try:
                scp_from(rpkg, lpkg)
                if sha256(lpkg) == rsha:
                    break
            except RuntimeError:
                pass
            time.sleep(10 * (attempt + 1))
        else:
            raise RuntimeError(f'result package of {job} did not arrive intact')
        with tarfile.open(lpkg) as tf:
            for f in result['written']:
                dst = local_base / f['rel']
                if dst.exists():
                    if sha256(dst) != f['sha256']:
                        bad.append(f['rel'] + ' (exists, different)')
                    continue
                member = tf.extractfile(f['rel'])
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmpf = dst.with_name(dst.name + '.remote-tmp')
                tmpf.write_bytes(member.read())
                if sha256(tmpf) != f['sha256']:
                    bad.append(f['rel'])
                    tmpf.unlink()
                    continue
                os.replace(tmpf, dst)
                pulled += f['bytes']
        lpkg.unlink()
        ssh(f'rm -f {rpkg}', check=False)
    scp_from(f'{remote_root()}/jobs/{job}/exec.log', data_root.layer('logs') / 'remote' / f'{job}.exec.log')
    published = None
    if not dev and not stage_only and result['status'] == 'complete' and not bad:
        published = publish(seg, local_base, result['written'], target=publish_to)
    # staged runs are published later with publish(seg, staging dir, written) -- keep the file list next to them
    (local_base / 'remote-written.json').write_text(json.dumps(result['written'], indent=1), encoding='utf-8')         if local_base.is_dir() else None
    receipt = dict(schema='ego-remote-receipt-v1', job=job, seg=seg, node=node, gpu=gpu, dev=dev, release=rel['releaseId'],
                   published=published,
                   status=result['status'], error=result['error'], remoteSeconds=result['seconds'],
                   wallSeconds=round(time.perf_counter() - t0, 1), files=len(result['written']), bytesPulled=pulled,
                   badFiles=bad, localDir=str(local_base), report=result.get('report'))
    out = data_root.layer('logs') / 'remote' / f'{job}.json'
    out.write_text(json.dumps(receipt, indent=1, default=str), encoding='utf-8')
    _save_cache()
    return receipt




def code_key():
    """Fingerprint the reference check is valid for: the 02 and 03 code fingerprints (configs/remote-release.json
    nodes.*.codeSha). A page asset or another node changing does not invalidate an accepted check."""
    nodes = current_release()['nodes']
    return f"02-{nodes['02']['codeSha']}_03-{nodes['03']['codeSha']}"


def accepted(release_id=None):
    p = data_root.layer('logs') / 'remote' / f'acceptance-{code_key()}.json'
    try:
        return json.loads(p.read_text(encoding='utf-8')).get('pass') is True
    except (OSError, ValueError):
        return False


def _local_reference(node, code_sha):
    """The local reference run of the reference segment for this code fingerprint, made now if missing: 02 in
    development mode (nothing published) with this machine's envs, 03 rows through the same entry the runner uses."""
    ref = data_root.layer('experiments') / 'remote-reference'
    meta_path = ref / 'reference.json'
    try:
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        meta = {}
    hit = meta.get(node)
    if hit and hit.get('codeSha') == code_sha and Path(hit['path']).exists():
        return Path(hit['path'])
    py = data_root.env_python('ego-main')
    env = data_root.env_subprocess_env(py, data_root.child_env())
    helper = ROOT / 'scripts' / 'remote_reference_local.py'
    out = ref / f'{node}-local-{code_sha}'
    r = subprocess.run([str(py), '-X', 'utf8', str(helper), node, reference_segment(), str(out)], env=env,
                       capture_output=True, text=True, encoding='utf-8', errors='replace')
    if r.returncode:
        raise RuntimeError(f'local reference run for {node} failed: {r.stdout[-400:]} {r.stderr[-600:]}')
    meta[node] = dict(codeSha=code_sha, path=str(out), made=time.strftime('%Y-%m-%d %H:%M:%S'))
    meta_path.write_text(json.dumps(meta, indent=1), encoding='utf-8')
    return out


def acceptance(gpu=None):
    """Reference-segment check (docs/remote.md): remote and local runs of the SAME code (02 / 03 fingerprints) on the
    reference segment must agree within the agreed limits. The local side is made in development mode when the
    fingerprint has no local run yet -- never the published (possibly older) version. Writes
    logs/remote/acceptance-<code key>.json; returns it."""
    import shutil
    import remote_acceptance as ra
    rel = current_release()
    key = code_key()
    push(inputs(reference_segment(), '02'), f'inputs {reference_segment()}')
    ssh(f'mkdir -p {remote_root()}/offline/acceptance && if [ -d {remote_root()}/dev-out/{reference_segment()} ]; then '
        f'mv {remote_root()}/dev-out/{reference_segment()} {remote_root()}/offline/acceptance/{reference_segment()}-$(date +%Y%m%d-%H%M%S); fi')
    r02 = run(reference_segment(), '02', dev=True, gpu=gpu)
    r03 = run(reference_segment(), '03', dev=True, gpu=gpu)
    remote02 = data_root.layer('experiments') / 'remote-reference' / f'dev02-remote-{key}' / reference_segment()
    shutil.copytree(r02['localDir'], remote02, dirs_exist_ok=True)
    out = dict(codeKey=key, release=rel['releaseId'], time=time.strftime('%Y-%m-%d %H:%M:%S'),
               jobs=[r02['job'], r03['job']], remoteSeconds={'02': r02['remoteSeconds'], '03': r03['remoteSeconds']})
    try:
        local02 = _local_reference('02', rel['nodes']['02']['codeSha'])
        out['local02'] = str(local02)
        out['02'] = ra.check_02(local02, remote02.parent)
    except Exception as e:  # noqa: BLE001
        out['02'] = dict(pass_=False, fails=[f'{type(e).__name__}: {e}'])
    try:
        local03 = _local_reference('03', rel['nodes']['03']['codeSha'])
        out['local03'] = str(local03)
        rows_local = json.loads(Path(local03).read_text(encoding='utf-8'))['rows']
        rows_remote = json.loads((Path(r03['localDir']) / 'remote-03-human_emf_tip_ik.json').read_text(encoding='utf-8'))['frames']
        out['03'] = ra.check_03(rows_local, rows_remote)
    except Exception as e:  # noqa: BLE001
        out['03'] = dict(pass_=False, fails=[f'{type(e).__name__}: {e}'])
    out['pass'] = bool(out['02'].get('pass', out['02'].get('pass_'))) and bool(out['03'].get('pass_'))
    (data_root.layer('logs') / 'remote' / f'acceptance-{key}.json').write_text(json.dumps(out, indent=1, default=str),
                                                                          encoding='utf-8')
    return out


def batch(segs, node, *, dev=False, max_gpus=None, skip_current=True, stage_only=False):
    """Send many segments to the remote: upload each package (content-addressed), then run them on the idle GPUs, one
    package per GPU at a time, several GPUs in parallel. Segments whose default methods are already current are
    skipped. Returns the receipts."""
    import queue
    import threading
    todo, skipped = [], []
    for seg in segs:
        if skip_current and not dev and not needs(seg, node):
            skipped.append(seg)
        else:
            todo.append(seg)
    t0 = time.perf_counter()
    rel = current_release()['releaseId']
    if not dev and todo and not accepted():
        check = acceptance()
        if not check['pass']:
            raise RuntimeError(f'reference check failed for release {rel}: run this batch locally '
                               f"(logs/remote/acceptance-{rel}.json: 02 {check['02'].get('fails')}, 03 {check['03'].get('fails')})")
    for seg in todo:
        push(inputs(seg, node), f'inputs {seg}')
    gpus = idle_gpus()[:max_gpus] if max_gpus else idle_gpus()
    if not gpus:
        raise RuntimeError('no idle remote GPU')
    work = queue.Queue()
    for seg in todo:
        work.put(seg)
    receipts, lock = [], threading.Lock()

    def worker(g):
        while True:
            try:
                seg = work.get_nowait()
            except queue.Empty:
                return
            try:
                r = run(seg, node, dev=dev, gpu=g, stage_only=stage_only)   # g preferred; run() claims a card
            except Exception as e:  # noqa: BLE001 -- one failed package never stops the others
                r = dict(seg=seg, node=node, gpu=g, status='failed', error=f'{type(e).__name__}: {e}')
            with lock:
                receipts.append(r)
    threads = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    summary = dict(node=node, segments=len(segs), skipped=skipped, ran=len(todo), gpus=gpus,
                   wallSeconds=round(time.perf_counter() - t0, 1), receipts=receipts)
    out = data_root.layer('logs') / 'remote' / f"batch-{time.strftime('%Y%m%d-%H%M%S')}-{node}.json"
    out.write_text(json.dumps(summary, indent=1, default=str), encoding='utf-8')
    return summary


AUTO_NODES = ('02', '03')     # nodes allowed in 'auto' (04 B/C join after their remote checks pass, docs/remote.md)


def decide(node, target='auto'):
    """Capture distributions default to local execution. Explicit remote dispatch requires a configured profile."""
    if target == 'local' or os.environ.get('EGO_DEV') == '1':
        return 'local', '本地调试' if os.environ.get('EGO_DEV') == '1' else '选择了本地'
    if target == 'auto':
        return 'local', '采集版默认本机计算'
    if node not in AUTO_NODES:
        return 'local', f'节点 {node} 只在本地运行'
    if target == 'remote':
        return 'remote', None
    raise ValueError(f'Unknown execution location: {target}')


def log_fallback(seg, node, reason):
    p = data_root.layer('logs') / 'remote' / 'fallbacks.jsonl'
    with p.open('a', encoding='utf-8') as f:
        f.write(json.dumps(dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), seg=seg, node=node, reason=reason),
                           ensure_ascii=False) + chr(10))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'inputs':
        node = sys.argv[sys.argv.index('--node') + 1] if '--node' in sys.argv else '02'
        ins = inputs(sys.argv[2], node)
        size = sum(Path(v[0]).stat().st_size for v in ins.values())
        print(len(ins), 'files', round(size / 2 ** 20, 1), 'MB')
        for k in list(ins)[:15]:
            print('  ', ins[k][2], k)
    elif cmd == 'gpus':
        print('idle remote GPUs:', idle_gpus())
    elif cmd == 'push-models':
        print(json.dumps(push_models_cache(), indent=1))
    elif cmd == 'push-code':
        print(json.dumps(push_code(), indent=1))
    elif cmd == 'push-inputs':
        node = sys.argv[sys.argv.index('--node') + 1] if '--node' in sys.argv else '02'
        print(json.dumps(push(inputs(sys.argv[2], node), f'inputs {sys.argv[2]}'), indent=1))
    elif cmd == 'seg02':                # 8796 batch child ('发到远端'): same report line as the local child
        seg, methods = sys.argv[2], [a for a in sys.argv[3:] if not a.startswith('--')]
        rel = current_release()['releaseId']
        if not accepted() and not acceptance()['pass']:
            print('SEG02-REPORT ' + json.dumps(dict(methods={m: dict(status='failed', message='远端参考片段校验未通过，请改在本机计算') for m in methods})), flush=True)
            sys.exit(0)
        push(inputs(seg, '02'), f'inputs {seg}')
        r = run(seg, '02', methods=methods)
        rep = r.get('report') or dict(methods={m: dict(status='failed', message=r.get('error')) for m in methods})
        refused = (r.get('published') or {}).get('refused') or {}
        for name, problems in refused.items():
            for m, row in rep.get('methods', {}).items():
                if row.get('pointer') and name in str(row.get('pointer')):
                    row.update(status='failed', message='远端结果未通过发布检查：' + '；'.join(problems))
        rep['remote'] = {k: r.get(k) for k in ('job', 'gpu', 'remoteSeconds', 'wallSeconds', 'bytesPulled', 'release')}
        print('SEG02-REPORT ' + json.dumps(rep, default=str), flush=True)
    elif cmd == 'perception03':         # 8796 batch child for 03 ('发到远端'): same report line as the local child
        seg, method = sys.argv[2], sys.argv[3]
        rel = current_release()['releaseId']
        if not accepted() and not acceptance()['pass']:
            print('PERCEPTION-REPORT ' + json.dumps(dict(status='failed', reason='远端参考片段校验未通过，请改在本机计算', warnings=[])), flush=True)
            sys.exit(0)
        push(inputs(seg, '03'), f'inputs {seg}')
        r = run(seg, '03', methods=[method])
        payload = next((x for x in (r.get('report') or {}).get('payloads', []) if x.get('method') == method), {})
        status = payload.get('status') or ('failed' if r.get('status') != 'complete' else 'complete')
        reason = payload.get('reason') or r.get('error')
        refused = (r.get('published') or {}).get('refused') or {}
        if refused:
            status, reason = 'failed', '远端结果未通过发布检查：' + '；'.join(p for v in refused.values() for p in v)
        print('PERCEPTION-REPORT ' + json.dumps(dict(status=status, reason=reason, warnings=[],
                                                     remote={k: r.get(k) for k in ('job', 'gpu', 'remoteSeconds', 'wallSeconds', 'bytesPulled')}),
                                                default=str), flush=True)
    elif cmd == 'decide':
        print(decide(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else 'auto'))
    elif cmd == 'acceptance':
        print(json.dumps(acceptance(), indent=1, default=str))
    elif cmd == 'batch':
        node = sys.argv[sys.argv.index('--node') + 1]
        segs = [a for a in sys.argv[2:] if a.startswith('seg-')]
        print(json.dumps(batch(segs, node, dev='--dev' in sys.argv), indent=1, default=str))
    elif cmd == 'run':
        node = sys.argv[sys.argv.index('--node') + 1]
        gpu = int(sys.argv[sys.argv.index('--gpu') + 1]) if '--gpu' in sys.argv else None
        print(json.dumps(run(sys.argv[2], node, dev='--dev' in sys.argv, gpu=gpu), indent=1, default=str))
