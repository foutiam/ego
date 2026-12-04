"""Inventory an integration release without publishing it. Python stdlib, CPU only.

import is a syntactic edge. Child-script references are separate from imports. A cold import probe may add evidence
for an edge but cannot prove an unexercised solver branch is unused. A frozen worker list is an integration input.
"""
import ast
from collections import defaultdict, deque
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe_name(s):
    p = PurePosixPath(s)
    if p.is_absolute() or not s or any(x in s for x in ('\\', ':')) or '..' in p.parts:
        raise ValueError(f'Invalid release member: {s}')
    return p


def portable_sha(paths, root, edges, entries, locations=None):
    """V1: names and content of code, executable dependency edges and entry points only. UTF-8 LF for text."""
    files = []
    locations = locations or {}
    for rel in sorted(set(paths)):
        safe_name(rel)
        if Path(rel).suffix not in ('.py', '.sh', '.cpp', '.cu', '.h', '.hpp'):
            raise ValueError(f'Non-code item in computation closure: {rel}')
        physical = (root / safe_name(locations.get(rel, rel))).resolve()
        if not physical.is_relative_to(root.resolve()):
            raise ValueError(f'Code location outside package: {rel}')
        b = physical.read_bytes()
        if rel.endswith(('.py', '.sh', '.cpp', '.cu', '.h', '.hpp')):
            b = b.replace(b'\r\n', b'\n')
        files.append([rel, hashlib.sha256(b).hexdigest()])
    value = ['ego-node-code-v1', sorted(set(entries)), files, sorted({tuple(e) for e in edges})]
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def consume_frozen(source, dest, spec):
    if spec.get('status') != 'frozen' or spec.get('schema') != 'ego-portable-worker-v1':
        raise ValueError('Worker export needs the integration-approved frozen portable manifest.')
    if dest.exists() and any(dest.iterdir()):
        raise ValueError('Use an empty worker output directory.')
    approved = spec['files']
    for name, expected in approved.items():
        rel = safe_name(name)
        p = (source/rel).resolve()
        if (not p.is_relative_to(source.resolve()) or not p.is_file() or digest(p) != expected):
            raise ValueError(f'Source file differs: {name}')
        if (name.startswith(('web/', 'code/ego_capture/', 'docs/handoff/', 'scripts/e1/', 'sharpa/'))
                or '/local-service/' in name or p.suffix.lower() in ('.bat','.ps1','.cmd','.pem','.key')
                or p.name in ('capture_config.json','data-layout.json','clip-catalog.json','server-execution.json','api-config.js')):
            raise ValueError(f'Excluded worker file: {name}')
    if not spec.get('nodes') or not approved:
        raise ValueError('Empty portable manifest')
    for node, contract in spec['nodes'].items():
        members = set(contract['files'])
        locations = contract.get('locations', {})
        physical = {locations.get(name, name) for name in members}
        if (not locations.keys() <= members or len(physical) != len(members) or not physical <= approved.keys()
                or not set(contract['entries']) <= members):
            raise ValueError(f'Invalid membership: {node}')
        edges = [tuple(e) for e in contract['edges']]
        if any(len(e)!=3 or e[0] not in members or e[2] not in members for e in edges):
            raise ValueError(f'Invalid code dependency edge: {node}')
        reachable = set(contract['entries'])
        frontier = list(reachable)
        adjacency = defaultdict(set)
        for caller, kind, callee in edges:
            adjacency[caller].add(callee)
        while frontier:
            for target in adjacency[frontier.pop()] - reachable:
                reachable.add(target)
                frontier.append(target)
        if not reachable or reachable != members:
            raise ValueError(f'Disconnected node closure: {node}')
        if any(Path(f).suffix not in ('.py','.sh','.cpp','.cu','.h','.hpp') for f in members):
            raise ValueError(f'Non-code item in node fingerprint: {node}')
        if portable_sha(members,source,edges,contract['entries'],locations) != contract['codeSha']:
            raise ValueError(f'Node fingerprint differs: {node}')
    for name in sorted(approved):
        to = dest / name
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source/name, to)
        if digest(to) != approved[name]:
            raise ValueError(f'Worker copy differs: {name}')
    dest.mkdir(exist_ok=True,parents=True)
    (dest/'portable-worker.json').write_text(json.dumps(spec,indent=2)+'\n',encoding='utf8')


def inventory(source, release, observed=None):
    files = set(release['files'])
    drift = [f for f in sorted(files) if not (source/safe_name(f)).is_file() or digest(source/f) != release['files'][f]]
    if drift:
        raise ValueError('Release source hash mismatch: '+', '.join(drift[:10]))
    viewer = 'outputs/toporetarget-human-pilot-20261026/viewer'
    bases = ['scripts','code',viewer+'/compute',viewer+'/local-service',viewer,'']
    by_name = defaultdict(list)
    for fn in sorted(files):
        by_name[Path(fn).name].append(fn)
    graph = defaultdict(set)
    incoming = defaultdict(set)

    def edge(src, target, kind, line):
        if target in files and src != target:
            item=(target,kind,line)
            graph[src].add(item)
            incoming[target].add((src,kind,line))

    def resolve(name):
        if name:
            for base in bases:
                path='/'.join(x for x in (base,name.replace('.','/')) if x)
                for f in (path+'.py',path+'/__init__.py'):
                    if f in files:
                        return f
        return None

    for f in sorted(x for x in files if x.endswith('.py')):
        raw = (source/f).read_text(encoding='utf-8-sig')
        tree = ast.parse(raw,filename=f)
        parent = PurePosixPath(f).parent
        if not f.endswith('/__init__.py'):
            edge(f,str(parent/'__init__.py'),'package',0)
        for n in ast.walk(tree):
            if isinstance(n,ast.Import):
                for a in n.names:
                    edge(f,resolve(a.name),'import',n.lineno)
            elif isinstance(n,ast.ImportFrom):
                if n.level:
                    path = parent
                    for _ in range(n.level-1):
                        path=path.parent
                    if n.module:
                        path=path.joinpath(*n.module.split('.'))
                    for cand in [path]+[path/a.name for a in n.names]:
                        for t in (str(cand)+'.py',str(cand/'__init__.py')):
                            edge(f,t,'from',n.lineno)
                else:
                    edge(f,resolve(n.module),'from',n.lineno)
                    for a in n.names:
                        edge(f,resolve((n.module or '')+'.'+a.name),'from',n.lineno)
            elif isinstance(n,ast.Call) and n.args and isinstance(n.args[0],ast.Constant) and isinstance(n.args[0].value,str):
                if (isinstance(n.func,ast.Attribute) and n.func.attr=='import_module') or (isinstance(n.func,ast.Name) and n.func.id=='__import__'):
                    edge(f,resolve(n.args[0].value),'dynamic-import',n.lineno)
            elif isinstance(n,ast.Constant) and isinstance(n.value,str) and re.fullmatch(r'[A-Za-z0-9_-]+\.py',n.value):
                for base in (str(parent),viewer+'/compute','scripts'):
                    t=base+'/'+n.value
                    if t in files:
                        edge(f,t,'script-literal',n.lineno)
                        break

    def paths(entries, literals):
        found={entry:[] for entry in entries}
        q=deque(sorted(entries))
        while q:
            src=q.popleft()
            for target,kind,line in sorted(graph[src]):
                if target not in found and (literals or kind!='script-literal'):
                    found[target]=found[src]+[[src,kind,line,target]]
                    q.append(target)
        return found

    obs=observed or {}
    seen={k:set(v.get('files',[])) for k,v in obs.items()}
    entries={n:s['entries'] for n,s in release['nodes'].items()}
    reach={n:paths(entries[n],False) for n in ('02','03')}
    possible={n:paths(entries[n],True) for n in entries}
    rows=[]
    for f in sorted(files):
        actual=[n for n in ('02','03') if f in seen.get(n,set())]
        stat=[n for n in reach if f in reach[n]]
        potential=[n for n in possible if f in possible[n]]
        paths_to={n:(reach[n].get(f) if f in reach[n] else possible[n].get(f)) for n in ('02','03') if f in possible[n]}
        if actual:
            cls='A-observed'
            why='本机无算力入口探针实测加载；不证明每条轨迹都用到。'
        elif stat:
            cls='conditional-import'
            why='02/03 源码中可沿 import 到达；函数内、可选依赖或尚未执行的路径，不能认作 016 已加载。'
        elif any(n in ('02','03') for n in potential):
            cls='B-script-reference'
            why='通过脚本名字字符串到达；可能是独立进程，也可能只是可选工具，需冻结前验证。'
        else:
            cls='B-packaged'
            why='由其他节点的导入闭包收进：'+','.join(potential) if potential else '源清单的显式附加资源或整目录扫描；不是 Python import。'
        if not f.endswith('.py'):
            if any(s in f for s in ('capture_config.json','configs/data-layout.json','clip-catalog.json','runtime/models/models.json')):
                why='本机配置或片段/模型目录。随 016 包计哈希；便携代码指纹排除，部署时独立提供。'
            else:
                why='清单附带的注册表、配置、资产、环境或其他非 Python 文件；运行所需资源另核对，不能按 import 证明无用。'
        capture=f.startswith('code/ego_capture/')
        callers=sorted(incoming[f])
        if capture and not paths_to:
            paths_to.update({n:possible[n][f] for n in potential[:1]})
        rows.append(dict(path=f,sha256=release['files'][f],category=cls,reason=why,observedNodes=actual,
                         staticImportNodes=stat,packagingNodes=potential,paths=paths_to,
                         captureModule=capture,importedBy=[list(e) for e in callers if e[1]!='script-literal'],
                         namedBy=[list(e) for e in callers if e[1]=='script-literal']))
    return dict(schema='ego-worker-inventory-v1',status='draft',sourceRelease=release['releaseId'],nodes=entries,
                probe=obs,files=rows)
