"""Build the code fingerprint from the exported 01 support and 02/03 worker set."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs' / 'remote-release.json'
COMPUTE = 'outputs/toporetarget-human-pilot-20261026/viewer/compute'
SERVICE = 'outputs/toporetarget-human-pilot-20261026/viewer/local-service'
SEARCH = ['', 'scripts', 'code', COMPUTE, SERVICE]
PATHS = ('common/data_root.py', 'common/__init__.py', 'scripts/data_root.py',
         'scripts/remote_compute_exec.py', '_remote_hook/sitecustomize.py',
         'configs/envs.json', 'outputs/toporetarget-human-pilot-20261026/viewer/workflow-methods.json',
         'outputs/toporetarget-human-pilot-20261026/viewer/object-priors.js')

SCRIPT_LITERAL = re.compile(r"['\"]([A-Za-z0-9_\-]+\.py)['\"]")


def module_file(name):
    parts = name.split('.')
    for base in SEARCH:
        for cand in (ROOT / base / Path(*parts)).with_suffix('.py'), ROOT / base / Path(*parts) / '__init__.py':
            if cand.is_file():
                return cand
    return None


def imports_of(path):
    try:
        tree = ast.parse(path.read_text(encoding='utf-8', errors='replace'))
    except SyntaxError:
        return set(), set(), set()
    mods, rel_files = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            mods.add(node.module)
            mods |= {f'{node.module}.{a.name}' for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level > 0:          # relative: from . import x / from .m import y
            base = path.parent
            for _ in range(node.level - 1):
                base = base.parent
            stem = base / Path(*node.module.split('.')) if node.module else base
            for cand in [stem.with_suffix('.py'), stem / '__init__.py'] + [stem / f'{a.name}.py' for a in node.names]:
                if cand.is_file():
                    rel_files.add(cand)
    scripts = set(SCRIPT_LITERAL.findall(path.read_text(encoding='utf-8', errors='replace')))
    return mods, scripts, rel_files


def closure(entries):
    todo = [ROOT / e for e in entries if (ROOT / e).is_file()]
    seen, third = set(), set()
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        mods, scripts, rel_files = imports_of(f)
        todo += [r for r in rel_files if r not in seen]
        if f.name != '__init__.py' and (f.parent / '__init__.py').is_file() and (f.parent / '__init__.py') not in seen:
            todo.append(f.parent / '__init__.py')      # the package a module lives in
        for m in mods:
            mf = module_file(m)
            if mf and mf not in seen:
                todo.append(mf)
            top = m.split('.')[0]
            if (ROOT / 'third_party' / top).exists():
                third.add(top)
        for s in scripts:
            for base in (f.parent, ROOT / COMPUTE, ROOT / 'scripts'):
                if (base / s).is_file() and (base / s) not in seen:
                    todo.append(base / s)
                    break
    return seen, third


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build():
    doc = json.loads(CONFIG.read_text(encoding='utf-8'))
    files = {p for name in PATHS if (p := ROOT / name).is_file()}
    methods = ROOT / 'outputs/toporetarget-human-pilot-20261026/viewer/workflow-methods'
    files.update(path for path in methods.glob('*.json') if path.is_file())
    for node, spec in doc['nodes'].items():
        missing = [entry for entry in spec['entries'] if not (ROOT / entry).is_file()]
        if missing:
            raise FileNotFoundError(f"{node} release entrypoints missing: {missing}")
        own, _ = closure(spec['entries'])
        files.update(own)
        own_hashes = {p.relative_to(ROOT).as_posix(): sha(p) for p in own}
        spec['files'] = len(own_hashes)
        spec['codeSha'] = hashlib.sha256(json.dumps(own_hashes, sort_keys=True).encode()).hexdigest()[:16]
    doc['files'] = {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(files)}
    doc['releaseId'] = hashlib.sha256(json.dumps(doc['files'], sort_keys=True).encode()).hexdigest()[:16]
    return doc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args(argv)
    doc = build()
    if args.check:
        current = json.loads(CONFIG.read_text(encoding='utf-8'))
        if doc != current:
            print('Release changed. Rebuild with python scripts/remote_release.py.', file=sys.stderr)
            return 1
    else:
        CONFIG.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + chr(10), encoding='utf-8')
    print(f"release {doc['releaseId']} {len(doc['files'])} files")
    return 0


if __name__ == '__main__':
    sys.exit(main())
