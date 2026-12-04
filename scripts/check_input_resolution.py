"""Read-only path check for the exported 01, 02, 03 and 1.5 manifests."""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / 'code'), str(ROOT / 'outputs/toporetarget-human-pilot-20261026/viewer/compute')]
import data_root  # noqa: E402

PAGE = ROOT / 'outputs' / 'toporetarget-human-pilot-20261026'
POINTERS = ['manifest-01-delivery.json', 'manifest-015-object-model.json', 'manifest-02-base-30hz.json',
            'manifest-03-human_emf_tip_ik-30hz.json', 'manifest-03-hand03_touch_fast-30hz.json']
SKIP_KEYS = ('rule', 'note', 'semantics', 'by', 'reason', 'message', 'description', 'source', 'label')


def computed():
    return data_root.viewer_data() / 'computed'


def resolve(text):
    s = str(text).replace('\\', '/')
    if s.startswith('viewer/'):
        return data_root.join(PAGE, s)
    if s.startswith(('outputs/', 'data/')) or (len(s) > 2 and s[1] == ':'):
        return data_root.resolve(s)
    return None


def walk(o, key=''):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from walk(v, k)
    elif isinstance(o, list):
        for v in o:
            yield from walk(v, key)
    elif isinstance(o, str) and not key.endswith(SKIP_KEYS) and ('/' in o or '\\' in o) and not o.startswith('http'):
        yield key, o


def walk_live(o, key=''):
    """walk(), skipping entries that declare themselves absent (status 'absent': 'it would be here if it existed',
    e.g. the 03 operator touch map) -- those paths are expected not to exist."""
    if isinstance(o, dict):
        if o.get('status') == 'absent':
            return
        for k, v in o.items():
            yield from walk_live(v, k)
    elif isinstance(o, list):
        for v in o:
            yield from walk_live(v, key)
    elif isinstance(o, str) and not key.endswith(SKIP_KEYS) and ('/' in o or chr(92) in o) and not o.startswith('http'):
        yield key, o


def links(seg):
    out = dict(checked=0, missing=[])
    for name in POINTERS:
        p = computed() / seg / name
        if not p.is_file():
            continue
        for key, value in walk(json.loads(p.read_text(encoding='utf-8'))):
            path = resolve(value)
            if path is None:
                continue
            out['checked'] += 1
            if not path.exists():
                out['missing'].append(f'{name}:{key}={value}')
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('segments', nargs='*')
    parser.add_argument('--json', type=Path)
    args = parser.parse_args(argv)
    catalog = computed()
    registered = sorted(p.name for p in catalog.glob('seg-*') if (p / 'manifest-01-delivery.json').is_file())
    segments = args.segments or registered
    invalid = [seg for seg in segments if seg not in registered]
    rows = {seg: links(seg) for seg in segments if seg in registered}
    report = dict(segments=rows, missingDeliveries=invalid)
    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    checked = sum(row['checked'] for row in rows.values())
    missing = sum(len(row['missing']) for row in rows.values())
    print(f'Input paths: {checked} checked, {missing} missing, {len(invalid)} missing deliveries')
    return 1 if invalid or missing else 0


if __name__ == '__main__':
    sys.exit(main())
