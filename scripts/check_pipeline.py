"""Validate the distributed release graph and descriptors without starting any service."""
import argparse
import json
from pathlib import Path, PurePosixPath

ACTIVE = frozenset({'01', '02', '03', '15', '06'})
PLACEHOLDER = frozenset({'04', '05'})
FIELDS = {'id', 'title', 'inputs', 'outputs', 'entry', 'env', 'defaultCompute',
          'remoteCapable', 'gpu', 'status'}
ENVS = {'ego-capture', 'ego-main', 'ego-gpu', 'ego-recon'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def relative(name):
    assert isinstance(name, str) and name, 'A relative path is required'
    path = PurePosixPath(name)
    assert not path.is_absolute() and ':' not in name and '\\' not in name and '..' not in path.parts, name
    return path


def check(repo):
    graph = read(repo / 'pipeline.json')
    release = read(repo / 'configs/remote-release.json')
    remote = release.get('dispatchPolicy', release.get('remoteDispatch', {}))
    published = release['nodes']
    expected = ACTIVE | PLACEHOLDER
    assert {item['id'] for item in graph['nodes']} == expected
    assert len(set(graph['presentationOrder'])) == len(expected)
    assert set(graph['presentationOrder']) == expected
    for link in graph['edges']:
        assert link['source'] in expected and link['target'] in expected
    for item in graph['nodes']:
        node = read(repo / relative(item['descriptor']))
        name = item['id']
        assert FIELDS <= node.keys(), (name, sorted(FIELDS - node.keys()))
        assert node['id'] == name
        assert isinstance(node['gpu']['required'], bool) and node['gpu']['minMemGB'] >= 0
        assert node['status'] == item['status'] == ('active' if name in ACTIVE else 'placeholder')
        for entry in node['inputs'] + node['outputs']:
            relative(entry['relpath'])
            if entry.get('from') is not None:
                assert entry['from'] in expected
        if name in PLACEHOLDER:
            assert node['entry'] is None and not node['remoteCapable']
            assert {raw.name for raw in (repo / Path(item['descriptor']).parent).iterdir()} == {'README.md', 'node.json'}
            continue
        assert (repo / relative(node['entry'])).is_file()
        assert node['env'] in ENVS
        fallback = bool(published.get(name, {}).get('remoteCapable', name in ('02', '03')))
        value = remote.get(name, fallback)
        capability = value.get('remoteCapable') if isinstance(value, dict) else value
        assert node['remoteCapable'] is capability, (name, node['remoteCapable'], capability)
        assert not capability or published.get(name, {}).get('methods'), name
        assert node['defaultCompute'] == 'local'
    options = read(repo / 'nodes/15/node.json')['source']
    assert set(options['options']) == {'06-model', '15-output'}
    assert options['default'] == '15-output'
    assert '06' in options['options']['06-model']['requires']
    relative(options['options']['15-output']['relpath'])
    return len(expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', nargs='?', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(f'{check(args.repo)} node descriptors checked')


if __name__ == '__main__':
    main()
