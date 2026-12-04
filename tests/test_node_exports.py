"""Synthetic checks of the exported workflow node contract."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
VIEWER = ROOT / 'outputs' / 'toporetarget-human-pilot-20261026' / 'viewer'
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'code'), str(VIEWER / 'compute')]


def test_node_descriptors():
    for key in ('01', '02', '03', '15', '06'):
        path = ROOT / 'nodes' / key / 'node.json'
        cfg = json.loads(path.read_text(encoding='utf8'))
        assert cfg['id'] == key and cfg['status'] == 'active'
        assert (ROOT / cfg['entry']).is_file()
        assert all(not Path(port['relpath']).is_absolute() for port in cfg['outputs'])
    model = json.loads((ROOT / 'nodes/15/node.json').read_text(encoding='utf8'))
    assert set(model['source']['options']) == {'06-model', '15-output'}
    assert model['source']['default'] == '15-output'


@pytest.fixture
def model_node(tmp_path, monkeypatch):
    import s015_object_model as module
    monkeypatch.setattr(module._data_root, 'code_root', lambda: ROOT)
    monkeypatch.setattr(module._data_root, 'viewer_data', lambda: tmp_path)
    monkeypatch.setattr(module, '_recording_choices', lambda recording: (
        tmp_path / 'recording-choices.json', {'recording': recording}))
    return module


def test_missing_default_reconstruction_does_not_select_library_hint(model_node, monkeypatch):
    hint = {'source': 'recording_target', 'resolvedFrom': 'recording_target', 'modelId': 'object-example'}
    monkeypatch.setattr(model_node, 'resolved', lambda _: (hint, 'hint-hash', SimpleNamespace(recording_id='example')))
    manifest = model_node.resolve('test-clip')
    assert manifest['status'] == 'missing'
    assert manifest['sourceMode'] == '15-output'
    assert manifest['selection'] is None
    assert model_node.resolve('test-clip', model_source='06-model')['selection'] == hint


def test_reconstruction_can_be_reselected_after_using_library(model_node, tmp_path, monkeypatch):
    seg, model_id = 'test-clip', 'rec-example-87e50a27f129'
    relative = '40182a2ba4873270'
    descriptor_path = tmp_path / 'computed' / seg / '015-reconstruct' / '87e50a27f1298800' / 'model' / relative / 'descriptor.json'
    descriptor_path.parent.mkdir(parents=True)
    descriptor_path.write_text(json.dumps({'objectId': model_id}), encoding='utf8')
    reconstructed = {'source': 'reconstruction', 'resolvedFrom': 'segment_override', 'modelId': model_id,
                     'location': 'segment', 'descriptorUrl': model_node.logical_url(model_id, relative),
                     'descriptorSha256': hashlib.sha256(descriptor_path.read_bytes()).hexdigest()}
    recording = SimpleNamespace(recording_id='example')
    monkeypatch.setattr(model_node, 'resolved', lambda _: (reconstructed, 'reconstruction-hash', recording))
    receipt = model_node.resolve(seg, model_source='15-output', register_reconstruction=True)
    assert receipt['selection'] == reconstructed
    assert model_node.descriptor_path(reconstructed['descriptorUrl']) == descriptor_path

    library = {'source': 'library', 'resolvedFrom': 'segment_override', 'modelId': 'library-object'}
    monkeypatch.setattr(model_node, 'resolved', lambda _: (library, 'library-hash', recording))
    assert model_node.resolve(seg, model_source='06-model')['selection'] == library
    assert model_node.resolve(seg, model_source='15-output')['modelHash'] == 'reconstruction-hash'

    descriptor_path.write_text(json.dumps({'objectId': 'different-object'}), encoding='utf8')
    assert model_node.resolve(seg, model_source='15-output')['status'] == 'missing'


def test_exported_fabrik_preserves_lengths():
    import numpy as np
    from workflow_hand_ik import fabrik
    original = np.array([[0., 0., 0.], [0.02, 0., 0.], [0.04, 0., 0.]])
    points, _ = fabrik(original, np.array([0.025, 0.02, 0.]))
    assert np.allclose(np.linalg.norm(np.diff(points, axis=0), axis=1), [0.02, 0.02], atol=1e-8)



def test_portable_node_digest_does_not_depend_on_bundle_layout(tmp_path):
    from portable_worker import portable_sha
    a, b = tmp_path/'capture', tmp_path/'worker'
    a.mkdir(); b.mkdir()
    (a/'solver.py').write_bytes(b'import helper\r\n')
    (b/'entry.py').write_bytes(b'import helper\n')
    for d in (a,b):
        (d/'helper.py').write_bytes(b'x=1\n')
    (b/'capture-config.json').write_text('{}')
    names = ['solver.py','helper.py']
    edges = [('solver.py','import','helper.py')]
    h = portable_sha(names,a,edges,['solver.py'])
    assert h == portable_sha(names,b,edges,['solver.py'],{'solver.py':'entry.py'})
    (b/'helper.py').write_bytes(b'x=2\n')
    assert h != portable_sha(names,b,edges,['solver.py'],{'solver.py':'entry.py'})
    with pytest.raises(ValueError,match='Non-code'):
        portable_sha(names+['capture-config.json'],b,edges,['solver.py'],{'solver.py':'entry.py'})
