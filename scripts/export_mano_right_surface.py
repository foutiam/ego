"""Export the official MANO right-hand template mesh (v_template, f) from src/mano_v1_2/models/MANO_RIGHT.pkl with a
restricted unpickler, and compare it with the left model (user-approved 2026-11-30, plan a).

Run isolated: python -I scripts/export_mano_right_surface.py
  - find_class allows only what numpy needs to rebuild arrays; every chumpy / scipy class becomes an inert placeholder
    (its state is kept as plain data, nothing is executed); any other class is refused;
  - only v_template and f are used (plus kintree_table / weights for the comparison); shapedirs / posedirs are never read;
  - no project module is imported.
Writes outputs/toporetarget-human-pilot-20261026/viewer/hand03-mano-right-template.json and prints the comparison.
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

VERSION = 'export-mano-right-20261130'
ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / 'src/mano_v1_2/models'
OUT = ROOT / 'outputs/toporetarget-human-pilot-20261026/viewer/hand03-mano-right-template.json'

NUMPY_ALLOWED = {('numpy.core.multiarray', '_reconstruct'), ('numpy.core.multiarray', 'scalar'),
                 ('numpy', 'ndarray'), ('numpy', 'dtype'), ('numpy._core.multiarray', '_reconstruct'),
                 ('numpy._core.multiarray', 'scalar')}
PLACEHOLDER_MODULES = ('chumpy', 'scipy')
# Python 2 builtins the MANO pickles use for plain data; copy_reg._reconstructor only does object.__new__(cls) for the
# inert placeholders (the class it receives is always a placeholder or object).
BUILTINS = {('__builtin__', 'set'): set, ('__builtin__', 'frozenset'): frozenset, ('__builtin__', 'object'): object}


class Inert:
    """Stands in for a chumpy / scipy object: keeps its pickled state as data, runs nothing."""
    def __init__(self, *args, **kwargs):
        self.args = args

    def __setstate__(self, state):
        self.state = state

    @classmethod
    def _reconstruct(cls, *args, **kwargs):          # copyreg-style callables are not used for these classes
        return cls()


def _reconstructor(cls, base, state):
    if not (isinstance(cls, type) and (issubclass(cls, Inert) or cls is object)):
        raise pickle.UnpicklingError(f'refused reconstruction of {cls!r}')
    return Inert()


class Restricted(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in NUMPY_ALLOWED:
            return super().find_class(module, name)
        if (module, name) in BUILTINS:
            return BUILTINS[(module, name)]
        if (module, name) in (('copy_reg', '_reconstructor'), ('copyreg', '_reconstructor')):
            return _reconstructor
        if module.split('.')[0] in PLACEHOLDER_MODULES:
            return type(f'Inert_{name}', (Inert,), {})
        raise pickle.UnpicklingError(f'refused class {module}.{name}')


def load(path):
    with open(path, 'rb') as stream:
        return Restricted(stream, encoding='latin1').load()


def array(value):
    if isinstance(value, np.ndarray):
        return value
    raise TypeError(f'not a plain array: {type(value).__name__}')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    left_path, right_path = MODELS / 'MANO_LEFT.pkl', MODELS / 'MANO_RIGHT.pkl'
    left, right = load(left_path), load(right_path)
    vl, vr = array(left['v_template']).astype(float), array(right['v_template']).astype(float)
    fl, fr = array(left['f']).astype(np.int64), array(right['f']).astype(np.int64)
    mirrored = vl * np.array([-1., 1., 1.])
    flipped = fl[:, [0, 2, 1]]
    same_order = fl.shape == fr.shape and bool(np.array_equal(fl, fr))
    same_flipped = fl.shape == fr.shape and bool(np.array_equal(flipped, fr))
    same_set = fl.shape == fr.shape and sorted(map(tuple, np.sort(fl, 1))) == sorted(map(tuple, np.sort(fr, 1)))
    report = dict(
        vertices=dict(left=len(vl), right=len(vr)), faces=dict(left=len(fl), right=len(fr)),
        facesIdentical=same_order, facesWindingFlipped=same_flipped, sameVertexTriplets=same_set,
        rightEqualsLeftXNegatedMaxAbsM=float(np.abs(vr - mirrored).max()) if vl.shape == vr.shape else None,
        rightEqualsLeftMaxAbsM=float(np.abs(vr - vl).max()) if vl.shape == vr.shape else None)
    if 'kintree_table' in left and 'kintree_table' in right:
        report['kintreeIdentical'] = bool(np.array_equal(array(left['kintree_table']), array(right['kintree_table'])))
    if 'weights' in left and 'weights' in right:
        try:
            report['skinWeightsMaxAbsDiff'] = float(np.abs(array(left['weights']) - array(right['weights'])).max())
        except TypeError:
            report['skinWeightsMaxAbsDiff'] = None
    out = dict(schema='ego-03-mano-template-v1', model='mano-right-v1.2', handSide='right', units='m',
               note='MANO RIGHT template (v_template, f) in the MANO model frame, exported with a restricted unpickler '
                    '(no chumpy / scipy code executed; shapedirs / posedirs not read).',
               source=dict(pkl=str(_data_root.rel(right_path, ROOT)).replace('\\', '/'), sha256=sha256(right_path),
                           leftPkl=str(_data_root.rel(left_path, ROOT)).replace('\\', '/'), leftSha256=sha256(left_path),
                           exporter='scripts/export_mano_right_surface.py', exporterVersion=VERSION),
               vertices=np.round(vr, 7).tolist(), faces=fr.tolist(), comparisonWithLeft=report)
    # faceFromLeft[i] = the right face with the same three vertices as left face i (winding reversed); fixed by the
    # geometry, used by the 01 mirror of touch maps and W (ego_capture.hand_mirror).
    key = {tuple(sorted(t)): i for i, t in enumerate(fr.tolist())}
    perm = [key[tuple(sorted(t))] for t in fl.tolist()]
    if sorted(perm) != list(range(len(fr))):
        raise SystemExit('left/right faces are not a permutation of each other')
    out['faceFromLeft'] = perm
    out['faceFromLeftSha256'] = hashlib.sha256(json.dumps(perm, separators=(',', ':')).encode()).hexdigest()
    out['vertexRule'] = 'right vertex i = left vertex i with x negated (MANO model frame); same index'
    out['faceRule'] = 'right face faceFromLeft[i] = left face i with its winding reversed'
    OUT.write_text(json.dumps(out, separators=(',', ':')), encoding='utf-8')
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    sys.exit(main())
