"""Canonical numerical recipes for stage06, separate from method aliases.

Source validation and numerical caching are different identities. An updated
display bundle must still validate, but its filename is not a physics input.
Historical artifacts never acquire this contract merely by being relabelled.
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSESSMENT_CODE = Path(__file__).with_name('completion_consistency.py')
MODULE_VERSION = 'canonical-stage06-v1'
CANONICAL_SOLVERS = ('R0', 'contact', 'cem')
PHYSICS_SOLVERS = ('R0', 'contact')
CORRECTION_PROFILES = ('fidelity', 'expanded')
PROPOSALS = ('none', 'local_proxy')
REFERENCE_POLICIES = ('observed_only', 'bounded_completion', 'sparse_anchors')
LEGACY_METHODS = {
    'r0': 'R0', 'contact': 'contact', 'cem': 'cem',
    'r3': 'contact', 'c1': 'contact', 'r3f': 'contact',
    'r4': 'contact', 'world_model': 'cem',
}
TRACE_ARRAYS = ('time_s', 'commanded_action', 'measured_q',
                'object_position_m', 'object_quaternion_wxyz',
                'tactile_normal_N', 'tactile_shear_N')


def _method(value):
    if not isinstance(value, str) or value.strip().lower() not in LEGACY_METHODS:
        raise ValueError('Unknown stage06 method: '+str(value))
    return LEGACY_METHODS[value.strip().lower()]


def normalize_selection(selection):
    """Upgrade legacy choices explicitly; preserve unrelated node choices."""
    if not isinstance(selection, dict):
        raise ValueError('Stage06 selection must be an object')
    result = copy.deepcopy(selection)
    original_physics = selection.get('physics', 'R0')
    original_improve = selection.get('improve', 'contact')
    result['physics'] = _method(original_physics)
    result['improve'] = _method(original_improve)
    if result['physics'] not in PHYSICS_SOLVERS:
        raise ValueError('Stage05 supports only R0 or contact; search belongs to stage06')
    aliases = {str(original_physics).strip().lower(), str(original_improve).strip().lower()}
    profile = selection.get('correctionProfile', 'expanded' if 'r4' in aliases else 'fidelity')
    proposal = 'local_proxy' if 'world_model' in aliases else selection.get('proposal', 'none')
    reference = 'bounded_completion' if 'c1' in aliases else selection.get('referencePolicy', 'bounded_completion')
    if profile not in CORRECTION_PROFILES:
        raise ValueError('Unknown correction profile')
    if proposal not in PROPOSALS:
        raise ValueError('Unknown physics proposal method')
    if reference not in REFERENCE_POLICIES:
        raise ValueError('Unknown physics reference policy')
    result.update(correctionProfile=profile, proposal=proposal, referencePolicy=reference)
    return result


def _file_sha(path):
    path = Path(path).resolve()
    if not _data_root.within(path, ROOT.resolve()) or not path.is_file():
        raise ValueError('Numerical input is missing or outside the project')
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


_DISPLAY_KEYS = {
    'label', 'labels', 'title', 'description', 'alias', 'aliases',
    'requestedmethod', 'requestedmethodid', 'requestedvariant',
    'requestedphysicsmethod', 'requestedimprovementmethod',
    'improvescope', 'methodscope', 'physicscompare', 'layer', 'stage',
    'retargetpreview', 'sceneview', 'output', 'frame',
    'physics', 'improve', 'methodid', 'variant',
    'referencepolicy', 'prefixpolicy', 'sourceruntimesignature',
}
_BINDING_DISPLAY_KEYS = {
    'fingerprint', 'sourcebundle', 'sourcemanifestsha256',
    'latestviewermanifest', 'latestviewermanifestsha256',
    'clip', 'sourcetrack', 'sourcehand', 'assumption', 'interpretation',
}


def _key(value):
    return str(value).replace('_', '').replace('-', '').lower()


def _clean(value, *, binding=False):
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            normalized = _key(key)
            if normalized in _DISPLAY_KEYS or binding and normalized in _BINDING_DISPLAY_KEYS:
                continue
            # Input paths in a binding are checked by the active-source gate;
            # keep their content digest rather than their display location.
            if binding and (normalized.endswith('path') or normalized in {'sourcegeometry', 'candidatepath'}):
                continue
            result[str(key)] = _clean(item, binding=binding)
        return result
    if isinstance(value, (tuple, list)):
        return [_clean(item, binding=binding) for item in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist(), binding=binding)
    if isinstance(value, np.generic):
        return _clean(value.item(), binding=binding)
    if isinstance(value, Path):
        return {'fileSha256': _file_sha(value)}
    if isinstance(value, str):
        # Scene/asset paths are numerical through their file content. Ordinary
        # enum strings and runtime hashes remain unchanged.
        if (':' in value or '/' in value or '\\' in value) and Path(value).is_file():
            return {'fileSha256': _file_sha(value)}
        return value
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise ValueError('Numerical recipe contains a nonfinite or unsupported value')


def _digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'),
                                      ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _array_bytes(array, *, finite=False):
    array=np.asarray(array)
    if array.dtype.kind not in 'biufcSU':
        raise ValueError('Unsafe or unsupported numerical input array')
    if array.dtype.kind in 'fc':
        if finite and not np.isfinite(array).all():
            raise ValueError('Solved diagnostics contain nonfinite controls')
        if np.isnan(array).any():
            array=array.copy();array[np.isnan(array)]=np.nan
    array=np.ascontiguousarray(array.astype(array.dtype.newbyteorder('<'),copy=False))
    return json.dumps([array.dtype.str,array.shape],separators=(',',':')).encode(),array.tobytes(order='C')


def _json_semantics(value):
    """Keep actual JSON parameters, discarding location/provenance prose."""
    if isinstance(value,dict):
        return {str(key):_json_semantics(item) for key,item in value.items()
            if _key(key) not in _DISPLAY_KEYS|{'provenance','sourcebindings','sourceinputbindings','codebindings','notes','note','description','assetroot','assetbaseurl','sourcebundle','sourceversion'}
            and not (_key(key).endswith(('path','directory')) and isinstance(item,str))
            and not (_key(key).endswith(('paths','directories')) and isinstance(item,list) and all(isinstance(v,str) for v in item))}
    if isinstance(value,list):return [_json_semantics(v) for v in value]
    return value


def _data_digest(path, role, clip=None):
    """Semantic array hashing avoids zip compression and timestamp aliases."""
    path=Path(path).resolve();raw=_file_sha(path)
    if path.suffix.lower()=='.npz':
        h=hashlib.sha256()
        with np.load(path,allow_pickle=False) as archive:
            names=sorted(archive.files)
            if role=='diagnostics':
                required={'qpos_solver','input_wrist_pose_w','source_frame_indices','source_times_s','object_pose_w'}
                if not required.issubset(names):
                    raise ValueError('Solved diagnostics lack numerical source controls')
            for name in names:
                if name in {'object_meshes','source_provenance','provenance_json'} or name.endswith(('_path','_paths')):
                    continue
                a=np.asarray(archive[name]);h.update(name.encode()+b'\0')
                if a.dtype.kind in 'SU' and name.endswith('_json'):
                    try:content=json.loads(str(a.item()))
                    except (ValueError,TypeError):raise ValueError('Malformed diagnostic JSON parameter')
                    h.update(json.dumps(_json_semantics(content),sort_keys=True,separators=(',',':'),allow_nan=False).encode())
                else:
                    header,data=_array_bytes(a,finite=role=='diagnostics' and a.dtype.kind in 'fc')
                    h.update(header);h.update(data)
        return h.hexdigest()
    if path.suffix.lower()=='.json':
        doc=json.loads(path.read_text(encoding='utf8'))
        if role=='source_hand' and isinstance(doc,dict):
            if 'frames' in doc:doc={'frames':doc['frames']}
            elif 'clips' in doc:
                if clip not in doc['clips']:raise ValueError('Selected hand clip is absent')
                doc={'frames':doc['clips'][clip]}
        return _digest(_json_semantics(doc))
    return raw


def numerical_identity(metadata, solver, config, initial_binding, parameters=None,
                       source_runtime_signature=None):
    """Hash actual selected files and effective physics, never UI aliases.

    Callers must supply current numerical code hashes in
    ``source_runtime_signature`` when code outside this module can change the
    execution. Returned identities cannot certify source accuracy or licensing.
    """
    canonical = _method(solver)
    if not isinstance(metadata, dict) or not isinstance(config, dict) or not initial_binding:
        raise ValueError('Source metadata, effective config and initial binding are required')
    inputs = {}
    for role in ('source_geometry', 'source_fused', 'source_sensors', 'source_hand'):
        if not metadata.get(role):
            raise ValueError('Missing numerical source input: '+role)
        value = _file_sha(metadata[role])
        expected = metadata.get(role+'_sha256')
        if expected is not None and expected != value:
            raise ValueError('Source digest changed: '+role)
        inputs[role] = _data_digest(metadata[role],role,metadata.get('clip'))
    if metadata.get('source_sdk'):
        sdk = _data_digest(metadata['source_sdk'],'source_hand',metadata.get('clip'))
        if sdk != inputs['source_hand']:
            inputs['source_sdk'] = sdk
    if metadata.get('sparse_robot_reference') is not None:
        seed = metadata['sparse_robot_reference']
        if not isinstance(seed, dict) or not seed.get('path') or not seed.get('sha256'):
            raise ValueError('Sparse robot reference needs its path and content digest')
        if _file_sha(seed['path']) != seed['sha256']:
            raise ValueError('Sparse robot reference digest changed')
        provenance = metadata.get('sparse_reference_provenance')
        if not provenance:
            raise ValueError('Sparse robot reference provenance is missing')
        inputs['sparse_robot_reference'] = _data_digest(seed['path'], 'sparse_robot_reference')
        inputs['sparse_reference_provenance'] = _data_digest(provenance, 'sparse_reference_provenance')
    pointer = metadata.get('latest_viewer_manifest')
    if pointer and metadata.get('latest_viewer_manifest_sha256') != _file_sha(pointer):
        raise ValueError('Current source manifest changed')
    arms = metadata.get('retarget', {}).get('arms', {})
    if not arms:
        raise ValueError('Physics requires solved current robot diagnostics')
    diagnostics = {name: _data_digest(arm['diagnostics'],'diagnostics') for name, arm in sorted(arms.items())}
    assets={}
    if metadata['retarget'].get('handConfigPath'):
        assets['handConfig']=_file_sha(metadata['retarget']['handConfigPath'])
    if metadata['retarget'].get('objectMeshPaths'):
        assets['objectMeshes']=sorted(_file_sha(p) for p in metadata['retarget']['objectMeshPaths'])
    effective = _clean(config)
    effective['correctionProfile'] = config.get('correctionProfile', 'fidelity') if canonical != 'R0' else None
    effective['proposal'] = config.get('proposal', 'none') if canonical == 'cem' else 'none'
    if canonical != 'R0' and effective['correctionProfile'] not in CORRECTION_PROFILES:
        raise ValueError('Unknown effective correction profile')
    if effective['proposal'] not in PROPOSALS:
        raise ValueError('Unknown effective proposal')
    return _digest(dict(contractVersion=MODULE_VERSION, solver=canonical, inputs=inputs,
        retargetDiagnostics=diagnostics, assets=assets,fixedGeometry=_clean(metadata['fixed_geometry']),
        initialState=_clean(initial_binding, binding=True), effectiveConfig=effective,
        parameters=_clean(parameters), numericalRuntime=_clean(source_runtime_signature if source_runtime_signature is not None else config.get('source_runtime_signature')),
        assessmentRuntime={'completion_consistency.py':hashlib.sha256(ASSESSMENT_CODE.read_bytes()).hexdigest()}))


def execution_digest(trace_path, case_identity):
    """Exact unique trajectory identity; never use it to erase run costs."""
    if case_identity is None or case_identity == {} or case_identity == '':
        raise ValueError('A source case identity is required')
    path = Path(trace_path).resolve()
    if not _data_root.within(path, ROOT.resolve()) or not path.is_file():
        raise ValueError('Execution trace is missing or outside project')
    digest = hashlib.sha256()
    digest.update(_digest(dict(version=MODULE_VERSION, case=_clean(case_identity))).encode())
    with np.load(path, allow_pickle=False) as archive:
        n = None
        for name in TRACE_ARRAYS:
            if name not in archive.files:
                raise ValueError('Execution trace lacks '+name)
            array = np.asarray(archive[name])
            if array.ndim == 0 or array.dtype.kind not in 'biuf' or not np.isfinite(array).all():
                raise ValueError('Execution trace has invalid '+name)
            if n is None:
                n = len(array)
                if n == 0 or array.ndim != 1 or np.any(np.diff(array) <= 0):
                    raise ValueError('Execution clock must be nonempty and strictly increasing')
            if len(array) != n:
                raise ValueError('Execution trace array clocks differ')
            array = np.ascontiguousarray(array.astype(array.dtype.newbyteorder('<'), copy=False))
            digest.update(json.dumps([name, array.dtype.str, array.shape], separators=(',', ':')).encode())
            digest.update(array.tobytes(order='C'))
    return digest.hexdigest()
