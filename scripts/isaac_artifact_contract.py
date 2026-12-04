"""Source and embodiment checks for native Isaac artifacts, without simulation."""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

from pathlib import Path
from isaac_runtime_contract import matches as runtime_matches
import hashlib

ROBOT = 'fr3_sharpa_right'
ENGINE = 'isaac'
METHOD_KINDS = {'pipeline_isaac_retarget': 'isaac_retarget',
                'pipeline_isaac_r0': 'isaac_physics', 'pipeline_isaac_export': 'isaac_export'}
SOURCE_KEYS = ('sourceBundle', 'sourceManifestSha256', 'targetRevision')
SELECTION_KEYS = ('tracking', 'skeleton', 'robot', 'retarget', 'engine')
SCENE_KEYS = ('sceneSet', 'scene', 'seed')
SCENE_RECORD_KEYS = ('sceneConfig', 'sceneConfigHash', 'sceneId', 'sceneSeed')
NATIVE_OUTPUTS = Path(__file__).resolve().parents[1] / 'outputs'


def code_current(record):
    bindings = record.get('codeBindings')
    if not isinstance(bindings, dict) or not bindings:return False
    for filename, expected in bindings.items():
        path = Path(filename).resolve()
        if not _data_root.within(path, NATIVE_OUTPUTS.resolve().parent) or not path.is_file():return False
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:return False
    if record.get('kind','').startswith('isaac_') and record.get('selection',{}).get('isaacVersion')=='6.1.0':
        try:
            from ego_source04_reference import find
            source=find(record);binding=record.get('source04Execution') or {}
            if source is None or binding.get('jobID')!=source.name or binding.get('workerReceiptSha256')!=hashlib.sha256((source/'worker-result.json').read_bytes()).hexdigest():return False
        except (OSError,KeyError,ValueError):return False
    return True


def source_current(record, current):
    return all(record.get(k, 'default' if k == 'targetRevision' else None) ==
               current.get(k, 'default' if k == 'targetRevision' else None) for k in SOURCE_KEYS)


def scene_current(record, selection):
    """Check a numeric native scene receipt without inventing its source geometry."""
    config = record.get('sceneConfig') or {}
    if not isinstance(config,dict):return False
    if selection.get('sceneSet','deployment') != 'native_local':
        if record.get('sceneSet') == 'native_local' or config.get('sceneSet') == 'native_local':return False
        for value in (record,config):
            if 'sceneSeed' in value:
                seed=selection.get('seed', 0)  # resolve_scene uses 0 for deterministic scenes
                if type(seed) is not int or not 0<=seed<=2**31-1 or type(value['sceneSeed']) is not int or value['sceneSeed']!=seed:
                    return False
        return True
    from isaac_scene_contract import scene_config_hash
    case, seed = selection.get('scene'), selection.get('seed')
    if case not in {'baseline','near-left','near-tilt'} or isinstance(seed,bool) or not isinstance(seed,int) or not 0<=seed<=2**31-1:
        return False
    try:
        return (type(config.get('sceneSeed')) is int and type(record.get('sceneSeed')) is int and
                config.get('sceneSet') == 'native_local' and config.get('sceneId') == case and
                config.get('sceneSeed') == seed and record.get('sceneId') == case and
                record.get('sceneSeed') == seed and record.get('sceneConfigHash') == scene_config_hash(config))
    except (TypeError,ValueError):return False


def scene_selection(record):
    config=record.get('sceneConfig') or {}
    if not isinstance(config,dict):config={}
    return dict(sceneSet=record.get('sceneSet',config.get('sceneSet','deployment')),
                scene=record.get('sceneId'),seed=record.get('sceneSeed'))


def physics_record_current(record, current):
    """Do not apply Wuji/MuJoCo support-profile rules to another embodiment."""
    binding = record.get('initialStateBinding') or {}
    from ego_object_priors import resolve as object_prior
    prior=(record.get('sceneConfig') or {}).get('objectPhysicsPrior')
    try:
        if not prior or prior!=object_prior(prior['id']):return False
    except (KeyError,ValueError,OSError):
        return False
    scene = scene_selection(record)
    return (record.get('embodiment') == ROBOT and record.get('engine') == ENGINE and
            record.get('id') == 'R0' and record.get('sourceRetarget') == 'robot_topo' and
            record.get('currentContract', {}).get('solver') == 'R0' and
            bool(record.get('canonicalRecipeId')) and bool(record.get('executionId')) and
            source_current(record, current) and source_current(binding, current) and
            binding.get('robot') == ROBOT and binding.get('engine') == ENGINE and
            binding.get('sourceTracking') == record.get('sourceTracking') and
            binding.get('sourceHand') == record.get('sourceHand') and
            scene_current(record,scene) and scene_current(binding,scene) and
            (scene['sceneSet'] != 'native_local' or binding.get('sceneConfigHash') == record.get('sceneConfigHash')))


def asset_path(value):
    path = Path(value).resolve()
    if not _data_root.within(path, NATIVE_OUTPUTS.resolve()):
        raise ValueError('Isaac output must remain within the current D project outputs')
    return path


def validate_result(result, context, current):
    """Validate an execution receipt; physical task failure is an independent result."""
    method = context['methodId']
    if result.get('clip') != context['clip'] or result.get('methodId') != method:
        raise ValueError('Isaac result clip or method does not match its request')
    if not source_current(result, current):
        raise ValueError('Isaac result source manifest or target changed')
    if result.get('kind') != METHOD_KINDS[method]:
        raise ValueError('Isaac result has the wrong artifact kind')
    selected = result.get('selection', {})
    if any(selected.get(k) != context['selection'].get(k) for k in SELECTION_KEYS):
        raise ValueError('Isaac result uses a different selected node input')
    requested_scene=context['selection'].get('sceneSet','deployment')
    if selected.get('sceneSet','deployment') != requested_scene or not scene_current(result,context['selection']):
        raise ValueError('Isaac result uses a different scene, seed or numeric scene configuration')
    if requested_scene=='native_local' and any(selected.get(k)!=context['selection'].get(k) for k in ('scene','seed')):
        raise ValueError('Isaac result uses a different selected scene or seed')
    if selected.get('robot') != ROBOT or selected.get('engine') != ENGINE:
        raise ValueError('Native Isaac artifacts cannot reuse Wuji/MuJoCo results')
    if not runtime_matches(result, context['selection']):
        raise ValueError('Isaac result uses a different simulator version')
    if result.get('status') != 'complete':
        return
    if not code_current(result):
        raise ValueError('Isaac result code bindings are missing or stale')
    files = result.get('requiredFiles', [])
    if not files or not all(asset_path(p).is_file() for p in files):
        raise ValueError('Isaac execution receipt is missing its required output files')
    if method == 'pipeline_isaac_retarget':
        for key in ('prepareDirectory', 'referenceFile', 'sourceMetadata'):
            if not result.get(key):
                raise ValueError('Isaac retarget receipt is missing ' + key)
            asset_path(result[key])
    if method == 'pipeline_isaac_r0':
        records = result.get('physicsRecords', [])
        if not records or not all(physics_record_current(r, current) for r in records):
            raise ValueError('Isaac physics receipt has an invalid embodiment or source binding')
        if requested_scene=='native_local' and not all(scene_current(r,context['selection']) and
                r.get('sceneConfigHash')==result.get('sceneConfigHash') for r in records):
            raise ValueError('Isaac physics uses a different numeric scene than its retarget request')
