"""Immutable, explicit object geometry selections for the review pipeline.

Profiles describe dimensional hypotheses. Choosing one does not establish
that a clicked image object has this identity, or that the mesh is calibrated.
No pixel selection, reconstruction, GPU work or publication occurs here.
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

from pathlib import Path
import copy
import hashlib
import json
import math

PROJECT = Path(__file__).resolve().parents[4].resolve()
PROFILE_SOURCE = _data_root.viewer_data() / 'objects07' / 'recorded-profiles.json'
ASSET_DIR = _data_root.data_workspace() / 'outputs/toporetarget-human-pilot-20261026/dataset/assets/white_cup_2'
SCHEMA = 'object-profile-snapshot-v1'
SUPPORTED = ('white_cup_2', 'white_cup_1')
# Per-profile recording provenance is supplied in the local registry.


class ProfileUnavailable(ValueError):
    """The object has no usable, recorded dimensional profile."""


def _read_json(path):
    path = Path(path).resolve(strict=True)
    if not _data_root.within(path, _data_root.data_workspace()) or not path.is_file():
        raise ValueError('Profile source is outside the project')
    return json.loads(path.read_text(encoding='utf-8-sig'))


def _canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False).encode('utf-8')


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _file_sha(path):
    path = Path(path).resolve(strict=True)
    if not _data_root.within(path, _data_root.data_workspace()) or not path.is_file():
        raise ValueError('Object asset is outside the project')
    h = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _metric_geometry(item):
    try:
        geometry = item['geometry']
        values = {key: float(geometry[name]) / 1000. for key, name in (
            ('height_m', 'height_mm'), ('rim_diameter_m', 'rim_diameter_mm'),
            ('bottom_diameter_m', 'bottom_diameter_mm'), ('wall_thickness_m', 'wall_thickness_mm'))}
    except (TypeError, KeyError, ValueError) as error:
        raise ProfileUnavailable('Recorded object dimensions are incomplete') from error
    if (not all(math.isfinite(x) for x in values.values()) or
            any(not 0 < values[key] < 1. for key in ('height_m', 'rim_diameter_m', 'bottom_diameter_m')) or
            not 0 <= values['wall_thickness_m'] < min(values['rim_diameter_m'], values['bottom_diameter_m']) / 2):
        raise ProfileUnavailable('Recorded object dimensions are outside the supported geometry')
    return values


def _source_profiles():
    data = _read_json(PROFILE_SOURCE)
    values = data.get('recipe', {}).get('profiles')
    if not isinstance(values, list):
        raise ValueError('Recorded profile registry is unavailable')
    result = {}
    for item in values:
        if not isinstance(item, dict) or item.get('object_id') not in SUPPORTED:
            continue
        key = item['object_id']
        if key in result: raise ValueError('Duplicate object profile ID')
        _metric_geometry(item)
        result[key] = item
    if set(result) != set(SUPPORTED):
        raise ValueError('A recorded cup profile is missing')
    return result


def _mesh_for_profile(profile_id, dimensions):
    if profile_id != 'white_cup_2':
        return {'available': False, 'reason': 'No source-qualified matching robot object mesh'}
    mesh, descriptor = ASSET_DIR / 'mesh.stl', ASSET_DIR / 'asset.json'
    if not mesh.is_file() or not descriptor.is_file():
        return {'available': False, 'reason': 'Recorded cup mesh asset is missing'}
    item = _read_json(descriptor)
    if item.get('units') != 'm' or any(
            not math.isclose(float(item.get(k, float('nan'))), dimensions[k], rel_tol=0, abs_tol=1e-9)
            for k in ('height_m', 'rim_diameter_m', 'bottom_diameter_m', 'wall_thickness_m')):
        raise ValueError('Object mesh descriptor does not match selected dimensions')
    return {'available': True, 'mesh_path': str(mesh.resolve()), 'mesh_sha256': _file_sha(mesh),
            'descriptor_path': str(descriptor.resolve()), 'descriptor_sha256': _file_sha(descriptor),
            'shape_accuracy_qualified': bool(item.get('shape_accuracy_qualified', False))}


def profile_snapshot(profile_id, *, selected_session=None):
    """Return a frozen, hash-addressed selection, not a verified object identity.

    A valid snapshot is independent of the image seed. The caller must bind
    both the snapshot and the clicked frame/device/time to an immutable target
    revision, and must enforce session/calibration compatibility separately.
    """
    if profile_id not in SUPPORTED:
        raise ProfileUnavailable('Object profile unavailable: record its dimensions and model before tracking')
    if selected_session is not None and (not isinstance(selected_session, str) or not selected_session):
        raise ValueError('Selected recording identity must be a nonempty string')
    item = _source_profiles()[profile_id]
    source = {'object_id': profile_id, 'geometry': copy.deepcopy(item['geometry']),
              'source': item.get('source'), 'material': item.get('material'),
              'recorded_for_session': item.get('recorded_for_session')}
    dims = _metric_geometry(item)
    payload = {'schema': SCHEMA, 'object_id': profile_id, 'model_kind': 'axisymmetric_cup_frustum',
               'fixedDimensionsMeters': {'object_id': profile_id, **dims},
               'source_profile': source, 'source_profile_sha256': _sha(_canonical_bytes(source)),
               'source_file': str(PROFILE_SOURCE), 'source_file_sha256': _file_sha(PROFILE_SOURCE),
               'selected_session': selected_session,
               'source_session_matches_selection': selected_session == item.get('recorded_for_session'),
               'selection_confirms_image_identity': False, 'metric_accuracy_qualified': False,
               'robot_mesh': _mesh_for_profile(profile_id, dims)}
    return {**payload, 'snapshot_sha256': _sha(_canonical_bytes(payload))}


def validate_snapshot(snapshot, *, require_robot_mesh=True):
    """Reject tampered or stale geometry, mesh and source profile selections.

    The full source file hash is provenance only: unrelated changes to the
    guided segment list do not invalidate an unchanged profile. The profile's
    own canonical hash and every selected asset hash remain mandatory.
    """
    if not isinstance(snapshot, dict) or snapshot.get('schema') != SCHEMA:
        raise ValueError('Invalid object profile snapshot')
    payload = {key: value for key, value in snapshot.items() if key != 'snapshot_sha256'}
    if snapshot.get('snapshot_sha256') != _sha(_canonical_bytes(payload)):
        raise ValueError('Object profile snapshot hash differs')
    latest = profile_snapshot(snapshot.get('object_id'), selected_session=snapshot.get('selected_session'))
    for key in ('schema', 'object_id', 'model_kind', 'fixedDimensionsMeters', 'source_profile',
                'source_profile_sha256', 'selected_session', 'source_session_matches_selection',
                'selection_confirms_image_identity', 'metric_accuracy_qualified', 'robot_mesh'):
        if key == 'robot_mesh' and not require_robot_mesh:
            continue
        if snapshot.get(key) != latest.get(key):
            raise ValueError('Object profile or matching mesh changed: ' + key)
    return copy.deepcopy(snapshot['fixedDimensionsMeters'])


def available_profiles(selected_session=None):
    """Small descriptors for the UI; unknown objects cannot run metric tracking."""
    return [profile_snapshot(profile_id, selected_session=selected_session) for profile_id in SUPPORTED] + [
        {'object_id': 'unknown_object', 'available': False,
         'reason': 'Dimensions and a matching object model have not been established',
         'selection_confirms_image_identity': False}]
