"""Local 03 touch-map review UI and compatibility exports for readers."""
from pathlib import Path

from hand03_glove_map_read import (
    REGIONS as REGIONS,
    FINGER_REGIONS as FINGER_REGIONS,
    COLS as COLS,
    load_mano as load_mano,
    BINDING_KINDS as BINDING_KINDS,
    MapUnavailable as MapUnavailable,
    resolve as resolve,
    weights_of as weights_of,
    cell_table as cell_table,
    regions_of as regions_of,
    finger_bytes as finger_bytes,
    _grid as _grid,
    map_cells as map_cells,
    delivery_side as delivery_side,
    for_segment as for_segment,
)
from hand03_glove_map_read import ROOT, _data_root


_VIEW_CACHE = {}


class InvalidRecording(ValueError):
    """A malformed or unregistered recording id (the endpoint answers 400)."""


def view(recording_id):
    """Page data for the 03 read-only window: the resolved map, its binding kind and every cell's faces from W.
    The cache is checked before W is computed: key = (recording, map sha256 or the calibration sha256 of an unbound
    recording, MANO surface sha256, W algorithm version)."""
    from ego_hand import glove_touch_maps as gtm
    from ego_hand import glove_surface_weights as gsw
    from workflow_segments import Segments
    if not isinstance(recording_id, str) or not gtm.RECORDING_PATTERN.match(recording_id) or '..' in recording_id:
        raise InvalidRecording(f'录制编号无效：{recording_id!r}')
    seg = next((s for s in Segments().items() if s.recording_id == recording_id), None)
    if seg is None:
        raise InvalidRecording(f'未登记的录制 {recording_id}')
    got = gtm.resolve(recording_id)
    source = got['sha256'] if got else None
    key = (recording_id, source, gsw.load_mano()['sha256'], gsw.ALGORITHM_VERSION)
    if key in _VIEW_CACHE:
        return _VIEW_CACHE[key]
    body, info = resolve(recording_id)
    W = body.pop('_weights')
    table = cell_table(W)
    rows = {}
    best = {}
    for cell in table:
        k = f"{cell['r']},{cell['c']}"
        rows.setdefault(f"{cell['region']}/{cell['kind']}", []).append(dict(
            r=cell['r'], c=cell['c'], faces=[f for f, _ in cell['faces']], weights=[w for _, w in cell['faces']],
            along=cell['v'], across=cell['u'], sharedNearestFace=False))
        for f, w in cell['faces']:
            if w > best.get(f, (None, -1))[1]:
                best[f] = (k, w)
    out = dict(recordingId=recording_id, info=info, map=body, cells=rows,
               faceCell={str(f): k for f, (k, _) in best.items()},
               manoUrl='/' + _data_root.rel(Path(MANO_SURFACE).resolve(), (ROOT / 'outputs').resolve()).as_posix(),
               editAt='采集与处理 → 设备与标定')
    _VIEW_CACHE.clear(); _VIEW_CACHE[key] = out
    return out
