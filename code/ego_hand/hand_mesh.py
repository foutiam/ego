"""01 calibration asset: the MANO hand surface the glove touch maps and their W are painted on (2026-11-30).

Owner decision: the hand mesh belongs to 01's calibration assets (dependency 01 -> 03 -> 04). It lives next to the touch
maps, under <station>/calibration/hand-mesh/:

    index.json                                pointer: {schema, current: {hand: file}, assets: {file: entry}}
    mano-surface-left-<sha12>.json            byte-identical copy of the frozen surface (sha256 in the index)

Readers (glove_surface_weights W, touch_layout default layout, glove_touch_maps legacy initialisation) go through
this module only. A missing or changed asset raises; there is no fallback to the 03 / viewer copy.
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[2] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[2] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import hashlib
import json
from pathlib import Path

STATION = _data_root.data_workspace() / 'outputs/capture-station'
ASSET_DIR = STATION / 'calibration' / 'hand-mesh'
INDEX = ASSET_DIR / 'index.json'
INDEX_SCHEMA = 'ego-01-hand-mesh-index-v1'
URL_BASE = '/capture-station/calibration/hand-mesh/'     # served by 8793 (outputs/ is its public root)


class HandMeshMissing(FileNotFoundError):
    """The 01 hand-mesh calibration asset (or its index) is missing or does not match its recorded sha256."""


def _index(index=None):
    index = Path(index or INDEX)
    if not index.is_file():
        raise HandMeshMissing(f'01 手网格标定资产缺失：没有 {index}（不会改读 03 / viewer 的副本）')
    data = json.loads(index.read_text(encoding='utf-8'))
    if data.get('schema') != INDEX_SCHEMA:
        raise HandMeshMissing(f'01 手网格索引格式不对：{index}')
    return data


def entry(hand='left', index=None):
    """The current asset entry for a hand: {file, sha256, hand, model, source, ...}."""
    data = _index(index)
    name = (data.get('current') or {}).get(hand)
    if not name or name not in (data.get('assets') or {}):
        raise HandMeshMissing(f'01 手网格标定资产里没有 {hand} 手')
    return dict(data['assets'][name], file=name)


def path(hand='left', index=None) -> Path:
    row = entry(hand, index)
    file = (Path(index or INDEX).parent / row['file']).resolve()
    if file.parent != Path(index or INDEX).parent.resolve() or not file.is_file():
        raise HandMeshMissing(f'01 手网格标定资产缺失：{file}')
    return file


def read_bytes(hand='left', index=None) -> bytes:
    """The asset's bytes, verified against the sha256 recorded in the index."""
    row = entry(hand, index)
    data = path(hand, index).read_bytes()
    if hashlib.sha256(data).hexdigest() != row['sha256']:
        raise HandMeshMissing(f"01 手网格标定资产与索引记录的 sha256 不一致：{row['file']}")
    return data


def load(hand='left', index=None) -> dict:
    return json.loads(read_bytes(hand, index).decode('utf-8'))


def url(hand='left', index=None) -> str:
    return URL_BASE + entry(hand, index)['file']
