"""Read-only access to unified assets for 02 / 04 (no modelling code here).

  scene_assets(seg, view)  -> the recording's shared scene-assets.json (dict) or None;
  static_instances(seg, view, roles=('obstacle', 'contact-neighbor'))
                           -> [(centre (3,), radius m, assetId)] of instances static in this segment
                              (not listed as moved for it; not-seen keeps the static assumption).
"""
import json
from pathlib import Path

import numpy as np


def scene_root(seg):
    """Root of the shared scene assets: ASSET_SCENE_ROOT (the Builder's own output, e.g. a dev directory) or next to
    the 02 results (result_dir(seg).parent)."""
    import os
    if os.environ.get('ASSET_SCENE_ROOT'):
        return Path(os.environ['ASSET_SCENE_ROOT'])
    from s02_seg_source import result_dir
    return result_dir(seg).parent


def scene_path(seg, view):
    rid = (view.get('recordingId') or (view.get('worldId') or '').split(':')[0] or 'unknown').replace(':', '_')
    return scene_root(seg) / '_world' / rid / 'scene-assets.json'


def scene_assets(seg, view):
    p = scene_path(seg, view)
    return json.loads(p.read_text(encoding='utf8')) if p.is_file() else None


def static_instances(seg, view, roles=('obstacle', 'contact-neighbor')):
    doc = scene_assets(seg, view)
    if not doc:
        return []
    rec = (doc.get('segments') or {}).get(seg) or {}
    skip = set(rec.get('moved') or [])        # notSeen = unknown for this segment: the static assumption stays
    out = []
    for a in doc.get('instances') or []:
        if a.get('role') not in roles or a['assetId'] in skip:
            continue
        half = (a.get('collision') or {}).get('halfExtentsM') or [.03, .03, .03]
        out.append((np.asarray(a['pose']['centerReferenceM'], float), max(.04, float(max(half[:2]))), a['assetId']))
    return out
