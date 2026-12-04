"""03 touchAtlas: the static glove-cell -> hand mapping of one recording (owner: 03). Not per frame.

For every cell (row r, column c; packet byte = 6 + 20 r + c) of the 23 x 20 glove matrix it states, once:
  * region      palm / thumb / index / middle / ring / pinky (LEFT glove, device PDF page 2 coloured regions:
                palm rows 0-14 x columns 4-19, finger strips rows 17-22 x 4 columns each), 'bend' for the index bend
                channel and 'reserved' for the uncoloured cells. Same rules as Part A/B
                (scripts/source_tactile_projection.recorded_cells, source-left-hand-heatmap-atlas-v2).
  * site        the 03 touch site that owns the cell: operator touch map (viewer/hand03-touch-map/<rec>.json) when
                it validates, else the recording calibration touch_sites (hand03_touch.apply_touch_map).
  * unfolded    the 2-D unfolded-glove square (u0, u1, v0, v1) of Part A/B (display convention, not metric).
  * skeleton    where the cell sits on the 25-joint SDK skeleton, the rule of the capture station pose card
                (web/ego-workbench/capture/app.js handPressurePadGeometry, #handSkeletonCanvas):
                finger cell -> along = (r - 17 + .5) / 6 of the knuckle -> tip path (row 17 at the knuckle),
                lateralColumns = c - (c0 + 1.5) column pitches across the finger, pitch = |little knuckle - thumb
                knuckle| / 19; palm cell -> rowFraction = (r + .5) / 15 from the wrist to the middle knuckle,
                colFraction across the knuckle line (thumb side 0 .. little side 1). A consumer applies it to any
                frame's joints; nothing here depends on a frame.
  * mano        the MANO LEFT faces the 04 ABC Part A/B atlas (source04_hand_surface_atlas.mano_tactile_atlas,
                via 01's hand mesh, ego_capture.glove_surface_weights.MANO_SURFACE) assigns to the cell, with their share of the cell's area, the
                area-weighted centroid and normal in the 04 reference pose (m, relative to the mesh centre).
Per touch site: its cells, bytes, MANO faces (operator-painted faces when the map has them, else the cells' atlas
faces) and centroid. No position here is a sensor-to-skin calibration (metricTaxelPositionsCalibrated=false).

Published per registered segment (static, outputHz null): viewer/computed/<seg>/manifest-03-hand03_touch_atlas.json
-> versions/<job>-03-hand03_touch_atlas/touch-atlas.json.
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import hashlib
import json
import secrets
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VIEW = ROOT / 'outputs/toporetarget-human-pilot-20261026'
from hand03_glove_map_read import MANO_SURFACE   # 01's MANO mesh (01 -> 03 -> 04)
METHOD_ID = 'hand03_touch_atlas'
VERSION = 'hand03-touch-atlas-v4'   # v4: cell faces / placement from 01 W (glove_surface_weights)
SCHEMA = 'ego-03-touch-atlas-v3'   # v3: W weights per cell (v2: regions from the 01 glove touch map)
INDEX_SCHEMA = 'ego-03-touch-atlas-index-v3'
POINTER = f'manifest-03-{METHOD_ID}.json'
ROWS, COLS = 23, 20
FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')
LEFT_COLUMNS = {'thumb': (0, 3), 'index': (4, 7), 'middle': (8, 11), 'ring': (12, 15), 'pinky': (16, 19)}
PALM_ROWS, PALM_COLS, STRIP_ROWS = (0, 14), (4, 19), (17, 22)
# SDK 25-joint chains (wrist 0): knuckle -> tip paths of the station pose card (metacarpal node excluded).
SKELETON_PATHS = {'thumb': [1, 2, 3, 4], 'index': [6, 7, 8, 9], 'middle': [11, 12, 13, 14], 'ring': [16, 17, 18, 19],
                  'pinky': [21, 22, 23, 24]}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def region_of(r, c, bend):
    if (r, c) in bend:
        return 'bend', None
    if PALM_ROWS[0] <= r <= PALM_ROWS[1] and PALM_COLS[0] <= c <= PALM_COLS[1]:
        return 'palm', None
    if STRIP_ROWS[0] <= r <= STRIP_ROWS[1]:
        for f, (c0, c1) in LEFT_COLUMNS.items():
            if c0 <= c <= c1:
                return f, c0
    return 'reserved', None


def _mano_url():
    """Page URL of 01's hand mesh (the page serves outputs/ at /)."""
    return '/' + _data_root.rel(Path(MANO_SURFACE).resolve(), (ROOT / 'outputs').resolve()).as_posix()


def build(sites, map_info, calibration_sha256, mano_doc):
    """Pure: (sites list with id/role/bytes, touch-map info, calibration sha, hand03-mano-surface doc) -> atlas doc."""
    bend = {divmod(int(b) - 6, COLS) for s in sites if s.get('role') == 'bend' for b in s['bytes']}
    owner = {}
    for s in sites:
        for b in s['bytes']:
            rc = divmod(int(b) - 6, COLS)
            if rc in owner:
                raise ValueError(f'cell {rc} is assigned to both {owner[rc]} and {s["id"]}')
            owner[rc] = s['id']
    # MANO: invert faceCells (face -> [[device, share of face area]]) into cell -> faces with area weights.
    v = np.asarray(mano_doc['vertices'], float); F = np.asarray(mano_doc['faces'], int)
    tri = v[F]; normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    face_area = np.linalg.norm(normal, axis=1) / 2; normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-12)
    centre = tri.mean(axis=1)
    per_cell = {}
    for f, rows in enumerate(mano_doc['faceCells']):
        for dev, share in rows:
            per_cell.setdefault(int(dev), []).append((f, float(share) * face_area[f]))
    cells = []
    for r in range(ROWS):
        for c in range(COLS):
            region, c0 = region_of(r, c, bend)
            row = dict(r=r, c=c, byte=6 + COLS * r + c, region=region, site=owner.get((r, c)))
            if region == 'palm':
                row['unfolded'] = dict(u0=1 - (c - 3) / 16, u1=1 - (c - 4) / 16, v0=1 - (r + 1) / 15, v1=1 - r / 15)
                row['skeleton'] = dict(kind='palm', rowFraction=round((r + .5) / 15, 4),
                                       colFraction=round((c - PALM_COLS[0] + .5) / 16, 4))
            elif c0 is not None:
                row['unfolded'] = dict(u0=1 - (c - c0 + 1) / 4, u1=1 - (c - c0) / 4, v0=(r - 17) / 6, v1=(r - 16) / 6)
                row['skeleton'] = dict(kind='finger', finger=region, path=SKELETON_PATHS[region],
                                       along=round((r - 17 + .5) / 6, 4), lateralColumns=c - (c0 + 1.5))
            hits = per_cell.get(20 * r + c)
            if hits:
                fs = np.array([h[0] for h in hits]); w = np.array([h[1] for h in hits]); w_n = w / w.sum()
                n = (normal[fs] * w[:, None]).sum(0); n /= max(np.linalg.norm(n), 1e-12)
                row['mano'] = dict(faces=[[int(f), round(float(x), 4)] for f, x in sorted(zip(fs, w_n), key=lambda p: -p[1])],
                                   areaM2=float(w.sum()), centroidM=np.round((centre[fs] * w_n[:, None]).sum(0), 5).tolist(),
                                   normal=np.round(n, 4).tolist())
            cells.append(row)
    painted = (map_info.get('surfaceModel') == mano_doc['model']) and map_info.get('surfaceFaces')
    site_rows = []
    for s in sites:
        rc = [divmod(int(b) - 6, COLS) for b in s['bytes']]
        own = [cells[r * COLS + c] for r, c in rc]
        faces = sorted({f for x in own for f, _ in (x.get('mano') or {}).get('faces', [])})
        source = '04_abc_atlas_cells'
        if painted and painted.get(s['id']):
            faces = sorted(int(f) for f in painted[s['id']]); source = 'operator_painted'
        pts = centre[faces] if faces else None
        site_rows.append(dict(id=s['id'], finger=s.get('finger'), role=s.get('role', 'touch'), cells=[list(x) for x in rc],
                              bytes=sorted(int(b) for b in s['bytes']), manoFaces=faces, manoFacesSource=source,
                              manoCentroidM=None if pts is None else np.round((pts * face_area[faces, None]).sum(0) / face_area[faces].sum(), 5).tolist()))
    counts = {}
    for x in cells:
        counts[x['region']] = counts.get(x['region'], 0) + 1
    return dict(
        schema=SCHEMA, owner='03', version=VERSION, handedness='left', rawShape=[ROWS, COLS], byteOfCell='6 + 20*r + c',
        static=True, metricTaxelPositionsCalibrated=False,
        regions=dict(palmRows=list(PALM_ROWS), palmColumns=list(PALM_COLS), fingerRows=list(STRIP_ROWS),
                     leftFingerColumns={k: list(v) for k, v in LEFT_COLUMNS.items()}, counts=counts),
        conventions=dict(
            unfolded='Part A/B source-left-hand-heatmap-atlas-v2 (scripts/source_tactile_projection.recorded_cells); display only',
            skeleton='capture station pose card #handSkeletonCanvas (web/ego-workbench/capture/app.js handPressurePadGeometry): '
                     'finger along = (r-17+.5)/6 of knuckle->tip (path = SDK joint ids), lateral = lateralColumns x pitch (positive towards the pinky side), '
                     'pitch = |pinky knuckle(21) - thumb knuckle(2)| / 19, lateral axis = that span made perpendicular to the bone; '
                     'palm point = wrist(0) + rowFraction x (middle knuckle(11) - wrist) + (colFraction - .5) x span along the '
                     'knuckle axis from thumb to pinky',
            mano='04 ABC Part A/B mano_tactile_atlas on MANO LEFT v1.2 (01 hand mesh, capture-station/calibration/hand-mesh): faces with share of '
                 'the cell area, centroid/normal in the 04 reference pose, metres relative to the mesh centre',
            sitesNote='site suffixes are probe identifiers, not phalanges'),
        sources=dict(touchMap=dict((k, map_info.get(k)) for k in ('status', 'path', 'touchMapSha256', 'reason')),
                     calibrationSha256=calibration_sha256,
                     manoSurface=dict(url=_mano_url(), model=mano_doc['model'], **mano_doc['source']),
                     partAB=['scripts/source_tactile_projection.py', 'scripts/source04_hand_surface_atlas.py'],
                     station='web/ego-workbench/capture/app.js'),
        sites=site_rows, cells=cells)


def apply_glove_map(doc, body, mapping, mano_doc, glove_info):
    """Override every cell's region / kind, skeleton placement and MANO faces with the 01 glove touch map
    (glove-touch-map-v2: six regions = five fingers + palm, pressure or bend, cells, two directions, painted faces);
    mapping = hand03_glove_map.map_cells (where each cell lands on the painted area along the directions)."""
    v = np.asarray(mano_doc['vertices'], float); F = np.asarray(mano_doc['faces'], int); tri = v[F]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); area = np.linalg.norm(nrm, axis=1) / 2
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1)[:, None], 1e-12); centre = tri.mean(axis=1)
    placed = {}
    for (region, kind), rows in mapping.items():
        n_across = len({c['across'][0] for c in rows if c['across']}) or 1
        for m in rows:
            placed[(m['r'], m['c'])] = (region, kind, m, n_across)
    for row in doc['cells']:
        hit = placed.get((row['r'], row['c']))
        row.pop('skeleton', None); row.pop('mano', None); row.pop('layout', None)
        if hit is None:
            row.update(region='reserved', kind=None); continue
        region, kind, m, n_across = hit
        row.update(region=region, kind=kind)
        if m['along'] is None:
            continue
        a = (m['along'][0] + m['along'][1]) / 2; b = (m['across'][0] + m['across'][1]) / 2
        row['layout'] = dict(along=m['along'], across=m['across'], sharedNearestFace=m['sharedNearestFace'])
        path = SKELETON_PATHS.get('pinky' if region == 'little' else region)
        row['skeleton'] = (dict(kind='palm', rowFraction=round(a, 4), colFraction=round(b, 4)) if region == 'palm' else
                           dict(kind='finger', finger=region, path=path, along=round(a, 4), lateralColumns=round((b - .5) * n_across, 4)))
        fs = np.asarray(m['faces'], int)
        if len(fs):
            # W column weights (01 glove_surface_weights, sum 1) when given, else face area
            w = np.asarray(m['weights'], float) if m.get('weights') else area[fs]; w = w / w.sum()
            n = (nrm[fs] * w[:, None]).sum(0); n /= max(np.linalg.norm(n), 1e-12)
            row['mano'] = dict(faces=[[int(f), round(float(x), 4)] for f, x in sorted(zip(fs, w), key=lambda q: -q[1])],
                               areaM2=float(area[fs].sum()), centroidM=np.round((centre[fs] * w[:, None]).sum(0), 5).tolist(),
                               normal=np.round(n, 4).tolist(), shared=bool(m['sharedNearestFace']))
    counts = {}
    for x in doc['cells']:
        k = x['region'] if x.get('kind') != 'bend' else f"{x['region']}_bend"
        counts[k] = counts.get(k, 0) + 1
    doc['regions'] = dict(names=['thumb', 'index', 'middle', 'ring', 'little', 'palm'], counts=counts,
                          source='01 glove touch map (glove_touch_maps.resolve)')
    doc['handRegions'] = [dict(region=row['region'], kind=row.get('kind', 'pressure'),
                               cells=[list(c) for c in row.get('cells') or []],
                               bytes=sorted(6 + COLS * r + c for r, c in row.get('cells') or []),
                               direction=row.get('direction'), manoFaces=sorted(row.get('surfaceFaces') or []))
                          for row in body['regions']]
    doc['conventions'] = dict(doc['conventions'], gloveMap=(
        '01 设备与标定 → 手套触觉映射 (code/ego_capture/glove_touch_maps.py, glove-touch-map-v2): region / kind / cells / '
        'directions (proximalToDistal, radialToUlnar) / painted MANO faces; placement computed by 03 '
        '(scripts/hand03_glove_map.map_cells): face centroids -> (along, across) on the region axes, cells -> rectangles '
        'from their grid position under the directions, face -> containing / nearest cell. skeleton.along / rowFraction / '
        'colFraction use those fractions; finger lateralColumns = (across - .5) x columns across the region. '
        'Bend cells (kind bend) carry placement but are never contact. v4: placement and faces from 01 W '
        '(glove_surface_weights: region unfolded to the unit square, u thumb -> little, v proximal -> distal, cells as '
        'bilinear tents; mano.faces = the W column with its weights), along = v, across = u.'))
    doc['sources'] = dict(doc['sources'], gloveTouchMap=glove_info)
    return doc


def recording_atlas(segment):
    """(atlas doc, input hashes) for a registered segment's recording."""
    from hand03_touch import apply_touch_map, calibration_path, load_calibration
    path = calibration_path(segment)
    if path is None:
        raise ValueError('录制没有触点标定（calibration.json）')
    calibration, info = apply_touch_map(segment.recording_id, load_calibration(path, segment))
    mano = json.loads(MANO_SURFACE.read_text(encoding='utf8'))
    doc = build(calibration['touch_sites'], info, _sha(path), mano)
    from hand03_glove_map_read import for_segment, cell_table
    body, glove = for_segment(segment)
    W = body.pop('_weights')
    mapping = {}
    for cell in cell_table(W):   # W column per cell (faces + weights) and its (u, v) rectangle
        mapping.setdefault((cell['region'], cell['kind']), []).append(dict(
            r=cell['r'], c=cell['c'], faces=[f for f, _ in cell['faces']], weights=[w for _, w in cell['faces']],
            along=cell['v'], across=cell['u'], sharedNearestFace=False))
    doc = apply_glove_map(doc, body, mapping, mano, glove)
    doc['sources']['touchWeights'] = dict(weightsSha256=W['weightsSha256'], algorithmVersion=W['algorithmVersion'],
                                          regions=glove['weightRegions'])
    inputs = dict(touchMap=glove['sha256'], touchWeights=W['weightsSha256'], touchSitesCalibration=_sha(path),
                  manoSurface=_sha(MANO_SURFACE))
    doc['baselineProvenance'] = calibration.get('baselineProvenance') or 'calibration'
    return doc, inputs


def run_segment(segment, d, check=lambda: None, *, publish_root=VIEW):
    """Publish the static atlas for one registered segment (bound to its 01 delivery). Returns (pointer, summary)."""
    manifest = d['manifest']
    doc, inputs = recording_atlas(segment)
    # touch.cells of this segment (touch v2): which cells carry signal here, cross-checked with touch.cells30.
    import hand03_glove_inputs as gi
    from workflow_delivery_freshness import port_hash
    fields = [k for k in ('touch.cells', 'touch.cells30') if gi.has(manifest, k)]
    if 'touch.cells' in fields:
        from hand03_touch_fast import read_cells, cross_check_cells30, centred_median, BASELINE_S
        s0, s1 = float(manifest['startS']), float(manifest['endS'])
        clock = gi.glove_clock(manifest, window=(s0, s1))               # same glove clock as the 03 tactile methods
        t, raw, _, _ = read_cells(manifest, *gi.raw_window(s0, s1, clock))
        q = [float(g['time_s']) for g in manifest['sampling']['frames']]
        floor = centred_median(t, raw.astype(float), BASELINE_S).min(axis=0) if len(t) else np.zeros(460)
        peak = (raw.astype(float) - floor).max(axis=0) if len(t) else np.zeros(460)
        for row in doc['cells']:
            row['segmentPeakCounts'] = float(peak[row['byte'] - 6])
        doc['cellsInput'] = dict(receipts=int(len(t)), cells30Check=cross_check_cells30(manifest, t, raw, q),
                                 peak='per cell: max over the segment of (byte - its lowest sustained level)')
    inputs = dict({k: port_hash(manifest, k) for k in fields + ['touch.restBaseline', 'touch.clockAlignment']}, **inputs)
    doc['consumes'] = fields + ['touch.restBaseline', 'touch.clockAlignment', 'touchMap', 'touchWeights',
                                'touchSitesCalibration', 'manoSurface']
    clock_entry = ((manifest.get('ports') or {}).get('touch') or {}).get('clockAlignment') or {}
    if gi.clock_shift(manifest):
        inputs['gloveClock'] = gi.clock_shift(manifest)
    doc['clockAlignmentSha256'] = clock_entry.get('sha256')
    check()
    job = secrets.token_hex(8)
    computed = _data_root.data_dir(publish_root) / 'viewer/computed' / segment.key
    out = computed / 'versions' / f'{job}-03-{METHOD_ID}'
    out.mkdir(parents=True, exist_ok=False)
    bind = dict(clip=segment.key, methodId=METHOD_ID, outputHz=None, static=True, recordingId=segment.recording_id,
                deliverySha256=manifest['deliverySha256'], samplingIdentitySha256=manifest['samplingIdentitySha256'],
                inputPortsSha256=inputs, touchMapSha256=inputs['touchMap'], consumes=doc['consumes'],
                baselineProvenance=doc['baselineProvenance'], clockAlignmentSha256=doc['clockAlignmentSha256'])
    if str(publish_root / 'viewer/compute') not in sys.path:
        sys.path.append(str(publish_root / 'viewer/compute'))
    from hand03_clean_v2 import prune_plan, prune_run
    stale, previous = prune_plan(computed, segment.key, METHOD_ID, out, computed / POINTER)
    doc = dict(doc, jobId=job, code=[dict(path=_data_root.rel(p, ROOT).as_posix(), sha256=_sha(p)) for p in
                                     (Path(__file__).resolve(), ROOT / 'scripts/hand03_touch.py', ROOT / 'scripts/hand03_mano_atlas.py')],
               prunedVersions=[p.name for p in stale], keptPreviousVersion=previous.name if previous else None, **bind)
    path = out / 'touch-atlas.json'
    with path.open('x', encoding='utf8') as f:
        json.dump(doc, f, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    rel = _data_root.rel(path, publish_root).as_posix()
    pointer = dict(schema=INDEX_SCHEMA, status='complete', owner='03', jobId=job, atlasUrl=rel, atlasSha256=_sha(path), **bind)
    from workflow_delivery_freshness import replace_pointer
    target = computed / POINTER
    replace_pointer(target, pointer, manifest, clip=segment.key, static=True, root=publish_root)
    prune_run(stale, computed, target)
    summary = dict(cells=len(doc['cells']), regions=doc['regions']['counts'], sites=len(doc['sites']),
                   cellsWithMano=sum('mano' in x for x in doc['cells']),
                   sitesWithFaces=sum(bool(s['manoFaces']) for s in doc['sites']), touchMap=doc['sources']['touchMap']['status'])
    return pointer, summary
