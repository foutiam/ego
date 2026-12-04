"""03 method `human_mano_pose` (owner: 03): one MANO hand per frame for 02 and 04, from the published 03 tip_ik result.

Reads (no source04_* code; tip_ik and its outputs are not changed):
  * the segment's current 03 human_emf_tip_ik result (manifest-03-human_emf_tip_ik-30hz.json -> hand-clean-30hz.npz:
    source_times_s, source_joints_reference_m, source_hand_valid);
  * the 01 glove touch map bound to the recording and 01's W (cell -> MANO faces), via hand03_glove_map;
  * the official MANO model of the map's hand (hand03_mano_fit; restricted unpickler, cached as plain arrays).
Checks that the MANO faces of the model are the faces of the mesh W was computed on (sha256 of both face arrays, plus
W's manoSurfaceSha256 against the mesh 01 loads); a mismatch refuses the run.
Fit: hand03_mano_fit.fit_segment (joints -> MANO joint rotations, one scale per segment). Output hand-mano-30hz.npz:
per-joint axis-angles with the wrist (index 0 = global wrist rotation), wrist translation, scale, per-frame MANO
vertices, faces, per-point and per-finger fit residuals, flagged frames, and each touch block's MANO point / normal per
frame from its W faces.
"""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import hashlib
import io
import json
import secrets
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VIEW = ROOT / 'outputs/toporetarget-human-pilot-20261026'
METHOD_ID = 'human_mano_pose'
VERSION = 'hand03-mano-pose-2'   # 2 (2026-12-01): + wrist_point_sdk_m, the wrist point of the SDK / 01 definition
SCHEMA = 'ego-03-hand-mano-30hz-v1'
INDEX_SCHEMA = 'ego-03-hand-mano-index-v1'
POINTER = f'manifest-03-{METHOD_ID}-30hz.json'
SOURCE_METHOD = 'human_emf_tip_ik'
STEM = 'hand-mano-30hz'
JOINT_NAMES = ['wrist', 'index1', 'index2', 'index3', 'middle1', 'middle2', 'middle3', 'little1', 'little2', 'little3',
               'ring1', 'ring2', 'ring3', 'thumb1', 'thumb2', 'thumb3']
FINGER_POINTS = dict(thumb=(1, 2, 3, 4), index=(5, 6, 7, 8), middle=(9, 10, 11, 12), ring=(13, 14, 15, 16), little=(17, 18, 19, 20))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _faces_sha(f):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(f, np.int64)).tobytes()).hexdigest()


def source_result(segment):
    """(pointer row, arrays) of the segment's 03 tip_ik result."""
    p = _data_root.viewer_data().parent / 'viewer/computed' / segment.key / f'manifest-03-{SOURCE_METHOD}-30hz.json'
    if not p.is_file():
        raise ValueError('human_mano_pose 需要先计算本段的 03 tip_ik（human_emf_tip_ik）')
    row = json.loads(p.read_text(encoding='utf8'))
    z = np.load(_data_root.join(VIEW, row['arraysUrl']))
    return row, {k: z[k] for k in ('source_times_s', 'source_joints_reference_m', 'source_hand_valid',
                                             'source_wrist_position_reference_m', 'source_wrist_valid')}


def check_mesh(hand, W):
    """(faces sha of the MANO model, faces sha of W's mesh, info); raises when they are not the same faces."""
    import sys
    if str(ROOT / 'code') not in sys.path:
        sys.path.insert(0, str(ROOT / 'code'))
    from ego_hand import glove_surface_weights as gsw
    import hand03_mano_fit as mf
    model_f = mf.model(hand)['f']
    mesh = gsw.load_mano()
    if hand == 'right':
        perm = np.asarray(json.loads((VIEW / 'viewer/hand03-mano-right-template.json').read_text(encoding='utf8'))['faces'], np.int64)
        mesh_f = perm
    else:
        mesh_f = np.asarray(mesh['faces'], np.int64)
    a, b = _faces_sha(model_f), _faces_sha(mesh_f)
    info = dict(manoModelFacesSha256=a, wMeshFacesSha256=b, wManoSurfaceSha256=W.get('manoSurfaceSha256'),
                meshFileSha256=mesh['sha256'], weightsSha256=W.get('weightsSha256'))
    if a != b:
        raise ValueError(f'MANO 模型的面（{a[:12]}）与 01 W 所用网格的面（{b[:12]}）不是同一套，拒绝计算')
    if hand == 'left' and W.get('manoSurfaceSha256') not in (None, mesh['sha256']):
        raise ValueError('01 的 W 不是在当前手网格上算的（manoSurfaceSha256 不一致），请先让 01 重新生成 W')
    return a, b, info


def compute(segment):
    """(arrays, receipt fields, binding inputs)."""
    import hand03_contact as hc
    import hand03_mano_fit as mf
    from hand03_glove_map_read import for_segment
    src_row, src = source_result(segment)
    body, glove = for_segment(segment)
    W = body.pop('_weights')
    hand = str(body.get('hand') or 'left').lower()
    fa, fb, mesh_info = check_mesh(hand, W)
    lay = hc.layout(body, W)
    fit = mf.fit_segment(np.asarray(src['source_joints_reference_m'], float), np.asarray(src['source_hand_valid'], bool), hand)
    res = fit['residual_mm']
    per_finger = np.column_stack([np.nanmean(res[:, list(ix)], axis=1) for ix in FINGER_POINTS.values()])
    blocks = lay['blocks']
    K = max(len(b['manoFaces']) for b in blocks)
    fi = np.full((len(blocks), K), -1, np.int32); fw = np.zeros((len(blocks), K), np.float32)
    for k, b in enumerate(blocks):
        fi[k, :len(b['manoFaces'])] = [f for f, _ in b['manoFaces']]; fw[k, :len(b['manoFaces'])] = [w for _, w in b['manoFaces']]
    pts, nrm = mf.site_points(np.nan_to_num(fit['vertices'], nan=0.), fit['faces'], fi, fw)
    pts[~fit['valid']] = np.nan; nrm[~fit['valid']] = np.nan
    wrist_R = np.stack([mf._rodrigues(p[0])[0] for p in fit['pose']]).astype(np.float32)
    # The SDK / 01 wrist point (tip_ik wrist = 01 fused wrist) sits ~20 mm from MANO's wrist joint (MANO's is deeper in
    # the carpus; the fit gives the wrist pair a low weight). One constant offset per segment in the MANO wrist frame
    # (median over frames with both), so wrist_point_sdk_m follows the MANO hand and matches the SDK / 01 definition;
    # the MANO wrist joint (joint 0) stays as it was.
    tw = np.asarray(src['source_wrist_position_reference_m'], float)
    tw_ok = np.asarray(src['source_wrist_valid'], bool) & fit['valid'] & np.isfinite(tw).all(1)
    local = np.einsum('nji,nj->ni', wrist_R.astype(float), tw - fit['trans'])
    wrist_offset = np.median(local[tw_ok], axis=0) if tw_ok.any() else np.full(3, np.nan)
    wrist_pt = fit['trans'] + np.einsum('nij,j->ni', wrist_R.astype(float), wrist_offset)
    wrist_pt[~fit['valid']] = np.nan
    wrist_pt_res = np.linalg.norm(wrist_pt - tw, axis=1) * 1000
    wrist_pt_res[~tw_ok] = np.nan
    arrays = dict(source_times_s=np.asarray(src['source_times_s'], float), mano_valid=fit['valid'],
                  joint_names=np.array(JOINT_NAMES), joint_axis_angle=fit['pose'].astype(np.float32),
                  wrist_rotation=wrist_R, wrist_translation_m=fit['trans'].astype(np.float32), mano_scale=np.array(fit['scale']),
                  mano_vertices_m=fit['vertices'], mano_faces=fit['faces'].astype(np.int32), mano_hand=np.array(hand),
                  fit_residual_mm=res.astype(np.float32), fit_point_pairs=np.array([f'{s}->{m}' for s, m in mf.PAIRS]),
                  finger_names=np.array(list(FINGER_POINTS)), finger_residual_mm=per_finger.astype(np.float32),
                  wrist_residual_mm=res[:, 0].astype(np.float32), fit_flagged=fit['flagged'],
                  site_ids=np.array([b['id'] for b in blocks]), site_layout_sha=np.array(lay['layoutSha256']),
                  site_mano_face_index=fi, site_mano_face_weight=fw, site_mano_point_m=pts.astype(np.float32),
                  site_mano_normal=nrm.astype(np.float32),
                  wrist_point_sdk_m=wrist_pt.astype(np.float32), wrist_point_offset_local_m=wrist_offset.astype(np.float32),
                  wrist_point_residual_mm=wrist_pt_res.astype(np.float32))
    r = res[fit['valid']]
    summary = dict(hand=hand, scale=round(fit['scale'], 4), frames=int(len(res)), fittedFrames=int(fit['valid'].sum()),
                   flaggedFrames=int(fit['flagged'].sum()),
                   fingerResidualMm=dict(median=round(float(np.nanmedian(r[:, 1:])), 2), p90=round(float(np.nanquantile(r[:, 1:], .9)), 2)),
                   perFingerMedianMm={f: round(float(np.nanmedian(per_finger[fit['valid'], k])), 2) for k, f in enumerate(FINGER_POINTS)},
                   wristResidualMedianMm=round(float(np.nanmedian(r[:, 0])), 2), mesh=mesh_info, sites=len(blocks),
                   wristPointSdk=dict(offsetLocalMm=[round(float(v) * 1000, 1) for v in wrist_offset],
                                      residualMedianMm=round(float(np.nanmedian(wrist_pt_res)), 2) if tw_ok.any() else None,
                                      residualP90Mm=round(float(np.nanquantile(wrist_pt_res, .9)), 2) if tw_ok.any() else None,
                                      note='wrist_point_sdk_m: SDK / 01 wrist definition on the MANO hand (constant offset per segment '
                                           'in the MANO wrist frame); the MANO wrist joint is unchanged'))
    inputs = dict(tipIk=dict(pointer=f'manifest-03-{SOURCE_METHOD}-30hz.json', jobId=src_row.get('jobId'),
                             arraysSha256=src_row.get('arraysSha256')),
                  touchMap=dict(id=glove['id'], version=glove['version'], sha256=glove['sha256'], hand=glove.get('hand'),
                                source=glove.get('source')),
                  touchWeights=dict(weightsSha256=W['weightsSha256'], algorithmVersion=W['algorithmVersion']),
                  manoModel=dict(hand=hand, pklSha256=fit['pklSha256']))
    ports = {'hand30.human_emf_tip_ik': src_row.get('arraysSha256'), 'touchMap': glove['sha256'],
             'touchWeights': W['weightsSha256'], 'manoModel': fit['pklSha256']}
    return arrays, summary, inputs, ports


def current_inputs(segment, glove=None):
    """The input hashes a run would record now (for freshness). glove: (body, info) already resolved by the caller."""
    from hand03_glove_map_read import for_segment
    import hand03_mano_fit as mf
    p = _data_root.viewer_data().parent / 'viewer/computed' / segment.key / f'manifest-03-{SOURCE_METHOD}-30hz.json'
    tip = json.loads(p.read_text(encoding='utf8')).get('arraysSha256') if p.is_file() else None
    body, glove = glove if glove is not None else for_segment(segment)
    hand = str(body.get('hand') or 'left').lower()
    return {'hand30.human_emf_tip_ik': tip, 'touchMap': glove['sha256'], 'touchWeights': glove['weightsSha256'],
            'manoModel': str(mf.model(hand)['pklSha256'])}


def run_segment(segment, d, check=lambda: None, *, publish_root=VIEW):
    manifest = d['manifest']
    arrays, summary, inputs, ports = compute(segment)
    check()
    job = secrets.token_hex(8)
    computed = _data_root.data_dir(publish_root) / 'viewer/computed' / segment.key
    out = computed / 'versions' / f'{job}-03-{METHOD_ID}'
    out.mkdir(parents=True, exist_ok=False)
    rel = lambda p: _data_root.rel(p, publish_root).as_posix()
    npz = out / f'{STEM}.npz'
    buf = io.BytesIO(); np.savez_compressed(buf, **arrays); npz.write_bytes(buf.getvalue())
    consumes = ['hand30.human_emf_tip_ik', 'touchMap', 'touchWeights', 'manoModel', 'sampling.frames']
    bind = dict(clip=segment.key, methodId=METHOD_ID, outputHz=30, consumes=consumes, deliverySha256=manifest['deliverySha256'],
                samplingIdentitySha256=manifest['samplingIdentitySha256'], inputPortsSha256=ports, handSide=summary['hand'],
                touchMapSha256=inputs['touchMap']['sha256'], frameCount=int(len(arrays['source_times_s'])))
    import sys
    compute_dir = str(publish_root / 'viewer/compute')
    if compute_dir not in sys.path:
        sys.path.append(compute_dir)
    from hand03_clean_v2 import prune_plan, prune_run
    stale, previous = prune_plan(computed, segment.key, METHOD_ID, out, computed / POINTER)
    receipt = dict(schema=SCHEMA, owner='03', status='complete', jobId=job, version=VERSION, arraysUrl=rel(npz),
                   arraysSha256=_sha(npz), summary=summary, inputs=inputs,
                   code=[dict(path=_data_root.rel(p, ROOT).as_posix(), sha256=_sha(p))
                         for p in (Path(__file__).resolve(), ROOT / 'scripts/hand03_mano_fit.py', ROOT / 'scripts/hand03_contact.py')],
                   prunedVersions=[p.name for p in stale], keptPreviousVersion=previous.name if previous else None, **bind)
    receipt_path = out / f'{STEM}.json'
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, allow_nan=False, indent=1), encoding='utf8')
    pointer = dict(schema=INDEX_SCHEMA, status='complete', owner='03', jobId=job, arraysUrl=rel(npz), arraysSha256=_sha(npz),
                   receiptUrl=rel(receipt_path), receiptSha256=_sha(receipt_path), **bind)
    from workflow_delivery_freshness import replace_pointer
    target = computed / POINTER
    replace_pointer(target, pointer, manifest, clip=segment.key, root=publish_root)
    prune_run(stale, computed, target)
    return pointer, summary
