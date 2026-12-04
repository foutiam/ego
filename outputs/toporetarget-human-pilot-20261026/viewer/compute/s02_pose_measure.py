"""02 per-exposure pose measurement (object_pose_measure_02, role prerequisite): FoundationPose both-eye per-exposure
measurements of the target on the 02 shared perception base, computed ONCE per segment and read by every 02 method
(S4 + touch, the vision-only evidence). Same measurement as the S4 tracker (s4_track.py): no touch, no hold, no graph.

  run:   s4_track.py on the base's masks + stereo depth cache (GPU, ~60-90 s);
  adopt: an existing S4 run's track (track/track.json, e.g. of S4 + touch v2) computed on the CURRENT base is copied
         into this method's version directory instead of recomputing (the measurement is touch independent).
Pointer manifest-02-pose-measure-30hz.json: trackUrl / trackSha256, consumes (base, support), counts, timing.
"""
import json
import os
from pathlib import Path
import shutil
import time

METHOD = 'object_pose_measure_02'
POINTER = 'manifest-02-pose-measure-30hz.json'
VERSION = ('pose-measure-02-v5-20261201 (EXO assist / visibility-gated multi-view polish available behind S02_EXO_ASSIST / S02_MULTIVIEW_POLISH, default off; recorded in the track devSwitches); v4-20261201 (generic symmetry group: discrete coset continuity + rotation-rate gate for every object, floor 20 deg, per-triangle silhouettes); v2-20261129 (s4_track: FoundationPose both-eye per-exposure measurement; eye / glove / depth '
           'consistency checks, one-eye position-only measurements, 01 unusable frames skipped)')


def run(seg, work):
    import os
    import s4_pipeline as S
    from s02_base import load_base
    t0 = time.perf_counter()
    work = Path(work)
    work.mkdir(parents=True, exist_ok=False)
    base = load_base(seg)
    S.load_view(seg)                                  # images extracted / delivery checked
    cmd = [S.PY['fpose'], '-u', S.VIEWER / 'compute' / 's4_track.py', '--clip', seg, '--segmentation',
           base['segmentationDir'], '--output', work / 'track']
    os.environ['S4_DEPTH_CACHE'] = str(base['depthPath'])
    try:
        track_s = S._run(cmd, work / 'track.log')
    finally:
        os.environ.pop('S4_DEPTH_CACHE', None)
    return dict(mode='computed', timing=dict(track=round(track_s, 1), total=round(time.perf_counter() - t0, 1)))


def adopt(seg, work, source_pointer='manifest-s4-touch-30hz.json'):
    """Copy the track of an existing S4 run on the current base (no GPU). Raises when it was not computed on it."""
    import workflow_02_seg as w
    from s02_base import load_base
    from s02_seg_source import url_path
    work = Path(work)
    work.mkdir(parents=True, exist_ok=False)
    p = w._result_dir(seg) / source_pointer
    row = json.loads(p.read_text(encoding='utf8'))
    base = load_base(seg)
    used = (row.get('consumes') or {}).get('object_perception_base')
    if not used or not w._same_result(w._result_dir(seg) / w.POINTERS['object_perception_base'], used):
        raise ValueError('the S4 run was not computed on the current 02 base: measure instead of adopting')
    src = url_path(row['v7ExposureUrl'], row).parent.parent / 'track'
    if not (src / 'track.json').is_file():
        raise ValueError(f'no track in {src}')
    shutil.copytree(src, work / 'track')
    return dict(mode='adopted', adoptedFrom=dict(pointer=source_pointer, methodId=row.get('methodId'), trackDir=str(src),
                                                 basePointerSha256=base['pointerSha256']), timing=dict(track=0., total=0.))


def publish(seg, work, info):
    import workflow_02_seg as w
    from workflow_segments import Segments
    from s02_base import load_base, _sha
    from s02_seg_source import result_dir, page_url, replace_file
    segment = Segments().resolve(seg)
    view = w.delivery(segment, {}, segment.session / 'calibration.json')
    work = Path(work)
    track_path = work / 'track' / 'track.json'
    track = json.loads(track_path.read_text(encoding='utf8'))
    if os.environ.get('S02_AXIS_SIGN_CONTINUITY') == '1' and not track.get('axisSpikes'):
        # dev opt-in (2026-11-30): isolated axis spikes flipped / rejected; long smooth runs untouched (s02_axis_sign)
        from s02_axis_sign import fix_spikes, CONFIG as SPIKE
        track['frames'], fixes = fix_spikes(track['frames'])
        track['axisSpikes'] = dict(SPIKE, fixes=fixes)
        track_path.write_text(json.dumps(track, ensure_ascii=False, default=float), encoding='utf8')
        info = dict(info, axisSpikes=dict(rule=SPIKE['rule'], count=len(fixes), exposures=[x['exposure'] for x in fixes]))
    bases = set()

    def rel(q):
        url, b = page_url(q)
        bases.add(b)
        return url
    base = load_base(seg)
    sup = result_dir(seg) / w.POINTERS['scene_support_02_base']
    frames = track['frames']
    # outputHz: the exposure grid rate, as the base pointer records it (s02_base.publish); a descriptive field, not
    # part of freshness / port hashes (older pointers without it stay current)
    pointer = dict(schema='ego-02-seg-result-v1', status='complete', clip=seg, methodId=METHOD, outputHz=30, role='prerequisite',
                   layer='tracking', solverVersion=VERSION, samplingIdentitySha256=view['samplingIdentitySha256'],
                   deliverySha256=view['deliverySha256'], frame='recording_world', worldId=view.get('worldId'), units='m',
                   recordedObjectId=view['objectId'], trackUrl=rel(track_path), trackSha256=_sha(track_path),
                   exposures=len(frames), measuredExposures=sum(bool(f.get('valid')) and bool(f.get('visual_update_accepted', True))
                                                                 for f in frames),
                   identityCounts={k: sum(f.get('identityState') == k for f in frames) for k in ('tracked', 'lost', 'recovered')},
                   objectModel=track.get('objectModel'), depthModel=track.get('depth'),
                   consumes=dict(object_perception_base=base['pointerSha256'],
                                 scene_support_02_base=_sha(sup) if sup.is_file() else None),
                   produces=['poseMeasurements'], **info,
                   **({'urlBase': 'dev'} if 'dev' in bases else {}))
    target = result_dir(seg) / POINTER
    tmp = target.with_suffix('.tmp')
    tmp.write_text(json.dumps(pointer, ensure_ascii=False, default=float), encoding='utf8')
    replace_file(tmp, target)
    return target


if __name__ == '__main__':
    import argparse
    import sys
    _here = Path(__file__).resolve().parent
    for _p in (str(_here.parents[2].parent / 'scripts'), str(_here.parents[2].parent / 'code'), str(_here)):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--clip', required=True)
    ap.add_argument('--work', required=True)
    ap.add_argument('--adopt', action='store_true', help='copy the current S4 + touch track instead of measuring')
    ap.add_argument('--publish', action='store_true')
    a = ap.parse_args()
    info = adopt(a.clip, a.work) if a.adopt else run(a.clip, a.work)
    if a.publish:
        info['pointer'] = str(publish(a.clip, a.work, info))
    print(json.dumps(info, default=str), flush=True)
