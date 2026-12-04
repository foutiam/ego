"""02 S1 identity evidence from 01 hand motion.

While the cup is held (fresh tactile contact) the target is near the hand; before the first hold it
stands where the hand will grasp it, after the last hold where the hand released it. A target mask
far from that place is on another object (normal-7: memory re-attached to a static thermos after
release). This works also when both
eyes agree on the wrong object, which the left-right offset check cannot see.

Hand sites: raw SDK nodes placed by the recorded 01 wrist pose (prepared hand.json, bound to the
shared source manifest), projected into each eye with the recorded fisheye calibration. Exposures
without a 01 wrist pose carry no hand evidence. No 03 output is read.

hand_evidence(clip)  -> per exposure: {'hold': bool, 'hand': [eye0 Nx2 | None, eye1 Nx2 | None]}
identity_flags(...)  -> pure numpy, also used inside the GPU segmenter.
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import json
from pathlib import Path
import sys

import numpy as np

VIEWER = Path(__file__).resolve().parents[1]
ROOT = VIEWER.parents[2]
PAGE = VIEWER.parent
CONFIG = dict(tactile_counts=40., tactile_max_age_s=.12, far_diameters=1.3, far_min_px=60., min_hold_run=3, max_anchor_gap_s=.5)


def hand_evidence(clip):
    """01 hand sites projected per eye, and the tactile hold flag, per exposure."""
    sys.path[:0] = [str(VIEWER / 'compute'), str(ROOT / 'code'), str(ROOT / 'scripts')]
    import cv2
    from v7_source_inputs import SourceInputs
    from generic_cup_estimator import CupModel
    from ego_capture.hand_openxr_tracking import project_points
    from s1_static_segments import hand_sites, read
    src = SourceInputs(clip, allow_target_mismatch=True)
    base = read(_data_root.viewer_data() / 'computed' / clip / 'manifest-30hz.json')
    times = np.array([r['time_s'] for r in src.rows])
    sites, binding = hand_sites(base, times, src.rows)
    row, eyes = src.exposure(0)
    model = CupModel(src.shape, src.calibration, cv2.imread(eyes[0]['source_image']).shape[1])
    s = src.sensor
    counts = np.nan_to_num(np.abs(np.asarray(s['finger_delta_counts'], float)), nan=0.).max(1)
    age = np.asarray(s['pressure_age_s'], float)
    hold = (counts >= CONFIG['tactile_counts']) & np.isfinite(age) & (age <= CONFIG['tactile_max_age_s'])
    # Where the target must be: with the hand while held; at the grasp place before the first
    # hold; at the release place after the last hold (hand sites of the nearest held exposure
    # with a 01 wrist pose, expressed in the recording frame and seen from the current camera).
    held = np.flatnonzero(hold & np.array([q is not None for q in sites]))
    out = []
    for i, r in enumerate(src.rows):
        hand = [None, None]
        if hold[i] and sites[i] is not None:
            p, phase = sites[i], 'held'
        elif len(held):
            j = held[np.argmin(np.abs(held - i))]
            p = sites[j] if abs(times[j] - times[i]) <= CONFIG['max_anchor_gap_s'] or j in (held[0], held[-1]) else None
            phase = 'before_grasp' if i < held[0] else 'after_release' if i > held[-1] else 'between_holds'
            if phase == 'between_holds' and abs(times[j] - times[i]) > CONFIG['max_anchor_gap_s']:
                p = None
        else:
            p, phase = None, 'no_hold'
        if p is not None and r['camera'].get('valid'):
            R = np.asarray(r['camera']['R_cam_from_reference'], float)
            t = np.asarray(r['camera']['t_cam_from_reference_m'], float)
            cam0 = p @ R.T + t
            for k, xyz in ((0, cam0), (1, cam0 @ model.r10.T + model.t10)):
                if (xyz[:, 2] > .05).all():
                    uv = project_points(xyz, model.cams[k])
                    if np.isfinite(uv).all():
                        hand[k] = uv.tolist()
        out.append(dict(index=i, hold=bool(hold[i]), phase=phase, hand=hand))
    return out, binding


def identity_flags(frames_eye, evidence, eye):
    """Exposures where this eye's target mask is far from where the 01 hand says the target is.

    frames_eye: per exposure dict(mask_box=[x0,y0,x1,y1] | None, pixels=int)
    Only runs of >= min_hold_run consecutive flagged hold exposures are returned (single
    exposures near a hand gap are not identity evidence).
    """
    flagged = []
    for i, (f, ev) in enumerate(zip(frames_eye, evidence)):
        hand = ev['hand'][eye]
        if hand is None or not f.get('mask_box'):
            continue
        b = f['mask_box']
        c = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
        diameter = 2 * np.sqrt(max(f.get('pixels', 0), 1) / np.pi)
        # Distance to the centre of the hand sites (the held/placed cup sits within the hand span).
        d = float(np.linalg.norm(np.asarray(hand).mean(0) - c))
        if d > max(CONFIG['far_min_px'], CONFIG['far_diameters'] * diameter):
            flagged.append(dict(index=i, eye=eye, handDistancePx=d, maskDiameterPx=float(diameter)))
    keep, run = [], []
    for f in flagged + [None]:
        if f is not None and run and f['index'] == run[-1]['index'] + 1:
            run.append(f)
            continue
        if len(run) >= CONFIG['min_hold_run']:
            keep += run
        run = [f] if f is not None else []
    return keep


def nearest_box_to_hand(detections, hand, avoid_boxes, min_score):
    """The strongest cup text box whose centre is closest to the hand (re-detection for an identity flag)."""
    def box_iou(a, b):
        ix = max(0., min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0., min(a[3], b[3]) - max(a[1], b[1]))
        inter = ix * iy
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / union if union > 0 else 0.
    best = None
    for d in detections:
        if d['score'] < min_score or any(box_iou(d['box'], a) > .3 for a in avoid_boxes):
            continue
        b = d['box']
        c = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
        dist = float(np.min(np.linalg.norm(np.asarray(hand) - c, axis=1)))
        key = (dist, -d['score'])
        if best is None or key < best[0]:
            best = (key, d)
    return best[1] if best else None


def check_run(clip, raw_masks_path):
    """Post-hoc identity check of a saved S1 raw-mask run (both eyes)."""
    raw = json.loads(Path(raw_masks_path).read_text(encoding='utf8'))
    evidence, _ = hand_evidence(clip)
    hold = [e for e in evidence if e['hold']]
    result = dict(clip=clip, run=str(raw_masks_path), holdExposures=len(hold), eyes=[])
    for e in raw['eyes']:
        k = e['eye']
        flags = identity_flags(e['frames'], evidence, k)
        usable = sum(1 for f, ev in zip(e['frames'], evidence) if ev['hand'][k] is not None and f.get('mask_box'))
        result['eyes'].append(dict(eye=k, checkedExposures=usable, flagged=len(flags),
                                   flaggedIndices=[f['index'] for f in flags]))
    return result


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clip', required=True)
    p.add_argument('--raw', nargs='+', required=True)
    a = p.parse_args()
    for r in a.raw:
        res = check_run(a.clip, r)
        print(json.dumps(dict(run=Path(r).parents[1].name, hold=res['holdExposures'],
                              eyes=[(e['eye'], e['checkedExposures'], e['flagged'], e['flaggedIndices'][:8]) for e in res['eyes']])))
