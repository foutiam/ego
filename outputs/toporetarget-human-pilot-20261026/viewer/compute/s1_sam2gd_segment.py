"""S1 stage A: GPU SAM 2.1 video-memory masks with Grounding DINO text boxes.

Runs in the isolated runtime/envs/perception-gpu environment. It reads only a
prompts.json written by s1_sam2gd_masks.py (source image paths, exclusion
paths, same-exposure model-projection boxes and an optional saved target click)
and writes raw per-eye binary masks plus an audit. It never reads object poses
from earlier tracking results. Masks are algorithm estimates, not annotations.
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np

# 2026-12-01: code / model locations through scripts/data_root (EGO_CODE_ROOT / EGO_MODELS_ROOT; same paths by default)
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'scripts'))
import data_root  # noqa: E402
ROOT = data_root.code_root()
SAM2_SOURCE = _data_root.data_workspace() / 'outputs/retarget-cup-motion-20261018/vendor/sam2-source'
MODELS = data_root.models_root()
SAM2_VARIANTS = {
    'large': ('configs/sam2.1/sam2.1_hiera_l.yaml', 'sam2.1/sam2.1_hiera_large.pt'),
    'base_plus': ('configs/sam2.1/sam2.1_hiera_b+.yaml', 'sam2.1/sam2.1_hiera_base_plus.pt'),
}
GDINO_DIR = MODELS / 'grounding-dino-base'
CONFIG = dict(text='a white cup.', box_threshold=.20, text_threshold=.20,
              confident_box_score=.35, drift_iou=.35, max_redetect_prompts=16, redetect_rounds=2,
              redetect_stride=15, min_mask_pixels=80, max_image_fraction=.08,
              keep_component_fraction=.15, max_box_image_fraction=.10,
              identity_aspect_change=.30, identity_drift_frames=8, identity_search_px=250,
              stereo_jump_min_px=60, stereo_jump_diameters=1.0, motion_prompt_spacing=6, default_second_eye_offset_px=(30, 31), stereo_repair_rounds=2, stereo_prompt_spacing=5)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def box_iou(a, b):
    if a is None or b is None:
        return 0.
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0., x1 - x0) * max(0., y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.


def mask_box(mask):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def box_center(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


class Detector:
    """Grounding DINO through the HF transformers implementation (safetensors weights)."""

    def __init__(self, device):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.torch, self.device = torch, device
        self.processor = AutoProcessor.from_pretrained(str(GDINO_DIR), local_files_only=True)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            str(GDINO_DIR), local_files_only=True, use_safetensors=True).to(device).eval()

    def __call__(self, images_bgr, text):
        torch = self.torch
        rgb = [cv2.cvtColor(i, cv2.COLOR_BGR2RGB) for i in images_bgr]
        inputs = self.processor(images=rgb, text=[text] * len(rgb), return_tensors='pt').to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)
        results = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, box_threshold=CONFIG['box_threshold'],
            text_threshold=CONFIG['text_threshold'], target_sizes=[i.shape[:2] for i in rgb])
        out = []
        for r in results:
            out.append([dict(box=[float(v) for v in b.tolist()], score=float(s), label=str(l))
                        for b, s, l in zip(r['boxes'].cpu(), r['scores'].cpu(), r['labels'])])
        return out


def choose_target_boxes(detections, frames, shape):
    """Pick per-frame target boxes consistent with the projection hint and temporal track."""
    h, w = shape
    chosen, previous = [], None
    for dets, frame in zip(detections, frames):
        proj = frame.get('projection_box')
        best, best_rank = None, -1.
        for d in dets:
            b = d['box']
            area = (b[2] - b[0]) * (b[3] - b[1])
            if area > CONFIG['max_box_image_fraction'] * h * w:
                continue
            rank = d['score']
            consistent = False
            if proj is not None:
                overlap = box_iou(b, proj)
                near = np.linalg.norm(box_center(b) - box_center(proj)) < 1.5 * max(proj[2] - proj[0], proj[3] - proj[1])
                consistent = overlap > .05 or near
                rank += .6 * overlap + (.1 if near else 0.)
            if previous is not None:
                gap = np.linalg.norm(box_center(b) - box_center(previous))
                size = max(previous[2] - previous[0], previous[3] - previous[1])
                if gap < 1.5 * size:
                    consistent = True
                    rank += .15
            if proj is None and previous is None:
                consistent = True
            if consistent and rank > best_rank:
                best, best_rank = dict(d, rank=rank, projection_iou=box_iou(b, proj)), rank
        chosen.append(best)
        if best is not None and best['score'] >= CONFIG['confident_box_score']:
            previous = best['box']
    return chosen


class Segmenter:
    def __init__(self, variant, device):
        import torch
        sys.path.insert(0, str(SAM2_SOURCE))
        from sam2.build_sam import build_sam2_video_predictor
        config, checkpoint = SAM2_VARIANTS[variant]
        self.checkpoint = MODELS / checkpoint
        self.torch = torch
        self.predictor = build_sam2_video_predictor(config, str(self.checkpoint), device=device,
                                                    apply_postprocessing=False, vos_optimized=False)
        self.variant = variant

    def run(self, frame_dir, prompts):
        """prompts: {frame_index: [dict(obj_id, box or None, points, labels)]}; returns {obj: {frame: mask}}."""
        torch = self.torch
        masks = {}
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            state = self.predictor.init_state(str(frame_dir), offload_video_to_cpu=True,
                                              offload_state_to_cpu=True, async_loading_frames=False)
            for index, items in sorted(prompts.items()):
                for p in items:
                    kwargs = dict(inference_state=state, frame_idx=int(index), obj_id=int(p['obj_id']))
                    if p.get('box') is not None:
                        kwargs['box'] = np.asarray(p['box'], np.float32)
                    if p.get('points'):
                        kwargs['points'] = np.asarray(p['points'], np.float32)
                        kwargs['labels'] = np.asarray(p['labels'], np.int32)
                    self.predictor.add_new_points_or_box(**kwargs)
            start = min(prompts)
            for reverse in (False, True):
                for index, ids, logits in self.predictor.propagate_in_video(state, start_frame_idx=start, reverse=reverse):
                    for k, obj in enumerate(ids):
                        masks.setdefault(int(obj), {})[int(index)] = (logits[k, 0] > 0).float().cpu().numpy().astype(bool)
            self.predictor.reset_state(state)
            del state
        return masks


def clean_mask(mask, exclusion):
    mask = mask & ~exclusion
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'), 8)
    if count <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.flatnonzero(areas >= CONFIG['keep_component_fraction'] * areas.max()) + 1
    return np.isin(labels, keep)


def _centroid(mask):
    ys, xs = np.nonzero(mask)
    return np.array([xs.mean(), ys.mean()]) if len(xs) else None


def drift_frames(target, distractors, detections, n):
    """Track-continuity check: lost masks or jumps to another place, with a re-detection box.

    A re-detection box must continue the last good target mask (box overlap or
    nearby centre) and must not coincide with a tracked distractor object.
    """
    flagged, last_good = [], None
    for i in range(n):
        m = target.get(i)
        pixels = int(m.sum()) if m is not None else 0
        box = mask_box(m) if pixels else None
        lost = pixels < CONFIG['min_mask_pixels']
        jumped = False
        if not lost and last_good is not None and i - last_good[0] <= 10:
            diameter = 2 * np.sqrt(max(pixels, last_good[2]) / np.pi)
            jumped = (np.linalg.norm(_centroid(m) - last_good[3]) > 1.0 * diameter and
                      box_iou(box, last_good[1]) < .1)
        if (lost or jumped) and last_good is not None and i - last_good[0] <= 10:
            ref = last_good[1]
            size = max(ref[2] - ref[0], ref[3] - ref[1])
            best = None
            for d in detections[i]:
                if d['score'] < CONFIG['confident_box_score'] - .1:
                    continue
                b = d['box']
                cont = box_iou(b, ref) >= .2 or np.linalg.norm(box_center(b) - box_center(ref)) < .75 * size
                clash = any(box_iou(b, mask_box(dm[i])) > .3 for dm in distractors.values()
                            if i in dm and dm[i].sum() >= CONFIG['min_mask_pixels'])
                if cont and not clash and (best is None or d['score'] > best['score']):
                    best = d
            flagged.append(dict(index=i, reason='lost' if lost else 'jump', box=best['box'] if best else None,
                                score=best['score'] if best else None))
            continue
        if not lost:
            last_good = (i, box, pixels, _centroid(m))
    flagged += identity_drift(target, distractors, detections, n, {f['index'] for f in flagged})
    return flagged


def identity_drift(target, distractors, detections, n, already):
    """Slow target switches (e.g. memory sliding onto a tape roll): no cup text box supports the mask
    and the mask shape (box aspect) departs from the anchor shape for several frames. The re-detection
    box is the strongest cup box that is not the current mask and not a tracked distractor."""
    out, run, anchor_aspect, last_supported = [], 0, None, None
    for i in range(n):
        m = target.get(i)
        box = mask_box(m) if m is not None and m.sum() >= CONFIG['min_mask_pixels'] else None
        if box is None:
            run = 0
            continue
        aspect = (box[3] - box[1]) / max(1., box[2] - box[0])
        support = max((box_iou(box, d['box']) for d in detections[i] if d['score'] >= .25), default=0.)
        if anchor_aspect is None:
            anchor_aspect = aspect
        if support >= .3:
            last_supported = box
        suspicious = support < .1 and abs(aspect / anchor_aspect - 1) > CONFIG['identity_aspect_change']
        run = run + 1 if suspicious else 0
        if run == CONFIG['identity_drift_frames'] and i not in already:
            best = None
            for d in detections[i]:
                b = d['box']
                if d['score'] < CONFIG['confident_box_score'] or box_iou(b, box) > .1:
                    continue
                if any(box_iou(b, mask_box(dm[i])) > .3 for dm in distractors.values()
                       if i in dm and dm[i].sum() >= CONFIG['min_mask_pixels']):
                    continue
                if last_supported is not None and np.linalg.norm(box_center(b) - box_center(last_supported)) > CONFIG['identity_search_px']:
                    continue
                if best is None or d['score'] > best['score']:
                    best = d
            out.append(dict(index=i, reason='identity_drift', box=best['box'] if best else None,
                            score=best['score'] if best else None, text_box_support=support,
                            aspect_ratio_change=aspect / anchor_aspect))
    return out


def separate_support(anchor_mask, prompt, items):
    """If the anchor target mask includes a support under the cup, split the anchor prompts in place.

    Uses the 02 width rule (s12_silhouette_stereo.trim_support): below the rim a cup silhouette only
    narrows, so a lower part wider again than the rim is a support. Returns the split record or None.
    """
    from s12_silhouette_stereo import trim_support
    if anchor_mask is None or anchor_mask.sum() < CONFIG['min_mask_pixels']:
        return None
    cup, _, info = trim_support(anchor_mask)
    if not info.get('trimmed') or cup.sum() < CONFIG['min_mask_pixels']:
        return None
    removed = anchor_mask & ~cup
    ys, xs = np.nonzero(removed)
    low = ys >= np.percentile(ys, 60)
    negative = [float(xs[low].mean()), float(ys[low].mean())]
    prompt['box'] = mask_box(cup)
    prompt['points'] = [q for q, l in zip(prompt['points'], prompt['labels']) if l == 1 and cup[int(q[1]), int(q[0])]]
    prompt['labels'] = [1] * len(prompt['points'])
    prompt['points'].append(negative)
    prompt['labels'].append(0)
    prompt['support_split'] = dict(info, negativePoint=negative)
    items.append(dict(obj_id=max(p['obj_id'] for p in items) + 1, box=mask_box(removed), points=[], labels=[],
                      role='support_under_target'))
    return prompt['support_split']


def stereo_identity_flags(eyes):
    """Frames where the two eyes' target masks are not the same object.

    The left-right centroid offset of one object changes only with depth. An offset further than a
    mask diameter (and 60 px) from the clip median means one eye switched objects.
    The wrong eye is the one whose own centroid jumped more since the last consistent frame.
    """
    def cent(fr):
        m = cv2.imread(fr['mask'], cv2.IMREAD_GRAYSCALE) if fr['pixels'] >= CONFIG['min_mask_pixels'] else None
        if m is None:
            return None, None
        ys, xs = np.nonzero(m > 0)
        return np.array([xs.mean(), ys.mean()]), 2 * np.sqrt(len(xs) / np.pi)
    a = [cent(f) for f in eyes[0]['frames']]
    b = [cent(f) for f in eyes[1]['frames']]
    n = len(a)
    delta = np.full((n, 2), np.nan)
    size = np.full(n, np.nan)
    for i in range(n):
        if a[i][0] is not None and b[i][0] is not None:
            delta[i] = a[i][0] - b[i][0]
            size[i] = max(a[i][1], b[i][1])
    ok = np.isfinite(delta[:, 0])
    if ok.sum() < 5:
        return []
    # Reference offset: clip-wide median (most frames follow one object in both eyes); the offset
    # of one object only varies with depth, by less than a mask diameter over a clip.
    med = np.tile(np.median(delta[ok], axis=0), (n, 1))
    dev = np.linalg.norm(delta - med, axis=1)
    good = ok & ~(dev > np.maximum(CONFIG['stereo_jump_min_px'], CONFIG['stereo_jump_diameters'] * size))
    flags = []
    last = None
    for i in range(n):
        if not ok[i]:
            continue
        if good[i]:
            last = i
            continue
        if not np.isfinite(med[i, 0]):
            continue
        # An eye whose target mask sits on one of its own competing (non-target) tracks is wrong;
        # otherwise the eye whose own centroid jumped more since the last consistent frame.
        on_other = [max((box_iou(eyes[k]['frames'][i]['mask_box'], o) for o in eyes[k]['frames'][i].get('competing_boxes', [])),
                        default=0.) for k in (0, 1)]
        if max(on_other) >= .3 and min(on_other) < .3:
            wrong, basis = int(np.argmax(on_other)), 'target_on_competing_track'
        elif last is not None:
            jump = [np.linalg.norm(x[i][0] - x[last][0]) for x in (a, b)]
            wrong, basis = int(np.argmax(jump)), 'larger_centroid_jump'
        else:
            wrong, basis = None, None
        box = None
        if wrong is not None:
            other = eyes[1 - wrong]['frames'][i]['mask_box']
            shift = med[i] if wrong == 1 else -med[i]
            box = [other[0] - shift[0], other[1] - shift[1], other[2] - shift[0], other[3] - shift[1]]
            box = [float(v) for v in box]
        flags.append(dict(index=i, wrong_eye=wrong, basis=basis, competingOverlap=on_other,
                          offset_jump_px=float(dev[i]), mask_diameter_px=float(size[i]),
                          transfer_box=box))
    return [f for f in flags if f['wrong_eye'] is not None]


def motion_flags(eye, frames, target, distractors, detections, n):
    """Identity flags from 01 hand evidence (s1_motion_identity), with a re-detection box near the hand."""
    from s1_motion_identity import identity_flags, nearest_box_to_hand
    if not any(f.get('target_hand_2d') for f in frames):
        return []
    summary = []
    for i in range(n):
        m = target.get(i)
        px = int(m.sum()) if m is not None else 0
        summary.append(dict(mask_box=mask_box(m) if px >= CONFIG['min_mask_pixels'] else None, pixels=px))
    evidence = [dict(hand={eye: f.get('target_hand_2d')}) for f in frames]
    out, last = [], None
    for f in identity_flags(summary, evidence, eye):
        i = f['index']
        if last is not None and i - last < CONFIG['motion_prompt_spacing']:
            continue
        avoid = [mask_box(dm[i]) for dm in distractors.values() if i in dm and dm[i].sum() >= CONFIG['min_mask_pixels']]
        if summary[i]['mask_box']:
            avoid.append(summary[i]['mask_box'])
        best = nearest_box_to_hand(detections[i], frames[i]['target_hand_2d'], avoid, .25)
        out.append(dict(index=i, reason='motion_identity', box=best['box'] if best else None,
                        score=best['score'] if best else None, handDistancePx=f['handDistancePx']))
        last = i
    return out


def second_eye_anchor(first, prompts):
    """Anchor of the second eye: the first eye's anchor mask moved by the expected left-right offset
    (the same-exposure projection offset, else the default recording offset)."""
    anchor = first['anchor']
    box = first['frames'][anchor]['mask_box']
    if box is None:
        return anchor, None
    eyes = prompts['frames'][anchor]['eyes']
    if eyes[0].get('projection_center') and eyes[1].get('projection_center'):
        shift = np.subtract(eyes[1]['projection_center'], eyes[0]['projection_center'])
    else:
        shift = np.asarray(CONFIG['default_second_eye_offset_px'], float)
    return anchor, [box[0] + shift[0], box[1] + shift[1], box[2] + shift[0], box[3] + shift[1]]


def segment_eye(eye, frames, detector, segmenter, work, anchor, click, extra_prompts=None, anchor_hint=None):
    n = len(frames)
    images = [cv2.imread(f['source_image']) for f in frames]
    if any(i is None for i in images):
        raise ValueError('source image unreadable')
    shape = images[0].shape[:2]
    frame_dir = work / f'eye{eye}-frames'
    if frame_dir.exists():
        shutil.rmtree(frame_dir)
    frame_dir.mkdir(parents=True)
    for i, f in enumerate(frames):
        shutil.copyfile(f['source_image'], frame_dir / f'{i:05d}.jpg')
    t0 = time.perf_counter()
    detections = []
    for s in range(0, n, 2):
        detections += detector(images[s:s + 2], CONFIG["text"])
    detect_seconds = time.perf_counter() - t0
    print(json.dumps(dict(eye=eye, stage='grounding_dino', seconds=round(detect_seconds, 1))), flush=True)
    # Anchor selection only; later identity follows the SAM2 memory track.
    targets = choose_target_boxes(detections, frames, shape)
    # Anchor: the saved target exposure, or the earliest strongly detected exposure.
    if anchor is None:
        scores = [t['rank'] if t else -1 for t in targets]
        top = max(scores)
        if top < 0:
            raise ValueError('no grounded target box in this eye')
        anchor = next(i for i, s in enumerate(scores) if s >= .9 * top)
    prompt = dict(box=targets[anchor]['box'] if targets[anchor] else None, points=[], labels=[])
    if anchor_hint is not None and click is None:
        # Second eye: the anchor comes from the first eye's anchor mask moved by the stereo offset,
        # not from an independent text-box choice (normal-7 right eye anchored on the thermos).
        cands = [(box_iou(d['box'], anchor_hint), d) for d in detections[anchor] if d['score'] >= .25]
        iou, best = max(cands, key=lambda x: x[0], default=(0., None))
        prompt['box'] = best['box'] if iou >= .2 else [float(v) for v in anchor_hint]
        prompt['points'] = [[(anchor_hint[0] + anchor_hint[2]) / 2, (anchor_hint[1] + anchor_hint[3]) / 2]]
        prompt['labels'] = [1]
        prompt['stereo_anchor_hint'] = dict(hint=[float(v) for v in anchor_hint], textBoxIoU=float(iou))
    elif click is not None:
        prompt['points'], prompt['labels'] = [click], [1]
        if prompt['box'] is not None and not (prompt['box'][0] <= click[0] <= prompt['box'][2]
                                              and prompt['box'][1] <= click[1] <= prompt['box'][3]):
            prompt['box'] = None
    elif frames[anchor].get('projection_center') is not None and prompt['box'] is not None:
        c = frames[anchor]['projection_center']
        if prompt['box'][0] <= c[0] <= prompt['box'][2] and prompt['box'][1] <= c[1] <= prompt['box'][3]:
            prompt['points'], prompt['labels'] = [c], [1]
    if prompt['box'] is None and not prompt['points']:
        raise ValueError('anchor exposure has neither a grounded box nor a target point')
    prompt['obj_id'] = 1
    distractor_prompts = []
    if prompt['box'] is not None:
        for d in sorted(detections[anchor], key=lambda d: -d['score']):
            if (len(distractor_prompts) < 3 and d['score'] >= CONFIG['confident_box_score'] - .05 and
                    box_iou(d['box'], prompt['box']) < .1 and
                    all(box_iou(d['box'], x['box']) < .5 for x in distractor_prompts)):
                distractor_prompts.append(dict(obj_id=2 + len(distractor_prompts), box=d['box'], points=[], labels=[],
                                               role='competing_non_target_text_box'))
    prompts = {anchor: [prompt] + distractor_prompts}
    for i, box in (extra_prompts or {}).items():
        if int(i) != anchor:
            prompts[int(i)] = [dict(obj_id=1, box=box, points=[], labels=[], redetection=True, stereo_transfer=True)]
    rounds = []
    t1 = time.perf_counter()
    result = segmenter.run(frame_dir, prompts)
    support = separate_support(result.get(1, {}).get(anchor), prompt, prompts[anchor])
    if support is not None:
        # The anchor mask holds the cup and the disc/coaster under it. Without this the memory
        # track keeps the support after the cup is lifted (normal-7). Re-prompt the cup alone
        # and track the support as its own competing object.
        result = segmenter.run(frame_dir, prompts)
    for r in range(CONFIG['redetect_rounds']):
        target = result.get(1, {})
        distractors = {k: v for k, v in result.items() if k != 1}
        flagged = motion_flags(eye, frames, target, distractors, detections, n) + drift_frames(target, distractors, detections, n)
        added = []
        for f in flagged:
            if len(added) + sum(1 for v in prompts.values() for p in v if p.get('redetection')) >= CONFIG['max_redetect_prompts']:
                break
            i = f['index']
            if f['box'] is None or i in prompts or any(abs(i - j) < 3 for j in added):
                continue
            prompts[i] = [dict(obj_id=1, box=f['box'], points=[], labels=[], redetection=True)]
            added.append(i)
        rounds.append(dict(round=r, drift=flagged, added_prompts=added))
        print(json.dumps(dict(eye=eye, stage='sam2_round', round=r, drift=len(flagged), added=added,
                              seconds=round(time.perf_counter() - t1, 1))), flush=True)
        if not added:
            break
        result = segmenter.run(frame_dir, prompts)
    masks = result.get(1, {})
    sam_seconds = time.perf_counter() - t1
    out_dir = work.parent / f'eye{eye}'
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir()
    per_frame = []
    for i, f in enumerate(frames):
        exclusion = np.zeros(shape, bool)
        for key in ('occluder_path', 'marker_exclusion_path'):
            if f.get(key):
                e = cv2.imread(f[key], cv2.IMREAD_GRAYSCALE)
                if e is None or e.shape != shape:
                    raise ValueError('invalid exclusion ' + key)
                exclusion |= e > 0
        raw = masks.get(i, np.zeros(shape, bool))
        mask = clean_mask(raw, exclusion)
        path = out_dir / f'{i:05d}.png'
        cv2.imwrite(str(path), mask.astype(np.uint8) * 255)
        mb = mask_box(mask)
        # Diagnostic only: the text box that best supports the final mask (any 'white cup' box).
        t = max(((dict(d, iou=box_iou(mb, d['box'])) for d in detections[i]) if mb else ()),
                key=lambda d: d['iou'], default=None)
        proj = frames[i].get('projection_box')
        others = [mask_box(dm[i]) for k, dm in result.items() if k != 1 and i in dm
                  and dm[i].sum() >= CONFIG['min_mask_pixels']]
        per_frame.append(dict(index=i, mask=str(path), mask_sha256=sha(path), pixels=int(mask.sum()),
                              competing_boxes=others,
                              raw_pixels=int(raw.sum()), excluded_pixels=int((raw & exclusion).sum()),
                              mask_box=mb, target_box=t['box'] if t else None,
                              target_score=t['score'] if t else None,
                              target_projection_iou=box_iou(mb, proj) if (mb and proj) else None,
                              mask_target_box_iou=t['iou'] if t else None,
                              detections=len(detections[i]), prompt=i in prompts,
                              redetection_prompt=any(p.get('redetection') for p in prompts.get(i, [])),
                              propagation='prompt' if i in prompts else
                              ('backward_from_later_prompt' if i < min(prompts) else 'forward_with_memory'),
                              uses_later_frames=i < max(prompts)))
    shutil.rmtree(frame_dir)
    return dict(eye=eye, anchor=anchor, anchor_prompt=prompt, distractor_prompts=distractor_prompts, prompt_frames=sorted(prompts), rounds=rounds,
                detect_seconds=detect_seconds, sam_seconds=sam_seconds, frames=per_frame)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prompts', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--sam', choices=sorted(SAM2_VARIANTS), default='large')
    args = parser.parse_args()
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('S1 requires the local CUDA GPU; no CPU fallback')
    if shutil.disk_usage(ROOT).free < 10 * 1024 ** 3:
        raise RuntimeError('Active drive must retain 10 GiB')
    prompts = json.loads(args.prompts.read_text(encoding='utf8'))
    output = args.output
    output.mkdir(parents=False, exist_ok=False)
    work = output / '_work'
    work.mkdir()
    torch.cuda.reset_peak_memory_stats()
    # Fail instead of silently spilling into shared system memory on this 12 GB laptop GPU.
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get('S1_GPU_FRACTION', '0.6')), 0)
    started = time.perf_counter()
    detector = Detector('cuda')
    segmenter = Segmenter(args.sam, 'cuda')
    load_seconds = time.perf_counter() - started
    eyes, calls = [], {}
    for eye in (0, 1):
        frames = [f['eyes'][eye] for f in prompts['frames']]
        anchor = prompts.get('anchor_index')
        click = prompts.get('anchor_click') if eye == 0 else None
        if anchor is not None and eye == 1:
            click = None
        hint = None
        if eye == 1:
            anchor, hint = second_eye_anchor(eyes[0], prompts)
        calls[eye] = dict(anchor=anchor, click=click, anchor_hint=hint)
        eyes.append(segment_eye(eye, frames, detector, segmenter, work, anchor, click, anchor_hint=hint))
    # Stereo identity check: both eyes must follow the same object. A one-eye switch onto another
    # white object (normal-7: the thermos) shows as a jump of the left-right mask offset. The wrong
    # eye is re-prompted with the other eye's box moved by the local left-right offset.
    stereo_repairs = []
    for _ in range(CONFIG['stereo_repair_rounds']):
        flags = stereo_identity_flags(eyes)
        extras = {0: {}, 1: {}}
        for f in flags:
            if f['transfer_box'] is not None and len(extras[f['wrong_eye']]) < CONFIG['max_redetect_prompts']:
                if all(abs(f['index'] - j) >= CONFIG['stereo_prompt_spacing'] for j in extras[f['wrong_eye']]):
                    extras[f['wrong_eye']][f['index']] = f['transfer_box']
        stereo_repairs.append(dict(flags=flags, prompts={k: sorted(v) for k, v in extras.items()}))
        if not any(extras.values()):
            break
        for eye in (0, 1):
            if extras[eye]:
                frames = [f['eyes'][eye] for f in prompts['frames']]
                eyes[eye] = segment_eye(eye, frames, detector, segmenter, work, calls[eye]['anchor'], calls[eye]['click'],
                                        anchor_hint=calls[eye]['anchor_hint'], extra_prompts={**{i: b for i, b in eyes[eye].get('stereo_prompts', {}).items()},
                                                       **extras[eye]})
                eyes[eye]['stereo_prompts'] = {**eyes[eye].get('stereo_prompts', {}), **extras[eye]}
    remaining = stereo_identity_flags(eyes)
    from s1_motion_identity import identity_flags
    motion_remaining = []
    for e in eyes:
        evidence = [dict(hand={e['eye']: f['eyes'][e['eye']].get('target_hand_2d')}) for f in prompts['frames']]
        motion_remaining += identity_flags(e['frames'], evidence, e['eye'])
    shutil.rmtree(work)
    gdino_files = sorted(p for p in GDINO_DIR.iterdir() if p.is_file())
    report = dict(schema='s1-sam2gd-raw-masks-v1', status='complete', clip=prompts['clip'],
                  promptsSha256=sha(args.prompts), config=CONFIG,
                  segmentationModel=dict(backend='s1_sam2.1_video_memory_grounding_dino', variant=args.sam,
                                         sam2_source=str(SAM2_SOURCE), sam2_checkpoint=str(segmenter.checkpoint),
                                         sam2_checkpoint_sha256=sha(segmenter.checkpoint),
                                         grounding_dino=str(GDINO_DIR),
                                         grounding_dino_sha256={p.name: sha(p) for p in gdino_files if p.suffix in ('.safetensors', '.json')},
                                         device='cuda', autocast='bfloat16', torch=torch.__version__,
                                         gpu=torch.cuda.get_device_name(0)),
                  eyes=eyes, frameCount=len(prompts['frames']), stereoIdentityRepairs=stereo_repairs,
                  stereoIdentityRemainingFlags=remaining, motionIdentityRemainingFlags=motion_remaining,
                  modelLoadSeconds=load_seconds, totalGpuStageSeconds=time.perf_counter() - started,
                  peakVramBytes=int(torch.cuda.max_memory_allocated()),
                  peakVramReservedBytes=int(torch.cuda.max_memory_reserved()),
                  old_object_pose_inputs=False, mask_is_human_annotation=False, independent_ground_truth=False)
    (output / 'raw-masks.json').write_text(json.dumps(report, indent=1), encoding='utf8')
    print(json.dumps(dict(output=str(output), seconds=report['totalGpuStageSeconds'],
                          peak_vram_gb=report['peakVramBytes'] / 1e9,
                          prompts=[e['prompt_frames'] for e in eyes])), flush=True)


if __name__ == '__main__':
    main()
