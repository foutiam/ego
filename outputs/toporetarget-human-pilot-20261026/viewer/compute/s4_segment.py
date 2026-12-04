"""02 fast segmentation pass for the new tracker (object_contact_s4_track).

One process, both eyes, frames decoded once:
  * Grounding DINO only on keyframes (every `key_stride` exposures) with one text query for the cup,
    other cup-like objects and the hand/glove;
  * one SAM 2.1 video pass per eye (no CPU offload) tracking, with memory, the target cup (obj 1),
    competing cup-like objects seen at keyframes (obj 2..) and the hands (obj 100..), so hand
    occluder masks come from the same pass (no per-frame image predictor);
  * masks are stored compactly (np.packbits) in one npz per eye.
Identity is NOT decided here: the 3D solver checks stereo consistency, continuity and competition with
the distractor tracks. Runs in runtime/envs/perception-gpu, local GPU only.

  python s4_segment.py --prompts prompts.json --output <new dir> [--sam base_plus|large]
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from s1_sam2gd_segment import (Detector, SAM2_SOURCE, SAM2_VARIANTS, MODELS, CONFIG as S1, box_iou, box_center,  # noqa: E402
                               mask_box, choose_target_boxes, separate_support)

SAM2_VARIANTS = dict(SAM2_VARIANTS, small=('configs/sam2.1/sam2.1_hiera_s.yaml', 'sam2.1/sam2.1_hiera_small.pt'),
                     tiny=('configs/sam2.1/sam2.1_hiera_t.yaml', 'sam2.1/sam2.1_hiera_tiny.pt'))
CONFIG = dict(target_text=S1['text'], other_text='a cup. a mug. a bottle. a hand. a glove.', key_stride=30, min_cup_score=.30, min_hand_score=.30,
              max_hand_box_fraction=.35, max_distractors=2, distractor_min_score=.30, max_hands=1, distractor_reach=3., anchor_min_score=.35, reprompt_min_wrist_gap=2.5, sam=os.environ.get('S4_SAM', 'base_plus'))


SUPPORT_SPLIT = dict(on=True)


def _is_hand(label):
    return 'hand' in label or 'glove' in label


def detect(detector, images, keys):
    """Two queries per keyframe: the recorded target's own text (07 object, S1 text) and generic cup-like
    objects + hands. Only target-text boxes can anchor the target; the others become distractors/hands."""
    out = {}
    step = int(os.environ.get('S4_DETECT_BATCH', '2'))   # 2 images per Grounding DINO call keeps the stage near 4 GB
    for s in range(0, len(keys), step):
        ks = keys[s:s + step]
        batch = [images[i] for i in ks]
        try:
            pairs = list(zip(detector(batch, CONFIG['target_text']), detector(batch, CONFIG['other_text'])))
        except detector.torch.cuda.OutOfMemoryError:
            # the batch does not fit the process's memory cap: one image at a time instead of failing
            detector.torch.cuda.empty_cache()
            pairs = [(detector([im], CONFIG['target_text'])[0], detector([im], CONFIG['other_text'])[0]) for im in batch]
        for k, (t, o) in zip(ks, pairs):
            out[k] = [dict(d, query='target') for d in t] + [dict(d, query='other') for d in o]
    return out


def hand_tracks(dets, keys, shape):
    """Greedy hand box association across keyframes (up to max_hands objects)."""
    H, W = shape
    tracks = []
    for k in keys:
        boxes = [d['box'] for d in dets[k] if d['query'] == 'other' and _is_hand(d['label']) and d['score'] >= CONFIG['min_hand_score']
                 and (d['box'][2] - d['box'][0]) * (d['box'][3] - d['box'][1]) <= CONFIG['max_hand_box_fraction'] * H * W]
        used = set()
        for tr in tracks:
            last = tr[max(tr)]
            best = max(((box_iou(b, last), j) for j, b in enumerate(boxes) if j not in used), default=(0, None))
            near = [(np.linalg.norm(box_center(b) - box_center(last)), j) for j, b in enumerate(boxes) if j not in used]
            j = best[1] if best[0] > .1 else (min(near)[1] if near and min(near)[0] < 200 else None)
            if j is not None:
                tr[k] = boxes[j]
                used.add(j)
        for j, b in enumerate(boxes):
            if j not in used and len(tracks) < CONFIG['max_hands']:
                tracks.append({k: b})
    return tracks


def box_tracks(boxes_by_key, keys):
    """Greedy association of boxes across keyframes into object tracks [{key: det}]."""
    tracks = []
    for k in keys:
        used = set()
        for tr in tracks:
            last = tr[max(tr)]['box']
            cand = [(box_iou(d['box'], last), j) for j, d in enumerate(boxes_by_key[k]) if j not in used]
            near = [(np.linalg.norm(box_center(d['box']) - box_center(last)), j) for j, d in enumerate(boxes_by_key[k]) if j not in used]
            best = max(cand, default=(0, None))
            j = best[1] if best[0] > .2 else (min(near)[1] if near and min(near)[0] < 1.5 * max(last[2] - last[0], last[3] - last[1]) else None)
            if j is not None:
                tr[k] = boxes_by_key[k][j]
                used.add(j)
        for j, d in enumerate(boxes_by_key[k]):
            if j not in used:
                tracks.append({k: d})
    return tracks


def manipulated_target(dets, keys, frames):
    """Target = the target-text object the 01 wrist comes closest to (the cup the hand manipulates).
    Returns (anchor dict, report) or (None, report) when no wrist evidence is available."""
    wrist = {k: frames[k].get('wrist_px') for k in keys if frames[k].get('wrist_px')}
    cups = {k: [d for d in dets[k] if d['query'] == 'target' and d['score'] >= CONFIG['min_cup_score']] for k in keys}
    tracks = [t for t in box_tracks(cups, keys) if len(t) >= 2]
    if not wrist or not tracks:
        return None, dict(rule='manipulated_target', used=False, wristKeyframes=len(wrist), tracks=len(tracks))
    rows = []
    for t in tracks:
        gaps = [np.linalg.norm(box_center(t[k]['box']) - np.asarray(wrist[k])) / max(t[k]['box'][2] - t[k]['box'][0], 1.)
                for k in t if k in wrist]
        if gaps:
            rows.append((min(gaps), -np.mean([d['score'] for d in t.values()]), t))
    if not rows:
        return None, dict(rule='manipulated_target', used=False, reason='no keyframe with both wrist and target box')
    rows.sort(key=lambda r: (r[0], r[1]))
    best = rows[0][2]
    # Anchor where the target is seen clearly: confident box farthest from the wrist (not in the hand).
    confident = [q for q in best if best[q]['score'] >= CONFIG['anchor_min_score']] or list(best)
    k = max(confident, key=lambda q: (np.linalg.norm(box_center(best[q]['box']) - np.asarray(wrist[q])) if q in wrist else 1e9,
                                      best[q]['score']))
    # Re-prompt the same object at its other confident keyframes away from the hand (SAM 2 corrections).
    extra = [dict(key=q, box=best[q]['box']) for q in confident if q != k and q in wrist
             and np.linalg.norm(box_center(best[q]['box']) - np.asarray(wrist[q])) > CONFIG['reprompt_min_wrist_gap'] * (best[q]['box'][2] - best[q]['box'][0])]
    return dict(key=k, box=best[k]['box'], points=[], labels=[], extra=extra), dict(
        rule='manipulated_target', used=True, minWristGapBoxWidths=[round(float(r[0]), 2) for r in rows], chosenKeyframes=sorted(best),
        reprompts=[e['key'] for e in extra])


def cup_prompts(dets, keys, frames, shape, anchor_hint=None):
    """Target anchor (keyframe + box) and competing cup-like objects."""
    cups = {k: [d for d in dets[k] if d['query'] == 'target'] for k in keys}
    others = {k: [d for d in dets[k] if d['query'] == 'other' and not _is_hand(d['label'])] for k in keys}
    if anchor_hint is None and manipulated_target(dets, keys, frames)[0] is not None:
        anchor, report = manipulated_target(dets, keys, frames)
        anchor['selection'] = report
    elif anchor_hint is not None:
        k0, hint = anchor_hint
        cands = [(box_iou(d['box'], hint), d) for d in cups[k0] if d['score'] >= .2]
        iou, best = max(cands, key=lambda x: x[0], default=(0., None))
        box = best['box'] if iou >= .2 else [float(v) for v in hint]
        anchor = dict(key=k0, box=box, points=[[(hint[0] + hint[2]) / 2, (hint[1] + hint[3]) / 2]], labels=[1],
                      textBoxIoU=float(iou))
        conf = {k: [d for d in cups[k] if d['score'] >= CONFIG['min_cup_score']] for k in keys}
        own = [t for t in box_tracks(conf, keys) if k0 in t and box_iou(t[k0]['box'], box) > .5]
        if own:
            t = own[0]
            wrist = {k: frames[k].get('wrist_px') for k in keys if frames[k].get('wrist_px')}
            anchor['extra'] = [dict(key=q, box=t[q]['box']) for q in t if q != k0 and t[q]['score'] >= CONFIG['anchor_min_score']
                               and q in wrist and np.linalg.norm(box_center(t[q]['box']) - np.asarray(wrist[q]))
                               > CONFIG['reprompt_min_wrist_gap'] * (t[q]['box'][2] - t[q]['box'][0])]
    else:
        targets = choose_target_boxes([cups[k] for k in keys], [frames[k] for k in keys], shape)
        scores = [t['rank'] if t else -1 for t in targets]
        if max(scores) < 0:
            raise ValueError('no grounded cup box on any keyframe')
        j = next(i for i, s in enumerate(scores) if s >= .9 * max(scores))
        anchor = dict(key=keys[j], box=targets[j]['box'], points=[], labels=[])
        c = frames[keys[j]].get('projection_center')
        if c is not None and anchor['box'][0] <= c[0] <= anchor['box'][2] and anchor['box'][1] <= c[1] <= anchor['box'][3]:
            anchor.update(points=[c], labels=[1])
    distractors = []
    for k in keys:
        for d in sorted(others[k] + cups[k], key=lambda d: -d['score']):
            if d['score'] < CONFIG['distractor_min_score'] or len(distractors) >= CONFIG['max_distractors']:
                continue
            if k == anchor['key'] and box_iou(d['box'], anchor['box']) > .1:
                continue
            if any(box_iou(d['box'], x['box']) > .3 for x in distractors) or box_iou(d['box'], anchor['box']) > .3:
                continue
            if k != anchor['key']:
                continue     # distractors only from the anchor keyframe (others may be the moved target)
            distractors.append(dict(key=k, box=d['box'], score=d['score'], label=d['label']))
    return anchor, distractors


class Video:
    def __init__(self, variant):
        import torch
        sys.path.insert(0, str(SAM2_SOURCE))
        from sam2.build_sam import build_sam2_video_predictor
        config, checkpoint = SAM2_VARIANTS[variant]
        self.torch = torch
        size = int(os.environ.get('S4_SAM_IMAGE_SIZE', '1024'))
        extra = [] if size == 1024 else [f'++model.image_size={size}',
                                         f'++model.memory_attention.layer.self_attention.feat_sizes=[{size // 16},{size // 16}]',
                                         f'++model.memory_attention.layer.cross_attention.feat_sizes=[{size // 16},{size // 16}]']
        self.predictor = build_sam2_video_predictor(config, str(MODELS / checkpoint), device='cuda',
                                                    apply_postprocessing=False, vos_optimized=False, hydra_overrides_extra=extra)
        # S4_SAM_FRAME_CACHE (default on since 2026-11-29, user-approved; =0 disables): frames decoded once (8 threads,
        # SAM 2's own decode and resize: identical input) and kept on the CPU; SAM 2 runs with offload_video_to_cpu
        # (frames moved per step). normal-7: masks identical, SAM -10 %, peak GPU 4.6 -> 1.8 GB. Frames are kept as uint8
        # and normalised when read (2026-11-29: float32 frames of four concurrent segments exhausted the CPU memory).
        self.frame_cache = os.environ.get('S4_SAM_FRAME_CACHE', '1') == '1'
        if self.frame_cache:
            import sam2.sam2_video_predictor as VP
            from concurrent.futures import ThreadPoolExecutor
            from PIL import Image
            cache = {}

            class U8Frames:
                """The video as uint8 (N, S, S, 3) after SAM 2's own PIL decode + resize; a frame is normalised to float
                only when SAM 2 reads it (identical values to sam2.utils.misc.load_video_frames_from_jpg_images:
                uint8 / 255 in float64 -> float32, then - mean, / std in float32). ~3 MB per 1024 frame instead of 12."""
                def __init__(self, frames, mean, std):
                    self.frames, self.mean, self.std = frames, mean, std

                def __len__(self):
                    return len(self.frames)

                def __getitem__(self, i):
                    x = (torch.from_numpy(self.frames[i]).permute(2, 0, 1).double() / 255.0).float()
                    return (x - self.mean) / self.std

            def decode(path, image_size):
                im = Image.open(path)
                w_, h_ = im.size
                return np.array(im.convert('RGB').resize((image_size, image_size))), h_, w_

            def cached_load(video_path, image_size, offload_video_to_cpu, img_mean=(0.485, 0.456, 0.406),
                            img_std=(0.229, 0.224, 0.225), async_loading_frames=False, compute_device=None):
                names = sorted(os.listdir(video_path), key=lambda q: int(os.path.splitext(q)[0]))
                key = tuple((os.stat(os.path.join(video_path, q)).st_ino, os.stat(os.path.join(video_path, q)).st_size)
                            for q in names)        # hard links of the source images: same file id across calls
                if key not in cache:
                    cache.clear()                  # one video (eye) at a time
                    with ThreadPoolExecutor(8) as ex:
                        res = list(ex.map(lambda q: decode(os.path.join(video_path, q), image_size), names))
                    cache[key] = (U8Frames([r[0] for r in res], torch.tensor(img_mean, dtype=torch.float32)[:, None, None],
                                           torch.tensor(img_std, dtype=torch.float32)[:, None, None]), res[0][1], res[0][2])
                return cache[key]
            VP.load_video_frames = cached_load

    def run(self, frame_dir, prompts):
        """S02_GRAY_SKIP=1: grey packet-loss frames are left out of the SAM 2 video (no prompt on them, no memory
        update); their masks stay empty. The skipped indices are kept in self.grey (frame indices of frame_dir)."""
        self.grey = []
        if os.environ.get('S02_GRAY_SKIP', '1') != '1':
            return self._run(frame_dir, prompts)
        from s02_gray_frames import grey_flags
        names = sorted(os.listdir(frame_dir), key=lambda q: int(os.path.splitext(q)[0]))
        skip = getattr(self, 'skip', None)                   # from prompts.json (01 imageQuality first)
        grey = np.asarray(skip, bool) if skip is not None and len(skip) == len(names) else \
            grey_flags([os.path.join(frame_dir, q) for q in names])
        if not grey.any():
            return self._run(frame_dir, prompts)
        keep = [i for i, g in enumerate(grey) if not g]
        self.grey = [int(i) for i in np.flatnonzero(grey)]
        sub = Path(str(frame_dir) + '-nogrey')
        sub.mkdir(parents=True, exist_ok=False)
        for j, i in enumerate(keep):
            src_, dst = os.path.join(frame_dir, names[i]), sub / f'{j:05d}.jpg'
            try:
                os.link(src_, dst)
            except OSError:
                shutil.copyfile(src_, dst)
        fmap = {i: j for j, i in enumerate(keep)}
        mapped = [(fmap[p[0]],) + tuple(p[1:]) for p in prompts if p[0] in fmap]
        try:
            res = self._run(sub, mapped) if mapped else {}
        finally:
            shutil.rmtree(sub)
        return {obj: {keep[j]: m for j, m in d.items()} for obj, d in res.items()}

    def _run(self, frame_dir, prompts):
        """prompts: list of (frame, obj_id, box|None, points, labels). Returns {obj: {frame: mask}}."""
        torch = self.torch
        masks = {}
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            state = self.predictor.init_state(str(frame_dir), offload_video_to_cpu=self.frame_cache, offload_state_to_cpu=False,
                                              async_loading_frames=False)
            for f, obj, box, points, labels in sorted(prompts, key=lambda p: p[0]):
                kw = dict(inference_state=state, frame_idx=int(f), obj_id=int(obj))
                if box is not None:
                    kw['box'] = np.asarray(box, np.float32)
                if points:
                    kw['points'] = np.asarray(points, np.float32)
                    kw['labels'] = np.asarray(labels, np.int32)
                self.predictor.add_new_points_or_box(**kw)
            start = min(p[0] for p in prompts)
            for reverse in (False, True):
                for index, ids, logits in self.predictor.propagate_in_video(state, start_frame_idx=start, reverse=reverse):
                    m = (logits[:, 0] > 0).cpu().numpy()
                    for k, obj in enumerate(ids):
                        masks.setdefault(int(obj), {})[int(index)] = m[k]
            self.predictor.reset_state(state)
            del state
        return masks


def _near(box, ref, factor):
    size = max(ref[2] - ref[0], ref[3] - ref[1])
    return np.linalg.norm(box_center(box) - box_center(ref)) <= factor * size


def plan(prompts, detector):
    """Grounding DINO on keyframes of both eyes -> per-eye SAM 2 prompt lists (target, nearby competitors,
    the hand nearest the target). Eye 1 is anchored from eye 0's target box moved by the stereo offset."""
    n = len(prompts['frames'])
    keys = sorted(set(range(0, n, CONFIG['key_stride'])) | {n - 1})
    out, t0 = [], time.perf_counter()
    hint = None
    for eye in (0, 1):
        frames = [f['eyes'][eye] for f in prompts['frames']]
        images = {k: cv2.imread(frames[k]['source_image']) for k in keys}
        shape = next(iter(images.values())).shape[:2]
        dets = detect(detector, images, keys)
        anchor, distractors = cup_prompts(dets, keys, frames, shape, hint)
        # Competitors only near the target (they are what can take over the track).
        distractors = [d for d in distractors if _near(d['box'], anchor['box'], CONFIG['distractor_reach'])]
        hands = hand_tracks(dets, keys, shape)

        def gap(tr):
            return min(np.linalg.norm(box_center(b) - box_center(anchor['box'])) for b in tr.values())
        # Keep the hand that comes closest to the target (the manipulating hand): one SAM 2 object.
        hands = sorted(hands, key=gap)[:CONFIG['max_hands']]
        if eye == 0:
            k0, b = anchor['key'], anchor['box']
            p = prompts['frames'][k0]['eyes']
            if p[0].get('projection_center') and p[1].get('projection_center'):
                sh = np.subtract(p[1]['projection_center'], p[0]['projection_center'])
            else:
                sh = np.asarray(S1['default_second_eye_offset_px'], float)
            hint = (k0, [b[0] + sh[0], b[1] + sh[1], b[2] + sh[0], b[3] + sh[1]])
        items = [(anchor['key'], 1, anchor['box'], anchor['points'], anchor['labels'])]
        items += [(e['key'], 1, e['box'], [], []) for e in anchor.get('extra', [])]
        items += [(d['key'], 2 + j, d['box'], [], []) for j, d in enumerate(distractors)]
        for h, tr in enumerate(hands):
            items += [(k, 100 + h, b, [], []) for k, b in tr.items()]
        conf = {k: [d for d in dets[k] if d['query'] == 'target' and d['score'] >= CONFIG['min_cup_score']] for k in keys}
        candidates = [{str(k): d for k, d in t.items()} for t in box_tracks(conf, keys)]
        out.append(dict(eye=eye, anchor=anchor, distractors=distractors, handTracks=len(hands), keyframes=keys, candidates=candidates,
                        detections={str(k): v for k, v in dets.items()}, prompts=items, shape=list(shape)))
    return out, time.perf_counter() - t0


def segment_eye(eye, frames, plan_eye, video, work):
    n = len(frames)
    shape = tuple(plan_eye['shape'])
    frame_dir = work / f'eye{eye}'
    frame_dir.mkdir(parents=True)
    for i, f in enumerate(frames):
        # SAM2 reads a JPEG folder; a hard link (no copy) where possible.
        dst = frame_dir / f'{i:05d}.jpg'
        try:
            os.link(f['source_image'], dst)
        except OSError:
            shutil.copyfile(f['source_image'], dst)
    prompts = [tuple(x) for x in plan_eye['prompts']]
    anchor = plan_eye['anchor']
    video.skip = [bool(f.get('unusable')) for f in frames] if any('unusable' in f for f in frames) else None
    t1 = time.perf_counter()
    result = video.run(frame_dir, prompts)
    # A support (disc, coaster) merged under a cup candidate at its prompt frame: re-prompt the cup alone
    # (negative point on the support) and track the support as its own object (90 + id), so the cup's
    # memory cannot fall back onto the support after the cup is lifted.
    support = {}
    for j, pr in enumerate(list(prompts)):
        k, obj, box, pts, labels = pr
        if obj >= 90 or obj in support:
            continue
        q = dict(box=box, points=list(pts), labels=list(labels), obj_id=obj)
        items = [q]
        split = separate_support(result.get(obj, {}).get(k), q, items) if SUPPORT_SPLIT['on'] else None
        if split is not None:
            support[obj] = split
            prompts[j] = (k, obj, q['box'], q['points'], q['labels'])
            prompts.append((k, 90 + obj, items[-1]['box'], [], []))
    if support:
        result = video.run(frame_dir, prompts)
    t_sam = time.perf_counter() - t1
    shutil.rmtree(frame_dir)

    def stack(obj):
        d = result.get(obj, {})
        arr = np.zeros((n,) + shape, bool)
        for i, m in d.items():
            arr[i] = m
        return arr
    cup = stack(1)
    hand = np.zeros((n,) + shape, bool)
    for h in range(plan_eye['handTracks']):
        hand |= stack(100 + h)
    others = {str(2 + j): stack(2 + j) for j in range(len(plan_eye['distractors']))}
    for cid in plan_eye.get('candidateIds', []):
        others['cand%d' % cid] = stack(cid)
    for obj in support:
        others['support%d' % obj] = stack(90 + obj)
    path = work.parent / f'masks-eye{eye}.npz'
    np.savez_compressed(path, shape=np.array(shape), cup=np.packbits(cup, axis=-1), hand=np.packbits(hand, axis=-1),
                        **{'other_' + k: np.packbits(v, axis=-1) for k, v in others.items()})
    return dict({k: v for k, v in plan_eye.items() if k != 'prompts'}, masks=str(path), supportSplit={str(k): v for k, v in support.items()} or None,
                samSeconds=t_sam, cupBoxes=[mask_box(m) for m in cup], unusableFrames=list(getattr(video, 'grey', [])))


def segment_target_only(eye, frames, plan_eye, video, work, masks_path):
    """SAM 2 on the target object (obj 1, and its split support 91 if any) only; the other tracks of masks_path stay."""
    n = len(frames)
    shape = tuple(plan_eye['shape'])
    frame_dir = work / f'eye{eye}-target'
    frame_dir.mkdir(parents=True)
    for i, f in enumerate(frames):
        dst = frame_dir / f'{i:05d}.jpg'
        try:
            os.link(f['source_image'], dst)
        except OSError:
            shutil.copyfile(f['source_image'], dst)
    prompts = [tuple(x) for x in plan_eye['prompts'] if x[1] in (1, 91)]
    video.skip = [bool(f.get('unusable')) for f in frames] if any('unusable' in f for f in frames) else None
    t1 = time.perf_counter()
    result = video.run(frame_dir, prompts)
    t_sam = time.perf_counter() - t1
    shutil.rmtree(frame_dir)
    cup = np.zeros((n,) + shape, bool)
    for i, m in result.get(1, {}).items():
        cup[i] = m
    z = dict(np.load(masks_path, allow_pickle=False))
    z['cup'] = np.packbits(cup, axis=-1)
    np.savez_compressed(masks_path, **z)
    return dict({k: v for k, v in plan_eye.items() if k != 'prompts'}, masks=str(masks_path), samSeconds=t_sam,
                targetOnly=True, cupBoxes=[mask_box(m) for m in cup])


def segment_target_window(eye, frames, plan_eye, video, work, masks_path, lo, hi, keep=None):
    """Identity-guard re-segmentation on demand: SAM 2 on the target (obj 1 / 91) only, over the exposures lo..hi
    (the drift runs plus a margin) from the guard's new prompts inside that window; the target masks outside the
    window and every other track stay as they are. None when no target prompt lies inside the window."""
    n = len(frames)
    lo, hi = max(0, lo), min(n - 1, hi)
    prompts = [(x[0] - lo,) + tuple(x[1:]) for x in plan_eye['prompts'] if x[1] in (1, 91) and lo <= x[0] <= hi]
    if not prompts:
        return None
    shape = tuple(plan_eye['shape'])
    frame_dir = work / f'eye{eye}-window'
    frame_dir.mkdir(parents=True)
    for i in range(lo, hi + 1):
        dst = frame_dir / f'{i - lo:05d}.jpg'
        try:
            os.link(frames[i]['source_image'], dst)
        except OSError:
            shutil.copyfile(frames[i]['source_image'], dst)
    win = frames[lo:hi + 1]
    video.skip = [bool(f.get('unusable')) for f in win] if any('unusable' in f for f in win) else None
    t1 = time.perf_counter()
    result = video.run(frame_dir, prompts)
    t_sam = time.perf_counter() - t1
    shutil.rmtree(frame_dir)
    z = dict(np.load(masks_path, allow_pickle=False))
    cup = unpack(masks_path)
    a, b = keep if keep is not None else (lo, hi)        # written back: only the drift run, the margin is context
    cup[a:b + 1] = False
    for i, m in result.get(1, {}).items():
        if a <= lo + i <= b:
            cup[lo + i] = m
    z['cup'] = np.packbits(cup, axis=-1)
    np.savez_compressed(masks_path, **z)
    return dict({k: v for k, v in plan_eye.items() if k != 'prompts'}, masks=str(masks_path), samSeconds=t_sam,
                targetWindow=[lo, hi], cupBoxes=[mask_box(m) for m in cup])


def unpack(path, key='cup'):
    z = np.load(path, allow_pickle=False)
    h, w = z['shape']
    return np.unpackbits(z[key], axis=-1, count=int(w)).astype(bool)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--prompts', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path)
    ap.add_argument('--sam', choices=sorted(SAM2_VARIANTS), default=CONFIG['sam'])
    ap.add_argument('--stage', choices=('all', 'plan', 'sam', 'sam-both', 'plan-await-sam'), default='all')
    ap.add_argument('--eye', type=int, choices=(0, 1))
    ap.add_argument('--max-hands', type=int, default=None)
    ap.add_argument('--max-distractors', type=int, default=None)
    a = ap.parse_args()
    if a.max_hands is not None:
        CONFIG['max_hands'] = a.max_hands
    if a.max_distractors is not None:
        CONFIG['max_distractors'] = a.max_distractors
    try:
        import s02_gpu_peaks
        s02_gpu_peaks.install({'plan': 'detect', 'plan-await-sam': 'detect+segment'}.get(a.stage, 'segment'))                           # GPU peak sample at exit (never changes outputs)
    except Exception:
        pass
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('requires the local CUDA GPU')
    # Two SAM 2 eye processes share the GPU; the detection stage runs alone.
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get('S1_GPU_FRACTION', '0.45' if a.stage == 'sam' else '0.8')), 0)
    det_s = load_s = 0.
    prompts = json.loads(a.prompts.read_text(encoding='utf8'))
    if prompts.get('targetText'):
        CONFIG['target_text'] = prompts['targetText']        # from the 07 object model (s4_object)
    SUPPORT_SPLIT['on'] = prompts.get('supportSplitRule', True)
    if prompts.get('competitorText'):
        CONFIG['other_text'] = prompts['competitorText']
    work = a.output / '_work'
    started = time.perf_counter()
    if a.stage == 'sam':
        video = Video(a.sam)
        pl = json.loads((a.output / 'plan.json').read_text(encoding='utf8'))
        frames = [f['eyes'][a.eye] for f in prompts['frames']]
        r = None
        win = os.environ.get('S4_RESEG_WINDOW')
        runs = os.environ.get('S4_RESEG_RUNS')
        if runs and (a.output / f'masks-eye{a.eye}.npz').is_file():
            # identity-guard drift runs 'a,b;c,d' (+ S4_RESEG_PAD context): each run with a new target prompt inside
            # its padded window is propagated there and written back only over the run itself
            pad = int(os.environ.get('S4_RESEG_PAD', '15'))
            done = []
            for part in runs.split(';'):
                ra, rb = map(int, part.split(','))
                rr = segment_target_window(a.eye, frames, pl['eyes'][a.eye], video, work, a.output / f'masks-eye{a.eye}.npz',
                                           ra - pad, rb + pad, keep=(ra, rb))
                if rr is not None:
                    done.append(rr)
            if done:
                r = dict(done[-1], samSeconds=sum(x['samSeconds'] for x in done), targetRuns=[x['targetWindow'] for x in done])
        elif win and (a.output / f'masks-eye{a.eye}.npz').is_file():
            lo, hi = map(int, win.split(','))
            r = segment_target_window(a.eye, frames, pl['eyes'][a.eye], video, work, a.output / f'masks-eye{a.eye}.npz', lo, hi)
        if r is not None:
            pass
        elif os.environ.get('S4_RESEG_TARGET_ONLY') == '1' and (a.output / f'masks-eye{a.eye}.npz').is_file():
            # Re-segmentation after new target prompts (re-detection / identity guard): only the target track
            # changes, so only it is propagated again; hands / distractors are kept from the existing masks.
            r = segment_target_only(a.eye, frames, pl['eyes'][a.eye], video, work, a.output / f'masks-eye{a.eye}.npz')
        else:
            r = segment_eye(a.eye, frames, pl['eyes'][a.eye], video, work)
        r['peakVramGb'] = torch.cuda.max_memory_allocated() / 1e9
        r['processSeconds'] = time.perf_counter() - started
        (a.output / f'eye{a.eye}.json').write_text(json.dumps(r), encoding='utf8')
        print(json.dumps(dict(eye=a.eye, sam=round(r['samSeconds'], 1), process=round(r['processSeconds'], 1))), flush=True)
        return
    if a.stage == 'sam-both':
        # Plan (possibly revised by the 3D target check of s4_pipeline) -> both eyes in this process.
        pl = json.loads((a.output / 'plan.json').read_text(encoding='utf8'))
        eyes, load_s, det_s = pl['eyes'], 0., pl.get('detectSeconds')
    else:
        a.output.mkdir(parents=True, exist_ok=False)
        detector = Detector('cuda')

    if a.stage != 'sam-both':
        load_s = time.perf_counter() - started
        eyes, det_s = plan(prompts, detector)
        (a.output / 'plan.json').write_text(json.dumps(dict(eyes=eyes, config=CONFIG, sam=a.sam, detectSeconds=det_s,
                                                            detectorLoadSeconds=load_s,
                                                            detectPeakGb=dict(allocated=torch.cuda.max_memory_allocated() / 1e9,
                                                                              reserved=torch.cuda.max_memory_reserved() / 1e9))), encoding='utf8')
        del detector
        torch.cuda.empty_cache()
        print(json.dumps(dict(stage='plan', detect=round(det_s, 1), load=round(load_s, 1))), flush=True)
        if a.stage == 'plan':
            return
        if a.stage == 'plan-await-sam':
            # One process for detection and the first segmentation: SAM 2 loads while the caller selects the target
            # (s4_pipeline.select_target rewrites plan.json), then 'go' on stdin runs both eyes on the revised plan.
            video = Video(a.sam)
            print('AWAIT_SELECTION', flush=True)
            cmd = sys.stdin.readline().strip()
            if cmd != 'go':
                print(json.dumps(dict(stage='stopped', command=cmd)), flush=True)
                return
            eyes = json.loads((a.output / 'plan.json').read_text(encoding='utf8'))['eyes']
    if os.environ.get('S4_PARALLEL_EYES') != '1':
        # Measured on normal-4: two parallel eye processes saturate the GPU (no gain); run both eyes here.
        if a.stage != 'plan-await-sam':
            video = Video(a.sam)
        for e in (0, 1):
            frames = [f['eyes'][e] for f in prompts['frames']]
            r = segment_eye(e, frames, eyes[e], video, work)
            r['peakVramGb'] = torch.cuda.max_memory_allocated() / 1e9
            (a.output / f'eye{e}.json').write_text(json.dumps(r), encoding='utf8')
            print(json.dumps(dict(eye=e, sam=round(r['samSeconds'], 1))), flush=True)
        procs = []
    import subprocess
    procs = procs if os.environ.get('S4_PARALLEL_EYES') != '1' else [subprocess.Popen([sys.executable, '-u', __file__, '--prompts', str(a.prompts), '--output', str(a.output),
                               '--sam', a.sam, '--stage', 'sam', '--eye', str(e)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
             for e in (0, 1)]
    logs = [pr.communicate()[0].decode('utf8', 'replace') for pr in procs]
    for e, (pr, log) in enumerate(zip(procs, logs)):
        (a.output / f'sam-eye{e}.log').write_text(log, encoding='utf8')
        if pr.returncode:
            raise RuntimeError(f'SAM 2 eye {e} failed: ' + log[-600:])
    shutil.rmtree(work, ignore_errors=True)
    out = [json.loads((a.output / f'eye{e}.json').read_text(encoding='utf8')) for e in (0, 1)]
    report = dict(schema='ego-02-s4-segmentation-v2', config=CONFIG, sam=a.sam, frameCount=len(prompts['frames']), eyes=out,
                  modelLoadSeconds=load_s, detectSeconds=det_s, totalSeconds=time.perf_counter() - started,
                  peakVramGb=max(e['peakVramGb'] for e in out))
    (a.output / 'segmentation.json').write_text(json.dumps(report), encoding='utf8')
    print(json.dumps(dict(total=round(report['totalSeconds'], 1), detect=round(det_s, 1),
                          sam=[round(e['samSeconds'], 1) for e in out], vram=round(report['peakVramGb'], 2))), flush=True)


if __name__ == '__main__':
    main()
