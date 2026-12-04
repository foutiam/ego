"""02 scene assets, detection part (runs in runtime/envs/perception-gpu, local GPU).

On a few clear exposures of a segment (given by --frames), eye 0 only: Grounding DINO with a generic object text
(cups, bottles, boxes, rolls, coasters, plates, books, clocks ... and the hand) and one SAM 2.1 box mask per
detection (image predictor on the S4 SAM 2 model). Writes <output>/scene-detect.json (per frame: detections with
box, score, label) and <output>/masks-<frame>.npz (packed masks in detection order). Object independent; no 03
results. Identity / static-vs-moved is decided in s02_scene_assets.py from 3D positions.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

TEXT = ('a cup. a mug. a glass. a bottle. a can. a bowl. a box. a book. a tape roll. a coaster. a pad. a plate. '
        'a clock. a jar. a hand. a glove.')
CONFIG = dict(min_score=.25, nms_iou=.6, max_box_fraction=.25)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--images', required=True, type=Path, help='json: {frame: [eye0 image path, eye1 image path]}')
    ap.add_argument('--output', required=True, type=Path)
    a = ap.parse_args()
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('requires the local CUDA GPU')
    if os.environ.get('S1_GPU_FRACTION'):
        torch.cuda.set_per_process_memory_fraction(float(os.environ['S1_GPU_FRACTION']), 0)
    from s1_sam2gd_segment import Detector, box_iou
    from s4_segment import Video
    images = json.loads(a.images.read_text(encoding='utf8'))
    a.output.mkdir(parents=True, exist_ok=True)
    det = Detector('cuda')
    video = Video('base_plus')                      # puts the vendored SAM 2 source on sys.path
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    pred = SAM2ImagePredictor(video.predictor)
    out = {}
    for frame, paths in images.items():
        img = cv2.imread(paths[0])
        H, W = img.shape[:2]
        # one query per category (a joined text makes Grounding DINO merge labels); label = the queried category
        dets = []
        for cat in [c.strip() for c in TEXT.split('.') if c.strip()]:
            dets += [dict(d, label=cat.replace('a ', '', 1)) for d in det([img], cat + '.')[0]]
        dets = sorted(dets, key=lambda d: -d['score'])
        keep = []
        for d in dets:
            b = d['box']
            if d['score'] < CONFIG['min_score'] or (b[2] - b[0]) * (b[3] - b[1]) > CONFIG['max_box_fraction'] * W * H:
                continue
            if any(box_iou(b, k['box']) > CONFIG['nms_iou'] for k in keep):
                continue
            keep.append(d)
        masks = []
        with torch.inference_mode():
            pred.set_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            for d in keep:
                m, s, _ = pred.predict(box=np.asarray(d['box'], np.float32), multimask_output=False)
                masks.append(np.asarray(m[0], bool))
                d['maskScore'] = float(s[0])
        np.savez_compressed(a.output / f'masks-{frame}.npz', shape=np.array([H, W]),
                            masks=np.packbits(np.stack(masks) if masks else np.zeros((0, H, W), bool), axis=-1))
        out[frame] = keep
    (a.output / 'scene-detect.json').write_text(json.dumps(dict(text=TEXT, config=CONFIG, frames=out)), encoding='utf8')
    print(json.dumps({k: len(v) for k, v in out.items()}), flush=True)


if __name__ == '__main__':
    main()
