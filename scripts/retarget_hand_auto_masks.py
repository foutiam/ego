"""Automatic visible-glove prompts anchored to a unique rigid palm tag.

The appearance profile describes the existing gray glove, not arbitrary hands.
No session IDs, frame numbers, timestamps or human-selected image points occur
in this algorithm. Ambiguous association is an explicit missing observation.
"""
from __future__ import annotations
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np
from retarget_cup_video_track import VENDOR
from retarget_review_events import read


def automatic_prompt(image, detections, config, palm_hint=None):
    selected = [d for d in detections if d['id'] == config['primary_rigid_marker_id']]
    if len(selected) != 1:
        return None
    quad = np.array(selected[0]['corners_px'], np.float32)
    scale = float(np.mean(np.linalg.norm(quad-np.roll(quad, 1, axis=0), axis=1)))
    if scale < 8:
        return None
    center = quad.mean(0)
    if palm_hint is None:
        return None
    palm_hint = np.asarray(palm_hint,float)
    h, w = image.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    appearance = config['glove_appearance']
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = ((hsv[:,:,1] <= appearance['saturation_max']) &
            (hsv[:,:,2] >= appearance['value_min']) &
            (hsv[:,:,2] <= appearance['value_max']) &
            ((xx-palm_hint[0])**2+(yy-palm_hint[1])**2 < (scale*2.1)**2)).astype(np.uint8)
    tag_mask = np.zeros((h,w),np.uint8)
    cv2.fillConvexPoly(tag_mask, np.rint(quad).astype(int), 1)
    gray[tag_mask > 0] = 0
    gray = cv2.morphologyEx(gray, cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
    gray = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((5,5),np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(gray)
    options = []
    outside_tag = cv2.distanceTransform(1-tag_mask, cv2.DIST_L2, 5)
    for label in range(1,count):
        component = labels == label
        area = int(stats[label,cv2.CC_STAT_AREA])
        distance = float(outside_tag[component].min())
        if area < max(150,scale*scale*.4) or area > scale*scale*8.5 or distance > scale*.85:
            continue
        gy,gx=np.where(component)
        seed_distance=float(np.min((gx-palm_hint[0])**2+(gy-palm_hint[1])**2))**.5
        if seed_distance>scale:continue
        score = np.sqrt(min(area,scale*scale*4))/(1+seed_distance/scale*8+distance/scale)
        options.append((score, component, distance))
    if not options:
        return None
    options.sort(key=lambda x:x[0], reverse=True)
    if len(options)>1 and options[1][0] > options[0][0]*.93:
        return None
    _, component, distance = options[0]
    component[tag_mask > 0] = False
    padded = cv2.dilate(component.astype(np.uint8),np.ones((5,5),np.uint8))
    ys,xs = np.where(padded)
    box = np.array([xs.min(),ys.min(),xs.max(),ys.max()],float)
    box += [-scale*.15,-scale*.15,scale*.15,scale*.15]
    box = np.clip(box,[0,0,0,0],[w-1,h-1,w-1,h-1])
    interior = cv2.distanceTransform(component.astype(np.uint8),cv2.DIST_L2,5)
    interior *= np.exp(-((xx-palm_hint[0])**2+(yy-palm_hint[1])**2)/(scale*scale))
    points=[]
    for _ in range(2):
        y,x=np.unravel_index(np.argmax(interior),interior.shape)
        if interior[y,x] < 2:
            break
        points.append([float(x),float(y)])
        cv2.circle(interior,(int(x),int(y)),max(8,int(scale*.4)),0,-1)
    if not points:
        return None
    positive_count = len(points)
    points.append(center.tolist())
    # Explicit negatives at box corners reduce desk/arm attachment.
    points.extend([[box[0],box[1]],[box[2],box[1]],[box[0],box[3]],[box[2],box[3]]])
    return dict(box=box.tolist(),points=points,labels=[1]*positive_count+[0]*5,
                gray_component=component,tag_mask=tag_mask,tag_distance_px=distance,
                source='automatic_gray_glove_component_adjacent_to_unique_palm_tag')


class GloveSegmenter:
    def __init__(self, config):
        sys.path[:0]=[str(VENDOR/'python'),str(VENDOR/'sam2-source')]
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        metadata=read(VENDOR/'sam2-source.json')
        checkpoint=VENDOR/'sam2.1_hiera_tiny.pt'
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=metadata['checkpoint_sha256']:
            raise ValueError('Pinned glove segmentation checkpoint checksum mismatch')
        torch.set_num_threads(4)
        torch.cuda.set_per_process_memory_fraction(config['gpu_memory_fraction'])
        self.torch=torch
        self.predictor=SAM2ImagePredictor(build_sam2('configs/sam2.1/sam2.1_hiera_t.yaml',str(checkpoint),device='cuda',apply_postprocessing=False))

    def infer(self, image, prompt):
        with self.torch.inference_mode(),self.torch.autocast('cuda',dtype=self.torch.bfloat16):
            self.predictor.set_image(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
            masks, confidence, _=self.predictor.predict(point_coords=np.array(prompt['points'],np.float32),
                point_labels=np.array(prompt['labels'],np.int32),box=np.array(prompt['box'],np.float32),multimask_output=True)
        options=[]
        seed=prompt['gray_component']
        for mask,score in zip(masks,confidence):
            mask=mask>0;mask[prompt['tag_mask']>0]=False
            area=int(mask.sum());recall=float((mask&seed).sum()/max(1,seed.sum()))
            overlap=float((mask&seed).sum()/max(1,area))
            if area<150 or area>seed.sum()*3.5 or recall<.35 or overlap<.25:
                continue
            options.append((recall+.4*overlap+.1*float(score),mask,float(score),recall,overlap))
        if not options:
            return None
        _,mask,score,recall,overlap=max(options,key=lambda x:x[0])
        return mask,dict(model_score=score,seed_coverage=recall,gray_overlap=overlap,
                         independent_accuracy=False,source='automatic_tag_associated_sam2_glove_mask')
