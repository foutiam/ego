"""Pinned SAM2 video masks with exact analysis-frame bindings and bounded memory."""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import argparse
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import sys
import time
import av
import cv2
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from retarget_rigid_session import load_data, OUT
from retarget_review_events import read,write
BASE=_data_root.data_workspace()/'outputs/retarget-cup-motion-20261018';VENDOR=BASE/'vendor'
SID='20261017-193812-669910'
BOXES=[[371,380,433,460],[406,410,475,495]]


def extract(data,eye,target,end):
    directory=target/f'frames-{eye}';directory.mkdir(exist_ok=True)
    prepared=read(OUT/'sessions'/SID/'prepared.json');analysis=prepared['analysis_frames'][:end+1]
    native_stamps={int(Path(f['image' if eye==0 else 'image1']).stem):i for i,f in enumerate(analysis)}
    rows=data['camera_frames'][eye];last_stamp=max(native_stamps);first_stamp=min(native_stamps)
    wanted={r['device_ns'] for i,r in enumerate(rows) if i%3==0 and first_stamp<=r['device_ns']<=last_stamp}|set(native_stamps)
    mapping=[];index=0
    with av.open(str(OUT/'sessions'/SID/'media'/f'camera-{eye}.mp4')) as video:
        for source,frame in enumerate(video.decode(video=0)):
            row=rows[source];stamp=row['device_ns']
            if stamp not in wanted:continue
            path=directory/f'{index:05d}.jpg'
            if not path.exists():cv2.imwrite(str(path),frame.to_ndarray(format='bgr24'),[cv2.IMWRITE_JPEG_QUALITY,95])
            mapping.append(dict(index=index,source_index=source,device_ns=stamp,t_s=row['t_s'],analysis_index=native_stamps.get(stamp)))
            index+=1
            if stamp>=last_stamp:break
    assert set(f['analysis_index'] for f in mapping if f['analysis_index'] is not None)==set(range(len(analysis)))
    write(target/f'frame-map-{eye}.json',mapping);return directory,mapping


class LazyFrames:
    def __init__(self,directory,size):
        import torch
        self.paths=sorted(Path(directory).glob('*.jpg'));self.size=size;self.cache=OrderedDict()
        self.mean=torch.tensor([.485,.456,.406])[:,None,None];self.std=torch.tensor([.229,.224,.225])[:,None,None]
        with Image.open(self.paths[0]) as image:self.width,self.height=image.size
    def __len__(self):return len(self.paths)
    def __getitem__(self,index):
        import torch
        if index not in self.cache:
            with Image.open(self.paths[index]) as image:
                array=np.array(image.convert('RGB').resize((self.size,self.size)),copy=True)
            self.cache[index]=(torch.from_numpy(array).permute(2,0,1).float()/255-self.mean)/self.std
            while len(self.cache)>8:self.cache.popitem(last=False)
        self.cache.move_to_end(index);return self.cache[index]


def main():
    global SID,BOXES
    parser=argparse.ArgumentParser();parser.add_argument('--end',type=int,default=60);parser.add_argument('--attempt',default='pilot-v1');parser.add_argument('--session',default=SID);args=parser.parse_args()
    SID=args.session;profile=read(ROOT/'configs/retarget-video-objects.json')['sessions'].get(SID)
    if not profile:raise ValueError('This session needs an unambiguous object initialization; no cross-session cup assumption')
    BOXES=profile['boxes_cam0_cam1'];target=(BASE/args.attempt).resolve()
    if not _data_root.within(target, BASE.resolve()):raise ValueError('Attempt path escaped output root')
    target.mkdir(parents=True,exist_ok=True)
    if (target/'mask-summary.json').exists():raise SystemExit('Completed attempt exists; preserve it')
    data=load_data(SID);started=time.monotonic();frame_sets=[extract(data,eye,target,args.end) for eye in (0,1)]
    sys.path[:0]=[str(VENDOR/'python'),str(VENDOR/'sam2-source')]
    import torch
    torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.50)
    import sam2.sam2_video_predictor as video_module
    from sam2.build_sam import build_sam2_video_predictor
    def loader(video_path,image_size,**kwargs):
        frames=LazyFrames(video_path,image_size);return frames,frames.height,frames.width
    video_module.load_video_frames=loader
    predictor=build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_t.yaml',str(VENDOR/'sam2.1_hiera_tiny.pt'),device='cuda',apply_postprocessing=False)
    summaries=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for eye,(directory,mapping) in enumerate(frame_sets):
            state=predictor.init_state(str(directory),offload_video_to_cpu=True,offload_state_to_cpu=True)
            predictor.add_new_points_or_box(state,frame_idx=0,obj_id=1,box=np.array(BOXES[eye],np.float32))
            rows=[];maskdir=target/f'masks-{eye}';maskdir.mkdir(exist_ok=True)
            for index,objects,logits in predictor.propagate_in_video(state):
                if time.monotonic()-started>1800:raise TimeoutError('Bounded video tracking exceeded30minutes')
                mask=(logits[0,0]>0).cpu().numpy().astype(np.uint8);count=int(mask.sum())
                path=maskdir/f'{index:05d}.png';cv2.imwrite(str(path),mask*255)
                contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                contour=max(contours,key=cv2.contourArea) if contours else None
                row=dict(**mapping[index],area=count,visible=count>=50,mask=str(_data_root.rel(path, ROOT)),
                    contour=[] if contour is None else cv2.approxPolyDP(contour,1.,True).reshape(-1,2).tolist())
                rows.append(row)
                if index%20==0:write(target/'progress.json',dict(phase='video_segmentation',eye=eye,completed=index+1,total=len(mapping)))
            write(target/f'mask-track-{eye}.json',rows);summaries.append(dict(eye=eye,total=len(rows),visible=sum(r['visible'] for r in rows)))
            del state;torch.cuda.empty_cache()
    result=dict(session=SID,attempt=args.attempt,summary=summaries,seconds=time.monotonic()-started,
        model=read(VENDOR/'sam2-source.json'),initialization=dict(frame=0,boxes=BOXES,source='One model-blind source-image box per eye; no per-frame annotation'),
        source_revision=data['cache_revision'],script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        llm_frame_calls=0,metric_pose_qualified=False)
    write(target/'mask-summary.json',result);print(json.dumps(result))


if __name__=='__main__':main()
