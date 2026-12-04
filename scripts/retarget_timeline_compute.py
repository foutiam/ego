"""Compute an auditable full-session viewer without running robot physics or training."""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import argparse
import base64
import csv
from fractions import Fraction
import hashlib
import json
import sys
import time
from pathlib import Path

import av
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from ego_capture import hand_openxr_tracking as tracking
from visuotactile.protocol import VisioDecoder,GloveDecoder,decode_emf,protobuf,first
from depth_vla.glove_pose_binding import bind_camera_frame

SESSION=_data_root.data_workspace()/'outputs/capture-station/sessions/20261012-013914-8e4a7f'
OUT=_data_root.data_workspace()/'outputs/retarget-timeline-20261017'


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def save(path,data):path.write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n',encoding='utf-8')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def rows(path):return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def replace_ready(source, destination):
    """Wait out Windows readers that briefly deny replacement of a polled cache."""
    for attempt in range(25):
        try:return source.replace(destination)
        except PermissionError:
            if attempt==24:raise
            time.sleep(min(.02*(attempt+1),.20))


def stereo_geometry():
    calibration=read(SESSION/'calibration.json')
    cams=[tracking.FisheyeCamera.from_intrinsics(f'/ego/camera/{i}/intrinsics',calibration['reported'][f'/ego/camera/{i}/intrinsics'],scale=.5) for i in (0,1)]
    return tracking.StereoGeometry.from_device_transform(*cams,calibration['reported_transforms']['/ego/camera/1/extrinsics'])


def prepare(session=None, output=None, progress_callback=None):
    # Preserve the default reviewed session while allowing separate caches per recording.
    global SESSION, OUT
    if session is not None: SESSION=Path(session)
    if output is not None: OUT=Path(output)
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'media').mkdir(exist_ok=True)
    if (OUT/'prepared.json').exists():
        print('Prepared data already exists; reusing it.');return
    metadata=read(SESSION/'metadata.json');origin=metadata['start_mono_ns']
    if metadata.get('status')=='recording':raise ValueError('Stop the recording before preparing its offline timeline')
    source_pairs=SESSION/'derived/paired_frames.jsonl';export_previews=not source_pairs.exists()
    image_root=OUT/'derived' if export_previews else SESSION/'derived';preview_frames=[[],[]];last_bucket=[None,None]
    if export_previews:
        for cam in (0,1):(image_root/f'cam{cam}').mkdir(parents=True,exist_ok=True)
    def preview(frame,cam,stamp,host,mono):
        # Reuse the station's device-time5Hz bucket rule without writing into a recording.
        bucket=stamp//200_000_000
        if not export_previews or bucket==last_bucket[cam]:return
        last_bucket[cam]=bucket;native_width,native_height=frame.width,frame.height
        image=frame.reformat(width=960,height=540,format='bgr24').to_ndarray();name=f'cam{cam}/{stamp}.jpg'
        if not cv2.imwrite(str(image_root/name),image,[cv2.IMWRITE_JPEG_QUALITY,88]):raise RuntimeError('Preview image write failed')
        preview_frames[cam].append(dict(cam=cam,device_ns=stamp,host_ns=host,host_mono_ns=mono,t_s=(mono-origin)/1e9,
             image=name,raw_width=native_width,raw_height=native_height,derived_width=960,derived_height=540,
             intrinsic_scale_xy=[960/native_width,540/native_height]))
    parser=VisioDecoder();channels=read(SESSION/'channels.json')
    parser.channels={int(k):dict(value,schema_data=base64.b64decode(value['schema_data'])) for k,value in channels.items()}
    codecs=[av.CodecContext.create('hevc','r') for _ in (0,1)]
    for codec in codecs:codec.thread_count=2
    ready=[False,False];containers=[];streams=[];video_frames=[[],[]];device_start=[None,None]
    for cam in (0,1):
        container=av.open(str(OUT/f'media/camera-{cam}.mp4'),'w');stream=container.add_stream('libx264',rate=30)
        stream.width=960;stream.height=540;stream.pix_fmt='yuv420p';stream.options={'crf':'25','preset':'veryfast'}
        stream.time_base=Fraction(1,90000);stream.codec_context.time_base=Fraction(1,90000)
        containers.append(container);streams.append(stream)
    started=time.monotonic()
    next_progress=started
    with (SESSION/'camera.bin').open('rb') as raw,(SESSION/'camera-reads.csv').open(encoding='utf-8-sig',newline='') as log:
        for record in csv.DictReader(log):
            raw.seek(int(record['offset']));data=raw.read(int(record['length']));host=int(record['host_ns']);mono=int(record['host_mono_ns'])
            if progress_callback and time.monotonic()>=next_progress:
                progress_callback('replay',raw.tell(),(SESSION/'camera.bin').stat().st_size,
                                  decoded_frames=[len(v) for v in video_frames])
                next_progress=time.monotonic()+.75
            for message in parser.feed(data,host,mono):
                channel=parser.channels.get(message.stream_id,{})
                if channel.get('schema')!='foxglove.CompressedVideo':continue
                cam=0 if channel['topic'].endswith('/0') else 1
                payload=first(protobuf(message.payload),3,b'')
                if not ready[cam]:
                    import re
                    found=next((m.start() for m in re.finditer(b'\x00\x00\x00?\x01',payload) if m.end()<len(payload) and (payload[m.end()]>>1)&63==32),None)
                    if found is None:continue
                    payload=payload[found:];ready[cam]=True
                packet=av.Packet(payload);packet.pts=message.device_ns;packet.dts=message.device_ns;packet.time_base=Fraction(1,1_000_000_000)
                for frame in codecs[cam].decode(packet):
                    stamp=int(frame.pts if frame.pts is not None else message.device_ns)
                    preview(frame,cam,stamp,host,mono)
                    if device_start[cam] is None:device_start[cam]=stamp
                    video_t=(stamp-device_start[cam])/1e9
                    frame=frame.reformat(width=960,height=540,format='yuv420p');frame.pts=round(video_t*90000);frame.time_base=Fraction(1,90000)
                    for encoded in streams[cam].encode(frame):containers[cam].mux(encoded)
                    video_frames[cam].append({'device_ns':stamp,'host_ns':host,'host_mono_ns':mono,'t_s':(mono-origin)/1e9,'video_t_s':video_t})
    for cam in (0,1):
        for frame in codecs[cam].decode(None):
            stamp=int(frame.pts);previous=video_frames[cam][-1];preview(frame,cam,stamp,previous['host_ns'],previous['host_mono_ns'])
            video_t=(stamp-device_start[cam])/1e9;frame=frame.reformat(width=960,height=540,format='yuv420p');frame.pts=round(video_t*90000);frame.time_base=Fraction(1,90000)
            for encoded in streams[cam].encode(frame):containers[cam].mux(encoded)
            previous=video_frames[cam][-1];video_frames[cam].append(dict(previous,device_ns=stamp,video_t_s=video_t,host_time_is_previous_packet_estimate=True))
        for encoded in streams[cam].encode(None):containers[cam].mux(encoded)
        containers[cam].close()
    if progress_callback:progress_callback('skeleton',0,0)
    skeleton=rows(SESSION/'openxr_skeleton.jsonl')
    for record in skeleton:
        record['source_t_s']=(record['host_mono_ns']-origin)/1e9-(record['host_ns']/1e9-record['bridge_timestamp_sec'])
    glove=[];decoder=GloveDecoder()
    with (SESSION/'glove.bin').open('rb') as raw,(SESSION/'glove-reads.csv').open(encoding='utf-8-sig',newline='') as log:
        for record in csv.DictReader(log):
            raw.seek(int(record['offset']));data=raw.read(int(record['length']));host=int(record['host_ns']);mono=int(record['host_mono_ns'])
            for frame,end in decoder.feed(data):
                glove.append({'t_s':(mono-origin)/1e9,'host_ns':host,'byte_end':end,'emf':decode_emf(frame),'pressure_grid':np.frombuffer(frame,dtype=np.uint8,count=460,offset=6).reshape(23,20).tolist()})
    if source_pairs.exists():analysis=rows(source_pairs)
    else:
        analysis=[];other=preview_frames[1];stamps=np.array([r['device_ns'] for r in other])
        if len(stamps):
            for row in preview_frames[0]:
                mate=other[int(np.argmin(abs(stamps-row['device_ns'])))];delta=abs(mate['device_ns']-row['device_ns'])/1e6
                if delta<=10:analysis.append(dict(row,image1=mate['image'],stereo_delta_ms=delta))
        if not analysis:raise RuntimeError('No stereo preview pairs satisfy the10ms device-time window')
        (image_root/'paired_frames.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in analysis),encoding='utf-8')
    prepared={'session':metadata['session_id'],'duration_s':metadata['duration_s'],'start_host_ns':metadata['start_host_ns'],'camera_frames':video_frames,'skeleton':skeleton,'raw_glove':glove,'analysis_frames':analysis,
              'new_physics_steps':0,'new_training_updates':0,'clock_alignment':'host receipt / bridge input; physical exposure synchronization unverified',
              'raw_sha256':{name:sha(SESSION/name) for name in ['camera.bin','glove.bin','openxr_skeleton.jsonl','calibration.json']},'wall_seconds':time.monotonic()-started}
    if export_previews:prepared['analysis_image_root']=str(image_root.resolve())
    save(OUT/'prepared.json',prepared)
    # Contact sheets are source review, with no fitted geometry.
    for batch in range((len(analysis)+23)//24):
        sheet=np.full((4*190,6*320,3),22,np.uint8)
        for cell,index in enumerate(range(batch*24,min((batch+1)*24,len(analysis)))):
            row=analysis[index];im=cv2.imread(str(image_root/row['image']));im=cv2.resize(im,(320,180));x=(cell%6)*320;y=(cell//6)*190;sheet[y:y+180,x:x+320]=im
            cv2.rectangle(sheet,(x,y),(x+250,y+24),(15,15,15),-1);cv2.putText(sheet,f'{index} | {row["t_s"]:.3f}s',(x+5,y+17),0,.48,(255,255,255),1)
        cv2.imwrite(str(OUT/f'contact-sheet-{batch}.jpg'),sheet)
    print(json.dumps({'camera_frames':[len(x) for x in video_frames],'skeleton':len(skeleton),'raw_glove':len(glove),'analysis_frames':len(analysis),'wall_seconds':prepared['wall_seconds']}),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare']);args=parser.parse_args()
    if args.stage=='prepare':prepare()


if __name__=='__main__':main()
