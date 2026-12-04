"""Lossless fast transport derived from legacy portable replay caches."""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import base64
import gzip
import hashlib
import json
import time
from pathlib import Path
from urllib.parse import quote

from retarget_review_events import ROOT, read, write

OUT=_data_root.data_workspace()/'outputs/retarget-timeline-20261017'
BASE=OUT/'fast-cache'
URL='http://127.0.0.1:8780/'


def fingerprint(directory):
    p=OUT/'sessions'/directory.name/'timeline-data.js'
    stat=p.stat()
    return hashlib.sha256((f'{p}:{stat.st_size}:{stat.st_mtime_ns}:'+hashlib.sha256(Path(__file__).read_bytes()).hexdigest()).encode()).hexdigest()


def load_legacy(path):
    text=path.read_text(encoding='utf-8');start=text.index('JSON.parse(')+len('JSON.parse(')
    payload,_=json.JSONDecoder().raw_decode(text,start)
    return json.loads(payload)


def compute(directory,progress=lambda *args:None):
    sid=directory.name;revision=fingerprint(directory);source=OUT/'sessions'/sid/'timeline-data.js';started=time.perf_counter()
    progress('unpack_existing_cache',0,4);data=load_legacy(source)
    if data['session']!=sid:raise ValueError('Legacy cache/session mismatch')
    target=BASE/sid/revision[:16];target.mkdir(parents=True,exist_ok=True)
    asset=lambda p: URL+quote(str(_data_root.rel(p, OUT)).replace('\\','/'))

    def binary(name,value):
        path=target/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(value);return asset(path)

    def image(name,value):
        if not value.startswith('data:'):return value
        return binary(name,base64.b64decode(value.split(',',1)[1]))

    pressure=base64.b64decode(data.pop('pressure_base64'))
    pressure_url=binary('pressure.bin',pressure)
    data['images']=[[image(f'images/{i}-{view}.jpg',value) for view,value in enumerate(pair)] for i,pair in enumerate(data['images'])]
    video_urls=[]
    for cam,value in enumerate(data.pop('videos')):
        path=OUT/'sessions'/sid/f'media/camera-{cam}.mp4'
        if path.exists():
            # Verify that streaming the existing MP4 preserves the portable payload.
            if hashlib.sha256(path.read_bytes()).digest()!=hashlib.sha256(base64.b64decode(value)).digest():
                raise ValueError('External video differs from legacy replay')
            video_urls.append(asset(path)+'?revision='+revision[:16])
        else:video_urls.append(binary(f'camera-{cam}.mp4',base64.b64decode(value)))
    data['video_urls']=video_urls
    progress('externalize_frames',1,4)
    scene=data.get('depth_scene_review')
    if scene:
        if scene.get('comparison_image'):scene['comparison_image']=image('scene-comparison.jpg',scene['comparison_image'])
        for i,frame in enumerate(scene['frames']):
            if frame.get('depth_image_data'):frame['depth_image_data']=image(f'depth/{i}.jpg',frame['depth_image_data'])
            cloud=frame.pop('cloud_xyzrgb',[]);path=target/f'cloud/{i}.json.gz';path.parent.mkdir(exist_ok=True)
            payload=json.dumps(cloud,separators=(',',':'),allow_nan=False).encode()
            path.write_bytes(gzip.compress(payload,compresslevel=1,mtime=0))
            frame.update(cloud_xyzrgb=[],cloud_url=asset(path),cloud_loaded=False,cloud_display_count=len(cloud))
    progress('compress_metadata',2,4)
    data.update(transport='external-media-v1',pressure_url=pressure_url,pressure_byte_length=len(pressure))
    payload=json.dumps(data,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
    path=target/'core.json.gz';path.write_bytes(gzip.compress(payload,compresslevel=3,mtime=0))
    report=dict(schema='fast-timeline-transport-v1',session=sid,source_revision=revision,cache_revision=data.get('cache_revision'),
                core_url=asset(path),core_bytes=len(payload),core_transfer_bytes=path.stat().st_size,
                pressure_url=pressure_url,pressure_bytes=len(pressure),legacy_bytes=source.stat().st_size,
                video_urls=video_urls,analysis_frames=len(data['computed']['frames']),source_counts=dict(skeleton=len(data['skeleton']),glove=len(data['raw_glove'])),
                media_externalized=True,clouds_lazy=True,build_seconds=round(time.perf_counter()-started,3),
                new_physics_steps=0,new_training_updates=0)
    if fingerprint(directory)!=revision:raise ValueError('Replay cache changed while fast transport was being generated')
    write(BASE/sid/'report.json',report);progress('complete',4,4);return report
