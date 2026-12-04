"""Recorded-image target selection, independent of reconstruction or training."""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
from pathlib import Path
import base64
import hashlib
import json
import math
import re
import time
import uuid
from urllib.parse import unquote,urlsplit

PROJECT=Path(__file__).resolve().parents[4]

LEGACY_RECOMPUTABLE={'object_v5_posterior','object_v5_forward','robot_direction','robot_topo'}
GENERIC_COMPARISONS={'object_generic_contact_motion'}
EMF_COMPUTATIONS={'human_emf','robot_topo_emf'}
RECOMPUTABLE=LEGACY_RECOMPUTABLE | GENERIC_COMPARISONS | EMF_COMPUTATIONS | {'object_contact_v6'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)


def bundle(path,clip):
    path=Path(path)
    if path.suffix.lower()=='.json':
        body=read(path)
        if body.get('clip',body.get('id'))!=clip:
            raise ValueError('Source preview body belongs to another clip')
        return body
    text=Path(path).read_text(encoding='utf-8-sig')
    match=re.match(r'\(window\.(?:REVIEW_COMPUTED_CLIPS|REVIEW_CLIPS|REVIEW_SOURCE_CLIPS)\s*\|\|=\s*\{\}\)\[("[^"\r\n]+")\]\s*=',text)
    if match:
        if json.loads(match.group(1))!=clip:
            raise ValueError('Source preview clip identity differs')
    else:
        match=re.match(r'\(function\(\)\{const data=',text)
    if not match:
        raise ValueError('Unrecognized source preview format')
    body,_=json.JSONDecoder().raw_decode(text[match.end():])
    if body.get('clip',body.get('id'))!=clip:
        raise ValueError('Source preview body belongs to another clip')
    return body


def validated_pose(pose, cam, x, y):
    """Validate the human-aligned optical-frame pose against its pixel seed."""
    if not isinstance(pose, dict) or pose.get('frame') != 'cam0_optical':
        raise ValueError('目标位姿必须使用 CAM0 光学坐标系')
    values = [pose.get('translationM'), pose.get('rotationDeg')]
    if any(not isinstance(v, list) or len(v) != 3 or
           any(type(q) not in (int, float) or not math.isfinite(q) for q in v) for v in values):
        raise ValueError('目标位姿需要三轴平移和三轴旋转')
    (tx, ty, tz), angles = values
    if not (.1 <= tz <= 3 and abs(tx) <= 3 and abs(ty) <= 3 and all(abs(a) <= 180 for a in angles)):
        raise ValueError('目标位姿超出编辑范围')
    if math.hypot(cam.focal*tx/tz + cam.width/2 - x, cam.focal*ty/tz + cam.height/2 - y) > .25:
        raise ValueError('目标位姿投影与当前选点不一致')
    return dict(frame='cam0_optical', translationM=[float(tx),float(ty),float(tz)],
                rotationDeg=[float(a) for a in angles])


class TargetControls:
    def __init__(self,viewer,allowed):
        self.viewer=Path(viewer).resolve();self.allowed=set(allowed);self.root=self.viewer/'targets'

    def current(self,clip):
        if clip not in self.allowed:
            raise ValueError('Unknown canonical clip')
        pointer=self.root/clip/'current.json'
        if not pointer.is_file():
            return None
        item=read(pointer);path=Path(item['specPath']).resolve(strict=True)
        if not _data_root.within(path, self.root/clip)or not path.is_file():
            raise ValueError('Target selection path is outside this clip')
        spec=read(path)
        if spec.get('clip')!=clip or spec.get('revision')!=item.get('revision'):
            raise ValueError('Target selection identity differs')
        return dict(spec,specPath=str(path))

    def _asset(self,name):
        if not name:
            return None
        parsed=urlsplit(name)
        if parsed.scheme or parsed.netloc or parsed.query or parsed.fragment:
            raise ValueError('Preview image is not a local recording asset')
        path=(self.viewer/unquote(parsed.path)).resolve()
        if not _data_root.within(path, PROJECT):
            raise ValueError('Preview image is outside project recordings')
        return path if path.is_file() else None

    def _recorded_bundles(self,clip,exclude=None):
        for path in (self.viewer/f'frames-{clip}.js',self.viewer/f'source-{clip}.json',self.viewer/f'source-{clip}.js'):
            if path!=exclude and path.is_file():
                yield bundle(path,clip),path

    def _source(self,clip):
        pointer=self.viewer/'computed'/clip/'manifest.json'
        if pointer.is_file():
            item=read(pointer);name=item.get('resultBundleUrl')
            if item.get('clip')==clip and isinstance(name,str):
                path=(self.viewer.parent/unquote(name)).resolve()
                if _data_root.within(path, self.viewer/'computed'/clip) and path.is_file():
                    data=bundle(path,clip)
                    if data.get('frames'):
                        return data,path
        for data,path in self._recorded_bundles(clip):
            if data.get('frames'):
                return data,path
        raise ValueError('Recorded preview image has not been prepared')

    def _alternate_bundles(self,clip,exclude):
        pointer=self.viewer/'computed'/clip/'manifest-30hz.json'
        if pointer.is_file():
            index=read(pointer)
            name=index.get('objectBundleUrl')
            if (index.get('clip')==clip and index.get('status')=='complete' and
                    index.get('outputHz')==30 and isinstance(name,str)):
                path=(self.viewer.parent/unquote(name)).resolve()
                if (path!=exclude and _data_root.within(path, self.viewer/'computed'/clip/'versions') and
                        path.is_file() and digest(path)==index.get('objectBundleSha256')):
                    yield bundle(path,clip),path
        yield from self._recorded_bundles(clip,exclude)

    def _virtual_preview(self,clip,raw,session):
        """Generate the CAM0 view from this exposure and its recorded calibration."""
        import cv2
        import retarget_review_camera
        calibration=session/'calibration.json'
        identity=':'.join(digest(p) for p in (raw,calibration,retarget_review_camera.__file__))
        key=hashlib.sha256(identity.encode()).hexdigest()[:20]
        destination=self.root/clip/'previews'/f'{key}-cam0-virtual120.jpg'
        if not destination.is_file():
            image=cv2.imread(str(raw))
            if image is None:
                raise ValueError('无法解码当前曝光的 CAM0 原图')
            image=cv2.resize(image,(960,540),interpolation=cv2.INTER_AREA)
            cam=retarget_review_camera.ReviewCamera(read(calibration)['reported']['/ego/camera/0/intrinsics'])
            projected=cam.image(image)
            self._write_image(destination,projected,88)
        return destination

    @staticmethod
    def _matching_exposure(data,device_ns,time_s=None):
        for i,row in enumerate(data['frames']):
            cameras=row.get('cameras') or []
            if not cameras:
                continue
            camera=cameras[0]
            if camera.get('eye',camera.get('camera',0))!=0 or str(camera.get('deviceNs'))!=str(device_ns):
                continue
            if time_s is None or abs(float(row['time_s'])-time_s)<=1e-6:
                return i,row
        return None

    def _exposure(self, clip, data, source, frame_index, device_ns):
        if device_ns is None:
            if frame_index >= len(data['frames']):
                raise ValueError('Preview frame is outside this recording')
            return data['frames'][frame_index], source, frame_index
        if not re.fullmatch(r'[0-9]{1,24}',str(device_ns)):
            raise ValueError('Invalid target exposure')
        found=self._matching_exposure(data,device_ns)
        if found:
            return found[1],source,found[0]
        for candidate,path in self._alternate_bundles(clip,source):
            found=self._matching_exposure(candidate,device_ns)
            if found:
                return found[1],path,found[0]
        raise ValueError('当前截图没有可用于选点的同曝光原始图像')

    @staticmethod
    def _write_image(destination,image,quality):
        import cv2
        destination.parent.mkdir(parents=True,exist_ok=True)
        temp=destination.with_name(f'{destination.stem}-{uuid.uuid4().hex}.jpg')
        try:
            if not cv2.imwrite(str(temp),image,[cv2.IMWRITE_JPEG_QUALITY,quality]):
                raise ValueError('无法保存当前曝光的预览')
            temp.replace(destination)
        finally:
            temp.unlink(missing_ok=True)

    def _recover_raw(self,clip,camera,time_s,session):
        """Recover one CAM0 exposure using the bound recording packet index."""
        if camera.get('eye',camera.get('camera',0))!=0:
            raise ValueError('目标预览需要 CAM0 原始曝光')
        device_ns=int(camera['deviceNs'])
        inventory=_data_root.data_workspace()/'outputs/retarget-human-contact-20261020/human'
        packets=inventory/'camera-packets.jsonl'
        capture=session/'camera.bin'
        channels_path=session/'channels.json'
        if (not packets.is_file() or not (inventory/'ingest.json').is_file() or
                read(inventory/'ingest.json').get('session')!=session.name or not capture.is_file()):
            raise ValueError('当前曝光缺少 CAM0 原始图像，且没有匹配的录制索引')
        versions=[path.stat() for path in (packets,capture)]
        key=hashlib.sha256(repr((session.name,time_s,[(p.st_size,p.st_mtime_ns) for p in versions],
                                 digest(channels_path))).encode()).hexdigest()[:20]
        destination=self.root/clip/'previews'/key/f'{device_ns}.jpg'
        if destination.is_file():
            return destination
        window=[]
        with packets.open(encoding='utf-8') as stream:
            for line in stream:
                row=json.loads(line)
                if row['time_s']>time_s+.25:
                    break
                if row['camera']==0 and row['time_s']>=time_s-2.5:
                    window.append(row)
        hits=[r for r in window if r['device_ns']==device_ns]
        if len(hits)!=1 or abs(hits[0]['time_s']-time_s)>1e-6:
            raise ValueError('录制中没有与所选相机和时间匹配的曝光')
        import av
        import sys
        code=str(PROJECT/'code')
        if code not in sys.path:
            sys.path.insert(0,code)
        from visuotactile.protocol import VisioDecoder,first,protobuf
        parser=VisioDecoder()
        parser.channels={int(k):dict(v,schema_data=base64.b64decode(v['schema_data']))
                         for k,v in read(channels_path).items()}
        decoder=av.CodecContext.create('hevc','r')
        decoder.thread_count=1
        ready=False
        def exact(frames):
            return next((frame for frame in frames if frame.pts==device_ns),None)
        frame=None
        with capture.open('rb') as raw:
            for row in window:
                start,stop=row['raw_begin'],row['raw_end']
                if not 0<=start<stop<=versions[1].st_size or stop-start>8_000_000:
                    raise ValueError('录制相机包索引超出文件范围')
                raw.seek(start)
                messages=parser.feed(raw.read(stop-start),row['host_ns'],row['host_mono_ns'])
                matching=[m for m in messages if m.device_ns==row['device_ns']
                          and parser.channels.get(m.stream_id,{}).get('topic','').endswith('/0')
                          and parser.channels.get(m.stream_id,{}).get('schema')=='foxglove.CompressedVideo']
                if len(matching)!=1:
                    raise ValueError('录制相机包与曝光索引不一致')
                payload=first(protobuf(matching[0].payload),3,b'')
                if not ready:
                    vps=next((m.start() for m in re.finditer(rb'\x00\x00\x00?\x01',payload)
                              if m.end()<len(payload) and (payload[m.end()]>>1)&63==32),None)
                    if vps is None:
                        continue
                    payload=payload[vps:]
                    ready=True
                packet=av.Packet(payload)
                packet.pts=packet.dts=row['device_ns']
                frame=exact(decoder.decode(packet))
                if frame is not None:
                    break
        if frame is None and ready:
            frame=exact(decoder.decode(None))
        if frame is None:
            raise ValueError('无法从录制解码该次 CAM0 曝光')
        if any((now.st_size,now.st_mtime_ns)!=(old.st_size,old.st_mtime_ns)
               for now,old in zip((packets.stat(),capture.stat()),versions)):
            raise ValueError('录制文件读取期间发生变化，请重新打开预览')
        self._write_image(destination,frame.reformat(width=960,height=540,format='bgr24').to_ndarray(),92)
        return destination

    def _preview_images(self,clip,frame,source,session):
        camera=frame['cameras'][0]
        raw=self._asset(camera.get('rawUrl'))
        if raw is None:
            # Look only for the requested eye and exact device/host exposure.
            # A neighboring frame cannot back a point or pose edit.
            for candidate,path in self._alternate_bundles(clip,source):
                found=self._matching_exposure(candidate,camera['deviceNs'],float(frame['time_s']))
                if found:
                    alternate=found[1]['cameras'][0]
                    raw=self._asset(alternate.get('rawUrl'))
                    if raw is not None:
                        camera,source=alternate,path
                        break
        if raw is None:
            raw=self._recover_raw(clip,camera,float(frame['time_s']),session)
            image=self._virtual_preview(clip,raw,session)
        else:
            image=self._asset(camera.get('virtualUrl')) or self._virtual_preview(clip,raw,session)
        return raw,image,source

    def preview(self,clip,frame_index=0,source_device_ns=None):
        if clip not in self.allowed or isinstance(frame_index,bool)or not isinstance(frame_index,int)or frame_index<0:
            raise ValueError('Invalid preview clip or frame')
        from workflow_segments import Segments
        registry = Segments(self.viewer, PROJECT)
        segment = next((s for s in registry.items() if s.key == clip and s.legacy), None)
        if segment is None:
            raise ValueError('Recorded target editor requires prepared object inputs')
        session = segment.session
        data,source=self._source(clip)
        frame,source,frame_index=self._exposure(clip,data,source,frame_index,source_device_ns)
        camera=frame['cameras'][0]
        raw,image,source=self._preview_images(clip,frame,source,session)
        point=None;point_source='no_target_point_yet';outline=[];pose_candidate=None
        for mid in('object_contact_v6_fused','object_v5_posterior','object_historical'):
            overlay=frame.get('overlays',{}).get(mid,{})
            candidate=overlay.get('center2d')
            if candidate and len(candidate)==2 and all(isinstance(x,(int,float))and math.isfinite(x)for x in candidate):
                point=[float(x)for x in candidate];point_source='saved_projection_candidate';outline=overlay.get('cupLines2d',[])
                camera_pose=frame.get('cameraPose') or {}
                if camera_pose.get('valid') and overlay.get('center_reference_m') is not None:
                    pose_candidate=dict(centerReference=overlay['center_reference_m'],axisReference=overlay.get('axis_reference'),
                                        rotationReference=overlay.get('rotation_reference'),cameraRotation=camera_pose['R'],
                                        cameraTranslation=camera_pose['t'])
                break
        if point is None:
            # Reuse only a saved mask from this exact exposure. A nearby mask
            # or the other eye's preview is not a synchronized target label.
            masks=_data_root.data_workspace()/'outputs/retarget-human-contact-20261020/human/segmentation/eye-0.json'
            if masks.is_file():
                item=next((r for r in read(masks)if str(r.get('device_ns'))==str(camera['deviceNs'])and abs(float(r.get('time_s',-1))-float(frame['time_s']))<1e-6 and r.get('mask')),None)
                if item:
                    path=(_data_root.join(PROJECT, item['mask'])).resolve()
                    if _data_root.within(path, PROJECT)and path.is_file():
                        import sys
                        scripts=str(PROJECT/'scripts')
                        if scripts not in sys.path:sys.path.insert(0,scripts)
                        import cv2
                        from retarget_review_camera import ReviewCamera
                        mask=cv2.imread(str(path),0)
                        if mask is not None and (mask>0).sum()>20:
                            mask=cv2.resize(mask,(960,540),interpolation=cv2.INTER_NEAREST)
                            moment=cv2.moments((mask>0).astype('uint8'))
                            cam=ReviewCamera(read(session/'calibration.json')['reported']['/ego/camera/0/intrinsics'])
                            point=cam.points([[moment['m10']/moment['m00'],moment['m01']/moment['m00']]])[0]
                            point_source='same_exposure_saved_mask_candidate'if point else'no_target_point_yet'
        selected=self.current(clip)
        same_selection=bool(selected and str(selected['sourceDeviceNs'])==str(camera['deviceNs']))
        if same_selection:
            point=selected['point'];point_source='user_selection'
        snapshot=selected.get('objectProfileSnapshot') if selected else None
        profile_id=snapshot.get('object_id') if isinstance(snapshot,dict) else 'white_cup_2'
        public=dict(clip=clip,frameIndex=frame_index,time_s=float(frame['time_s']),eye=0,
                    imageUrl=_data_root.rel(image, self.viewer.parent).as_posix(),width=960,height=540,
                    viewpointSpace='cam0_virtual120',point=point,pointSource=point_source,targetOutline=outline,
                    sourceDeviceNs=str(camera['deviceNs']),targetRevision=selected['revision']if selected else'default',
                    objectProfile=read(session/'metadata.json')['object_profile'],
                    objectProfileId=profile_id,objectProfileSnapshot=snapshot,
                    poseCandidate=pose_candidate,targetPose=selected.get('targetPose') if same_selection else None,
                    savedTargetDeviceNs=selected.get('sourceDeviceNs') if selected else None)
        private=dict(recordingPath=session,sourceBundle=str(source),virtualImage=str(image),rawImage=str(raw),rawImageSha256=digest(raw))
        return public,private

    def save(self,body):
        clip=body.get('clip');index=body.get('frameIndex',0)
        if body.get('eye',0)!=0 or body.get('viewpointSpace')!='cam0_virtual120':
            raise ValueError('Target selection requires the displayed CAM0 view')
        preview,source=self.preview(clip,index,body.get('sourceDeviceNs'))
        if body.get('targetRevision',preview['targetRevision']) != preview['targetRevision']:
            raise ValueError('目标版本已改变，请重新读取位姿后保存')
        index=preview['frameIndex']
        session=source['recordingPath']
        import sys
        profile_dir=str(Path(__file__).resolve().parent.parent/'compute')
        if profile_dir not in sys.path:sys.path.append(profile_dir)
        from object_profiles import profile_snapshot
        requested_profile=body.get('objectProfileId',preview.get('objectProfileId','white_cup_2'))
        if not isinstance(requested_profile,str):raise ValueError('Object profile ID must be a string')
        profile=profile_snapshot(requested_profile,selected_session=session.name)
        if abs(float(body.get('time_s',preview['time_s']))-preview['time_s'])>1e-6:
            raise ValueError('The target edit refers to a different source time')
        if body.get('sourceDeviceNs')is not None and str(body['sourceDeviceNs'])!=preview['sourceDeviceNs']:
            raise ValueError('The target edit refers to a different camera frame')
        x,y=body.get('x'),body.get('y')
        if any(isinstance(z,bool)or not isinstance(z,(int,float))or not math.isfinite(z)for z in(x,y))or not(0<=x<960 and 0<=y<540):
            raise ValueError('Target point is outside the displayed image')
        import sys
        scripts=str(PROJECT/'scripts')
        if scripts not in sys.path:sys.path.insert(0,scripts)
        import cv2
        import numpy as np
        from retarget_review_camera import ReviewCamera
        calibration=read(session/'calibration.json')
        cam=ReviewCamera(calibration['reported']['/ego/camera/0/intrinsics'])
        if not cam.valid[min(539,round(y)),min(959,round(x))]:
            raise ValueError('Target point is in the black invalid camera region')
        xx=np.array([[x]],np.float32);yy=np.array([[y]],np.float32)
        raw=[float(cv2.remap(m,xx,yy,cv2.INTER_LINEAR)[0,0])for m in cam.maps]
        roundtrip=cam.points([raw])[0]
        if roundtrip is None or np.linalg.norm(np.asarray(roundtrip)-[x,y])>.25:
            raise ValueError('Target coordinate projection did not pass the camera round-trip check')
        pose=validated_pose(body['targetPose'],cam,x,y) if 'targetPose' in body else None
        ids=body.get('methodIds',[])
        if not isinstance(ids,list)or len(ids)>100 or any(not isinstance(m,str)for m in ids):
            raise ValueError('Selected methods are invalid')
        affected=list(dict.fromkeys(m for m in ids if m in RECOMPUTABLE))
        source_pixels=cv2.imread(source['rawImage'])
        if source_pixels is None:
            raise ValueError('Selected source image could not be decoded')
        source_size=[int(source_pixels.shape[1]),int(source_pixels.shape[0])]
        eye_seed=dict(positive=[raw],negative=[],source_image=source['rawImage'],
                      source_sha256=source['rawImageSha256'],source_image_size=source_size,
                      seed_coordinate_grid=[960,540],
                      source_device_ns=preview['sourceDeviceNs'],source_time_s=preview['time_s'],
                      source_identity='same_exposure_recorded_preview'if source_size!=[960,540]else'same_exposure_source_image')
        revision=uuid.uuid4().hex[:16]
        spec=dict(schema='recorded-target-seed-v1',clip=clip,revision=revision,createdAt=time.time(),
                  frameIndex=index,time_s=preview['time_s'],sourceDeviceNs=preview['sourceDeviceNs'],
                  eye=0,viewpointSpace='cam0_virtual120',point=[float(x),float(y)],rawPoint=raw,
                  sourceImage=source['rawImage'],sourceImageSha256=source['rawImageSha256'],
                  sourceImageSize=source_size,seedCoordinateImageSize=[960,540],
                  sourceBundle=source['sourceBundle'],virtualImage=source['virtualImage'],
                  initial_target=dict(anchor_index=index,anchor_time_s=preview['time_s'],source_device_ns=preview['sourceDeviceNs'],
                      source='user_click',seed_coordinate_grid=[960,540],eyes={'0':eye_seed}),
                  affectedMethodIds=affected,selectionScope='Target identity initialization, not a metric pose/contact label',
                  calibrationSha256=digest(session/'calibration.json'),
                  objectProfileId=requested_profile,objectProfileSnapshot=profile)
        if pose is not None:
            spec['targetPose']=pose
        path=self.root/clip/'selections'/f'{revision}.json'
        write(path,spec);write(self.root/clip/'current.json',dict(clip=clip,revision=revision,specPath=str(path)))
        return dict(spec,specPath=str(path))
