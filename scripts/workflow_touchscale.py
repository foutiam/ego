
"""TouchScale recording adapter and RGB-D perception for the native workflow."""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import argparse
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
import time

from workflow_segments import ROOT, VIEWER, Segments, identifier, read
from workflow_capture_inputs import digest, publish_json

FORMAT = 'touchscale_rgbd'
TRACK = 'object_rgbd_mesh'
HAND = 'human_rgbd_landmarks'
STREAMS = ('rgb_head', 'depth_head', 'wrist_left', 'wrist_right')
MODEL_EXTS = ('obj', 'mtl', 'png')


def source_paths(session, metadata):
    episode = identifier(metadata['episode_id'])
    model = identifier(metadata['object_id'])
    return {key:session/f'{episode}.{suffix}' for key,suffix in {
        'episode':'episode.h5','rgb_head':'rgb_head.mp4','depth_head':'depth_head.mkv',
        'wrist_left':'wrist_left.mp4','wrist_right':'wrist_right.mp4',
        'calibration':'head_param.json','registration':'kalibr_parameters.yaml',
        'tactile_left':'left_hand_data.npz','tactile_right':'right_hand_data.npz','description':'json',
        **{stream+'_timestamps':stream+'.csv' for stream in STREAMS}
    }.items()} | {kind:session/f'{model}.{kind}' for kind in MODEL_EXTS}


@lru_cache(maxsize=64)
def file_hash(path, size, modified):
    return digest(path)


def hashes(paths):
    return {p.name:file_hash(p,p.stat().st_size,p.stat().st_mtime_ns) for p in paths}


def nearest(clock, query):
    import numpy as np
    upper = np.searchsorted(clock,query).clip(0,len(clock)-1)
    lower = (upper-1).clip(0)
    return np.where(abs(clock[upper]-query)<abs(clock[lower]-query),upper,lower)


def load_clock(paths):
    import h5py
    import numpy as np
    with h5py.File(paths['episode'],'r') as h5:
        ns = h5['time/timestamp_ns'][:]
        stamps, indices = {}, {}
        for stream in STREAMS:
            group = h5['obs/video/'+stream]
            stamps[stream],indices[stream] = group['epoch'][:],group['src_idx'][:]
            if (not len(stamps[stream]) or len(stamps[stream])!=len(indices[stream])
                    or not np.isfinite(stamps[stream]).all() or (np.diff(stamps[stream])<=0).any()
                    or (np.diff(indices[stream])<=0).any() or (indices[stream]<0).any()):
                raise ValueError(f'Invalid TouchScale clock or source index: {stream}')
        if len(ns)!=len(stamps['rgb_head']) or len(ns)<2 or (np.diff(ns)<=0).any():
            raise ValueError('TouchScale reference and head RGB clocks do not match')
        tactile = {}
        for hand in ('left','right'):
            group = h5['obs/tactile/raw/'+hand]
            clock = group['t_epoch'][:]
            pads = [v[:].reshape(len(clock),-1) for k,v in group.items() if k.startswith('pad_')]
            if not pads or not len(clock) or (np.diff(clock)<=0).any():
                raise ValueError('Invalid TouchScale tactile source')
            tactile[hand] = (clock,np.sum([p.sum(axis=1) for p in pads],axis=0))
        task = dict(name=h5['task/name'][()].decode(),taskId=h5['task/task_id'][()].decode(),
                    success=bool(h5['task/success'][()]))
    return ns, stamps, indices, tactile, task


def capture(segment):
    import numpy as np
    meta_path=segment.session/'metadata.json'
    meta=read(meta_path)
    paths=source_paths(segment.session,meta)
    bound=hashes(paths.values())
    if bound!=meta['sourceSha256']:
        raise ValueError('TouchScale source changed since import')
    ns, clocks, source_indices, tactile, task=load_clock(paths)
    origin=ns[0]
    frames=[]
    anchor=clocks['rgb_head']
    peers={name:nearest(clocks[name],anchor) for name in STREAMS}
    contacts={name:np.searchsorted(t,anchor,side='right')-1 for name,(t,_) in tactile.items()}
    for i, (stamp, t) in enumerate(zip(anchor,(ns-origin)/1e9,strict=True)):
        if not segment.row['start_s']<=t<segment.row['end_s']:
            continue
        pairing={}
        for name in STREAMS:
            j=int(peers[name][i])
            lag=(float(clocks[name][j])-stamp)*1000
            pairing[name]=dict(index=int(source_indices[name][j]), deltaMs=float(lag),
                               available=bool(abs(lag)<=(5 if name=='depth_head' else 50)))
        timed_touch={}
        for name,(clock,force) in tactile.items():
            j=int(contacts[name][i])
            if j>=0 and 0<=stamp-clock[j]<=.050 and np.isfinite(force[j]):
                timed_touch[name]=dict(ageMs=float((stamp-clock[j])*1000),normalForceN=float(force[j]))
        frames.append(dict(time_s=float(t), deviceNs=str(int(ns[i])), streams=pairing, tactile=timed_touch))
    if not frames:
        raise ValueError('No head RGB observation in selected interval')
    base=VIEWER/'imported-recordings'/segment.recording_id
    for frame in frames:
        frame['cameras']=[_data_root.rel((base/'frames'/name/f"{frame['streams'][name]['index']:06d}.jpg"), ROOT).as_posix()
                          for name in ('rgb_head','wrist_left','wrist_right')]
    return dict(**segment.identity(), recordingFormat=FORMAT, recordingMetadata=dict(
        objectId=meta['object_id'], task=task, hand=meta['primary_hand'], cameraLabels=['头部 RGB-D','左腕 RGB','右腕 RGB'],
        objectModel=dict(id=meta['object_id'],label=meta['modelLabel'],meshUrl='/' + _data_root.rel((base/'model-preview.json'), ROOT/'outputs').as_posix(),meshAvailable=True)),
        associationClock='touchscale_episode_timestamps',physicalExposureSyncQualified=False,
        alignment=dict(tactileSamples=sum(len(x[0]) for x in tactile.values()),
                       tactileMatchedCameraFrames=sum(bool(f['tactile']) for f in frames),sdkMatchedCameraFrames=0),
        files={**bound,meta_path.name:digest(meta_path)}, frames=frames)


def decoder(path, depth=False):
    import cv2
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened() or depth and not cap.set(cv2.CAP_PROP_CONVERT_RGB,0):
        cap.release()
        raise ValueError(f'Cannot open {path.name} with its required pixel format')
    return cap


def decode_rows(paths, frames, selected):
    import cv2
    import numpy as np
    with ExitStack() as stack:
        streams={}
        for name in selected:
            cap=decoder(paths[name],name=='depth_head')
            stack.callback(cap.release)
            streams[name]=[cap,-1,None]
        for row in frames:
            decoded={}
            for name,(cap,pos,image) in streams.items():
                if not row['streams'][name]['available']:
                    continue
                index=row['streams'][name]['index']
                if index<pos:
                    raise ValueError(f'Non-monotonic selected {name} frame')
                if pos<0 and index:
                    cap.set(cv2.CAP_PROP_POS_FRAMES,index)
                    pos=index-1
                while pos<index:
                    ok,image=cap.read()
                    if not ok:
                        raise ValueError(f'Cannot decode {name} frame {index}')
                    pos+=1
                if name=='depth_head' and (image.dtype!=np.uint16 or image.ndim!=2):
                    raise ValueError('Head depth must decode as 16-bit scalar samples')
                streams[name]=[cap,pos,image]
                decoded[name]=image
            yield row,decoded


def mesh_vertices(path):
    import numpy as np
    with path.open(encoding='utf-8') as stream:
        vertices=np.asarray([tuple(map(float,line.split()[1:4])) for line in stream if line.startswith('v ')])
    if vertices.ndim!=2 or vertices.shape[1]!=3 or len(vertices)<10 or not np.isfinite(vertices).all():
        raise ValueError('Invalid TouchScale model vertices')
    return vertices


def write_mesh_preview(path, obj):
    vertices,faces=[],[]
    with obj.open(encoding='utf-8') as stream:
        for line in stream:
            if line.startswith('v '):
                vertices.append(list(map(float,line.split()[1:4])))
            elif line.startswith('f '):
                ids=[int(token.split('/')[0])-1 for token in line.split()[1:]]
                faces.extend([ids[:1]+ids[i:i+2] for i in range(1,len(ids)-1)])
    if not faces or min(map(min,faces))<0 or max(map(max,faces))>=len(vertices):
        raise ValueError('Invalid TouchScale mesh faces')
    publish_json(path,dict(vertices=vertices,faces=faces))


def write_recording_previews(segment, interval, streams=STREAMS):
    """Publish frames by each stream's own recorded source index."""
    import cv2
    import numpy as np

    source = source_paths(segment.session, read(segment.session/'metadata.json'))
    root = VIEWER/'imported-recordings'/segment.recording_id/'frames'
    for name in streams:
        (root/name).mkdir(parents=True,exist_ok=True)
    for frame, images in decode_rows(source, interval['frames'], streams):
        for name, image in images.items():
            suffix = f"{frame['streams'][name]['index']:06d}.jpg"
            destination = root/name/suffix
            if destination.is_file():
                continue
            if name == 'depth_head':
                values = np.clip((1500 - image.astype(np.float32)) * (255 / 1300), 0, 255)
                preview = cv2.applyColorMap(values.astype(np.uint8), cv2.COLORMAP_TURBO)
                preview[image == 0] = 0
            else:
                preview = image
            if not cv2.imwrite(str(destination), preview, [cv2.IMWRITE_JPEG_QUALITY, 88]):
                raise OSError(f'Cannot save preview {destination.name}')


def import_recording(session, object_id, seed):
    episode=identifier(session.name)
    registry=Segments()
    expected=_data_root.data_workspace()/'data/ego/external/touchscale'/episode
    if session.resolve()!=expected.resolve():
        raise ValueError('TouchScale source must be the extracted episode in the project recording directory')
    header=dict(schema='ego-imported-recording-v1',recording_format=FORMAT,session_id=episode,
                episode_id=episode,status='closed',object_id=identifier(object_id),
                modelLabel='白色陶瓷马克杯' if object_id=='153_ceramic_mug_white' else object_id)
    paths=source_paths(session,header)
    info=read(paths['description'])
    if info['episode_id']!=episode:
        raise ValueError('TouchScale episode identity mismatch')
    ns,_,_,_,task=load_clock(paths)
    period=float((ns[-1]-ns[0])/(len(ns)-1))/1e9
    end=float(ns[-1]-ns[0])/1e9+period
    seed_frame,x,y=seed
    if seed_frame<0 or not (0<x<1 and 0<y<1):
        raise ValueError('Expected a source RGB frame and normalized target point')
    header.update(duration_s=end,primary_hand=info['primary_hand'],sourceSha256=hashes(paths.values()),
                  modelUnits='normalized',targetSeed=dict(rgbIndex=int(seed_frame),x=x,y=y),task=task)
    row=dict(id='mug-pick-place',start_s=0.,end_s=end,category='normal',recorded_status='recorded',
             label=task['name'],recording_format=FORMAT)
    metadata=session/'metadata.json'
    if metadata.exists() and read(metadata)!=header:
        raise ValueError('Existing import has a different recording binding')
    publish_json(metadata,header)
    segment=registry.row(episode,row)
    interval=capture(segment)
    sample=next((f for f in interval['frames'] if f['streams']['rgb_head']['index']==int(seed_frame)),None)
    if sample is None or not sample['streams']['depth_head']['available']:
        raise ValueError('Target seed has no synchronized RGB-D frame')
    base=VIEWER/'imported-recordings'/episode
    write_recording_previews(segment, interval)
    write_mesh_preview(base/'model-preview.json',paths['obj'])
    publish_json(registry.registry/episode/'segments.json',
                 dict(schema='ego-workflow-segments-v1',recordingId=episode,segments=[row]))
    return segment.identity()


def skeleton(paths, frames, metadata, check):
    import cv2
    import numpy as np
    from visuotactile.pose import HandPose
    profile=read(paths['calibration'])['rgb_camera']['intrinsic']
    fx,fy,cx,cy=(profile[k] for k in ('fx','fy','ppx','ppy'))
    side=metadata['primary_hand'].title()
    # The original source is unmirrored. Only accept the declared physical hand.
    model=HandPose(side=side,min_detection=.35,fallback_min_detection=.18,strict_physical_side=True)
    field=[]
    try:
        for frame,images in decode_rows(paths,frames,('rgb_head','depth_head')):
            check()
            rgb=images['rgb_head']
            depth=images.get('depth_head')
            stamp=int(frame['deviceNs'])
            hit=model.infer(cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB),stamp,stamp,stamp)
            mirrored=hit.get('input_orientation')=='mirrored-selfie'
            expected=side if mirrored else {'Left':'Right','Right':'Left'}.get(side)
            out=dict(time_s=frame['time_s'],valid=False,reason='hand_not_observed',
                     tactile=frame['tactile'],coordinateSystem='head_rgb_optical',jointMetricStatus='not_available')
            if hit['detected'] and hit['hand']==expected:
                h,w=rgb.shape[:2]
                pix=np.asarray(hit['landmarks'])[:,:2]*[w,h]
                local=np.asarray(hit['world_landmarks'])
                out.update(valid=True,reason=None,hand=side.lower(),handPoints2d=pix.tolist(),
                           handEdges=hit['connections'],wristLocalPoints=(local-local[0]).tolist(),
                           jointMetricStatus='vision_relative_model',confidence=hit['confidence'])
                if depth is not None:
                    joints=[]
                    for px,py in pix:
                        x,y=np.rint([px,py]).astype(int)
                        patch=depth[max(0,y-2):min(h,y+3),max(0,x-2):min(w,x+3)] if 0<=x<w and 0<=y<h else np.empty(0)
                        z=patch[(patch>150)&(patch<1800)]
                        if len(z)<5 or np.ptp(z)>70:
                            joints.append(None)
                            continue
                        z=float(np.median(z))/1000
                        joints.append([(px-cx)*z/fx,(py-cy)*z/fy,z])
                    out.update(cameraDepthSurfacePointsM=joints,depthSupportedPoints=sum(p is not None for p in joints))
            field.append(out)
    finally:
        model.close()
    return field


def track(paths, frames, metadata, check):
    import cv2
    import numpy as np
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    # Target identity is one reviewed image point. All masks and poses are computed.
    intr=read(paths['calibration'])['rgb_camera']['intrinsic']
    fx,fy,cx,cy=(intr[k] for k in ('fx','fy','ppx','ppy'))
    seed=metadata['targetSeed']
    selected=next((i for i,f in enumerate(frames) if f['streams']['rgb_head']['index']==seed['rgbIndex']),None)
    if selected is None:
        raise ValueError('The selected interval must include the recorded target seed')
    reduced=[]
    for f,maps in decode_rows(paths,frames,('rgb_head','depth_head')):
        check()
        rgb=maps['rgb_head']
        depth=maps.get('depth_head')
        reduced.append((cv2.cvtColor(cv2.resize(rgb,None,fx=.5,fy=.5),cv2.COLOR_BGR2LAB),
                        depth[::2,::2].copy() if depth is not None else None))
    hh,ww=reduced[selected][0].shape[:2]
    target=np.array([seed['x']*ww,seed['y']*hh])
    x,y=np.rint(target).astype(int)
    lab,depth=reduced[selected]
    if depth is None:
        raise ValueError('Target seed has no synchronized depth')
    patch=depth[y-4:y+5,x-4:x+5]
    patch=patch[patch>0]
    if len(patch)<8:
        raise ValueError('Target seed has no reliable depth')
    seed_depth=float(np.median(patch))
    color=np.median(lab[y-3:y+4,x-3:x+4],axis=(0,1))
    vertices=mesh_vertices(paths['obj'])
    vertices-=np.median(vertices,axis=0)
    extent=np.ptp(vertices,axis=0)

    def select(i, hint, depth_hint, radius):
        image,z=reduced[i]
        if z is None:
            return None
        u,v=hint
        x0,x1=max(0,int(u-radius)),min(ww,int(u+radius+1))
        y0,y1=max(0,int(v-radius)),min(hh,int(v+radius+1))
        data=z[y0:y1,x0:x1].astype(float)
        source=image[y0:y1,x0:x1].astype(float)
        difference=source-color
        valid=(abs(data-depth_hint)<70)&(data>150)&(data<1500)
        valid&=(np.linalg.norm(difference[...,1:],axis=2)<4)&(abs(difference[...,0])<15)
        mask=cv2.morphologyEx(valid.astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        _,labels,stats,centers=cv2.connectedComponentsWithStats(mask)
        choices=[]
        for label in range(1,len(stats)):
            bx,by,w,h,n=stats[label]
            if not 32<=n<=3300 or min(w,h)<6 or max(w,h)>radius*1.8:
                continue
            local=(labels==label)&valid
            ys,xs=np.nonzero(local)
            dep=data[local]
            if len(dep)<25 or np.quantile(dep,.9)-np.quantile(dep,.1)>100:
                continue
            center=centers[label]+[x0,y0]
            cd=float(np.median(dep))
            score=np.linalg.norm(center-hint)+abs(cd-depth_hint)*.19-3.5*np.log(len(dep))
            xyz=np.c_[(2*(xs+x0)-cx)*(dep/1000)/fx,(2*(ys+y0)-cy)*(dep/1000)/fy,dep/1000]
            contours,_=cv2.findContours(local.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            line=(max(contours,key=cv2.contourArea).reshape(-1,2)+[x0,y0])*2
            choices.append((score,center,cd,xyz,line))
        return min(choices,key=lambda v:v[0]) if choices else None

    init=select(selected,target,seed_depth,43)
    if init is None:
        raise ValueError('Target seed did not generate a coherent RGB-D mask')
    # Recover an approximate fixed scale from the seed surface and the CAD's declared vertical axis.
    # TouchScale mesh assets use Y up. The initial cup is upright in the task.
    xyz=init[3]
    visible_span=np.quantile(xyz,.95,axis=0)-np.quantile(xyz,.05,axis=0)
    scale=float(max(visible_span[0]/max(extent[0],extent[2]),visible_span[1]/extent[1]))
    if not .012<=scale<=.20:
        raise ValueError('Target depth and image extent do not support a plausible model scale')
    points=vertices[::max(1,len(vertices)//5000)]*scale
    tree=cKDTree(points)
    start_center=xyz.mean(0)+[0.,0.,.015]

    def fit(cloud, center, rot):
        sample=cloud[::max(1,len(cloud)//180)]
        for _ in range(7):
            distances,near=tree.query((sample-center)@rot)
            keep=distances<=np.quantile(distances,.78)
            dst=sample[keep]
            src=points[near[keep]]
            from_center=src.mean(0)
            to_center=dst.mean(0)
            k=(src-from_center).T@(dst-to_center)
            u,_,vt=np.linalg.svd(k)
            correction=np.eye(3)
            correction[-1,-1]=np.linalg.det(vt.T@u.T)
            rot=vt.T@correction@u.T
            center=to_center-rot@from_center
        distances=tree.query((sample-center)@rot)[0]
        return float(np.median(distances)),center,rot

    initial=min((fit(xyz,start_center,Rotation.from_euler('zy',[180,a],degrees=True).as_matrix())
                 for a in range(0,360,45)),key=lambda v:v[0])
    result=[None]*len(frames)
    for direction,indices in ((1,range(selected,len(frames))),(-1,range(selected-1,-1,-1))):
        previous=init
        last=initial
        for i in indices:
            check()
            found=init if i==selected else select(i,previous[1],previous[2],48)
            out=dict(time_s=frames[i]['time_s'],valid=False,reason='no_reliable_rgbd_target',
                     coordinateSystem='head_rgb_optical',tactile=frames[i]['tactile'])
            if found is not None:
                _,px,z,cloud,line=found
                err,center,rotation=fit(cloud,last[1]+np.median(cloud,axis=0)-np.median(previous[3],axis=0),last[2])
                jump=np.linalg.norm(center-last[1])
                if err<=.014 and jump<=.045 and len(line)>4:
                    cam=points@rotation.T+center
                    projected=np.c_[fx*cam[:,0]/cam[:,2]+cx,fy*cam[:,1]/cam[:,2]+cy]
                    hull=cv2.convexHull(projected.astype('float32')).reshape(-1,2)
                    out.update(valid=True,reason=None,previewLines=[np.vstack([hull,hull[0]]).tolist()],
                               observedContour=line.tolist(),centerCameraM=center.tolist(),
                               rotationCamera=rotation.tolist(),orientationQualified=False,
                               fitMedianM=err,pointCount=len(cloud),modelScaleMPerUnit=scale)
                    previous=found
                    last=(err,center,rotation)
                else:
                    out['reason']='surface_or_motion_check_failed'
                    out.update(fitMedianM=err,stepM=float(jump))
            result[i]=out
    return result


def run(segment, stage, method, interval, check):
    import cv2
    cv2.setNumThreads(1)
    expected={'tracking':TRACK,'skeleton':HAND}
    if expected.get(stage)!=method:
        raise ValueError('This recording requires its RGB-D tracking or visual hand method')
    metadata=read(segment.session/'metadata.json')
    paths=source_paths(segment.session,metadata)
    return (track if stage=='tracking' else skeleton)(paths,interval['frames'],metadata,check)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode',type=Path)
    parser.add_argument('object_id')
    parser.add_argument('--seed',nargs=3,type=float,required=True,metavar=('RGB_FRAME','X','Y'))
    args=parser.parse_args()
    print(import_recording(args.episode,args.object_id,args.seed))
