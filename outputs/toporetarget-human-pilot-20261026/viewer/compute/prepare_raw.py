"""Recover derived clip inputs from existing raw packets, without new models.

Target masks originate in the existing low-rate segmentation. They are forward
transported/refined in images, remain identity candidates and never become
metric ground truth. SDK articulation is untouched; the inherited fitted
tag-to-wrist bridge remains explicitly unqualified.
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
from pathlib import Path
import json,base64,csv,re,os,time,hashlib
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from perception import PROJECT,ROOT,SESSION,read,unit

VIEWER=ROOT/'viewer';RAW=_data_root.data_workspace()/'outputs/retarget-human-contact-20261020/human'
SOURCE=_data_root.data_workspace()/'outputs/retarget-whitecup-human-grounded-20261022/source'

class PreparationMissing(Exception):pass

def target_seed_identity(target):
    """Keep target-dependent masks separate from the shared exposure schedule."""
    if target is None:return 'default'
    return hashlib.sha256(json.dumps(target,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def active_target_asset(value, project=PROJECT):
    """Resolve a saved recording asset in the current project, including migrated paths."""
    source = _data_root.resolve(value)
    root = project.resolve()
    path = (root / source).resolve(strict=True)
    if not _data_root.within(path, root) or not path.is_file():
        raise ValueError('Target anchor asset is outside the recording project')
    return path


def sampling_contract(sampling_hz=8,max_frames=None):
    """The requested schedule is part of input identity, never synthetic FPS."""
    if str(sampling_hz).lower()=='native':hz='native'
    else:
        try:hz=float(sampling_hz)
        except (TypeError,ValueError):raise ValueError('sampling_hz must be 8, 15, 30 or native')
        if hz not in (8,15,30):raise ValueError('sampling_hz must be 8, 15, 30 or native')
        hz=int(hz)
    if max_frames is not None and (isinstance(max_frames,bool) or not isinstance(max_frames,int) or max_frames<1):
        raise ValueError('max_frames must be a positive integer')
    contract=dict(schema='recorded-exposure-sampling-v1',requested_hz=hz,max_frames=max_frames,
        left_selection='legacy_host_receipt_forward_grid'if hz==8 else'native_left_exposures'if hz=='native'else'left_device_forward_grid',
        stereo_pair_rule='nearest_device_timestamp',max_stereo_device_gap_ms=5,
        interpolation=False,physical_exposure_sync_qualified=False)
    if hz!=8:
        contract['equal_host_receipt_policy']='keep_first_record_others_as_omitted; reject_decreasing'
    return contract


def select_pairs(packet,operation,sampling_hz=8,max_frames=None):
    """Choose only recorded exposures; right-eye absence never invents a frame."""
    contract=sampling_contract(sampling_hz,max_frames);hz=contract['requested_hz']
    if not all(packet):raise PreparationMissing('Raw compressed video packets missing for one camera')
    right_devices=np.asarray([r['device_ns']for r in packet[1]],np.int64)
    if hz==8:
        # Preserve the existing default schedule and its causal SDK association.
        times=np.asarray([r['time_s']for r in packet[0]])
        selected=[packet[0][min(int(np.searchsorted(times,stamp)),len(times)-1)]
            for stamp in np.arange(operation['start_s'],operation['end_s'],.125)]
    else:
        left=[r for r in packet[0]if operation['start_s']<=r['time_s']<operation['end_s']]
        if not left:return []
        device=np.asarray([int(r['device_ns'])for r in left],np.int64)
        if np.any(np.diff(device)<=0):raise PreparationMissing('Left exposure timestamps are not strictly increasing')
        if hz=='native':selected=left
        else:
            # Work relative to an actual exposure to avoid large-nanosecond float rounding.
            offsets=device-device[0];step=1e9/hz
            requested=np.arange(0,float(offsets[-1])+1,step)
            selected=[left[int(i)]for i in np.searchsorted(offsets,requested)if i<len(left)]
    pairs=[];seen=set()
    for p in selected:
        if not operation['start_s']<=p['time_s']<operation['end_s']or p['device_ns']in seen:continue
        if hz!=8 and pairs:
            previous=float(pairs[-1][0]['time_s']);stamp=float(p['time_s'])
            if stamp<previous:raise PreparationMissing('Left host receipt times decrease; clock mapping requires review')
            if stamp==previous:
                # Distinct exposures can share a coarse host receipt timestamp.
                # Keep the first actual exposure and explicitly record the rest;
                # do not fabricate ordering or interpolate sensor timestamps.
                pairs[-1][0].setdefault('omitted_equal_host_exposures',[]).append(
                    dict(device_ns=int(p['device_ns']),time_s=stamp))
                seen.add(p['device_ns'])
                continue
        q=packet[1][int(np.argmin(abs(right_devices-int(p['device_ns']))))]
        pairs.append((dict(p),q));seen.add(p['device_ns'])
        if max_frames is not None and len(pairs)>=max_frames:break
    return pairs


def describe_sampling(pairs,operation,sampling_hz=8,max_frames=None,*,legacy=False):
    """Describe actual selected records separately from the requested cadence."""
    contract=sampling_contract(sampling_hz,max_frames)
    records=[dict(time_s=float(p['time_s']),left_device_ns=int(p['device_ns']),
        right_device_ns=int(q['device_ns']),right_time_s=float(q['time_s']))for p,q in pairs]
    omitted=[dict(retained_device_ns=int(p['device_ns']),**item)
             for p,q in pairs for item in p.get('omitted_equal_host_exposures',[])]
    def clock_stats(values):
        values=np.asarray(values,float);dt=np.diff(values)
        return dict(count=len(values),first_s=float(values[0])if len(values)else None,
            last_s=float(values[-1])if len(values)else None,
            effective_hz=float((len(values)-1)/(values[-1]-values[0]))if len(values)>1 and values[-1]>values[0]else None,
            median_delta_s=float(np.median(dt))if len(dt)else None,
            min_delta_s=float(dt.min())if len(dt)else None,max_delta_s=float(dt.max())if len(dt)else None)
    identity=dict(contract=contract,operation=dict(start_s=operation['start_s'],end_s=operation['end_s']),frames=records)
    digest=hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    return dict(samplingContract=contract,samplingIdentitySha256=digest,legacyHistoricalPreparation=legacy,
        frame_count=len(records),left_host=clock_stats([r['time_s']for r in records]),
        left_device=clock_stats([r['left_device_ns']/1e9 for r in records]),
        stereo_within_5ms_frames=sum(abs(r['left_device_ns']-r['right_device_ns'])<=5_000_000 for r in records),
        operation=identity['operation'],interpolation=False,source_exposures=records,
        omitted_equal_host_exposures=omitted)
def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
def project_path(path):return _data_root.rel(Path(path), PROJECT).as_posix()
def viewer_url(path):return _data_root.relpath(path,VIEWER).replace('\\','/')

def require_initial_target_seed(seeds, target):
    """A missing eye stays unknown; a source-bound seed in either eye may start."""
    if target is None and not any(seeds):
        raise PreparationMissing(
            '录制片段缺少可用的目标初始化掩码。请展开“交互目标与物体模型”，'
            '在目标清晰可见的原始画面点击目标并保存，然后重新计算。')


def verified_target_anchor_sources(target,pairs):
    """Bind selected pixels to the original image bytes of one real exposure."""
    if target is None:return {}
    matching=[pair for pair in pairs if int(pair[0]['device_ns'])==int(target['source_device_ns'])
        and abs(float(pair[0]['time_s'])-float(target['anchor_time_s']))<=1e-6]
    if len(matching)!=1:raise PreparationMissing('The selected exact exposure is absent from this preparation')
    pair=matching[0];result={}
    from PIL import Image
    for eye_key,spec in target.get('eyes',{}).items():
        eye=int(eye_key)
        if eye not in (0,1):raise PreparationMissing('Target anchor eye must be 0 or 1')
        if not spec.get('source_image'):continue
        source=_data_root.resolve(spec['source_image']);source=(source if source.is_absolute()else _data_root.join(PROJECT, source)).resolve(strict=True)
        if not _data_root.within(source, PROJECT.resolve())or not source.is_file():
            raise PreparationMissing('Target anchor image is outside the recording project')
        device=int(spec.get('source_device_ns',target['source_device_ns']if eye==0 else pair[eye]['device_ns']))
        clock=float(spec.get('source_time_s',target['anchor_time_s']))
        if (isinstance(spec.get('source_device_ns'),bool)or device!=int(pair[eye]['device_ns'])
                or int(source.stem)!=device or not np.isfinite(clock)
                or abs(clock-float(pair[eye]['time_s']))>1e-6):
            raise PreparationMissing('Target anchor image exposure or source time differs')
        digest=hashlib.sha256(source.read_bytes()).hexdigest()
        if not spec.get('source_sha256')or spec['source_sha256']!=digest:
            raise PreparationMissing('Target anchor image hash differs from the selected pixels')
        # Read only the image header. Never resize or re-encode the selected
        # image before applying its saved pixel coordinates.
        with Image.open(source)as image:size=list(image.size)
        grid=spec.get('seed_coordinate_grid',target.get('seed_coordinate_grid'))
        if spec.get('source_image_size')!=size or grid!=[960,540]or size!=grid:
            raise PreparationMissing('Target anchor image dimensions must match the 960x540 preparation pixel grid')
        result[eye]=dict(path=str(source),sha256=digest,device_ns=device,time_s=clock,image_size=size,seed_coordinate_grid=grid)
    return result


def validate_target_anchor_rows(target,rows):
    """Reject a same-device preparation that changed the selected JPEG pixels."""
    if target is None:return {}
    pairs=[]
    for row in rows:
        clocks=row.get('camera_times_s',[row['time_s'],row['time_s']])
        pairs.append(tuple(dict(time_s=float(clocks[e]),device_ns=int(Path(row['source_paths'][e]).stem),path=row['source_paths'][e])for e in (0,1)))
    anchors=verified_target_anchor_sources(target,pairs)
    pair=next(pair for pair in pairs if int(pair[0]['device_ns'])==int(target['source_device_ns']))
    for eye,anchor in anchors.items():
        path=_data_root.resolve(pair[eye]['path']);path=(path if path.is_absolute()else _data_root.join(PROJECT, path)).resolve(strict=True)
        if not _data_root.within(path, PROJECT.resolve())or hashlib.sha256(path.read_bytes()).hexdigest()!=anchor['sha256']:
            raise PreparationMissing('Prepared target anchor bytes differ from the selected source image')
    return anchors


def reuse_target_anchor_sources(anchors,wanted,decoded,remaining):
    """The raw decoder still consumes the stream but skips encoding this frame."""
    for eye,anchor in anchors.items():
        stamp=anchor['device_ns']
        if stamp not in wanted[eye]:raise PreparationMissing('Selected target exposure is outside the requested frame set')
        decoded[eye][stamp]=dict(wanted[eye][stamp],path=project_path(anchor['path']),
            target_anchor_source_sha256=anchor['sha256'],original_selected_image_bytes_reused=True)
        remaining[eye].discard(stamp)


def decode(clip,dest,progress,check,max_frames=None,target=None,sampling_hz=8):
    import av
    from visuotactile.protocol import VisioDecoder,first,protobuf
    operation=next((r for r in read(RAW/'operation-manifest.json')['segments']if r['key']==clip),None)
    if operation is None:raise PreparationMissing('Raw capture operation interval is absent')
    packet=[[],[]]
    with (RAW/'camera-packets.jsonl').open(encoding='utf-8')as stream:
        for line in stream:
            r=json.loads(line)
            if operation['start_s']-2.5<=r['time_s']<=operation['end_s']+.5:packet[r['camera']].append(r)
    if not all(packet):raise PreparationMissing('Raw compressed video packets missing for one camera')
    masks=[read(RAW/f'segmentation/eye-{e}.json')for e in (0,1)]
    seeds=[[r for r in m if operation['start_s']-2<=r['time_s']<=operation['end_s'] and r.get('visible_candidate') and r.get('mask') and (_data_root.join(PROJECT, r['mask'])).is_file()]for m in masks]
    require_initial_target_seed(seeds,target)
    if target is not None:
        # The user's one target seed replaces the old automatic identity
        # proposals. Do not repeatedly segment another white object here.
        seeds=[[],[]]
    devices=np.array([r['device_ns']for r in packet[1]],np.int64)
    wanted=[{},{}];pairs=select_pairs(packet,operation,sampling_hz,max_frames)
    if not pairs:raise PreparationMissing('No camera frame lies in the declared operation interval')
    if target is not None:
        matches=[p for p in packet[0]if int(p['device_ns'])==int(target['source_device_ns'])]
        if len(matches)!=1 or abs(matches[0]['time_s']-float(target['anchor_time_s']))>1e-6:
            raise PreparationMissing('The selected exact exposure is absent from this recording')
        anchor=matches[0]
        if not operation['start_s']<=anchor['time_s']<operation['end_s']:
            raise PreparationMissing('The selected exact exposure is outside this operation')
        if not any(int(p['device_ns'])==int(anchor['device_ns'])for p,q in pairs):
            pairs.append((anchor,packet[1][int(np.argmin(abs(devices-int(anchor['device_ns']))))]))
            pairs.sort(key=lambda x:x[0]['time_s'])
    target_anchors=verified_target_anchor_sources(target,pairs)
    end_time=max(pairs[-1][0]['time_s'],pairs[-1][1]['time_s'])
    seeds=[[r for r in s if r['time_s']<=end_time]for s in seeds]
    for pair in pairs:
        for eye,r in enumerate(pair):wanted[eye][r['device_ns']]=r
    for eye,ss in enumerate(seeds):
        for r in ss:wanted[eye][r['device_ns']]=r
    available=[r for pp in packet for r in pp if r['time_s']<=end_time+.15]
    begin=min(r['raw_begin']for r in available);end=max(r['raw_end']for r in available)
    channels={int(k):dict(v,schema_data=base64.b64decode(v['schema_data']))for k,v in read(SESSION/'channels.json').items()}
    parser=VisioDecoder();parser.channels=channels
    codecs=[av.CodecContext.create('hevc','r')for _ in (0,1)]
    for c in codecs:c.thread_count=1
    ready=[False,False];remaining=[set(w)for w in wanted];decoded=[{},{}]
    reuse_target_anchor_sources(target_anchors,wanted,decoded,remaining)
    for eye in (0,1):(dest/f'cam{eye}').mkdir(parents=True,exist_ok=True)
    def consume(eye,frames):
        for frame in frames:
            if frame.pts not in remaining[eye]:continue
            image=frame.reformat(width=960,height=540,format='bgr24').to_ndarray()
            path=dest/f'cam{eye}/{frame.pts}.jpg';cv2.imwrite(str(path),image,[cv2.IMWRITE_JPEG_QUALITY,92])
            decoded[eye][frame.pts]=dict(wanted[eye][frame.pts],path=project_path(path))
            remaining[eye].remove(frame.pts)
    with (SESSION/'camera.bin').open('rb')as raw,(SESSION/'camera-reads.csv').open(encoding='utf-8-sig',newline='')as log:
        for record in csv.DictReader(log):
            offset=int(record['offset'])
            if offset<begin:continue
            if offset>end:break
            check();raw.seek(offset)
            for msg in parser.feed(raw.read(int(record['length'])),int(record['host_ns']),int(record['host_mono_ns'])):
                channel=channels.get(msg.stream_id,{})
                if channel.get('schema')!='foxglove.CompressedVideo':continue
                eye=0 if channel['topic'].endswith('/0')else 1;payload=first(protobuf(msg.payload),3,b'')
                if not ready[eye]:
                    start=next((m.start()for m in re.finditer(b'\x00\x00\x00?\x01',payload)if m.end()<len(payload)and(payload[m.end()]>>1)&63==32),None)
                    if start is None:continue
                    payload=payload[start:];ready[eye]=True
                p=av.Packet(payload);p.pts=msg.device_ns;p.dts=msg.device_ns;consume(eye,codecs[eye].decode(p))
            if not any(remaining):break
    for eye in (0,1):
        if ready[eye]:consume(eye,codecs[eye].decode(None))
    missing=[(i,int(k))for i in (0,1)for k in remaining[i]]
    sampling=describe_sampling(pairs,operation,sampling_hz,max_frames)
    write(dest/'sampling.json',sampling)
    write(dest/'decode.json',dict(operation=operation,requested_pairs=len(pairs),decoded_counts=[len(x)for x in decoded],missing_device_ids=missing,
        pair_rule='nearest hardware device timestamp, <=5ms required before stereo use',sampling_hz=sampling['samplingContract']['requested_hz'],
        samplingContract=sampling['samplingContract'],samplingIdentitySha256=sampling['samplingIdentitySha256'],
        targetAnchorSources=target_anchors,physical_exposure_sync_qualified=False))
    if any(p['device_ns']not in decoded[0]or q['device_ns']not in decoded[1]for p,q in pairs):
        raise PreparationMissing('Some exact requested HEVC frames did not decode; decoded frames are preserved, no interpolation')
    progress('prepare_native_stereo',3,len(pairs),len(pairs))
    return [(decoded[0][p['device_ns']],decoded[1][q['device_ns']])for p,q in pairs],seeds,decoded,operation

def transport_mask(old_image,image,old_mask):
    """Forward image-only KLT warp and local GrabCut; missing evidence rejects."""
    gray0=cv2.cvtColor(old_image,cv2.COLOR_BGR2GRAY);gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    roi=cv2.dilate(old_mask,np.ones((15,15),np.uint8))
    points=cv2.goodFeaturesToTrack(gray0,100,.005,3,mask=roi)
    if points is None or len(points)<4:return np.zeros(gray.shape,np.uint8),'insufficient_target_region_texture'
    new,st,_=cv2.calcOpticalFlowPyrLK(gray0,gray,points,None,winSize=(25,25),maxLevel=3)
    if new is None:return np.zeros(gray.shape,np.uint8),'forward_flow_failed'
    back,rev,_=cv2.calcOpticalFlowPyrLK(gray,gray0,new,None,winSize=(25,25),maxLevel=3)
    if back is None:return np.zeros(gray.shape,np.uint8),'reverse_flow_failed'
    good=(st.ravel()>0)&(rev.ravel()>0)&(np.linalg.norm(back-points,axis=2).ravel()<1.2)
    if good.sum()<4:return np.zeros(gray.shape,np.uint8),'insufficient_consistent_flow'
    affine,inliers=cv2.estimateAffinePartial2D(points[good],new[good],method=cv2.RANSAC,ransacReprojThreshold=2)
    if affine is None or not .6<np.linalg.det(affine[:,:2])<1.7:return np.zeros(gray.shape,np.uint8),'affine_flow_rejected'
    warped=cv2.warpAffine(old_mask,affine,(960,540),flags=cv2.INTER_NEAREST)
    ys,xs=np.where(warped>0)
    if len(xs)<40:return np.zeros(gray.shape,np.uint8),'transported_mask_too_small'
    x0=max(0,int(xs.min())-22);x1=min(960,int(xs.max())+23);y0=max(0,int(ys.min())-22);y1=min(540,int(ys.max())+23)
    local=warped[y0:y1,x0:x1];im=image[y0:y1,x0:x1];labels=np.zeros(local.shape,np.uint8)
    labels[cv2.dilate(local,np.ones((13,13),np.uint8))>0]=cv2.GC_PR_BGD
    labels[local>0]=cv2.GC_PR_FGD
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV);sure=(cv2.erode(local,np.ones((5,5),np.uint8))>0)&(hsv[:,:,1]<125)&(hsv[:,:,2]>110)
    if sure.sum()<8:return np.zeros(gray.shape,np.uint8),'no_current_white_target_interior'
    labels[sure]=cv2.GC_FGD
    try:cv2.grabCut(im,labels,None,np.zeros((1,65)),np.zeros((1,65)),2,cv2.GC_INIT_WITH_MASK)
    except cv2.error:return np.zeros(gray.shape,np.uint8),'local_segmentation_failed'
    mask=np.zeros(gray.shape,np.uint8);mask[y0:y1,x0:x1]=np.isin(labels,[cv2.GC_FGD,cv2.GC_PR_FGD]).astype(np.uint8)*255
    return mask,'forward_KLT_local_GrabCut_candidate'

def prepare(clip,dest,progress,check,max_frames=None,target=None,sampling_hz=8):
    requested_sampling=sampling_contract(sampling_hz,max_frames)
    target_identity=target_seed_identity(target)
    started=time.perf_counter();dest=Path(dest)
    if (dest/'preparation.json').exists():
        saved=read(dest/'preparation.json')
        if (saved.get('status')=='complete'and saved.get('samplingContract')==requested_sampling
                and saved.get('targetSeedIdentitySha256','default')==target_identity):
            path=_data_root.resolve(saved.get('samplingPath',''))
            if path.is_file():
                receipt=read(path)
                if (receipt.get('samplingContract')==requested_sampling and
                        receipt.get('samplingIdentitySha256')==saved.get('samplingIdentitySha256')):
                    try:validate_target_anchor_rows(target,read(saved['geometry'])['frames'])
                    except (PreparationMissing,OSError,ValueError,TypeError,KeyError):pass
                    else:return saved
        raise FileExistsError('Preserve existing preparation; sampling contract differs or preparation is incomplete, use a new revision')
    from human_retarget_geometry import matches,solve_camera
    from cupchain_human_grounded_geometry import cameras
    from cup_measured_markers import fit_pair
    from ego_capture import hand_openxr_tracking as tr
    from retarget_review_camera import ReviewCamera
    from depth_vla.retargeting_bridge import SDK21
    import importlib.util
    dest.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(1)
    pairs,seeds,decoded,operation=decode(clip,dest,progress,check,max_frames,target=target,sampling_hz=sampling_hz)
    sampling=read(dest/'sampling.json')
    target_anchors=verified_target_anchor_sources(target,pairs)
    cams,stereo,_,_=cameras();cal=read(SESSION/'calibration.json')
    viewcams=[ReviewCamera(cal['reported'][f'/ego/camera/{e}/intrinsics'])for e in (0,1)]
    map_path=SOURCE/'reference-stereo.npz'
    if not map_path.exists():raise PreparationMissing('Metric static-scene reference map absent; a frame-local camera cannot establish shared hand/object world motion')
    m=np.load(map_path,allow_pickle=False);good=m['valid'].copy();px=m['p0'];good&=~((px[:,0]>140)&(px[:,0]<430)&(px[:,1]>170));good&=~((px[:,0]>580)&(px[:,0]<750)&(px[:,1]>400))
    world=m['xyz'][good];desc=m['descriptors'][good];sift=cv2.SIFT_create(nfeatures=3500,contrastThreshold=.015)
    detector=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),cv2.aruco.DetectorParameters())
    mountpath=_data_root.data_workspace()/'outputs/whitecup-camera-registration-20261022/envelope-fit.json';mount=read(mountpath)
    rw=np.asarray(mount['rotation_marker_from_wrist']);tw=np.asarray(mount['translation_marker_from_wrist_m'])
    native=np.load(RAW/'native-sensors.npz',allow_pickle=False);ingest=read(RAW/'ingest.json');mapping=[ingest['sdk_joint_names'].index(x)for x in SDK21]
    support=read(SOURCE/'qualified-support.json');initial=read(SOURCE/'reference-cup-crosscheck.json')['cup'];defaultcenter=np.array(initial['center_cam0_m']);normal=unit(support['normal_reference'])
    spec=importlib.util.spec_from_file_location('prep_projection',VIEWER/'build_frame_bundles.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
    template=read_bundle(VIEWER/'frames-normal-2.js');methods=template['methods']
    for key,v in methods.items():v.update(available=key in ('human_sdk','object_historical'),status='prepared_candidate'if key in ('human_sdk','object_historical')else 'not_computed')
    methods['human_sdk'].update(source='Raw SDK25 shape × direct ID1 pose × inherited fitted unqualified mounting bridge',qualifiedForPreciseRetargeting=False)
    methods['object_historical'].update(label='Prepared geometric initialization candidate',source='Current stereo mask centroid and fixed-shape axis initialization, not fitted object truth')
    geom=[];hand=[];markers=[];frames=[];previous=[None,None];seed_used=[None,None]
    for i,pair in enumerate(pairs):
        check();images=[cv2.imread(str(_data_root.join(PROJECT, r['path'])))for r in pair];masks=[];maskmeta=[];tags=[]
        for eye,(r,image)in enumerate(zip(pair,images)):
            candidates=[s for s in seeds[eye]if s['time_s']<=r['time_s'] and s['device_ns']in decoded[eye]]
            seed=max(candidates,key=lambda x:x['time_s'])if candidates else None
            if seed is None:
                mask=np.zeros((540,960),np.uint8);status='no_past_target_identity_seed'
            else:
                if seed_used[eye]!=seed['device_ns']:
                    seedimage=cv2.imread(str(_data_root.join(PROJECT, decoded[eye])[seed['device_ns']]['path']))
                    seedmask=cv2.resize(cv2.imread(str(_data_root.join(PROJECT, seed['mask'])),0),(960,540),interpolation=cv2.INTER_NEAREST)
                    previous[eye]=(seedimage,seedmask);seed_used[eye]=seed['device_ns']
                if r['device_ns']==seed['device_ns']:mask=previous[eye][1].copy();status='existing_exact_frame_target_mask'
                elif previous[eye]is not None:mask,status=transport_mask(previous[eye][0],image,previous[eye][1])
                else:mask=np.zeros((540,960),np.uint8);status='target_tracking_unavailable'
                if np.count_nonzero(mask)>40:previous[eye]=(image,mask)
            maskpath=dest/f'masks{eye}/{i:04d}.png';maskpath.parent.mkdir(exist_ok=True);cv2.imwrite(str(maskpath),mask)
            masks.append(maskpath);maskmeta.append(dict(status=status,seed_time_s=None if seed is None else seed['time_s'],seed_device_ns=None if seed is None else seed['device_ns'],seed_mask=None if seed is None else seed['mask'],pixels=int(np.count_nonzero(mask))))
            corners,ids,_=detector.detectMarkers(image);found=[]if ids is None else [c.reshape(4,2).astype(float)for c,identity in zip(corners,ids.ravel())if identity==1]
            tags.append(found[0]if len(found)==1 else None)
        keys,d=sift.detectAndCompute(images[0],None);matched=matches(desc,d)
        camera=solve_camera(np.array([world[x.queryIdx]for x in matched]),np.array([keys[x.trainIdx].pt for x in matched]),stereo)if len(matched)>=20 else {'valid':False,'reason':'insufficient_static_matches'}
        if camera.get('valid') and camera['median_inlier_residual_px']>3:camera['valid']=False;camera['reason']='static_map_reprojection_gate'
        R=np.array(camera.get('R_cam_from_reference',np.eye(3)));t=np.array(camera.get('t_cam_from_reference_m',[0,0,0]))
        camera.setdefault('R_cam_from_reference',R.tolist());camera.setdefault('t_cam_from_reference_m',t.tolist())
        gap=abs(pair[0]['device_ns']-pair[1]['device_ns'])/1e6;tag=None
        if tags[0]is not None and tags[1]is not None and gap<=5:
            fit=fit_pair(tags[0],tags[1],.058,stereo)
            if fit and fit['rms_pixel_coordinate_residual']<1.5 and fit['max_corner_error_px']<4:
                tag=dict(rotation=Rotation.from_rotvec(fit['rotation_vector_cam0']).as_matrix().tolist(),position_cam_m=fit['translation_cam0_m'],corner_rms_px=fit['rms_pixel_coordinate_residual']*np.sqrt(2),corners_px=tags[0].tolist(),source='independent_current_stereo_ID1')
        if tag is None and tags[0]is not None:
            pts=np.array([[-1,1,0],[1,1,0],[1,-1,0],[-1,-1,0]],float)*.058/2
            rays=tr.undistort_to_normalized(tags[0],cams[0]);ok,rv,tv=cv2.solvePnP(pts,rays,np.eye(3),None,flags=cv2.SOLVEPNP_ITERATIVE)
            if ok and tv[2,0]>.1:
                rr=cv2.Rodrigues(rv)[0];error=np.sqrt(np.mean(np.sum((tr.project_points(pts@rr.T+tv.ravel(),cams[0])-tags[0])**2,axis=1)))
                if error<2:tag=dict(rotation=rr.tolist(),position_cam_m=tv.ravel().tolist(),corner_rms_px=float(error),corners_px=tags[0].tolist(),source='current_MONO_ID1_ambiguity_unresolved')
        for eye,r in enumerate(pair):markers.append(dict(parent=clip,camera=eye,device_ns=r['device_ns'],palm_marker=tag if eye==0 else None))
        stamp=pair[0]['time_s'];pi=int(np.searchsorted(native['pose_available_s'],stamp,side='right')-1)
        if pi<0:raise PreparationMissing('No past SDK sample exists at the selected camera time')
        local=native['pose_xyz_m'][pi].astype(float);valid_hand=bool(tag is not None and camera['valid'])
        hr=dict(time_s=stamp,device_ns=pair[0]['device_ns'],pose_index=pi,pose_available_s=float(native['pose_available_s'][pi]),
            original_SDK_articulation_unchanged=True,global_pose_available=valid_hand,quality='inherited_fitted_unqualified_bridge'if valid_hand else 'global_hand_unobserved',
            anatomical_metric_calibration_qualified=False,physical_exposure_sync_qualified=False,xyz_cam0_m=None,
            rotation_cam_from_wrist=None,translation_cam_from_wrist_m=None)
        if valid_hand:
            mr=np.array(tag['rotation']);mt=np.array(tag['position_cam_m']);r=mr@rw;tt=mt+mr@tw
            hr.update(rotation_cam_from_wrist=r.tolist(),translation_cam_from_wrist_m=tt.tolist(),xyz_cam0_m=(local@r.T+tt).tolist())
        center=defaultcenter.copy();axis=normal.copy();seedvalid=False
        if gap<=5 and all(np.count_nonzero(cv2.imread(str(p),0))>40 for p in masks):
            uv=[]
            for p in masks:
                mo=cv2.moments(cv2.imread(str(p),0)>0 if False else cv2.imread(str(p),0));uv.append(np.array([[mo['m10']/mo['m00'],mo['m01']/mo['m00']]]))
            tri=tr.triangulate_landmarks(uv[0],uv[1],stereo,['silhouette_centroid_seed'])
            c=np.asarray(tri.points_cam0_m)[0]
            if bool(tri.valid[0]) and .12<c[2]<1.5 and camera['valid']:center=(c-t)@R;seedvalid=True
        gr=dict(time_s=stamp,camera_times_s=[r['time_s']for r in pair],camera=camera,source_paths=[r['path']for r in pair],source_masks=[project_path(p)for p in masks],
            center_reference_m=center.tolist(),axis_reference=axis.tolist(),quality='initialization_only_not_object_measurement',initial_seed_from_same_frame_stereo_centroid=seedvalid,
            object_identity_status='inherited_lowrate_mask_identity_candidate',mask_preparation=maskmeta)
        geom.append(gr);hand.append(hr)
        cameras=[]
        for eye,(r,image)in enumerate(zip(pair,images)):
            vp=dest/f'virtual{eye}/{i:04d}.jpg';vp.parent.mkdir(exist_ok=True);cv2.imwrite(str(vp),viewcams[eye].image(image),[cv2.IMWRITE_JPEG_QUALITY,87])
            cameras.append(dict(eye=eye,rawUrl=viewer_url(_data_root.join(PROJECT, r['path'])),virtualUrl=viewer_url(vp),hostTime_s=r['time_s'],deviceNs=str(r['device_ns']),deviceGap_ms=gap,rawSize=[960,540],virtualSize=[960,540],hardwarePairedWithin5ms=gap<=5))
        context=dict(supportLines2d=[],supportStatus='existing_coarse_estimated_plane',tag1Lines2d=[])
        if camera['valid']:
            n=normal;u=unit(np.cross(n,[0,0,1.]));v=np.cross(n,u);origin=np.asarray(initial['center_cam0_m'])-.045*np.asarray(initial['axis_cam0'])
            lines=[np.array([origin+s*u-.24*v,origin+s*u+.24*v])for s in np.arange(-.24,.241,.06)]+[np.array([origin+s*v-.24*u,origin+s*v+.24*u])for s in np.arange(-.24,.241,.06)]
            context['supportLines2d']=[h.project_reference(line,R,t)for line in lines]
        overlays={key:dict(available=False,valid=False,status='not_computed')for key in methods}
        overlays['human_sdk']=dict(available=True,valid=valid_hand,status=hr['quality'],handPoints2d=h.project(np.asarray(hr['xyz_cam0_m'])[mapping])if valid_hand else [],handEdges=h.EDGES,
            localSDK25_m=local.tolist(),qualifiedForPreciseRetargeting=False)
        overlays['object_historical']=h.object_overlay(center,axis,R,t,'initialization_seed_only')if camera['valid']and seedvalid else dict(available=True,valid=False,status='no_current_geometric_initialization',cupLines2d=[])
        frames.append(dict(index=i,sourceFrameIndex=i,time_s=stamp,cameras=cameras,cameraPose=dict(R=R.tolist(),t=t.tolist(),valid=camera['valid'],status='current_static_map_PnP'),context=context,overlays=overlays,
            sdkLocalPoints=local.tolist(),sdkSourceIndex=pi,sdkSourceAvailableTime_s=float(native['pose_available_s'][pi]),
            sdkSourceAge_s=float(stamp-native['pose_available_s'][pi]),sdkJointValid=native['pose_valid'][pi].tolist(),sdkCoordinateFrame='wrist_local'))
        progress('prepare_registration_and_masks',3+4*(i+1)/len(pairs),i+1,len(pairs))
    geometry=dict(parent=clip,frames=geom,support=support,source_is_estimated_not_ground_truth=True)
    bundle=dict(schema=template['schema'],clip=clip,frameCount=len(frames),qualification='unqualified_candidate',urlsRelativeTo='viewer',virtualCamera=template['virtualCamera'],
        methodOrder=template['methodOrder'],methods=methods,frames=frames,savedVideoCrops=[],handLandmarkNames=list(SDK21),handEdges=h.EDGES,
        limits=['New raw-derived inputs; inherited target segmentation and SDK mounting are unqualified candidates.','Current hardware-paired stereo images; physical sensor/exposure synchronization is not independently verified.'],sourceUrls={},
        samplingContract=requested_sampling,samplingIdentitySha256=sampling['samplingIdentitySha256'])
    write(dest/'geometry.json',geometry);write(dest/'hand.json',dict(clips={clip:hand}));write(dest/'markers.json',dict(rows=markers));write(dest/'bundle.json',bundle)
    result=dict(status='complete',clip=clip,geometry=str(dest/'geometry.json'),hand=str(dest/'hand.json'),markers=str(dest/'markers.json'),bundle=str(dest/'bundle.json'),
        frames=len(frames),valid_camera_frames=sum(r['camera']['valid']for r in geom),direct_tag_frames=sum(r['palm_marker']is not None for r in markers),
        global_hand_candidate_frames=sum(r['global_pose_available']for r in hand),positive_mask_frames=[sum(r['mask_preparation'][e]['pixels']>40 for r in geom)for e in (0,1)],
        inherited_mount_qualified=False,SDK_articulation_unchanged=True,wall_seconds=time.perf_counter()-started,
        samplingContract=requested_sampling,samplingIdentitySha256=sampling['samplingIdentitySha256'],samplingPath=str(dest/'sampling.json'),
        targetSeedIdentitySha256=target_identity,
        targetAnchorSources=target_anchors,
        sources=[str(dest/'sampling.json'),str(RAW/'camera-packets.jsonl'),str(SESSION/'camera-reads.csv'),str(SESSION/'camera.bin'),str(map_path),str(mountpath),str(RAW/'segmentation/eye-0.json'),str(RAW/'segmentation/eye-1.json')])
    write(dest/'preparation.json',result);return result

def read_bundle(path):
    s=Path(path).read_text(encoding='utf-8');return json.JSONDecoder().raw_decode(s[s.index(']=')+2:].lstrip())[0]

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--clip',required=True);ap.add_argument('--output',required=True);ap.add_argument('--max-frames',type=int,default=3);a=ap.parse_args();begin=time.perf_counter()
    def check():
        if time.perf_counter()-begin>120:raise TimeoutError('120sec raw-preparation profile cap')
    def progress(stage,pct,i=0,n=0):print(stage,i,n,flush=True)
    print(json.dumps(prepare(a.clip,Path(a.output),progress,check,a.max_frames)),flush=True)
