"""Rebind existing raw stereo-cloud files to current sources, without object poses."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import cv2
import numpy as np

V=Path(__file__).resolve().parents[1];ROOT=V.parents[2]
sys.path[:0]=[str(V/'compute'),str(ROOT/'code'),str(ROOT/'scripts')]
from generic_cup_estimator import CupModel
from v7_source_inputs import SourceInputs,NoOldObjectRead,digest
from v7_stereo_pointcloud import StereoCloud

VERSION='source-stereo-cloud-rebind-v1'


def source_key(src,row,eyes):
    source_hashes={}
    for eye in eyes:
        for key in ('source_image','mask_path'):
            if eye.get(key):
                p=str(Path(eye[key]).resolve())
                if p not in src.proof:raise ValueError('Cloud source not verified')
                source_hashes[p]=src.proof[p]
    calibration_sha=next(value for key,value in src.proof.items() if Path(key).name=='calibration.json')
    payload=dict(time_s=row['time_s'],camera=row['camera'],source_hashes=source_hashes,
        eyes=[{k:e.get(k) for k in ('eye','device_ns','valid','identity_reason')} for e in eyes],
        fixed_shape=src.shape,calibration_sha256=calibration_sha,
        stereo_code_sha256=digest(V/'compute/v7_stereo_pointcloud.py'),
        camera_code_sha256=digest(ROOT/'code/ego_capture/hand_openxr_tracking.py'),
        model_code_sha256=digest(V/'compute/generic_cup_estimator.py'),
        opencv=cv2.__version__,numpy=np.__version__)
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def make_cache(clip,cloud_folder,output,probes=3):
    cloud_folder=Path(cloud_folder).resolve(strict=True);output=Path(output)
    if output.exists():raise FileExistsError(output)
    start=time.perf_counter();cv2.setNumThreads(1);guard=NoOldObjectRead(output.parent)
    with guard:
        src=SourceInputs(clip);_,eyes=src.exposure(0);image=cv2.imread(eyes[0]['source_image'])
        model=CupModel(src.shape,src.calibration,image.shape[1]);engine=StereoCloud(model,image.shape[1::-1])
        count=len(src.times);probe_indices=set(np.linspace(0,count-1,min(probes,count)).astype(int).tolist())
        records=[];checks=[]
        for i in range(count):
            row,eyes=src.exposure(i);path=cloud_folder/f'{i:05d}.npz'
            if not path.is_file():raise ValueError('Missing source stereo cloud '+str(i))
            with np.load(path,allow_pickle=False) as z:
                if set(z.files)!={'points','report_json'}:raise ValueError('Cloud cache contains non-raw fields')
                points=z['points'];report=json.loads(str(z['report_json'].item()))
            if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():raise ValueError('Malformed source stereo cloud')
            delta=abs(int(eyes[0]['device_ns'])-int(eyes[1]['device_ns']))/1e6
            if report.get('device_delta_ms') is not None and abs(report['device_delta_ms']-delta)>1e-9:
                raise ValueError('Stereo cache device pair mismatch')
            if len(points) and (report.get('coordinate_system')!='recording_reference' or not report.get('inferred_correspondence')):
                raise ValueError('Stereo cloud coordinate provenance missing')
            if i in probe_indices:
                tentative=[dict(e,valid=True) if not e.get('valid') and
                    e.get('identity_reason')=='current_mask_appearance_changed_from_initialized_target' else dict(e) for e in eyes]
                fresh,fresh_report=engine.reconstruct(tentative,row['camera']);fresh=np.empty((0,3)) if fresh is None else fresh
                if fresh.shape!=points.shape or not np.allclose(fresh,points,rtol=0,atol=1e-10):
                    raise ValueError('Cached cloud differs from fresh source-only reconstruction: '+str(i))
                checks.append(dict(index=i,source_recomputed=True,point_count=len(fresh),exact_atol_m=1e-10,
                                   old_object_pose_used=False))
            records.append(dict(index=i,path=str(path.resolve()),sha256=digest(path),
                                source_input_key=source_key(src,row,eyes),point_count=len(points)))
        source_audit=src.final_check()
        result=dict(schema='v7-source-only-stereo-cloud-cache-v1',version=VERSION,clip=clip,
            samplingIdentitySha256=src.sampling_identity,sourceIndexSha256=digest(src.index_path),
            reconstructionCodeSha256=digest(V/'compute/v7_stereo_pointcloud.py'),
            old_object_pose_inputs=False,old_object_labels_loaded=False,
            probes=checks,clouds=records,source_audit=dict(source_count=source_audit['source_count'],runtime_read_guard=guard.report()),
            wall_seconds=time.perf_counter()-start,caveat='Same-frame LR stereo from target masks; not independent truth.')
        output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--clip',required=True)
    p.add_argument('--cloud-folder',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--probes',type=int,default=3);a=p.parse_args()
    result=make_cache(a.clip,a.cloud_folder,a.output,a.probes)
    print(json.dumps(dict(output=str(a.output),clouds=len(result['clouds']),probes=result['probes'],wall_seconds=result['wall_seconds'])))
