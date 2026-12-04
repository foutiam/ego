"""Construct a checked, job-local adoption input from a published v5 result."""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
from pathlib import Path
import hashlib
import json
import math
import shutil
import numpy as np
from source_input_components import active_input


def read(path):
    return json.loads(active_input(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h=hashlib.sha256()
    with active_input(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def checked(path,root):
    p=active_input(path)
    if not _data_root.within(p, root) or not p.is_file():raise ValueError('Recorded source is outside the project')
    return p


def verify_track(frames,track,method):
    if len(track)!=len(frames):raise ValueError('Saved object track and source frames have different lengths')
    for index,(frame,row) in enumerate(zip(frames,track)):
        if int(row.get('frame_index',index))!=index or abs(float(row['time_s'])-float(frame['time_s']))>1e-6:
            raise ValueError('Saved object track time/index differs from the published bundle')
        overlay=frame.get('overlays',{}).get(method,{})
        center=row.get('center_reference_m');axis=row.get('axis_reference')
        eligible=row.get('pose_valid_for_retargeting')
        if eligible is not None and not isinstance(eligible,bool):
            raise ValueError('Saved retarget-eligibility flag must be boolean')
        if center is None or axis is None:
            if overlay.get('valid'):raise ValueError('Saved object track is missing a published pose')
            if eligible is True:raise ValueError('Saved retarget-eligibility flag has no object pose')
            continue
        if not overlay.get('valid'):raise ValueError('Saved object track has an unpublished pose')
        if len(center)!=3 or len(axis)!=3 or not all(math.isfinite(float(x))for x in center+axis):raise ValueError('Non-finite saved object pose')
        norm=math.sqrt(sum(float(a)**2 for a in axis))
        if norm<1e-12:raise ValueError('Invalid object axis')
        expected_axis=[float(x)/norm for x in axis]
        actual_center=overlay.get('center_reference_m',[]);actual_axis=overlay.get('axis_reference',[])
        if len(actual_center)!=3 or len(actual_axis)!=3 or any(abs(float(a)-float(b))>1e-9 for a,b in zip(center,actual_center)) or any(abs(a-float(b))>1e-9 for a,b in zip(expected_axis,actual_axis)):
            raise ValueError('Saved object pose differs from its published v5 bundle')
        # The v5 visual overlay does not encode the solver eligibility flag.
        # Refuse to infer it if it cannot be justified from available inputs.
        expected_valid=bool(overlay['valid'] and frame.get('cameraPose',{}).get('valid',False))
        # A displayed candidate can be deliberately excluded from robot
        # retargeting by a stricter upstream gate. Never turn that false into
        # true, but do reject a true flag without a valid overlay/camera.
        if eligible is True and not expected_valid:
            raise ValueError('Saved retarget-eligibility flag is not verifiable from published inputs')


def prepare(app,job):
    """Copy the already-published track into this job; raise on mismatches.

    Called only after a current default-target v5 passed service cache checks.
    The original pointer and old versions are never written.
    """
    root=Path(__file__).resolve().parents[4]
    clip=job['clip'];manifest_path=app.output_root/clip/'manifest.json'
    manifest=read(manifest_path)
    if manifest.get('clip')!=clip or manifest.get('targetRevision','default')!='default' or not app.bindings_current(manifest):
        raise ValueError('Saved v5 source bindings no longer match')
    bundle_path=app.bundle_path(clip,manifest.get('resultBundleUrl'))
    if bundle_path is None or not app.bundle_matches(bundle_path,clip,manifest.get('scriptSha256'),manifest.get('trackingMethodId')):
        raise ValueError('Saved v5 bundle identity or hash differs')
    old_version=checked(bundle_path.parent/'manifest.json',root)
    if read(old_version)!=manifest:raise ValueError('Current manifest differs from its immutable version')
    if job.get('reuseManifestSha256')!=sha(old_version):raise ValueError('Saved v5 changed after job selection')
    bindings=manifest.get('source_bindings')
    if not isinstance(bindings,list) or not bindings:raise ValueError('Saved v5 lacks verifiable source bindings')
    binding_paths={str(checked(b['path'],root)):b['sha256'] for b in bindings}
    prepared=manifest.get('rawPreparation',{})
    geometry=checked(prepared.get('geometry',''),root)
    if str(geometry)not in binding_paths:raise ValueError('Recorded geometry is not source-bound')
    metadata=[Path(p)for p in binding_paths if Path(p).name=='metadata.json' and 'capture-station' in Path(p).parts]
    calibration=[Path(p)for p in binding_paths if Path(p).name=='calibration.json' and 'capture-station' in Path(p).parts]
    if len(metadata)!=1 or len(calibration)!=1 or metadata[0].parent!=calibration[0].parent:
        raise ValueError('Cannot identify the single bound capture calibration and metadata')
    sensor=checked(bundle_path.parent/'sensor-evidence.npz',root)
    hand=checked(bundle_path.parent/'resolved-hand.json',root)
    if str(sensor)not in binding_paths or str(hand)not in binding_paths:
        raise ValueError('Saved tactile or SDK hand records are not source-bound')
    native=[Path(p)for p in binding_paths if Path(p).name=='native-sensors.npz' and Path(p).parent.name=='human']
    if len(native)!=1:raise ValueError('Cannot identify original SDK sensor data')
    text=bundle_path.read_text(encoding='utf-8-sig');start=text.index(']=')+2
    bundle=json.JSONDecoder().raw_decode(text[start:].lstrip())[0]
    frames=bundle.get('frames',[]);geo=read(geometry)['frames'];hands=read(hand)['clips'][clip]
    if bundle.get('frameCount')!=len(frames) or len(geo)!=len(frames) or len(hands)!=len(frames):
        raise ValueError('Saved source frame, geometry and SDK counts differ')
    with np.load(native[0],allow_pickle=False) as data, np.load(sensor,allow_pickle=False) as tactile:
        if not np.allclose(tactile['times'],[f['time_s']for f in frames],rtol=0,atol=1e-7):raise ValueError('Tactile source times differ')
        for frame,row,h in zip(frames,geo,hands):
            if abs(float(frame['time_s'])-float(row['time_s']))>1e-6 or abs(float(h['time_s'])-float(row['time_s']))>1e-6:
                raise ValueError('SDK, camera and bundle source times differ')
            expected_ns=str(Path(row['source_paths'][0]).stem)
            if str(frame['cameras'][0]['deviceNs'])!=expected_ns:raise ValueError('Camera exposure identity differs')
            idx=int(h['pose_index'])
            if int(frame.get('sdkSourceIndex',-1))!=idx or not np.array_equal(np.asarray(frame.get('sdkLocalPoints')),data['pose_xyz_m'][idx]):
                raise ValueError('Saved SDK articulation differs from the original recorded data')
    track_path=checked(bundle_path.parent/'tracking-results.json',root);track=read(track_path)
    if track.get('clip')!=clip:raise ValueError('Saved track belongs to a different clip')
    verify_track(frames,track['frames'],'object_v5_posterior')
    obs_path=checked(bundle_path.parent/'source-observations.json',root)
    forward=bundle_path.parent/'forward-comparator.json'
    if forward.is_file():verify_track(frames,read(forward)['frames'],'object_v5_forward')
    target=Path(job['_directory'])/'adopted-v5';target.mkdir(exist_ok=False)
    files=[track_path,obs_path,sensor]+([forward]if forward.is_file()else[])
    copied=[]
    for source in files:
        dest=target/source.name;shutil.copyfile(source,dest)
        if sha(dest)!=sha(source):raise ValueError('Copied v5 component hash differs')
        copied.append(dest)
    all_bindings=bindings+[dict(path=str(p),sha256=sha(p))for p in [Path(__file__).resolve(),old_version,bundle_path,*files,*copied]]
    resolved=dict(methodId=manifest.get('trackingMethodId'),clip=clip,geometry=str(geometry),metadata=str(metadata[0]),
                  calibration=str(calibration[0]),sensor_evidence=str(sensor),source_bindings=all_bindings,
                  sourceManifest=str(old_version),sourceManifestSha256=sha(old_version),sourceBundle=str(bundle_path),
                  sourceBundleSha256=sha(bundle_path),sourceFrameCount=len(frames),
                  note='Source track compared to published bundle; old standalone tracking JSON was not separately hashed in the old manifest.')
    (target/'resolved-inputs.json').write_text(json.dumps(resolved,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    return target
