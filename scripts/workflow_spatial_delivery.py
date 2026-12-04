"""01 working-space reader. Native cache pointers stay in their original frame and remain byte-identical."""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
from pathlib import Path
from functools import lru_cache
import json
import sys

import numpy as np

from workflow_delivery import ROOT, VIEWER, sha256_file, delivery_sha256
from workflow_segments import Segments
from workflow_spatial_reference import (FILE, RECORD, apply, fingerprint, load, pose, publish,
                                        reference, rigid, unpack)

if str(ROOT/'code') not in sys.path:
    sys.path.insert(0, str(ROOT/'code'))


def recording_reference(session, world):
    path = session/'derived'/RECORD
    ref = load(path) if path.is_file() else reference(session.name, world['worldId'], world['calibrationSha256'])
    core = {k:v for k,v in ref.items() if k not in ('selectionReason','referenceVersion')}
    if (fingerprint(core) != ref.get('referenceVersion') or ref['recordingId'] != session.name
            or ref['nativeWorldId'] != world['worldId'] or ref['calibrationSha256'] != world['calibrationSha256']):
        raise ValueError('01 recording reference no longer matches its recording, map or calibration')
    rigid(ref['T_W_R'])
    return ref


@lru_cache(maxsize=16)
def recorded_imu_calibration(path, digest):
    from visuotactile.ego_imu import decode
    from visuotactile.mcap_read import iter_messages
    for msg in iter_messages(path, topics={'/ego/imu/0/info'}):
        row = decode(msg['topic'],msg['schema'],msg['payload'],msg['device_ns'])
        if row and row['kind']=='calibration':
            return row
    return {}


def imu_source(session, calibration):
    from ego_capture.ego_imu_fusion import imu_transform
    channels = session/'channels.json'
    topics = sorted(v['topic'] for v in (load(channels).values() if channels.is_file() else ())
                    if str(v.get('topic','')).startswith('/ego/imu/0/'))
    transforms = calibration.get('reported_transforms', {})
    try:
        mount = imu_transform(transforms).tolist() if transforms else None
    except (KeyError, ValueError, TypeError):
        mount = None
    aided = session/'ego_world_orientation.jsonl'
    config = session/'ego-imu-calibration.json'
    record = load(config) if config.is_file() else {}
    result = dict(reportedTopics=topics, T_cam0_imu=mount, rawCapture='camera.mcap' if topics and (session/'camera.mcap').is_file() else None,
                  positionIntegration=False, absoluteGravityVerified=False,
                  timeOffsetToCam0S=(record.get('reported') or {}).get('time_offset_to_cam0_s'))
    if result['rawCapture']:
        mcap = session/result['rawCapture']
        result['rawCaptureSha256'] = sha256_file(mcap)
        if '/ego/imu/0/info' in topics:
            packet = recorded_imu_calibration(mcap, result['rawCaptureSha256'])
            if packet.get('time_offset_to_cam0_s') is not None:
                result['timeOffsetToCam0S'] = packet['time_offset_to_cam0_s']
    if aided.is_file() and config.is_file():
        result.update(orientationFile=aided.name, orientationSha256=sha256_file(aided),
                      calibrationFile=config.name, calibrationSha256=sha256_file(config))
    return result


def descriptor(manifest, session):
    if manifest.get('deliverySha256') != delivery_sha256(manifest) or manifest['recordingId'] != session.name:
        raise ValueError('01 native delivery fingerprint or recording mismatch')
    world = manifest['worldFrame']
    if not world or world.get('status') != 'available' or world.get('units') != 'm':
        raise ValueError('01 native spatial delivery unavailable')
    ref = recording_reference(session, world)
    cal = session/'calibration.json'
    if sha256_file(cal) != world['calibrationSha256']:
        raise ValueError('01 calibration changed after native delivery')
    result = dict(schema='ego-01-spatial-delivery-v1', clip=manifest['clip'], units='m',
                  deliverySha256=manifest['deliverySha256'], samplingIdentitySha256=manifest['samplingIdentitySha256'],
                  nativeWorldId=world['worldId'], workingWorldId=ref['workingWorldId'], worldReference=ref,
                  cameraTrajectorySha256=world['sha256'], imagesSha256=manifest['portSha256']['images'],
                  gravityUp_W=apply(ref['T_W_R'],world.get('gUpWorld'),'vectors').tolist() if world.get('gUpWorld') is not None else None,
                  gravitySource=world.get('gUpSource'), imu=imu_source(session, load(cal)))
    up = result['gravityUp_W']
    if up is not None:
        norm = np.linalg.norm(up)
        if not np.isfinite(norm) or norm < 1e-9:
            raise ValueError('Invalid measured world up vector')
    result['gravityDirection_W'] = (-np.asarray(up)/norm).tolist() if up is not None else None
    result['spatialVersion'] = fingerprint(dict(result, worldReference=ref['referenceVersion']))
    return result


def write_spatial(manifest, folder, session):
    if not (manifest.get('worldFrame') or {}).get('worldId') or manifest['worldFrame'].get('status') != 'available':
        if (Path(folder)/FILE).is_file():
            publish(Path(folder)/FILE, dict(schema='ego-01-spatial-delivery-v1', status='unavailable',
                                            clip=manifest['clip'], deliverySha256=manifest['deliverySha256']))
        return None
    doc = descriptor(manifest, session)
    publish(Path(folder)/FILE, doc)
    return doc


class SpatialDelivery:
    """Immutable W view over one native 01 delivery. Bind results before converting their geometry."""
    def __init__(self, manifest, session, project=ROOT, expected=None):
        self.doc = descriptor(manifest, session)
        if expected is not None and expected != self.doc['spatialVersion']:
            raise ValueError('01 spatial version mismatch')
        self.native = manifest
        self.session = session
        calibration = session/'calibration.json'
        # the recording's head-stereo profile (bound at capture / post-processing) in place of the device values,
        # like every other 01 reader (head_stereo_profiles.effective_calibration; unbound -> device values)
        from ego_capture.head_stereo_profiles import effective_calibration
        self._calibration, self.headStereo = effective_calibration(load(calibration), Path(session).name)
        if sha256_file(calibration) != self.doc['worldReference']['calibrationSha256']:
            raise ValueError('01 calibration changed while opening the delivery')
        self.transform = rigid(self.doc['worldReference']['T_W_R'])
        self.project = project

    def binding(self):
        return dict({k:self.doc[k] for k in ('clip','units','samplingIdentitySha256','deliverySha256','workingWorldId','spatialVersion')},
                    worldId=self.doc['workingWorldId'])

    def from_result(self, row, value, kind):
        """Accept native products by their actual stored frame, W products only by exact spatial version."""
        if any(row.get(k) != self.doc[k] for k in ('clip','units','deliverySha256','samplingIdentitySha256')):
            raise ValueError('01 spatial input recording, clock, units or native delivery mismatch')
        if 'spatialVersion' in row:
            if row.get('spatialVersion') != self.doc['spatialVersion'] or row.get('worldId') != self.doc['workingWorldId']:
                raise ValueError('01 working frame or spatial version mismatch')
            return apply(np.eye(4), value, kind)
        if row.get('worldId') != self.doc['nativeWorldId']:
            raise ValueError('01 native worldId mismatch')
        return apply(self.transform, value, kind)

    def frames(self):
        """Bind each eye to its exposure. Interpolate the rig's centre and orientation between adjacent poses."""
        from bisect import bisect_left
        from scipy.spatial.transform import Rotation
        from ego_capture.hand_openxr_tracking import quaternion_xyzw_to_matrix
        path = _data_root.join(self.project, self.native['worldFrame']['path'])
        if sha256_file(path) != self.doc['cameraTrajectorySha256']:
            raise ValueError('01 native trajectory changed')
        frames = {str(f['leftDeviceNs']):f for f in load(path)['frames']}
        cal = self._calibration
        ext = cal.get('reported_transforms',{}).get('/ego/camera/1/extrinsics',{})
        cam1_from_cam0 = None
        if {ext.get('parent_frame_id'), ext.get('child_frame_id')} == {'cam0','cam1'}:
            parent_from_child = pose(quaternion_xyzw_to_matrix(ext['rotation']), ext['translation'])
            cam1_from_cam0 = np.linalg.inv(parent_from_child) if ext['parent_frame_id']=='cam0' else parent_from_child
        stamps = sorted(map(int,frames))
        output_hz = self.native['sampling'].get('contract',{}).get('outputHz',30)
        def camera_at(stamp):
            if stamp is None or cam1_from_cam0 is None:
                return None, 'unavailable'
            i = bisect_left(stamps, stamp)
            if i < len(stamps) and stamps[i] == stamp:
                value = frames[str(stamp)].get('cameraFromWorld')
                if value:
                    return cam1_from_cam0 @ apply(self.transform, unpack(value),'cameraFromWorld'), 'same_exposure'
            elif 0 < i < len(stamps) and (stamps[i]-stamps[i-1])*output_hz <= 1.5e9:
                endpoints = [frames[str(t)].get('cameraFromWorld') for t in stamps[i-1:i+1]]
                if all(endpoints):
                    a,b = [np.linalg.inv(unpack(p)) for p in endpoints]
                    fraction = (stamp-stamps[i-1])/(stamps[i]-stamps[i-1])
                    delta = Rotation.from_matrix(a[:3,:3].T @ b[:3,:3]).as_rotvec()
                    r = a[:3,:3] @ Rotation.from_rotvec(fraction*delta).as_matrix()
                    center = (1-fraction)*a[:3,3] + fraction*b[:3,3]
                    return cam1_from_cam0 @ np.linalg.inv(self.transform @ pose(r,center)), 'interpolated'
            return None, 'unavailable'

        for exposure in self.native['sampling']['frames']:
            src = frames.get(str(exposure['left_device_ns']), {})
            camera = src.get('cameraFromWorld')
            view = apply(self.transform, unpack(camera), 'cameraFromWorld') if camera else None
            wrists = {}
            for side, row in src.get('wrists', {}).items():
                wrist = row.get('worldFromWrist')
                wrists[side] = dict(status=row.get('status'), worldFromWrist=(
                    apply(self.transform, unpack(wrist),'pose').tolist() if wrist else None),
                    markers=[dict(idx=m['idx'], worldFromMarker=apply(self.transform,unpack(m['worldFromMarker']),'pose').tolist())
                             for m in row.get('markers',[]) if m.get('worldFromMarker')])
            right_ns = exposure.get('right_device_ns')
            right, source = camera_at(int(right_ns) if right_ns is not None else None)
            yield dict(exposure=exposure, cam1FromWorld=right.tolist() if right is not None else None,
                       cam1PoseSource=source, cam0FromWorld=view.tolist() if view is not None else None,
                       cam1FromWorldAtLeftExposure=(cam1_from_cam0@view).tolist() if view is not None and cam1_from_cam0 is not None else None,
                       wrists=wrists)

    def support(self, row):
        """Read the 02 measured plane and its separate local surfaces in W."""
        from copy import deepcopy
        s = deepcopy(row['support'])
        plane = self.from_result(row, [*s['normalReference'],s['offsetM']], 'plane')
        s['normalReference'], s['offsetM'] = plane[:3].tolist(), float(plane[3])
        for area in s.get('supports', []):
            for field, kind in [('centerReferenceM', 'points'),('halfExtentAxesReference', 'vectors')]:
                if area.get(field) is not None:
                    area[field] = self.from_result(row, area[field], kind).tolist()
        return dict(self.binding(), support=s)

    def cameras(self):
        calibration = self._calibration
        return dict(ego=calibration.get('reported', {}), imagesSha256=self.doc['imagesSha256'],
                    calibrationSha256=self.doc['worldReference']['calibrationSha256'],
                    exo=(self.doc['worldReference'].get('registration') or {}).get('cameras',{}))

    def imu_samples(self):
        """Recorded sensor-frame samples on the segment's device clock. Raw quaternion convention is unverified.
        Device-reported offset uses camera time = IMU time + offset, as in OrientationAssist.
        """
        from visuotactile.ego_imu import decode
        from visuotactile.mcap_read import iter_messages
        path = self.session/'camera.mcap'
        grid = self.native['sampling']['frames']
        if not path.is_file() or not grid:
            return
        lo, hi = (int(f['left_device_ns']) for f in (grid[0], grid[-1]))
        info = self.doc['imu']
        if not info.get('rawCapture'):
            return
        if sha256_file(path) != info['rawCaptureSha256']:
            raise ValueError('IMU recording changed')
        shift = info.get('timeOffsetToCam0S')
        topics = set(info['reportedTopics']) & {'/ego/imu/0/'+s for s in ('raw','quat','info')}
        for msg in iter_messages(path, topics=topics):
            # Decode payload timestamps; use the same zero-offset fallback as the live driver.
            row = decode(msg['topic'], msg['schema'], msg['payload'], msg['device_ns'])
            if row is None:
                continue
            if row['kind'] == 'calibration':
                shift = row['time_offset_to_cam0_s']
                continue
            if shift is not None and (not np.isfinite(shift) or abs(shift) > .1):
                raise ValueError('Invalid IMU to camera clock offset')
            for sample in row['samples'] if row['kind'] == 'raw' else [row]:
                stamp = sample['device_ns'] + round((shift or 0.)*1e9)
                if lo <= stamp <= hi:
                    yield dict(sample, kind=row['kind'], cameraDeviceNs=stamp, sensorFrame='imu0',
                               timeOffsetToCam0S=shift)

    def imu_relative_rotations(self):
        """Offline gyro-checked CAM0 rotations between consecutive image exposures, without a world anchor."""
        from ego_capture.ego_imu_fusion import direction_check, interpolate_quaternion
        from scipy.spatial.transform import Rotation
        from bisect import bisect_left, bisect_right
        mount = self.doc['imu']['T_cam0_imu']
        if mount is None:
            return
        cam_from_imu = rigid(mount)[:3,:3]
        q, raw = [], []
        for row in self.imu_samples():
            # Use the device clock after applying each packet's recorded camera offset.
            dest = q if row['kind']=='quaternion' else raw
            dest.append(dict(row,device_ns=row['cameraDeviceNs']))
        if not q or not raw:
            return
        qt = np.array([x['device_ns'] for x in q],dtype=np.int64)
        rt = [x['device_ns'] for x in raw]
        if np.any(np.diff(qt)<=0) or np.any(np.diff(rt)<=0):
            return
        rs = Rotation.from_quat([x['quaternion_xyzw'] for x in q])
        dt = np.diff(qt)
        step = np.degrees((rs[:-1].inv()*rs[1:]).magnitude())
        cuts = np.flatnonzero((dt>20_000_000) | (step>1000*dt/1e9 + 2)) + 1
        grid = [int(f['left_device_ns']) for f in self.native['sampling']['frames']]
        for block in np.split(np.arange(len(q)),cuts):
            if len(block)<20:
                continue
            start, end = int(block[0]), int(block[-1])+1
            chunk = q[start:end]
            check = direction_check(chunk,raw[bisect_left(rt,qt[start]):bisect_right(rt,qt[end-1])])
            if not check.get('ready'):
                continue
            for i in range(bisect_left(grid,qt[start])+1,bisect_right(grid,qt[end-1])):
                a,b = grid[i-1:i+1]
                ia,ib = np.searchsorted(qt,[a,b])
                window = q[max(start,ia-1):min(end,ib+1)]
                rotations = Rotation.from_quat([interpolate_quaternion(window,t) for t in (a,b)])
                if check['convention']=='imu_from_reference':
                    rotations = rotations.inv()
                delta = (rotations[0].inv()*rotations[1]).as_matrix()
                yield dict(fromCameraDeviceNs=a,toCameraDeviceNs=b,
                           R_cam0Earlier_cam0Later=(cam_from_imu@delta@cam_from_imu.T).tolist(),
                           convention=check['convention'], source='gyro_checked_device_quaternion')

    def orientations(self):
        """Independent, orientation-only IMU evidence from the colleague's validated live fusion."""
        ref = self.doc['worldReference']
        reg = ref.get('registration') or {}
        info = self.doc['imu']
        if reg.get('anchorId') is None or not info.get('orientationFile'):
            return
        path = self.session/info['orientationFile']
        if sha256_file(path) != info['orientationSha256']:
            raise ValueError('IMU orientation evidence changed')
        grid = self.native['sampling']['frames']
        if not grid:
            return
        lo, hi = (int(f['left_device_ns']) for f in (grid[0],grid[-1]))
        from ego_capture.ego_imu_fusion import HOLD_MAX_MS, IMU_MAX_AGE_MS
        with path.open(encoding='utf8') as stream:
            for line in stream:
                row = json.loads(line)
                if (row.get('schema') != 'ego-imu-aided-orientation-v1' or not row.get('orientation_available')
                        or row.get('table_anchor_id') != reg['anchorId'] or row.get('orientation_source') != 'device_imu_quaternion_with_visual_correction'
                        or row.get('calibration_id') != reg.get('egoCalibrationId')):
                    continue
                check = row.get('imu_direction_check') or {}
                if (not check.get('ready') or check.get('convention') not in ('reference_from_imu','imu_from_reference')
                        or row.get('imu_translation_integrated') is not False
                        or not 0 <= row.get('imu_age_ms',float('inf')) <= IMU_MAX_AGE_MS
                        or not 0 <= row.get('visual_age_ms',float('inf')) <= HOLD_MAX_MS):
                    continue
                offset_ms = row.get('imu_to_cam_time_offset_ms')
                if offset_ms is None or not np.isfinite(offset_ms) or abs(offset_ms) > 100:
                    continue
                stamp = int(row['pose_device_ns']) + round(offset_ms*1e6)
                if lo <= stamp <= hi:
                    yield dict(cameraDeviceNs=stamp, R_W_cam0=rigid(row['T_world_from_cam0'])[:3,:3].tolist(),
                               source=row['orientation_source'], trackingState=row.get('tracking_state'))


def open_delivery(clip, *, segments=None, viewer=VIEWER, expected=None):
    segment = (segments or Segments()).resolve(clip)
    manifest = load(_data_root.data_dir(Path(viewer))/'computed'/segment.key/'manifest-01-delivery.json')
    return SpatialDelivery(manifest, segment.session, expected=expected)


if __name__ == '__main__':
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('clip')
    cli.add_argument('--publish', action='store_true', help='publish only the 01 spatial companion')
    args = cli.parse_args()
    view = open_delivery(args.clip)
    if args.publish:
        publish(_data_root.viewer_data()/'computed'/args.clip/FILE, view.doc)
    print(json.dumps(view.doc, ensure_ascii=False, indent=2))
