"""Recording-scoped cam0 poses, in metres. QC exposures retain their device clock."""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[2] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[2] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import hashlib
import json
from pathlib import Path
import os
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from .exo_calibration import _board, table_pose_from_image
from .hand_openxr_tracking import (FisheyeCamera, StereoGeometry, triangulate_landmarks,
                                   undistort_to_normalized, project_points)


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def preview_archive(session, identity):
    # Migrated station sessions may only retain the paired-frame index.
    archive=_data_root.data_workspace()/'data/ego/raw/sessions'/session.name
    if archive.resolve()==session.resolve() or not (archive/'metadata.json').is_file():
        return None
    local,old=read(session/'metadata.json'),read(archive/'metadata.json')
    for key in ('session_id','start_host_ns','start_mono_ns','raw_bytes'):
        if local.get(key) is None or local[key]!=old.get(key):
            return None
    for name,key in [('calibration.json','calibrationSha256'),('derived/paired_frames.jsonl','pairsSha256')]:
        if not (archive/name).is_file() or digest(archive/name)!=identity[key]:
            return None
    return archive/'derived'


def image(folder, name, fallback=None):
    path = (folder / name).resolve()
    if not _data_root.within(path, folder.resolve()):
        raise ValueError('相机图像不属于当前录制')
    if not path.is_file():
        return image(fallback,name) if fallback is not None else None
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


def world_from_wrist(camera_from_world, camera_from_wrist):
    """Both transforms refer to the same CAM0 exposure; invert only the world branch."""
    if camera_from_world is None or camera_from_wrist is None:
        return None
    def rigid(row):
        r,t=np.asarray(row['rotation'],float),np.asarray(row['translationM'],float)
        if (r.shape!=(3,3) or t.shape!=(3,) or not np.isfinite(t).all() or
                not np.allclose(r.T@r,np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(r),1)):
            raise ValueError('无效的刚体变换')
        return r,t
    rc,tc=rigid(camera_from_world)
    rh,th=rigid(camera_from_wrist)
    return pose(rc.T@rh, rc.T@(th-tc), 'same_exposure_wrist_marker')


def stereo_marker(left_px,right_px,side_m,stereo):
    from .fiducial_registration import marker_object_points
    corners=marker_object_points(side_m)
    tri=triangulate_landmarks(left_px,right_px,stereo,range(4))
    if not all(tri.valid):
        return None
    measured=np.asarray(tri.points_cam0_m)
    center=measured.mean(axis=0)
    u,_,vt=np.linalg.svd(corners.T@(measured-center))
    rotation=vt.T@u.T
    if np.linalg.det(rotation)<0:
        vt[-1]*=-1
        rotation=vt.T@u.T
    # Noisy corner disparity can tilt a triangulated square. Refine the rigid
    # square against both original images, keeping its recorded dimensions.
    def residual(q):
        fitted=corners@cv2.Rodrigues(q[:3])[0].T+q[3:]
        other=stereo.to_cam1(fitted)
        if min(fitted[:,2].min(),other[:,2].min())<=0:
            return np.full(16,1e5)
        return np.r_[(project_points(fitted,stereo.camera0)-left_px).ravel(),
                     (project_points(other,stereo.camera1)-right_px).ravel()]
    q=np.r_[cv2.Rodrigues(rotation)[0].ravel(),center]
    for _ in range(8):
        error=residual(q)
        jac=np.column_stack([(residual(q+step)-error)/1e-6 for step in np.eye(6)*1e-6])
        delta=np.linalg.lstsq(jac,-error,rcond=None)[0]
        proposal=q+delta
        if np.linalg.norm(residual(proposal))>=np.linalg.norm(error):
            break
        q=proposal
        if np.linalg.norm(delta)<1e-7:
            break
    rotation=cv2.Rodrigues(q[:3])[0]
    center=q[3:]
    errors=np.linalg.norm(residual(q).reshape(-1,2),axis=1)
    if not np.isfinite(errors).all() or errors.max()>3:
        return None
    return dict(matrix=rotation,translation_m=center,reprojection_error_px=float(errors.max()))


def locate_wrists(gray, cal, layouts, right=None, *, observations=None, right_mono=False):
    from .marker_layout import detect_markers, registration_report
    from .fiducial_registration import detect_marker
    hands = {}
    lens = cal.get('reported',{}).get('/ego/camera/0/intrinsics',{})
    if not layouts or not lens.get('width'):
        return hands
    if abs(gray.shape[1]/lens['width']-gray.shape[0]/max(lens.get('height',0),1))>.001:
        return hands
    try:
        camera=FisheyeCamera.from_intrinsics('cam0',lens,scale=gray.shape[1]/lens['width'])
    except (KeyError,ValueError):
        return hands
    left_observations = detect_marker(gray) if observations is None else observations[0]
    stereo=None
    right_tags={}
    right_observations = []
    if right is not None:
        try:
            lens1=cal['reported']['/ego/camera/1/intrinsics']
            scale=right.shape[1]/lens1['width']
            ext=cal['reported_transforms']['/ego/camera/1/extrinsics']
            if abs(scale-right.shape[0]/lens1['height'])<.001 and (ext.get('parent_frame_id'),ext.get('child_frame_id'))==('cam0','cam1'):
                camera1=FisheyeCamera.from_intrinsics('cam1',lens1,scale=scale)
                stereo=StereoGeometry.from_device_transform(camera,camera1,ext)
                right_observations = detect_marker(right) if observations is None else observations[1]
                right_tags = {d['id']: d['corners_px'] for d in right_observations}
        except (KeyError,ValueError,cv2.error):
            stereo=None
    for side,layout in layouts.items():
        try:
            detections = detect_markers(gray, camera, layout, observations=left_observations)
            binocular=set()
            rejected=set()
            for d in detections['detected']:
                idx=d['idx']
                if stereo and idx in right_tags:
                    fit=stereo_marker(d['corners_px'],right_tags[idx],d['side_m'],stereo)
                    if fit is None:
                        rejected.add(idx)
                    else:
                        d['marker_pose_cam0']=fit
                        d['reprojection_error_px']=fit['reprojection_error_px']
                        binocular.add(idx)
            left_ids = set(detections['detected_ids'])
            detections['detected']=[d for d in detections['detected'] if d['idx'] not in rejected]
            right_only = set()
            if stereo is not None and right_mono:
                right_candidates = [tag for tag in right_observations if tag['id'] not in left_ids]
                for candidate in detect_markers(right, stereo.camera1, layout, observations=right_candidates)['detected']:
                    fit = candidate['marker_pose_cam0']
                    fit['matrix'] = stereo.rotation @ fit['matrix']
                    fit['translation_m'] = stereo.rotation @ np.asarray(fit['translation_m']) + stereo.translation
                    for alt in fit.get('ambiguous_alternatives') or []:
                        alt['matrix'] = stereo.rotation @ alt['matrix']
                        alt['translation_m'] = stereo.rotation @ np.asarray(alt['translation_m']) + stereo.translation
                    right_only.add(candidate['idx'])
                    detections['detected'].append(candidate)
            report=registration_report(detections,layout)
        except (cv2.error,ValueError):
            hands[side]=dict(cameraFromWrist=None,status='unresolved',markerIds=[])
            continue
        state = report['agreement']['status']
        estimates = report['estimates']
        wrist = None
        if state in ('consistent','single_marker_no_cross_check'):
            best = min(estimates,key=lambda e: (e['idx'] not in binocular,e.get('reprojection_error_px') if e.get('reprojection_error_px') is not None else float('inf'),e['idx']))
            if best['idx'] in binocular:
                state='stereo_supported'
            elif best['idx'] in right_only:
                state='cam1_monocular'
            w = best['wrist_pose_cam0']
            wrist=pose(w['matrix'],w['translation_m'],'declared_wrist_marker')
            alternative = None
            if state in ('single_marker_no_cross_check', 'cam1_monocular'):
                # 2026-12-01: the other planar (IPPE) solution of the one tag, kept for the temporal pick in
                # resolve_mono_ambiguity (a single small tag seen by one eye flips 40-90 deg)
                from .marker_layout import wrist_pose_cam0_from_marker
                det = next((d for d in detections['detected'] if d['idx'] == best['idx']), None)
                alts = (det or {}).get('marker_pose_cam0', {}).get('ambiguous_alternatives') or []
                row = next((r for r in layout['markers'] if r['idx'] == best['idx']), None)
                if alts and row is not None:
                    aw = wrist_pose_cam0_from_marker(dict(alts[0], convention=w.get('convention'), parent_frame='cam0',
                                                          child_frame='marker'), row)
                    alternative = dict(cameraFromWrist=pose(aw['matrix'], aw['translation_m'], 'declared_wrist_marker'),
                                       reprojectionErrorPx=round(float(alts[0]['reprojection_error_px']), 4),
                                       chosenReprojectionErrorPx=best.get('reprojection_error_px'),
                                       angleToChosenDeg=round(float(alts[0]['angle_to_chosen_deg']), 2))
        if rejected and not estimates:
            state='stereo_fit_rejected'
        seen={d['idx']:d for d in detections['detected']}
        markers=[dict(idx=e['idx'],stereo=e['idx'] in binocular, eye=1 if e['idx'] in right_only else 0,
                      cameraFromMarker=pose(seen[e['idx']]['marker_pose_cam0']['matrix'],
                                            seen[e['idx']]['marker_pose_cam0']['translation_m'],'detected_tag'))
                 for e in estimates if e['idx'] in seen]
        hands[side]=dict(cameraFromWrist=wrist,status=state,markerIds=[e['idx'] for e in estimates],markers=markers,
                         rejectedMarkerIds=sorted(rejected),
                         observedIdsByEye=[sorted(left_ids), sorted(set(right_tags) & set(detections['declared_ids']))])
        if report['agreement']['pairs']:
            # Both tags seen: keep their position/angle difference with the result.
            hands[side]['markerAgreement']=report['agreement']['pairs']
        if wrist is not None and state in ('single_marker_no_cross_check', 'cam1_monocular') and alternative:
            hands[side]['ambiguousAlternative'] = alternative
    return hands


# 2026-12-01: one small tag seen by one eye has two planar poses; the measurement keeps the lower-error one, which
# flipped 40-90 deg for single frames in 009 auto-04. Pick the solution nearest the neighbouring stereo-supported /
# consistent wrists (world frame, within MONO_PRIOR_S); without such a neighbour keep the measured choice.
MONO_PRIOR_S = 0.2
MONO_TRUSTED = ('stereo_supported', 'consistent')


def _world_rotation(frame, wrist):
    cw, w = frame.get('cameraFromWorld'), (wrist or {})
    if not cw or not w:
        return None
    rc = np.asarray(cw['rotation'], float)
    return rc.T @ np.asarray(w['rotation'], float)


def _angle_deg(a, b):
    return float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))))


def resolve_mono_ambiguity(frames, window_s=MONO_PRIOR_S):
    """In place over the recording-ordered frames: for every single-tag mono wrist with an ambiguousAlternative,
    keep or swap to the solution nearer the nearest trusted wrist within window_s (world rotation); record the
    decision in wrists[side]['ippe']. Returns {side: swapped count}."""
    times = [float(f.get('time_s') or 0) for f in frames]
    swapped = {}
    for k, frame in enumerate(frames):
        for side, hand in (frame.get('wrists') or {}).items():
            alt = (hand or {}).get('ambiguousAlternative')
            if not alt or not hand.get('cameraFromWrist'):
                continue
            prior, gap = None, None
            for j in range(len(frames)):
                if j == k or abs(times[j] - times[k]) > window_s:
                    continue
                other = (frames[j].get('wrists') or {}).get(side) or {}
                if other.get('status') not in MONO_TRUSTED:
                    continue
                r = _world_rotation(frames[j], other.get('cameraFromWrist'))
                if r is not None and (gap is None or abs(times[j] - times[k]) < gap):
                    prior, gap = r, abs(times[j] - times[k])
            chosen = _world_rotation(frame, hand['cameraFromWrist'])
            other = _world_rotation(frame, alt['cameraFromWrist'])
            if prior is None or chosen is None or other is None:
                hand['ippe'] = dict(chosen='measured', reason='no trusted neighbour within %.2f s' % window_s)
                continue
            a, b = _angle_deg(chosen, prior), _angle_deg(other, prior)
            decision = dict(priorGapS=round(gap, 3), measuredToPriorDeg=round(a, 2), alternativeToPriorDeg=round(b, 2))
            if b < a:
                old = hand['cameraFromWrist']
                hand['cameraFromWrist'] = alt['cameraFromWrist']
                alt['cameraFromWrist'] = old
                if 'worldFromWrist' in hand:
                    hand['worldFromWrist'] = world_from_wrist(frame.get('cameraFromWorld'), hand['cameraFromWrist'])
                alt['reprojectionErrorPx'], alt['chosenReprojectionErrorPx'] = (alt.get('chosenReprojectionErrorPx'),
                                                                                  alt.get('reprojectionErrorPx'))
                hand['ippe'] = dict(decision, chosen='alternative', reason='other planar solution is nearer the neighbouring trusted wrist')
                swapped[side] = swapped.get(side, 0) + 1
            else:
                hand['ippe'] = dict(decision, chosen='measured', reason='measured solution is nearer the neighbouring trusted wrist')
    return swapped


def matched(left, right):
    if left is None or right is None or len(right) < 2:
        return []
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(left, right, k=2)
    return [a for a, b in pairs if a.distance < .72*b.distance]


def background_mask(gray, observations=None):
    from .fiducial_registration import detect_marker
    mask=np.full(gray.shape,255,np.uint8)
    for tag in detect_marker(gray) if observations is None else observations:
        corners=np.asarray(tag['corners_px'],np.float32)
        center=corners.mean(axis=0)
        # A wrist tag moves with the hand. Exclude it and its immediate surroundings.
        hull=np.rint(center+3*(corners-center)).astype(np.int32)
        cv2.fillConvexPoly(mask,hull,0)
    return mask


class SceneReference:
    """Localise against one stereo keyframe shared by all clips of this recording."""
    def __init__(self, calibration, *, live=False):
        self.cal = calibration
        self.anchor = None
        self.orb = cv2.ORB_create(nfeatures=1600)
        self.live = live
        self.tracks = None

    def locate(self, folder, pair, left, fallback=None, anchor_pose=None, right=None, *, observations=None):
        mask = background_mask(left, observations)
        stamp = int(pair['device_ns']) if self.live else 0
        if self.tracks is not None:
            tracked = self.track_pose(left, mask, stamp)
            if tracked is not None:
                return tracked
            self.tracks = None
        keys, descriptors = self.orb.detectAndCompute(left, mask)
        if len(keys) < 25:
            return None
        if self.anchor is None:
            if abs(float(pair['stereo_delta_ms'])) > 5:
                return None
            if right is None:
                right = image(folder, pair['image1'], fallback)
            if right is None:
                return None
            cams = []
            for eye, im in enumerate((left, right)):
                lens = self.cal['reported'][f'/ego/camera/{eye}/intrinsics']
                scale = im.shape[1] / lens['width']
                if abs(scale - im.shape[0] / lens['height']) > .001:
                    return None
                cams.append(FisheyeCamera.from_intrinsics(f'cam{eye}', lens, scale=scale))
            baseline = self.cal['reported_transforms']['/ego/camera/1/extrinsics']
            if (baseline.get('parent_frame_id'),baseline.get('child_frame_id'))!=('cam0','cam1'):
                return None
            stereo = StereoGeometry.from_device_transform(*cams, baseline)
            self.camera = cams[0]
            rk, rd = self.orb.detectAndCompute(right, background_mask(right))
            pairs = matched(descriptors, rd)
            if len(pairs) < 25:
                return None
            l = np.array([keys[m.queryIdx].pt for m in pairs])
            r = np.array([rk[m.trainIdx].pt for m in pairs])
            tri = triangulate_landmarks(l, r, stereo, range(len(l)))
            xyz = np.array(tri.points_cam0_m)
            good = (np.asarray(tri.valid) & (xyz[:, 2] > .15) & (xyz[:, 2] < 6) &
                    (np.asarray(tri.residual_px_cam0) < 1.5) & (np.asarray(tri.residual_px_cam1) < 1.5))
            if good.sum() < 25 or not spread(l[good], left.shape):
                return None
            if anchor_pose:
                xyz=(xyz-np.asarray(anchor_pose['translationM']))@np.asarray(anchor_pose['rotation'])
            self.anchor = (xyz[good], descriptors[[m.queryIdx for m in pairs]][good])
            self.anchor_ns = str(pair['device_ns'])
            if self.live:
                self.tracks = (left, xyz[good], l[good], stamp, stamp)
            return anchor_pose or pose(np.eye(3), np.zeros(3), 'stereo_reference_exposure')
        xyz, desc = self.anchor
        pairs = matched(desc, descriptors)
        if len(pairs) < 16:
            return None
        points = xyz[[m.queryIdx for m in pairs]]
        px = np.array([keys[m.trainIdx].pt for m in pairs])
        fit = self.fit_pose(points, px, left.shape, 'stereo_scene_estimate')
        if fit is None:
            return None
        result, inliers = fit
        if self.live:
            self.tracks = (left, points[inliers], px[inliers], stamp, stamp)
        return result

    def track_pose(self, gray, mask, stamp):
        previous, points, pixels, seen, relocalized = self.tracks
        if not 0 < stamp - seen <= 350_000_000 or stamp - relocalized > 500_000_000:
            return None
        previous_pixels = np.asarray(pixels, dtype=np.float32).reshape(-1, 1, 2)
        current, forward, _ = cv2.calcOpticalFlowPyrLK(previous, gray, previous_pixels, None,
                                                       winSize=(17, 17), maxLevel=2)
        if current is None:
            return None
        usable = forward.ravel().astype(bool) & np.isfinite(current.reshape(-1, 2)).all(axis=1)
        if usable.sum() < 16:
            return None
        points, previous_pixels, current = points[usable], previous_pixels[usable], current[usable]
        back, backward, _ = cv2.calcOpticalFlowPyrLK(gray, previous, current, None,
                                                     winSize=(17, 17), maxLevel=2)
        if back is None:
            return None
        xy = current.reshape(-1, 2)
        inside = np.isfinite(xy).all(axis=1) & (xy >= 0).all(axis=1) & (xy < gray.shape[::-1]).all(axis=1)
        keep = np.flatnonzero(inside & backward.ravel().astype(bool) &
                              (np.linalg.norm((back - previous_pixels).reshape(-1, 2), axis=1) <= 1))
        positions = xy[keep].astype(int)
        keep = keep[mask[positions[:, 1], positions[:, 0]] != 0]
        if len(keep) < 16:
            return None
        fit = self.fit_pose(points[keep], xy[keep], gray.shape, 'stereo_scene_optical_flow')
        if fit is None:
            return None
        result, inliers = fit
        indices = keep[inliers]
        self.tracks = (gray, points[indices], xy[indices], stamp, relocalized)
        return result

    def fit_pose(self, points, px, shape, source):
        uv = undistort_to_normalized(px, self.camera)
        ok, rv, tv, indices = cv2.solvePnPRansac(points, uv, np.eye(3), None,
              iterationsCount=100, reprojectionError=2.5/self.camera.fx, flags=cv2.SOLVEPNP_EPNP)
        if not ok or indices is None or len(indices) < max(14, .45*len(points)):
            return None
        i = indices.ravel()
        if not spread(px[i], shape):
            return None
        rot = cv2.Rodrigues(rv)[0]
        camera_xyz = points[i] @ rot.T + tv.ravel()
        if np.min(camera_xyz[:, 2]) <= 0:
            return None
        err = np.linalg.norm(project_points(camera_xyz,self.camera)-px[i],axis=1)
        if np.median(err) > 2:
            return None
        return dict(pose(rot, tv.ravel(), source), inliers=len(i),
                    medianReprojectionPx=float(np.median(err))), i


def spread(points, shape):
    h, w = shape
    cells = np.floor(points / np.array([w/4,h/3])).astype(int)
    return len(np.unique(cells,axis=0)) >= 4 and np.all(np.ptp(points,axis=0)>[w*.30,h*.25])


def pose(r,t,source):
    return dict(rotation=np.asarray(r).tolist(), translationM=np.asarray(t).tolist(), source=source)


def live_board(jpeg,lens,square_mm):
    gray=cv2.imdecode(np.frombuffer(jpeg,dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
    board=_board(square_mm)
    p=None
    if gray is not None and lens and 'kannala' in str(lens.get('distortion_model')).lower():
        p=table_pose_from_image(gray,lens,board,cv2.aruco.CharucoDetector(board))
    return dict(status='board_supported' if p else 'unknown',
                cameraFromWorld=pose(p['R_camera_from_table'],p['t_camera_from_table_m'],'charuco') if p else None)


class AnchorVerificationError(ValueError):
    """A recorded reference could not be reproduced from this session's exposures."""


ANCHOR_BEFORE_KEYFRAME = 'anchor_before_first_keyframe'
TABLE_CHECK_MM, TABLE_CHECK_DEG = 15., 2.


def first_keyframes(session):
    """{0: ns, 1: ns}: each camera's first keyframe in camera.bin (derived/camera-keyframes.json, else a
    read-only scan of camera.bin), None for a camera without one; None when it cannot be determined."""
    from .image_quality import read_sidecar, scan_keyframes
    keys = (read_sidecar(session) or {}).get('keyframes')
    if not keys:
        try:
            keys = scan_keyframes(session)
        except (OSError, KeyError, ValueError):
            return None
    keys = {int(cam): [int(ns) for ns in rows or []] for cam, rows in keys.items()}
    if not {0, 1} <= set(keys):
        return None
    return {cam: min(keys[cam]) if keys[cam] else None for cam in (0, 1)}


def anchor_before_first_keyframe(session, anchor_ns, packets_path=None):
    """{0: ns, 1: ns} first keyframes when the anchor exposure pair precedes either camera's first
    keyframe (no decoder can reproduce it from camera.bin); None when it does not or it is unknown."""
    keys = first_keyframes(session)
    if keys is None:
        return None
    left = right = int(anchor_ns)
    if packets_path is not None:
        from .hevc_frames import stereo_pairs
        pair = next((p for p in stereo_pairs(packets_path)[0] if int(p['device_ns']) == left), None)
        if pair is not None and pair['right_device_ns']:
            right = int(pair['right_device_ns'])
    if keys[0] is None or keys[1] is None or left < keys[0] or right < keys[1]:
        return keys
    return None


def live_poses(session):
    """{device_ns: cameraFromWorld} of the live board measurements (recording-world.jsonl, source
    ego_stereo_charuco): the same kind of measurement as the table anchor; scene-tracked poses are not used."""
    path = Path(session) / 'recording-world.jsonl'
    poses = {}
    if not path.is_file():
        return poses
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            pose = row.get('cameraFromWorld') or {}
            if row.get('status') == 'located' and row.get('device_ns') and pose.get('source') == 'ego_stereo_charuco':
                poses.setdefault(str(row['device_ns']), row['cameraFromWorld'])
    return poses


# Parallel per-exposure board / wrist-tag measurement (OpenCV releases the GIL); results are applied in exposure order.
MEASURE_WORKERS = max(2, min(6, (os.cpu_count() or 4) // 4))
# Timing of the last full-source measurement loop (QC stage breakdown; not part of the world document):
# decodeS = main-thread time waiting for the next decoded pair, measureCpuS = summed worker time (gray / resize /
# board + tag observation), wallS = loop wall time, exposures, workers.
LAST_TIMING = {}


def build(session, *, destination=None, mode=None, square_mm=None, progress=lambda _:None,
          frame_source=None, window=None, windows=None, anchor_ns=None, recording_wide=False, expected_world_id=None,
          table_axes=None, recorded_pose=None, origin_evidence=None, decoded_frames=None):
    """frame_source 'full' decodes every recorded exposure from camera.bin (default when the packet
    index exists); 'preview' uses the ~5 Hz QC preview pairs. windows=[(start_s, end_s), ...] limits the
    build to registered segment intervals (window= is the single-interval form). All windows share one
    scene anchor, so their poses are in the same world. anchor_ns re-establishes a stereo world fixed by an
    earlier build at that exact exposure, so later segments land in the same world."""
    windows = [tuple(map(float, w)) for w in (windows or ([window] if window else []))]
    inside = (lambda t: any(a <= float(t) < b for a, b in windows)) if windows else (lambda t: True)
    session = Path(session)
    derived = session/'derived'
    destination = destination or derived/'world-frame.json'
    settings = read(derived/'world-settings.json') if (derived/'world-settings.json').is_file() else {}
    exo_file = derived/'exo-session.json'
    exo = read(exo_file) if exo_file.is_file() else {}
    if exo and exo.get('session_id') != session.name:
        if mode not in ('stereo', 'board', 'camera'):
            raise ValueError('EXO 标定来源不匹配')
        exo = {}
    mode = mode or settings.get('mode','auto')
    if mode == 'auto':
        mode = 'board' if any(c.get('calibration') for c in exo.get('cameras',[])) else 'stereo'
    if mode not in ('board','stereo','camera'):
        raise ValueError('世界系模式无效')
    square_mm = float(square_mm or settings.get('squareMm') or exo.get('measured_square_mm') or 25)
    pairs = derived/'paired_frames.jsonl'
    calibration = session/'calibration.json'
    meta=read(session/'metadata.json')
    # Recordings made before layouts were stamped into metadata take them from world-settings.json
    # (editing metadata.json would change every registered segment identity of the recording).
    layouts=meta.get('wristMarkerLayouts') or settings.get('wristMarkerLayouts',{})
    # The wrist tag calibration archive decides, once it has a profile for this recording
    # (explicit binding, else the profile in effect when it was recorded).
    from .wrist_profiles import resolve, layouts as profile_layouts, identity as profile_identity
    profile=resolve(session)
    if profile is not None:
        layouts=profile_layouts(profile)
    if any(side not in ('left','right') for side in layouts):
        raise ValueError('腕部标签未声明左右手')
    ids=[row['idx'] for layout in layouts.values() for row in layout['markers']]
    if len(set(ids))!=len(ids):
        raise ValueError('左右手不能共享同一标签编号')
    from .hevc_frames import index_recording_packets, packet_index
    frame_source = frame_source or settings.get('frameSource', 'full')
    if frame_source not in ('full', 'preview'):
        raise ValueError('世界系帧来源无效')
    share_frames = frame_source == 'full' and decoded_frames is not None and decoded_frames.available
    packets_path = packet_index(session) if frame_source == 'full' else None
    if frame_source == 'full' and packets_path is None and origin_evidence:
        progress('正在索引录制的原始双目曝光')
        packets_path = index_recording_packets(session)
    if packets_path is None or not all((session/n).is_file() for n in ('camera.bin', 'camera-reads.csv', 'channels.json')):
        frame_source = 'preview'  # No full-rate packet index for this recording.
    identity = dict(wristLayouts=layouts, wristTagProfile=profile_identity(profile) if profile else None,
                    recordingId=session.name, mode=mode, squareMm=square_mm if mode=='board' else None,
                    calibrationSha256=digest(calibration), pairsSha256=digest(pairs),
                    implementationSha256=digest(Path(__file__)), frameSource=frame_source,
                    wristTagPixels='recorded' if frame_source=='full' else 'preview')
    # Head-stereo intrinsics / extrinsics: the recording's bound station profile (head_stereo_profiles, bound at
    # capture start), else the device-reported values. Only a bound profile enters the identity, so a recording
    # without one keeps its identity.
    from .head_stereo_profiles import effective_calibration, identity as head_stereo_identity
    head_cal, head_stereo = effective_calibration(read(calibration), session.name)
    if head_stereo_identity(head_stereo):
        identity['headStereoProfile'] = head_stereo_identity(head_stereo)
    if frame_source == 'full':
        from .hevc_frames import __file__ as decoder_file
        identity.update(packetsSha256=digest(packets_path), decoderSha256=digest(Path(decoder_file)))
    recordings_index = derived/'recording-paired-frames.jsonl'
    if recording_wide and frame_source == 'preview' and recordings_index.is_file():
        pairs = recordings_index
        identity['recordingPairsSha256'] = digest(pairs)
    if windows:
        identity['windows'] = [[a, b] for a, b in windows]
    if anchor_ns is not None:
        identity['anchorDeviceNs'] = str(anchor_ns)
    if table_axes:
        identity['tableAxes'] = table_axes
    if origin_evidence:
        identity['originEvidence'] = origin_evidence
    # A live anchor exposure before the first keyframe of camera.bin cannot be decoded again; the first
    # decodable board exposure at/after the first keyframe is checked instead (against the live
    # trajectory at that same exposure when it was logged, else against the anchor pose).
    late_anchor = None
    if table_axes and anchor_ns is not None and frame_source == 'full':
        keys = anchor_before_first_keyframe(session, anchor_ns, packets_path)
        if keys is not None:
            late_anchor = dict(keys=keys, live=live_poses(session) if recorded_pose is not None else {})
            identity['anchorVerification'] = 'first_keyframe_board_exposure'
    fallback=preview_archive(session, identity)
    identity['archivedPreviewsAvailable']=fallback is not None
    history=None
    if mode=='stereo' and not origin_evidence and (fallback or session.parent.parent.name=='raw'):
        from workflow_capture_inputs import archive_world_evidence
        history=archive_world_evidence(session)
    if history:
        identity['archivedGeometry']=history['sourceHashes']
    if destination.is_file():
        existing = read(destination)
        if existing.get('inputs') == identity and (not recording_wide or existing.get('validFrames') or mode == 'camera' and existing.get('readableFrames')):
            if expected_world_id and existing.get('worldId') != expected_world_id:
                raise ValueError('整段定位与已有录制原点不一致')
            return existing
    cal = head_cal
    scene = SceneReference(cal) if mode == 'stereo' or table_axes else None
    if mode == 'board':
        board = _board(square_mm)
        detector = cv2.aruco.CharucoDetector(board)
    from functools import lru_cache
    verified_table_anchor = None
    stereo_anchor = None

    @lru_cache(maxsize=4)
    def table_calibration(sizes):
        from . import ego_head_world as head
        eyes = ('eye_a', 'eye_b')
        profile = head.device_profile(cal['reported'], cal['reported_transforms'], {})
        native, dewarped, maps = {}, {}, {}
        for eye, (height, width) in zip(eyes, sizes, strict=True):
            lens = profile[eye]
            w, h = lens['image_size']
            if abs(width / w - height / h) > .002:
                raise ValueError('录制图像分辨率与标定不匹配')
            K = np.diag([width / w, height / h, 1.]) @ np.asarray(lens['K'])
            native[eye] = dict(lens, image_size=[width, height], K=K.tolist())
            maps[eye], dewarped[eye] = head.rectified_view(native[eye])
        return native, dict(profile, **dewarped), maps

    def recorded_table_pose(left, right):
        from . import ego_head_world as head
        from .world_space import inverse

        eyes = ('eye_a', 'eye_b')
        native, dewarped, maps = table_calibration((left.shape, right.shape))
        observations = [head.observe_board(gray, maps[eye], dewarped[eye], square_mm,
                                           preview_due=False, native_lens=native[eye])[0]
                        for eye, gray in zip(eyes, (left, right), strict=True)]
        fit = head.estimate(observations, dewarped, square_mm, reject_outliers=True)
        camera = inverse(np.asarray(fit['T_world_from_cam0']))
        return dict(pose(camera[:3, :3], camera[:3, 3], 'recorded_stereo_charuco'),
                    quality=fit['quality'], common_board_corners=fit['common_board_corners'])
    def verify_recorded_table(estimate, reference=None):
        reference = reference or recorded_pose
        if reference is None:
            return None
        from scipy.spatial.transform import Rotation
        from workflow_spatial_reference import unpack
        delta = np.linalg.inv(unpack(estimate)) @ unpack(reference)
        translation_mm = float(np.linalg.norm(delta[:3, 3])) * 1000
        rotation_deg = float(np.rad2deg(Rotation.from_matrix(delta[:3, :3]).magnitude()))
        if translation_mm > TABLE_CHECK_MM or rotation_deg > TABLE_CHECK_DEG:
            raise AnchorVerificationError('原点曝光的桌面位姿与原片重算不一致')
        return dict(translationMm=round(translation_mm, 3), rotationDeg=round(rotation_deg, 4))

    def late_anchor_check(stamp):
        """(reference kind, pose) when this exposure is the substitute check of a pre-keyframe anchor."""
        if late_anchor is None or verified_table_anchor is not None:
            return None
        keys = late_anchor['keys']
        if keys[0] is None or keys[1] is None or int(stamp) < keys[0]:
            return None
        if late_anchor['live']:
            reference = late_anchor['live'].get(stamp)
            return ('live_sample', reference) if reference else None
        return 'anchor_pose', recorded_pose

    if share_frames and table_axes and anchor_ns is not None and late_anchor is None:
        # Reject an unreproducible recorded origin before processing the whole clip.
        from .hevc_frames import stereo_pairs
        pairs_at_anchor, _ = stereo_pairs(packets_path)
        keyed = [pair for pair in pairs_at_anchor if str(pair['device_ns']) == str(anchor_ns)]
        _, left, right = next(decoded_frames.pairs(keyed), (None, None, None))
        if left is None or right is None:
            raise AnchorVerificationError('未能从原片核验桌面板原点')
        try:
            anchor_measurement = recorded_table_pose(left, right)
        except (ValueError, cv2.error) as error:
            raise AnchorVerificationError('未能从原片核验桌面板原点') from error
        verify_recorded_table(anchor_measurement)

    frames = []
    archived=history['frames'] if history else {}
    if history:
        # Establish the stereo keyframe in the existing recording map before
        # processing earlier exposures. Never initialise a second origin.
        with pairs.open(encoding='utf-8-sig') as stream:
            for line in stream:
                pair=json.loads(line)
                anchor=archived.get(str(pair['device_ns']),{}).get('cameraFromWorld')
                if anchor:
                    left=image(derived,pair['image'],fallback)
                    if left is not None and scene.locate(derived,pair,left,fallback,anchor) is not None:
                        break
    if anchor_ns is not None and mode == 'stereo' and scene.anchor is None:
        # Rebuild the fixed keyframe first; never start a second origin for this recording.
        anchor_pair=None
        if frame_source == 'full':
            from .hevc_frames import stereo_pairs, decode_pairs
            keyed, packets = stereo_pairs(packets_path)
            keyed=[p for p in keyed if str(p['device_ns'])==str(anchor_ns)]
            if share_frames:
                for pair, left, right in decoded_frames.pairs(keyed):
                    small = [None if gray is None else cv2.resize(gray, (960, 540), interpolation=cv2.INTER_AREA)
                             for gray in (left, right)]
                    anchor_pair = pair, *small
            else:
                for pair, left, right in decode_pairs(session, keyed, packets, lead_s=float('inf')):
                    anchor_pair=(pair,left,right)
        else:
            with pairs.open(encoding='utf-8-sig') as stream:
                for line in stream:
                    pair=json.loads(line)
                    if str(pair['device_ns'])==str(anchor_ns):
                        anchor_pair=(pair,image(derived,pair['image'],fallback),image(derived,pair['image1'],fallback))
                        break
        if anchor_pair is None or anchor_pair[1] is None or anchor_pair[2] is None:
            raise AnchorVerificationError('原点曝光不在可解码的双目原片中')
        stereo_anchor = scene.locate(derived, anchor_pair[0], anchor_pair[1], fallback, right=anchor_pair[2])
        if stereo_anchor is None:
            raise AnchorVerificationError('原点曝光未通过双目静态特征检查')
    readable=0
    total = None

    def measure(left, right, native):
        tag_left, tag_right = native if native else (left, right)
        table = None
        if table_axes and tag_left is not None and tag_right is not None:
            try:
                table = recorded_table_pose(tag_left, tag_right)
            except (ValueError, cv2.error):
                pass
        # Wrist detection keeps the recorded pixel resolution.
        wrists = locate_wrists(tag_left, cal, layouts, tag_right if layouts else None) if tag_left is not None else {}
        return table, wrists

    check_cancelled = getattr(progress, 'check_cancelled', lambda: None)

    def process(pair, left, right, native=None, measurement=None):
        check_cancelled()
        nonlocal readable, verified_table_anchor
        estimate = None
        measured, wrists = measurement if measurement is not None else measure(left, right, native)
        if left is not None:
            readable+=1
            try:
                if history:
                    estimate=archived.get(str(pair['device_ns']),{}).get('cameraFromWorld')
                    if estimate is None and scene.anchor is not None:
                        estimate=scene.locate(derived,pair,left,fallback,right=right)
                elif table_axes:
                    if right is not None:
                        estimate = measured
                        if estimate is not None:
                            stamp = str(pair['device_ns'])
                            substitute = late_anchor_check(stamp)
                            if substitute is not None:
                                check = verify_recorded_table(estimate, substitute[1])
                                verified_table_anchor = stamp
                                late_anchor['result'] = dict(
                                    status=ANCHOR_BEFORE_KEYFRAME, anchorDeviceNs=str(anchor_ns),
                                    firstKeyframeDeviceNs={f'cam{c}': late_anchor['keys'][c] for c in (0, 1)},
                                    verifiedDeviceNs=stamp, verifiedTimeS=pair['t_s'], reference=substitute[0],
                                    limits=dict(translationMm=TABLE_CHECK_MM, rotationDeg=TABLE_CHECK_DEG),
                                    **(check or {}))
                            elif late_anchor is None and (anchor_ns is None or stamp == str(anchor_ns)):
                                verify_recorded_table(estimate)
                                verified_table_anchor = verified_table_anchor or stamp
                            if scene.anchor is None:
                                scene.locate(derived, pair, left, fallback, anchor_pose=estimate, right=right)
                    if estimate is None and scene.anchor is not None:
                        estimate = scene.locate(derived, pair, left, fallback, right=right)
                elif scene:
                    estimate = stereo_anchor if stereo_anchor and str(pair['device_ns']) == str(anchor_ns) else (
                        scene.locate(derived,pair,left,fallback,right=right))
                elif mode == 'board':
                    lens = cal['reported']['/ego/camera/0/intrinsics']
                    if 'kannala' in lens['distortion_model'].lower():
                        row = table_pose_from_image(left,lens,board,detector)
                        if row:
                            estimate = dict(pose(row['R_camera_from_table'],row['t_camera_from_table_m'],'charuco'),
                                            holdoutRmsPx=row['holdout_rms_px'])
            except AnchorVerificationError:
                raise
            except (cv2.error, KeyError, ValueError):
                estimate = None
        if history and not layouts:
            wrists=archived.get(str(pair['device_ns']),{}).get('wrists',{}).copy()
        for wrist in wrists.values():
            wrist['worldFromWrist']=world_from_wrist(estimate,wrist['cameraFromWrist'])
            for marker in wrist.get('markers',[]):
                marker['worldFromMarker']=world_from_wrist(estimate,marker['cameraFromMarker'])
        frames.append(dict(leftDeviceNs=str(pair['device_ns']),time_s=pair['t_s'],cameraFromWorld=estimate,wrists=wrists))
        if len(frames) == 1 or len(frames) % 25 == 0 or len(frames) == total:
            count = f'{len(frames)} / {total}' if total is not None else str(len(frames))
            progress(f'世界坐标配准 · {count} 帧')
    if frame_source == 'full':
        from .hevc_frames import stereo_pairs, decode_pairs
        full_pairs, packets = stereo_pairs(packets_path, inside)
        total = len(full_pairs)
        use_native = bool(layouts or table_axes)
        items = decoded_frames.pairs(full_pairs) if share_frames else decode_pairs(
            session, full_pairs, packets, native=use_native)
        def prepare_pair(pair, left, right):
            if use_native or share_frames:
                gray = [None if im is None else im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                        for im in (left, right)]
                small = [None if g is None else cv2.resize(g, (960, 540), interpolation=cv2.INTER_AREA) for g in gray]
                return pair, *small, gray if use_native else None
            return pair, left, right, None

        if layouts or table_axes:
            # 2026-11-30: also without the shared decoded-frame cache (a direct rebuild was single-threaded, ~3 fps).
            from collections import deque
            from concurrent.futures import ThreadPoolExecutor

            import threading
            import time as _time
            busy, busy_lock = [0.], threading.Lock()

            def measure_pair(item):
                started = _time.perf_counter()
                args = prepare_pair(*item)
                out = (*args, measure(*args[1:]))
                with busy_lock:
                    busy[0] += _time.perf_counter() - started
                return out

            # Image measurements are independent. Apply the moving-camera
            # reference in exposure order with a bounded number of frames queued.
            wall, waited, count = _time.perf_counter(), 0., 0
            with ThreadPoolExecutor(max_workers=MEASURE_WORKERS, thread_name_prefix='ego-spatial-qc') as workers:
                pending = deque()
                source = iter(items)
                while True:
                    started = _time.perf_counter()
                    item = next(source, None)
                    waited += _time.perf_counter() - started
                    if item is None:
                        break
                    count += 1
                    pending.append(workers.submit(measure_pair, item))
                    if len(pending) == 2 * MEASURE_WORKERS:
                        process(*pending.popleft().result())
                while pending:
                    process(*pending.popleft().result())
            LAST_TIMING.clear()
            LAST_TIMING.update(decodeS=round(waited, 2), measureCpuS=round(busy[0], 2),
                               wallS=round(_time.perf_counter() - wall, 2), exposures=count,
                               workers=MEASURE_WORKERS, sharedFrames=bool(share_frames))
        else:
            for item in items:
                process(*prepare_pair(*item))
    else:
        with pairs.open(encoding='utf-8-sig') as stream:
            for line in stream:
                pair = json.loads(line)
                if not inside(pair['t_s']):
                    continue
                left = image(derived,pair['image'],fallback)
                right=image(derived,pair['image1'],fallback) if (scene is not None or layouts) and abs(float(pair['stereo_delta_ms']))<=5 else None
                process(pair, left, right)
    if frames and not readable:
        raise ValueError('所选录制及匹配的历史归档中都没有可读取的相机画面。')
    if history:
        covered={f['leftDeviceNs'] for f in frames}
        frames.extend(row for ns,row in archived.items() if ns not in covered and inside(row['time_s']))
        frames.sort(key=lambda f:(f['time_s'],int(f['leftDeviceNs'])))
    if table_axes and verified_table_anchor is None:
        raise AnchorVerificationError('未能从原片核验桌面板原点')
    mono_ambiguity = (dict(rule='nearest trusted wrist (stereo_supported / consistent) within %.2f s' % MONO_PRIOR_S,
                           swapped=resolve_mono_ambiguity(frames)) if layouts else None)
    count = sum(f['cameraFromWorld'] is not None for f in frames)
    basis_id = 'recorded-table' if table_axes else 'table-charuco' if mode == 'board' else (
        'cam0-' + str(getattr(scene, 'anchor_ns', 'unknown')))
    out = dict(schema='ego-recording-world-v1',inputs=identity,
               worldId=history['worldId'] if history else session.name + ':' + basis_id,
               convention='p_cam0 = rotation @ p_world + translationM', units='m',
               validFrames=count,totalFrames=len(frames), frames=frames,
               **({'monoAmbiguity': mono_ambiguity} if mono_ambiguity else {}))
    if table_axes:
        out['tableAnchorDeviceNs'] = verified_table_anchor
    if late_anchor is not None:
        out['tableAnchorVerification'] = late_anchor['result']
    if mode == 'camera':
        if not readable:
            raise ValueError('录制没有可读的相机曝光')
        out.update(worldId=None, convention='cam0_at_exposure', readableFrames=readable)
    elif recording_wide and not count:
        raise AnchorVerificationError('整段录制没有可定位的双目曝光')
    if expected_world_id and out['worldId'] != expected_world_id:
        raise ValueError('整段定位与已有录制原点不一致')
    destination.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent,mode='w',encoding='utf8',delete=False) as stream:
        tmp=Path(stream.name)
        try:
            json.dump(out,stream,allow_nan=False,separators=(',',':'))
        except BaseException:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp,destination)
    finally:
        tmp.unlink(missing_ok=True)
    return out
