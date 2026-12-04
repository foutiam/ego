"""Head-stereo calibration consistency measured on the table ChArUco board of a recording (01 annotation stereoQuality).

Every metric is in the identity-rectified pinhole grid that the delivered board pose uses (world_frame /
ego_head_world.rectified_view: native resolution, the device-reported K, fisheye distortion removed), so pixel
values compare directly with the delivered reprojection_rms_px.

Per sampled stereo exposure that sees the board in both eyes:
  perEye      monocular board PnP (IPPE + iterative refine) per camera, RMS reprojection of that eye's corners;
  joint       the delivered two-eye fit (ego_head_world.estimate -> exo_stereo_world.stereo_pose with the
              device-reported cam0<-cam1 extrinsics), RMS over both eyes, and split per eye;
  epipolar    RMS point-to-epipolar-line distance of the common corners (device extrinsics);
  square      triangulated common corners fitted to the board model with a free scale: relative error of the
              board square vs the declared one (scale - 1).
A low perEye with a high joint / epipolar value means the two eyes disagree (extrinsics or intrinsics), not that
corner detection is noisy. Display / annotation only: no port reads it, it is excluded from deliverySha256.
"""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

SCHEMA = 'ego-01-stereo-quality-v1'
VERSION = 1
MAX_FRAMES = 40
MIN_CORNERS = 8
MEASURE_MAX_PX = 8.   # the delivered fit rejects > 3 px; the measurement keeps worse frames so they are counted


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def stereo_views(calibration, sizes):
    """(native lenses, rectified pinhole profile, rectification maps) for the recorded image sizes, as world_frame
    builds them for the delivered table pose."""
    from . import ego_head_world as head
    profile = head.device_profile(calibration['reported'], calibration['reported_transforms'], {})
    native, dewarped, maps = {}, {}, {}
    for eye, (height, width) in zip(('eye_a', 'eye_b'), sizes, strict=True):
        lens = profile[eye]
        w, h = lens['image_size']
        if abs(width / w - height / h) > .002:
            raise ValueError('录制图像分辨率与标定不匹配')
        K = np.diag([width / w, height / h, 1.]) @ np.asarray(lens['K'])
        native[eye] = dict(lens, image_size=[width, height], K=K.tolist())
        maps[eye], dewarped[eye] = head.rectified_view(native[eye])
    return native, dict(profile, **dewarped), maps


def board_object_points(square_mm, ids):
    from .exo_calibration import _board
    return np.asarray(_board(square_mm).getChessboardCorners(), float)[np.asarray(ids, int)]


def monocular_rms(obj, pixels, K):
    """RMS reprojection (px) of a planar board PnP in a distortion-free view."""
    obj, pixels, K = np.asarray(obj, float), np.asarray(pixels, float).reshape(-1, 2), np.asarray(K, float)
    ok, rvec, tvec = cv2.solvePnP(obj, pixels, K, None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise ValueError('单目标定板位姿求解失败')
    ok, rvec, tvec = cv2.solvePnP(obj, pixels, K, None, rvec, tvec, useExtrinsicGuess=True,
                                  flags=cv2.SOLVEPNP_ITERATIVE)
    projected = cv2.projectPoints(obj, rvec, tvec, K, None)[0].reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum((projected - pixels) ** 2, axis=1))))


def epipolar_rms(a, b, profile):
    """RMS distance (px) of each common corner to the epipolar line of its partner, both directions."""
    T = np.asarray(profile['T_b_from_a'], float)
    R, t = T[:3, :3], T[:3, 3]
    Ka, Kb = np.asarray(profile['eye_a']['K'], float), np.asarray(profile['eye_b']['K'], float)
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    F = np.linalg.inv(Kb).T @ tx @ R @ np.linalg.inv(Ka)
    ha = np.c_[np.asarray(a, float), np.ones(len(a))]
    hb = np.c_[np.asarray(b, float), np.ones(len(b))]
    lines_b, lines_a = ha @ F.T, hb @ F
    d_b = np.abs(np.sum(lines_b * hb, axis=1)) / np.hypot(lines_b[:, 0], lines_b[:, 1])
    d_a = np.abs(np.sum(lines_a * ha, axis=1)) / np.hypot(lines_a[:, 0], lines_a[:, 1])
    return float(np.sqrt(np.mean(np.r_[d_a, d_b] ** 2)))


def frame_quality(left, right, calibration, square_mm, views=None):
    """Metrics of one native stereo exposure (gray or BGR); None when the board is not in both eyes."""
    from . import ego_head_world as head, exo_stereo_world as stereo
    from .hand_openxr_tracking import fit_rigid_transform
    grays = [im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (left, right)]
    native, profile, maps = views or stereo_views(calibration, [g.shape for g in grays])
    eyes = ('eye_a', 'eye_b')
    observations = [head.observe_board(gray, maps[eye], profile[eye], square_mm, preview_due=False,
                                       native_lens=native[eye])[0] for eye, gray in zip(eyes, grays)]
    row = dict(corners=[len(o['board']) for o in observations])
    if min(row['corners']) < MIN_CORNERS:
        return None
    for name, eye, obs in zip(('cam0', 'cam1'), eyes, observations):
        ids = sorted(obs['board'])
        row[name] = monocular_rms(board_object_points(square_mm, ids), [obs['board'][i] for i in ids],
                                  profile[eye]['K'])
    try:
        obj, a, b = stereo.board_points(observations, square_mm)
    except ValueError:
        return row
    row['commonCorners'] = len(obj)
    row['epipolar'] = epipolar_rms(a, b, profile)
    xyz, row['triangulation'] = stereo.triangulate(a, b, profile)
    row['squareScale'] = fit_rigid_transform(obj, xyz, with_scale=True)[2]
    fitted = {}

    def solve(obj, a, b, profile, max_px, **options):
        camera_from_board, quality = stereo.stereo_pose(obj, a, b, profile, max_px, **options)
        fitted.update(T=np.asarray(camera_from_board), obj=obj, a=a, b=b)
        return camera_from_board, quality
    try:
        fit = head.estimate(observations, profile, square_mm, MEASURE_MAX_PX, solve=solve, reject_outliers=True)
    except (ValueError, cv2.error, np.linalg.LinAlgError):
        return row
    row['joint'] = float(fit['quality']['reprojection_rms_px'])
    T, Tba = fitted['T'], np.asarray(profile['T_b_from_a'])
    points = np.asarray(fitted['obj']) @ T[:3, :3].T + T[:3, 3]
    for name, eye, pts, observed in (('jointCam0', 'eye_a', points, fitted['a']),
                                     ('jointCam1', 'eye_b', points @ Tba[:3, :3].T + Tba[:3, 3], fitted['b'])):
        residual = stereo.project(pts, profile[eye]) - np.asarray(observed)
        row[name] = float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))
    return row


def _stats(values, *, p10=False):
    values = [v for v in values if v is not None and np.isfinite(v)]
    if not values:
        return None
    out = dict(median=round(float(np.median(values)), 4), p90=round(float(np.percentile(values, 90)), 4),
               n=len(values))
    if p10:
        out['p10'] = round(float(np.percentile(values, 10)), 4)
    return out


def declared_square_mm(session):
    session = Path(session)
    meta = json.loads((session / 'metadata.json').read_text(encoding='utf-8-sig'))
    square = (meta.get('recording_world') or {}).get('square_mm')
    if square is None:
        world = session / 'derived/world-recording.json'
        if world.is_file():
            square = (json.loads(world.read_text(encoding='utf-8')).get('inputs') or {}).get('squareMm')
    return float(square) if square else None


def sample_pairs(session, window=None, max_frames=MAX_FRAMES):
    """Evenly spaced stereo pairs (left exposure + partner within 5 ms) at/after both first keyframes."""
    from .hevc_frames import packet_index, stereo_pairs
    from .world_frame import first_keyframes
    index = packet_index(session)
    if index is None:
        return None, None, None
    pairs, packets = stereo_pairs(index, tuple(window) if window else None)
    keys = first_keyframes(session) or {0: None, 1: None}
    usable = [p for p in pairs if p['right_device_ns']
              and (keys[0] is None or p['device_ns'] >= keys[0]) and (keys[1] is None or p['right_device_ns'] >= keys[1])]
    if len(usable) > max_frames:
        usable = [usable[i] for i in np.linspace(0, len(usable) - 1, max_frames).round().astype(int)]
    return usable, packets, index


def stereo_quality(session, *, window=None, max_frames=MAX_FRAMES, square_mm=None, frames=None):
    """The stereoQuality block for a recording (window=(start_s, end_s) limits it to a segment); None when the
    recording has no packet index, no declared board square or no exposure that shows the board in both eyes.
    frames: optional iterable of (pair, left, right) replacing the decoder (tests)."""
    session = Path(session)
    square_mm = square_mm or declared_square_mm(session)
    if not square_mm:
        return None
    calibration = json.loads((session / 'calibration.json').read_text(encoding='utf-8-sig'))
    # The recording's bound head-stereo profile replaces the device-reported intrinsics / extrinsics when it has one.
    from .head_stereo_profiles import effective_calibration, identity as head_stereo_identity
    calibration, head_stereo = effective_calibration(calibration, session.name)
    head_id = head_stereo_identity(head_stereo)
    index = None
    if frames is None:
        from .hevc_frames import decode_pairs
        pairs, packets, index = sample_pairs(session, window, max_frames)
        if not pairs:
            return None
        frames = decode_pairs(session, pairs, packets, native=True)
    rows, sampled, views = [], 0, None
    for pair, left, right in frames:
        sampled += 1
        if left is None or right is None:
            continue
        if views is None:
            views = stereo_views(calibration, [im.shape[:2] for im in (left, right)])
        try:
            row = frame_quality(left, right, calibration, square_mm, views)
        except (ValueError, cv2.error, np.linalg.LinAlgError):
            row = None
        if row is not None:
            rows.append(dict(row, deviceNs=str(pair['device_ns']), time_s=round(float(pair['t_s']), 4)))
    if not rows:
        return None
    pick = lambda key: [r.get(key) for r in rows]
    scale = _stats([s - 1 for s in pick('squareScale') if s is not None], p10=True)
    block = dict(
        schema=SCHEMA,
        method=dict(name='board_per_eye_pnp_vs_stereo_joint', version=VERSION,
                    pixelGrid='identity-rectified pinhole at native resolution (device-reported K, fisheye removed)',
                    extrinsics=(f"head-stereo profile {head_id['serial']} v{head_id['version']} cam0<-cam1"
                                if head_id else 'device-reported cam0<-cam1'), perEye='solvePnP IPPE + iterative, all corners of the eye',
                    joint='ego_head_world.estimate / exo_stereo_world.stereo_pose (delivered table-pose fit), '
                          f'max {MEASURE_MAX_PX} px', square='similarity fit of triangulated common corners'),
        squareMm=square_mm, framesSampled=sampled, framesUsed=len(rows),
        framesJoint=sum(r.get('joint') is not None for r in rows),
        perEyeReprojectionPx=dict(cam0=_stats(pick('cam0')), cam1=_stats(pick('cam1'))),
        jointReprojectionPx=_stats(pick('joint')),
        jointPerEyeReprojectionPx=dict(cam0=_stats(pick('jointCam0')), cam1=_stats(pick('jointCam1'))),
        epipolarRmsPx=_stats(pick('epipolar')),
        triangulationRmsPx=_stats(pick('triangulation')),
        squareRelativeError=scale,
        triangulatedSquareMm=round(square_mm * (1 + scale['median']), 3) if scale else None,
        cornersPerEye=dict(cam0=int(np.median([r['corners'][0] for r in rows])),
                           cam1=int(np.median([r['corners'][1] for r in rows]))),
        note='perEye ~ corner noise; joint / epipolar above perEye = the two eyes disagree under the device '
             'calibration (extrinsics/intrinsics); squareRelativeError = stereo metric scale bias. '
             'Display / annotation only; excluded from deliverySha256 and every port fingerprint.',
        inputs=dict(recordingId=session.name, calibrationSha256=_sha(session / 'calibration.json'),
                    packetsSha256=_sha(index) if index else None,
                    window=[float(w) for w in window] if window else None,
                    implementationSha256=_sha(Path(__file__))))
    if head_id:
        block['inputs']['headStereoProfile'] = head_id
    block['sha256'] = hashlib.sha256(json.dumps(block, sort_keys=True, separators=(',', ':'),
                                                allow_nan=False).encode()).hexdigest()
    return block


def delivery_stereo_quality(manifest, session, **options):
    """stereoQuality of one delivery: the segment interval [startS, endS) of its recording."""
    if manifest.get('startS') is None or manifest.get('endS') is None:
        return None
    return stereo_quality(session, window=(float(manifest['startS']), float(manifest['endS'])), **options)


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Measure stereoQuality of a recording (writes only --out).')
    parser.add_argument('session')
    parser.add_argument('--out', required=True)
    parser.add_argument('--max-frames', type=int, default=MAX_FRAMES)
    parser.add_argument('--window', type=float, nargs=2)
    args = parser.parse_args()
    block = stereo_quality(args.session, window=args.window, max_frames=args.max_frames)
    Path(args.out).write_text(json.dumps(block, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps({k: block.get(k) for k in ('framesUsed', 'perEyeReprojectionPx', 'jointReprojectionPx',
                                                'epipolarRmsPx', 'squareRelativeError')} if block else None, indent=1))


if __name__ == '__main__':
    main()
