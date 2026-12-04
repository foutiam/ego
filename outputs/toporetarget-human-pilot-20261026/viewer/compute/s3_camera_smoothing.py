"""S3 (08): bounded smoothing of the recorded per-exposure camera poses (optional 08 output).

DROID-SLAM was not built on this Windows machine; this is the bounded fallback:
camera centres are smoothed with a constant-velocity RTS smoother and rotations
with a local quaternion average (Gaussian, sigma in exposures), and every
correction is clipped to a declared bound so the result stays within the stated
uncertainty of the original registration. The original poses remain the source
evidence; consumers may opt in. Not independent metrology.
"""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[4] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[4] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

VIEWER = Path(__file__).resolve().parents[1]
ROOT = VIEWER.parents[2]
sys.path[:0] = [str(VIEWER / 'compute'), str(ROOT / 'code'), str(ROOT / 'scripts')]
CONFIG = dict(process_accel_mps2=3.0, meas_pos_m=.002, rot_sigma_exposures=2.0,
              max_translation_correction_m=.005, max_rotation_correction_deg=.5)


def rts1(times, z, accel, meas):
    n = len(z)
    x, P = np.array([z[0], 0.]), np.eye(2)
    xs, Ps, xp, Pp, Fs = [], [], [], [], []
    for i in range(n):
        dt = times[i] - times[i - 1] if i else 0.
        F = np.array([[1, dt], [0, 1]])
        Q = accel ** 2 * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
        x, P = F @ x, F @ P @ F.T + Q
        xp.append(x); Pp.append(P); Fs.append(F)
        S = P[0, 0] + meas ** 2
        K = P[:, 0] / S
        x = x + K * (z[i] - x[0])
        P = P - np.outer(K, P[0])
        xs.append(x); Ps.append(P)
    for i in range(n - 2, -1, -1):
        C = Ps[i] @ Fs[i + 1].T @ np.linalg.inv(Pp[i + 1])
        xs[i] = xs[i] + C @ (xs[i + 1] - xp[i + 1])
        Ps[i] = Ps[i] + C @ (Ps[i + 1] - Pp[i + 1]) @ C.T
    return np.array([x[0] for x in xs])


def jitter(centers):
    """Median norm of the second difference (mm per exposure^2), a high-frequency jitter proxy."""
    return float(np.median(np.linalg.norm(np.diff(centers, 2, axis=0), axis=1)) * 1000)


def run(clip, job):
    from s02_seg_source import source_inputs, base_manifest
    src = source_inputs(clip)
    rows = src.rows
    ok = np.array([bool(r['camera'].get('valid')) for r in rows])
    times = np.array([r['time_s'] for r in rows])
    R = np.array([r['camera']['R_cam_from_reference'] if r['camera'].get('valid') else np.eye(3) for r in rows], float)
    t = np.array([r['camera']['t_cam_from_reference_m'] if r['camera'].get('valid') else np.zeros(3) for r in rows], float)
    centers = -np.einsum('nji,nj->ni', R, t)
    idx = np.flatnonzero(ok)
    sm = centers.copy()
    for k in range(3):
        sm[idx, k] = rts1(times[idx], centers[idx, k], CONFIG['process_accel_mps2'], CONFIG['meas_pos_m'])
    corr = sm - centers
    norm = np.linalg.norm(corr, axis=1, keepdims=True)
    clip_t = np.minimum(1., CONFIG['max_translation_correction_m'] / np.maximum(norm, 1e-12))
    sm = centers + corr * clip_t
    rots = Rotation.from_matrix(R[idx])
    q = rots.as_quat()
    q[np.sum(q * q[0], 1) < 0] *= -1
    sigma = CONFIG['rot_sigma_exposures']
    smooth_q = []
    for j in range(len(idx)):
        w = np.exp(-.5 * ((np.arange(len(idx)) - j) / sigma) ** 2)
        w[np.abs(np.arange(len(idx)) - j) > 3 * sigma] = 0
        m = (q * w[:, None]).sum(0)
        smooth_q.append(m / np.linalg.norm(m))
    smooth = Rotation.from_quat(np.array(smooth_q))
    delta = (smooth * rots.inv()).as_rotvec()
    ang = np.linalg.norm(delta, axis=1)
    lim = np.deg2rad(CONFIG['max_rotation_correction_deg'])
    delta *= np.minimum(1., lim / np.maximum(ang, 1e-12))[:, None]
    Rs = R.copy()
    Rs[idx] = (Rotation.from_rotvec(delta) * rots).as_matrix()
    ts = -np.einsum('nij,nj->ni', Rs, sm)
    frames = []
    for i, r in enumerate(rows):
        if not ok[i]:
            frames.append(dict(index=i, time_s=float(times[i]), valid=False))
            continue
        frames.append(dict(index=i, time_s=float(times[i]), valid=True, R_cam_from_reference=Rs[i].tolist(),
                           t_cam_from_reference_m=ts[i].tolist(), camera_centre_reference_m=sm[i].tolist(),
                           translation_correction_m=float(np.linalg.norm(sm[i] - centers[i])),
                           rotation_correction_deg=float(np.degrees(np.linalg.norm(delta[np.searchsorted(idx, i)])))))
    stats = dict(validExposures=int(ok.sum()),
                 jitterBeforeMmPerExposure2=jitter(centers[idx]), jitterAfterMmPerExposure2=jitter(sm[idx]),
                 meanStepBeforeMm=float(np.median(np.linalg.norm(np.diff(centers[idx], axis=0), axis=1)) * 1000),
                 meanStepAfterMm=float(np.median(np.linalg.norm(np.diff(sm[idx], axis=0), axis=1)) * 1000),
                 pathLengthBeforeM=float(np.linalg.norm(np.diff(centers[idx], axis=0), axis=1).sum()),
                 pathLengthAfterM=float(np.linalg.norm(np.diff(sm[idx], axis=0), axis=1).sum()),
                 envelopeM=float(np.linalg.norm(np.ptp(centers[idx], 0))),
                 maxTranslationCorrectionM=float(max(f.get('translation_correction_m', 0) for f in frames)),
                 maxRotationCorrectionDeg=float(max(f.get('rotation_correction_deg', 0) for f in frames)))
    from s02_seg_source import result_dir
    parent = result_dir(clip)
    out = parent / 'versions' / f'{job}-s3-08-camera-smoothing'
    out.mkdir(parents=True)
    payload = dict(schema='ego-08-camera-smoothing-v1', owner='08', clip=clip, frame='reference', units='m',
                   method='bounded RTS centre + Gaussian quaternion average (DROID-SLAM not built locally)',
                   config=CONFIG, stats=stats, frames=frames, originalPosesUnchanged=True,
                   semantics='optional smoothed camera poses; corrections bounded; not independent metrology')
    path = out / 'camera-smoothing.json'
    path.write_text(json.dumps(payload), encoding='utf8')
    pointer = dict(schema='ego-08-camera-smoothing-index-v1', status='complete', owner='08', clip=clip, jobId=job,
                   methodId='scene_camera_smoothing_s3', outputHz=30, deliverySha256=base_manifest(clip).get('deliverySha256'),
                   samplingIdentitySha256=src.sampling_identity, cameraSmoothingUrl=_data_root.rel(path.resolve(), VIEWER.parent.resolve()).as_posix(),
                   cameraSmoothingSha256=hashlib.sha256(path.read_bytes()).hexdigest(), optional=True, stats=stats)
    tmp = parent / 'manifest-08-camera-smoothing.json.tmp'
    tmp.write_text(json.dumps(pointer), encoding='utf8')
    os.replace(tmp, parent / 'manifest-08-camera-smoothing.json')
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clips', nargs='+', required=True)
    parser.add_argument('--job-id', required=True)
    args = parser.parse_args()
    for clip in args.clips:
        print(json.dumps(dict(clip=clip, **run(clip, args.job_id))), flush=True)


if __name__ == '__main__':
    main()
