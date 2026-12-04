"""Optional source-bound stereo point-cloud hypotheses for V7.

A checked correspondence is not ground truth. Returned poses remain conditional
until image, identity, timing and motion checks have independently passed.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares

from generic_cup_estimator import unit


class StereoCloud:
    def __init__(self, model, image_size):
        self.model = model
        self.size = tuple(image_size)
        cams = model.cams
        K = [np.asarray(c.K, dtype=float).reshape(3, 3) for c in cams]
        D = [np.asarray(c.D, dtype=float) for c in cams]
        R0, R1, P0, P1, self.Q, _, _ = cv2.stereoRectify(
            K[0], None, K[1], None, self.size, model.r10, model.t10,
            flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
        self.R0 = R0
        self.maps = [cv2.fisheye.initUndistortRectifyMap(
            K[i], D[i], R, P, self.size, cv2.CV_32FC1)
            for i, (R, P) in enumerate(((R0, P0), (R1, P1)))]
        # The extrinsics determine the sign; never infer it from camera names.
        self.sign = -1 if P1[0, 3] > 0 else 1
        n = 160
        def matcher(minimum):
            return cv2.StereoSGBM_create(
                minDisparity=minimum, numDisparities=n, blockSize=5,
                P1=200, P2=800, disp12MaxDiff=1, uniquenessRatio=12,
                speckleWindowSize=60, speckleRange=2,
                mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        self.left = matcher(-n if self.sign < 0 else 0)
        self.right = matcher(0 if self.sign < 0 else -n)

    def reconstruct(self, eyes, camera):
        if len(eyes) != 2 or not camera.get('valid'):
            return None, {'reason': 'camera_or_stereo_unavailable'}
        eyes = sorted(eyes, key=lambda e: e['eye'])
        if [e['eye'] for e in eyes] != [0, 1] or not all(e.get('valid') for e in eyes):
            return None, {'reason': 'mask_or_stereo_unavailable'}
        if abs(int(eyes[0]['device_ns'])-int(eyes[1]['device_ns'])) > 5_000_000:
            return None, {'reason': 'stereo_time_difference'}
        images, masks = [], []
        for i, eye in enumerate(eyes):
            image = cv2.imread(str(eye['source_image']))
            mask = cv2.imread(str(eye['mask_path']), cv2.IMREAD_GRAYSCALE)
            if image is None or mask is None or image.shape[:2] != mask.shape:
                return None, {'reason': 'missing_source_or_mask'}
            images.append(cv2.remap(image, *self.maps[i], cv2.INTER_LINEAR))
            masks.append(cv2.remap(mask, *self.maps[i], cv2.INTER_NEAREST) > 0)
        gray = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in images]
        dl = self.left.compute(*gray).astype(np.float32)/16.
        dr = self.right.compute(gray[1], gray[0]).astype(np.float32)/16.
        yy, xx = np.indices(dl.shape)
        xr = np.rint(xx-dl).astype(np.int32)
        valid = (xr >= 0) & (xr < dl.shape[1]) & (dl*self.sign > 0)
        xr = np.clip(xr, 0, dl.shape[1]-1)
        valid &= masks[0] & masks[1][yy, xr] & (np.abs(dl+dr[yy, xr]) <= 1.)
        points = cv2.reprojectImageTo3D(dl, self.Q)
        valid &= np.isfinite(points).all(axis=2) & (points[:,:,2] > .15) & (points[:,:,2] < 1.5)
        original = points[valid] @ self.R0
        R = np.asarray(camera['R_cam_from_reference'], float)
        t = np.asarray(camera['t_cam_from_reference_m'], float)
        world = (original-t) @ R
        result = {'point_count': len(world), 'left_mask_pixels': int(masks[0].sum()),
                  'device_delta_ms': abs(int(eyes[0]['device_ns'])-int(eyes[1]['device_ns']))/1e6,
                  'coordinate_system': 'recording_reference', 'inferred_correspondence': True}
        if len(world) < 60:
            result['reason'] = 'too_few_consistent_points'
            return None, result
        return world, result


def fit_cup(points, model, seed):
    """Bounded cone-side proposal; not a verified measured pose."""
    pts = np.asarray(points, float)
    center, axis = seed
    center, axis = np.asarray(center,float), unit(axis)
    # Keep local points to prevent an attached support or distractor selecting
    # a remote object; preserve a held-out sample for an independent fit score.
    pts = pts[np.linalg.norm(pts-center, axis=1) <= .13]
    if len(pts) < 60:
        return None, {'reason': 'too_few_local_points'}
    sample = pts[np.linspace(0, len(pts)-1, min(len(pts), 480)).astype(int)]
    held = sample[::3]
    train = sample[np.arange(len(sample)) % 3 != 0]
    basis = unit(np.cross(axis, np.eye(3)[np.argmin(abs(axis))]))
    other = np.cross(axis, basis)
    def unpack(x):
        return center+x[:3], unit(axis+basis*x[3]+other*x[4])
    def distance(x, points):
        c, a = unpack(x)
        delta=points-c
        z=delta@a
        radial=np.linalg.norm(delta-z[:,None]*a, axis=1)
        frac=np.clip((z/model.height)+.5, 0., 1.)
        radius=model.rb+frac*(model.rt-model.rb)
        return np.hypot(radial-radius, np.maximum(0., np.abs(z)-model.height*.5))
    def residual(x):
        # The surface is incomplete and the mask may include the support.
        # Robust loss limits, rather than conceals, those outliers.
        return np.r_[distance(x,train)/.01, x[:3]/.06, x[3:]/.8]
    cap=np.array([.08,.08,.08,.45,.45])
    fit=least_squares(residual,np.zeros(5),bounds=(-cap,cap),loss='soft_l1',
                      max_nfev=35,x_scale=cap)
    q=unpack(fit.x);dist=distance(fit.x,held)
    median=float(np.median(dist)); inlier=float(np.mean(dist < .012))
    report={'local_points':len(pts), 'heldout_points':len(held),
            'heldout_surface_median_mm':1000*median, 'heldout_within_12mm':inlier,
            'seed_shift_mm':float(1000*np.linalg.norm(q[0]-center)),
            'conditional':True, 'model':'fixed_tapered_cup_side'}
    if not fit.success or median > .015 or inlier < .60:
        report['reason']='insufficient_heldout_surface_support'
        return None, report
    return q, report
