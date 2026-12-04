"""Fit visible cup side/base edges; hidden rim pixels never enter the objective."""
from __future__ import annotations
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'code'))
from ego_capture import hand_openxr_tracking as tracking
from depth_vla.cup_reconstruction import basis_from_normal, frustum_points

OUT = _data_root.data_workspace()/'outputs/cup-occlusion-correction-20261017/visible-contour-v2'
SESSION = _data_root.data_workspace()/'outputs/capture-station/sessions/20261012-013914-8e4a7f'
SOURCE = _data_root.data_workspace()/'outputs/cup-stereo-retarget-20261016/source-keyframes-v2.json'

# Row intervals select visible outer silhouette portions, excluding hand-cut edges.
# Left/right X coordinates come from the selected white-body component, not guesses.
VISIBLE_RANGES = {
    1: [
        {'left':range(266,291,4),'right':range(254,275,4),
         'base_left':range(294,303,2),'base_right':range(278,303,2)},
        {'left':range(293,318,4),'right':range(285,310,4),
         'base_left':range(325,334,2),'base_right':range(313,334,2)},
    ],
    2: [
        {'left':range(430,449,3),'right':range(424,445,3),
         'base_left':range(452,461,2),'base_right':range(448,461,2)},
        {'left':range(467,486,3),'right':range(461,482,3),
         'base_left':range(489,497,2),'base_right':range(485,497,2)},
    ],
}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def closest(points, curve, closed=True):
    a = curve if closed else curve[:-1]
    b = np.roll(curve, -1, axis=0) if closed else curve[1:]
    delta = b-a
    s = np.clip(np.einsum('nsi,si->ns', points[:, None]-a, delta)/np.maximum((delta*delta).sum(1), 1e-12), 0, 1)
    projected = a+s[:, :, None]*delta
    distances = ((points[:, None]-projected)**2).sum(2)
    return projected[np.arange(len(points)), distances.argmin(1)]


def axis_from_parameters(parameters):
    theta, phi = parameters[3:]
    return np.array([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)])


def project(points, stereo, view):
    return tracking.project_points(points if view == 0 else stereo.to_cam1(points), stereo.camera0 if view == 0 else stereo.camera1)


def fit_frame(frame, stereo, frame_index, rng):
    images = [cv2.imread(str(SESSION/'derived'/frame['source_frame'][key])) for key in ('image','image1')]
    points = []
    for view, image in enumerate(images):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0,0,130), (180,135,255))
        x0,y0,x1,y1 = frame['assistant_image_seeds']['boxes'][view]
        region = np.zeros(mask.shape,np.uint8)
        region[y0:y1+10,x0-40:x1+10] = mask[y0:y1+10,x0-40:x1+10]
        count, labels, stats, centres = cv2.connectedComponentsWithStats(region)
        seed = np.array(frame['assistant_image_seeds']['white'][view])
        candidates = [i for i in range(1,count) if stats[i,cv2.CC_STAT_AREA]>80]
        component = min(candidates,key=lambda i:np.linalg.norm(centres[i]-seed))
        selected = labels==component
        picked = {'side':[],'base':[]}
        for name, rows in VISIBLE_RANGES[frame_index][view].items():
            for y in rows:
                xx = np.flatnonzero(selected[y])
                if not len(xx):continue
                x = xx.min() if 'left' in name else xx.max()
                picked['base' if 'base' in name else 'side'].append([x,y])
        points.append({name:np.array(values,float) for name,values in picked.items()})
    # A visible-base centroid is only an initializer, never a correspondence residual.
    means = [p['base'].mean(0) for p in points]
    tri = tracking.triangulate_landmarks([means[0]], [means[1]], stereo, ['visible_base_initializer'])
    base_initial = np.array(tri.points_cam0_m[0])
    dimensions = read(ROOT/'configs/cup-measurements-20261016.json')['cup']
    height = dimensions['height_m']
    hull_local = frustum_points(dimensions['top_outer_diameter_m']/2, dimensions['bottom_outer_diameter_m']/2, height, 64)
    theta = np.arange(160)*2*np.pi/160
    base_local = np.column_stack([dimensions['bottom_outer_diameter_m']/2*np.cos(theta),
                                  dimensions['bottom_outer_diameter_m']/2*np.sin(theta), np.full(160, -height/2)])
    def curves(q, view):
        rotation = basis_from_normal(axis_from_parameters(q))
        surface = hull_local@rotation.T+q[:3]
        projected = project(surface, stereo, view)
        hull = projected[ConvexHull(projected).vertices]
        base = project(base_local@rotation.T+q[:3], stereo, view)
        return hull, base
    def residual(q, observations=points):
        values = []
        for view, observation in enumerate(observations):
            hull, base = curves(q, view)
            values.extend((observation['side']-closest(observation['side'], hull)).ravel())
            values.extend((observation['base']-closest(observation['base'], base)).ravel())
        return np.array(values)
    low = [base_initial[0]-.15, base_initial[1]-.15, max(.15,base_initial[2]-.22), .001, -np.pi]
    high = [base_initial[0]+.15, base_initial[1]+.15, base_initial[2]+.22, np.pi-.001, np.pi]
    candidates = []
    for inclination in (50,100,140,170):
        for azimuth in (-150,-90,-30,30,90,150):
            angles = np.radians([inclination,azimuth])
            n = axis_from_parameters([0,0,0,*angles])
            q = np.r_[base_initial+n*height/2, angles]
            solved = least_squares(residual, q, bounds=(low,high), loss='soft_l1', f_scale=1., max_nfev=140, diff_step=2e-4)
            candidates.append(solved)
    best = min(candidates, key=lambda f:np.mean(residual(f.x)**2))
    per_point = []
    for view, observation in enumerate(points):
        hull, base = curves(best.x, view)
        per_point.extend(np.linalg.norm(observation['side']-closest(observation['side'],hull),axis=1))
        per_point.extend(np.linalg.norm(observation['base']-closest(observation['base'],base),axis=1))
    # Pixel perturbations describe this fitted annotation set, not calibrated confidence.
    perturbations = []
    for _ in range(8):
        noisy = [{name:array+rng.normal(0,.8,array.shape) for name,array in p.items()} for p in points]
        fit = least_squares(lambda q:residual(q,noisy), best.x, bounds=(low,high), loss='soft_l1', f_scale=1., max_nfev=80, diff_step=2e-4)
        perturbations.append({'centre_cam0_m':fit.x[:3].tolist(),'axis_cam0':axis_from_parameters(fit.x).tolist()})
    result = {'source_frame':frame['source_frame'],'hidden_rim_has_pixel_constraint':False,
              'observation_type':'white-body-component-boundary-in-assistant-selected-visible-side-and-base-row-ranges',
              'cup_dimensions_source':'user-measured size prior; not independent shape recovery',
              'annotations':[{k:v.tolist() for k,v in p.items()} for p in points],
              'centre_cam0_m':best.x[:3].tolist(),'axis_cam0':axis_from_parameters(best.x).tolist(),
              'visible_edge_rms_px':float(np.sqrt(np.mean(np.square(per_point)))),
              'visible_edge_max_px':float(np.max(per_point)),
              'candidate_count':len(candidates),'perturbation_sigma_px':.8,
              'perturbation_results_not_confidence_intervals':perturbations,
              'previous_centre_cam0_m':frame['object_estimate']['centre_cam0_m'],
              'previous_axis_cam0':frame['object_estimate']['axis_cam0'],
              'pose_status':'CANDIDATE_AWAITING_USER_VISUAL_REVIEW',
              'eligible_for_robot_mapping_or_training':False,'global_pose_validated':False}
    print(json.dumps({k:result[k] for k in ('centre_cam0_m','axis_cam0','visible_edge_rms_px','visible_edge_max_px')}),flush=True)
    panels = []
    for view, image in enumerate(images):
        original = image.copy();corrected = image.copy()
        hull, base = curves(best.x, view)
        for name, curve in [('side',hull),('base',base)]:
            observed = points[view][name]
            fitted = closest(observed,curve)
            # Draw the fitted curve only in locally annotated visible edge neighborhoods.
            for p, q in zip(observed, fitted):
                cv2.circle(corrected, tuple(np.round(p).astype(int)), 1, (70,255,95), -1)
                cv2.circle(corrected, tuple(np.round(q).astype(int)), 1, (255,215,40), -1)
            for j in range(len(curve)):
                a,b = curve[j],curve[(j+1)%len(curve)]
                samples = np.linspace(a,b,max(3,int(np.linalg.norm(b-a)*2)))
                keep = np.min(np.linalg.norm(samples[:,None]-observed[None,:],axis=2),axis=1)<4
                for u,v,valid in zip(samples[:-1],samples[1:],keep[:-1]&keep[1:]):
                    if valid:cv2.line(corrected,tuple(np.round(u).astype(int)),tuple(np.round(v).astype(int)),(255,215,40),1,cv2.LINE_AA)
        all_points = np.concatenate(list(points[view].values()))
        centre = (all_points.min(0)+all_points.max(0))/2
        x = int(np.clip(centre[0]-75,0,image.shape[1]-150));y=int(np.clip(centre[1]-100,0,image.shape[0]-170))
        row = np.concatenate([cv2.resize(a[y:y+170,x:x+150],(525,595)) for a in (original,corrected)],axis=1)
        panels.append(row)
    canvas = np.full((1370,1100,3),20,np.uint8)
    def text(value, xy, size=.6, color=(235,235,235)):
        cv2.putText(canvas,value,xy,cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
    t=frame['source_frame']['t_s']
    text(f'CORRECTED CANDIDATE | source {t:.3f}s | original LEFT / new visible-edge fit RIGHT',(20,30),.64)
    text('Cup mouth faces palm: no rim seed, no visible rim ellipse, no rim residual.',(20,65),.6,(0,215,255))
    canvas[95:690,25:1075]=panels[0];canvas[710:1305,25:1075]=panels[1]
    text('CAM0',(35,120),.6);text('CAM1',(35,735),.6)
    text(f'Green: visible edge annotations | cyan: fitted edges | stereo edge RMS {result["visible_edge_rms_px"]:.2f}px',(20,1338),.55)
    text('Candidate only. Hidden mouth / full pose unverified. Not sent to simulator or training.',(20,1365),.56,(0,215,255))
    cv2.imwrite(str(OUT/f'corrected-{t:.3f}.png'),canvas)
    return result


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    if (OUT/'corrected-candidates.json').exists():raise FileExistsError('Preserve completed correction candidates')
    source = read(SOURCE); calibration = read(SESSION/'calibration.json')
    cameras = [tracking.FisheyeCamera.from_intrinsics(f'/ego/camera/{i}/intrinsics', calibration['reported'][f'/ego/camera/{i}/intrinsics'],scale=.5) for i in (0,1)]
    stereo = tracking.StereoGeometry.from_device_transform(*cameras,calibration['reported_transforms']['/ego/camera/1/extrinsics'])
    result = {'source_sha256':sha(SOURCE),'new_physics_steps':0,'new_training_updates':0,
              'hidden_rim_observation_used':False,'operator_verified_annotations':False,
              'source_reference_replaced':False,'candidates':[]}
    rng=np.random.default_rng(172610)
    for index in VISIBLE_RANGES:
        result['candidates'].append(fit_frame(source['keyframes'][index],stereo,index,rng))
        (OUT/'in-progress.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    assert sha(SOURCE)==result['source_sha256']
    result['artifacts_sha256']={p.name:sha(p) for p in OUT.glob('corrected-*.png')}
    result['script_sha256']=sha(Path(__file__))
    (OUT/'corrected-candidates.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
