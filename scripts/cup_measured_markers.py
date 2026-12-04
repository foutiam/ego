"""Apply measured black-square lengths to joint stereo marker pose diagnostics."""
import sys as _sys_dr; from pathlib import Path as _Path_dr  # data_root (mirror layout, 2026-12-02)
_sys_dr.path.insert(0, str(_Path_dr(__file__).resolve().parents[1] / 'scripts')) if str(_Path_dr(__file__).resolve().parents[1] / 'scripts') not in _sys_dr.path else None
import data_root as _data_root  # noqa: E402
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares,linear_sum_assignment
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from ego_capture.hand_openxr_tracking import project_points,undistort_to_normalized
from depth_vla.resident_queue import atomic_write_json
spec=importlib.util.spec_from_file_location('source',ROOT/'code/ego_capture/tools/openxr_stereo_tracking_experiment.py')
source=importlib.util.module_from_spec(spec);spec.loader.exec_module(source)
OUT=_data_root.data_workspace()/'outputs/cup-stereo-retarget-20261016'
SESSION=_data_root.data_workspace()/'outputs/capture-station/sessions/20261012-013914-8e4a7f'


def fit_pair(corners0,corners1,length,stereo):
 points=np.array([[-1.,1.,0.],[1.,1.,0.],[1.,-1.,0.],[-1.,-1.,0.]])*length/2
 rays=undistort_to_normalized(corners0,stereo.camera0)
 solutions=cv2.solvePnPGeneric(points,rays,np.eye(3),None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
 fits=[]
 for rotation,translation in zip(solutions[1],solutions[2]):
  initial=np.r_[rotation.ravel(),translation.ravel()]
  if initial[-1]<=.02:continue
  def residual(q):
   p=points@Rotation.from_rotvec(q[:3]).as_matrix().T+q[3:]
   other=stereo.to_cam1(p)
   if np.min(p[:,2])<=.001 or np.min(other[:,2])<=.001:return np.full(16,1e5)
   return np.r_[(project_points(p,stereo.camera0)-corners0).ravel(),(project_points(other,stereo.camera1)-corners1).ravel()]
  result=least_squares(residual,initial,max_nfev=80,loss='linear',ftol=1e-8,xtol=1e-8,gtol=1e-8)
  fits.append({'rotation_vector_cam0':result.x[:3].tolist(),'translation_cam0_m':result.x[3:].tolist(),
   'rms_pixel_coordinate_residual':float(np.sqrt(np.mean(result.fun**2))),
   'max_corner_error_px':float(np.max(np.linalg.norm(result.fun.reshape(-1,2),axis=1)))})
 return min(fits,key=lambda r:r['rms_pixel_coordinate_residual']) if fits else None


def main():
 path=OUT/'measured-marker-poses.json'
 if path.exists():raise FileExistsError('Preserve measured-size marker diagnostics')
 measurement=json.loads((ROOT/'configs/cup-measurements-20261016.json').read_text())
 # Use the exact operator dimensions, not the old layout's nominal60mm values.
 sizes={int(k):v['black_outer_square_m'] for k,v in measurement['markers'].items()}
 detector=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11))
 stereo=source.stereo_from_session(SESSION,scale=.5);frames=[]
 for row in source.read_stereo_pairs(SESSION):
  detected=[]
  for key in ('image','image1'):
   image=cv2.imread(str(SESSION/'derived'/row[key]),cv2.IMREAD_GRAYSCALE)
   corners,ids,_=detector.detectMarkers(image)
   detected.append([{'id':int(identity),'corners':corner.reshape(4,2)} for identity,corner in zip([] if ids is None else ids.ravel(),corners)])
  candidates=[];accepted=[]
  for identity,length in sizes.items():
   left=[r for r in detected[0] if r['id']==identity];right=[r for r in detected[1] if r['id']==identity]
   if not left or not right:continue
   costs=np.full((len(left),len(right)),1e6);pairs={}
   for i,a in enumerate(left):
    for j,b in enumerate(right):
     fit=fit_pair(a['corners'],b['corners'],length,stereo)
     if fit:
      item=dict(fit,marker_id=identity,black_square_side_m=length,left_instance_index=i,right_instance_index=j)
      candidates.append(item);pairs[i,j]=item;costs[i,j]=fit['rms_pixel_coordinate_residual']
   assigned=linear_sum_assignment(costs)
   for i,j in zip(*assigned):
    fit=pairs.get((i,j))
    alternatives=[costs[i,k] for k in range(len(right)) if k!=j]+[costs[k,j] for k in range(len(left)) if k!=i]
    if fit and costs[i,j]<=2. and fit['max_corner_error_px']<=4. and (not alternatives or min(alternatives)-costs[i,j]>=.5):accepted.append(fit)
  frames.append({'source_frame':row,'ids_per_eye':[[r['id'] for r in eye] for eye in detected],
   'stereo_candidates':candidates,'accepted_marker_poses':accepted,'is_wrist_pose':False})
 counts=Counter(r['marker_id'] for f in frames for r in f['accepted_marker_poses'])
 result={'session':SESSION.name,'frame_pair_passes':len(frames),'black_square_sizes_m':sizes,
  'white_quiet_zone_excluded':True,'marker_to_wrist_installation_measured':False,
  'accepted_marker_pose_frames':sum(bool(f['accepted_marker_poses']) for f in frames),
  'accepted_instances_by_id':dict(counts),'poses_are_diagnostics_not_independent_metric_validation':True,
  'no_wrist_transform_was_invented':True,'frames':frames}
 atomic_write_json(path,result)
 print(json.dumps({k:v for k,v in result.items() if k!='frames'}))


if __name__=='__main__':main()
