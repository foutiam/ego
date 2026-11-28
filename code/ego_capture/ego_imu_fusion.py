"""Visual-referenced IMU orientation aid; no accelerometer position integration."""
from bisect import bisect_left
from copy import deepcopy
import math

import cv2
import numpy as np

from .hand_openxr_tracking import quaternion_xyzw_to_matrix

IMU_MAX_AGE_MS = 120.
VISUAL_MAX_AGE_MS = 500.
HOLD_MAX_MS = 5000.


def verified_direction(record, identity, calibration_id, device_ns):
    """Reuse only a measured convention from this device's uninterrupted boot.

    No world pose/alignment is restored. A fresh visible board is still required.
    """
    if not isinstance(record, dict) or not identity.get('serial') or not identity.get('boot_unix_seconds'):
        return None
    if (record.get('camera_identity') != identity or record.get('calibration_id') != calibration_id or
            not 0 < record.get('device_ns', 0) <= device_ns):
        return None
    check=record.get('direction_check', {})
    errors=check.get('normalized_errors', [])
    if (not check.get('ready') or check.get('convention') not in ('reference_from_imu','imu_from_reference') or
            len(errors)!=2 or not np.isfinite(errors).all() or min(errors)<0 or
            check.get('moving_samples',0)<12 or check.get('motion_rad',0)<.12):
        return None
    selected=0 if check['convention']=='reference_from_imu' else 1
    if errors[selected]>=.35 or errors[1-selected]<=errors[selected]*1.8+.05:
        return None
    return dict(deepcopy(check), reused_same_device_boot=True)


def imu_transform(transforms):
    from .world_space import rigid, inverse
    matches = [t for t in transforms.values() if
               {t.get('parent_frame_id'), t.get('child_frame_id')} == {'cam0', 'imu0'}]
    if len(matches) != 1:
        raise ValueError('等待设备自报 cam0←imu0 安装外参')
    t = matches[0]; q = np.asarray(t['rotation'], dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1) > .001:
        raise ValueError('相机—IMU 安装旋转无效')
    T = rigid(quaternion_xyzw_to_matrix(q), t['translation'])
    return T if t['parent_frame_id'] == 'cam0' else inverse(T)


def interpolate_quaternion(history, device_ns):
    if not history:
        raise ValueError('等待带时间戳的 IMU 姿态')
    times = [q['device_ns'] for q in history]
    i = bisect_left(times, device_ns)
    if i == 0 or i == len(times):
        sample = history[0 if i == 0 else -1]
        if abs(sample['device_ns']-device_ns) > 10_000_000:
            raise ValueError('视觉帧没有匹配的 IMU 姿态')
        return np.asarray(sample['quaternion_xyzw'])
    a, b = history[i-1], history[i]
    if b['device_ns']-a['device_ns'] > 20_000_000:
        raise ValueError('视觉时刻附近的 IMU 数据不连续')
    q0, q1 = np.asarray(a['quaternion_xyzw']), np.asarray(b['quaternion_xyzw'])
    dot = float(q0@q1)
    if dot < 0:q1=-q1;dot=-dot
    f = (device_ns-a['device_ns'])/(b['device_ns']-a['device_ns'])
    if dot > .9995:
        q = (1-f)*q0+f*q1
    else:
        angle=math.acos(np.clip(dot,-1,1))
        q=(math.sin((1-f)*angle)*q0+math.sin(f*angle)*q1)/math.sin(angle)
    return q/np.linalg.norm(q)


def direction_check(quaternions, raw):
    """Choose attitude direction from measured body angular velocity, not a guess.

    Uses motion only; a stationary device cannot establish quaternion direction.
    The advertised angular_velocity vectors are interpreted in rad/s.
    """
    if len(quaternions)<20 or len(raw)<20:
        return dict(ready=False, reason='等待 IMU 数据')
    cutoff=quaternions[-1]['device_ns']-3_000_000_000
    qs=[q for q in quaternions if q['device_ns']>=cutoff]
    gs=[g for g in raw if g['device_ns']>=cutoff and g.get('angular_velocity') is not None]
    if len(qs)<20 or len(gs)<20:return dict(ready=False,reason='等待 IMU 数据')
    gt=np.array([g['device_ns'] for g in gs]);gv=np.array([g['angular_velocity'] for g in gs])
    estimates=[[],[]];actual=[];motion=0.
    for i in range(8,len(qs),8):
        a,b=qs[i-8],qs[i];dt=(b['device_ns']-a['device_ns'])/1e9
        if not .005<dt<.05:continue
        mask=(gt>=a['device_ns'])&(gt<=b['device_ns'])
        if not np.any(mask):continue
        g=gv[mask].mean(axis=0)
        if np.linalg.norm(g)<.08:continue
        R0=quaternion_xyzw_to_matrix(a['quaternion_xyzw']);R1=quaternion_xyzw_to_matrix(b['quaternion_xyzw'])
        estimates[0].append(cv2.Rodrigues(R0.T@R1)[0].ravel()/dt)
        estimates[1].append(cv2.Rodrigues(R0@R1.T)[0].ravel()/dt)
        actual.append(g);motion+=np.linalg.norm(g)*dt
    if len(actual)<12 or motion<.12:
        return dict(ready=False,reason='等待缓慢转头与点头，以核对 IMU 旋转方向',moving_samples=len(actual))
    actual=np.array(actual);scale=np.sqrt(np.mean(np.sum(actual**2,axis=1)))
    errors=[float(np.sqrt(np.mean(np.sum((np.array(v)-actual)**2,axis=1)))/scale) for v in estimates]
    best=int(np.argmin(errors));ready=errors[best]<.35 and errors[1-best]>errors[best]*1.8+.05
    return dict(ready=bool(ready), convention=['reference_from_imu','imu_from_reference'][best] if ready else None,
                reason='陀螺仪与四元数旋转方向一致' if ready else 'IMU 旋转方向核对未通过，继续使用视觉',
                normalized_errors=errors,moving_samples=len(actual),motion_rad=float(motion),
                source='gyro_quaternion_relative_motion',gyro_unit_assumption='rad/s')


class OrientationAssist:
    def __init__(self):
        self.context=None;self.visual=None;self.profile=None;self.alignment=None;self.visual_q=None
        self.check=dict(ready=False,reason='等待 IMU 数据');self.last_check_ns=0
        self.T_cam_imu=None;self.offset_ns=0;self.aligned_visual=None

    def configure(self, context, transforms, calibration):
        T=imu_transform(transforms)
        shift=calibration.get('time_offset_to_cam0_s')
        shift=0. if shift is None else shift
        if not np.isfinite(shift) or abs(shift)>.1:
            raise ValueError('IMU 自报相机时间偏移无效')
        key=(context,tuple(T.ravel()),float(shift))
        if key!=self.context:
            self.__init__();self.context=key
        self.T_cam_imu=T;self.offset_ns=round(shift*1e9)

    def orientation(self,q):
        R=quaternion_xyzw_to_matrix(q)
        return R if self.check.get('convention')=='reference_from_imu' else R.T

    def observe_visual(self, visual, profile, history):
        # Payload timestamps and device-reported offset share the EGO device clock.
        stamp=sum(visual['device_timestamp_ns'])//2-self.offset_ns
        q=interpolate_quaternion(history,stamp)
        self.visual=deepcopy(visual);self.profile=profile;self.visual_q=q
        self._align()

    def _align(self):
        if not self.check.get('ready') or self.visual is None:return
        key=self.visual['camera_mono_ns']
        if key==self.aligned_visual:return
        R=np.array(self.visual['T_world_from_cam0'])[:3,:3]
        candidate=R@self.T_cam_imu[:3,:3]@self.orientation(self.visual_q).T
        if self.alignment is None:
            self.alignment=candidate
        else:
            delta=cv2.Rodrigues(self.alignment.T@candidate)[0]
            # Reacquisition can legitimately need a larger correction after an
            # AHRS reference reset; use the visible board as the authority.
            alpha=1. if np.linalg.norm(delta)>np.deg2rad(15) else .3
            self.alignment=self.alignment@cv2.Rodrigues(delta*alpha)[0]
        self.aligned_visual=key

    def sample(self, history, raw, now_ns):
        if not history:return None
        if not self.check.get('ready') and now_ns-self.last_check_ns>=500_000_000:
            self.check=direction_check(history,raw);self.last_check_ns=now_ns;self._align()
        if self.visual is None or self.alignment is None:return None
        latest=history[-1]
        imu_age=(now_ns-latest['host_mono_ns'])/1e6
        visual_age=(now_ns-self.visual['camera_mono_ns'])/1e6
        if not 0<=imu_age<=IMU_MAX_AGE_MS or not 0<=visual_age<=HOLD_MAX_MS:return None
        if len(history)>1:
            previous=history[-2];dt=(latest['device_ns']-previous['device_ns'])/1e9
            delta=cv2.Rodrigues(quaternion_xyzw_to_matrix(previous['quaternion_xyzw']).T@
                                quaternion_xyzw_to_matrix(latest['quaternion_xyzw']))[0]
            if dt<=0 or np.linalg.norm(delta)>np.deg2rad(1000)*dt+np.deg2rad(2):
                self.alignment=None;self.visual=None
                self.check=dict(ready=False,reason='IMU 姿态突变，等待重新核对与视觉对齐')
                return None
        from .ego_head_world import pose_geometry
        R=self.alignment@self.orientation(latest['quaternion_xyzw'])@self.T_cam_imu[:3,:3].T
        T=np.array(self.visual['T_world_from_cam0']);T[:3,:3]=R
        out=deepcopy(self.visual);out.update(pose_geometry(T,self.profile))
        position_valid=visual_age<=VISUAL_MAX_AGE_MS
        out.update(available=position_valid,position_valid=position_valid,orientation_available=True,
                   orientation_source='device_imu_quaternion_with_visual_correction',
                   position_source='stereo_visual' if position_valid else 'held_last_visual',
                   tracking_state='visual_imu' if position_valid else 'imu_orientation_only',
                   reason='EGO 视觉定位 + IMU 朝向辅助' if position_valid else 'EGO IMU 朝向辅助 · 位置保持，等待桌面板',
                   pose_mono_ns=latest['host_mono_ns'],pose_device_ns=latest['device_ns'],pose_age_ms=imu_age,
                   max_pose_age_ms=IMU_MAX_AGE_MS,visual_age_ms=visual_age,imu_age_ms=imu_age,
                   imu_hold_remaining_ms=max(0.,HOLD_MAX_MS-visual_age),imu_assisted=True,
                   imu_direction_check=deepcopy(self.check),imu_to_cam_time_offset_ms=self.offset_ns/1e6,
                   time_offset_convention='cam_time=imu_time+device_reported_offset',
                   imu_translation_integrated=False,vio_enabled=False)
        return out
