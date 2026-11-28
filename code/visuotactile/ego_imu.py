"""Decode EGO IMU topics using the device-advertised protobuf field layouts.

The live device reports visio_schema Quaternion(x,y,z,w,timestamp),
ImuRaw(first_sample_time, repeated ImuRawSample), and ImuCalibration.
Raw vectors are retained without inventing translational odometry.
"""
import math
import struct

from .protocol import protobuf, first, stamp_ns


def number(fields, key, default=0.):
    raw = first(fields, key, None)
    if raw is None:
        return default
    if not isinstance(raw, bytes) or len(raw) != 8:
        raise ValueError('IMU float64 字段长度错误')
    value = struct.unpack('<d', raw)[0]
    if not math.isfinite(value):
        raise ValueError('IMU 包含非有限值')
    return value


def vector(raw):
    fields = protobuf(raw)
    return [number(fields, i) for i in range(1, 4)]


def decode(topic, schema, payload, header_ns):
    if not topic.startswith('/ego/imu/0/'):
        return None
    p = protobuf(payload)
    if topic.endswith('/quat') and schema == 'visio_schema.v1.ros.geometry_msgs.Quaternion':
        q = [number(p, i) for i in range(1, 5)]
        norm = math.sqrt(sum(v*v for v in q))
        if not .98 <= norm <= 1.02:
            raise ValueError('IMU 四元数不是单位四元数')
        timestamp = stamp_ns(first(p, 5)) if 5 in p else header_ns
        if type(timestamp) is not int or timestamp <= 0:
            raise ValueError('IMU 时间戳无效')
        return dict(kind='quaternion', device_ns=timestamp, quaternion_xyzw=[v/norm for v in q],
                    timestamp_source='payload' if 5 in p else 'message_header')
    if topic.endswith('/raw') and schema == 'visio_schema.v1.sensor.ImuRaw':
        base = stamp_ns(first(p, 1, b''))
        if base <= 0 or len(p.get(2, [])) > 512:
            raise ValueError('IMU 原始批次长度或时间无效')
        samples = []
        for raw in p.get(2, []):
            item = protobuf(raw); offset = first(item, 1)
            if type(offset) is not int or not 0 <= offset <= 1_000_000_000:
                raise ValueError('IMU 批次采样时间偏移无效')
            samples.append(dict(device_ns=base+offset,
                                angular_velocity=vector(first(item, 2)) if 2 in item else None,
                                linear_acceleration=vector(first(item, 3)) if 3 in item else None,
                                magnetic_field=vector(first(item, 4)) if 4 in item else None,
                                temperature_c=number(item, 5, None)))
        return dict(kind='raw', samples=samples)
    if topic.endswith('/info') and schema == 'visio_schema.v1.calibration.ImuCalibration':
        return dict(kind='calibration', source='device_reported',
                    accel_noise_density=number(p, 14, None), gyro_noise_density=number(p, 16, None),
                    update_rate_hz=number(p, 18, None), time_offset_to_cam0_s=number(p, 21, None))
    return None
