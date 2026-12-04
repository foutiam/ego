"""Bounded fisheye-to-pinhole display transform, shared by review exports.

This changes the image domain only. It cannot repair a wrong metric calibration.
Raw pixel overlays and source images pass through the same virtual camera.
"""
from __future__ import annotations

import cv2
import numpy as np


class ReviewCamera:
    def __init__(self, calibration, width=960, height=540, fov_deg=120.):
        self.width, self.height = width, height
        self.k = np.asarray(calibration['K'], dtype=float).reshape(3, 3).copy()
        self.k[0] *= width / calibration['width']
        self.k[1] *= height / calibration['height']
        self.d = np.asarray(calibration['D'], dtype=float)
        if self.d.shape != (4,) or not np.isfinite(self.d).all():
            raise ValueError('Expected same-session fisheye calibration')
        self.focal = width / (2 * np.tan(np.deg2rad(fov_deg) / 2))
        self.virtual_k = np.array([[self.focal, 0, width/2], [0, self.focal, height/2], [0, 0, 1.]])
        self.limit = np.pi/2 - 1e-5
        for theta in np.linspace(0, np.pi/2, 2049)[1:]:
            if self.derivative(theta) <= 0:
                lo, hi = theta - np.pi/4096, theta
                for _ in range(55):
                    mid = (lo+hi)/2
                    if self.derivative(mid) > 0: lo = mid
                    else: hi = mid
                self.limit = lo-1e-5
                break
        self.maps = cv2.fisheye.initUndistortRectifyMap(
            self.k, self.d, np.eye(3), self.virtual_k, (width, height), cv2.CV_32FC1)
        yy, xx = np.indices((height, width))
        theta = np.arctan(np.hypot((xx-width/2)/self.focal, (yy-height/2)/self.focal))
        self.valid = ((theta < self.limit) & (self.maps[0] >= 0) & (self.maps[0] <= width-1)
                      & (self.maps[1] >= 0) & (self.maps[1] <= height-1))

    def distort(self, theta):
        s = theta*theta
        return theta*(1+self.d[0]*s+self.d[1]*s**2+self.d[2]*s**3+self.d[3]*s**4)

    def derivative(self, theta):
        s = theta*theta
        return 1+3*self.d[0]*s+5*self.d[1]*s**2+7*self.d[2]*s**3+9*self.d[3]*s**4

    def image(self, image):
        if image.shape[:2] != (self.height, self.width):
            raise ValueError('Review source image dimensions disagree with calibration scaling')
        result = cv2.remap(image, *self.maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        result[~self.valid] = 0
        return result

    def points(self, points):
        output = [None]*len(points)
        indexes = [i for i, p in enumerate(points) if p is not None and np.isfinite(p).all()]
        if not indexes: return output
        uv = np.asarray([points[i] for i in indexes], dtype=float)
        xy = (uv-self.k[:2, 2]) / np.array([self.k[0, 0], self.k[1, 1]])
        radius = np.linalg.norm(xy, axis=1)
        valid = ((radius < self.distort(self.limit)) & (uv[:, 0] >= 0) & (uv[:, 0] < self.width)
                 & (uv[:, 1] >= 0) & (uv[:, 1] < self.height))
        lo, hi = np.zeros(len(radius)), np.full(len(radius), self.limit)
        for _ in range(55):
            mid = (lo+hi)/2
            lower = self.distort(mid) < radius
            lo = np.where(lower, mid, lo); hi = np.where(lower, hi, mid)
        scale = np.tan((lo+hi)/2) / np.maximum(radius, 1e-15)
        projected = xy*scale[:, None]*self.focal + np.array([self.width/2, self.height/2])
        for i, point, ok in zip(indexes, projected, valid):
            if ok: output[i] = point.tolist()
        return output

    def lines(self, lines):
        return [self.points(line) for line in lines]
