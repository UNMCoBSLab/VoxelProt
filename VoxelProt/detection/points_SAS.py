"""Vectorized crop with the exact input precision and normalization of the oldest detector."""

import math

import numpy as np
import torch


class Points:
    def __init__(self, origin, points, normals, features, device, length=16):
        self.device = device
        self.origin = origin.detach().cpu().double()
        self.length = length
        self.points = points
        self.rootIndex = self.generateRoot(self.origin, length)
        if not len(self.rootIndex):
            raise ValueError("Empty crop at a requested surface point.")
        self.points, self.normals, self.features = [
            a.index_select(0, self.rootIndex).to(torch.float64) for a in (points, normals, features)
        ]
        # The original first view is interpolated on the CPU. Reordering these
        # operations can change the cell of a point exactly on a voxel boundary.
        self.points = self.normalize()

    def generateRoot(self, origin, boxlength):
        xyz = self.points.detach().cpu().numpy()
        center = origin.numpy()
        radius = 0.5 * boxlength * math.sqrt(3)
        keep = np.flatnonzero(np.sum((xyz - center) ** 2, axis=1) < radius**2)
        inside = (np.abs(center - xyz[keep]) < boxlength * 0.5).all(axis=1)
        return torch.from_numpy(keep[inside].astype(np.int64, copy=False))

    def normalize(self, scale=1.0):
        arr = self.points.numpy()
        return torch.from_numpy(np.interp(arr, (arr.min(), arr.max()), (-scale, scale)))

    def rotate(self, angle, axis):
        """this function is to rotate the Point
        Args:
          angle: the rotate angle, in Degrees, like 90
          axis(char):x,y or z. rotating the points along x,y,or z axis
        """
        angle = math.radians(angle)
        cos, sin = math.cos(angle), math.sin(angle)

        if axis == "x":
            rot = torch.Tensor([[1, 0, 0], [0, cos, sin], [0, -sin, cos]]).to(dtype=torch.float64)
        elif axis == "y":
            rot = torch.Tensor([[cos, 0, -sin], [0, 1, 0], [sin, 0, cos]]).to(dtype=torch.float64)
        else:
            rot = torch.Tensor([[cos, sin, 0], [-sin, cos, 0], [0, 0, 1]]).to(dtype=torch.float64)
        rot = rot.to(self.device)
        # rotate the coordinates of points
        self.points = self.points.to(self.device) @ rot
        # rotate the coordinates of normals
        self.normals = self.normals.to(self.device) @ rot
