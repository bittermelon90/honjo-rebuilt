"""Write original v7 navigation splines for position and conservative testing.

Binary field order was checked against AcTools/AiFile and installed AC data.
These paths are a geometric reference, not a recorded competitive AI line.
"""
import hashlib
import json
import struct

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from shapely.geometry import Point

import geometry as g

TRACK = g.ROOT / 'content/tracks/honjo_rebuilt'
ELEVATION = g.Elevation()


def write_spline(path, xz, left_width, right_width, closed, maximum_speed):
    # AC records the vehicle reference point above the road. Starting a
    # downward surface query on the road itself can miss its one-sided mesh.
    heights = ELEVATION.road_height(xz) + 0.5
    positions = np.column_stack((xz[:, 0], heights, xz[:, 1]))
    if closed:
        delta = np.roll(positions, -1, axis=0) - positions
        tangent = np.roll(positions, -1, axis=0) - np.roll(positions, 1, axis=0)
    else:
        delta = np.vstack((np.diff(positions, axis=0), positions[-1] - positions[-2]))
        tangent = np.gradient(positions, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    progress = np.r_[0., np.cumsum(lengths[:-1])]
    heading = np.unwrap(np.arctan2(tangent[:, 2], tangent[:, 0]))
    curvature = np.gradient(heading, progress)
    if closed:
        angle = np.arctan2(tangent[0, 2], tangent[0, 0]) - np.arctan2(tangent[-1, 2], tangent[-1, 0])
        angle = (angle + np.pi) % (2 * np.pi) - np.pi
        curvature[0] = (angle + heading[1] - heading[0]) / (lengths[-1] + lengths[0])
        curvature[-1] = (angle + heading[-1] - heading[-2]) / (lengths[-1] + lengths[-2])
    radius = np.minimum(10000., 1. / np.maximum(np.abs(curvature), 0.0001))
    # Slow geometric test profile in metres/second; no race pace claim.
    speed = np.clip(np.sqrt(1.8 * radius), 3., maximum_speed)
    mode = 'wrap' if closed else 'nearest'
    speed = np.minimum(speed, gaussian_filter1d(speed, 5, mode=mode))
    # Braking and acceleration limits propagate corner speeds onto straights.
    for _ in range(3):
        for i in range(len(speed) - 2, -1, -1):
            speed[i] = min(speed[i], np.sqrt(speed[i + 1] ** 2 + 2 * 2.0 * lengths[i]))
        if closed:
            speed[-1] = min(speed[-1], np.sqrt(speed[0] ** 2 + 2 * 2.0 * lengths[-1]))
        for i in range(1, len(speed)):
            speed[i] = min(speed[i], np.sqrt(speed[i - 1] ** 2 + 2 * 1.4 * lengths[i - 1]))
    epsilon = 0.3
    dx = (ELEVATION.road_height(xz + [epsilon, 0]) - ELEVATION.road_height(xz - [epsilon, 0])) / (2 * epsilon)
    dz = (ELEVATION.road_height(xz + [0, epsilon]) - ELEVATION.road_height(xz - [0, epsilon])) / (2 * epsilon)
    normal = np.column_stack((-dx, np.ones(len(xz)), -dz))
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    path.parent.mkdir(parents=True, exist_ok=True)
    # Store the nearest-point lookup used by the v7 runtime. A file which
    # parses without this table still invokes a different engine rebuild path.
    density, neighbors = 10., min(10, len(xz))
    grid_min = np.floor((xz.min(axis=0) - 100.) / density) * density
    grid_shape = np.ceil((xz.max(axis=0) + 100. - grid_min) / density).astype(int)
    grid_max = grid_min + grid_shape * density
    tree = cKDTree(xz)
    with path.open('wb') as stream:
        stream.write(struct.pack('<4i', 7, len(xz), 0, 0))
        for i, (position, station) in enumerate(zip(positions, progress)):
            stream.write(struct.pack('<4fi', *position, station, i))
        stream.write(struct.pack('<i', len(xz)))
        for i in range(len(xz)):
            next_speed = speed[(i + 1) % len(speed)] if closed or i + 1 < len(speed) else speed[i]
            braking = next_speed < speed[i] - 0.01
            values = [speed[i], 0.0 if braking else 0.35, 0.15 if braking else 0.0,
                      speed[i] ** 2 / radius[i] / 9.81, radius[i], left_width[i], right_width[i],
                      0., 1. if curvature[i] < 0 else -1., *normal[i], lengths[i], *tangent[i], 0., tangent[i, 1]]
            stream.write(struct.pack('<18f', *values))
        stream.write(struct.pack('<i', 1))
        stream.write(struct.pack('<6fifi', grid_max[0], 0., grid_max[1], grid_min[0], 0., grid_min[1],
                                 neighbors, density, int(grid_shape[0])))
        for ix in range(grid_shape[0]):
            stream.write(struct.pack('<i', int(grid_shape[1])))
            for iz in range(grid_shape[1]):
                cell = grid_min + np.array([ix, iz]) * density
                _, indices = tree.query(cell, k=neighbors)
                stream.write(struct.pack('<i', neighbors))
                stream.write(struct.pack('<' + 'i' * neighbors, *indices))
    data = path.read_bytes()
    grid_bytes = 36 + int(grid_shape[0]) * (4 + int(grid_shape[1]) * (4 + 4 * neighbors))
    assert len(data) == 24 + len(xz) * 92 + grid_bytes
    assert np.isfinite(positions).all() and np.isfinite(speed).all()
    outside = sum(not g.ALL_PAVED.covers(Point(p)) for p in xz)
    assert outside == 0
    return {'file': path.relative_to(g.ROOT).as_posix(), 'points': len(xz),
            'closed': closed, 'height_above_road_m': 0.5,
            'grid_shape_x_z': grid_shape.tolist(), 'grid_neighbors': neighbors,
            'length_m': float(lengths.sum() if closed else progress[-1]),
            'speed_m_s_range': [float(speed.min()), float(speed.max())],
            'minimum_radius_m': float(radius.min()),
            'minimum_side_clearance_m': float(min(np.min(left_width), np.min(right_width))),
            'outside_paved_points': outside, 'bytes': len(data),
            'sha256': hashlib.sha256(data).hexdigest()}


