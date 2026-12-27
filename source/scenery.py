"""Scenery added 2026-12-09: distant hills (and the forest texture for them).

- Distant hills: GSI DEM5A (zoom 15, 3x3 tiles, about 3 km square, already in reference/gsi/dem5a_png).
  The onboard shows wooded hills filling the horizon; before this the world ended at the 864 m photo square.
  Inside the photo square the mesh is lowered 0.8 m under the photo terrain, so only the outside shows.
- The control tower (blue office), pit pavilion, rear canopy and exit tower already exist in final_area.py.
"""
import math, re
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def _wrap(rng, size, sigma):
    a = gaussian_filter(rng.normal(0, 1, (size, size)), sigma=sigma, mode='wrap')
    return a / a.std()


def dem5a(g):
    """Whole DEM5A mosaic and a function from orthophoto pixels to grid indices."""
    paths = sorted((g.REF / 'gsi/dem5a_png').glob('*.png')); tiles = [tuple(map(int, re.search(r'(\d+)_(\d+)_(\d+)', p.stem).groups())) for p in paths]
    z = tiles[0][0]; tx0 = min(t[1] for t in tiles); ty0 = min(t[2] for t in tiles); nx = (max(t[1] for t in tiles) - tx0 + 1) * 256; ny = (max(t[2] for t in tiles) - ty0 + 1) * 256; grid = np.full((ny, nx), np.nan, np.float32)
    for p, (_, x, y) in zip(paths, tiles):
        a = np.asarray(Image.open(p).convert('RGB'), dtype=np.int64); v = a[:, :, 0] * 65536 + a[:, :, 1] * 256 + a[:, :, 2]; h = np.where(v < 2 ** 23, v, v - 2 ** 24).astype(np.float32) * 0.01; h[v == 2 ** 23] = np.nan
        grid[(y - ty0) * 256:(y - ty0 + 1) * 256, (x - tx0) * 256:(x - tx0 + 1) * 256] = h
    if np.isnan(grid).any():
        from scipy.ndimage import distance_transform_edt
        grid = grid[tuple(distance_transform_edt(np.isnan(grid), return_distances=False, return_indices=True))]
    f = 2 ** (g.META['zoom'] - z); origin = np.array([g.META['tile_x0'] * 256, g.META['tile_y0'] * 256])
    return grid, lambda px: (np.asarray(px) + origin) / f - np.array([tx0 * 256, ty0 * 256]) - .5


def backdrop(g, elev, add_mesh, step=4):
    paths = sorted((g.REF / 'gsi/dem5a_png').glob('*.png'))
    if not paths:
        return {'status': 'no dem5a tiles'}
    tiles = [tuple(map(int, re.search(r'(\d+)_(\d+)_(\d+)', p.stem).groups())) for p in paths]
    z = tiles[0][0]
    tx0 = min(t[1] for t in tiles); ty0 = min(t[2] for t in tiles)
    nx = (max(t[1] for t in tiles) - tx0 + 1) * 256; ny = (max(t[2] for t in tiles) - ty0 + 1) * 256
    grid = np.full((ny, nx), np.nan, np.float32)
    for p, (_, x, y) in zip(paths, tiles):
        a = np.asarray(Image.open(p).convert('RGB'), dtype=np.int64)
        v = a[:, :, 0] * 65536 + a[:, :, 1] * 256 + a[:, :, 2]
        h = np.where(v < 2 ** 23, v, v - 2 ** 24).astype(np.float32) * 0.01
        h[v == 2 ** 23] = np.nan
        grid[(y - ty0) * 256:(y - ty0 + 1) * 256, (x - tx0) * 256:(x - tx0 + 1) * 256] = h
    if np.isnan(grid).any():
        from scipy.ndimage import distance_transform_edt
        grid = grid[tuple(distance_transform_edt(np.isnan(grid), return_distances=False, return_indices=True))]
    gy, gx = np.mgrid[0:ny:step, 0:nx:step]
    f = 2 ** (g.META['zoom'] - z)
    px = np.column_stack((((tx0 * 256 + gx.ravel() + 0.5) * f - g.META['tile_x0'] * 256),
                          ((ty0 * 256 + gy.ravel() + 0.5) * f - g.META['tile_y0'] * 256)))
    world = g.to_world(px)
    h = grid[gy.ravel(), gx.ravel()].astype(float) - elev.datum
    side = 256 * 7
    inside = (px[:, 0] >= 0) & (px[:, 0] <= side) & (px[:, 1] >= 0) & (px[:, 1] <= side)
    h[inside] = elev.sample(world[inside]) - elev.datum - 0.8
    core = (px[:, 0] >= 24) & (px[:, 0] <= side - 24) & (px[:, 1] >= 24) & (px[:, 1] <= side - 24)
    rows, cols = gy.shape
    ids = np.arange(rows * cols).reshape(rows, cols)
    a = ids[:-1, :-1].ravel(); b = ids[:-1, 1:].ravel(); c = ids[1:, :-1].ravel(); d = ids[1:, 1:].ravel()
    tris = np.vstack((np.column_stack((a, c, b)), np.column_stack((b, c, d))))
    tris = tris[~core[tris].all(axis=1)]
    used = np.unique(tris); remap = -np.ones(len(world), int); remap[used] = np.arange(len(used))
    p = np.column_stack((world[used, 0], h[used], world[used, 1]))
    uv = np.column_stack((world[used, 0] / 40, world[used, 1] / 40))
    add_mesh('BACKDROP_HILLS', p, remap[tris], 'FOREST_FAR', uv, True, False)
    return {'status': 'built', 'zoom': z, 'vertices': int(len(used)), 'triangles': int(len(tris)),
            'extent_m': [float(np.ptp(world[:, 0])), float(np.ptp(world[:, 1]))],
            'height_range_m': [float(h[~inside].min()), float(h[~inside].max())]}



def structures(g, elev, add_mesh, box_mesh, merge_parts):
    from shapely.geometry import Point
    built = []
    for s in g.TRACE.get('structures', []):
        if s['kind'] == 'viewing_platform':
            xy = g.to_world([s['center']])[0]; L, W = s['size_m']; d1, d2 = s['deck_heights_m']
            a = math.radians(s['yaw_deg']); u = np.array([math.cos(a), math.sin(a)]); v = np.array([-u[1], u[0]])
            h0 = float(elev.ground_height(xy[None])[0]) - 0.1
            at = lambda du, dv, y: [xy[0] + u[0] * du + v[0] * dv, h0 + y, xy[1] + u[1] * du + v[1] * dv]
            steel, blue = [], []
            for du in (-L / 2, L / 2):
                for dv in (-W / 2, W / 2):
                    steel.append(box_mesh(at(du, dv, (d2 + 1.0) / 2), [0.14, d2 + 1.0, 0.14], s['yaw_deg']))
            for y in (d1, d2):
                steel.append(box_mesh(at(0, 0, y), [L + 0.1, 0.12, W + 0.1], s['yaw_deg']))
                for dv in (-W / 2, W / 2):
                    steel.append(box_mesh(at(0, dv, y + 1.0), [L, 0.05, 0.05], s['yaw_deg']))
                for du in (-L / 2, L / 2):
                    steel.append(box_mesh(at(du, 0, y + 1.0), [0.05, 0.05, W], s['yaw_deg']))
            for dv in (-W / 2 - 0.03, W / 2 + 0.03):                      # blue cladding of the lower level
                blue.append(box_mesh(at(0, dv, d1 * 0.55), [L, d1 * 0.8, 0.04], s['yaw_deg']))
            for du in (-L / 2 - 0.03, L / 2 + 0.03):
                blue.append(box_mesh(at(du, 0, d1 * 0.55), [0.04, d1 * 0.8, W], s['yaw_deg']))
            for k in range(8):                                             # stair up the west side
                steel.append(box_mesh(at(-L / 2 - 0.6, -W / 2 + 0.3 + k * 0.33, 0.25 + k * d1 / 8), [1.0, 0.05, 0.3], s['yaw_deg']))
            steel.append(box_mesh(at(L / 2 - 0.2, W / 2 - 0.2, d2 + 2.0), [0.06, 2.0, 0.06], s['yaw_deg']))    # flag pole
            p, t = merge_parts(steel); add_mesh(s['name'] + '_STEEL', p, t, 'STEEL')
            p, t = merge_parts(blue); add_mesh(s['name'] + '_CLADDING', p, t, 'STEEL_BLUE')
            built.append({'name': s['name'], 'base_m': round(h0, 2)})
        elif s['kind'] == 'timber_screen':
            a_, b_ = g.to_world(s['points']); n = max(1, int(np.linalg.norm(b_ - a_) // s['panel_m']))
            yaw = math.degrees(math.atan2(b_[1] - a_[1], b_[0] - a_[0])); rng = np.random.default_rng(73)
            panels, posts, uv = [], [], []; d = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])
            for k in range(n):
                c = a_ + (b_ - a_) * (k + 0.5) / n
                if g.ALL_PAVED.distance(Point(c)) < 1.0: continue
                hgt = rng.uniform(*s['height_range_m']); h0 = float(elev.ground_height(c[None])[0]) - 0.1
                width = np.linalg.norm(b_ - a_) / n - 0.22
                # horizontal boards with gaps, as in the onboard; a few are crooked or missing
                for q, level in enumerate(np.arange(.32, hgt, .27)):
                    if rng.random() < .04: continue
                    p, t = box_mesh([c[0], h0 + level, c[1]], [width, .19, .035], yaw); along = (p[:, [0, 2]] - c) @ d; p[:, 1] += along * rng.normal(0, .006); panels.append((p, t))
                    uv.append(np.column_stack((along / 2.4 + rng.random(), (p[:, 1] - h0) / 1.5 + q * .37)))
                for e in (-1, 1):
                    q = c + d * e * width / 2
                    posts.append(box_mesh([q[0], h0 + (hgt + 0.3) / 2, q[1]], [0.13, hgt + 0.3, 0.13], yaw))
            if panels:
                p, t = merge_parts(panels); add_mesh(s['name'], p, t, 'TIMBER_SLAT', np.vstack(uv))
                p, t = merge_parts(posts); add_mesh(s['name'] + '_POSTS', p, t, 'TIMBER_SLAT')
            built.append({'name': s['name'], 'panels': len(panels)})
    return built
