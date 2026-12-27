"""Woods, scrub and tall grass from the rendered plant atlases. 2026-12-23

What stands where comes from the class map of the orthophoto (make_ground.far); only ground that can be seen
from the track is planted. Next to the track plants are 3D (leafy sprays around a shell), further away crossed
cards, beyond the photo rows of forest strips. Everything here is visual only, nothing collides.
"""
import json, math
import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.ops import unary_union
import land_cover

UP = np.array([0, 1.0, 0])


is_white = lambda names: np.isin(names, ['tuft_w', 'tuft_p', 'tuft_o', 'tuft_v', 'tuft_f'])


def unit(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


class Cards:
    """Textured quads grouped by material and map cell, written as two-sided meshes."""
    def __init__(self, info, cell=110.0): self.info, self.cell, self.items = info, cell, {}

    def uv(self, names):
        r = np.array([self.info[n]['uv'] for n in names]); return np.stack((r[:, [0, 3]], r[:, [2, 3]], r[:, [2, 1]], r[:, [0, 1]]), 1)   # bottom left, bottom right, top right, top left

    def add(self, material, P, N, UV, shadow=False, lod=10000.0, two_sided=True):
        area = np.minimum(np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1), np.linalg.norm(np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 0]), axis=1)); ok = area > 1e-3
        if not ok.all(): P, N, UV = P[ok], N[ok], UV[ok]
        if not len(P): return
        key = np.floor(P.mean(1)[:, [0, 2]] / self.cell).astype(int)
        for k in np.unique(key, axis=0):
            m = (key == k).all(1); self.items.setdefault((material, shadow, lod, two_sided, *k.tolist()), []).append((P[m], N[m], UV[m]))

    def flush(self, add_mesh):
        count = 0
        for i, ((mat, shadow, lod, two, cx, cz), parts) in enumerate(sorted(self.items.items())):
            P, N, UV = (np.concatenate([p[j] for p in parts]) for j in range(3)); n = len(P)
            for a in range(0, n, 3900):
                q = slice(a, min(a + 3900, n)); m = q.stop - q.start; b = np.arange(m)[:, None, None] * 4; t = np.array([[0, 1, 2], [0, 2, 3]] + ([[0, 2, 1], [0, 3, 2]] if two else []))[None]
                tris = (b + t).reshape(-1, 3); count += len(tris)
                add_mesh(f'VEG_{mat}_{i:03}_{a // 3900}', P[q].reshape(-1, 3), tris, mat, UV[q].reshape(-1, 2), False, shadow, normals=unit(N[q].reshape(-1, 3)), lod_out=lod)
        return count


def crossed(cards, names, xz, h, yaw, scale, sink=.12, shadow=False, turned=True, lod=10000.0, planes=2, material=None, wide=None):
    """Trees and shrubs on crossed cards; the second card uses the side view where one exists."""
    names = np.asarray(names); info = cards.info
    for k in range(planes):
        nm = np.array([n + '_r' if turned and k == 1 and n + '_r' in info else n for n in names]); w = np.array([info[n]['w'] for n in nm]) * (scale if wide is None else wide); H = np.array([info[n]['h'] for n in nm]) * scale
        a = yaw + k * math.pi / planes; u = np.column_stack((np.cos(a), np.zeros(len(a)), np.sin(a))); base = np.column_stack((xz[:, 0], h - H * sink, xz[:, 1]))
        P = np.stack((base - u * w[:, None] / 2, base + u * w[:, None] / 2, base + u * w[:, None] / 2 + UP * H[:, None], base - u * w[:, None] / 2 + UP * H[:, None]), 1)
        N = np.stack([u * sx * .85 + UP * (.35 + .75 * ty) for sx, ty in ((-1, 0), (1, 0), (1, 1), (-1, 1))], 1)
        for mat in set(info[n]['material'] for n in nm): m = np.array([info[n]['material'] == mat for n in nm]); cards.add(material or mat, P[m], N[m], cards.uv(nm[m]), shadow, lod)


def bushy(cards, rng, spray, xz, h, rx, rz, density=1.0, floor=0.0, size=1.0, shadow=True):
    """3D foliage. Every shrub is a heap of 4-8 lobes (some low, so it is leafy down to the ground) covered with sprays growing outwards; half width rx, half height rz, standing on h."""
    N0 = len(rx); floor = np.broadcast_to(np.asarray(floor, float), (N0,)); L = np.clip((3.2 + 1.5 * rx + rng.uniform(0, 1.6, N0)).astype(int), 4, 8); s_ = np.repeat(np.arange(N0), L); K = len(s_); first = np.r_[0, np.cumsum(L)[:-1]]; order = np.arange(K) - first[s_]; low = order < np.maximum(2, L[s_] * .42)
    a = order * 2.4 + rng.uniform(0, 1.6, K) + s_ * 1.7; out = np.where(low, rng.uniform(.45, .80, K), rng.uniform(.05, .52, K)); lr = rx[s_] * np.where(low, rng.uniform(.36, .56, K), rng.uniform(.40, .66, K)); lz = lr * rng.uniform(.75, 1.15, K) * np.clip(rz[s_] / rx[s_], .7, 1.5); top = 2 * rz[s_] * rng.uniform(.70, 1.06, K)
    cy = np.where(low, lz * rng.uniform(.55, .95, K), np.maximum(top - lz, lz * .8)); centre = np.column_stack((xz[s_, 0] + np.cos(a) * out * rx[s_], h[s_] + floor[s_] + cy, xz[s_, 1] + np.sin(a) * out * rx[s_])); body = np.column_stack((xz[s_, 0], h[s_] + floor[s_] + rz[s_] * .8, xz[s_, 1]))
    n = np.maximum(5, (density * 12.5 * (lr * lr + 1.6 * lr * lz)).astype(int)); i = np.repeat(np.arange(K), n); M = len(i); z = rng.uniform(-.55, 1, M); t = rng.uniform(0, 2 * math.pi, M); r = np.sqrt(1 - z ** 2); d = np.column_stack((r * np.cos(t), z, r * np.sin(t))); R = np.column_stack((lr[i], lz[i], lr[i]))
    c = centre[i] + d * R * rng.uniform(.62, 1.10, M)[:, None]; grow = unit(d * .85 + UP * .42 + rng.normal(0, .42, (M, 3))); face = unit(rng.normal(size=(M, 3)) + d * rng.uniform(0, 1.4, (M, 1))); side = unit(np.cross(grow, face))
    names = np.asarray(spray)[s_[i]]; s = rng.uniform(.70, 1.35, M) * size * np.clip(.62 + .34 * rx[s_[i]], .75, 1.45); w = np.array([cards.info[k]['w'] for k in names]) * s; H = np.array([cards.info[k]['h'] for k in names]) * s
    P = np.stack([c + side * (sx * w / 2)[:, None] + grow * (sy * H / 2)[:, None] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))], 1); P[..., 1] = np.maximum(P[..., 1], (h[s_[i]] - .05)[:, None])
    N = unit(unit(P - centre[i][:, None]) * .75 + unit(P - body[i][:, None]) * .55 + UP * .40); cards.add('PLANTS', P, N, cards.uv(names), shadow)
    return M


def wild(cards, rng, spray, xz, h, rx, height, shadow=True):
    """Wild shrubs as beside the real track: a few leaning stems, feather-leaved branches in layers with dark gaps between them, young shoots sticking out of the top, some dead twigs. h = ground, rx = half width."""
    n = len(rx); S = np.clip((2.2 + 1.5 * rx + rng.uniform(0, 1.8, n)).astype(int), 3, 6); s_ = np.repeat(np.arange(n), S); K = len(s_); a0 = rng.uniform(0, 2 * math.pi, n)[s_] + (np.arange(K) - np.r_[0, np.cumsum(S)[:-1]][s_]) * 2 * math.pi / S[s_] + rng.normal(0, .45, K)
    reach = rx[s_] * rng.uniform(.18, .74, K); top = height[s_] * rng.uniform(.52, 1.0, K); top[np.r_[0, np.cumsum(S)[:-1]]] = height * rng.uniform(.92, 1.04, n); foot = np.column_stack((xz[s_, 0], h[s_], xz[s_, 1])); out = np.column_stack((np.cos(a0), np.zeros(K), np.sin(a0)))
    L = np.maximum(2, np.round(top / .40).astype(int)); k = np.repeat(np.arange(K), L * 3); m = len(k); t = np.clip(rng.uniform(.10, 1.0, m) ** .85, .10, .98); i = s_[k]; p = foot[k] + out[k] * (reach[k] * (.12 + .88 * t ** 1.3))[:, None] + UP * (top[k] * t)[:, None]
    az = a0[k] + rng.normal(0, 1.15, m); e = np.column_stack((np.cos(az), rng.normal(.14, .26, m) - .10 * (1 - t), np.sin(az))); e = unit(e); size = np.clip(.34 + .22 * rx[i], .38, .80) * (1.18 - .42 * t) * rng.uniform(.70, 1.30, m); kind = rng.random(m); dark = rng.random(m) < np.where(np.isin(np.asarray(spray)[i], ['spray_dark']), .80, .26) + .30 * (1 - t); pale = np.isin(np.asarray(spray)[i], ['spray_lime', 'spray_dry']) & (rng.random(m) < .55)
    names = np.where(kind < .56, np.where(dark, 'layer_d', np.where(pale, 'layer_o', 'layer_g')), np.where(dark, 'fan_d', 'fan_g')); side = unit(np.cross(e, UP)); v = np.cross(side, e); roll = np.where(kind < .56, rng.normal(0, .38, m), math.pi / 2 + rng.normal(0, .62, m)); v = v * np.cos(roll)[:, None] + side * np.sin(roll)[:, None]
    w = np.array([cards.info[q]['w'] for q in names]) * size; H = np.array([cards.info[q]['h'] for q in names]) * size; b = p - e * (w * .12)[:, None]; P = np.stack([b + e * (sx * w)[:, None] + v * (sy * H)[:, None] for sx, sy in ((0, -.5), (1, -.5), (1, .5), (0, .5))], 1); P[..., 1] = np.maximum(P[..., 1], (h[i] - .04)[:, None])
    N = unit(e * .55 + UP * (.45 + .45 * t)[:, None] + rng.normal(0, .26, (m, 3))); cards.add('PLANTS', P, np.repeat(N[:, None], 4, 1), cards.uv(names), shadow); count = m
    # shoots on the stems, twigs in the middle, big leaves near the ground
    k = np.nonzero(rng.random(K) < .62)[0]; q = foot[k] + out[k] * reach[k][:, None] + UP * (top[k] * .74)[:, None]; sz = np.clip(.30 + .13 * height[s_[k]], .34, .74) * rng.uniform(.7, 1.25, len(k)); nm = np.full(len(k), 'shoot_g'); count += upright(cards, rng, nm, q, sz, .34, shadow)
    k = np.nonzero(rng.random(n) < .55)[0]; q = np.column_stack((xz[k, 0] + rng.normal(0, .3, len(k)) * rx[k], h[k] + height[k] * rng.uniform(.05, .35, len(k)), xz[k, 1] + rng.normal(0, .3, len(k)) * rx[k])); count += upright(cards, rng, np.full(len(k), 'twig_a'), q, height[k] * rng.uniform(.42, .72, len(k)), .30, shadow)
    r = np.repeat(np.arange(n), np.clip((9 * rx * 1.6).astype(int), 7, 30)); m = len(r); a = rng.uniform(0, 2 * math.pi, m); d = rng.random(m) ** .5 * rx[r]; q = np.column_stack((xz[r, 0] + np.cos(a) * d, h[r] - .08, xz[r, 1] + np.sin(a) * d)); nm = np.where(rng.random(m) < .5, 'spray_dark', np.asarray(spray)[r]); count += upright(cards, rng, nm, q, rng.uniform(.30, .56, m) * np.clip(.6 + .16 * height[r], .65, 1.15), .45, shadow)
    return count


def upright(cards, rng, names, foot, size, lean, shadow=True):
    m = len(names)
    if not m: return 0
    a = rng.uniform(0, math.pi, m); u = np.column_stack((np.cos(a), np.zeros(m), np.sin(a))); g = unit(UP + np.column_stack((rng.normal(0, lean, m), np.zeros(m), rng.normal(0, lean, m)))); w = np.array([cards.info[q]['w'] for q in names]) * size; H = np.array([cards.info[q]['h'] for q in names]) * size
    P = np.stack([foot + u * (sx * w)[:, None] + g * (sy * H)[:, None] for sx, sy in ((-.5, 0), (.5, 0), (.5, 1), (-.5, 1))], 1); f = np.cross(u, g); f *= np.sign(rng.normal(size=m))[:, None]; N = unit(UP * .8 + f * .35 + rng.normal(0, .22, (m, 3))); cards.add('PLANTS', P, np.repeat(N[:, None], 4, 1), cards.uv(names), shadow); return m


def hanging(cards, rng, tops, face, size, shadow=False, names=None):
    """Vines: tops = points where they hang from, face = direction they look to"""
    m = len(tops)
    if not m: return 0
    names = np.full(m, 'vine_g') if names is None else np.asarray(names); f = unit(face + rng.normal(0, .25 if names[0] == 'vine_g' else .06, (m, 3)) * [1, 0, 1]); u = unit(np.cross(UP, f)); w, H = np.array([cards.info[q]['w'] for q in names]) * size, np.array([cards.info[q]['h'] for q in names]) * size * rng.uniform(.7, 1.2, m); P = np.stack([tops + f * .10 + u * (sx * w)[:, None] - UP * (sy * H)[:, None] + f * (.10 * sy) for sx, sy in ((-.5, 1), (.5, 1), (.5, 0), (-.5, 0))], 1)
    cards.add(cards.info[names[0]]['material'], P, np.repeat(unit(f * .5 + UP * .7)[:, None], 4, 1), cards.uv(names), shadow); return m


class Terrain:
    """Height anywhere: photo-square terrain inside, DEM5A outside."""
    def __init__(self, g, elev, dem_grid, to_grid): self.g, self.elev, self.grid, self.to_grid = g, elev, dem_grid, to_grid

    def height(self, xz):
        from scipy.ndimage import map_coordinates
        px = self.g.to_pixels(xz); inside = ((px > 4) & (px < 1788)).all(1); q = self.to_grid(px); h = map_coordinates(self.grid, [q[:, 1], q[:, 0]], order=1, mode='nearest') - self.elev.datum
        if inside.any(): h[inside] = self.elev.sample(xz[inside]) - self.elev.datum
        return h


def sight(terrain, forest_at, eyes, half, step=8.0, reach=1450.0, tree=10.0, cover=5.5):
    """Grid cells whose tree tops can be seen from any eye point."""
    n = int(2 * half / step); c = -half + (np.arange(n) + .5) * step; X, Z = np.meshgrid(c, c); xz = np.column_stack((X.ravel(), Z.ravel())); H = terrain.height(xz).reshape(n, n); F = forest_at(xz).reshape(n, n); seen = np.zeros((n, n), bool)
    az = np.linspace(0, 2 * math.pi, 1080, endpoint=False); r = np.arange(step, reach, step)[:, None]; D = np.stack((np.cos(az), np.sin(az)), -1)
    for e in eyes:
        x, z = e[0] + r * D[:, 0], e[2] + r * D[:, 1]; i, j = ((z + half) / step).astype(int), ((x + half) / step).astype(int); ok = (i >= 0) & (j >= 0) & (i < n) & (j < n); i, j = np.where(ok, i, 0), np.where(ok, j, 0)
        block = np.maximum.accumulate((H[i, j] + F[i, j] * cover - e[1]) / r, 0); before = np.vstack((np.full((1, len(az)), -9.0), block[:-1])); v = ok & ((H[i, j] + tree - e[1]) / r > before); seen[i[v], j[v]] = True
    from scipy.ndimage import binary_dilation
    return binary_dilation(seen, iterations=1), n


def tree_tops(g, xz):
    """(highest top that stays under the skyline of the onboard frames, height of the tops that were located, 0 = none) in metres above the ground"""
    d = np.load(g.SOURCE / 'tree_heights_2026.npz'); half, st = float(d['half']), float(d['step']); n = len(d['cap']); i = ((xz[:, ::-1] + half) / st).astype(int); ok = ((i >= 0) & (i < n)).all(1); i = np.clip(i, 0, n - 1)
    from scipy.ndimage import grey_dilation
    return np.where(ok, d['cap'][i[:, 0], i[:, 1]], 40.0), np.where(ok, grey_dilation(d['hit'], 3)[i[:, 0], i[:, 1]], 0.0)


LOCATED = [(334, -51, 10, 8.5, 22, 9.5, 2.2, 9.0, ['shii_a', 'kashi_a', 'kashi_b', 'konara_b']), (331, -42.5, 6.5, 5.5, 12, 8.9, 1.6, 8.5, ['kashi_a', 'kashi_b', 'shii_a', 'konara_a']), (316, -63, 9, 6, 11, 6.2, 1.8, 7.5, ['kashi_b', 'konara_a', 'shii_a']), (311.5, -70, 4.5, 4, 8, 5.0, 1.0, 6.0, ['kashi_a', 'konara_b']), (329.7, -33.7, .1, .1, 1, 9.4, 0, 13.0, ['sugi_a']),
           (296, -45, 6, 7, 14, 4.9, 1.0, 6.0, ['edge_a', 'konara_a', 'kunugi']), (313, -28, 9, 7, 14, 5.2, 1.4, 6.5, ['konara_a', 'kunugi', 'kashi_b']), (316, -95, 5, 2.2, 9, 8.5, 1.0, 9.5, ['kashi_b', 'shii_a', 'konara_b']), (327, -100, 7, 3.6, 14, 9.6, 1.4, 12.5, ['kashi_a', 'konara_a', 'shii_a', 'kashi_b']), (341, -104, 9, 5, 16, 10.4, 1.8, 14.0, ['kashi_a', 'konara_b', 'shii_a']), (302, -98.2, 6.5, 1.8, 12, 6.6, .8, 7.5, ['kashi_b', 'konara_a', 'shii_a', 'edge_a'])]


# The hillside that closes the view along the home straight is an old cut slope: benches at these heights (reddish lines in the GSI photo, the same heights in three sections of the height model), young trees in rows between them
STEPPED_SLOPE = shapely.Polygon([(-87, -64), (-87, 124), (-106, 124), (-130, 116), (-153, 98), (-172, 74), (-204, 48), (-212, -18), (-188, -34), (-162, -50), (-136, -68), (-110, -78)])
BENCHES = np.array([-20, 10.5, 23.0, 36.5, 47.5, 57.0, 66.0, 81.0, 93.0, 140.0])


def build(g, elev, terrain, add_mesh, extra_shrubs, keep_clear, placed=()):
    baked = g.SOURCE / 'textures/baked'; info = json.loads((baked / 'foliage.json').read_text()); cls = {k: v.astype('f4') / 255 for k, v in np.load(baked / 'classes.npz').items()}; n = cls['forest'].shape[0]; cards = Cards(info); rng = np.random.default_rng(20261223); stats = {}

    def look(name, xz):
        p = (g.to_pixels(xz) / 1792 * n).astype(int); ok = ((p >= 0) & (p < n)).all(1); p = np.clip(p, 0, n - 1); return np.where(ok, cls[name][p[:, 1], p[:, 0]], 0)

    def slope(xz, d=12.0):
        return np.hypot(terrain.height(xz + [d, 0]) - terrain.height(xz - [d, 0]), terrain.height(xz + [0, d]) - terrain.height(xz - [0, d])) / (2 * d)

    def wooded(xz):       # outside the photo there is no colour: hillsides are woods, flat ground is fields
        px = g.to_pixels(xz); inside = ((px > 0) & (px < 1792)).all(1); return np.where(inside, look('forest', xz) > .5, slope(xz) > .13).astype('f4')

    eyes = np.array([[*g.CENTER[i][[0]], float(elev.road_height(g.CENTER[i:i + 1])[0]) + 1.25, g.CENTER[i][1]] for i in range(0, len(g.CENTER), 50)]); half = 1440.0; seen, m = sight(terrain, wooded, eyes, half); mid = g.CENTER.mean(0)
    visible = lambda xz: seen[np.clip(((xz[:, 1] + half) / 8).astype(int), 0, m - 1), np.clip(((xz[:, 0] + half) / 8).astype(int), 0, m - 1)] & (abs(xz) < half - 8).all(1)
    paved = g.ALL_PAVED; shapely.prepare(paved); outer = g.OUTER; clear = keep_clear.buffer(1.2); shapely.prepare(clear)
    photo = g.to_world(np.array([[6, 6], [1786, 6], [1786, 1786], [6, 1786]])); x0, z0 = photo.min(0); x1, z1 = photo.max(0)

    def scatter(step, bx, jitter=.46):
        X, Z = np.meshgrid(np.arange(bx[0], bx[2], step), np.arange(bx[1], bx[3], step)); return np.column_stack((X.ravel(), Z.ravel())) + rng.uniform(-step * jitter, step * jitter, (X.size, 2))

    field = lambda xz, s, k: np.sin(xz[:, 0] / s + 1.7 * np.sin(xz[:, 1] / (s * 1.6) + k)) * np.cos(xz[:, 1] / (s * .9) + k * 2 + 1.3 * np.sin(xz[:, 0] / (s * 2.1)))
    # ---- woods on the photo square: crossed trees, denser close by
    b = paved.bounds; xz = scatter(3.7, (x0, z0, x1, z1)); keep = (look('forest', xz) > .45) & visible(xz) & ~land_cover.bare(xz) & ~shapely.contains_xy(land_cover.TERRACES, xz[:, 0], xz[:, 1]) & ~shapely.contains_xy(STEPPED_SLOPE, xz[:, 0], xz[:, 1]); xz = xz[keep]; d = shapely.distance(paved, shapely.points(xz)); far = np.linalg.norm(xz - mid, axis=1) > 330; keep = (d > 14) & ~(far & (rng.random(len(xz)) < .30)); xz, d = xz[keep], d[keep]
    kinds = np.array(['konara_a', 'konara_b', 'kunugi', 'kashi_a', 'kashi_b', 'edge_a', 'sugi_a', 'shii_a']); f1, f2 = field(xz, 34, 0), field(xz, 55, 2.0); W = np.stack((1 + .5 * f1, 1 + .5 * f1, .8 + .4 * f1, 1.2 - .8 * f1, 1.2 - .8 * f1, .5 + .5 * (d < 40), .015 + .30 * (f2 > .90) + .9 * ((xz[:, 0] < -72) & (xz[:, 1] < -62) & (xz[:, 1] > -150)), .50 + .40 * f2), 1); W = np.cumsum(W / W.sum(1, keepdims=True), 1); name = kinds[(rng.random((len(xz), 1)) > W).sum(1).clip(0, 7)]
    size = rng.uniform(.46, .84, len(xz)) * np.where(d < 45, .80, 1.0); hazy = (d > 105 + 30 * rng.random(len(xz))) | (xz[:, 0] < -62); yaw = rng.uniform(0, math.pi, len(xz)); H_ = terrain.height(xz)
    # heights from the video (26 Dec 2026): tops that were located in the skylines are used as they are, the other woods beyond 45 m are 9.5-15 m tall but never above the skyline; before, all of them were 5-10 m
    r2 = np.random.default_rng(26); base = np.array([info[k]['h'] for k in name]) * .83; cap, hit = tree_tops(g, xz); calm = lambda s, k: np.clip(.5 + .5 * field(xz, s, k) + r2.uniform(-.22, .22, len(xz)), 0, 1); want = np.where(d < 45, np.minimum(size * base * 1.30, cap + .2), np.minimum(14.5 + 7.0 * calm(9, .7), cap * (.98 + .10 * calm(7, 2.2)))); want = np.where(hit > 0, np.minimum(hit * (.97 + .13 * calm(7, 2.2)), cap * (1.0 + .06 * calm(7, 2.2)) + .2), want).clip(2.4, 25)
    # taller than 14.5 m: the crown keeps its shape and stands higher, but only behind other trees (seen from the circuit)
    to = unit(mid - xz); inner = np.minimum(look('forest', xz + to * 8) > .45, look('forest', xz + to * 17) > .45); up = np.where(d < 45, 0, np.maximum(0, want - 14.5) * np.where(inner, 1.0, .35)); H_ = H_ + up; want = np.minimum(want, 14.5); size = want / base; wide = size * np.where(size > 1.0, .82, 1.0) * r2.uniform(.92, 1.06, len(xz));      # neighbours of similar height and broad crowns: a calm edge against the sky as in the videos
    keep = (d < 45) | (r2.random(len(xz)) < .72)
    for q_, mat in ((keep & ~hazy, None), (keep & hazy, 'TREES_FAR')): crossed(cards, name[q_], xz[q_], H_[q_], yaw[q_], size[q_], sink=.17, material=mat, wide=wide[q_])
    stats['woods_trees'] = int(keep.sum()); stats['woods_tops_from_video'] = int((hit > 0).sum())
    # ---- trees behind the paddock that the photo does not show yet (grown since), located from the frames st 892-920: centre, half size, number, height of the tops above sea level zero of the track, pictures
    r3 = np.random.default_rng(904); located = 0
    for cx, cz, ax, az, k, top, span, tall, kinds_ in LOCATED:
        a = r3.uniform(0, 2 * math.pi, k); s = np.sqrt(r3.uniform(0, 1, k)); q = np.column_stack((cx + ax * s * np.cos(a), cz + az * s * np.sin(a))); nm = r3.choice(kinds_, k); H = tall * r3.uniform(.9, 1.1, k); y = top - span * s ** 4 * r3.uniform(.7, 1.3, k) - r3.uniform(0, .7, k) - H; f = H / (np.array([info[v]['h'] for v in nm]) * .95); crossed(cards, nm, q, y, r3.uniform(0, math.pi, k), f, sink=.05, wide=np.where(nm == 'sugi_a', f, f * r3.uniform(.75, .95, k))); located += k
    stats['located_trees'] = located
    # ---- the cut slope (frames st 80-140 and 620-660): bands of crowns along the contour above each bench, single trees in and between them, the wide lowest bench stays nearly bare
    from scipy.ndimage import gaussian_filter1d
    r4 = np.random.default_rng(640); zs = np.arange(124.0, -68.0, -3.0); xs = np.arange(-86.0, -212.0, -1.0); HX = terrain.height(np.column_stack((np.tile(xs, len(zs)), np.repeat(zs, len(xs))))).reshape(len(zs), len(xs)); n_r, tr = 0, []
    bands = [(b0 + part * (b1 - b0), hi, .05, .20) for b0, b1 in zip(BENCHES[2:-1], BENCHES[3:]) for part, hi in ((.08, 6.3), (.33, 5.6), (.58, 5.0), (.82, 4.0))] + [(12.2, 2.3, .22, .05), (14.6, 1.9, .35, .04), (17.2, 1.7, .45, .03), (20.0, 2.0, .35, .04)]      # height of the foot, height of the crowns, share of gaps, share of single trees
    for lv, hi, gap, single in bands:
        ok = (HX >= lv).any(1); cx = gaussian_filter1d(xs[np.argmax(HX >= lv, 1)], 1.1) + gaussian_filter1d(r4.normal(0, 1.6, len(zs)), 1.0); q = np.column_stack((cx, zs)); inside = ok & shapely.contains_xy(STEPPED_SLOPE, cx, zs); h = terrain.height(q); top = hi * (1 + .16 * field(q, 7, lv)) * (1 + gaussian_filter1d(r4.normal(0, .22, len(zs)), .8)); s_ = np.concatenate(([0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1)))) / 27.0 + r4.random(); uv = info[f'strip_{r4.integers(0, 4)}']['uv']; dv = uv[3] - uv[1]; tone_ = gaussian_filter1d(r4.normal(0, .5, len(zs)), 1.5)
        for k in range(len(zs) - 1):
            if not (inside[k] and inside[k + 1]) or abs(cx[k + 1] - cx[k]) > 5 or r4.random() < gap: continue
            P = np.array([[cx[k], h[k] - .7, zs[k]], [cx[k + 1], h[k + 1] - .7, zs[k + 1]], [cx[k + 1], h[k + 1] + top[k + 1], zs[k + 1]], [cx[k], h[k] + top[k], zs[k]]]); N = unit(np.array([[.70, .42, .1], [.70, .42, .1], [.25, 1.0 + .8 * tone_[k + 1], .1], [.25, 1.0 + .8 * tone_[k], .1]])); UV = np.array([[s_[k], uv[1] + .90 * dv], [s_[k + 1], uv[1] + .90 * dv], [s_[k + 1], uv[1] + .26 * dv], [s_[k], uv[1] + .26 * dv]]); cards.add('FOREST_BAND', P[None], N[None], UV[None]); n_r += 1
        for z in np.arange(-64, 122, 4.4):
            z += r4.uniform(-2, 2); x = np.interp(-z, -zs, cx) + r4.uniform(-2.2, 2.6)
            if np.interp(-z, -zs, inside.astype(float)) > .5 and r4.random() < single: tr.append((x, z, hi * r4.uniform(.80, 1.15)))
    X, Z = np.meshgrid(np.arange(-108, -86, 2.6), np.arange(-60, 122, 2.6)); q = np.column_stack((X.ravel(), Z.ravel())) + r4.uniform(-1.2, 1.2, (X.size, 2)); h = terrain.height(q); k = shapely.contains_xy(STEPPED_SLOPE, q[:, 0], q[:, 1]) & (h < 24) & (r4.random(len(q)) < np.where(h < 14, .05, .08 + .06 * field(q, 11, .4))); tr += [(x, z, r4.uniform(1.4, 2.9)) for x, z in q[k]]
    e = np.array(tr); q = e[:, :2]; cut_kinds = np.array(['konara_a', 'konara_b', 'kashi_a', 'kashi_b', 'shii_a', 'kunugi', 'edge_a']); nm = cut_kinds[r4.choice(7, len(q), p=[.17, .17, .20, .19, .13, .07, .07])]; f = e[:, 2] / (np.array([info[v]['h'] for v in nm]) * .83); crossed(cards, nm, q, terrain.height(q), r4.uniform(0, math.pi, len(q)), f, sink=.14, material='TREES_FAR', wide=f * r4.uniform(1.30, 1.75, len(q))); stats['cut_slope_trees'] = len(q); stats['cut_slope_bands'] = n_r
    # ---- distant hills: strips of forest facing the track
    pts = []
    for dist in np.arange(max(x1 - x0, z1 - z0) * .30, 1420, 17.0):
        k = int(2 * math.pi * dist / 76); a = (np.arange(k) + rng.uniform(0, 1)) * 2 * math.pi / k; pts.append(np.column_stack((mid[0] + np.cos(a) * dist, mid[1] + np.sin(a) * dist, a)))
    pts = np.vstack(pts); xz = pts[:, :2]; px = g.to_pixels(xz); outside = ~((px > 10) & (px < 1782)).all(1); keep = outside & visible(xz) & (wooded(xz) > .5); xz, a = xz[keep], pts[keep, 2]; t = np.column_stack((-np.sin(a), np.cos(a))); segs = 8; row = rng.integers(0, 4, len(xz)); sc = rng.uniform(.86, 1.12, len(xz)); shift = rng.random(len(xz))
    # 26 Dec 2026: the upper two thirds of the strip pictures are empty, so the woods on the hills were only some 3 m high; against the bare height model the skylines of the video need 17-22 m (scratch mount.py)
    xz = xz + np.column_stack((np.cos(a), np.sin(a))) * r2.uniform(-7, 7, len(xz))[:, None]; crown = lambda q: np.minimum(19.0 * (1 + .13 * field(q, 17, 1.0) + .07 * field(q, 6.5, 2.0)), np.maximum(tree_tops(g, q)[0], 7.0))      # uneven rows: equal ones drew contour lines on the mountains
    face = np.column_stack((-np.cos(a), np.zeros(len(a)), -np.sin(a))); r = np.array([info[f'strip_{k}']['uv'] for k in row], float); R = r[:, 3] - r[:, 1]; rows = (.32, .87, .995)      # empty part, crowns in their natural proportion, dark foot (only seen at the edge of a wood)
    for j in range(segs):
        e0, e1 = (j / segs - .5) * 91, ((j + 1) / segs - .5) * 91; A, B = xz + t * (e0 * sc)[:, None], xz + t * (e1 * sc)[:, None]; hA, hB = terrain.height(A), terrain.height(B); HA, HB = crown(A), crown(B); u0, u1 = j / segs + shift, (j + 1) / segs + shift
        for (y0, v0), (y1, v1) in (((lambda q: q - 11.0, rows[1]), (lambda q: q * 1.03, rows[0])), ((lambda q: q * 0 - 2.6, rows[2]), (lambda q: q - 11.0, rows[1]))):
            P = np.stack([np.column_stack((q[:, 0], hh + up_, q[:, 1])) for q, hh, up_ in ((A, hA, y0(HA)), (B, hB, y0(HB)), (B, hB, y1(HB)), (A, hA, y1(HA)))], 1); N = np.stack([face * .28 + UP * (.75 + .2 * (1 if v == rows[0] else 0)) for v in (v0, v0, v1, v1)], 1)
            UV = np.stack([np.column_stack((u, r[:, 1] + R * v)) for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))], 1); cards.add('FOREST_STRIP', P, N, UV)
    stats['hill_strips'] = len(xz)
    # ---- 3D scrub and small trees within 45 m of the asphalt, outside the lap
    near = (b[0] - 48, b[1] - 48, b[2] + 48, b[3] + 48); xz = scatter(2.5, near); d = shapely.distance(paved, shapely.points(xz)); free = ~shapely.intersects(clear, shapely.points(xz)) & ~shapely.contains(outer, shapely.points(xz)); wood, weed, grass, soil = (look(k, xz) for k in ('forest', 'weed', 'grass', 'soil')); mix = field(xz, 9, 1.0)
    steps_ = shapely.contains_xy(land_cover.TERRACES, xz[:, 0], xz[:, 1]); thick = free & ~steps_ & (d > 3.2) & (d < 46) & (wood > .42) & ~land_cover.bare(xz); lone = free & ~steps_ & (d > 5) & (d < 46) & ~thick & (weed + grass + .4 * soil > .55) & (rng.random(len(xz)) < .035 + .05 * (mix > .55)); sel = thick & (rng.random(len(xz)) < .80) | lone; st = land_cover.station(xz); out = ~shapely.contains(outer, shapely.points(xz)); share, lo, hi, pal = land_cover.shrubs(xz, d, st, out); zone = share >= 0; on = ~shapely.intersects(clear, shapely.points(xz)) & (d > 1.5); sel = np.where(zone, on & (rng.random(len(xz)) < share), sel); q, dq, tk, zn = xz[sel], d[sel], thick[sel], zone[sel]; zlo, zhi, zp = lo[sel], hi[sel], pal[sel]
    grown = tk & (dq > 7) & (rng.random(len(q)) < .22); rx = np.where(grown, rng.uniform(1.7, 2.7, len(q)), np.where(tk, rng.uniform(1.1, 1.9, len(q)), rng.uniform(.5, 1.2, len(q)))) * np.clip(.62 + dq / 18, .62, 1.0); rz = rx * rng.uniform(.70, 1.05, len(q)); lift = np.where(grown, rx * .75, 0.0); tall = rng.uniform(zlo, zhi); grown &= ~zn; rx = np.where(zn, np.clip(tall * rng.uniform(.40, .56, len(q)), .6, 2.5), rx); rz = np.where(zn, tall * .52, rz); lift = np.where(zn, 0, lift)
    west = q[:, 0] < g.to_world([[770, 900]])[0][0]; south = q[:, 1] > 12; reddish = (rng.random(len(q)) < np.where(west & south, .42, .03)); dry = ~reddish & (rng.random(len(q)) < np.where(tk, .03, .20)); r = rng.random(len(q)); spray = np.where(reddish, 'spray_red', np.where(dry, 'spray_dry', np.where(r < .42, 'spray_green', np.where(r < .74, 'spray_dark', 'spray_lime')))); r = rng.random(len(q))
    for i, mix_ in enumerate(land_cover.PALETTE.values()):
        top = np.cumsum([w for _, w in mix_]); zm = zn & (zp == i); spray = np.where(zm, np.array([k for k, _ in mix_])[np.searchsorted(top, r * .9999).clip(0, len(mix_) - 1)], spray)
    creep = [v for v in placed if v[4] == 'creeper']; vines = [v for v in placed if v[4] == 'vine']; placed = [v for v in placed if v[4] not in ('vine', 'creeper')]
    if creep: e = np.array([v[:4] + tuple(v[5:7]) for v in creep], float); stats['creepers'] = hanging(cards, rng, e[:, [0, 2, 1]], np.column_stack((e[:, 4], np.zeros(len(e)), e[:, 5])), e[:, 3], names=rng.choice(['creeper_a', 'creeper_b'], len(e)))
    # vines:      # vine: x, z, height of its top, size, 'vine', direction it faces
    if vines: e = np.array([v[:4] + tuple(v[5:7]) for v in vines], float); stats['vines'] = hanging(cards, rng, e[:, [0, 2, 1]], np.column_stack((e[:, 4], np.zeros(len(e)), e[:, 5])), e[:, 3])
    if len(placed):           # shrubs with a palette, next to objects (props.py): x, z, height, half width, palette
        e = np.array([v[:4] for v in placed], float); q = np.vstack((q, e[:, :2])); rx = np.append(rx, e[:, 3]); rz = np.append(rz, e[:, 2] * .5); lift = np.append(lift, np.zeros(len(e))); grown = np.append(grown, np.zeros(len(e), bool)); pick = []
        for v in placed: k_, w_ = zip(*land_cover.PALETTE[v[4]]); pick.append(rng.choice(k_, p=np.array(w_) / sum(w_)))
        spray = np.append(spray, pick)
    if len(extra_shrubs):     # shrubs traced from the onboard near the final corner
        e = np.asarray(extra_shrubs); q = np.vstack((q, e[:, :2])); rx = np.append(rx, e[:, 2] * .62); rz = np.append(rz, e[:, 2] * .52); lift = np.append(lift, np.zeros(len(e))); grown = np.append(grown, np.zeros(len(e), bool)); spray = np.append(spray, rng.choice(['spray_green', 'spray_dark', 'spray_lime'], len(e)))
    # nothing beside the track stands above the skyline of the video (26 Dec 2026: single tall bushes did)
    f = np.clip((tree_tops(g, q)[0] + .7) / np.maximum(lift + 2 * rz, .1), .40, 1.0); rx, rz, lift = rx * np.sqrt(f), rz * f, lift * f; stats['shrubs_lowered'] = int((f < .95).sum())
    h = elev.ground_height(q); leafy = grown | (spray == 'spray_red') | ((rng.random(len(q)) < .16) & (shapely.distance(paved, shapely.points(q)) > 15)); wl = ~leafy; stats['shrub_cards'] = bushy(cards, rng, spray[leafy], q[leafy], h[leafy], rx[leafy], rz[leafy], density=.8, floor=lift[leafy]) + wild(cards, rng, spray[wl], q[wl], h[wl], rx[wl] * 1.12, rz[wl] * 2.0); core = {'spray_green': 'bush_a', 'spray_dark': 'bush_c', 'spray_lime': 'bush_b', 'spray_red': 'red_a', 'spray_dry': 'bush_a'}; cn = np.array([core[s] for s in spray]); crossed(cards, cn, q, h + lift * .6, rng.uniform(0, 3, len(q)), np.where(wl, 1.30, 1.75) * rz / np.array([info[c]['h'] for c in cn]), sink=.03, shadow=True, turned=False); stats['shrubs'] = len(q)
    if grown.any():           # visible stems of the small trees
        k = np.nonzero(grown)[0]; s = rx[k] * .045; ang = np.arange(5) * 2 * math.pi / 5; ring = np.stack((np.cos(ang), np.sin(ang)), 1); P, T = [], []
        for c, (i, rr) in enumerate(zip(k, s)):
            for y, f in ((-.2, 1.25), (lift[i] + rz[i], .6)): P.append(np.column_stack((q[i, 0] + ring[:, 0] * rr * f, np.full(5, h[i] + y), q[i, 1] + ring[:, 1] * rr * f)))
            T += [[c * 10 + v, c * 10 + 5 + v, c * 10 + (v + 1) % 5] for v in range(5)] + [[c * 10 + (v + 1) % 5, c * 10 + 5 + v, c * 10 + 5 + (v + 1) % 5] for v in range(5)]
        add_mesh('VEG_STEMS', np.vstack(P), np.array(T), 'BARK')
    # ---- further scrub (45-170 m) on cards
    xz = scatter(5.2, (b[0] - 170, b[1] - 170, b[2] + 170, b[3] + 170)); d = shapely.distance(paved, shapely.points(xz)); g1 = look('weed', xz) + look('grass', xz); keep = (d > 46) & (d < 170) & visible(xz) & (rng.random(len(xz)) < .10 + .55 * (g1 > .5) * (field(xz, 14, 4.0) > .1)) & (look('gravel', xz) < .4) & (look('forest', xz) < .5) & ~shapely.intersects(clear, shapely.points(xz)); xz = xz[keep]
    crossed(cards, rng.choice(['bush_a', 'bush_b', 'bush_c', 'red_a'], len(xz), p=[.42, .30, .22, .06]), xz, terrain.height(xz), rng.uniform(0, 3, len(xz)), rng.uniform(.5, 1.15, len(xz)), sink=.05); stats['far_scrub'] = len(xz)
    # ---- quarry steps west of hairpin 1 and the slopes: shrubs on cards, dry tufts on bare ground
    xz = scatter(1.75, (-176, -70, -74, 136)); d = shapely.distance(paved, shapely.points(xz)); side, row = land_cover.hedge(xz); thin = .55 + .45 * np.sin(xz[:, 1] / 11 + row * 2.1) * np.cos(xz[:, 1] / 4.3 + row); keep = shapely.contains_xy(land_cover.TERRACES, xz[:, 0], xz[:, 1]) & ~shapely.contains_xy(STEPPED_SLOPE, xz[:, 0], xz[:, 1]) & (d > 14) & np.where(abs(side) < 2.9, rng.random(len(xz)) < .62 + .4 * thin, rng.random(len(xz)) < .62 + .25 * thin) & visible(xz) & ~shapely.intersects(clear, shapely.points(xz)); xz, side = xz[keep], side[keep]; r = rng.random(len(xz)); far_ = d[keep] > 42
    tall = np.where(abs(side) < 2.9, rng.uniform(1.8, 4.6, len(xz)), rng.uniform(1.6, 4.0, len(xz))); names = np.array(['edge_a', 'kashi_a', 'konara_a', 'kashi_b', 'bush_a', 'bush_c', 'bush_b'])[np.searchsorted([.20, .40, .52, .62, .80, .94], r)]; H_ = terrain.height(xz); yaw = rng.uniform(0, 3, len(xz))
    for tree in (True, False):
        m = np.isin(names, ['edge_a', 'kashi_a', 'konara_a', 'kashi_b']) == tree; crossed(cards, names[m], xz[m], H_[m], yaw[m], tall[m] * (1.15 if tree else 1.0) / np.array([info[k]['h'] for k in names[m]]), sink=.10, planes=2, material='TREES_FAR' if tree else None)
    stats['terrace_shrubs'] = len(xz)
    # ---- small dry tufts on the brown slopes
    n_ = 0
    for zone, step in ((land_cover.NW_SLOPE, .74), (land_cover.HILL, .70), (land_cover.WEST_HEATH, .74)):
        q = scatter(step, zone.bounds, .30); dq = shapely.distance(paved, shapely.points(q)); q = q[shapely.contains_xy(zone, q[:, 0], q[:, 1]) & (dq > 4.5) & (dq < 40) & (rng.random(len(q)) < .60 + .3 * field(q, 6, 1.3)) & ~shapely.intersects(clear, shapely.points(q))]; nm = rng.choice(['heath_a', 'heath_b', 'heath_c', 'tuft_c', 'tuft_d'], len(q), p=[.34, .30, .22, .08, .06]); hh = rng.uniform(.20, .46, len(q)) * np.where(rng.random(len(q)) < .08, 1.8, 1)
        crossed(cards, nm, q, elev.ground_height(q), rng.uniform(0, 3, len(q)), hh / np.array([info[k]['h'] for k in nm]) * 1.25, sink=.12, lod=220.0); n_ += len(q)
    stats['slope_tufts'] = n_
    # ---- grass: a dense carpet of single tufts beside the asphalt, thinner with distance
    gc = Cards(info, 38.0); near_clear = clear.buffer(-.7); shapely.prepare(near_clear); total = 0; eye_tree = land_cover._TREE; low = np.array(['tuft_s', 'tuft_t']); mid_ = np.array(['tuft_a', 'tuft_b', 'tuft_e', 'tuft_c', 'tuft_d'])
    for step, d0, d1, planes in ((.40, .10, 3.2, 2), (.60, 3.2, 8.5, 2), (1.0, 8.5, 20, 1), (1.7, 20, 38, 1)):
        xz = scatter(step, (b[0] - d1, b[1] - d1, b[2] + d1, b[3] + d1), .5); d = shapely.distance(paved, shapely.points(xz)); keep = (d > d0) & (d <= d1) & ~shapely.intersects(near_clear, shapely.points(xz)); xz, d = xz[keep], d[keep]; out = ~shapely.contains(outer, shapely.points(xz)); st = land_cover.station(xz)
        cover, H, dry, reed, broad, flower = land_cover.grass(xz, d, st, out); gv, fo, ro = (look(k, xz) for k in ('gravel', 'forest', 'rock')); patch = field(xz, 5.5, .6) + .5 * field(xz, 2.1, 3.0); cover = cover * np.where(out, np.clip(1.25 - gv * 1.6, 0, 1) * (1 - .5 * fo) * (1 - .5 * ro), 1) * (.86 + .16 * patch) * np.clip(.55 + d / .7, 0, 1)
        keep = rng.random(len(xz)) < cover; xz, d, H, dry, reed, broad, flower, patch = (v[keep] for v in (xz, d, H, dry, reed, broad, flower, patch)); n_ = len(xz); r = rng.random(n_); u = np.clip(dry + .16 * patch + rng.normal(0, .17, n_), 0, .999); H = H * rng.uniform(.70, 1.25, n_) * (1 + .14 * patch) * np.clip(.62 + d / 2.6, .62, 1)
        name = mid_[np.searchsorted([.20, .38, .56, .80], u)].astype('U8'); short = H < .34; name[short] = low[(u[short] > .36).astype(int)]; m = r < flower; name[m] = np.where(rng.random(m.sum()) < .8, 'tuft_o', 'tuft_f'); r3 = rng.random(n_) / np.clip(1 + .45 * patch, .3, 1.8); pw, pp = (v * k for v, k in zip(land_cover.plumes(xz), (.22, .42))); hs, cs, fs = land_cover.growth(xz); m = r3 < pw; name[m] = 'tuft_w'; m2 = (r3 >= pw) & (r3 < pw + pp); name[m2] = 'tuft_p'; m3 = (r3 >= pw + pp) & (r3 < pw + pp + fs); name[m3] = np.where(rng.random(m3.sum()) < .55, 'tuft_o', 'tuft_v'); H = np.where(m | m2, np.clip(H, .42, .58), np.where(m3, np.clip(H, .30, .42), H)); m = m | m3; m = (r >= flower) & (r < flower + broad) & ~m & ~m2; name[m] = np.array(['broad_a', 'broad_b', 'broad_c'])[rng.integers(0, 3, m.sum())]; m = (r >= flower + broad) & (r < flower + broad + reed); name[m] = np.where(u[m] < .42, 'reed_g', np.where(rng.random(m.sum()) < .5, 'reed_a', 'reed_b')); q_ = rng.random(n_); m = (q_ < hs) & ~is_white(name); name[m] = np.array(['heath_a', 'heath_b', 'heath_c'])[rng.integers(0, 3, m.sum())]; H = np.where(m, np.clip(H * 1.15, .34, .80), H); m = q_ < cs; name[m] = np.where(rng.random(m.sum()) < .5, 'cane_a', 'cane_b'); m = rng.random(n_) < land_cover.shade(xz) * 1.1 - .05; name[m] = rng.choice(['shade_a', 'shade_b', 'shade_c', 'shade_d'], m.sum(), p=[.40, .22, .16, .22]); H = np.where(m, rng.uniform(.42, .95, n_), H); is_reed = np.char.startswith(name, 'reed') | np.char.startswith(name, 'cane'); is_low = np.char.startswith(name, 'tuft_s') | np.char.startswith(name, 'tuft_t')
        iw, ih = np.array([info[v]['w'] for v in name]), np.array([info[v]['h'] for v in name]); k = np.where(is_reed, rng.uniform(.62, .95, n_), np.where(np.char.startswith(name, 'broad'), H * 1.5 / ih, H / (ih * np.where(is_low, .78, .66)))).clip(.35, 1.5); w = iw * np.clip(k, .55, 1.4) * rng.uniform(1.0, 1.35, n_) * (1.0 if planes == 2 else 1.5); h_ = ih * k
        i = eye_tree.query(xz)[1]; toward = np.arctan2(g.CENTER[i, 1] - xz[:, 1], g.CENTER[i, 0] - xz[:, 0]); yaw = rng.uniform(0, math.pi, n_) if planes == 2 else toward + math.pi / 2 + rng.uniform(-.7, .7, n_); keep_far = rng.random(n_) < (.42 if d1 < 4 else .55 if d1 < 9 else 1)
        for p_ in range(planes):
            a = yaw + p_ * (math.pi / 2 + rng.uniform(-.25, .25, n_)); u_ = np.column_stack((np.cos(a), np.sin(a))); A, B = xz - u_ * w[:, None] / 2, xz + u_ * w[:, None] / 2; hA, hB = elev.ground_height(A), elev.ground_height(B); hm = elev.ground_height(xz); hA, hB = np.clip(hA, hm - .5 * w, hm + .5 * w), np.clip(hB, hm - .5 * w, hm + .5 * w); sway = rng.normal(0, .11, (n_, 2)) * h_[:, None]
            low_l, low_r = np.column_stack((A[:, 0], hA - .05, A[:, 1])), np.column_stack((B[:, 0], hB - .05, B[:, 1])); up = np.column_stack((sway[:, 0], h_, sway[:, 1])); P = np.stack((low_l, low_r, low_r + up, low_l + up), 1); N = np.tile(UP, (n_, 4, 1)) + np.column_stack((u_[:, 0], np.zeros(n_), u_[:, 1]))[:, None] * np.array([-.22, .22, .22, -.22])[None, :, None]; UV = gc.uv(name)
            for m, lod in ((keep_far, 300.0), (~keep_far, 125.0)): gc.add('GRASS_CARD', P[m], unit(N[m]), UV[m], False, lod)
        total += n_
    stats['grass_tufts'] = total; stats['grass_triangles'] = gc.flush(add_mesh)
    stats['triangles'] = cards.flush(add_mesh); return stats
