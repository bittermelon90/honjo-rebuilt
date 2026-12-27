"""What covers the ground around the track, read from the onboard videos of 2026. 2026-12-24

The orthophoto is older than the videos (bare slopes, grey terraces), so near the track these zones take over: make_ground.py uses adjust() for
colours, vegetation.py uses shrubs() and grass() for plants. st = station of the nearest centre-line point, d = distance from the asphalt.
"""
import numpy as np
import shapely
from shapely import contains_xy
from shapely.geometry import Polygon
from scipy.spatial import cKDTree
import geometry as g

_TREE = cKDTree(g.CENTER)
TERRACES = Polygon([(-164, -50), (-118, -62), (-79, -52), (-76.5, -20), (-77, 40), (-80, 135), (-172, 135)])                       # old quarry steps west of hairpin 1: rock bands and rows of shrubs
NW_SLOPE = Polygon([(-79, -52), (-66, -44), (-42, -51), (-10, -66), (18, -79), (30, -96), (20, -108), (-20, -92), (-60, -72), (-84, -78)])   # brown slope with separate dry tufts
CUT_SLOPE = Polygon([(44, -101), (62, -116), (84, -124), (108, -124), (104, -134), (70, -130), (40, -114)])
N_SLOPE = Polygon([(128, -95), (176, -101), (250, -101), (250, -113), (200, -117), (128, -126)])                                          # brown slope along the east straight
S_BANK = Polygon([(-62, 8.2), (67, 8.2), (67, 24), (-62, 24)])
PIT_BANK = Polygon([(60, 8), (196, 8), (196, 24), (60, 24)])                                                                     # slope in front of the white containers


HEDGES = (-196., -183., -170., -154., -140., -126., -111., -98., -86.)      # rows of shrubs on the edges of the steps, x at z = 20


def hedge(xz):
    """distance (m, east positive) to the nearest row of shrubs on the quarry steps, and the number of the row"""
    u = xz[:, 0] + 14 * (xz[:, 1] + 50) / 160 - 6.1; q = u[:, None] - np.array(HEDGES); k = abs(q).argmin(1); return q[np.arange(len(u)), k], k


def station(xz): return g.STATIONS[_TREE.query(xz, workers=-1)[1]]


# steep slopes under reddish brown dead growth (frames st 460-476, 556-708, 828-900); dead canes left of the straight after hairpin 3 (st 704-740); white-flowered bands
HILL = Polygon([(172.5, -103.5), (187, -105.5), (193, -110.4), (209, -111.2), (234, -110.6), (246, -107.8), (262, -102.8), (286, -101.5), (292, -128), (173, -128)]); WEST_HEATH = Polygon([(54, -105.5), (62, -110.5), (74, -115.5), (86, -121.5), (100, -127), (98, -134), (70, -131), (52, -122)])
CANES = Polygon([(61.5, -112.4), (68, -113.8), (73, -115.4), (79, -118.2), (86, -121.8), (85, -128.0), (76, -126.5), (68, -122.5), (60.5, -118.5)]); CREST_REEDS = Polygon([(175, -116.6), (189, -117.0), (212, -118.2), (236, -117.6), (243, -114.6), (244, -118.2), (232, -121.2), (189, -121.0), (175, -121.0)])


def heath(xz):
    """0..1 on the brown slopes"""
    from shapely import distance, points
    q = np.zeros(len(xz)); near_ = (xz[:, 0] > -90) & (xz[:, 0] < 300) & (xz[:, 1] < -45)
    if near_.any():
        p = points(xz[near_]); v = np.zeros(near_.sum())
        for a, k in ((HILL, 1.0), (NW_SLOPE, .80), (WEST_HEATH, .85)): v = np.maximum(v, k * np.where(contains_xy(a, xz[near_, 0], xz[near_, 1]), ramp(distance(a.exterior, p), 0, 1.8), 0))
        q[near_] = v
    return q


def ridge_soil(xz, only=None):
    """1 on heaps of bare earth (geometry.RIDGES marked 'soil'), 0 from their foot on"""
    from shapely import distance, points
    q = np.zeros(len(xz)); p = points(xz)
    for r, line in g.RIDGES:
        if r.get('soil') and (only is None or r['name'] in only): q = np.maximum(q, 1 - ramp(distance(line, p), r['reach_m'] * .72, r['reach_m'] * 1.02))
    return q


def patches(xz):
    """slow -1..1 pattern, spots of 2-4 m"""
    x, z = xz.T; return (np.sin(1.7 * x + .6 * z) + np.sin(-1.1 * x + 2.1 * z + 1) + np.sin(.7 * x - 1.3 * z + 2) + .6 * np.sin(3.1 * x + 2.7 * z)) / 2.6


def exit_bank(xz):
    """(earth, share of green on it) for the bank behind the tyre wall of hairpin 2: heaped earth, half overgrown (frames st 772-830)"""
    q = ridge_soil(xz, ('HP2_exit_bank',)); return q, q * ramp(patches(xz), .10, .95)      # mostly bare on the upper part (frames st 806-836, 26 Dec 2026; before three quarters green)


def bank_north(xz):
    """1 on the filled bank north of the S bends (car park edge)"""
    from shapely import distance, points
    q = np.zeros(len(xz)); p = points(xz)
    for r, line in g.RIDGES:
        if r['name'].startswith('North_bank'): q = np.maximum(q, 1 - ramp(distance(line, p), 9, 13))
    return q


_COVER = {}


def cover(xz):
    """what the videos show at these points (1 m cells): green = (G-R)/(G+R) (0 green, -.05 dry, -.1 bare earth), light = brightness relative to the asphalt (85),
    dark = share of dark plants, flower = share of pale blossom, seen = 0..1 how far to trust it"""
    from scipy.ndimage import gaussian_filter, map_coordinates
    if not _COVER:
        z = np.load(g.SOURCE / 'textures/cover2026.npz'); w = z['seen'].astype('f4'); w = np.where(w > .35, w, 0); C = {k: z[k].astype('f4') for k in ('rgb', 'dark', 'flower')}; R, G, B = (gaussian_filter(np.nan_to_num(C['rgb'][..., i]) * w, .6) for i in range(3)); n = gaussian_filter(w, .6) + 1e-6
        f = dict(green=(G - R) / np.maximum(G + R, 1e-3), light=(R + G + B) / 3 / n, blue=B / np.maximum(R + G + B, 1e-3) * 3, dark=gaussian_filter(np.nan_to_num(C['dark']) * w, .6) / n, flower=gaussian_filter(np.nan_to_num(C['flower']) * w, .6) / n); have = n > .25
        for k in f:           # cells no camera saw take over their neighbours, wider and wider
            v = np.where(have, f[k], 0); m = have.astype('f4')
            for q in (1.5, 3, 6, 12, 30): a, b = gaussian_filter(v, q), gaussian_filter(m, q); hole = m < .5; v = np.where(hole & (b > .02), a / np.maximum(b, 1e-6), v); m = np.where(hole & (b > .02), 1, m)
            f[k] = v
        f['seen'] = np.clip(gaussian_filter(have.astype('f4'), 1.2), 0, 1); _COVER.update(f, x0=float(z['x0']), z0=float(z['z0']))
    q = [xz[:, 1] - _COVER['z0'] - .5, xz[:, 0] - _COVER['x0'] - .5]; return {k: map_coordinates(v, q, order=1, mode='constant' if k == 'seen' else 'nearest', cval=0) for k, v in _COVER.items() if k not in ('x0', 'z0')}


def light(xz, d):
    """factor for the ground colour and how far to use it"""
    c = cover(xz); want = np.interp(c['green'], [-.12, -.05, .0], [88, 82, 72]); return np.clip(c['light'] / want, .74, 1.30), c['seen'] * ramp(d, .5, 1.4) * .85


def ramp(v, a, b): return np.clip((v - a) / (b - a), 0, 1)


def win(v, a, b, s=5.0): return ramp(v, a - s / 2, a + s / 2) * (1 - ramp(v, b - s / 2, b + s / 2))


def island(xz):
    """index of the island a point stands on, -1 outside"""
    k = np.full(len(xz), -1)
    for i, p in enumerate(g.ISLANDS): k[contains_xy(p, xz[:, 0], xz[:, 1])] = i
    return k


def adjust(w, xz, d, out, st):
    """Replace class weights (flat arrays) by the 2026 cover. out = outside the track outline."""
    x, z = xz.T; [w.setdefault(k, np.zeros(len(x), 'f4')) for k in ('rock', 'heath', 'mound')]

    def put(m, **new):
        for k in w: w[k] = w[k] * (1 - m)
        for k, v in new.items(): w[k] = w[k] + m * v
    infield = ~out & (d > 0); bare = infield * win(x, 178, 232, 6) * ramp(-z, 60, 66) * ramp(d, .8, 2.4)                          # brown mound between the east straight and the final corner
    m = infield * .92; spill = (w['gravel'] + w['soil'] + w['forest']) * m
    for k in ('gravel', 'soil', 'forest'): w[k] = w[k] * (1 - m)
    w['grass'] = w['grass'] + spill * .72; w['weed'] = w['weed'] + spill * .28; put(bare * .85, soil=.80, weed=.20)
    o = out.astype('f4'); _h = abs(hedge(xz)[0]); _r = 1 - ramp(_h, 1.6, 3.2); _t = o * contains_xy(TERRACES, x, z) * .92; put(_t * _r, forest=.85, weed=.15); put(_t * (1 - _r), forest=.45, weed=.28, soil=.17, rock=.10); put(o * contains_xy(NW_SLOPE, x, z) * ramp(d, 3, 6) * .85, soil=.60, weed=.32, rock=.08)
    put(o * contains_xy(CUT_SLOPE, x, z) * ramp(d, 3, 6) * .6, soil=.35, weed=.65); put(o * contains_xy(S_BANK, x, z) * ramp(d, 2, 5) * .8, soil=.42, weed=.36, grass=.18, rock=.04)
    put(o * win(st, 148, 214) * ramp(d, 2, 3.2) * (1 - ramp(d, 10, 13)) * .9, forest=.85, weed=.15); put(o * win(st, 670, 724) * ramp(d, 3, 4.2) * (1 - ramp(d, 14, 18)) * .95, forest=.90, weed=.10)
    put(o * win(st, 0, 915) * (1 - ramp(d, 2.2, 3.4)) * .75, grass=.66, weed=.34); put(o * win(st, 118, 150) * (1 - ramp(d, 2.6, 4.5)) * .8, soil=.45, weed=.45, rock=.10)
    put(o * bank_north(xz) * ramp(d, 1.5, 4) * .92, soil=.34, weed=.40, grass=.18, forest=.08); put(o * win(st, 814, 893) * ramp(d, 1.5, 2.8) * (1 - ramp(d, 16, 20)) * .92, soil=.74, weed=.14, forest=.12)     # north bank; brown slope along the east straight
    put(o * contains_xy(PIT_BANK, x, z) * ramp(d, .6, 2) * .85, grass=.34, weed=.42, soil=.24)
    c = cover(xz); gr = c['green']; a = np.where(out, ramp(gr, -.046, .002), ramp(gr, -.062, -.012)); b = 1 - ramp(gr, -.118, -.052); fo = ramp(c['dark'], .30, .85) * .75 * out; m = c['seen'] * ramp(d, .15, .9) * .92; put(m, grass=a * (1 - fo), soil=b * (1 - fo), weed=(1 - a - b).clip(0, 1) * (1 - fo), forest=fo); put(contains_xy(ISLE7_SOIL, x, z) * ramp(d, .05, .5) * .9, soil=.45, mound=.42, grass=.13); put(ridge_soil(xz) * ramp(d, .2, .8) * .97, mound=.80, weed=.20); put(ridge_soil(xz, ('HP2_heap', 'HP2_heap_south')) * ramp(d, .2, .8) * .97, mound=1.0); eb, eg = exit_bank(xz); put(eg * .92 * ramp(d, .2, .8), grass=.55, weed=.45); put(eb * ramp(2.6 - d, 0, .9) * .95, grass=.88, weed=.12); hz = heath(xz) * o * .88
    put(hp2_verge(xz, d, st) * .5, mound=.45, weed=.30, grass=.25)
    put((island(xz) == 2) * ramp(106 - xz[:, 0], 0, 8) * .75, grass=.94, weed=.06)      # west half of that island: fresh green (frames st 590-624)
    put((island(xz) == 6) * .95, soil=.34, weed=.02, rock=.64)                   # bare ground behind the marks inside the final corner (frames st 904-920)
    for k in ('soil', 'weed', 'gravel', 'rock'): mv = w[k] * hz; w[k] = w[k] - mv; w['heath'] = w['heath'] + mv


SHORT = shapely.union_all([Polygon([(170, -47), (232, -47), (232, -5), (170, -5)]), g.ISLANDS[3].intersection(Polygon([(140, -50), (186, -50), (186, -75), (175.5, -74), (174.1, -71.8), (172.8, -70.2), (171.1, -68.8), (168.6, -67.2), (165, -65.8), (161.5, -65.4), (150, -65.4), (140, -65)]))])      # grass cut short: around the covers inside the final corner, in front of the tyre wall at the exit of hairpin 2 (frames st 484-510)


def _window(X, Z, box):
    j0, j1 = np.searchsorted(X[0], (box[0], box[2])); i0, i1 = np.searchsorted(Z[:, 0], (box[1], box[3])); return np.s_[i0:i1, j0:j1]


def layers(mask, X, Z, d, st):
    """Corrections of the layer mask (H x W x 4 bytes: grass, weed, soil, gravel) that only change where the 3D grass grows and which plants, not the colour. The shader mixes the ground details with the same mask, so the sum of a point is kept.
    1. inside the final corner the grass is short up to the covers, bare beside the white line (frames st 420-470, 960-1020); 2. ears everywhere on the strips of cogon grass (the pale ears look like soil in the averaged colours)"""
    from shapely import distance, points
    out = mask.copy(); p = g.ISLANDS[4]; s = _window(X, Z, p.bounds); x, z = X[s], Z[s]; xz = np.column_stack((x.ravel(), z.ravel())); k = contains_xy(p, xz[:, 0], xz[:, 1]).reshape(x.shape) * ramp(z, -50, -46); m = mask[s].astype('f4')
    south = ramp(st[s], 900, 930); spots = patches(xz).reshape(x.shape); wide = 1 + 1.3 * (1 - ramp(st[s], 1002, 1014)); bare = south * np.maximum(1 - ramp(d[s] + .35 * spots, .9, 1.7), .55 * ramp(spots, -.35, .25) * (1 - ramp(d[s], 1.5 * wide, 2.2 * wide)))
    w = m[..., 1]; new = m.copy(); new[..., 0] = m[..., 0] + w * .90 + m[..., 2] * .5; new[..., 1] = w * .10; new[..., 2] = m[..., 2] * .20; new = new * (1 - bare[..., None]) + np.array([30, 0, 225, 0], 'f4') * bare[..., None]
    new *= (m.sum(-1) / np.maximum(new.sum(-1), 1))[..., None]; out[s] = np.clip(m + (new - m) * k[..., None], 0, 255).astype(mask.dtype)
    s = _window(X, Z, (146, -84, 182, -63)); x, z = X[s], Z[s]; xz = np.column_stack((x.ravel(), z.ravel())); eb, eg = (q.reshape(x.shape) for q in exit_bank(xz)); on = contains_xy(g.ISLANDS[3], xz[:, 0], xz[:, 1]).reshape(x.shape)      # bank after the S bends: CSP grows grass wherever the grass or weed layer is above about a tenth, the factor of the soil layer does not help -> rubble without any of both, short grass in front (frames st 806-836)
    m = out[s].astype('f4'); front = on * (1 - eb) * ramp(z, -72, -74); new = m.copy(); new[..., 0] = m[..., 0] + .85 * m[..., 1]; new[..., 1] = .15 * m[..., 1]; m = m + (new - m) * front[..., None]
    earth = ramp(eb, .35, .60) * (1 - .8 * ramp(eg, .55, .85)); full = m.sum(-1, keepdims=True); m = m + (np.array([0, 0, 1, 0], 'f4') * full - m) * earth[..., None]; out[s] = np.clip(m, 0, 255).astype(mask.dtype)
    for q in (PLUME_L, PLUME_R):
        s = _window(X, Z, q.bounds); x, z = X[s], Z[s]; f = contains_xy(q, x.ravel(), z.ravel()); k = np.zeros(x.size, 'f4'); k[f] = ramp(distance(q.exterior, points(np.column_stack((x.ravel(), z.ravel()))[f])), .1, .5); k = (k.reshape(x.shape) * (d[s] > 0))[..., None]; m = out[s].astype('f4'); out[s] = np.clip(m + (np.array([140, 100, 12, 3], 'f4') - m) * k, 0, 255).astype(mask.dtype)
    return out


TINT = (((-84, -108, 32, -44), NW_SLOPE, 'x', 40, 39, (.96, 1.0, 1.10)), ((200, -86, 232, -50), 4, 'z', -56, -61, (1.19, 1.30, 1.60)), ((54, -58, 112, -32), 2, 'x', 108, 100, (.95, 1.06, 1.36)),
        ((148, -106, 192, -88), Polygon([(150, -86), (158, -91), (168, -93.4), (180, -95), (190, -97), (190, -105), (150, -105)]), 'x', 150, 157, (.80, .89, .75)),
        ((74, -58, 90, -53), g.ISLANDS[2].intersection(g.ISLANDS[2].exterior.buffer(1.15)), 'x', 90, 87, (.80, .74, .67)))      # window, island or area, fades in along, from, to, factor: earth bank before the final corner, fresh grass before hairpin 3, grass under the log wall opposite hairpin 2, bare earth beside the kerb before hairpin 3 (video against game, boxes at st 584-600, 820-828, 480, 600)


def tint(base, X, Z):
    """last corrections of the ground colour from pictures of the game beside the video"""
    out = base.astype('f4')
    for box, i, axis, a, b, k in TINT: s = _window(X, Z, box); x, z = X[s], Z[s]; v = x if axis == 'x' else z; f = ramp(v * np.sign(b - a), a * np.sign(b - a), b * np.sign(b - a)) * contains_xy(g.ISLANDS[i] if isinstance(i, int) else i, x.ravel(), z.ravel()).reshape(x.shape); out[s] *= 1 + (np.array(k, 'f4') - 1) * f[..., None]
    return np.clip(out, 0, 255).astype(base.dtype)


# plants standing where the frames show them (feet cast on the terrain, 24 Dec 2026): corners x,z; share of ground covered, height range in metres, palette. The last entry that contains a point counts.
AREAS = [
    ('south bank front', [(-64, 7), (62, 7), (62, 12.4), (-64, 12.4)], .035, .6, 1.2, 'mix'), ('south bank rear', [(-66, 12.4), (66, 12.4), (66, 20.5), (-66, 20.5)], .13, .7, 1.7, 'mix'), ('south bank east', [(96, 9), (131, 9), (131, 22), (96, 22)], .20, .8, 1.8, 'ridge'),
    ('north-west slope', [(-79, -52), (-66, -44), (-42, -48), (-10, -62), (12, -78), (6, -95), (-20, -96), (-60, -76), (-84, -78)], .045, .8, 1.9, 'mix'), ('big shrub', [(-49, -51.3), (-36, -53.4), (-31, -56.6), (-33, -61.5), (-50, -58)], 1.0, 2.7, 3.7, 'dark'), ('small shrub', [(-25.5, -62.8), (-16.5, -66.8), (-18, -69.8), (-27, -65.8)], .9, 1.3, 2.0, 'green'),
    ('hedge hp1', [(-69.3, 10), (-69.6, 0), (-69.3, -10), (-68.7, -18), (-67.4, -26), (-64.8, -32.4), (-61.6, -36), (-65, -42), (-73, -35), (-77, -18), (-77, 12)], 1.0, 2.6, 4.2, 'green'), ('hedge hp1 south', [(-69.3, 10), (-77, 12), (-77, 24), (-64, 24), (-64, 13)], .8, 1.8, 3.2, 'dark'),
    ('thicket shoulder', [(0, -73), (12, -79.5), (10, -90), (-6, -84)], .42, 1.2, 2.2, 'green'), ('thicket hp3', [(14, -80.4), (21, -84), (27.5, -87.2), (33, -90.2), (39, -93.9), (45, -98.3), (49.3, -101.2), (50.8, -103.0), (50.5, -109.5), (47, -114), (39, -111), (25, -104), (12, -95), (9, -87)], 1.0, 2.8, 5.0, 'dark'),
    ('east of the thicket', [(56, -105.6), (72, -112.6), (84, -119.6), (81, -122), (66, -116), (57, -111)], .60, .8, 1.9, 'green'), ('straw slope', [(57, -111), (66, -116), (81, -122), (78, -130), (56, -122)], .24, .8, 1.8, 'green'), ('dark trees', [(82, -120.4), (95, -121.6), (101, -127), (84, -130)], 1.0, 3.6, 5.8, 'dark'),
    ('bank under the screens', [(95, -119), (112, -114.6), (124, -106), (132, -92), (140, -93), (130, -112), (114, -121), (100, -126)], .12, .8, 1.7, 'mix'), ('bush under the screens', [(109.6, -117.8), (111.5, -116.8), (115, -114.8), (118.8, -112.6), (120.6, -115), (116, -118.8), (111.5, -120.6)], 1.0, 2.0, 2.9, 'dark'), ('bush at the wall', [(94.4, -120.2), (101.6, -119.8), (104.0, -121.4), (103.2, -124.2), (95.0, -124.0)], 1.0, 4.6, 6.2, 'dark'),
    ('north slope', [(132, -95), (170, -99.5), (186, -108), (250, -109.5), (250, -115), (200, -117.4), (130, -124)], .006, .5, 1.0, 'dark'), ('green belt', [(176, -100.7), (186, -100.2), (210, -100), (236, -100), (246, -100.8), (248, -104), (236, -108.8), (214, -109.8), (196, -109.2), (181, -105.4)], .012, .5, .9, 'dark'),
 ('hill group west', [(199, -114.2), (206, -113.4), (218, -113.6), (227, -114.8), (225, -118.8), (208, -119.6), (200, -117.6)], .95, 1.5, 2.8, 'dark'), ('hill group east', [(241, -112.4), (250, -109.8), (262, -107.6), (266, -110.4), (258, -116.2), (246, -118), (240, -116.6)], .95, 1.6, 3.0, 'dark'), ('hill east trees', [(258, -116), (261, -108), (263, -104.8), (274, -100.8), (288, -97.9), (298, -98.0), (299, -107), (288, -112), (270, -118), (252, -121)], 1.0, 3.0, 5.6, 'dark'), ('hill bush', [(184, -119.5), (189, -119.5), (189, -124), (184, -124)], 1.0, 1.6, 2.6, 'dark'),
    ('slope above corner 3', [(4, -80), (13, -82.0), (20, -84.6), (25, -92), (31, -103), (27, -109), (14, -102.5), (5, -95), (-3, -88)], .46, .9, 2.2, 'mix'), ('crest above corner 3', [(2, -99.0), (14, -103.5), (24, -108.8), (33, -114.6), (38, -117.6), (36, -122.5), (22, -114.6), (0, -104.5)], .80, 1.6, 3.4, 'mix'), ('trees at the terrace edge', [(37, -116.8), (47, -121.4), (56, -125.6), (66, -131.0), (76, -137), (72, -141), (50, -131), (36, -123.4)], 1.0, 4.2, 7.4, 'dark'),      # needed heights along the lines of sight of st 652-684 (26 Dec 2026)
    ('north crest', [(199, -119.0), (232, -118.6), (250, -115.6), (285, -110.5), (285, -127), (199, -129)], .82, 1.9, 3.9, 'dark')]
BARE = [Polygon(p) for p in ([(-79, -52), (-66, -44), (-42, -51), (-10, -66), (9, -79), (7, -92), (0, -99), (-20, -94), (-60, -74), (-84, -78)], [(122, -92), (176, -99), (250, -99), (250, -113), (200, -117), (128, -126)], [(56, -105), (84, -119), (82, -130), (57, -124)], [(-62, 5), (131, 5), (131, 24), (-62, 24)])]            # no woods here
SHRUBS = [(960, 1076, 8, 24, .24, .9, 2.0, 'mix'), (720, 762, 10, 22, .30, 1.4, 3.0, 'dark'), (762, 800, 8, 16, .12, 1.0, 2.0, 'mix')]            # st0, st1, d0, d1, ... where no area applies


def bare(xz):
    m = np.zeros(len(xz), bool)
    for p in BARE: m |= contains_xy(p, xz[:, 0], xz[:, 1])
    return m


PALETTE = {'crest': (('spray_red', .86), ('spray_green', .09), ('spray_dark', .05)), 'thicket': (('spray_dark', .44), ('spray_green', .46), ('spray_lime', .10)), 'light': (('spray_lime', .45), ('spray_green', .45), ('spray_dark', .10)), 'green': (('spray_green', .60), ('spray_lime', .20), ('spray_dark', .20)), 'dark': (('spray_dark', .58), ('spray_green', .37), ('spray_lime', .05)),
           'mix': (('spray_green', .42), ('spray_lime', .20), ('spray_dark', .26), ('spray_dry', .12)), 'ridge': (('spray_red', .24), ('spray_green', .38), ('spray_dark', .26), ('spray_dry', .12))}


# The bank left of the exit of hairpin 3 lies in the shade of the trees above it: low dark growth from the ground up (frames st 676-708)
SHADE = Polygon([(12.0, -81.0), (20.0, -83.6), (26.9, -86.5), (32.9, -90.0), (38.6, -93.2), (44.0, -96.0), (50.1, -99.3), (49.0, -103.2), (45.0, -107.4), (35, -106), (24, -100), (15, -93), (9, -86)])


def shade(xz):
    from shapely import distance, points
    q = np.zeros(len(xz)); m = contains_xy(SHADE, xz[:, 0], xz[:, 1])
    if m.any(): q[m] = ramp(distance(SHADE.exterior, points(xz[m])), 0, .9)
    return q


def shrubs(xz, d, st, out):
    """share, lowest and highest height, palette number for points outside; share is -1 where no zone applies"""
    share, lo, hi, pal = np.full(len(xz), -1.0), np.zeros(len(xz)), np.zeros(len(xz)), np.zeros(len(xz), int)
    for a, b, d0, d1, s, h0, h1, p in SHRUBS: m = out & (st >= a) & (st < b) & (d >= d0) & (d < d1); share[m], lo[m], hi[m], pal[m] = s, h0, h1, list(PALETTE).index(p)
    for _, q, s, h0, h1, p in AREAS: m = out & contains_xy(Polygon(q), xz[:, 0], xz[:, 1]); share[m], lo[m], hi[m], pal[m] = s, h0, h1, list(PALETTE).index(p)
    m = (shade(xz) > 0) & (d < 9.0); share[m], lo[m], hi[m] = .16, .5, 1.1          # the face of the bank carries no trees
    return share, lo, hi, pal


# outside: st0, st1, d0, d1, cover, height, dry share, reeds, leafy weeds, flowers      (height in metres of the leaves; dry share only counts where the videos show nothing)
ISLE7_SOIL = Polygon([(36.5, -6.9), (41.3, -6.9), (43.8, -7.9), (45.1, -10.2), (45.5, -12.8), (43.5, -12.8), (41, -11.5), (38, -10.2), (36.2, -8.2)])      # red-brown bare soil at the corner of the small island (frames st 76-100)
GRASS_OUT = [(0, 60, 0, 1.5, .95, .30, .25, .00, .05, .00), (0, 60, 1.5, 40, .90, .52, .34, .00, .05, .01), (60, 118, 0, 1.5, .90, .28, .40, .00, .05, .00), (60, 118, 1.5, 40, .80, .48, .50, .00, .06, .00), (118, 150, 0, 2.0, .60, .20, .66, .00, .02, .00), (118, 150, 2.0, 40, .70, .40, .60, .00, .04, .00),
             (150, 214, 0, 40, 1.0, .25, .15, .00, .05, .00), (214, 264, 0, 2.5, 1.0, .36, .30, .00, .04, .00), (214, 264, 2.5, 8, .95, .55, .45, .10, .03, .00), (214, 264, 8, 40, .30, .38, .80, .02, .02, .00), (600, 672, 0, 1.6, .95, .24, .25, .00, .03, .02), (600, 672, 1.6, 40, .28, .40, .72, .04, .02, .00),
             (672, 706, 0, 2.2, 1.0, .27, .20, .00, .03, .00), (672, 706, 2.2, 40, .95, .55, .30, .06, .16, .00), (706, 730, 0, 3.6, 1.0, .36, .18, .00, .06, .00), (706, 730, 3.6, 40, .92, .78, .45, .14, .08, .00), (730, 762, 0, 1.2, 1.0, .36, .25, .00, .04, .00), (730, 762, 1.2, 40, .95, .66, .40, .14, .16, .00),
             (762, 802, 0, 1.0, .95, .34, .55, .00, .03, .00), (762, 802, 1.0, 40, .95, .62, .56, .10, .09, .00), (802, 846, 0, 1.2, .90, .30, .55, .00, .04, .00), (802, 846, 1.2, 40, .80, .46, .70, .03, .04, .00), (846, 893, 0, 1.4, .90, .28, .45, .00, .06, .00), (846, 893, 1.4, 40, .85, .48, .55, .02, .16, .00), (893, 922, 0, 1.4, .95, .36, .40, .00, .08, .00), (893, 922, 1.4, 40, .92, .70, .55, .06, .10, .00)]
#          island: cover, height, dry share, flowers
GRASS_IN = {0: (1.0, .16, .20, .00), 7: (1.0, .17, .18, .00), 1: (1.0, .18, .22, .00), 2: (1.0, .26, .26, .00), 3: (1.0, .20, .26, .00), 4: (.80, .22, .55, .00), 5: (1.0, .16, .5, .0), 6: (.10, .12, .45, .0), 8: (1.0, .26, .14, .00)}
STRAW = Polygon([(56, -106.5), (70, -113), (84, -120), (82, -127), (70, -128), (56, -122)]); NW_TALL = Polygon([(-66, -37), (-60, -35.5), (-50, -39.8), (-38, -47.5), (-28, -54.6), (-30, -57.5), (-46, -51), (-58, -47), (-68, -43)]); STALKS = Polygon([(-14, -62.5), (2, -71.2), (20, -81.5), (18, -85), (0, -76), (-16, -66)])


GREEN_BELT = Polygon([(170, -99.6), (186, -99.2), (210, -99.2), (236, -99.2), (246, -100), (248, -104), (236, -108.0), (214, -108.8), (196, -108.0), (181, -104.6)]); SCREEN_FOOT = Polygon([(97, -118), (112, -112), (124, -104), (132, -91.5), (176, -96.5), (174, -103.5), (134, -101), (132, -104), (100, -124)])


# Dense silky ears (cogon grass, brome) beside the middle straight, as in the frames st 508-620: ivory in the east, more pinkish beige towards corner 3. (zone, x where it is all ivory, x where mostly pink, cover)
PLUME_L = Polygon([(91, -50.6), (95, -53.4), (98, -54.1), (106, -52.8), (114, -51.5), (122, -50.0), (130, -48.5), (140, -46.6), (150, -46.3), (158, -46.4), (159, -41.0), (150, -39.5), (138, -39.3), (120, -40.0), (106, -41.0), (96, -43.5), (89, -48.5)])
PLUME_R = Polygon([(59.5, -63.0), (66, -65.3), (72, -67.3), (78, -68.5), (86, -68.8), (95, -68.0), (103, -66.9), (104, -69.5), (92, -72.6), (80, -72.6), (72, -70.6), (64, -67.6), (59, -65.2)])


def plumes(xz):
    """shares of ivory and pinkish beige ear tufts"""
    from shapely import distance, points
    a, b = np.zeros(len(xz)), np.zeros(len(xz)); x = xz[:, 0]; near_ = (x > 50) & (x < 170) & (xz[:, 1] < -34) & (xz[:, 1] > -80); q = points(xz[near_])
    if near_.any():
        l, r = (np.where(contains_xy(p, xz[near_, 0], xz[near_, 1]), ramp(distance(p.exterior, q), 0, .9), 0) for p in (PLUME_L, PLUME_R)); xx = x[near_]; ivory = ramp(xx, 90, 108); a[near_] = l * (.25 + 1.20 * ivory) + r * .22; b[near_] = l * (.40 - .28 * ivory) + r * .36
    return a, b


PITIN_SLOPE = Polygon([(184, -99.5), (204, -98.5), (240, -98.5), (250, -106), (244, -126), (186, -126)])      # slope beside the pit entry: olive green, few brown tufts (frames st 868-908)


def growth(xz):
    """shares of brown dead tufts, dead canes, and small white flowers"""
    x, z = xz.T; h = .86 * heath(xz); h = np.maximum(h, .34 * contains_xy(GREEN_BELT, x, z)); h = np.maximum(h, .30 * contains_xy(SCREEN_FOOT, x, z)); h = np.where(contains_xy(PITIN_SLOPE, x, z), .30 * h, h); h = np.maximum(h, (.18 + .26 * ramp(x, 5, 30)) * contains_xy(S_BANK, x, z)); c = .92 * contains_xy(CANES, x, z); w_, p_ = plumes(xz); return np.where(c > 0, 0, h), c, np.clip(.60 * w_ + .30 * p_, 0, .30)


def hp2_verge(xz, d, st):
    """1 on the strip outside hairpin 2 between the white line and the covered tyres: brown, cut short, 1-3 m wide (frames st 428-468)"""
    return ((island(xz) == 4) & (d < 3.4) & (((st > 420) & (st < 480)) | ((st > 1030) & (st < 1050)))).astype('f4')


def tyre_distance(xz):
    """distance to the rows of tyres on the islands"""
    from shapely import distance, points
    from shapely.geometry import LineString, MultiLineString
    rows = MultiLineString([LineString(g.to_world(q['points'])) for q in g.TRACE['tyre_groups']] + [LineString([(0., 400.), (1., 400.)])]); return distance(rows, points(xz))


def grass(xz, d, st, out):
    """cover, height, dry share, reed share, leafy share, flower share"""
    n = len(xz); x, z = xz.T; r = np.tile(np.array([.70, .50, .45, .0, .04, .0]), (n, 1))
    for a, b, d0, d1, *v in GRASS_OUT: r[out & (st >= a) & (st < b) & (d >= d0) & (d < d1)] = v
    k = island(xz)
    for i, (c, h, dry, fl) in GRASS_IN.items(): r[k == i] = (c, h, dry, 0, .01, fl)
    m = (k == 2) & (x < 104); r[m, 1] = .34; r[m, 2] = .18            # west half of the island left of the middle straight: knee-high green grass (frames st 590-624)
    m = (k == 1) & (z < -16.5); r[m, 1] = .33                          # taller along the back straight
    for q, h, reed in ((STRAW, 1.15, .55), (NW_TALL, .62, .10), (STALKS, .62, .30)): m = out & contains_xy(q, x, z) & (d > 1.2); r[m, 1] = h; r[m, 3] = reed; r[m, 0] = 1.0
    c = cover(xz); w = c['seen']; gr = c['green']; r[:, 2] = r[:, 2] * (1 - w) + (1 - np.where(out, ramp(gr, -.066, .006), ramp(gr, -.090, -.022))) * w; earth = (1 - ramp(gr, -.128, -.062)) * w; r[:, 0] *= 1 - .72 * earth; r[:, 1] *= 1 - .25 * earth                    # colour of the real place: green or dry, bare earth lets few tufts grow
    fl = ramp(c['flower'], .08, .36) * w * ((k == 2) | (k == 3)) * ramp(d, .6, 1.6); fl = fl * ~((x > 134) & (z < -57.5) & (z > -74)); _pw, _pp = plumes(xz); fl = fl * np.clip(1 - 2.2 * (_pw + _pp), 0, 1); r[:, 5] = np.maximum(r[:, 5], .62 * fl); m = fl > .3; r[m, 1] = np.maximum(r[m, 1], .32)
    m = shade(xz) > .3; r[m, 0] = 1.0
    m = contains_xy(ISLE7_SOIL, x, z); r[m, 0] = .12; r[m, 1] = .16
    m = out & contains_xy(GREEN_BELT, x, z); r[m] = (1.0, .48, .46, .03, .24, .0); m = out & contains_xy(CREST_REEDS, x, z); r[m] = (1.0, .9, .9, .75, .0, .0); m = out & contains_xy(SCREEN_FOOT, x, z) & (d > 1.0); r[m, 0] = 1.0; r[m, 1] = np.clip(r[m, 1], .42, .58); r[m, 3] = .06; r[m, 4] = np.maximum(r[m, 4], .12)
    m = out & contains_xy(PITIN_SLOPE, x, z) & (d > 1.0); r[m, 0] = 1.0; r[m, 1] = np.where(x[m] > 214, .66, .50); r[m, 2] = np.clip(r[m, 2] * .95 + .08, 0, 1); r[m, 3] = np.minimum(r[m, 3], .03); r[m, 4] = .15
    m = out & contains_xy(S_BANK, x, z) & (d > 2.4); r[m, 0] = 1.0; r[m, 1] = .60 + .13 * patches(xz[m]); r[m, 2] = .46; r[m, 3] = .15; r[m, 4] = .24      # knee-high weeds and dry stalks on the bank left of the home straight (frames st 60-140)
    m = k >= 0; r[m, 1] *= .48 + .52 * ramp(d[m], 1.0, 4.5)      # mown along the edge: the white lines behind the islands stay visible from the car (rows st 232, 660, 672)
    e_ = tyre_distance(xz); low_ = hp2_verge(xz, d, st) > .5; r[low_] = (.85, .11, .62, 0, .02, 0); m = (e_ > .25) & (e_ < 1.35) & ~low_; r[m, 0] = 1.0; r[m, 1] = np.maximum(r[m, 1], .46); r[m, 3] = np.maximum(r[m, 3], .16)      # nobody mows beside the tyres
    e = ridge_soil(xz); m = e > .5; r[m] = (.07, .22, .5, 0, .02, 0); m = (e > .02) & ~m; r[m, 0] *= .6; eb, eg = exit_bank(xz); eg = np.maximum(eg, eb * ramp(2.6 - d, 0, .9)); m = eb > .5; r[m, 0] = .08 + .80 * eg[m]; r[m, 1] = .26; r[m, 4] = .16; m = (eb > .02) & (d < 2.3); r[m, 0] = 1.0; r[m, 1] = .26; r[m, 4] = .10                          # bare heaps, a few tufts
    return r.T
