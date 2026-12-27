"""Ground and road textures for the ksMultilayer materials. 2026-12-23

python source/make_ground.py details|near|far|road [...]      (cached in source/textures/baked)
Wide maps carry colour (GSI orthophoto classes, retinted towards the May onboard), detail textures come from
foliage_blender.py renders and are normalised to a mean of 0.5, so albedo = base * detail * 2 (magicMult 2).
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, map_coordinates, distance_transform_edt, zoom
from scipy.spatial import cKDTree
import geometry as g, dds
import land_cover
from shapely.geometry import LineString

TEX = g.SOURCE / 'textures'; RAW = TEX / 'foliage_raw'; OUT = TEX / 'baked'; OUT.mkdir(exist_ok=True)
WINDOW = (-80.0, -152.5, 410.0, 205.0)      # x0, z0, width, depth (m) shared by the road and near-ground maps
PHOTO_PX = 1792
ISLANDS = None


def noise(rng, shape, sigma):
    """Fast smooth noise: small grid, smoothed, enlarged."""
    k = max(1, int(min(sigma) / 3)) if np.iterable(sigma) else max(1, int(sigma / 3)); sg = np.array(sigma if np.iterable(sigma) else (sigma, sigma), float) / k
    small = gaussian_filter(rng.normal(size=(shape[0] // k + 4, shape[1] // k + 4)).astype('f4'), sg, mode='reflect'); small /= small.std()
    if k == 1: return small[:shape[0], :shape[1]]
    return zoom(small, k, order=1)[:shape[0], :shape[1]]


def sm(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)


def polygon_mask(poly, w, h, to_px):
    im = Image.new('L', (w, h)); d = ImageDraw.Draw(im)
    for p in getattr(poly, 'geoms', [poly]):
        if p.geom_type != 'Polygon': continue
        d.polygon([tuple(q) for q in to_px(np.asarray(p.exterior.coords))], fill=255)
        for r in p.interiors: d.polygon([tuple(q) for q in to_px(np.asarray(r.coords))], fill=0)
    return np.asarray(im) > 0


# ------------------------------------------------------------------ detail textures
def normalise(im, contrast=1.0, flatten=60):
    a = im.astype('f4') / 255; low = np.stack([gaussian_filter(a[..., c], flatten, mode='wrap') for c in range(3)], -1)
    mean = a.reshape(-1, 3).mean(0); a = a / (low * .55 + mean * .45)     # keep part of the patchiness, avoid obvious repeats
    a = a / a.reshape(-1, 3).mean(0); return np.clip((1 + (a - 1) * contrast) * .5, 0, 1)


def details():
    for name, contrast in (('g_grass', 1.05), ('g_weed', 1.0), ('g_soil', 1.1), ('g_gravel', .9)):
        a = normalise(np.asarray(Image.open(RAW / f'{name}.png').convert('RGB')), contrast); dds.write(OUT / f'd{name[1:]}.dds', np.rint(a * 255).astype('uint8'), linear=False)
    c = np.asarray(Image.open(RAW / 'g_canopy.png').convert('RGB')).astype('f4'); m_ = c.reshape(-1, 3).mean(0); c = np.clip((m_ + .40 * (c - m_)) * [.86, .88, .86], 0, 255).astype('uint8'); dds.write(OUT / 'canopy.dds', c)      # the wooded hills look smooth and dark green from the track (rows st 740-780)
    # asphalt: rounded chippings in dark binder, with a matching normal map (1.6 m tile)
    rng = np.random.default_rng(5); n, T = 2048, 1.6; m = 205; j = (np.stack(np.meshgrid(np.arange(m), np.arange(m)), -1).reshape(-1, 2) + rng.uniform(0, 1, (m * m, 2))) * T / m % T
    x = (np.arange(n) + .5) * T / n; X = np.stack(np.meshgrid(x, x), -1).reshape(-1, 2).astype('f4'); d, i = cKDTree(j, boxsize=T).query(X, k=2, workers=-1)
    size = rng.uniform(.0016, .0046, len(j)); size[rng.random(len(j)) < .32] *= .45; stone = sm((size[i[:, 0]] - d[:, 0]) / .0016 + .3).reshape(n, n); tone = np.exp(rng.normal(0, .26, len(j)))[i[:, 0]].reshape(n, n)
    fine = rng.normal(0, 1, (n, n)); lum = .70 + stone * (.62 * tone - .02) + .07 * gaussian_filter(fine, .7, mode='wrap') * 2 + .012 * gaussian_filter(fine, 60, mode='wrap') * 200
    holes = gaussian_filter((rng.random((n, n)) > .9993).astype('f4'), 2.4, mode='wrap'); lum -= np.clip(holes * 14, 0, .35)
    lum = lum / lum.mean(); lum = (1 + .44 * (lum - 1)) * .5; tint = np.array([1.012, 1.0, .985])     # contrast and warmth as in the 5/17 frames
    dds.write(OUT / 'd_asphalt.dds', np.rint(np.clip(lum[..., None] * tint, 0, 1) * 255).astype('uint8'), linear=False)
    h = gaussian_filter(stone * (.6 + .4 * tone), .8, mode='wrap'); nx = (np.roll(h, 1, 1) - np.roll(h, -1, 1)) * .9; ny = (np.roll(h, 1, 0) - np.roll(h, -1, 0)) * .9
    v = np.stack((nx, ny, np.ones_like(h)), -1); v /= np.linalg.norm(v, axis=-1, keepdims=True); dds.write(OUT / 'd_asphalt_nm.dds', np.rint((v * .5 + .5) * 255).astype('uint8')[::2, ::2], linear=False)
    Image.fromarray(np.rint(np.clip(lum, 0, 1) * 255).astype('uint8')[:512, :512]).save(OUT / 'preview_asphalt.png')


# ------------------------------------------------------------------ ground colour and mask
TARGET = {'grass': (85, 87, 37), 'weed': (101, 91, 63), 'soil': (123, 113, 101), 'gravel': (128, 122, 113), 'forest': (50, 55, 33), 'rock': (76, 74, 69), 'heath': (104, 84, 71), 'mound': (120, 85, 60)}      # greener and less grey than the photo, as in 2026


def classes(px, shape, res, seed):
    """Soft class weights from the orthophoto; feature noise keeps borders patchy instead of blurred."""
    photo = np.asarray(Image.open(TEX / 'gsi_terrain.png').convert('RGB')).astype('f4'); rng = np.random.default_rng(seed)
    soft = np.stack([gaussian_filter(photo[..., c], .8) for c in range(3)]); s = [map_coordinates(soft[c], [px[..., 1] - .5, px[..., 0] - .5], order=1, mode='nearest') for c in range(3)]
    R, G, B = s; L = (R + G + B) / 3; f1, f2 = noise(rng, shape, .35 / res), noise(rng, shape, 1.6 / res)
    gr = (G - (R + B) / 2) / L + .012 * f1 + .010 * f2; br = (R - B) / L + .016 * f1 + .012 * f2; Ln = L + 4 * f1 + 4 * f2
    forest = sm((88 - Ln) / 16) * sm((gr + .005) / .03); grey = sm((.13 - (np.maximum(R, np.maximum(G, B)) - np.minimum(R, np.minimum(G, B))) / L) / .05 + .2) * sm((Ln - 112) / 18)
    soil = sm((br - .13) / .09) * sm((Ln - 92) / 18); grass = sm((gr - .010) / .035); rest = 1 - forest
    grey = grey * rest; rest = rest - grey; soil = soil * rest * (1 - .5 * grass); rest = rest - soil; grass = grass * rest; weed = rest - grass
    Lm = gaussian_filter(L, 9 / res * .5) if L.size < 3e7 else L; shade = np.clip((L / np.maximum(Lm, 1)) ** .8, .78, 1.28)
    return dict(forest=forest, gravel=grey, soil=soil, grass=grass, weed=weed), shade, np.stack(s, -1), (f1, f2), rng


def compose(w, shade, photo, keep=.18):
    tot = sum(w.values()); base = sum(w[k][..., None] * np.array(TARGET[k], 'f4') for k in w) / tot[..., None]
    base = base * (1 - keep) + photo * np.array([1.12, 1.06, .92]) * keep; base = np.clip(base * shade[..., None], 0, 255)
    m = np.stack((w['grass'] + .35 * w['forest'], w['weed'] + .15 * w['forest'] + .55 * w.get('heath', 0), w['soil'] + .5 * w['forest'] + .45 * w.get('heath', 0) + w.get('mound', 0), w['gravel'] + w.get('rock', 0)), -1) / tot[..., None]
    return np.rint(base).astype('uint8'), np.rint(np.clip(m, 0, 1) * 255).astype('uint8')


def far():
    n = 2048; c = (np.arange(n) + .5) * PHOTO_PX / n; px = np.stack(np.meshgrid(c, c), -1); w, shade, photo, _, _ = classes(px, (n, n), 864 / n, 3); xz = g.to_world(px.reshape(-1, 2)); to_px = lambda q: g.to_pixels(q) * n / PHOTO_PX; d = distance_transform_edt(~polygon_mask(g.ALL_PAVED, n, n, to_px)) * 864 / n; out = ~polygon_mask(g.OUTER, n, n, to_px); flat = {k: v.ravel() for k, v in w.items()}; land_cover.adjust(flat, xz, d.ravel(), out.ravel(), land_cover.station(xz)); w = {k: v.reshape(n, n) for k, v in flat.items()}; fa, how = land_cover.light(xz, d.ravel()); fa, how = fa.reshape(n, n), how.reshape(n, n); shade = shade * (1 - how) + fa * how; photo = photo * (1 - how[..., None]) + sum(w[k][..., None] * np.array(TARGET[k], 'f4') for k in w) * how[..., None]
    np.savez_compressed(OUT / 'classes.npz', **{k: np.rint(v * 255).astype('uint8') for k, v in w.items()})      # used by vegetation.py
    q_ = xz.reshape(-1, 2); hill = polygon_mask(land_cover.TERRACES.buffer(4), n, n, to_px).astype('f4'); hd = (abs(land_cover.hedge(q_)[0]) < 2.6).reshape(n, n) * hill      # quarry steps: green rows, grey rock with weeds between, May haze
    for k_ in w: w[k_] = w[k_] * (1 - .85 * hill)
    w['forest'] = w['forest'] + .85 * hd; w['rock'] = w.get('rock', 0 * hill) + .06 * (hill - hd); w['weed'] = w['weed'] + .19 * (hill - hd); w['forest'] = w['forest'] + .60 * (hill - hd)
    base, mask = compose(w, shade, photo, .35); hz = gaussian_filter(hill, 6)[..., None]; base = np.clip(base * (1 - .10 * hz) + np.array([5, 7, 7]) * hz, 0, 255).astype('uint8'); dds.write(OUT / 'ground_far.dds', base); dds.write(OUT / 'ground_far_mask.dds', mask, linear=False)
    Image.fromarray(base).resize((700, 700)).save(OUT / 'preview_far.png'); print('far mask mean', (mask.reshape(-1, 4).mean(0) / 255).round(2))


def tufts(rng, P, d, res, to_px, W, H):
    """light and dark spots of the small dry tufts growing in rows on the bare slopes (factor on the colour)"""
    m = Image.new('L', (W, H), 128); dr = ImageDraw.Draw(m)
    for zone, step in ((land_cover.NW_SLOPE, .80), (land_cover.N_SLOPE, .95)):
        x0, z0, x1, z1 = zone.bounds; X, Z = np.meshgrid(np.arange(x0, x1, step), np.arange(z0, z1, step)); q = np.column_stack((X.ravel(), Z.ravel())) + rng.normal(0, step * .22, (X.size, 2)); q = q[land_cover.contains_xy(zone, q[:, 0], q[:, 1]) & (rng.random(len(q)) < .80)]; p = to_px(q)
        for (x, y), r in zip(p, rng.uniform(1.0, 2.4, len(p))): dr.ellipse((x - r, y - r + 1.5, x + r, y + r + 1.5), fill=84); dr.ellipse((x - r, y - r, x + r, y + r), fill=int(rng.integers(140, 176)))
    f = gaussian_filter(np.asarray(m).astype('f4') / 128, .7); return 1 + (f - 1) * np.clip((d - 3) / 2, 0, 1)


def near():
    W, H = 4096, 2048; x0, z0, ww, hh = WINDOW; res = ww / W; X, Z = np.meshgrid(x0 + (np.arange(W) + .5) * res, z0 + (np.arange(H) + .5) * res); P = np.stack((X, Z), -1)
    w, shade, photo, (f1, f2), rng = classes(g.to_pixels(P.reshape(-1, 2)).reshape(H, W, 2), (H, W), res, 4); to_px = lambda q: (q - [x0, z0]) / res
    paved = polygon_mask(g.ALL_PAVED, W, H, to_px); outer = polygon_mask(g.OUTER, W, H, to_px); infield = outer & ~paved; d = distance_transform_edt(~paved) * res
    # asphalt, cars and paint of the photo bleed over the edge: within 1.5 m use only grass/soil classes
    fix = sm((1.7 - d) / .8); shade = shade * (1 - fix) + fix; w['forest'] = w['forest'] * (1 - .9 * infield) * (1 - fix); spill = w['gravel'] * fix; w['gravel'] = w['gravel'] - spill; w['weed'] = w['weed'] + spill * .6; w['soil'] = w['soil'] + spill * .4
    # the infield is kept shorter and greener than the banks in the onboard; banks are dry and wild
    k = .55 * infield; move = w['weed'] * k; w['weed'] = w['weed'] - move; w['grass'] = w['grass'] + move; k = .38 * (~outer); move = w['grass'] * k; w['grass'] = w['grass'] - move; w['weed'] = w['weed'] + move
    q = 4; Pc = P[::q, ::q].reshape(-1, 2); st = land_cover.station(Pc).reshape(H // q, W // q).repeat(q, 0).repeat(q, 1); flat = {k_: v.ravel() for k_, v in w.items()}; land_cover.adjust(flat, P.reshape(-1, 2), d.ravel(), ~outer.ravel(), st.ravel()); w = {k_: v.reshape(H, W) for k_, v in flat.items()}; fa, how = land_cover.light(Pc, d[::q, ::q].ravel()); fa, how = (gaussian_filter(v.reshape(H // q, W // q).astype('f4').repeat(q, 0).repeat(q, 1), 3) for v in (fa, how)); shade = shade * (1 - how) + (fa + .05 * f1) * how; photo = photo * (1 - how[..., None]) + sum(w[k_][..., None] * np.array(TARGET[k_], 'f4') for k_ in w) * how[..., None]
    strip = sm(1.15 - d / np.clip(.38 + .20 * f2 + .16 * f1, .12, 1.1)) * .9; worn = strip * (~paved)          # worn earth along the asphalt
    for q in w: w[q] = w[q] * (1 - worn)
    w['soil'] = w['soil'] + worn; photo = photo * (1 - fix[..., None]) + np.array([112, 108, 78]) * fix[..., None]
    base, mask = compose(w, shade, photo, .16); mask = land_cover.layers(mask, X, Z, d, st); base = land_cover.tint(base, X, Z); mott = 1 + .055 * f2 + .045 * noise(rng, (H, W), 7 / res); base = np.clip(base * (mott * tufts(rng, P, d, res, to_px, W, H))[..., None], 0, 255).astype('uint8')
    sd = gaussian_filter(land_cover.shade(Pc).reshape(H // 4, W // 4).astype('f4').repeat(4, 0).repeat(4, 1), 2.5)[..., None]; base = np.clip(base * (1 - sd * np.array([.40, .40, .36])), 0, 255).astype('uint8')      # bank in the shade of the trees
    pw = gaussian_filter(land_cover.plumes(Pc)[0].reshape(H // 4, W // 4).astype('f4').repeat(4, 0).repeat(4, 1), 3).clip(0, 1)[..., None] * .26 * np.clip(1 + .5 * f2, .3, 1.8)[..., None]; base = np.clip(base * (1 - pw) + np.array([198, 192, 154]) * pw, 0, 255).astype('uint8')      # ivory ears of the cogon grass seen from afar
    dds.write(OUT / 'ground_near.dds', base); dds.write(OUT / 'ground_near_mask.dds', mask, linear=False); Image.fromarray(base).resize((1400, 700)).save(OUT / 'preview_near.png'); print('near mask mean', (mask.reshape(-1, 4).mean(0) / 255).round(2))


# ------------------------------------------------------------------ road
_ST = json.load(open(TEX / 'strip_tone.json')); STRIP_L, STRIP_R = ([[q[0] for q in _ST[k]], [q[1] for q in _ST[k]]] for k in 'LR'); BROWN_L, BROWN_R = ([[q[0] for q in _ST[k]], [q[2] for q in _ST[k]]] for k in 'LR')      # brightness against the road and brownness (0 = grey like the road) of the paved strips beside the lines, measured in the averaged top views (striptone.py, 2026-12-25)


def edge_strips(W, H, to_px):
    """mask of the paved strips .3-2.4 m wide between a white line and the grass"""
    def dense(q, step=.2): q = np.asarray(q, float); u = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; v = np.arange(0, u[-1] + 1e-6, step); return np.column_stack([np.interp(v, u, q[:, i]) for i in (0, 1)])
    edge = np.vstack([dense(np.asarray(p.exterior.coords), .1) for p in (g.OUTER, *g.ISLANDS)]); tree = cKDTree(edge); im = Image.new('L', (W, H)); dr = ImageDraw.Draw(im)
    for m in g.TRACE['paint_lines']:
        if m['material'] not in ('WHITE_PAINT', 'LINE_WORN', 'LINE_OLD', 'LINE_FAINT') or any(q in m['name'] for q in ('trace', 'block', 'mark', 'pit', 'ring')): continue
        q = dense(g.to_world(m['points']))
        if len(q) < 12: continue
        d, i = tree.query(q); ok = (d > .25) & (d < 2.4); a, b = to_px(q), to_px(edge[i])
        for j in range(len(q) - 1):
            if ok[j] and ok[j + 1] and np.hypot(*(edge[i[j]] - edge[i[j + 1]])) < 1.2: dr.polygon([tuple(a[j]), tuple(a[j + 1]), tuple(b[j + 1]), tuple(b[j])], fill=255)
    return gaussian_filter(np.asarray(im).astype('f4'), .8)


def road():
    t0 = time.time(); W, H = 8192, 4096; x0, z0, ww, hh = WINDOW; res = ww / W; rng = np.random.default_rng(17); to_px = lambda q: (np.asarray(q) - [x0, z0]) / res
    mask = polygon_mask(g.ALL_PAVED.buffer(.5), W, H, to_px); real = polygon_mask(g.ALL_PAVED, W // 2, H // 2, lambda q: to_px(q) / 2); main = polygon_mask(g.PAVEMENT, W // 2, H // 2, lambda q: to_px(q) / 2)
    q = 4; cx = x0 + (np.arange(W // q) + .5) * res * q; cz = z0 + (np.arange(H // q) + .5) * res * q; tree = cKDTree(g.CENTER); idx = tree.query(np.stack(np.meshgrid(cx, cz), -1).reshape(-1, 2), workers=-1)[1].reshape(H // q, W // q)
    iy, ix = np.nonzero(mask); C = idx[iy // q, ix // q]; px, pz = x0 + (ix + .5) * res, z0 + (iy + .5) * res; dx, dz = px - g.CENTER[C, 0], pz - g.CENTER[C, 1]
    lat = (dx * g.LEFT[C, 0] + dz * g.LEFT[C, 1]).astype('f4'); st = (g.STATIONS[C] + dx * g.TANGENT[C, 0] + dz * g.TANGENT[C, 1]).astype('f4'); on = main[iy // 2, ix // 2] & (abs(lat) < 11)
    look = lambda a, s, l: map_coordinates(a, [s % (a.shape[0] - 1), l % (a.shape[1] - 1)], order=1)
    wide = lambda sig: noise(rng, (H, W), sig / res)[iy, ix]
    streak = noise(rng, (4400, 800), (26, 2.2)); streak2 = noise(rng, (4400, 800), (90, 6)); tone = 1 + np.where(on, .014 * look(streak, st * 4, lat * 20 + 400) + .018 * look(streak2, st * 4, lat * 20 + 400), 0) + .012 * wide(2.6) + .007 * wide(.5) + .022 * wide(9)
    photo = np.asarray(Image.open(TEX / 'gsi_terrain.png').convert('L')).astype('f4'); pp = g.to_pixels(np.column_stack((px[::1], pz[::1]))) - .5
    pm = polygon_mask(g.ALL_PAVED.buffer(-.5), PHOTO_PX, PHOTO_PX, lambda a: g.to_pixels(a)).astype('f4'); ratio = photo / np.maximum(gaussian_filter(photo * pm, 18) / np.maximum(gaussian_filter(pm, 18), 1e-3), 1); ratio = np.where(pm > 0, np.clip(ratio, .86, 1.12), 1.0)
    tone *= 1 + .7 * (map_coordinates(gaussian_filter(ratio, .7), [pp[:, 1], pp[:, 0]], order=1) - 1)
    # rubbered line from the racing-line seed, stronger where the track turns
    z = np.load(g.SOURCE / 'navigation/racing_line_seed.npz'); rp = np.column_stack((z['x'], z['z'])); ri = tree.query(rp)[1]; ro = ((rp - g.CENTER[ri]) * g.LEFT[ri]).sum(1); o = np.argsort(g.STATIONS[ri]); rs, ro = g.STATIONS[ri][o], gaussian_filter(ro[o], 2, mode='wrap')
    h = np.unwrap(np.arctan2(g.TANGENT[:, 1], g.TANGENT[:, 0])); curv = gaussian_filter(abs(np.gradient(h, g.STATIONS)), 16, mode='wrap'); turn = np.clip(curv / .04, 0, 1); off = np.interp(st % g.LENGTH, rs, ro, period=g.LENGTH); tn = np.interp(st % g.LENGTH, g.STATIONS, turn); e = lat - off
    tone *= 1 - np.where(on, (.035 + .035 * tn) * np.exp(-(e / 1.7) ** 2) + (.020 + .035 * tn) * np.exp(-((abs(e) - .72) / .26) ** 2), 0)
    # drawn marks: tyre arcs, cracks, joints, patches
    at = lambda s, l: to_px(np.column_stack([np.interp(s % g.LENGTH, g.STATIONS, (g.CENTER + g.LEFT * 0)[:, k]) for k in (0, 1)]) + np.column_stack([np.interp(s % g.LENGTH, g.STATIONS, g.LEFT[:, k]) for k in (0, 1)]) * np.asarray(l)[:, None])
    wl = lambda s: np.interp(s % g.LENGTH, g.STATIONS, np.minimum(g.WIDTH_LEFT, 11)); wr = lambda s: np.interp(s % g.LENGTH, g.STATIONS, np.minimum(g.WIDTH_RIGHT, 11)); cdf = np.cumsum(.12 + turn); cdf /= cdf[-1]
    marks = Image.new('L', (W, H)); d = ImageDraw.Draw(marks); lots = sorted(rng.uniform(6, 24, 130))
    for a in lots:
        s0 = np.interp(rng.random(), cdf, g.STATIONS); n = 22; s = s0 + np.linspace(0, rng.uniform(9, 42), n); u = np.linspace(0, 1, n); l = np.interp(s % g.LENGTH, rs, ro, period=g.LENGTH) + rng.normal(0, 1.5) + sm(u) * rng.normal(0, 2.0)
        l = np.clip(l, -wr(s) + 1.1, wl(s) - 1.1); half = rng.uniform(.66, .78); single = rng.random() < .3; wd = int(rng.integers(3, 6))
        for side in ((-half,) if single else (-half, half)):
            p = at(s, l + side); env = np.sin(np.pi * np.clip(u, .02, .98)) ** .6
            for i in range(n - 1): d.line([tuple(p[i]), tuple(p[i + 1])], fill=int(a * env[i]), width=wd)
    marks = gaussian_filter(np.asarray(marks).astype('f4'), 1.1); tone *= 1 - marks[iy, ix] / 255
    lines = Image.new('L', (W, H)); d = ImageDraw.Draw(lines)
    seen = json.load(open(TEX / 'road_cracks.json'))         # cracks, joints and patches that the 2026 frames show (road_marks_2026.py)
    for q_ in seen['cracks'] + seen['joints']:
        p = to_px(q_['p']); wob = noise(rng, (len(p) + 8, 9), (6, 1))[:len(p), 0]
        for i in range(len(p) - 1): d.line([tuple(p[i]), tuple(p[i + 1])], fill=int(np.clip(.55 * q_['dark'] * (1 + .30 * wob[i]), 8, 40)), width=1)       # only the dirt around it; the crack itself: road_cracks.py
    for l0 in (-3.6, .15, 3.7):                             # paving joints, broken up
        s = np.arange(0, g.LENGTH, .5); show = noise(rng, (len(s), 1 + 8), (30, 1))[:, 0] > -.35; l = l0 + .05 * noise(rng, (len(s), 9), (20, 1))[:, 0]; p = at(s, l); ok = (l < wl(s) - .6) & (l > -wr(s) + .6) & show
        for i in range(len(s) - 1):
            if ok[i] and ok[i + 1] and np.hypot(*(p[i + 1] - p[i])) < 40: d.line([tuple(p[i]), tuple(p[i + 1])], fill=30, width=1)
    lines = gaussian_filter(np.asarray(lines).astype('f4'), .45); tone *= 1 - lines[iy, ix] / 255
    pim = Image.new('L', (W, H), 128); d = ImageDraw.Draw(pim)
    CEMENT = [[(104.65, -101.25), (104.35, -100.8), (103.95, -100.95), (103.65, -101.0), (102.6, -101.3), (102.75, -101.52), (103.35, -101.4), (103.55, -101.7)], [(188.4, -96.98), (190.2, -97.04), (192.0, -97.12), (194.4, -97.42), (197.0, -97.70), (197.0, -98.1), (188.4, -97.5)]]      # light repair behind the first kerb of the S, outline from the frames st 756 and 764
    for q_ in seen['patches'] + [dict(p=c_, tone=t_, edge=0) for c_, t_ in zip(CEMENT, (1.62, 1.34))]: d.polygon([tuple(v) for v in to_px(q_['p'])], fill=int(round(128 * q_['tone'])), outline=106 if q_['edge'] else int(round(128 * (1 + q_['tone']) / 2)))
    for _ in range(12):
        s = rng.uniform(0, g.LENGTH); l = rng.uniform(-wr(s) + 1.5, wl(s) - 1.5); a, b = rng.uniform(1.2, 9), rng.uniform(.6, 2.6); sk = rng.uniform(-.2, .2); n_ = np.linspace(0, 1, 9); p = at(np.r_[s + a * n_, s + sk + a * n_[::-1]], np.r_[l + 0 * n_, l + b + 0 * n_])
        d.polygon([tuple(v) for v in p], fill=int(128 + rng.choice([-1, -1, 1]) * rng.uniform(5, 13)), outline=106)
    tone *= gaussian_filter(np.asarray(pim).astype('f4'), .9)[iy, ix] / 128
    spots = gaussian_filter((rng.random((H // 2, W // 2)) > .99994).astype('f4'), 2.2); tone *= 1 - np.clip(spots[iy // 2, ix // 2] * 4, 0, .10)
    # dust and soil washed onto the edges, and general paddock wear
    de = (distance_transform_edt(real) * res * 2)[iy // 2, ix // 2]; pit_edge = np.clip((px - 192) / 6, 0, 1) * np.clip((243 - px) / 6, 0, 1) * (pz < -95.4); dust = np.clip(1 - de / (np.clip(1.0 + .45 * wide(1.8), .25, 2.2) * (1 + 1.3 * pit_edge)), 0, 1) ** 1.4 * np.clip(.62 + .30 * wide(.35), .1, 1); far_line = np.where(on, np.clip((abs(e) - 3.2) / 4, 0, 1), .5)
    col = np.array([86.2, 86.4, 88.0]) * tone[:, None] * (1 + .07 * far_line)[:, None]; col = col * (1 - .55 * dust[:, None]) + np.array([104, 96, 78]) * (1 + .22 * pit_edge)[:, None] * (.92 + .1 * tone[:, None]) * .55 * dust[:, None]
    # The strip between white line and grass is never swept: brownish and mostly darker than the road, sharply bounded by the line. Colours relative to the road beside it from the frames of 2026 (85 patches, median .98 .96 .85)
    band = edge_strips(W, H, to_px)[iy, ix] / 255 * np.clip(.90 + .05 * wide(.5), .6, 1); sf = np.where(lat > 0, np.interp(st % g.LENGTH, *STRIP_L), np.interp(st % g.LENGTH, *STRIP_R)); crumbs = 1 + .060 * wide(.09) + .055 * wide(.45) + .045 * wide(2.0)
    col = col * (1 - band[:, None]) + (np.array([84.9, 85.1, 86.7]) + np.array([3.8, -.6, -9.2]) * np.where(lat > 0, np.interp(st % g.LENGTH, *BROWN_L), np.interp(st % g.LENGTH, *BROWN_R))[:, None]) * (sf * crumbs)[:, None] * band[:, None]
    foot = next(q_ for q_ in g.TRACE['sponge_barriers'] if q_['name'] == 'Pit_wall'); fl = LineString(g.to_world(foot['points'])); fw = foot['width_m'] / 2 + .04; band = lambda a_, b_: polygon_mask(fl.buffer(b_, cap_style=2), W, H, to_px) & ~polygon_mask(fl.buffer(a_, cap_style=2), W, H, to_px); fm = gaussian_filter(.62 * band(fw - .10, fw + .20) + .30 * band(fw + .20, fw + .42), 1.2)[iy, ix] * np.clip(.80 + .34 * wide(.12) + .24 * wide(.6), .1, 1.25); col = col * (1 - fm[:, None]) + np.array([34, 30, 27]) * fm[:, None]      # rubber crumbs and dirt along the foot of the covers
    col *= np.where(on[:, None], 1.0, np.array([1.01, 1.035, 1.02]))          # paddock and cut-through: neutral grey like the track, a little lighter (official photo from straight above, 2026; the brown used before was a guess)
    im = np.full((H, W, 3), 82, 'uint8'); im[iy, ix] = np.clip(col, 0, 255).astype('uint8'); near_i = distance_transform_edt(~mask[::4, ::4], return_distances=False, return_indices=True); fill = im[::4, ::4][near_i[0], near_i[1]]; big = np.repeat(np.repeat(fill, 4, 0), 4, 1); im[~mask] = big[~mask]
    dds.write(OUT / 'road.dds', im); Image.fromarray(im).resize((2048, 1024), 3).save(OUT / 'preview_road.png'); Image.fromarray(im[2100:2800, 5600:6900]).save(OUT / 'preview_road_crop.png'); print('road', round(time.time() - t0), 's mean', im[iy, ix].mean(0).round(1))


if __name__ == '__main__':
    (OUT / 'window.json').write_text(json.dumps({'x0': WINDOW[0], 'z0': WINDOW[1], 'width_m': WINDOW[2], 'depth_m': WINDOW[3]}))
    for job in sys.argv[1:]: globals()[job]()
