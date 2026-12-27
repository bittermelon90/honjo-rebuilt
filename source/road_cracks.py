"""Cracks in the asphalt as thin blended strips just above the road (2026-12-24).
The road picture has 5 cm per pixel, too coarse for a crack of one or two centimetres. Positions of the main cracks and joints: read from the
onboard frames of 2026 (road_cracks.json); the fine ones in between are made up.
Material settings (blend, no depth write, no shadow) follow the usual form of road decals in the game."""
import json, math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from shapely.geometry import Point
import dds

LIFT, FULL, TILE = .004, .10, 4.0          # height over the road, width of a strip, metres of one picture length
# long cracks that the finder missed, traced by eye in the frames st 92, 172 and 796 (world metres, darkness)
EXTRA = [([(45.4, 2.0), (47.4, 1.8), (49.4, 1.6), (51.2, 1.45)], 36), ([(45.6, 1.0), (47.4, .85), (49.3, .7), (51.0, .55)], 40), ([(-29.6, 2.2), (-30.9, 1.5), (-31.7, 1.0), (-33.1, .4), (-34.6, -.7), (-36.1, -2.0)], 52),
         ([(133.4, -84.3), (135.5, -83.3), (137.5, -82.4), (142.5, -80.1), (147.6, -78.0)], 40),
         # broken old asphalt right of the back straight, between the line and the grass (top views of lap1, lapa, lapb, st 396-420)
         ([(141.6, -21.86), (143.4, -21.98), (145.2, -22.02), (147.1, -22.10), (149.0, -22.08), (150.4, -22.16)], 34), ([(151.7, -22.12), (153.5, -22.22), (155.6, -22.24), (157.4, -22.33), (159.6, -22.34), (161.6, -22.42)], 42), ([(150.1, -22.20), (150.6, -21.98), (151.1, -22.10), (151.5, -21.86), (151.9, -21.92)], 62), ([(150.3, -21.92), (150.8, -21.78), (151.3, -21.72), (151.8, -21.62)], 58), ([(150.7, -22.22), (150.9, -21.94), (150.8, -21.66)], 55), ([(151.4, -22.08), (151.6, -21.84), (151.5, -21.58)], 52),
         ([(140.6, -21.90), (141.0, -21.70), (141.5, -21.62), (141.8, -21.36)], 56), ([(140.9, -21.96), (141.1, -21.62), (140.9, -21.34)], 50), ([(156.7, -22.30), (156.9, -21.98), (157.3, -21.80)], 44), ([(136.0, -21.72), (138.2, -21.66), (140.5, -21.78)], 30)]
KINDS, ROWS = 4, 8                         # hairline, open crack, crack with branches, joint; row 4: rubber crumbs and dirt at the foot of a wall (dense side first)


def textures(folder, material):
    rng = np.random.default_rng(1224); W, H = 2048, 64; mm = FULL * 1000 / H; X = np.arange(W); Y = (np.arange(H) + .5 - H / 2) * mm
    def wave(sig, n=1): a = gaussian_filter1d(rng.normal(size=(n, W)), sig, axis=1, mode='wrap'); return (a / a.std(axis=1, keepdims=True))
    def line(c, w, hard=1.2): return np.clip((w[None] / 2 - np.abs(Y[:, None] - c[None])) / hard + .5, 0, 1)
    edge = lambda: gaussian_filter(rng.normal(size=(H, W)), .9, mode='wrap') * 1.9; out = []
    for kind in range(KINDS):
        c = wave(130)[0] * 6 + wave(24)[0] * 3.4 + wave(7)[0] * 2.2 + wave(2.5)[0] * .8; a = np.zeros((H, W)); rough = edge() * 2.2
        if kind == 0: w = np.clip(4.2 + 1.6 * wave(12)[0] + 1.6 * wave(90)[0], 0, 8); a = line(c + 0, w) * np.clip(1.2 + .9 * wave(60)[0], .25, .95)
        elif kind == 3:
            c = wave(300)[0] * 2.5 + wave(8)[0] * .9; w = np.clip(13 + 4 * wave(20)[0] + 3 * wave(110)[0], 4, 26); a = line(c, w) * .60; a = np.maximum(a, .10 * np.exp(-(Y[:, None] / 27) ** 2))
        else:
            w = np.clip(11 + 4.0 * wave(9)[0] + 4.5 * wave(70)[0], 3, 26); a = line(c, w)
            for _ in range(34 if kind == 2 else 9):      # side cracks and chips
                x0 = rng.integers(0, W); n = int(rng.uniform(22, 120 if kind == 2 else 50)); s = rng.choice([-1, 1]); y = c[x0] + s * np.cumsum(np.clip(gaussian_filter1d(rng.normal(0, 1, n), 3) * 2.2 + rng.uniform(.15, .8), -.6, 1.6)); dx = np.cumsum(rng.choice([1, 1, 0], n))
                for i in range(n):
                    if abs(y[i]) < 46: xx = (x0 + dx[i]) % W; a[:, xx] = np.maximum(a[:, xx], np.clip((2.0 * (1 - .6 * i / n) + .6 - np.abs(Y - y[i])) / 1.2, 0, 1) * .9)
            a = np.maximum(a, .13 * np.exp(-((Y[:, None] - c[None]) / 20) ** 2))
        a = np.clip(a * (1 + .10 * rough), 0, 1) * (.74 if kind in (1, 2) else .85 if kind == 3 else 1); a *= np.clip((48 - np.abs(Y)) / 5, 0, 1)[:, None]; out.append(a)
    big = Image.new('L', (W, 4 * H)); d = ImageDraw.Draw(big); dust = gaussian_filter(rng.normal(size=(H, W)), (3, 26), mode='wrap'); dust /= dust.std()
    for _ in range(1500):                    # clods of 5 to 50 mm, thinning out away from the wall; 2 x 1.8 mm per pixel
        x, y, r = rng.uniform(0, W), min(rng.exponential(.115), .44) / .46 * 4 * H, np.clip(rng.lognormal(2.0, .62), 2.5, 26); t = np.linspace(0, 2 * np.pi, 9)[:-1] + rng.uniform(0, 1); q = r / 2 * rng.uniform(.6, 1.25, 8); st = rng.uniform(.45, 1)
        for sh in (0, W, -W): d.polygon([(x + sh + a_ * np.cos(b_), y + a_ * st * np.sin(b_)) for a_, b_ in zip(q, t)], fill=int(rng.uniform(150, 245)))
    row = np.asarray(big, 'f4').reshape(H, 4, W).mean(1) / 255; yy = (np.arange(H) + .5)[:, None] / H * .46; out.append(np.clip(np.maximum(row, (.42 + .20 * dust) * np.exp(-(yy / .075) ** 1.4)) * np.clip((.45 - yy) / .05, 0, 1), 0, 1)); out += [np.zeros((H, W))] * (ROWS - len(out))
    a = np.concatenate(out); im = np.zeros((ROWS * H, W, 4), 'uint8'); im[..., :3] = np.clip(np.array([33, 31, 29]) + (rng.normal(size=a.shape) * 4)[..., None], 0, 255); im[..., 3] = np.clip(a * 255, 0, 255)
    material('CRUMB_DARK', (36, 33, 31), props={'ksAmbient': .33, 'ksDiffuse': .20}); material('CRUMB_SOIL', (74, 59, 46), props={'ksAmbient': .33, 'ksDiffuse': .20})
    (Path(folder) / 'baked').mkdir(exist_ok=True); dds.write(Path(folder) / 'baked/road_cracks.dds', im); material('CRACKS', (33, 31, 29), 'baked/road_cracks.dds', .015, props={'ksAmbient': .33, 'ksDiffuse': .20, 'ksAlphaRef': 0.0}, blend=1)


def build(g, elev, add_mesh):
    rng = np.random.default_rng(241224); groups = {}; total = [0., 0.]
    def strip(P, kind, scale, own, flip=True):
        P = np.asarray(P, float); s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
        if s[-1] < .3: return
        n = max(3, int(s[-1] / .16) + 1); t = np.linspace(0, s[-1], n); Q = np.column_stack([np.interp(t, s, P[:, k]) for k in (0, 1)]); Q[1:-1] += rng.normal(0, .012, (n - 2, 2)); T = np.gradient(Q, axis=0); T /= np.maximum(np.hypot(*T.T), 1e-9)[:, None]; N = np.column_stack([T[:, 1], -T[:, 0]])
        half = FULL / 2 * scale * np.clip(np.minimum(t, s[-1] - t) / .35, .25, 1); xy = np.stack([Q - N * half[:, None], Q + N * half[:, None]], 1).reshape(-1, 2); p = np.column_stack([xy[:, 0], elev.road_height(xy) + LIFT, xy[:, 1]]); u0 = rng.random(); u = u0 + t / TILE * rng.choice([-1, 1]); lo, hi = (kind + .02) / ROWS, (kind + .98) / ROWS
        if flip and rng.random() < .5: lo, hi = hi, lo
        uv = np.stack([np.column_stack([u, np.full(n, lo)]), np.column_stack([u, np.full(n, hi)])], 1).reshape(-1, 2); i = np.arange(n - 1) * 2; tr = np.concatenate([np.column_stack([i, i + 1, i + 2]), np.column_stack([i + 1, i + 3, i + 2])])
        key = (int((Q[n // 2, 0] + 200) // 110), int((Q[n // 2, 1] + 300) // 110)); L = groups.setdefault(key, [[], [], [], 0]); L[0].append(p); L[1].append(uv); L[2].append(tr + L[3]); L[3] += len(p); total[0 if own else 1] += s[-1]
    seen = json.loads((Path(__file__).parent / 'textures/road_cracks.json').read_text())
    for q in seen['cracks'] + [dict(p=p_, dark=d_) for p_, d_ in EXTRA]: d = q['dark']; strip(q['p'], 2 if d > 45 else 1 if d > 28 or rng.random() < .5 else 0, np.clip(.70 + d / 75, .9, 1.45), True)
    for q in seen['joints']: strip(q['p'], 3, q.get('scale', 1.1), True)
    foot = next(q for q in g.TRACE['sponge_barriers'] if q['name'] == 'Pit_wall'); P, T = g.smooth_path(g.to_world(foot['points']), .2)[:2]; N = np.column_stack([T[:, 1], -T[:, 0]]); near = g.CENTER[np.argmin(((g.CENTER[None] - P[:, None]) ** 2).sum(2), 1)]
    if ((near - P) * N).sum() < 0: P, N = P[::-1], -N[::-1]                      # so that the dense side of the strip lies at the wall
    for a in range(0, len(P) - 20, 60): strip(P[a:a + 61] + N[a:a + 61] * (foot['width_m'] / 2 + .05 + .21), 4, 4.6, True, False)
    wl, wr = np.minimum(g.WIDTH_LEFT, 11), np.minimum(g.WIDTH_RIGHT, 11); at = lambda s, l: np.column_stack([np.interp(s % g.LENGTH, g.STATIONS, g.CENTER[:, k]) + l * np.interp(s % g.LENGTH, g.STATIONS, g.LEFT[:, k]) for k in (0, 1)])
    for _ in range(95):
        s = rng.uniform(0, g.LENGTH); l = rng.uniform(-np.interp(s, g.STATIONS, wr) + .3, np.interp(s, g.STATIONS, wl) - .3); a = rng.uniform(-.25, .25) + (0 if rng.random() < .62 else math.pi / 2); n = int(rng.uniform(10, 60)); S, Lq, turn = [s], [l], 0.
        for _ in range(n): turn = .8 * turn + rng.normal(0, .035); a += turn + rng.normal(0, .07); S.append(S[-1] + math.cos(a) * .22); Lq.append(Lq[-1] + math.sin(a) * .22)
        S, Lq = np.array(S), np.array(Lq); ok = (Lq < np.interp(S % g.LENGTH, g.STATIONS, wl) - .15) & (Lq > -np.interp(S % g.LENGTH, g.STATIONS, wr) + .15); m = len(ok) if ok.all() else int(np.argmin(ok))
        if m > 5: strip(at(S[:m], Lq[:m]), 0 if rng.random() < .75 else 1, rng.uniform(.75, 1.05), False)
    for i, (p, uv, t, _) in enumerate(groups.values()): add_mesh('CRACKS_%02d' % i, np.concatenate(p), np.concatenate(t), 'CRACKS', np.concatenate(uv), ground=True, cast_shadows=False)
    return {'recorded_m': round(total[0], 1), 'made_up_m': round(total[1], 1), 'meshes': len(groups)}


def crumbs(g, elev, add_mesh):
    """loose lumps, visual only: dark ones at the foot of the pit wall, brown soil along the grass edges. Low pyramids of four faces, 8 to 45 mm (2026-12-24)."""
    rng = np.random.default_rng(77); cells = {}; count = {}
    def lumps(kind, P, size):
        n = len(P); a = rng.uniform(0, 6.283, n)[:, None] + np.arange(4) * math.pi / 2 + rng.uniform(-.35, .35, (n, 4)); r = size[:, None] / 2 * rng.uniform(.75, 1.3, (n, 4)); x = P[:, :1] + r * np.cos(a); z = P[:, 1:] + r * np.sin(a) * rng.uniform(.6, 1, (n, 1)); y = elev.road_height(P)
        top = np.column_stack((P + rng.normal(0, .12, (n, 2)) * size[:, None], y + size * rng.uniform(.40, .62, n))); V = np.concatenate((np.stack((x, z, np.repeat((y - .003)[:, None], 4, 1)), -1), top[:, None]), 1)[..., [0, 2, 1]]
        f = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]); key = np.floor((P + [200, 300]) / 110).astype(int); count[kind] = count.get(kind, 0) + n
        for k in np.unique(key, axis=0): m = (key == k).all(1); L = cells.setdefault((kind, *k.tolist()), [[], [], 0]); L[0].append(V[m].reshape(-1, 3)); L[1].append((f[None] + 5 * np.arange(m.sum())[:, None, None]).reshape(-1, 3) + L[2]); L[2] += 5 * int(m.sum())
    foot = next(q for q in g.TRACE['sponge_barriers'] if q['name'] == 'Pit_wall'); P, T = g.smooth_path(g.to_world(foot['points']), .2)[:2]; N = np.column_stack([T[:, 1], -T[:, 0]]); near = g.CENTER[np.argmin(((g.CENTER[None] - P[:, None]) ** 2).sum(2), 1)]
    if ((near - P) * N).sum() < 0: N = -N
    n = int(len(P) * .2 * 25); i = rng.integers(0, len(P), n); d = foot['width_m'] / 2 + .03 + np.minimum(rng.exponential(.07, n), .5); lumps('DARK', P[i] + N[i] * d[:, None] + rng.normal(0, .06, (n, 2)), np.clip(rng.lognormal(-4.25, .5, n), .008, .045))
    kerbs = np.vstack([np.asarray(g.to_world(k['points']), float) for k in g.TRACE['kerbs']])
    for j, ring in enumerate([g.OUTER, *g.ISLANDS]):
        E, t = g.smooth_path(np.asarray(ring.exterior.coords)[:-1], .1, True)[:2]; nn = np.column_stack((t[:, 1], -t[:, 0])); c = E + nn * .3
        if (np.mean([ring.contains(Point(q)) for q in c[::200]]) > .5) != (j == 0): nn = -nn                     # towards the asphalt
        w = gaussian_filter1d(rng.normal(size=len(E)), 14, mode='wrap') * 7; w = np.clip(w - .35, 0, None) + .03; w *= np.sqrt(((E[:, None] - g.CENTER[None, ::4]) ** 2).sum(2).min(1)) < 15; w *= np.sqrt(((E[:, None] - kerbs[None]) ** 2).sum(2).min(1)) > 1.5
        n = int(len(E) * .1 * 2.6 * min(1, w.mean() * 3)); i = rng.choice(len(E), n, p=w / w.sum()); d = rng.exponential(.09, n) - .04; lumps('SOIL', E[i] + nn[i] * np.minimum(d, .4)[:, None] + rng.normal(0, .03, (n, 2)), np.clip(rng.lognormal(-4.15, .45, n), .008, .04))
    for (kind, *k), (V, t, _) in cells.items(): add_mesh(f'CRUMBS_{kind}_{k[0]}_{k[1]}', np.concatenate(V), np.concatenate(t), 'CRUMB_' + kind, ground=True, cast_shadows=False, lod_out=130.0)
    return dict(count, meshes=len(cells))
