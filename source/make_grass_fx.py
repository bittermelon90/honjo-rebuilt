"""make_grass_fx.py [preview.jpg]   own clump texture for the 3D grass of CSP (GrassFX): 8 x 3 tiles of 256 px, everything drawn here, no photographs.
Row 0 = the eight basic clumps in pure green (CSP tints them with the colour of the ground below), rows 1 and 2 = special pieces with their own colours (straw, white grass plumes, fleabane, sorrel, dock).
Written next to ext_config.ini; settings in lighting.py. 2026-12-24"""
import os, sys, numpy as np, cv2
from pathlib import Path
import dds
ROOT = Path(__file__).resolve().parents[1]; T, K = 256, 4; N = T * K


class Tile:
    def __init__(s, seed, shade=.50): s.shade = shade; s.rng = np.random.default_rng(seed); s.c = np.zeros((N, N, 3), 'f4'); s.a = np.zeros((N, N), 'f4')

    def poly(s, P, col, shade=None):
        """filled shape in tile units (x 0..1, y 0 = ground .. 1 = top); shade: brightness at the ground end, 1 at the top"""
        P = np.asarray(P, float); q = np.round(np.column_stack((P[:, 0], 1 - P[:, 1])) * N * 16).astype(np.int32); m = np.zeros((N, N), 'u1'); cv2.fillPoly(m, [q], 255, cv2.LINE_AA, 4)
        y0, y1 = np.nonzero(m.any(1))[0][[0, -1]] if m.any() else (0, 0); w = (m[y0:y1 + 1] / 255.)[..., None].astype('f4'); f = np.ones((y1 - y0 + 1, 1, 1), 'f4')
        if shade is not None: y = 1 - (np.arange(y0, y1 + 1) + .5) / N; f = (shade + (1 - shade) * np.clip(y / .55, 0, 1) ** .8).astype('f4')[:, None, None]
        s.c[y0:y1 + 1] = s.c[y0:y1 + 1] * (1 - w) + np.asarray(col, 'f4') * f * w; s.a[y0:y1 + 1] = np.maximum(s.a[y0:y1 + 1], w[..., 0])

    def stem(s, x, h, lean, bend, w, col, shade=None, tip=.12, n=14):
        """tapered bent blade from (x, 0); returns its middle line"""
        t = np.linspace(0, 1, n); X = x + lean * t + bend * t ** 2.2; Y = h * (t - .16 * abs(bend) / max(h, .1) * t ** 3); d = np.gradient(np.column_stack((X, Y)), axis=0); d /= np.hypot(*d.T)[:, None]; nn = np.column_stack((-d[:, 1], d[:, 0])); W = (w * ((1 - t) ** .75 * (1 - tip) + tip) * np.where(t < .12, .75 + 2 * t, 1))[:, None] / 2
        C = np.column_stack((X, Y)); s.poly(np.vstack((C + nn * W, (C - nn * W)[::-1])), col, s.shade if shade is None else shade); return C, nn

    def blades(s, n, h, w, spread=.30, lean=.20, bend=.22, g=(.72, 1.0), col=None):
        r = s.rng
        for i in np.argsort(r.random(n)):
            x = .5 + np.clip(r.normal(0, spread * .55), -spread, spread); side = np.sign(x - .5 + r.normal(0, .12)); hh = r.uniform(*h); k = r.uniform(*g); L = side * abs(r.normal(0, lean)) * hh; b = side * abs(r.normal(0, bend)) * hh
            x1 = x + L + b; e = max(0, abs(x1 - .5) - .47); L -= np.sign(x1 - .5) * e; c = np.array((0, k, 0)) if col is None else np.array(col[r.integers(len(col))]) * (.8 + .4 * r.random()); s.stem(x, hh, L, b, r.uniform(*w), c)

    def plume(s, C, col, size=(.016, .13), n=34, soft=.7):
        """dense ear along the end of a stem"""
        r = s.rng; m = len(C); k = int(m * (1 - size[1] / max(np.hypot(*np.diff(C, axis=0).T).sum(), .05))); E = C[max(1, min(k, m - 3)):]
        for t in np.linspace(0, 1, n):
            p = np.array([np.interp(t * (len(E) - 1), np.arange(len(E)), E[:, i]) for i in (0, 1)]); a = r.normal(np.pi / 2, soft); L = size[0] * r.uniform(.7, 1.4) * (.45 + 1.1 * np.sin(np.pi * min(t + .12, 1))); d = np.array([np.cos(a), np.sin(a)]); e = np.array([-d[1], d[0]]) * size[0] * .16; s.poly([p - e, p + d * L * .6 + e * 1.3, p + d * L, p + d * L * .6 - e * 1.3, p + e], np.array(col) * r.uniform(.78, 1.1))

    def leaf(s, p, ang, L, w, col, shade=None):
        t = np.linspace(0, 1, 11); d = np.array([np.cos(ang), np.sin(ang)]); e = np.array([-d[1], d[0]]); C = np.asarray(p) + d * (t * L)[:, None] - np.array([0, 1]) * (.18 * L * t ** 2)[:, None]; W = (w * np.sin(np.pi * t ** .75) ** .8)[:, None] / 2; s.poly(np.vstack((C + e * W, (C - e * W)[::-1])), col, shade); s.poly(np.vstack((C + e * W * .08, (C - e * W * .08)[::-1])), np.array(col) * 1.22)

    def flower(s, p, r0, petals, col, eye):
        r = s.rng; sq = r.uniform(.45, .95); a0 = r.uniform(0, 6)
        for a in a0 + np.arange(petals) * 2 * np.pi / petals: d = np.array([np.cos(a), np.sin(a) * sq]); e = np.array([-np.sin(a), np.cos(a) * sq]) * r0 * .16; s.poly([p + d * r0 * .2 - e * .6, p + d * r0 * .9 - e, p + d * r0, p + d * r0 * .9 + e, p + d * r0 * .2 + e * .6], np.array(col) * r.uniform(.86, 1.03))
        t = np.linspace(0, 2 * np.pi, 14); s.poly(p + np.column_stack((np.cos(t), np.sin(t) * sq)) * r0 * .33, eye)

    def out(s):
        a = cv2.resize(s.a, (T, T), interpolation=cv2.INTER_AREA); c = cv2.resize(s.c * s.a[..., None], (T, T), interpolation=cv2.INTER_AREA) / np.maximum(a, 1e-3)[..., None]; a = np.clip(a * 1.25, 0, 1); a[:2] = 0; a[:, :2] = 0; a[:, -2:] = 0; return np.dstack((np.clip(c, 0, 1), a)) * 255


STRAW = [(.66, .57, .36), (.72, .64, .42), (.58, .49, .30), (.70, .60, .33)]; GREEN = [(.27, .36, .11), (.33, .42, .13), (.22, .31, .10), (.38, .45, .17)]; DARK = [(.13, .22, .08), (.17, .27, .09), (.20, .30, .10)]


def base(k):
    s = Tile(100 + k, .64)      # base clumps about .8 of the ground colour (measured in the game 2026-12-24; .62 looked like dark brown patches)
    if k in (0, 1): s.blades(30, (.35, .92), (.020, .034))
    elif k in (2, 3): s.blades(24, (.30, .85), (.022, .040), lean=.30, bend=.40)
    elif k == 4:
        s.blades(18, (.35, .75), (.020, .032))
        for i in range(5):      # mugwort: leaves along a stem
            C, _ = s.stem(.5 + s.rng.uniform(-.24, .24), s.rng.uniform(.5, .85), s.rng.uniform(-.1, .1), 0, .016, (0, .55, 0))
            for q in C[3:]: [s.leaf(q, np.pi / 2 + d * s.rng.uniform(.7, 1.3), s.rng.uniform(.08, .15), s.rng.uniform(.03, .05), (0, s.rng.uniform(.6, .95), 0)) for d in (-1, 1)]
    elif k == 5: s.blades(16, (.55, .97), (.015, .024), bend=.30); s.blades(12, (.2, .5), (.022, .036))
    else: s.blades(38, (.22, .62), (.018, .030), spread=.36, lean=.28)
    return s.out()


def special(k, v):
    s = Tile(200 + 10 * v + k); r = s.rng
    if k == 0: s.blades(14, (.3, .8), (.018, .030), col=GREEN); s.blades(12, (.35, .95), (.012, .022), col=STRAW)
    elif k == 1: s.blades(24, (.25, .97), (.012, .022), col=STRAW, bend=.30); s.blades(6, (.2, .5), (.018, .028), col=GREEN)
    elif k in (2, 4):      # white plumes of cogon grass / beige ears of rye grass
        s.blades(16, (.25, .66), (.016, .026), col=GREEN)
        for i in range(9 if k == 2 else 11): C, _ = s.stem(.5 + r.uniform(-.27, .27), r.uniform(.6, .95), r.normal(0, .06), r.normal(0, .07), .008, (.45, .47, .24) if k == 2 else (.58, .52, .30)); s.plume(C, (.86, .82, .76) if k == 2 else (.64, .55, .34), (.022, .16) if k == 2 else (.016, .20), 40, .55 if k == 2 else .8)
    elif k in (3, 5):      # fleabane, small yellow flowers
        s.blades(16, (.25, .6), (.018, .028), col=GREEN)
        for i in range(8): C, _ = s.stem(.5 + r.uniform(-.26, .26), r.uniform(.5, .9), r.normal(0, .07), r.normal(0, .05), .009, (.30, .40, .15)); s.flower(C[-1], r.uniform(.030, .042), 15 if k == 3 else 9, (.93, .92, .89) if k == 3 else (.90, .74, .14), (.88, .70, .16) if k == 3 else (.74, .52, .10))
    elif k == 6:      # sorrel: red-brown seed spikes
        s.blades(15, (.25, .6), (.018, .030), col=GREEN)
        for i in range(6): C, _ = s.stem(.5 + r.uniform(-.24, .24), r.uniform(.6, .95), r.normal(0, .05), r.normal(0, .04), .011, (.40, .28, .15)); s.plume(C, (.48, .25, .15), (.022, .30), 60, 1.2)
    else:      # dock: broad leaves
        s.blades(12, (.25, .65), (.018, .030), col=GREEN)
        for i in range(11): x = .5 + r.uniform(-.16, .16); s.leaf((x, .02), np.pi / 2 - (x - .5) * 4 + r.normal(0, .25), r.uniform(.35, .7), r.uniform(.07, .12), np.array(DARK[r.integers(3)]) * 1.35, .6)
    return s.out()


def sheet():
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex: A = list(ex.map(base, range(8))); B = list(ex.map(lambda q: special(q[1], q[0]), [(v, k) for v in (0, 1) for k in range(8)]))
    return np.vstack((np.hstack(A), np.hstack(B[:8]), np.hstack(B[8:]))).round().astype('u1')


if __name__ == '__main__':
    im = sheet(); o = Path(os.environ.get('GRASS_OUT', ROOT / 'content/tracks/honjo_rebuilt/extension/grass_fx.dds')); o.parent.mkdir(parents=True, exist_ok=True); dds.write(o, dds.bleed(im), coverage_ref=.45); print(o.name, im.shape, 'filled', round(float((im[..., 3] > 100).mean()), 3))
    if len(sys.argv) > 1: w = im[..., 3:] / 255.; cv2.imwrite(sys.argv[1], (im[..., :3] * w + np.array((96, 96, 130)) * (1 - w))[..., ::-1].astype('u1'), [1, 88])
