"""One painted texture for all kerbs (kerbs.dds): stripes, outlined blocks and wear drawn from the pattern lists in layout_trace.json. Hand written patterns, no pictures inside. 2026-12-24
pattern items: [from_m, to_m, kind] or [from_m, to_m, kind, lateral0_m, lateral1_m] or with a sixth value, the slant of the block in m per m across, and a seventh, its colour (average measured in the top views, 2026-12-25); kinds W worn white, F fresh white, O outlined white block, C fresh blue, M blue, H, B, D worn blues, P, Q, N pale, greyish and dark blue seen in the raw frames of hairpin 2, G, L worn greys, A bare grey, E fresh strong blue, V, X dark and worn blue of hairpin 1, I, J, K light, middle and dark slate of the exit of hairpin 2."""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import dds
W, PPM, GUT = 4096, 110, 10
# Colours fitted to boxes in the straightened frames of 2026, relative to the road beside the kerb (road 86). Averages there: S white 118,117,118; S dark 64,71,81; fresh blue 60,94,114;
# hairpin 1 raised part 60,84,106 and flat part 72,80,88; hairpin 3 strip 70,75,82; hairpin 2 exit 94,97,99; final corner strip 88,91,94.
COL = {'W': (152, 150, 149), 'F': (194, 192, 186), 'O': (166, 167, 164), 'B': (52, 62, 74), 'D': (57, 66, 76), 'C': (47, 77, 102), 'M': (52, 83, 112), 'H': (55, 68, 85), 'G': (99, 104, 107), 'L': (88, 94, 99), 'A': (83, 84, 84), 'P': (83, 88, 92), 'Q': (75, 81, 89), 'N': (55, 64, 74), 'R': (117, 120, 119), 'T': (104, 107, 106), 'E': (42, 82, 112), 'I': (113, 115, 117), 'J': (98, 102, 105), 'K': (77, 82, 88), 'V': (46, 58, 78), 'X': (57, 74, 96)}
WEAR = {'W': .47, 'F': .14, 'O': .38, 'B': .25, 'D': .35, 'C': .08, 'M': .15, 'H': .30, 'G': .35, 'L': .35, 'A': .30, 'P': .22, 'Q': .24, 'N': .25, 'R': .10, 'T': .08, 'E': .06, 'I': .20, 'J': .16, 'K': .20, 'V': .25, 'X': .28}


def place(kerbs, lengths):
    """shelf packing: row position (x, y) of every kerb, atlas height"""
    order = sorted(range(len(kerbs)), key=lambda i: -kerbs[i]['width_m']); x = y = shelf = 0; pos = {}
    for i in order:
        w, h = int(np.ceil(lengths[i] * PPM)) + 2 * GUT, int(np.ceil(kerbs[i]['width_m'] * PPM)) + 2 * GUT
        if w > W: raise ValueError('kerb too long for the atlas: ' + kerbs[i]['name'])
        if x + w > W: x, y, shelf = 0, y + shelf, 0
        pos[i] = (x + GUT, y + GUT); x += w; shelf = max(shelf, h)
    H = 512
    while H < y + shelf: H *= 2
    return pos, H


def paint(kerbs, lengths, fn, preview=None):
    pos, H = place(kerbs, lengths); rng = np.random.default_rng(1224); n = lambda s: (lambda a: a / a.std())(gaussian_filter(rng.standard_normal((H, W)), s, mode='wrap')); fine, mid, wide, big = rng.standard_normal((H, W)), n(1.1), n(5), n(26)
    im = np.array([86, 84.5, 82])[None, None] * (1 + .07 * mid + .05 * fine + .03 * wide)[..., None]
    for i, k in enumerate(kerbs):
        x0, y0 = pos[i]; w, h = int(np.ceil(lengths[i] * PPM)), int(np.ceil(k['width_m'] * PPM)); ys, xs = slice(max(0, y0 - GUT), min(H, y0 + h + GUT)), slice(max(0, x0 - GUT), min(W, x0 + w + GUT)); s = (np.arange(xs.start, xs.stop) - x0 + .5) / PPM; l = (np.arange(ys.start, ys.stop) - y0 + .5) / PPM; S, Lt = np.meshgrid(np.clip(s, 0, lengths[i]), np.clip(l, 0, k['width_m'])); c = im[ys, xs]
        j1, j2, f, m, g = .005 * wide[ys, xs] + .004 * mid[ys, xs], .005 * np.roll(wide, 91, 0)[ys, xs] + .004 * np.roll(mid, 7, 0)[ys, xs], fine[ys, xs], mid[ys, xs], big[ys, xs]; pat = k.get('pattern') or [[a, a + k['stripe_length_m'], 'W' if q % 2 == 0 else 'B'] for q, a in enumerate(np.arange(0, lengths[i], k['stripe_length_m']))]
        for it in pat:
            a, b, kind = it[:3]; l0, l1 = (it[3], it[4]) if len(it) > 3 else (-1, 9); e = .012; sm = lambda q: np.clip(q / e + .5, 0, 1); box = lambda p, q, r, t: sm(S + j1 - p) * sm(q - S - j1) * sm(Lt + j2 - r) * sm(t - Lt - j2); sl = it[5] if len(it) > 5 else 0; SL = (Lt - .28) * sl; box = lambda p, q, r, t: sm(S + j1 - SL - p) * sm(q - S - j1 + SL) * sm(Lt + j2 - r) * sm(t - Lt - j2); M = box(a, b, l0, l1)
            if kind == 'O': M = M * (1 - box(a + .045, b - .045, l0 + .045, min(l1, k['width_m']) - .045))
            wear = WEAR[kind] * k.get('wear', 1.0); nn = .40 * m + .72 * f + .22 * g * (kind not in 'FC'); keep = 1 / (1 + np.exp((np.quantile(nn, min(wear, .95)) - nn) * 4.2)); col = np.array(it[6] if len(it) > 6 else COL[kind], float) * (1 + .05 * m + .03 * wide[ys, xs])[..., None]; q = (M * keep * .96)[..., None]; c = c * (1 - q) + col * q
        rub = .10 * np.exp(-((Lt - .12) / .16) ** 2) * np.clip(.6 + .5 * g, 0, 1.3); c = c * (1 - rub[..., None]); d = np.clip((Lt / k['width_m'] - .80) / .20, 0, 1) * np.clip(.45 + .5 * np.roll(wide, 33, 1)[ys, xs], 0, 1) * .55; c = c * (1 - d[..., None]) + np.array([122, 109, 88]) * d[..., None]; im[ys, xs] = c      # tyre marks on the track side, soil on the grass side
    im = np.clip(im * np.array([.985, 1.0, 1.035]), 0, 255).astype('uint8'); dds.write(fn, im)      # same neutral grey as the road
    if preview: Image.fromarray(im).save(preview)
    return {i: (lambda s, l, p=pos[i]: np.stack(((p[0] + np.asarray(s) * PPM) / W, (p[1] + np.asarray(l) * PPM) / H), -1)) for i in pos}
