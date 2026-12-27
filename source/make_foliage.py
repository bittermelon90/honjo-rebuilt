"""Pack the rendered plants into two DDS atlases plus far-forest strips. 2026-12-23

python source/make_foliage.py     (inputs from foliage_blender.py; output source/textures/baked/*.dds, foliage.json)
foliage.json: per plant the UV rectangle (u0,v0,u1,v1; v down) and the card size in metres.
"""
import json, sys
import math
import numpy as np
from PIL import Image
import geometry as g, dds
from scipy.ndimage import gaussian_filter

RAW = g.SOURCE / 'textures/foliage_raw'; OUT = g.SOURCE / 'textures/baked'; OUT.mkdir(exist_ok=True)


LOW = ('tuft', 'reed', 'broad')


def load(name):
    im = Image.open(RAW / f'{name}.png').convert('RGBA'); return im, json.loads((RAW / f'{name}.json').read_text())


def trimmed(name, bottom=True):
    im, m = load(name); a = np.asarray(im)[..., 3] > 24; ys, xs = np.nonzero(a); x0, x1, y0 = xs.min(), xs.max() + 1, ys.min(); y1 = im.height - (5 if name.startswith(LOW) else 0) if bottom and name.startswith(('weed', 'sus') + LOW) else ys.max() + 1
    # keep the trunk centred so crossed cards share one axis
    if not name.startswith(('weed', 'sus', 'spray', 'fan', 'layer', 'vine') + LOW): c = im.width / 2; h = max(c - x0, x1 - c); x0, x1 = int(max(0, c - h)), int(min(im.width, c + h))
    r = m['width_m'] / im.width; return im.crop((x0, y0, x1, y1)), (x1 - x0) * r, (y1 - y0) * r


def crown(name, cut=.24):
    """Tree picture for woods: the bare stem is cut off (undergrowth hides it in the videos) and the crown gets two darker layers of its own leaves behind it, so that no sky shows through (frames st 412-440, 820). 26 Dec 2026"""
    im, w, h = trimmed(name)
    if name.startswith('sugi'): return im, w, h
    k = int(im.height * (1 - cut)); im = im.crop((0, 0, im.width, k)); a = np.asarray(im).astype('f4'); s = im.width / 100.; A = a[..., 3] / 255.; inside = np.clip((gaussian_filter(A, 2.6 * s, mode='constant') - .30) / .22, 0, 1); out, al = a[..., :3] * A[..., None], A
    for gain, dx, dy, flip in ((.56, .05, .03, True), (.40, -.07, -.05, False), (.34, .11, -.09, True)):
        b = a[:, ::-1] if flip else a; b = np.roll(b, (int(dy * k), int(dx * im.width)), (0, 1)); B = b[..., 3] / 255. * inside; out = out + b[..., :3] * gain * (B * (1 - al))[..., None]; al = al + B * (1 - al)
    fill = inside ** 2 * .92 * (1 - al); leaf = a[..., :3][A > .6].mean(0) * .30; out = out + leaf * fill[..., None]; al = al + fill; rgb = out / np.maximum(al, 1e-3)[..., None]
    lum = a[..., :3].mean(-1); low = gaussian_filter(lum * A, 2.2 * s) / np.maximum(gaussian_filter(A, 2.2 * s), .05); low = low / low[inside > .9].mean(); y = np.arange(k)[:, None] / k; rgb = rgb * (np.clip(low, .55, 1.05) ** 1.7 * (1.07 - .28 * y))[..., None]      # lit tops, shaded undersides
    return Image.fromarray(np.dstack((np.clip(rgb, 0, 255), np.clip(al * 255, 0, 255))).astype('uint8')), w, h * (1 - cut)


def tone(im, gain, sat=1.0):
    a = np.asarray(im).astype('f4'); l = a[..., :3].mean(-1, keepdims=True); a[..., :3] = np.clip((l + (a[..., :3] - l) * sat) * gain, 0, 255); return Image.fromarray(a.astype('uint8'))


def tint(im, rgb, sat=1.0):
    a = np.asarray(im).astype('f4'); l = a[..., :3].mean(-1, keepdims=True); a[..., :3] = np.clip((l + (a[..., :3] - l) * sat) * np.array(rgb), 0, 255); return Image.fromarray(a.astype('uint8'))


def over(canvas, im, x, y):
    x0 = max(0, -x)
    if x0 < im.width and x < canvas.width: canvas.alpha_composite(im.crop((x0, 0, min(im.width, canvas.width - x), min(im.height, canvas.height - y))), (max(x, 0), y))


def pack(file, size, items, info, material):
    """Shelf packing; items: (key, image, w_m, h_m, pixels high)."""
    W, H = size; sheet = Image.new('RGBA', size); x = y = shelf = 0; pad = 10
    for key, im, wm, hm, ph in sorted(items, key=lambda i: -i[4]):
        pw = max(8, round(im.width * ph / im.height)); im = im.resize((pw, ph), Image.Resampling.LANCZOS)
        if x + pw + pad > W: x, y, shelf = 0, y + shelf + pad, 0
        assert y + ph <= H, ('atlas full', file, key)
        sheet.paste(im, (x + pad // 2, y)); info[key] = {'material': material, 'uv': [(x + pad // 2) / W, y / H, (x + pad // 2 + pw) / W, (y + ph) / H], 'w': round(wm, 3), 'h': round(hm, 3)}
        x += pw + pad; shelf = max(shelf, ph)
    a = dds.bleed(np.asarray(sheet)); dds.write(OUT / file, a, coverage_ref=.40); used = (y + shelf) / H; print(file, 'used', round(used, 2), 'mean colour', a[..., :3][np.asarray(sheet)[..., 3] > 128].mean(0).round(0)); return sheet


def blossoms(base, seed, n=58):
    """a tuft of grass with small white flower heads on thin stalks (the bands beside the middle straight, 2026)"""
    from PIL import ImageDraw
    rng = np.random.default_rng(seed); im, w, h = trimmed(base); r = im.width / w; up = int(.10 * r); W, H = im.width, im.height + up; c = Image.new('RGBA', (W, H)); c.paste(im, (0, up)); d = ImageDraw.Draw(c)
    for _ in range(n):
        x, y = np.clip(rng.normal(W / 2, W * .25), .04 * W, .96 * W), H * rng.uniform(.02, .60) ** 1.0; q = r * rng.uniform(.010, .024); d.line((x, y, x + rng.normal(0, .02) * r, min(H, y + .22 * r)), fill=(98, 106, 62, 255), width=2); v = int(rng.integers(212, 242)); d.ellipse((x - q, y - q * .8, x + q, y + q * .8), fill=(v, v, v - 14, 255)); d.ellipse((x - q * .9, y + q * .1, x + q * .9, y + q * .85), fill=(v - 42, v - 40, v - 52, 255))
    return c, W / r, H / r


def silk(base, seed, n=36):
    """cogon grass in May: silky ivory ears 9-15 cm long on bare stalks above the leaves (left of the middle straight, frames st 510-600)"""
    from PIL import ImageDraw
    rng = np.random.default_rng(seed); im, w, h = trimmed(base); r = im.width / w; up = int(.17 * r); W, H = im.width, im.height + up; c = Image.new('RGBA', (W, H)); c.paste(im, (0, up)); d = ImageDraw.Draw(c)
    for _ in range(n):
        x, y = np.clip(rng.normal(W / 2, W * .27), .06 * W, .94 * W), H * rng.uniform(.02, .40); L, q, lean, v = r * rng.uniform(.09, .15), r * rng.uniform(.010, .016), rng.normal(0, .24), int(rng.integers(214, 246)); d.line((x, y + L, x + rng.normal(0, .02) * r, min(H, y + L + .24 * r)), fill=(116, 114, 68, 255), width=2)
        for u in np.linspace(0, 1, 10): s = q * (.40 + .75 * math.sin(math.pi * (.12 + .80 * u))); px, py = x + L * u * math.sin(lean), y + L - L * u * math.cos(lean); d.ellipse((px - s, py - s * 1.7, px + s, py + s * 1.7), fill=(v - 34, v - 38, v - 62, 255)); d.ellipse((px - s, py - s * 1.6, px + s * .45, py + s * 1.6), fill=(v, v - 4, v - 26, 255))
    return c, W / r, H / r


def cane(seed, w=1.7, h=2.3, r=600):
    """dead canes of last year, dense and upright, some broken (left of the straight after hairpin 3)"""
    from PIL import ImageDraw
    rng = np.random.default_rng(seed); W, H = int(w * r), int(h * r); c = Image.new('RGBA', (W, H)); d = ImageDraw.Draw(c)
    for n, tone_, spread in ((120, (92, 68, 44), 14), (130, (150, 112, 70), 18), (120, (196, 152, 98), 20), (46, (222, 182, 126), 16)):
        for _ in range(n):
            x0 = rng.uniform(.10, .90) * W; L = H * min(.985, rng.beta(4.2, 2.0) * 1.05); lean = rng.normal(0, .085) * L; bow = rng.normal(0, .07) * L; t = np.linspace(0, 1, 11); x = x0 + lean * t + bow * t ** 2.4; y = H - L * t
            if rng.random() < .22: k = rng.integers(5, 9); a = rng.choice([-1, 1]) * rng.uniform(.5, 1.5); e = L / 10 * np.arange(0, 11 - k); x[k:] = x[k] + np.sin(a) * e; y[k:] = y[k] - np.cos(a) * e
            col = tuple(int(v) for v in np.clip(np.array(tone_) + rng.normal(0, spread), 0, 255)) + (255,); wd = rng.uniform(4, 9)
            for i in range(10): d.line((x[i], y[i], x[i + 1], y[i + 1]), fill=col, width=max(2, int(wd * (1 - .55 * t[i]))))
            if rng.random() < .30: i = int(rng.integers(3, 8)); a = rng.normal(0, .9); e = rng.uniform(.08, .26) * r; d.line((x[i], y[i], x[i] + np.sin(a) * e, y[i] - abs(np.cos(a)) * e * .7), fill=col, width=4)
    a = np.asarray(c).astype('f4'); a[..., :3] *= (.50 + .50 * np.clip(1 - np.arange(H) / H, 0, 1) ** .55)[:, None, None]; a[..., :3] = np.clip(a[..., :3] * [.88, .97, 1.06], 0, 255); c = Image.fromarray(a.astype('uint8')).resize((W // 2, H // 2), Image.Resampling.LANCZOS); return c, w, h      # shade between the stems


def creeper(seed, w=2.1, h=2.7, r=600):
    """dead and living creepers hanging down a wall: a dense net at the top, single strands below"""
    from PIL import ImageDraw
    rng = np.random.default_rng(seed); W, H = int(w * r), int(h * r); c = Image.new('RGBA', (W, H)); d = ImageDraw.Draw(c)
    for n, tone_, leaf in ((110, (52, 45, 38), 0), (120, (80, 69, 57), .06), (80, (106, 93, 77), .08), (46, (66, 68, 45), .42)):
        for _ in range(n):
            x = np.clip(rng.normal(.5, .24), .06, .94) * W; edge = 1 - abs(x / W - .5) * 1.1; L = H * min(.97, rng.beta(1.7, 2.1) * 1.25 * edge); m = max(6, int(L / 26)); dx = np.cumsum(gaussian_filter(rng.normal(0, 1, m), 2) * 11 + rng.normal(0, 1.6)); xs = np.clip(x + dx, 6, W - 6); ys = rng.uniform(0, .10) * H + np.linspace(0, L, m); ys = np.minimum(ys, H - 6); col = tuple(int(v) for v in np.clip(np.array(tone_) + rng.normal(0, 10, 3) * .5 + rng.normal(0, 9), 0, 255)) + (255,)
            for i in range(m - 1): d.line((xs[i], ys[i], xs[i + 1], ys[i + 1]), fill=col, width=max(2, int(rng.uniform(3, 8) * (1 - .5 * i / m))))
            for i in range(1, m):
                if rng.random() < leaf * (1.1 - .7 * i / m):
                    for _ in range(3): a, b = rng.uniform(7, 19), rng.uniform(5, 13); u, v = xs[i] + rng.normal(0, 22), ys[i] + rng.normal(0, 18); lc = np.array(((54, 62, 38), (70, 74, 46), (88, 75, 55), (76, 66, 50))[rng.integers(0, 4)]) + rng.normal(0, 9); d.ellipse((u - a, v - b, u + a, v + b), fill=tuple(int(q) for q in np.clip(lc, 0, 255)) + (255,))
    return c.resize((W // 2, H // 2), Image.Resampling.LANCZOS), w, h


def strips(info):
    """Far woods: rows of crowns pasted back to front, 48 m wide and tileable, foot filled with shade."""
    rng = np.random.default_rng(8); pool = ['konara_a', 'konara_b', 'kunugi', 'kashi_a', 'kashi_b', 'edge_a', 'konara_a_r', 'konara_b_r', 'kunugi_r', 'kashi_a_r', 'kashi_b_r', 'sugi_a', 'sugi_b']; prob = np.array([1.2, 1.2, 1, 1.5, 1.5, 1, 1.2, 1.2, 1, 1.5, 1.5, .12, .08]); prob /= prob.sum()
    src = {k: trimmed(k) for k in pool}; W, H, metres = 2048, 512, 48.0; r = W / metres; sheet = Image.new('RGBA', (W, H * 4))
    for row in range(4):
        s = Image.new('RGBA', (W, H))
        for layer in range(4):
            n = 15; gain = .62 + .13 * layer
            for i in rng.permutation(n):
                im, wm, hm = src[pool[rng.choice(len(pool), p=prob)]]; k = rng.uniform(.62, .84); pw, ph = int(wm * r * k), int(hm * r * k); t = tone(im.resize((pw, ph), Image.Resampling.LANCZOS), gain * rng.uniform(.9, 1.12)); t = tint(t, (1.30, 1.25, 1.22), .85) if rng.random() < .22 else t; cx = (i + rng.uniform(-.3, .3)) * W / n; top = H - ph + int(ph * rng.uniform(.16, .30)) - (3 - layer) * 22
                for sh in (-W, 0, W): over(s, t, int(cx - pw / 2 + sh), max(top, 0))
        a = np.asarray(s).copy(); y = np.arange(H)[:, None]; shade = np.clip((y - H * .62) / (H * .2), 0, 1)
        dark = np.array([34, 42, 24.]); al = a[..., 3:] / 255.; a[..., :3] = np.where(a[..., 3:] > 0, a[..., :3], dark); a[..., :3] = a[..., :3] * al + dark * (1 - al); a[..., 3] = np.maximum(a[..., 3], (shade * 255)).astype('uint8'); a[H - 34:, :, 3] = 0; sheet.paste(Image.fromarray(a), (0, row * H))
        info[f'strip_{row}'] = {'material': 'FOREST_STRIP', 'uv': [0, (row * H + 3) / (4 * H), 1, ((row + 1) * H - 40) / (4 * H)], 'w': metres, 'h': (H - 40) / r}      # empty rows between the strips: no line of the next strip above the crowns
    q_ = np.asarray(sheet).astype('f4'); m_ = q_[..., 3] > 128; mean_ = q_[m_][:, :3].mean(0); n_ = q_.copy(); n_[..., :3] = mean_ + .86 * (q_[..., :3] - mean_); dds.write(OUT / 'forest_band.dds', dds.bleed(np.asarray(tint(Image.fromarray(np.clip(n_, 0, 255).astype('uint8')), (1.16, 1.14, 1.30), .90))), coverage_ref=.45)      # the same rows with their light and shade, for the stepped slope 130-250 m away
    q_[..., :3] = mean_ + .33 * (q_[..., :3] - mean_); sheet = tint(Image.fromarray(np.clip(q_, 0, 255).astype('uint8')), (1.00, 1.07, 1.24), .92); dds.write(OUT / 'forest_strip.dds', dds.bleed(np.asarray(sheet)), coverage_ref=.45); return sheet


if __name__ == '__main__':
    info = {}; trees = ['konara_a', 'konara_b', 'kunugi', 'kashi_a', 'kashi_b', 'edge_a', 'sugi_a']
    # shii_*: evergreen oaks in flower, the pale crowns all over these hills in May
    items = [(n, tint((q := crown(n))[0], (1.12, 1.02, 1.32), .96), *q[1:], 980 if n.startswith('sugi') else 800) for t in trees for n in (t, t + '_r')]; items += [('shii_a' + n[7:], tint((q := crown(n))[0], (1.18, 1.16, .95), .86), *q[1:], 800) for n in ('kashi_a', 'kashi_a_r')]; sheet = pack('trees.dds', (4096, 4096), items, info, 'TREES'); hz = np.asarray(sheet.resize((2048, 2048), Image.Resampling.LANCZOS)).astype('f4'); leaf_ = hz[..., 3] > 128; mean_ = hz[leaf_][:, :3].mean(0); hz[..., :3] = np.clip((mean_ + .84 * (hz[..., :3] - mean_)) * [.91, .94, 1.07] + [8, 14, 14], 0, 255); dds.write(OUT / 'trees_far.dds', dds.bleed(hz.astype('uint8')), coverage_ref=.40)      # the same trees seen through 200 m of May haze
    small = [(n, *trimmed(n), 640) for n in ('bush_a', 'bush_b', 'bush_c', 'red_a')] + [(n, *trimmed(n), 440) for n in ('spray_green', 'spray_dark', 'spray_lime', 'spray_red', 'spray_dry')]; mute = {'red_a': (1.05, .85), 'spray_red': (1.08, .88), 'spray_dark': (1.12, 1.0), 'spray_green': (1.10, 1.0), 'spray_lime': (1.08, 1.0)}; small = [(n, tint(im, (k := mute.get(n, (1, 1)))[0:1] * 3, k[1]), *q) for n, im, *q in small]      # leaves in the sun as bright as in the videos, red-brown bushes less red
    wild = {'fan_g': (1.42, 1.0), 'fan_d': (1.02, .95), 'layer_g': (1.42, 1.0), 'layer_d': (1.02, .95), 'layer_o': (1.34, .95), 'shoot_g': (1.45, 1.0), 'twig_a': (1.05, 1.0), 'vine_g': (1.10, .92)}; small += [(n, tint((q := trimmed(n))[0], (k[0],) * 3, k[1]), *q[1:], round(q[2] * 340)) for n, k in wild.items()]      # wild shrubs (vegetation.wild)
    s2 = pack('plants.dds', (4096, 2048), small, info, 'PLANTS'); s3 = strips(info)
    ppm = lambda n: 300 if n.startswith('reed') or n == 'broad_c' else 400; hue = lambda n: (1.02, 1.03, 1.16) if n in ('tuft_w', 'tuft_p') else (1.06, 1.05, 1.24) if n in ('tuft_c', 'tuft_d', 'reed_a', 'reed_b') else (1.25, 1.24, 1.20) if n in ('tuft_e', 'tuft_t') else (1.24, 1.23, 1.14); low = [(n, tint((q := trimmed(n))[0], hue(n)), *q[1:], round(q[2] * ppm(n))) for n in [f'tuft_{c}' for c in 'abcdestfp'] + ['reed_a', 'reed_b', 'reed_g', 'broad_a', 'broad_b', 'broad_c']]; low += [('tuft_w', *silk('tuft_b', 5), 420), ('tuft_o', *(q := blossoms('tuft_a', 3))[:], 300), ('tuft_v', *(q := blossoms('tuft_b', 4, 40))[:], 290)] + [(k, *cane(i), 690) for k, i in (('cane_a', 11), ('cane_b', 12))]
    low += [(k, tint((q := trimmed(n))[0], hue_, sat), *q[1:], round(q[2] * 400)) for k, n, hue_, sat in (('heath_a', 'tuft_d', (1.26, 1.07, 1.02), .85), ('heath_b', 'tuft_c', (1.30, 1.06, 1.06), .74), ('heath_c', 'tuft_e', (1.22, 1.0, 1.06), .78))]      # dead growth of the brown slopes
    low += [('creeper_a', *creeper(21), 720), ('creeper_b', *creeper(22), 720)]
    low += [(k, tint((q := trimmed(n))[0], hue_, .82), *q[1:], round(q[2] * 300)) for k, n, hue_ in (('shade_a', 'reed_g', (.92, .86, .96)), ('shade_b', 'broad_c', (1.00, .94, 1.00)), ('shade_c', 'broad_b', (.95, .90, .98)), ('shade_d', 'tuft_a', (.90, .84, .94)))]      # the bank in the shade of the trees, exit of hairpin 3
    s4 = pack('grass_cards.dds', (4096, 2048), low, info, 'GRASS_CARD')
    (OUT / 'foliage.json').write_text(json.dumps(info, indent=1))
    bg = lambda s: Image.alpha_composite(Image.new('RGBA', s.size, (150, 178, 205, 255)), s).convert('RGB')
    a = bg(sheet).resize((700, 700)); b = bg(s2).resize((860, 430)); c = bg(s3).resize((860, 860 * s3.height // s3.width)); bg(s4).resize((1600, 800)).save(OUT / 'preview_grass_cards.jpg', quality=88); o = Image.new('RGB', (1560, 860), 'white'); o.paste(a, (0, 0)); o.paste(b, (700, 0)); o.paste(c, (700, 430)); o.save(OUT / 'preview_foliage.jpg', quality=88)
