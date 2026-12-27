"""Pit wall, gate, pit house, sheds, pit exit: what stands beside the final corner and the main straight on 2026. 2026-12-24

Positions: aerial photo + rays of the onboard frames with the height of the wall covers as a ruler.
World metres, x east, z south. Meshes whose name starts with 1WALL collide; cloth, bars and boards are only visible. All textures are drawn here.
"""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import gaussian_filter

FONTS = 'C:/Windows/Fonts/'
HOUSE = dict(base=(251.74, -49.02), along=(-.6316, .7753), away=(.7753, .6316))         # north end of the front edge of the big roof; along = driving direction, away = from the track (aerial photo from above, 2026-12-26)
GATE = dict(wall=(229.24, -29.00), infield=(217.02, -39.58), bottom=2.12, top=3.17)      # post by the wall from six frames; heights of the board as world heights; level (three laps, st 960-968)
SHED_FRONT = [(267.26, -69.69), (257.85, -58.03)]                                       # front edge of the car port's roof, north of the pit house


# ---- textures ----------------------------------------------------------------------------------------------------------------
def textures(folder, material):
    shed_textures(folder, material); rng = np.random.default_rng(1005)

    def n(h, w, sy, sx=None): a = gaussian_filter(rng.normal(size=(h, w)), (sy, sx or sy), mode='wrap'); return a / a.std()

    def save(name, a, colour, spec=.03, **k): file = 'pit_' + name.lower() + '.png'; Image.fromarray(np.clip(a, 0, 255).astype('uint8')).save(folder / file); material(name, colour, file, spec, **k)
    N = 512; y, x = np.mgrid[:N, :N] / N
    row = (y * 8) % 1; save('SIDING_WHITE', np.array([232, 225, 215]) * ((1 - .30 * (row > .93) - .06 * (row > .80) + .02 * n(N, N, 40) + .012 * n(N, N, 1, 30)) - np.clip(n(N, N, 60, 2.5) - 1.0, 0, 1.4) * .07)[..., None], (232, 225, 215), .05, props={'ksAmbient': .57, 'ksDiffuse': .42})          # boards of 23.5 cm
    row = (x * 8) % 1; save('SIDING_UPRIGHT', np.array([232, 225, 215]) * ((1 - .26 * (row > .94) - .04 * (row > .84) + .02 * n(N, N, 40) + .012 * n(N, N, 30, 1)) - np.clip(n(N, N, 2.5, 60) - 1.0, 0, 1.4) * .06)[..., None], (232, 225, 215), .05, props={'ksAmbient': .57, 'ksDiffuse': .42})          # control room: boards upright (frames st 928-944)
    wave = np.sin(x * 2 * np.pi * 32); rust = np.clip(n(N, N, 20, 4) * .6 + n(N, N, 4) * .4 - .9, 0, 1)[..., None]
    save('ROOF_DARK', (np.array([74, 68, 64]) * (1 + .16 * wave + .10 * n(N, N, 50, 6))[..., None]) * (1 - rust * .5) + np.array([96, 70, 52]) * rust * .5, (74, 68, 64), .06)
    save('ROOF_WHITE', np.array([216, 218, 216]) * ((1 + .05 * wave + .02 * n(N, N, 40)) - np.clip(n(N, N, 70, 5) - .9, 0, 1.2) * .10)[..., None], (216, 218, 216), .06)
    save('ROOF_GREY', np.array([172, 179, 188]) * ((1 + .05 * wave + .02 * n(N, N, 40)) - np.clip(n(N, N, 70, 5) - .9, 0, 1.2) * .10)[..., None], (172, 179, 188), .06)
    save('ROOF_TEAL', np.array([70, 146, 166]) * ((1 + .05 * wave + .02 * n(N, N, 40)) - np.clip(n(N, N, 70, 5) - .9, 0, 1.2) * .10)[..., None], (70, 146, 166), .06)
    save('TUBE_WHITE', np.array([216, 209, 199]) * (1 + .03 * n(N, N, 30))[..., None] * (1 - rust * .45) + np.array([120, 84, 60]) * rust * .45, (216, 209, 199), .12, props={'ksAmbient': .60, 'ksDiffuse': .30})
    save('POST_RUST', np.array([104, 78, 64]) * (1 + .10 * n(N, N, 40, 4) + .06 * n(N, N, 2))[..., None], (104, 78, 64), .04)
    corr = np.sin(x * 2 * np.pi * 20); save('WALL_TAN', np.array([150, 136, 112]) * (1 + .10 * corr + .05 * n(N, N, 60, 8) - np.clip(n(N, N, 50, 3) - .9, 0, 1.4) * .12)[..., None], (150, 136, 112), .04)
    # covers of the pit wall: four different cloths side by side in one picture; folds come from the shape, here only stains and seams
    def folded(kind):
        """light and shade of a folded cloth 1.85 x .95 m: 0 almost taut, 1 folds fanning out from the upper left corner, 2 narrow pleats, 3 a few wide folds"""
        X, Y = np.meshgrid((np.arange(512) + .5) / 512 * 1.85, (np.arange(N) + .5) / N * .95); hh = np.zeros_like(X); ridge = lambda t: np.exp(-np.abs(t) ** 1.6)
        if kind == 1:
            r = np.hypot(X + .06, Y + .05); th = np.degrees(np.arctan2(Y + .05, X + .06)); a = 9.
            while a < 86: wd = rng.uniform(2.6, 5.6); hh += rng.uniform(.020, .046) * ridge((th - a - 5 * np.sin(r * 2.2 + a)) / wd) * np.clip((r - .05) / .30, 0, 1) * np.clip((1.95 - r) / .7, 0, 1); a += rng.uniform(9, 19)
        elif kind == 2:
            x0 = .02
            while x0 < 1.85: wd = rng.uniform(.012, .026); sl = rng.normal(0, .05); hh += rng.uniform(.008, .020) * ridge((X - x0 - sl * Y - .008 * np.sin(Y * 9 + x0 * 20)) / wd) * (.35 + .65 * np.clip(Y / .45, 0, 1)); x0 += rng.uniform(.045, .13)
        elif kind == 3:
            x0 = rng.uniform(.05, .25)
            while x0 < 1.85: wd = rng.uniform(.028, .055); sl = rng.normal(.05, .16); hh += rng.uniform(.026, .050) * ridge((X - x0 - sl * Y) / wd) * (.45 + .55 * np.clip(Y / .5, 0, 1)); x0 += rng.uniform(.17, .36)
        for _ in range(7 if kind == 0 else 4): x0, s0, wd = rng.uniform(0, 1.85), rng.normal(0, 1.1), rng.uniform(.012, .035); up = rng.random() < .6; hh += rng.uniform(.004, .010) * ridge((X - x0 - s0 * (Y if up else .95 - Y)) / wd / math.hypot(1, s0)) * np.clip(1.2 - (Y if up else .95 - Y) / .95 * 1.2, 0, 1)
        hh += .006 * n(N, 512, 60) + .0008 * n(N, 512, 12); hy, hx = np.gradient(hh, .95 / N, 1.85 / 512); lum = np.clip((.42 * hx + .40 * hy + .81) / np.sqrt(1 + hx ** 2 + hy ** 2) / .81, .30, 1.28); ao = 1 - .34 * np.clip((gaussian_filter(hh, (22, 11)) - hh) / .012, 0, 1); q = gaussian_filter((1 + .85 * (lum - 1)) * ao, 1.1); return q / q.mean()
    W = 2048; yy, xx = np.mgrid[:N, :W]; u = (xx % 512) / 512; v = yy / N
    for name, c, dirt in (('CLOTH_YELLOW', (255, 141, 32), .10), ('CLOTH_ORANGE', (255, 122, 10), .10), ('CLOTH_TEAL', (60, 136, 144), .12), ('CLOTH_CREAM', (206, 184, 122), .24)):
        soft = 1 + .022 * n(N, W, 30, 9) + .012 * n(N, W, 3); crease = np.zeros((N, W))
        for k in range(4):
            for _ in range(9):
                x0, sl, w0, a0 = rng.uniform(.05, .95), rng.normal(0, .55), rng.uniform(.006, .016), rng.uniform(.05, .13); m = (xx // 512) == k; dist = (u - x0 - sl * (v - (0 if rng.random() < .6 else 1))); crease += m * (np.exp(-(dist / w0) ** 2) * -a0 + np.exp(-((dist - w0 * 1.8) / w0) ** 2) * a0 * .6) * np.clip(1.2 - v, .2, 1)
        lit = soft + crease
        if name != 'CLOTH_ORANGE': lit = (1 + .5 * (soft - 1)) * (1 + (.45 if name == 'CLOTH_YELLOW' else .8) * (np.concatenate([folded(k) for k in range(4)], 1) - 1))      # the orange covers of the east straight have their folds in the shape
        a = np.array(c, float) * np.clip(lit, .2, 1.4)[..., None] ** np.array([1.0, 1.10, 1.25]); k = np.clip(n(N, W, 30) * .55 + n(N, W, 6) * .4 + (v - .72) * 2.2 - .35, 0, 1)[..., None] * dirt; a = a * (1 - k) + np.array([94, 80, 60]) * k
        for q, (cu, cv, ru, rv) in enumerate(((.55, .58, .20, .22), (.30, .75, .26, .16))): blot = np.exp(-(((xx / 512 - [0, 2][q]) - cu) / ru) ** 2 - ((v - cv) / rv) ** 2) * (.6 + .4 * np.clip(n(N, W, 5), -1, 1)); a = a * (1 - .16 * np.clip(blot, 0, 1)[..., None]) + np.array([84, 64, 40]) * .16 * np.clip(blot, 0, 1)[..., None]
        seam = (u < .012) | (u > .988) | (v > .985); a[seam] *= .74; save(name, a, c, .03, **({'props': {'ksAmbient': .70, 'ksDiffuse': .29}} if name == 'CLOTH_YELLOW' else {'props': {'ksAmbient': .64, 'ksDiffuse': .25}} if name == 'CLOTH_ORANGE' else {}))      # the covers glow orange in the sun and in the shade (video st 860-990, compared in the game 2026-12-26)
    rib = (y * 24) % 1; save('WALL_RIBBED', np.array([146, 124, 102]) * (1 - .34 * (rib > .80) + .06 * (rib < .25) + .05 * n(N, N, 4, 60) - np.clip(n(N, N, 60, 4) - 1.1, 0, 1.4) * .12)[..., None], (146, 124, 102), .04)
    save('PANEL_NAVY', np.array([44, 52, 75]) * (1 - .10 * (((x * 6) % 1) < .03) + .03 * n(N, N, 40) + .015 * n(N, N, 2))[..., None], (38, 55, 82), .07); save('TRIM_WHITE', np.array([232, 233, 230]) * (1 + .02 * n(N, N, 30) - np.clip(n(N, N, 50, 4) - 1.1, 0, 1) * .06)[..., None], (232, 233, 230), .06); save('TOWER_LIGHT', np.array([214, 206, 198]) * (1 + .05 * n(N, N, 50) + .02 * n(N, N, 3) - np.clip(n(N, N, 60, 4) - .9, 0, 1.4) * .14)[..., None], (206, 207, 199), .06, props={'ksAmbient': .64, 'ksDiffuse': .22}); save('SKY_GLASS', np.array([176, 198, 214]) * (1 + .03 * n(N, N, 60))[..., None], (176, 198, 214), .30, props={'ksAmbient': .55, 'ksDiffuse': .18}); save('RUST_RED', np.array([116, 58, 42]) * (1 + .25 * n(N, N, 20) + .12 * n(N, N, 3))[..., None], (116, 58, 42), .04); save('WIRE_GREY', np.array([126, 130, 130]) * (1 + .05 * n(N, N, 9))[..., None], (126, 130, 130), .08); save('PYLON_STEEL', np.array([142, 152, 160]) * (1 + .04 * n(N, N, 9))[..., None], (142, 152, 160), .08); save('BOX_GREY', np.array([176, 171, 163]) * (1 - .10 * (((x * 12) % 1) < .12) + .03 * n(N, N, 40))[..., None], (176, 171, 163), .06); save('CURTAIN', np.array([196, 184, 172]) * (1 + .10 * np.sin(x * 2 * np.pi * 14) + .04 * n(N, N, 30, 3))[..., None], (196, 184, 172), .10); save('CONCRETE_POLE', np.array([150, 146, 138]) * (1 + .05 * n(N, N, 40, 6))[..., None], (150, 146, 138), .04)
    f = lambda file, s: ImageFont.truetype(FONTS + file, s)

    def aged(im, amount=.10):
        a = np.asarray(im).astype(float); h, w = a.shape[:2]; q = n(h, w, h / 5, 3); r = n(h, w, h / 5); return Image.fromarray(np.clip(a * (1 + .025 * r[..., None]) - amount * 60 * np.clip(q - .8, 0, 1)[..., None], 0, 255).astype('uint8'))
    im = Image.new('RGB', (4096, 256), (204, 205, 203)); d = ImageDraw.Draw(im); t = Image.new('L', (1900, 256), 0); q = ImageDraw.Draw(t); q.text((950, 126), 'BRIDGESTONE', font=f('ariblk.ttf', 205), fill=255, anchor='mm'); bb = t.getbbox(); t = t.crop(bb).resize((1200, 160)); t = t.transform(t.size, Image.Transform.AFFINE, (1, .20, -16, 0, 1, 0), Image.Resampling.BICUBIC); im.paste((34, 34, 36), (1402, 50), t); d.line([(1400, 152), (1466, 44)], fill=(204, 205, 203), width=11); d.polygon([(1418, 104), (1456, 50), (1424, 50)], fill=(176, 30, 36))
    for k in range(0, 4096, 512): d.line((k, 0, k, 255), fill=(184, 185, 183), width=3)
    aged(im, .16).save(folder / 'pit_gate.png'); material('GATE_BOARD', (204, 205, 203), 'pit_gate.png', .06)
    # ground floor of the pit house: dark glazing, door, posters
    # what one sees in the shade below deck, house and car port: posts, benches, boards, boxes, cars (44 m x 2.5 m; the last third is the car port)
    im = Image.new('RGB', (4096, 256), (112, 97, 92)); d = ImageDraw.Draw(im); r2 = np.random.default_rng(4); R = lambda lo, hi: int(r2.integers(lo, hi))
    for k in range(90): x0, y0 = R(0, 4096), R(70, 235); w = R(30, 190); c = R(70, 150); d.rectangle((x0, y0, x0 + w, y0 + R(8, 60)), fill=(c, int(c * .90), int(c * .86)))
    for k in range(26): x0, y0 = R(0, 4000), R(58, 215); w = R(60, 240); c = R(150, 205); d.rectangle((x0, y0, x0 + w, y0 + R(3, 7)), fill=(c, c - 8, c - 14))
    x0 = 0
    while x0 < 4096: w = R(9, 15); d.rectangle((x0, 0, x0 + w, 255), fill=(58, 48, 45)); x0 += R(130, 300)
    for k in range(34): x0, y0 = R(0, 4040), R(110, 205); w, h_ = R(16, 58), R(14, 44); d.rectangle((x0, y0, x0 + w, y0 + h_), fill=((206, 200, 194), (178, 172, 168), (150, 96, 92), (120, 116, 140), (196, 188, 176), (140, 128, 118))[R(0, 6)])
    for k in range(9): x0, y0 = R(2700, 4000), R(96, 130); w = R(120, 190); c = ((214, 206, 206), (120, 112, 158), (196, 168, 180), (206, 202, 200))[R(0, 4)]; d.rounded_rectangle((x0, y0 + 26, x0 + w, 235), 14, fill=c); d.rounded_rectangle((x0 + 16, y0, x0 + w - 16, y0 + 60), 12, fill=c); d.rounded_rectangle((x0 + 26, y0 + 8, x0 + w - 26, y0 + 40), 8, fill=(62, 58, 64))
    z = np.asarray(im, float); v = np.linspace(0, 1, 256)[:, None, None]; z = z * np.interp(v, [0, .12, .40, .75, 1], [.42, .55, .95, 1.05, .80]); im = Image.fromarray(np.clip(gaussian_filter(z, (1.0, 1.0, 0)), 0, 255).astype('uint8'))
    aged(im, .12).save(folder / 'pit_facade.png'); material('FACADE_DARK', (112, 97, 92), 'pit_facade.png', .03, props={'ksAmbient': .60, 'ksDiffuse': .16}); material('SHADE_FLOOR', (66, 60, 55), None, .02, props={'ksAmbient': .42, 'ksDiffuse': .12}); material('SHADE_POST', (70, 61, 56), None, .03, props={'ksAmbient': .46, 'ksDiffuse': .14})
    im = Image.new('RGB', (1024, 512), (232, 229, 226)); d = ImageDraw.Draw(im); d.rectangle((26, 22, 998, 352), fill=(236, 232, 232)); d.rectangle((34, 30, 990, 344), fill=(46, 36, 118)); d.rectangle((34, 30, 990, 98), fill=(200, 34, 62)); d.rectangle((34, 326, 990, 344), fill=(200, 34, 62)); w_ = Image.new('L', (1100, 330), 0); q_ = ImageDraw.Draw(w_); q_.text((560, 172), "WAKO'S", font=f('ariblk.ttf', 212), fill=255, anchor='mm', stroke_width=7, stroke_fill=255)
    w_ = w_.transform(w_.size, Image.AFFINE, (1, .22, -36, 0, 1, 0)).resize((930, 268), Image.LANCZOS); e_ = w_.filter(ImageFilter.MaxFilter(9)); im.paste((24, 20, 60), (46, 68), e_); im.paste((240, 238, 238), (46, 68), w_); d.ellipse((588, 172, 664, 262), fill=(206, 34, 56)); d.polygon([(600, 190), (652, 190), (640, 128)], fill=(206, 34, 56)); d.text((512, 430), 'SUPER-QUALITY', font=f('timesbd.ttf', 104), fill=(38, 38, 44), anchor='mm'); im.save(folder / 'pit_board.png'); material('PIT_BOARD', (120, 90, 120), 'pit_board.png', .06)


# ---- shapes ------------------------------------------------------------------------------------------------------------------
def shed_textures(folder, material):
    """Workshop front, its boards, the board on the shed roof and the red leaves on the bank (frames st 988-1008)."""
    rng = np.random.default_rng(2612); N = 512; y, x = np.mgrid[:N, :N] / N; n = lambda sy, sx=None: (lambda a: a / a.std())(gaussian_filter(rng.normal(size=(N, N)), (sy, sx or sy), mode='wrap'))
    def save(name, a, colour, spec, amb, dif): Image.fromarray(np.clip(a, 0, 255).astype('uint8')).save(folder / ('pit_' + name.lower() + '.png')); material(name, colour, 'pit_' + name.lower() + '.png', spec, props={'ksAmbient': amb, 'ksDiffuse': dif})
    joint = 1 - .35 * (((x * 4.4) % 1) < .03); streak = 1 - np.clip(n(70, 3) - .9, 0, 1.4) * .12; save('WORKSHOP_GREY', np.array([122, 116, 122]) * (joint * streak * (1 + .05 * n(30)))[..., None], (122, 116, 122), .03, .57, .20); save('WORKSHOP_PALE', np.array([214, 211, 212]) * (streak * (1 + .04 * n(40)))[..., None], (214, 211, 212), .04, .42, .16)
    save('TOWER_DADO', np.array([140, 137, 130]) * (streak * (1 + .07 * n(50, 9) + .03 * n(2)))[..., None], (140, 137, 130), .03, .55, .20); save('GLASS_DUSTY', np.array([150, 141, 137]) * (1 + .09 * n(26, 40) + .04 * n(5))[..., None], (150, 141, 137), .25, .60, .16)
    k = .8 * n(3.2) + 1.1 * n(13) + .35 * n(1); pal = np.array([[80, 58, 51], [112, 80, 69], [138, 94, 80], [160, 112, 94], [124, 116, 78]], float); q = np.clip((k + 1.9) / 3.8, 0, .999) * 3; i = q.astype(int); a = pal[i] * (1 - (q - i))[..., None] + pal[i + 1] * (q - i)[..., None]; g_ = np.clip(n(9) - 1.35, 0, 1)[..., None]; save('RED_LEAVES', a * (1 - g_) + pal[4] * g_, (128, 86, 74), 0.0, .54, .18)
    im = Image.new('RGB', (2048, 272), (236, 233, 232)); d = ImageDraw.Draw(im); jp = lambda s: ImageFont.truetype(FONTS + 'meiryob.ttc', s)
    d.text((256 + 256, 74), 'カレーの店', font=jp(88), fill=(176, 58, 56), anchor='mm'); d.text((256 + 256, 196), 'ランチ', font=jp(100), fill=(70, 62, 66), anchor='mm')
    for c, (u, v) in ((2, ('営業', '時間')), (3, ('休憩', '所'))): d.text((512 * c + 110, 66), u, font=jp(64), fill=(60, 58, 66), anchor='mm'); d.text((512 * c + 400, 66), v, font=jp(64), fill=(60, 58, 66), anchor='mm'); d.text((512 * c + 70, 160), '1', font=jp(46), fill=(90, 88, 96), anchor='mm')
    for c in range(5): d.line((512 * c, 0, 512 * c, 271), fill=(70, 66, 70), width=10)
    z = np.asarray(im, float) * (1 - np.clip(rng.normal(size=(272, 2048)), 0, 3)[..., None] * .012); z *= (1 - np.clip(gaussian_filter(rng.normal(size=(272, 2048)), (60, 5)) * 60 - .7, 0, 1.2) * .10)[..., None]; save('WORKSHOP_BOARDS', z, (236, 233, 232), .03, .47, .14)
    im = Image.new('RGB', (512, 128), (44, 52, 96)); d = ImageDraw.Draw(im); w = Image.new('L', (512, 128), 0); ImageDraw.Draw(w).text((190, 64), 'TOA', font=ImageFont.truetype(FONTS + 'ariblk.ttf', 104), fill=255, anchor='mm'); w = w.transform(w.size, Image.Transform.AFFINE, (1, .18, -12, 0, 1, 0), Image.Resampling.BICUBIC); im.paste((240, 240, 238), (0, 0), w); d.rectangle((372, 26, 490, 102), fill=(212, 210, 212)); save('BOARD_TOA', np.asarray(im, float), (44, 52, 96), .04, .80, .22)


def hexa(c, tile=4.0):
    """Body with eight free corners (four below, four above, same order). Returns P, T, UV with the picture upright on the sides."""
    c = np.asarray(c, float); m = c.mean(0); P, T, UV = [], [], []
    for f in ((0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7), (3, 2, 1, 0)):
        q = c[list(f)]; k = np.cross(q[1] - q[0], q[3] - q[0]); q = q[::-1] if k @ (q.mean(0) - m) < 0 else q; e = q[np.argmax(np.linalg.norm(q - q[0], axis=1) * (abs(q[:, 1] - q[0, 1]) < .6))] - q[0]; side = f[0] < 4 and f[2] > 3
        h = np.array([e[0], 0, e[2]]); h /= max(np.linalg.norm(h), 1e-6); w = np.array([-h[2], 0, h[0]]); u = (q @ h) / tile; v = -q[:, 1] / tile if side else (q @ w) / tile; o = len(P) * 4; P.append(q); T += [[o, o + 1, o + 2], [o, o + 2, o + 3]]; UV.append(np.column_stack((u, v)))
    return np.vstack(P), np.array(T), np.vstack(UV)


def sheet(q, out, uv):
    """One visible face: four corners around, facing out."""
    q = np.asarray(q, float); T = np.array([[0, 1, 2], [0, 2, 3]]); T = T if np.cross(q[1] - q[0], q[2] - q[0]) @ np.asarray(out, float) > 0 else T[:, [0, 2, 1]]; return q, T, np.asarray(uv, float)


def corrugated(p0, p1, depth, y0, y1, drop, wave=.13, amp=.022, over=(.35, .35)):
    """Corrugated roof seen from above and below; p0, p1 = front edge in plan, depth = plan vector to the back, drop = fall to the back."""
    p0, p1, depth = (np.asarray(v, float) for v in (p0, p1, depth)); L = np.linalg.norm(p1 - p0); e = (p1 - p0) / L; f = depth / np.linalg.norm(depth); s = np.arange(-over[0], L + over[1], wave / 6); y = y0 + (y1 - y0) * np.clip(s / L, -.05, 1.05) + amp * np.sin(s / wave * 2 * np.pi)
    rows = [np.column_stack(((p0 + e * s[:, None] - f * .45 + depth * k)[:, 0], y - drop * k, (p0 + e * s[:, None] - f * .45 + depth * k)[:, 1])) for k in (0, 1)]; m = len(s); P = np.vstack(rows); i = np.arange(m - 1); T = np.vstack((np.column_stack((i, i + 1, i + m)), np.column_stack((i + 1, i + m + 1, i + m)))); c = np.cross(P[T[0, 1]] - P[T[0, 0]], P[T[0, 2]] - P[T[0, 0]]); T = T if c[1] > 0 else T[:, [0, 2, 1]]
    uv = np.column_stack((np.tile(s / 4, 2), np.repeat([0, np.linalg.norm(depth) / 4], m))); return [(P, T, uv), (P - [0, .012, 0], T[:, [0, 2, 1]], uv)]


def cloth(a, b, away, base, height, width, variant, rng, nu=26, nv=6):
    """Tarpaulin over one wall cushion, hanging a little over the ground on the track side."""
    a, b, away = (np.asarray(v, float) for v in (a, b, away)); L = np.linalg.norm(b - a); e = (b - a) / L; u = np.linspace(0, 1, nu + 1); prof = [(.98, 0.10, 0), (.55, 1.0, 0), (.07, 1.0, .1), (.018, .994, .2), (.00, .960, .35)] + [(0, .955 - .955 * k / nv, .45 + .55 * k / nv) for k in range(1, nv + 1)]
    folds = [(rng.uniform(.0, 1.0), rng.normal(0, .35), rng.uniform(.016, .050), rng.uniform(.012, .042)) for _ in range(10)]; pull = rng.uniform(-.5, .5); P, UV = [], []; hh = height * (1 + .012 * np.sin(u * 5 + rng.uniform(0, 6)))
    for d, y, k in prof:
        w = np.zeros(nu + 1); v = 1 - y
        for x0, sl, wd, am in folds: w += am * np.exp(-((u - x0 - sl * v) / wd) ** 2)
        w = (w + .020 * np.sin(np.pi * u) * np.sin(np.pi * min(1, v + .1)) + .012 * np.sin(u * 21 + pull * 9 + v * 3)) * k; edge = np.minimum(u, 1 - u) < .5 / nu; w[edge] *= .25; s = (u - .5) * (L + .012 * k) + L / 2 + pull * .02 * v
        q = a + e * s[:, None] + away * (d * width - w - (.020 if d == 0 else 0))[:, None]; P.append(np.column_stack((q[:, 0], base + hh * y + (.018 * np.sin(u * 13 + pull * 5) * (y == 0)), q[:, 1]))); UV.append(np.column_stack(((variant + .006 + u * .988) / 4, np.full(nu + 1, np.clip(v * .97 + (.02 if d == 0 else 0), 0, .985)))))
    m = len(prof); P = np.array(P); i = np.arange(m * (nu + 1)).reshape(m, -1); A, B, C, D = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(); T = np.vstack((np.column_stack((A, B, C)), np.column_stack((B, D, C)))); X = P.reshape(-1, 3); uv = np.vstack(UV); c = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]); T = T if (c[:, 0] * -away[0] + c[:, 2] * -away[1] + c[:, 1] * .3).sum() > 0 else T[:, [0, 2, 1]]
    N = np.zeros_like(X); c = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])
    for k in range(3): np.add.at(N, T[:, k], c)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9); caps = []                                                                    # closed ends
    for col, sgn in ((0, -1), (nu, 1)): q = P[:, col]; mid = q.mean(0); o = len(X) + sum(len(z[0]) for z in caps); V = np.vstack((q, mid)); t = np.array([[k, k + 1, m] for k in range(m - 1)]); n_ = np.cross(V[t[2, 1]] - V[t[2, 0]], V[t[2, 2]] - V[t[2, 0]]); t = t if (n_[0] * e[0] + n_[2] * e[1]) * sgn > 0 else t[:, [0, 2, 1]]; caps.append((V, t + o, np.tile([e[0] * sgn, 0, e[1] * sgn], (m + 1, 1)), np.tile([(variant + .1) / 4, .5], (m + 1, 1))))
    return np.vstack([X] + [z[0] for z in caps]), np.vstack([T] + [z[1] for z in caps]), np.vstack([N] + [z[2] for z in caps]), np.vstack([uv] + [z[3] for z in caps])


def bar(p, q, r):
    """square tube between two points in space"""
    p, q = np.asarray(p, float), np.asarray(q, float); d = q - p; d /= np.linalg.norm(d); s = np.cross(d, [0, 1, 0]) if abs(d[1]) < .95 else np.cross(d, [1, 0, 0]); s /= np.linalg.norm(s); v = np.cross(s, d); c = [p + (s * i + v * j) * r / 2 for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; return hexa(c + [x + q - p for x in c])[:2]


def yaw_of(d): return math.degrees(math.atan2(d[1], d[0]))


# ---- the pit wall ------------------------------------------------------------------------------------------------------------
class Wall:
    """Middle of the covers of the final corner, s in metres from the white tyre stack; away points to the pit."""
    def __init__(self, b):
        self.b = b; self.feature = next(q for q in b.g.TRACE['sponge_barriers'] if q['name'] == 'Pit_wall'); self.p, t, self.s, self.length = b.g.smooth_path(b.g.to_world(self.feature['points']), .1); self.t = t; self.n = np.column_stack((-t[:, 1], t[:, 0])); far = b.g.CENTER[np.argmin(((b.g.CENTER[None] - self.p[::40, None]) ** 2).sum(2), 1)]; self.n *= -np.sign(((far - self.p[::40]) * self.n[::40]).sum())

    def at(self, s, off=0.0):
        f = lambda a: np.array([np.interp(s, self.s, a[:, k]) for k in (0, 1)]); n = f(self.n); return f(self.p) + n / np.linalg.norm(n) * off

    def away(self, s): n = np.array([np.interp(s, self.s, self.n[:, k]) for k in (0, 1)]); return n / np.linalg.norm(n)


def covers(b, w):
    rng = np.random.default_rng(77); W, H = w.feature['width_m'], w.feature['height_m']; out = {}
    for a, c, colour in w.feature['spans_m']:
        if c > w.length + .3: continue
        c = min(c, w.length); f0, f1 = w.at(a + .01, -W / 2 - .02), w.at(c - .01, -W / 2 - .02); m = w.at((a + c) / 2); out.setdefault(colour.replace('PAD', 'CLOTH'), []).append(cloth(f0, f1, w.away((a + c) / 2), b.h(m) - .015, H + .055, W + .05, int(rng.choice(4, p=(.06, .10, .54, .30) if a > 66 else (.34, .40, .04, .22))), rng))      # narrow pleats only near the gantry
    for mat, l in out.items(): b.put('PIT_WALL_' + mat, l, mat)


def bars(b, pts, heights, r, step=2.0):
    """round-ish tube along plan points at given heights above the ground"""
    out = []
    for h in heights:
        for p, q in zip(pts[:-1], pts[1:]):
            y0, y1 = b.h(p) + h, b.h(q) + h; d = np.array([q[0] - p[0], y1 - y0, q[1] - p[1]]); L = np.linalg.norm(d); d /= L; s = np.cross(d, [0, 1, 0]); s /= np.linalg.norm(s); v = np.cross(s, d); c = [np.array([p[0], y0, p[1]]) + (s * i + v * j) * r / 2 for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; e = [x + d * L for x in c]; out.append(hexa([c[0], c[1], c[2], c[3], e[0], e[1], e[2], e[3]])[:2])
    return out


def fences(b, w):
    tube, wire = [], []; off = .30
    for s0, s1, kind in ((60.2, 71.6, 'net'), (72.6, 97.4, 'pales')):          # the mesh fence of the pit house stands 3.9 m behind the wall: pit_house()
        k = max(1, round((s1 - s0) / (2.05 if kind == 'net' else .95))); S = np.linspace(s0, s1, k + 1); P = [w.at(s, off) for s in S]; tube += bars(b, P, (1.93, 1.47, 1.02) if kind == 'net' else (1.87, 1.02), .055)
        if kind == 'net':
            for y in (1.17, 1.32, 1.62, 1.78): wire += bars(b, P, (y,), .013)
            for s in np.arange(s0 + .13, s1, .13): p = w.at(s, off); wire.append(b.box([p[0], b.h(p) + 1.47, p[1]], [.012, .92, .012]))
        else:
            for y in np.arange(1.16, 1.84, .165): wire += bars(b, P, (y,), .012)
            for a_, c_ in zip(S[:-1], S[1:]): wire += [b.box([*w.at(a_ + (c_ - a_) * f, off)[:1], b.h(w.at(a_ + (c_ - a_) * f, off)) + 1.44, w.at(a_ + (c_ - a_) * f, off)[1]], [.012, .84, .012]) for f in (.30, .5, .70)]
        for i, p in enumerate(P):
            d = w.at(min(S[i] + .1, s1), off) - w.at(S[i] - .1, off); y = yaw_of(d)
            if kind == 'net': tube.append(b.box([p[0], b.h(p) + .98, p[1]], [.055, 1.95, .055], y))
            else:
                d /= np.linalg.norm(d)
                for e in (-.045, .045): q = p + d * e; tube.append(b.box([q[0], b.h(q) + .94, q[1]], [.040, 1.86, .040], y))
    b.put('PIT_FENCE_TUBES', tube, 'TUBE_WHITE'); p, t = b.merge(wire); b.add_mesh('PIT_FENCE_NET', p, t, 'TUBE_WHITE', cast_shadows=False, lod_out=120.0)


def gate(b):
    a, c = np.array(GATE['wall']), np.array(GATE['infield']); L = np.linalg.norm(c - a); d = (c - a) / L; n = np.array([-d[1], d[0]]); h = min(b.h(a), b.h(c)); lo, hi = GATE['bottom'], GATE['top']; th = .16; up = lambda q, y: [q[0], y, q[1]]
    faces = []
    for sg, u0, u1 in ((1, 0, 1), (-1, 0, 1)):                                          # lettering on both sides, the same distance from the left end (frames st 412-460 and 960-968)
        p, q = (a, c) if sg * (n @ (np.array([245., -55]) - a)) > 0 else (c, a); o = n * sg * th; uv = [[u0, 1], [u1, 1], [u1, 0], [u0, 0]]; faces.append(sheet([up(p + o, lo), up(q + o, lo), up(q + o, hi), up(p + o, hi)], [o[0], 0, o[1]], uv))
    b.put('GATE_BOARDS', faces, 'GATE_BOARD'); parts = [b.box(up((a + c) / 2, y), [L + .05, .05, th * 2 + .05], yaw_of(d)) for y in (lo, hi)]
    for q, e in ((a, 1), (c, -1)):
        parts.append(b.box(up(q, (hi + h - .2) / 2 + .06), [.20, hi - h + .32, .20], yaw_of(d))); p0, p1 = np.array(up(q + d * e * .08, lo - 1.05)), np.array(up(q + d * e * 1.0, lo)); v = p1 - p0; l = np.linalg.norm(v); s = np.cross(v / l, [0, 1, 0]); s /= np.linalg.norm(s); t = np.cross(s, v / l); k = [p0 + (s * i + t * j) * .03 for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; parts.append(hexa(k + [x + v for x in k])[:2])
    b.put('1WALL_GATE_FRAME', parts, 'TUBE_WHITE'); lamps = [b.box(up(a + d * (L * .36 + k * .22), lo - .24), [.15, .15, .16], yaw_of(d)) for k in range(5)]; b.put('GATE_LAMPS', lamps, 'SHED_DARK'); b.put('GATE_LAMP_BAR', [b.box(up(a + d * (L * .36 + .44), lo - .13), [1.15, .03, .03], yaw_of(d))] + [b.box(up(a + d * (L * .36 + k), lo - .06), [.03, .14, .03]) for k in (0, .88)], 'STEEL')


# ---- buildings behind the wall -------------------------------------------------------------------------------------------------
def dark_back(b, o, T, N, parts, name, run=0.0):
    """Dark sheet behind an open ground floor, seen from both sides: (from, to, distance from the front, height of the upper edge)."""
    out = []
    for a0, a1, n, top in parts:
        S = np.linspace(a0, a1, max(2, int((a1 - a0) / 2.5) + 1))
        for u, v in zip(S[:-1], S[1:]):
            p, q = o + T * u + N * n, o + T * v + N * n; c = [[p[0], b.h(p) - .05, p[1]], [q[0], b.h(q) - .05, q[1]], [q[0], top, q[1]], [p[0], top, p[1]]]; k = [[run, 1], [run + (v - u) / 44, 1], [run + (v - u) / 44, 0], [run, 0]]; run += (v - u) / 44; out += [sheet(c, [-N[0], 0, -N[1]], k), sheet(c, [N[0], 0, N[1]], k)]
    b.put(name + '_FACADE', out, 'FACADE_DARK')


def shade_floor(b, o, T, N, parts, name):
    """Floor in the shade under a deck or roof, 2.5 cm above the ground: (from, to, front, back)."""
    out = []
    for a0, a1, n0, n1 in parts:
        S, R = np.linspace(a0, a1, max(2, int((a1 - a0) / 1.5) + 1)), np.linspace(n0, n1, 4); q = np.array([[o + T * s + N * v for v in R] for s in S]); y = np.array([[b.h(v) + .025 for v in row] for row in q])
        for i in range(len(S) - 1):
            for j in range(3): c = [[*q[m, k][:1], y[m, k], q[m, k][1]] for m, k in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))]; out.append(sheet(c, [0, 1, 0], [[0, 0], [1, 0], [1, 1], [0, 1]]))
    b.put(name + '_FLOOR', out, 'SHADE_FLOOR')


def pit_house(b):
    """Pit house, deck with the control room, mesh fence. Plan from the aerial photo straight above, heights and details from the onboard frames
    of five laps and the slanted photo (2026-12-26). a = metres along the driving direction from the north end of the big roof, n = away from the track, y = world height."""
    o, T, N = (np.array(HOUSE[k]) for k in ('base', 'along', 'away')); at = lambda a, n, y: np.array([*(o + T * a + N * n), y])[[0, 2, 1]]; G = lambda a, n: b.h(o + T * a + N * n); yaw = yaw_of(T); front, back, north = [-N[0], 0, -N[1]], [N[0], 0, N[1]], [-T[0], 0, -T[1]]
    big = lambda a, n: 4.78 - .06 * a / 17.5 - .20 * n / 5.3; small = lambda a, n: 3.78 - .30 * (n - .53) / 3.67
    body = lambda a0, a1, n0, n1, y0, top, tile: hexa([at(a0, n0, y0), at(a1, n0, y0), at(a1, n1, y0), at(a0, n1, y0), at(a0, n0, top(a0, n0) - .05), at(a1, n0, top(a1, n0) - .05), at(a1, n1, top(a1, n1) - .05), at(a0, n1, top(a0, n1) - .05)], tile)
    tube = lambda a0, n0, a1, n1, y0, y1, r: bar(at(a0, n0, y0), at(a1, n1, y1), r)
    A0, A1, N0, N1, FL = .53, 17.45, .22, 4.90, .92; S0, S1, M0, M1 = -10.70, -5.55, 1.10, 3.90; clad = lambda m: (m[0], m[1], m[2] + [0, .107])
    b.put('PIT_HOUSE_ROOM', [clad(body(A0, A1, N0, N1, FL, big, 1.88))], 'SIDING_WHITE'); b.put('PIT_HOUSE_CONTROL', [body(S0, S1, M0, M1, FL + .03, small, 1.88)], 'SIDING_UPRIGHT')
    r1 = corrugated(o + N * .45, o + T * 17.55 + N * .45, N * 5.3, big(0, 0), big(17.55, 0), .20, .245, .026, (0, 0)); r2 = corrugated(o + T * -11.05 + N * .98, o + T * -5.55 + N * .98, N * 3.67, small(0, .53), small(0, .53), .30, .245, .026, (0, 0)); b.put('PIT_HOUSE_ROOF', [r1[1], r2[1]], 'ROOF_DARK'); b.put('PIT_HOUSE_ROOF_TOP', [r1[0]], 'ROOF_GREY'); b.put('PIT_HOUSE_ROOF_SMALL', [r2[0]], 'ROOF_WHITE')
    b.put('PIT_HOUSE_ROOF_EDGE', [b.box(at(8.77, 5.26, big(8.7, 5.3) - .06), [17.5, .10, .04], yaw), b.box(at(-8.3, 4.17, small(0, 4.2) - .06), [5.5, .10, .04], yaw)], 'TRIM_WHITE')
    # windows: seven panes toward the track, one beside the door, three slits at the back; the band and the two small ones of the control room
    glass, light, dark = [], [], []; w0, pw, lo, hi = 2.50, 1.835, 2.30, 3.47
    for k in range(7): a = w0 + k * pw; glass.append(b.box(at(a + pw / 2, N0 - .015, (lo + hi) / 2), [pw - .08, hi - lo, .03], yaw))
    light += [b.box(at(w0 + k * pw, N0 - .025, (lo + hi) / 2), [.075, hi - lo + .08, .05], yaw) for k in range(8)] + [b.box(at(w0 + 3.5 * pw, N0 - .025, y), [7 * pw + .07, .055, .05], yaw) for y in (lo - .01, hi + .01)]
    glass += [b.box(at(A0 - .015, 2.6, 2.86), [1.80, .92, .03], yaw + 90)] + [b.box(at(a, N1 + .012, 3.86), [1.60, .30, .03], yaw) for a in (8.15, 9.95, 11.75)]; light += [b.box(at(A0 - .025, n, 2.86), [.05, 1.0, .05], yaw + 90) for n in (1.70, 2.6, 3.50)] + [b.box(at(A0 - .025, 2.6, y), [1.85, .05, .05], yaw + 90) for y in (2.39, 3.33)]
    c0, c1 = S0 + .12, S1 - .12; q = (c1 - c0) / 5; glass += [b.box(at((c0 + c1) / 2, M0 - .015, 2.30), [c1 - c0, .90, .03], yaw), b.box(at(S0 - .015, 2.30, 2.40), [1.55, .72, .03], yaw + 90), b.box(at(-8.25, M1 + .015, 2.45), [3.35, .58, .03], yaw)]; dark += [b.box(at(c0 + k * q, M0 - .03, 2.30), [.05, .92, .05], yaw) for k in range(6)] + [b.box(at((c0 + c1) / 2, M0 - .03, y), [c1 - c0, .05, .05], yaw) for y in (1.86, 2.74)]
    b.put('PIT_HOUSE_JOINTS', [b.box(at(w0 + k * pw, N0 - .004, (FL + lo) / 2), [.022, lo - FL - .02, .010], yaw) for k in (1, 3, 5, 7)] + [b.box(at(A0 + 1.0, N0 - .004, 1.3), [.35, .10, .10], yaw)], 'ROOF_GREY'); b.put('PIT_HOUSE_WINDOWS', glass, 'FINAL_WINDOW'); b.put('PIT_HOUSE_FRAMES', light, 'TRIM_WHITE'); b.put('PIT_HOUSE_FRAMES_DARK', dark, 'SHED_DARK'); b.put('PIT_HOUSE_DOOR', [b.box(at(A0 - .02, 1.08, 2.12), [.92, 2.18, .04], yaw + 90), b.box(at(A1 + .02, 1.05, 1.98), [.90, 2.05, .04], yaw + 90)], 'SHED_DARK')
    pipe = [tube(w0 - .10, N0 - .06, w0 - .10, N0 - .06, FL + .15, 4.45, .05), tube(w0 - .10, N0 - .06, w0 + .15, .02, 4.45, 4.68, .05), tube(A0 - .05, N0 + .15, A0 - .05, N0 + .15, 1.0, 4.4, .05), tube(S0 - .05, M0 + .15, S0 - .05, M0 + .15, 1.0, 3.45, .05), tube(S0 - .05, M1 - .2, S0 - .05, M1 - .2, 1.0, 3.35, .06)]; b.put('PIT_HOUSE_PIPES', pipe, 'SHED_DARK')
    lamps = [b.box(at(a, .22, big(a, 0) + .40), [.50, .30, .26], yaw) for a in (1.2, 6.1, 11.3, 17.3)] + [tube(a, .3, a, .3, big(a, 0) - .02, big(a, 0) + .28, .05) for a in (1.2, 6.1, 11.3, 17.3)]; b.put('PIT_HOUSE_LAMPS', lamps, 'TRIM_WHITE')
    # deck between the rooms and in front of the control room
    D0, D1, F0, B0 = -10.50, A0, -.60, 4.0; b.put('PIT_HOUSE_DECK', [b.box(at((D0 + D1) / 2, (F0 + B0) / 2, .90), [D1 - D0, .10, B0 - F0], yaw)], 'POST_RUST'); b.put('PIT_HOUSE_DECK_BEAMS', [b.box(at((D0 + D1) / 2, F0 + .05, .80), [D1 - D0, .18, .10], yaw)] + [b.box(at(a, (F0 + B0) / 2, .78), [B0 - F0, .14, .10], yaw + 90) for a in (-10.40, -7.95, -5.43, -2.92, -.43)], 'SHED_DARK'); b.put('PIT_HOUSE_DECK_EDGE', [b.box(at((D0 + D1) / 2, B0, .84), [D1 - D0, .24, .08], yaw)], 'TRIM_WHITE')
    Y = (2.03, 1.79, 1.56, 1.33, 1.02); rail = [tube(D0, F0 - .05, -.45, F0 - .05, y, y, .045 if y > 2 else .034) for y in Y] + [tube(D0, F0 - .05, D0, M0, y, y, .045 if y > 2 else .034) for y in Y] + [tube(S1, B0 - .05, A0, B0 - .05, y, y, .045 if y > 2 else .034) for y in Y]
    rail += [tube(a, F0 - .05, a, F0 - .05, .9, 2.03, .05) for a in (D0, -8.45, -6.30, -4.40, -2.42, -.45)] + [tube(a, B0 - .05, a, B0 - .05, .9, 2.03, .05) for a in (S1 + .1, -3.8, -2.0, -.2)]; b.put('PIT_HOUSE_RAILING', rail, 'TUBE_WHITE')
    b.put('PIT_HOUSE_APRON', [b.box(at((D0 + S1) / 2, F0 - .015, 1.38), [S1 - D0, .82, .015], yaw)], 'PREFAB_WHITE'); q0, q1 = at(-8.71, F0 - .09, .93), at(-7.03, F0 - .09, .93); up = np.array([0, .79, 0]); b.put('PIT_HOUSE_BOARD', [sheet([q0, q1, q1 + up, q0 + up], front, [[0, 1], [1, 1], [1, 0], [0, 0]] if np.cross(q1 - q0, up) @ front > 0 else [[1, 1], [0, 1], [0, 0], [1, 0]])], 'PIT_BOARD')
    for a0, a1, sag in ((-10.4, -8.7, .26), (-2.35, -.35, .22)): q = np.linspace(0, 1, 9); y = .96 - sag * 4 * q * (1 - q); b.put('PIT_HOUSE_HOSE_%d' % abs(a0), [tube(a0 + (a1 - a0) * q[k], F0 - .07, a0 + (a1 - a0) * q[k + 1], F0 - .07, y[k], y[k + 1], .045) for k in range(8)], 'TRIM_WHITE')
    # open below: posts, floor in the shade and a dark back sheet (the frames show nothing of the hill through it)
    post = lambda a, n, y1, w: b.box(at(a, n, (G(a, n) - .1 + y1) / 2), [w, y1 - G(a, n) + .1, w], yaw)
    b.put('1WALL_PIT_HOUSE_POSTS', [post(a, F0 + .05, .80, .16) for a in (-10.45, -5.43, -.43)], 'POST_RUST'); b.put('1WALL_PIT_HOUSE_POSTS_WHITE', [post(a, F0 + .05, .80, .10) for a in (-7.95, -2.92)], 'TUBE_WHITE')
    b.put('1WALL_PIT_HOUSE_POSTS_DARK', [post(a, 3.5, .84, .14) for a in (-10.3, -5.4, -.25)] + [post(a, .42, FL, .13) for a in (.70, 2.2, 7.2, 12.2, 17.3)], 'SHADE_POST'); b.put('1WALL_PIT_HOUSE_POSTS_BACK', [post(a, 4.78, FL, .18) for a in (.70, 2.2, 7.2, 12.2, 17.3)] + [b.box(at(a, 4.95, G(a, 4.9) + .42), [.30, .95, .22], yaw) for a in (2.2, 7.2, 12.2)], 'TRIM_WHITE')
    b.put('PIT_HOUSE_CEILING', [b.box(at((A0 + A1) / 2, (N0 + N1) / 2, FL - .02), [A1 - A0 - .04, .03, N1 - N0 - .04], yaw)] + [b.box(at(a, (N0 + N1) / 2, FL - .10), [N1 - N0 - .1, .16, .10], yaw + 90) for a in (.70, 2.2, 7.2, 12.2, 17.3)], 'SHED_DARK')
    dark_back(b, o, T, N, ((D0, A0, 3.92, .80), (A0, A1, 4.62, FL - .02)), 'PIT_HOUSE'); shade_floor(b, o, T, N, ((D0, A0, -.45, 3.92), (A0, A1, .10, 4.62)), 'PIT_HOUSE')
    # outside stair at the south end with its landing, stair from the deck to the paddock
    def stair(a0, n0, a1, n1, y0, y1, width, k):
        p, q = at(a0, n0, y0), at(a1, n1, y1); d = np.array([a1 - a0, n1 - n0]); L = np.hypot(*d); s = np.array([-d[1], d[0]]) / L * width / 2; ya = yaw_of(T * d[0] + N * d[1]); out = [b.box(p + (q - p) * (i + .5) / k, [L / k + .03, .05, width], ya) for i in range(k)]
        for e in (-1, 1): u, v = np.array([a0, n0]) + s * e, np.array([a1, n1]) + s * e; out += [tube(*u, *v, y0 - .05, y1 - .05, .08), tube(*u, *v, y0 + .95, y1 + .95, .04)] + [tube(*(u + (v - u) * f), *(u + (v - u) * f), y0 + (y1 - y0) * f - .05, y0 + (y1 - y0) * f + .95, .045) for f in (.02, .5, .98)]
        return out
    land = [b.box(at((A1 + 18.35) / 2, 1.05, .90), [18.35 - A1, .08, 1.25], yaw)] + [tube(18.35, .45, 18.35, 1.65, 1.42, 1.42, .05), tube(A1, .45, 18.35, .45, 1.42, 1.42, .05)] + [tube(a, n, a, n, G(a, n) - .05, y, .06) for a, n, y in ((18.35, .45, 2.55), (18.35, 1.65, 1.42))]
    b.put('PIT_HOUSE_STAIRS', land, 'TUBE_WHITE'); b.put('PIT_HOUSE_STAIRS_SOUTH', stair(17.92, 1.68, 17.92, 4.20, .90, G(17.9, 4.2), .84, 11), 'STEEL'); b.put('PIT_HOUSE_STAIRS_BACK', stair(-1.10, 4.45, .95, 4.45, .90, G(.9, 4.4), .85, 10), 'SHADE_POST'); b.put('PIT_HOUSE_STAIR_LAMP', [hexa([at(18.35 + .26 * math.cos(v) * k, .45 + n, 2.67 + .26 * math.sin(v) * k) for n, k in ((-.16, 1.0), (.10, .55)) for v in (w, w + math.pi / 2, w + math.pi, w + 1.5 * math.pi)])[:2] for w in (0, math.pi / 4)], 'TRIM_WHITE')
    # mesh fence in front of the open ground floor
    P0, P1, fn = -.43, 19.92, -.78; k = 8; tubes = [tube(P0, fn, P1, fn, y, y, .055) for y in (.80, .09, -.54)] + [tube(a, fn, a, fn, G(a, fn) - .1, .83, .06) for a in np.linspace(P0, P1, k + 1)]; b.put('1WALL_PIT_HOUSE_FENCE', tubes, 'TUBE_WHITE')
    wire = [b.box(at((P0 + P1) / 2, fn, y), [P1 - P0, .012, .012], yaw) for y in np.arange(-1.31, .78, .112)] + [b.box(at(a, fn, -.28), [.012, 2.10, .012], yaw) for a in np.arange(P0 + .125, P1, .125)]; p, f = b.merge(wire); b.add_mesh('PIT_HOUSE_FENCE_NET', p, f, 'TUBE_WHITE', cast_shadows=False, lod_out=140.0)
    things = [b.box(at(a, n, y), [w, h, d], yaw) for a, n, y, w, h, d in ((-3.7, 1.5, .20, 1.7, .11, .30), (-3.4, 2.0, -.52, 1.3, .06, .60), (-7.9, 2.4, -.72, 1.6, .05, .70), (9.9, 2.2, -.62, 1.7, .05, .65), (13.3, 1.9, -.66, 1.5, .05, .65))]
    for a, n, y, w, h, k in ((4.9, .75, -.18, .46, .42, .07), (7.1, .75, -.22, .40, .62, .08)): things += [b.box(at(a + s * (w - k) / 2, n, y), [k, h, .03], yaw) for s in (-1, 1)] + [b.box(at(a, n, y + s * (h - k) / 2), [w, k, .03], yaw) for s in (-1, 1)]
    b.put('PIT_HOUSE_THINGS', things, 'PREFAB_WHITE')
    for a, n, c, kind, turn in ((5.4, 2.4, 'CAR_WHITE', 'saloon', 82), (-1.3, 1.9, 'CAR_WHITE', 'hatch', 0), (14.6, 2.5, 'CAR_SILVER', 'hatch', 0), (-4.2, 8.2, 'CAR_WHITE', 'van', 90), (-13.0, 1.6, 'CAR_WHITE', 'hatch', 180), (-15.6, 1.5, 'CAR_BLUE', 'hatch', 0), (-18.3, 1.5, 'CAR_WHITE', 'van', 0), (-21.2, 1.6, 'CAR_RED', 'hatch', 180), (-23.8, 1.6, 'CAR_SILVER', 'saloon', 0)): b.car(o + T * a + N * n, yaw_of(-N) + turn + (a % 3) - 1, c, kind)


def low_shed(b):
    """Car port north of the control room: corrugated roof on posts, bars toward the track, open behind (aerial photos, 2026-12-26)."""
    p, q = (np.array(v) for v in SHED_FRONT); L = np.linalg.norm(q - p); T = (q - p) / L; N = np.array([-T[1], T[0]]); N = N if N[0] > 0 else -N; yaw = yaw_of(T); at = lambda a, n, y: np.array([*(p + T * a + N * n), y])[[0, 2, 1]]; G = lambda a, n: b.h(p + T * a + N * n); post = lambda a, n, y1, w: b.box(at(a, n, (G(a, n) - .1 + y1) / 2), [w, y1 - G(a, n) + .1, w], yaw)
    r = corrugated(p + N * .45, q + N * .45, N * 5.5, .74, .72, -.23, .22, .022, (0, 0)); b.put('LOW_SHED_ROOF', [r[1]], 'ROOF_DARK'); b.put('LOW_SHED_ROOF_TOP', [r[0]], 'ROOF_GREY'); b.put('LOW_SHED_EAVE', [b.box(at(L / 2, n, y), [L, .12, .08], yaw) for n, y in ((.35, .62), (4.45, .80))] + [b.box(at(a, 2.7, .73), [5.2, .12, .08], yaw + 90) for a in (.45, 5.4, 10.4, 14.9)], 'ROOF_DARK')
    b.put('1WALL_LOW_SHED_POSTS', [post(a, 4.45, .78, .14) for a in (.45, 5.4, 10.4)], 'TRIM_WHITE'); b.put('1WALL_LOW_SHED_POSTS_FRONT', [post(a, .35, .60, .12) for a in (.45, 5.4, 10.4)], 'SHADE_POST'); h = lambda a: G(a, 0)
    dark_back(b, p, T, N, ((0.1, L, 4.30, .66),), 'LOW_SHED', .65); shade_floor(b, p, T, N, ((0.1, L, .15, 4.62),), 'LOW_SHED')
    f = [b.box(at(a, -.02, (h(a) + .13 + .56) / 2), [.030, .43 - h(a), .030], yaw) for a in np.arange(-.9, L - .1, .125)] + [b.box(at(L / 2 - .45, -.02, y), [L + .9, .045, .035], yaw) for y in (h(L / 2) + .16, .55)]; b.put('LOW_SHED_BARS', f, 'TUBE_WHITE')


def pit_exit(b):
    """Wrapped blocks behind the thin line of the pit exit: green, faded pink, green, white and pink with loose sheets."""
    front = np.array([(201.3, 2.42), (197.0, 2.62), (195.1, 2.74), (192.4, 2.96), (188.3, 3.42)]); p, t, s, L = b.g.smooth_path(front, .1); at = lambda q: np.array([np.interp(q, s, p[:, k]) for k in (0, 1)]); rng = b.rng; from props import soft_block; out, sheets = {}, []; q = .55
    while q < L - .2:
        c = at(q); d = at(min(q + .3, L)) - at(max(q - .3, 0)); n = np.array([-d[1], d[0]]) / np.linalg.norm(d); n = n if n[1] > 0 else -n; m = c + n * .27; colour = 'TARP_TEAL' if q < 4.3 else 'TARP_PINK' if q < 6.2 else 'TARP_TEAL' if q < 8.95 else ('TARP_WHITE' if int(q) % 2 else 'TARP_PINK')
        out.setdefault(colour, []).append(soft_block([m[0], b.h(m) - .03, m[1]], [1.04, .86 * (1 + rng.normal(0, .03)), .52], yaw_of(d) + rng.normal(0, 1.6), rng, sag=.035)); q += 1.07
        if rng.random() < (.45 if q < 9 else .9): sheets.append(soft_block([m[0], b.h(m) + .80, m[1]], [rng.uniform(.8, 1.7), .09, .58], yaw_of(d) + rng.normal(0, 4), rng, hard=4, sag=.035, n=5))
    b.check('PIT_EXIT_BLOCKS', p, .02)
    for mat, l in out.items(): b.put('1WALL_PIT_EXIT_BLOCKS_' + mat, l, mat)
    b.put('PIT_EXIT_SHEETS', sheets, 'TARP_WHITE')


def office(b):
    """Two storeys with navy panels and white trims, lower annex in front of its north end, stair frame, lean-to at the back, box and van beside it.
    2026-12-25: placed from the two oblique aerial photos (roof corners) and the onboard frame st 896 (heights, windows); before it stood 2 m too far south and 1 m too high."""
    o = np.array([274.664, -89.854]); T = np.array([math.cos(math.radians(79.5)), math.sin(math.radians(79.5))]); N = np.array([T[1], -T[0]]); yaw = yaw_of(T); L = 9.24; D_ = 3.95; at = lambda a, n, y: [*(o + T * a + N * n)[:1], y, (o + T * a + N * n)[1]]; g0 = -2.05; box = b.box; navy, white, glass, curtain, grey = [], [], [], [], []
    slab = lambda a0, a1, n0, n1, y0, y1: box(at((a0 + a1) / 2, (n0 + n1) / 2, (y0 + y1) / 2), [a1 - a0, y1 - y0, n1 - n0], yaw)
    navy += [slab(0, L, 0, D_, g0, 3.95)]; white += [slab(-.47, 9.68, -.6, 4.1, 3.92, 4.27), slab(-.05, L + .05, -.09, .03, .92, 1.27), slab(-.05, L + .05, D_ - .03, D_ + .09, 1.04, 1.40)]; grey.append(slab(-.40, 9.61, -.53, 4.03, 4.27, 4.295))
    white += [slab(a - .05, a + .05, -.15, -.05, lo, hi) for a, lo, hi in ((.0, .9, 3.93), (1.89, 1.27, 3.30), (5.57, g0, 3.29), (7.36, g0, 3.29), (L, g0, 3.93), (5.30, g0, .5))] + [slab(a - .05, a + .05, D_ + .05, D_ + .15, g0 if a != 1.95 else 1.4, 3.93) for a in (.0, 1.95, L)]
    for a0, a1, lo, hi, c in ((.26, 1.75, 2.34, 3.04, 1), (2.17, 4.0, 2.32, 3.02, 0), (4.05, 5.31, 2.32, 2.96, 1), (5.73, 7.24, 2.40, 3.08, 0), (7.51, 8.97, 2.35, 3.02, 1), (5.67, 7.09, -.57, .22, 0)): (curtain if c else glass).append(slab(a0, a1, -.055, -.005, lo, hi)); white += [slab(a0 - .03, a1 + .03, -.065, -.015, y - .03, y + .03) for y in (lo, hi)]
    glass += [slab(a0, a1, D_ + .005, D_ + .055, lo, hi) for a0, a1, lo, hi in ((1.97, 3.77, 2.48, 3.23), (5.73, 7.54, 2.52, 3.40))]
    white += [slab(a - .02, a + .02, -.65, -.05, y - .03, y + .03) for a, y in ((1.89, 3.28), (5.57, 3.27), (7.36, 3.27), (5.57, .36))] + [slab(3.35, 3.77, -.48, -.22, 3.18, 3.48), slab(9.32, 9.62, .1, .5, 3.32, 3.70)]
    # annex: dark blue roof with a white edge
    af, h1 = -3.45, .36; navy.append(slab(-3.75, 1.75, af, -.3, g0, h1)); white += [slab(-4.24, 2.05, -4.08, -3.99, h1, .71), slab(-4.24, -4.15, -4.08, -1.0, h1, .71), slab(1.96, 2.05, -4.08, -1.0, h1, .71)] + [slab(a - .045, a + .045, -3.95, -3.86, g0, h1) for a in (-4.05, -3.80, 1.80)]; navy.append(slab(-4.16, 1.97, -4.0, -1.0, h1 + .02, .68))
    for a0, a1, c in ((-3.61, -2.94, 1), (-2.9, -2.22, 0), (-.05, .69, 1), (.72, 1.45, 1), (1.48, 1.74, 0)): (curtain if c else glass).append(slab(a0, a1, af - .045, af + .005, -.88, -.02))
    frame = [slab(a - .035, a + .035, n - .035, n + .035, .75, 3.68) for a in (-.81, -.08) for n in (.3, 1.6)] + [slab(-.85, -.04, n - .03, n + .03, y - .03, y + .03) for n in (.3, 1.6) for y in (1.21, 2.20, 3.62)] + [slab(-.85, -.04, .3, 1.6, .80, .86)]
    # lean-to along the back and round the south end (photo 10)
    grey.append(slab(1.45, 10.45, D_ + .1, 5.8, .82, .86)); white += [slab(1.40, 10.5, 5.78, 5.86, .55, .86), slab(1.40, 1.48, D_, 5.86, .55, .86), slab(10.42, 10.5, 1.76, 5.86, .55, .86)] + [slab(a - .05, a + .05, 5.62, 5.72, g0, .6) for a in (1.83, 7.81, 9.41)]; grey.append(slab(L + .02, 10.45, 1.76, D_ + .1, .82, .86))
    for name, l, mat in (('1WALL_OFFICE_BODY', navy, 'PANEL_NAVY'), ('OFFICE_TRIM', white, 'TRIM_WHITE'), ('OFFICE_GLASS', glass, 'FINAL_WINDOW'), ('OFFICE_CURTAINS', curtain, 'CURTAIN'), ('OFFICE_FRAME', frame, 'STEEL'), ('OFFICE_ROOF_TOP', grey, 'ROOF_GREY')): b.put(name, l, mat)
    c = (267.0, -94.7); h = b.h(c); b.put('1WALL_OFFICE_BOX', [box([c[0], (h + .25 + .5) / 2, c[1]], [4.8, .25 - h, 1.9], 20)], 'BOX_GREY'); b.car((266.0, -96.8), 200, 'CAR_WHITE', 'van'); b.car((298.0, -64.9), yaw_of((-27.5, 37)), 'CAR_BLACK', 'van')
    p = (279.4, -91.35); h = b.h(p); a = np.arange(10) * math.tau / 10; P, T_ = [], []
    for y, r in ((h - .3, .17), (10.4, .10)): P.append(np.column_stack((p[0] + r * np.cos(a), np.full(10, y), p[1] + r * np.sin(a))))
    i = np.arange(10); j = (i + 1) % 10; T_ = np.vstack((np.column_stack((i, i + 10, j)), np.column_stack((j, i + 10, j + 10)))); b.put('1WALL_POLE', [(np.vstack(P), T_)], 'CONCRETE_POLE'); arms = [box([p[0], y, p[1]], [l, .05, .05], w) for y, l, w in ((9.3, 1.9, 82), (8.7, 1.5, 78), (10.1, 1.1, 20), (10.9, .05, 0))] + [box([p[0], 10.7, p[1]], [.05, 1.3, .05])] + [box([p[0] + math.cos(math.radians(82)) * e, 9.45, p[1] + math.sin(math.radians(82)) * e], [.10, .34, .10]) for e in (-.85, -.4, .4, .85)]; b.put('POLE_ARMS', arms, 'STEEL')


def ribbed_wall(b):
    """High tan boundary wall behind the paddock."""
    p0, p1 = np.array([312.0, -83.0]), np.array([284.2, -45.6]); L = np.linalg.norm(p1 - p0); d = (p1 - p0) / L; n = np.array([-d[1], d[0]]); n = n if n[0] < 0 else -n; S = np.linspace(0, L, 18); top = 3.95 - 1.33 * S / 46.1; P = p0 + d * S[:, None]; yaw = yaw_of(d); body, cope, foot, uvs = [], [], [], []
    for i in range(len(S) - 1): c = [[*P[k][:1], y, P[k][1]] for k, y in ((i, b.h(P[i]) - .3), (i + 1, b.h(P[i + 1]) - .3), (i + 1, top[i + 1]), (i, top[i]))]; body.append(sheet(c, [n[0], 0, n[1]], [[S[i] / 4, -c[0][1] / 4], [S[i + 1] / 4, -c[1][1] / 4], [S[i + 1] / 4, -c[2][1] / 4], [S[i] / 4, -c[3][1] / 4]])); m = (P[i] + P[i + 1]) / 2; e = np.array([P[i + 1][0] - P[i][0], top[i + 1] - top[i], P[i + 1][1] - P[i][1]]); cope.append(b.box([m[0], (top[i] + top[i + 1]) / 2 + .03, m[1]], [np.linalg.norm(e) + .02, .10, .16], yaw))
    b.put('RIBBED_WALL', body, 'WALL_RIBBED'); b.put('RIBBED_WALL_COPING', cope, 'TRIM_WHITE'); b.put('1WALL_RIBBED_WALL', [b.box([*((p0 + p1) / 2 - n * .12)[:1], -.2, ((p0 + p1) / 2 - n * .12)[1]], [L, 5.2, .2], yaw)], 'WALL_TAN'); b.put('RIBBED_WALL_CLIPS', [b.box([*(p0 + d * a + n * .04)[:1], 3.95 - 1.33 * a / 46.1 - .10, (p0 + d * a + n * .04)[1]], [.10, .20, .05], yaw) for a in np.arange(1.2, L, 2.35)], 'SHED_DARK'); lamps = []
    for a in (20.0, 38.4): q = p0 + d * a; y = 3.95 - 1.33 * a / 46.1; lamps += [b.box([*(q + n * .35)[:1], y + .18, (q + n * .35)[1]], [.22, .20, .50], yaw), b.box([*(q + n * .1)[:1], y + .08, (q + n * .1)[1]], [.05, .05, .5], yaw)]
    b.put('RIBBED_WALL_LAMPS', lamps, 'TRIM_WHITE')


def pit_sheds(b):
    """Long shed with a corrugated roof on posts and the workshop behind it, boards along its eaves. Plan from the photo from straight above, front and heights from
    the frames st 988-1008, each turned until the timing tower fitted (2026-12-26)."""
    box = b.box; g = lambda x, z: b.h((x, z)); x0, x1, z0, zr, z1 = 199.9, 214.7, 10.9, 14.5, 18.3; y0 = min(g(x0, z0), g(x1, z0), g(x0, z1)) - .2
    b.put('1WALL_WORKSHOP', [hexa([[x0, y0, a], [x1, y0, a], [x1, y0, c], [x0, y0, c], [x0, ya, a], [x1, ya, a], [x1, yc, c], [x0, yc, c]]) for a, c, ya, yc in ((z0, zr, 3.34, 3.58), (zr, z1, 3.58, 3.28))] + [hexa([[215.05, y0, 10.95], [217.7, y0, 10.95], [217.7, y0, 14.6], [215.05, y0, 14.6], [215.05, 2.5, 10.95], [217.7, 2.5, 10.95], [217.7, 2.5, 14.6], [215.05, 2.5, 14.6]])], 'WORKSHOP_GREY')
    f, k = corrugated((199.2, 10.8), (215.1, 10.8), (0, 4.15), 3.36, 3.36, -.28, .26, .03, (0, 0)), corrugated((199.2, 14.95), (215.1, 14.95), (0, 4.25), 3.64, 3.64, .34, .26, .03, (0, 0)); s = corrugated((215.0, 11.1), (217.9, 11.1), (0, 4.2), 2.62, 2.62, .10, .26, .03, (0, 0))
    b.put('WORKSHOP_ROOF', [f[0], k[0], s[0]], 'ROOF_WHITE'); b.put('WORKSHOP_ROOF_UNDER', [f[1], k[1], s[1]], 'ROOF_DARK'); b.put('WORKSHOP_EAVE', [box([207.15, 3.18, 10.38], [15.9, .30, .05]), box([207.15, 3.05, 10.64], [15.9, .04, .50])], 'ROOF_DARK')
    q = [];
    for a, c, cell in ((199.95, 201.68, 2), (203.66, 205.40, 3), (205.49, 207.23, 1), (207.32, 209.06, 0), (209.15, 210.89, 0), (210.98, 212.72, 3), (212.81, 214.55, 0)): q.append(sheet([[c, 2.0, z0 - .03], [a, 2.0, z0 - .03], [a, 2.97, z0 - .03], [c, 2.97, z0 - .03]], [0, 0, -1], [[cell / 4 + .004, .98], [(cell + 1) / 4 - .004, .98], [(cell + 1) / 4 - .004, .02], [cell / 4 + .004, .02]]))
    b.put('WORKSHOP_BOARDS', q, 'WORKSHOP_BOARDS'); b.put('WORKSHOP_PANELS', [box([(a + c) / 2, (lo + hi) / 2, z0 - .02], [c - a, hi - lo, .03]) for a, c, lo, hi in ((199.98, 201.00, .98, 1.93), (201.82, 202.68, 1.05, 1.90), (205.6, 206.6, .9, 1.85), (209.3, 210.4, .9, 1.85))], 'WORKSHOP_PALE')
    b.put('WORKSHOP_WINDOWS', [box([(a + c) / 2, (lo + hi) / 2, z0 - .02], [c - a, hi - lo, .03]) for a, c, lo, hi in ((201.06, 201.66, 1.05, 1.82), (202.74, 203.54, 1.12, 1.85), (204.0, 205.2, 1.0, 1.85), (207.6, 208.9, 1.0, 1.85))], 'FINAL_WINDOW'); b.put('WORKSHOP_JOINTS', [box([v, 1.4, z0 - .02], [.07, 3.2, .05]) for v in (199.93, 201.75, 203.60, 205.45, 207.28)] + [box([201.75, v, z0 - .02], [3.7, .05, .05]) for v in (1.95, .92)], 'SHADE_POST')
    a, c = corrugated((205.3, 5.0), (226.3, 5.15), (0, 4.75), 1.80, 1.80, -.10, .26, .03, (0, 0)), corrugated((226.3, 5.17), (234.5, 5.17), (0, 5.7), 1.82, 1.82, -.14, .26, .03, (0, 0)); b.put('PIT_SHED_ROOF', [a[0]], 'ROOF_WHITE'); b.put('PIT_SHED_ROOF_EAST', [c[0]], 'ROOF_GREY'); b.put('PIT_SHED_ROOF_UNDER', [a[1], c[1]], 'ROOF_DARK')
    b.put('PIT_SHED_BEAMS', [box([219.9, 1.68, 5.12], [28.9, .14, .08]), box([224.8, 1.78, 9.1], [19.2, .14, .08])] + [box([v, 1.72, 7.1], [.08, .12, 4.2]) for v in np.arange(205.9, 234.5, 2.5)], 'SHADE_POST'); b.put('1WALL_PIT_SHED_POSTS', [box([v, (g(v, 5.15) - .1 + 1.65) / 2, 5.15], [.11, 1.75 - g(v, 5.15), .11]) for v in (205.9, 210.9, 215.9, 220.9, 225.9, 230.2, 234.1)], 'STEEL')
    b.put('1WALL_PIT_SHED_BACK', [box([224.8, .2, 9.45], [19.2, 3.2, .08])], 'SHED_DARK'); zero, ex, ez = np.zeros(2), np.array([1.0, 0]), np.array([0, 1.0]); dark_back(b, zero, ex, ez, ((215.2, 234.4, 9.36, 1.84),), 'PIT_SHED', .06); shade_floor(b, zero, ex, ez, ((205.4, 234.4, 4.9, 9.3),), 'PIT_SHED')
    b.put('PIT_SHED_BOARD', [sheet([[213.6, 2.17, 4.78], [210.75, 2.17, 4.78], [210.75, 2.87, 4.78], [213.6, 2.87, 4.78]], [0, 0, -1], [[0, 1], [1, 1], [1, 0], [0, 0]])], 'BOARD_TOA'); b.put('PIT_SHED_BOARD_BACK', [box([212.17, 2.52, 4.82], [2.85, .70, .05])] + [box([v, 2.1, 4.95], [.05, .7, .05]) for v in (211.2, 213.1)], 'WORKSHOP_PALE')


def red_bank(b):
    """Bank between workshop and timing tower, overgrown with red leaves (frames st 988-1008: upper edge 2.2-2.5 m)."""
    rng = np.random.default_rng(77); X = np.arange(186.0, 200.75, .30); V = np.linspace(0, 1, 19); n = gaussian_filter(rng.normal(size=(len(X), len(V))), 1.1); n /= n.std(); P = np.zeros((len(X), len(V), 3)); UV = np.zeros((len(X), len(V), 2))
    for i, x in enumerate(X):
        z0 = 14.6 + .15 * n[i, 0]; g0, g1 = b.h((x, z0)), max(b.h((x, 19.4)) + .05, np.interp(x, [191, 198], [2.42, 2.02])) + .07 * n[i, -1]
        for j, v in enumerate(V): z = z0 + 5.7 * v; w = min(1.0, max(0.0, v - .10) / .72); y = g0 - .06 + (g1 - g0) * (w * w * (3 - 2 * w)); y = max(y, b.h((x, z)) + .06) + (.10 * n[i, j] if 0 < j < len(V) - 1 else 0); P[i, j] = x + .05 * n[i, j], y - (.35 if j == len(V) - 1 else 0), z; UV[i, j] = x / 2.6, (z - z0 + y) / 2.6
    fence = [(186.0, 22.3), (190.0, 22.2), (195.0, 22.1), (199.3, 22.0), (205.7, 21.6), (210.1, 21.5), (214.6, 21.5), (218.3, 21.0)]; net, tube = [], []          # fence on the terrace, posts in the photo from above, upper edge from st 1000-1008
    for (u, v), (c, d) in zip(fence[:-1], fence[1:]):
        for m in range(2): e0, e1 = m / 2, (m + 1) / 2; q0, q1 = (u + (c - u) * e0, v + (d - v) * e0), (u + (c - u) * e1, v + (d - v) * e1); f0, f1 = [[q0[0], b.h(q0) - .05, q0[1]], [q1[0], b.h(q1) - .05, q1[1]], [q1[0], 3.70, q1[1]], [q0[0], 3.70, q0[1]]], [[0, 1], [.5, 1], [.5, .5], [0, .5]]; net += [sheet(f0, [0, 0, -1], f1), sheet(f0, [0, 0, 1], f1)]; tube += [bar([q0[0], 3.72, q0[1]], [q1[0], 3.72, q1[1]], .05), b.box([q0[0], (b.h(q0) + 3.72) / 2, q0[1] - .03], [.06, 3.72 - b.h(q0), .06])]
    b.put('TERRACE_FENCE', net, 'TOWER_DADO'); b.put('TERRACE_FENCE_TUBES', tube, 'STEEL')
    for lo, hi, c0, c1 in ((184.0, 202.0, 20.6, 27.4),):
        A, C = np.arange(lo, hi + .1, 2.0), np.arange(c0, c1 + .1, 1.7); b.put('TERRACE_LANE', [sheet([[x, b.h((x, z)) + .05, z] for x, z in ((u, v), (u + 2.0, v), (u + 2.0, v + 1.7), (u, v + 1.7))], [0, 1, 0], [[u / 4, v / 4], [u / 4 + .5, v / 4], [u / 4 + .5, v / 4 + .425], [u / 4, v / 4 + .425]]) for u in A[:-1] for v in C[:-1]], 'GRAVEL')
    I = np.arange(P.shape[0] * P.shape[1]).reshape(P.shape[:2]); a, c, d, e = I[:-1, :-1].ravel(), I[1:, :-1].ravel(), I[1:, 1:].ravel(), I[:-1, 1:].ravel(); T = np.vstack((np.column_stack((a, d, c)), np.column_stack((a, e, d)))); q = P.reshape(-1, 3); up = np.cross(q[T[:, 1]] - q[T[:, 0]], q[T[:, 2]] - q[T[:, 0]])[:, 1].sum(); b.add_mesh('RED_BANK', q, T if up > 0 else T[:, [0, 2, 1]], 'RED_LEAVES', UV.reshape(-1, 2))


def tower(b):
    """Timing tower with flat overhanging roof, ground-floor office in front of it, ladder on the east side (rays of st 985/990, plan from the aerial photo)."""
    box = b.box; x0, x1, z0, z1 = 191.2, 195.0, 6.6, 10.0; X, Z = (x0 + x1) / 2, (z0 + z1) / 2; g0 = b.h((X, Z)) - .2; top = 5.92; light, panel, dark, glass, bright, trim, steel = [], [], [], [], [], [], []
    panel.append(box([X, (g0 + 3.2) / 2, Z], [x1 - x0, 3.2 - g0, z1 - z0])); light.append(box([X, (3.2 + top) / 2, Z], [x1 - x0 + .02, top - 3.2, z1 - z0 + .02])); dark.append(box([X, top + .12, Z], [x1 - x0 + .95, .22, z1 - z0 + .95]))
    for x in (x0, X - .02, x1): dark.append(box([x, (3.2 + top) / 2, z0 - .02], [.09, top - 3.2, .06]))
    dark += [box([X, y, z0 - .025], [x1 - x0, .06, .05]) for y in (3.2, 4.14, 4.98)] + [box([x1 + .02, y, Z], [.05, .06, z1 - z0]) for y in (3.2, 4.14, 4.98)] + [box([x1 + .02, (3.2 + top) / 2, z], [.05, top - 3.2, .08]) for z in (z0 + .04, Z, z1 - .04)]
    glass += [box([(X + x1) / 2, 4.56, z0 - .02], [(x1 - x0) / 2 - .2, .78, .05]), box([x1 + .02, 4.56, z1 - .85], [.05, .78, 1.25])]; bright += [box([(X + x0) / 2, 4.56, z0 - .02], [(x1 - x0) / 2 - .2, .78, .05])]; dark.append(box([(X + x0) / 2, 4.56, z0 - .05], [.07, .80, .04]))
    steel += [box([x + e * .12, top + .36, z], [.26, .20, .20], 35 * e) for x, z in ((x0 - .4, z0 - .4), (x1 + .4, z0 - .4)) for e in (-1, 1)]
    ax0, ax1, az0 = 189.9, 195.6, 4.35; A = (ax0 + ax1) / 2; h1 = 2.62; g1 = b.h((A, az0)) - .2; b.put('1WALL_TOWER_DADO', [box([A, (g1 + 1.33) / 2, (az0 + z0) / 2], [ax1 - ax0, 1.33 - g1, z0 - az0])], 'TOWER_DADO'); b.put('TOWER_ANNEX_FASCIA', [box([A, 2.58, (az0 + z0) / 2], [ax1 - ax0, .20, z0 - az0])], 'TOWER_DADO'); b.put('TOWER_ANNEX_GLASS', [box([A, 1.905, (az0 + z0) / 2 + .02], [ax1 - ax0 - .12, 1.16, z0 - az0 - .08]), box([x1 + .02, 1.62, 7.75], [.05, 1.40, 1.50])], 'GLASS_DUSTY')
    trim += [box([ax0 + .04 + k * (ax1 - ax0 - .08) / 6, 1.905, az0 + .01], [.045, 1.15, .05]) for k in range(7)] + [box([x, 1.905, az0 + .06 + k * (z0 - az0 - .1) / 3], [.05, 1.15, .045]) for x in (ax0 + .01, ax1 - .01) for k in range(4)] + [box([A, 1.33, az0 - .01], [ax1 - ax0 + .05, .05, .06])]; panel += [box([ax1 - .02, .22, (az0 + z0) / 2], [.08, 1.95, z0 - az0])]
    roof_ = corrugated((ax1 + .35, az0 + .28), (ax0 - .4, az0 + .28), np.array([0, z0 - az0 + .17]), 2.74, 2.74, -.12, wave=.11, amp=.025, over=(0, 0)); b.put('TOWER_ANNEX_ROOF', roof_[1::2], 'ROOF_DARK'); b.put('TOWER_ANNEX_ROOF_TOP', roof_[0::2], 'ROOF_GREY'); q = np.array([[ax1 + .03, .10, z0 - .30], [ax1 + .03, .10, z0 - 2.00], [ax1 + .03, 1.20, z0 - 2.00], [ax1 + .03, 1.20, z0 - .30]]); b.put('TOWER_NOTICE', [sheet(q, [1, 0, 0], [[0, 1], [1, 1], [1, 0], [0, 0]])], 'NOTICE')
    lo, hi = np.array([197.10, g0 + .22, 8.8]), np.array([195.88, 2.13, 8.8])          # white stair, foot and head from the frames st 1004-1008
    stair = [bar(lo + [0, 0, e], hi + [0, 0, e], .07) for e in (-.29, .29)] + [box(lo + (hi - lo) * f, [.20, .035, .56]) for f in np.linspace(.08, .94, 9)] + [box([195.45, 2.12, 8.8], [.86, .05, 1.0]), box([196.45, 1.2, 8.30], [.05, 2.3, .05]), box([196.45, 2.05, 8.22], [.30, .32, .16])] + [box([195.86, 2.6, 8.8 + e], [.04, .95, .04]) for e in (-.48, .48)]; b.put('TOWER_STAIR', stair, 'TUBE_WHITE')
    for name, l, mat in (('1WALL_TOWER', panel, 'TOWER_PANEL'), ('TOWER_UPPER', light, 'TOWER_LIGHT'), ('TOWER_DARK', dark, 'SHED_DARK'), ('TOWER_GLASS', glass, 'FINAL_WINDOW'), ('TOWER_BRIGHT', bright, 'SKY_GLASS'), ('TOWER_FRAMES', trim, 'TUBE_WHITE'), ('TOWER_STEEL', steel, 'STEEL')): b.put(name, l, mat)
    b.rail('TOWER_RAIL', [(203.0, 4.6), (199.6, 3.75), (196.9, 3.35)], 'RAIL_GALV')


def pylons(b):
    """Two steel towers of the power line south and west of the circuit, with its wires (bearings of st 935-1030)."""
    T = []; ends = []

    def beam3(p, q, r): p, q = np.asarray(p, float), np.asarray(q, float); d = q - p; L = np.linalg.norm(d); d /= L; s = np.cross(d, [0, 1, 0]) if abs(d[1]) < .95 else np.cross(d, [1, 0, 0]); s /= np.linalg.norm(s); v = np.cross(s, d); c = [p + (s * i + v * j) * r / 2 for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; T.append(hexa(c + [x + d * L for x in c])[:2])
    axis = math.atan2(-25 - 252, -296 - 189)
    for (x, z), base, top in (((189.0, 252.0), -15.0, 57.0), ((-296.0, -25.0), 100.0, 166.0)):
        H = top - base; w = lambda y: .5 * np.interp(y / H, [0, .62, 1], [.135 * H, .034 * H, .012 * H]); a = axis + math.pi / 4; corner = lambda y, k: [x + w(y) * 1.414 * math.cos(a + k * math.pi / 2), base + y, z + w(y) * 1.414 * math.sin(a + k * math.pi / 2)]; levels = H * np.array([0, .16, .30, .42, .52, .61, .69, .77, .85, .93, 1.0])
        for y0, y1 in zip(levels[:-1], levels[1:]):
            for k in range(4): beam3(corner(y0, k), corner(y1, k), .42 if y0 < H * .5 else .30); beam3(corner(y0, k), corner(y1, k + 1), .17); beam3(corner(y0, k + 1), corner(y1, k), .17); beam3(corner(y1, k), corner(y1, k + 1), .17)
        n = np.array([-math.sin(axis), math.cos(axis)]); tips = []
        for f, l in ((.66, .115), (.79, .095), (.92, .080)):
            for sg in (-1, 1): y = f * H; tip = [x + n[0] * sg * l * H, base + y + .2, z + n[1] * sg * l * H]; beam3([x + n[0] * sg * w(y), base + y, z + n[1] * sg * w(y)], tip, .22); beam3([x + n[0] * sg * w(y), base + y + .035 * H, z + n[1] * sg * w(y)], tip, .18); tips.append(np.array(tip) - [0, 2.2, 0]); beam3(tip, tips[-1], .16)
        tips.append(np.array([x, top, z])); ends.append(tips)
    b.put('PYLONS', T, 'PYLON_STEEL'); T.clear(); u = np.linspace(0, 1, 25)
    for p, q in zip(*ends):
        c = p + (q - p) * u[:, None]; c[:, 1] -= 4 * 20 * u * (1 - u); [beam3(c[i], c[i + 1], .10) for i in range(24)]
        d = (p - q); d[1] = 0; c = p + d * .9 * u[:, None]; c[:, 1] += -4 * 20 * u * (1 - u) + 20 * u; [beam3(c[i], c[i + 1], .10) for i in range(24)]
    p, t = b.merge(T); b.add_mesh('POWER_LINES', p, t, 'WIRE_GREY', cast_shadows=False)


def build(b):
    w = Wall(b); covers(b, w); fences(b, w); gate(b); pit_house(b); low_shed(b); pit_sheds(b); red_bank(b); office(b); ribbed_wall(b); pit_exit(b); tower(b); pylons(b); b.rail('NORTH_RAIL', [(241.5, -100.5), (247.3, -100.0), (253.4, -99.1), (255.7, -97.85)], 'RAIL_WHITE'); return w
