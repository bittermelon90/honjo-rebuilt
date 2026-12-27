"""Weathered tileable textures for paint, metal, tyres, cladding and wood. 2026-12-23

They replace the 16x16 flat colours used until 12-09. All of it is procedural; nothing is cut from photos or video.
TILE gives the metres covered by one repeat; build_track.add_mesh box-maps every object with it.
"""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

TILE = {'WHITE_PAINT': 2.0, 'YELLOW_PAINT': 2.0, 'PINK_PAINT': 2.0, 'LINE_WORN': 2.0, 'LINE_OLD': 2.0, 'LINE_FAINT': 2.0, 'CEMENT': 2.0, 'RING_SOIL': 2.6, 'STEEL': 2.0, 'WALL_CREAM': 3.0, 'ROOF': 3.0, 'WINDOW': 3.2, 'ORANGE': 2.0, 'BLUE': 2.0, 'STEEL_BLUE': 2.0,
        'BARK': 1.2, 'TIMBER_SLAT': 2.4, 'WALL_WHITE': 3.0, 'CLOTH_WHITE': 4.0, 'RUST_STEEL': 2.0, 'CONCRETE_GREY': 3.0, 'CONCRETE_TEAL': 3.0,
        'FINAL_BUILDING_BLUE': 3.0, 'FINAL_BUILDING_GREY': 3.0, 'FINAL_FRAME': 2.0, 'FINAL_ROOF': 3.0, 'FINAL_WINDOW': 3.2, 'FINAL_RETAINING': 3.0, 'FINAL_PAINT_WORN': 2.0}
N = 512


def make(folder, material):
    rng = np.random.default_rng(1223); y, x = np.mgrid[:N, :N] / N

    def n(sy, sx=None, seed=None):
        a = gaussian_filter(rng.normal(size=(N, N)), (sy, sx or sy), mode='wrap'); return a / a.std()

    def save(name, rgb, colour, spec, **k):
        file = name.lower() + '_tex.png'; Image.fromarray(np.clip(rgb, 0, 255).astype('uint8')).save(folder / file); material(name, colour, file, spec, **k)

    def painted(name, colour, spec, chip, under, dirt=.10, groove=None, fine=False, **k_):
        """Paint film: soft fading, dirt, and chips (0..1 share) that show what is underneath."""
        c = np.array(colour, float); a = c * (1 + .030 * n(40) + .022 * n(9) + .020 * n(.7))[..., None]
        a = a * (1 - dirt * np.clip(.5 + .5 * n(22, 14), 0, 1.4))[..., None] + np.array([96, 88, 74]) * (dirt * .35 * np.clip(n(12), 0, 2))[..., None]
        w = n(.9) * .95 + n(2.6) * .55 + n(9) * .22 + n(40) * .16 if fine == 'line' else n(1.0) * 1.0 + n(3) * .45 + n(26) * .30 if fine else n(5) * .55 + n(1.6) * .65 + n(24) * .45; t = np.quantile(w, 1 - chip); k = np.clip((w - t) / .22 + .5, 0, 1)[..., None] if chip else 0
        a = a * (1 - k) + np.array(under, float) * (1 + .10 * n(.8))[..., None] * k
        if groove is not None: a = a * groove[..., None]
        save(name, a, colour, spec, **k_)

    asphalt = (85, 84, 85); road_light = {'props': {'ksAmbient': .33, 'ksDiffuse': .20}}      # paint on the road is lit like the road, so chips match it
    painted('WHITE_PAINT', (210, 209, 204), .05, .07, asphalt, .06, fine=True, **road_light); painted('LINE_WORN', (212, 211, 206), .04, .14, asphalt, .08, fine='line', **road_light); painted('CEMENT', (176, 172, 162), .03, .16, asphalt, .16, fine=True, **road_light); painted('RING_SOIL', (109, 97, 87), .03, .20, asphalt, .10, fine=True, **road_light); painted('LINE_OLD', (204, 203, 199), .04, .34, asphalt, .08, fine='line', **road_light); painted('LINE_FAINT', (152, 152, 149), .03, .56, asphalt, .08, fine=True, **road_light)
    painted('YELLOW_PAINT', (212, 182, 98), .05, .12, asphalt, .06, fine='line', **road_light); painted('PINK_PAINT', (212, 150, 122), .05, .12, asphalt, .06, fine='line', **road_light)      # start line: whitish pink left half, pale yellow right half
    # Kerb paint, 2026-12-24: greyish white and dark grey-blue as in the 2026 frames (stripes averaged (159,163,165) / (51-61,56-65,66-83) in the video), asphalt showing through.
    painted('KERB_WHITE', (172, 172, 167), .05, .26, asphalt, .10, fine=True, **road_light)
    painted('KERB_WORN_WHITE', (160, 160, 156), .04, .46, asphalt, .12, fine=True, **road_light)
    galv = 1 + .05 * n(50, 3) + .03 * n(3, 1); painted('STEEL', (150, 155, 153), .24, .012, (128, 92, 62), .10, galv)
    painted('RUST_STEEL', (124, 112, 98), .08, .34, (112, 72, 46), .16, galv)
    side = 1 - .16 * (np.abs((y * 15) % 1 - .02) < .045) + .035 * ((y * 15) % 1); painted('WALL_CREAM', (186, 183, 164), .05, .006, (120, 104, 84), .13, side * (1 + .03 * n(70, 4)))
    painted('WALL_WHITE', (205, 208, 206), .06, .004, (120, 104, 84), .12, (1 - .12 * (np.abs((x * 10) % 1 - .02) < .05)) * (1 + .03 * n(80, 4)))
    wave = 1 + .13 * np.sin(2 * np.pi * x * 30); painted('ROOF', (104, 118, 120), .14, .03, (122, 84, 60), .16, wave * (1 + .04 * n(90, 5)))
    painted('ORANGE', (212, 90, 32), .05, .02, (150, 140, 125), .10); painted('BLUE', (56, 92, 136), .06, .02, (140, 142, 140), .10); painted('STEEL_BLUE', (52, 88, 142), .12, .025, (128, 92, 62), .10, galv)
    sky = np.clip(.5 + .55 * n(60) + 1.1 * np.exp(-(((x + y * .6) % 1 - .45) / .07) ** 2) + .6 * np.exp(-(((x + y * .6) % 1 - .62) / .03) ** 2), 0, 2)[..., None]; save('WINDOW', np.array([40, 50, 55]) + sky * np.array([34, 40, 43]), (57, 76, 78), .34)
    save('BARK', np.array([92, 82, 68]) * (1 + .22 * n(14, 1.6) + .12 * n(3, 1))[..., None], (84, 74, 55), .02)
    grain = 1 + .10 * n(.8, 26) + .06 * n(3, 60); slat = np.repeat(rng.normal(0, .10, 8), N // 8)[:, None]; save('TIMBER_SLAT', np.array([139, 116, 88]) * (grain + slat)[..., None] * (1 - .30 * ((y * 8) % 1 < .05))[..., None], (130, 108, 82), .03)
    save('CLOTH_WHITE', np.array([214, 216, 213]) * (1 + .05 * n(30, 8) + .03 * n(8, 30) - .05 * (np.abs((x * 2) % 1 - .5) < .012))[..., None], (212, 214, 211), .03)
    for name, base, spec in (('TYRE_DARK', np.array([40, 41, 40.]), .03), ('TYRE_WHITE', np.array([176, 174, 160.]), .03)):
        # v 0-.5 tread, .5-.8 side wall, .8-1 inside; u repeats three times around a tyre
        lum = np.ones((N, N)); t = y < .5; rib = (np.abs((y * 2 * 5) % 1 - .5) > .43) & t; block = (np.abs(((x * 9 + .5 * ((y * 10).astype(int) % 2)) % 1) - .5) > .43) & t; lum -= .42 * (rib | block); s = (y >= .5) & (y < .8); lum += s * (.10 * np.sin((y - .5) * 2 * np.pi * 26) * (np.abs(y - .64) > .05) + .16 * (np.abs(y - .64) < .035) * (n(5, 7) > .5)); lum -= .55 * (y >= .8)
        dust = np.clip(.18 + .16 * n(10) + .22 * s, 0, .55)[..., None]; a = base * (lum * (1 + .06 * n(1) + .05 * n(16)))[..., None]; a = a * (1 - dust) + np.array([118, 108, 92]) * dust * np.where(y >= .8, .3, .75)[..., None]
        if name == 'TYRE_WHITE': k = np.clip((n(4) * .6 + n(14) * .6 - 1.0) * 2.2, 0, .85)[..., None]; a = a * (1 - k) + np.array([60, 60, 58]) * k
        save(name, a, tuple(int(v) for v in base), spec)


def box_uv(p, normals, tile):
    """Per-vertex box mapping: floors use x/z, walls run along the wall with v pointing down."""
    flat = np.abs(normals[:, 1]) > .72; h = np.column_stack((-normals[:, 2], normals[:, 0])); h /= np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-6)
    # quantise the wall direction so that faces of one wall share the same axis
    a = np.round(np.arctan2(h[:, 1], h[:, 0]) / (np.pi / 36)) * (np.pi / 36); wall = np.column_stack((p[:, 0] * np.cos(a) + p[:, 2] * np.sin(a), -p[:, 1]))
    return np.where(flat[:, None], p[:, [0, 2]], wall) / tile
