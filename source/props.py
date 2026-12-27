"""Objects beside the track as they stood on 2026. 2026-12-24

Plan positions come from bearings in several onboard frames, about 1 m; sizes and heights are read
from the same frames. World metres: x east, z south. Names that start with 1WALL collide, all others are only visible.
Nothing here is cut out of a photograph: every texture is drawn below.
"""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
from shapely.geometry import LineString, Point
import pit_area

UP = np.array([0., 1, 0])
FONTS = 'C:/Windows/Fonts/'

# ---- where things stand ------------------------------------------------------------------------------------------------------
ISLAND4_NOSE_TYRES = [(179.0, -16.3), (179.94, -17.35), (180.72, -18.24), (181.4, -19.18), (181.95, -20.26), (182.66, -21.24), (183.66, -21.95), (184.87, -22.12), (186.07, -22.22), (187.3, -22.6)]      # the four lines of this island: solved from strips of the onboard video of 2026 (rowsolve.py), they agree with the vertical photo within .3-.5 m
ISLAND4_NORTH_FACE = [(188.93, -21.99), (190.05, -22.43), (191.21, -22.72), (192.4, -22.9), (193.41, -23.54), (194.12, -24.5), (195.14, -25.14), (196.01, -25.97), (196.86, -26.81), (197.78, -27.59), (198.63, -28.44), (199.63, -29.1), (200.65, -29.72), (201.47, -30.6), (202.18, -31.57), (202.88, -32.55), (203.65, -33.46), (204.49, -34.32), (205.32, -35.19), (205.95, -36.21), (206.22, -37.39), (206.64, -38.52), (207.39, -39.48), (208.03, -40.5), (208.63, -41.54), (209.11, -42.37)]      # front faces, from the west end
_OLD_TARPS = [(186.4, 2.0), (192.6, 1.5), (197.8, 1.9), (201.3, 1.7), (204.7, 1.9), (208.5, 2.4)]                       # x along the row, width
NORTH_ROW = [(.1, 2.75, 'full', .75), (2.8, 4.25, 'rust', .36), (4.95, 6.75, 'dark', .60), (6.8, 7.95, 'full', .57), (8.0, 9.0, 'rust', .36), (9.05, 10.7, 'rust', .37), (10.75, 11.95, 'full', .70), (12.0, 13.0, 'rust', .48), (13.05, 15.25, 'rust', .47), (15.3, 16.35, 'dark', .64), (16.4, 17.5, 'low', .72), (17.55, 19.3, 'rust', .72), (19.35, 21.55, 'full', .69), (21.6, 22.95, 'dark', .70), (23.0, 25.25, 'half', .72), (25.3, 26.15, 'dark', .56), (26.2, 28.25, 'rust', .70)]      # from, to, cover, height
NORTH_TOP = [(3.05, 2), (3.6, 2), (4.1, 1), (6.4, 1), (8.3, 2), (8.9, 2), (9.7, 1), (10.3, 1), (13.0, 1), (13.6, 1), (14.2, 1), (14.8, 1), (18.6, 1), (21.8, 1), (23.5, 1), (24.1, 1), (24.9, 1), (25.6, 2), (26.1, 1), (27.6, 1)]      # black tyres lying on it: place, layers
NORTH_BACK = [(12.4, 16.4, 5), (18.2, 20.2, 4), (21.2, 22.2, 4), (23.0, 26.6, 4), (27.2, 28.6, 4)]                 # tyre heaps behind it that look over the row: from, to, layers
ISLAND4_HEAP = [(190.3, -18.6, 3.2, 1.3, .55, -28, 'RUST'), (191.1, -20.5, 1.4, .9, .5, 5, 'RUST'), (193.8, -20.8, 1.7, .8, .5, -28, 'RUST'), (195.7, -23.4, 1.6, 1.2, .62, 42, 'RUST_DARK'), (196.6, -24.2, 1.5, 1.3, .6, 42, 'RUST'), (196.1, -21.8, 1.9, .8, .55, 42, 'GREEN'), (199.2, -26.9, 1.8, 1.1, .6, 24, 'RUST'), (202.7, -29.1, 1.4, 1.1, .58, 60, 'RUST'), (203.7, -30.4, 1.4, 1.1, .56, 38, 'GREEN'), (206.6, -35.5, 1.5, 1.1, .6, 48, 'RUST'), (207.7, -35.4, 1.7, .9, .62, 48, 'ORANGE'), (208.6, -37.4, 1.8, .9, .58, 40, 'RUST'), (210.4, -41.2, 1.5, 1.4, .62, 74, 'RUST'), (212.3, -41.2, 1.7, 1.2, .62, 68, 'RUST_DARK')]      # blocks inside the island, from the vertical photo: x, z, length, width, height, direction
ISLAND4_RAIL = [(178.62, -15.25), (180.25, -17.05), (181.75, -18.9), (182.35, -20.05), (183.0, -20.95), (183.9, -21.5), (184.9, -21.68)]                 # behind the nose tyres
ISLAND4_SOUTH_RAIL = [(187.87, -16.0), (190.67, -17.53), (193.0, -18.92), (195.0, -20.0), (196.25, -21.33), (197.33, -22.37), (198.5, -23.42), (200.0, -24.83), (201.17, -26.04), (202.5, -27.54), (204.15, -29.08), (206.46, -31.48), (207.9, -33.2), (208.96, -34.65), (210.3, -36.2), (211.85, -38.4), (213.4, -40.5), (214.9, -42.8), (215.98, -44.65), (218.6, -50.2)]      # vertical photo
ISLAND4_SOUTH_FACE = [(187.4, -15.22), (188.61, -15.26), (189.82, -15.48), (190.96, -15.93), (191.94, -16.6), (192.81, -17.35), (193.78, -18.05), (194.82, -18.69), (195.78, -19.4), (196.56, -20.31), (197.12, -21.37), (197.76, -22.39), (198.56, -23.29), (199.4, -24.14), (200.28, -24.95), (201.17, -25.77), (201.99, -26.64), (202.83, -27.49), (203.69, -28.33), (204.54, -29.18), (205.4, -30.02), (206.17, -30.93), (206.8, -31.9), (207.41, -32.8), (208.19, -33.85), (209.04, -34.77), (210.55, -36.35), (212.05, -38.3), (213.6, -40.4), (215.1, -42.7), (216.2, -44.5), (218.8, -50.1)]      # front of the covers
SOUTH_ROW = [(.5, 1.9, 'BLUE_OLD', .64, ''), (1.95, 3.35, 'BLUE_OLD', .58, ''), (3.45, 5.0, 'HEAP', .34, ''), (5.05, 6.4, 'BLUE_OLD', .52, 'torn'), (6.45, 7.75, 'BLUE_OLD', .60, ''), (7.8, 9.1, 'SLATE', .52, 'torn'), (9.12, 10.45, 'SLATE', .54, 'torn'), (10.5, 11.0, 'TYRES', 3, ''), (11.05, 12.1, 'BROWN', .56, 'tyres'), (12.15, 13.4, 'BROWN', .56, ''), (13.45, 14.95, 'PALE', .70, 'fold'), (15.0, 15.5, 'SLATE', .64, ''), (15.5, 17.1, 'PALE', .76, 'swag'), (17.15, 18.55, 'NAVY', .70, ''), (18.6, 19.6, 'MAROON', .74, ''), (19.65, 21.3, 'SAGE', .78, 'some'), (21.35, 21.8, 'TYRES', 3, ''), (21.85, 23.2, 'PALE', .70, 'fold'), (23.25, 25.2, 'SAGE', .74, 'fold'), (26.0, 27.7, 'NAVY', .54, ''), (27.75, 29.7, 'DUSTY', .76, 'some'), (29.72, 31.85, 'OCHRE', .72, ''), (31.9, 33.8, 'LAVENDER', .66, 'some'), (33.85, 35.8, 'MAROON', .62, 'torn'), (35.95, 36.55, 'TYRES', 3, ''), (36.6, 37.2, 'TYRES', 3, ''), (37.25, 37.85, 'TYRES', 3, ''), (37.9, 38.6, 'TEAL_PALE', .62, ''), (38.65, 40.7, 'SLATE', .62, ''), (40.75, 43.5, 'NAVY', .58, ''), (43.6, 46.9, 'NAVY', .50, '')]      # from, to, cover, height, kind: averaged strips of five laps
HP2_EXIT_RAIL = [(152.0, -66.6), (158.0, -66.8), (162.0, -67.0), (165.4, -67.35), (168.2, -67.95), (170.6, -69.1), (172.6, -70.9), (174.9, -73.5)]
MOUND_BOXES = [((211.9, -66.6), (1.6, 2.96), 2.9, .72), ((214.6, -57.6), (-.6, 5.4), 2.4, .70)]                                # white ribbed boxes on the crest: middle, direction, length, height
HP2_EXIT_TYRES = [(143.0, -64.2), (150.0, -64.5), (156.0, -64.6), (161.5, -64.5), (165.4, -64.9), (167.4, -65.5), (169.1, -66.3), (170.4, -67.2), (171.6, -68.0), (172.6, -68.8), (173.5, -69.5), (174.3, -70.3), (175.0, -71.3)]
# stacks of that wall from its east end (distance, tyres from the ground up: D black, W painted white, G grey with dust, B bluish; + a white plank on top), frames st 484-504
HP2_EXIT_STACKS = [(1.45, 'DDD', 0), (2.1, 'DDDD', 0), (2.72, 'DBB', 0), (3.35, 'DDD', 0), (3.98, 'DGD', 1), (4.62, 'DDDD', 0), (5.25, 'DDDD', 1), (5.92, 'GGG', 0), (6.55, 'WDD', 0), (7.18, 'WWD', 0), (7.82, 'DDD', 1), (8.45, 'DDD', 0), (9.08, 'DDD', 1), (9.75, 'DDG', 0), (10.4, 'DBW', 0), (11.05, 'DGD', 0), (11.7, 'GWG', 0), (12.4, 'DGG', 0), (13.1, 'DD', 0), (13.7, 'DGD', 0)]
SCREEN_WEST = [(135.75, -105.73), (119.8, -117.9), (97.5, -132.1)]                                                            # from its east end; both oblique aerial photos 2026, checked on the onboard frames st 732/748/792
SCREEN_EAST = [(142.0, -97.96), (170.5, -101.2)]
PLATFORM = dict(corner=(135.44, -102.05), yaw=31.5, size=(6.1, 3.7), deck=5.7)
DUNLOP = dict(left=(165.49, -65.07), right=(173.29, -70.62), bottom=1.58, top=2.87)      # both oblique aerial photos, 2026 (corners within 0.9 px)
BRM = dict(left=(185.39, -19.9), right=(185.22, -22.38), bottom=.76, top=3.18)                                                       # left and right as seen from the final corner (east); photos from above, 2026 (corners within 1 px)
LED = dict(left=(185.65, -16.07), right=(185.54, -18.43), bottom=.70, top=3.05)
CABIN = dict(x=(81.9, 93.4), z=(12.95, 15.7), height=2.45)      # both oblique aerial photos, 2026; from the video alone it had come out 5 m too long
CONES = [(183.0, -79.2), (187.5, -79.2), (224.6, -82.4), (229.4, -82.4)]      # the last two close the short way inside the final corner; they stand there in the video of May and in the photo from above
# west side and far end of the pit exit mouth (azimuths from st 1036-1068 cut with the painted lines): cushions, green covers behind them, rubble across the end
MOUTH_CUSHIONS = [(139.0, 10.42), (140.5, 11.52), (142.1, 12.62)]
MOUTH_GREEN = (((136.55, 9.15), (138.45, 10.62), .66, .8), ((138.65, 10.95), (140.25, 12.15), .56, .8))                          # ends, height, depth
MOUTH_RUBBLE = [(143.4, 13.35), (146.0, 13.0), (149.0, 13.1), (152.0, 12.95), (155.4, 12.75)]


# ---- textures ----------------------------------------------------------------------------------------------------------------
def textures(folder, material):
    pit_area.textures(folder, material); rng = np.random.default_rng(517); N = 512; y, x = np.mgrid[:N, :N] / N

    def n(sy, sx=None): a = gaussian_filter(rng.normal(size=(N, N)), (sy, sx or sy), mode='wrap'); return a / a.std()

    def save(name, a, colour, spec=.03, **k):
        file = 'props_' + name.lower() + '.png'; Image.fromarray(np.clip(a, 0, 255).astype('uint8')).save(folder / file); material(name, colour, file, spec, **k)
    for name, c, dirt in (('TARP_ORANGE', (188, 104, 46), .34), ('TARP_GREEN', (78, 130, 98), .16), ('TARP_BLUE', (44, 104, 176), .14), ('TARP_WHITE', (214, 212, 205), .12), ('TARP_PINK', (196, 128, 116), .20), ('TARP_TEAL', (62, 118, 104), .20), ('TARP_GREY', (128, 140, 132), .22), ('TARP_RUST', (204, 122, 52), .20), ('TARP_RUST_DARK', (164, 96, 46), .34), ('TARP_PALE', (250, 240, 203), .10), ('TARP_SAGE', (202, 194, 145), .12), ('TARP_SLATE', (113, 118, 100), .16), ('TARP_NAVY', (100, 100, 102), .14), ('TARP_DUSTY', (236, 156, 146), .12), ('TARP_OCHRE', (186, 122, 65), .18), ('TARP_LAVENDER', (182, 170, 163), .14), ('TARP_MAROON', (105, 69, 55), .20), ('TARP_BROWN', (178, 134, 106), .22), ('TARP_BLUE_OLD', (62, 116, 180), .14), ('TARP_TEAL_PALE', (166, 168, 140), .16), ('CLOTH_BAG', (186, 184, 176), .30)):
        folds = n(60, 5) * .055 + n(8, 34) * .035 + n(22, 9) * .045; ridge = np.maximum(0, n(34, 6) - 1.1) * .10 - np.maximum(0, n(26, 5) - 1.2) * .16; shade = 1 + folds + ridge - .10 * np.clip(y - .72, 0, 1) / .28
        a = np.array(c, float) * shade[..., None]; k = np.clip(n(30) * .5 + n(5) * .35 + (y - .55) * 1.1, 0, 1)[..., None] * dirt; save(name, a * (1 - k) + np.array([112, 96, 76]) * k + n(.8)[..., None] * 2.4, c, .05)
    # weathered horizontal slats, almost black-brown in the shade
    board = np.floor(y * 8).astype(int); tone = np.array([1.0, .82, 1.16, .92, 1.08, .78, 1.02, .90])[board]; grain = 1 + .16 * n(.8, 40) + .10 * n(2.5, 90) + .08 * n(18, 30); edge = 1 - .35 * ((y * 8) % 1 < .08)
    save('TIMBER_DARK', np.array([61, 53, 47]) * (tone * grain * edge)[..., None], (78, 66, 62), .02); save('POST_DARK', np.array([74, 60, 56]) * (1 + .10 * n(3, 30) + .06 * n(1))[..., None], (74, 60, 56), .03); save('RAIL_WEATHERED', np.array([129, 138, 150]) * (1 + .10 * n(3, 30) + .06 * n(1.5) + .05 * n(30))[..., None], (129, 138, 150), .04); save('FRAME_DARK', np.array([58, 60, 67]) * (1 + .10 * n(20) + .06 * n(2))[..., None], (58, 60, 67), .06); save('SOIL_CLOD', np.array([136, 100, 70]) * (1 + .16 * n(6) + .10 * n(1.5))[..., None], (136, 100, 70), .02); save('POST_RED', np.array([112, 62, 56]) * (1 + .10 * n(3, 30) + .06 * n(1))[..., None], (112, 62, 56), .03)
    save('PALE_WOOD', np.array([164, 156, 146]) * (1 + .07 * n(30, 1.2) + .06 * n(9))[..., None], (164, 156, 146), .03); save('PALLET', np.array([150, 126, 92]) * (1 + .12 * n(1, 24) + .08 * n(12))[..., None], (150, 126, 92), .02)
    rust = np.clip(n(9) * .6 + n(2) * .4 - 1.15, 0, 1)[..., None] * .8; save('RAIL_WHITE', np.array([206, 207, 204]) * (1 + .035 * n(20))[..., None] * (1 - rust) + np.array([126, 88, 62]) * rust, (206, 207, 204), .08)
    galv = np.array([142, 148, 150]) * (1 + .05 * n(40, 3) + .03 * n(3))[..., None]; save('RAIL_GALV', galv * (1 - rust) + np.array([120, 88, 66]) * rust, (142, 148, 150), .14)
    rib = 1 - .13 * (np.abs((x * 8) % 1 - .5) < .05) + .03 * np.sin(x * 2 * np.pi * 8); streak = np.clip(n(80, 3) - .9, 0, 1.2) * .10; save('PREFAB_WHITE', np.array([206, 212, 214]) * (rib * (1 + .02 * n(40)) - streak)[..., None], (206, 212, 214), .05)
    grid = 1 - .20 * ((np.abs((x * 4) % 1 - .5) > .488) | (np.abs((y * 4) % 1 - .5) > .488)); save('TYRE_GREY', np.array([112, 114, 112]) * (1 + .10 * n(3, 30) + .08 * n(14) - .16 * (np.abs((x * 14) % 1 - .5) < .10))[..., None], (112, 114, 112), .02); save('TYRE_BLUE', np.array([136, 143, 146]) * (1 + .10 * n(3, 30) + .09 * n(12))[..., None], (136, 143, 146), .03); save('PIPE_YELLOW', np.array([226, 172, 44]) * (1 + .06 * n(20))[..., None], (226, 172, 44), .05); save('CUBE_WHITE', np.array([178, 190, 200]) * (grid * (1 + .025 * n(50) + .02 * n(8)) - np.clip(n(70, 4) - 1, 0, 1) * .07)[..., None], (178, 190, 200), .04)
    corr = 1 + .06 * np.sin(x * 2 * np.pi * 26); patch = 1 + .13 * np.sign(np.round(np.sin(np.floor(x * 4) * 12.9 + np.floor(y * 3) * 78.2) * 1.4)) * .6; save('TOWER_PANEL', (np.array([188, 186, 177]) * (corr * patch * (1 + .06 * n(60, 6) - np.clip(n(50, 3) - .8, 0, 1.4) * .16))[..., None]), (188, 186, 177), .05)
    save('CONE_RED', np.array([224, 52, 44]) * (1 + .03 * n(20))[..., None], (224, 52, 44), .10)
    save('NET_BLUE', np.array([52, 118, 158]) * (1 + .10 * n(4) - .22 * ((x * 40) % 1 < .25) - .16 * ((y * 40) % 1 < .25))[..., None], (52, 118, 158), .02); save('SHED_DARK', np.array([62, 60, 56]) * (1 + .14 * n(30, 5) + .06 * n(2))[..., None], (62, 60, 56), .02)
    for name, c in (('CAR_WHITE', (216, 218, 218)), ('CAR_BLACK', (34, 35, 38)), ('CAR_SILVER', (150, 154, 158)), ('CAR_RED', (158, 28, 30)), ('CAR_BLUE', (34, 72, 140)), ('CAR_KHAKI', (92, 98, 84))): save(name, np.array(c, float) * (1 + .012 * n(60))[..., None], c, .45)
    save('CAR_GLASS', np.array([26, 32, 36]) + np.clip(.4 + .3 * n(90, 60), 0, 1)[..., None] * np.array([26, 30, 32]), (32, 40, 44), .55)
    navy = np.array([70, 78, 96]) * (1 + .05 * n(30) + .03 * n(4))[..., None]; navy[((np.abs((x * 10) % 1 - .5) > .47) | (np.abs((y * 2) % 1 - .5) > .485))] = (170, 174, 180); save('BOARD_BACK_NAVY', navy, (70, 78, 96), .04); back = np.array([176, 178, 188]) * (1 + .05 * n(30) + .03 * n(4))[..., None]; back[((np.abs((x * 4) % 1 - .5) > .47) | (np.abs((y * 2) % 1 - .5) > .485))] *= .72; save('BOARD_BACK', back, (176, 178, 188), .03)
    f = lambda file, s: ImageFont.truetype(FONTS + file, s)

    def aged(im, amount=.10):
        a = np.asarray(im).astype(float); h, w = a.shape[:2]; q = gaussian_filter(np.random.default_rng(5).normal(size=(h, w)), (h / 9, 3)); q /= q.std(); r = gaussian_filter(np.random.default_rng(6).normal(size=(h, w)), h / 7); r /= r.std(); return Image.fromarray(np.clip(a * (1 + .03 * r[..., None]) - amount * 60 * np.clip(q - .8, 0, 1)[..., None], 0, 255).astype('uint8'))
    W_, H_ = 2048, 272; gold = (196, 168, 56); im = Image.new('RGB', (W_, H_), gold); t = Image.new('L', (2400, 420)); ImageDraw.Draw(t).text((1200, 210), 'DUNLOP', font=f('ariblk.ttf', 330), fill=255, anchor='mm', stroke_width=5, stroke_fill=255); t = t.crop(t.getbbox()); x0, x1, hh = int(.262 * W_), int(.790 * W_), int(.47 * H_); t = t.resize((x1 - x0 - 26, hh), Image.Resampling.LANCZOS); t2 = Image.new('L', (x1 - x0, hh)); t2.paste(t, (13, 0)); t2 = t2.transform(t2.size, Image.Transform.AFFINE, (1, .20, -12, 0, 1, 0), Image.Resampling.BICUBIC); im.paste((38, 38, 36), (x0, int(.24 * H_)), t2)      # wide slanted letters
    d = ImageDraw.Draw(im); cx, cy, r = int(.195 * W_), int(.47 * H_), int(.29 * H_); d.polygon([(cx - r * .55, cy - r * 1.02), (cx + r * 1.42, cy), (cx - r * .55, cy + r * 1.02), (cx - r * .2, cy)], fill=(38, 38, 36)); d.ellipse((cx - r * .98, cy - r * .84, cx + r * .70, cy + r * .84), fill=(38, 38, 36)); d.ellipse((cx - r * .84, cy - r * .70, cx + r * .56, cy + r * .70), fill=(222, 216, 196)); d.text((cx - r * .14, cy), 'D', font=f('arialbd.ttf', int(r * 1.15)), fill=(60, 44, 40), anchor='mm')
    aged(im).save(folder / 'props_dunlop.png'); material('BOARD_DUNLOP', (196, 168, 56), 'props_dunlop.png', .05)
    im = Image.new('RGB', (640, 700), (22, 22, 24)); d = ImageDraw.Draw(im); d.rounded_rectangle((48, 206, 592, 474), 26, outline=(226, 226, 222), width=14); d.text((320, 316), 'B.R.M', font=f('ariblk.ttf', 150), fill=(230, 230, 226), anchor='mm'); d.text((320, 424), '~ Chronographes ~', font=f('ariali.ttf', 48), fill=(226, 226, 222), anchor='mm')
    aged(im, .05).save(folder / 'props_brm.png'); material('BOARD_BRM', (22, 22, 24), 'props_brm.png', .06)
    im = Image.new('RGB', (640, 600), (16, 16, 18)); d = ImageDraw.Draw(im); rows = (('17:12:34', 60, 320, 62), ('1', 200, 120, 120), ('2', 200, 330, 120), ('41.52', 200, 520, 74), ('44.80', 340, 520, 74), ('3', 480, 120, 120), ('45.07', 480, 520, 74))
    for q in range(0, 640, 80): d.line((q, 0, q, 600), fill=(30, 30, 33), width=2)
    for q in range(0, 600, 75): d.line((0, q, 640, q), fill=(30, 30, 33), width=2)
    for t, v, u, s in rows: d.text((u, v), t, font=f('consolab.ttf', s), fill=(255, 44, 36), anchor='mm')
    im.save(folder / 'props_led.png'); material('BOARD_LED', (40, 18, 18), 'props_led.png', .10, props={'ksAmbient': .62, 'ksDiffuse': .16})
    im = Image.new('RGB', (2048, 256)); d = ImageDraw.Draw(im); w = 256
    for i, (bg, fg, t) in enumerate((((148, 148, 144), (44, 44, 46), 'HONJO'), ((128, 126, 122), (92, 40, 38), 'RACING'), ((66, 78, 104), (168, 168, 164), 'BRAKE'), ((136, 124, 92), (40, 40, 40), 'TYRES'), ((150, 150, 146), (128, 48, 46), 'OIL'), ((44, 46, 48), (150, 150, 146), 'CIRCUIT'), ((70, 96, 84), (160, 160, 156), 'PIT'), ((146, 146, 142), (48, 68, 112), 'SERVICE'))):
        d.rectangle((i * w, 0, i * w + w - 1, 255), fill=bg); d.rectangle((i * w + 8, 8, i * w + w - 9, 247), outline=fg, width=4); d.text((i * w + w / 2, 128), t, font=f('ariblk.ttf', 46 if len(t) > 6 else 58), fill=fg, anchor='mm')
    aged(im, .12).save(folder / 'props_signs.png'); material('SIGNS', (180, 160, 140), 'props_signs.png', .06)
    im = Image.new('RGB', (512, 512), (208, 212, 210)); d = ImageDraw.Draw(im); r2 = np.random.default_rng(8)
    for k in range(9): d.text((256, 60 + k * 46), ('ピットアウト注意' if k == 0 else 'コースイン前に一時停止' if k == 1 else '■' * int(r2.integers(8, 17))), font=f('msgothic.ttc', 34 if k < 2 else 18), fill=(70, 78, 90), anchor='mm')
    aged(im, .08).save(folder / 'props_notice.png'); material('NOTICE', (208, 212, 210), 'props_notice.png', .05)


# ---- shapes ------------------------------------------------------------------------------------------------------------------
def rotation(yaw, lean=0.0, roll=0.0):
    a, b, c = np.radians([yaw, lean, roll]); Y = np.array([[math.cos(a), 0, -math.sin(a)], [0, 1, 0], [math.sin(a), 0, math.cos(a)]]); X = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]]); Z = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]]); return Y @ X @ Z


def yaw_of(d): return math.degrees(math.atan2(d[1], d[0]))


def smooth_normals(P, T):
    c = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); _, i = np.unique(np.round(P, 3), axis=0, return_inverse=True); i = i.ravel(); N = np.zeros((i.max() + 1, 3))
    for k in range(3): np.add.at(N, i[T[:, k]], c)
    N = N[i]; return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)


def soft_block(centre, size, yaw, rng, hard=7.0, sag=.03, n=4, lean=0.0, roll=0.0):
    """Block under a tarpaulin: rounded box with slow bumps. centre is the middle of its foot. Returns P, T, N, UV."""
    q = np.linspace(-1, 1, n + 1); a, b = np.meshgrid(q, q, indexing='xy'); a, b = a.ravel(), b.ravel(); o = np.ones_like(a); faces = [(a, b, -o), (-a, b, o), (o, b, a), (-o, b, -a), (a, o, b), (a, -o, -b)]; P, T, UV = [], [], []; i = np.arange((n + 1) ** 2).reshape(n + 1, n + 1); t = np.concatenate((np.stack((i[:-1, :-1], i[1:, :-1], i[:-1, 1:]), -1).reshape(-1, 3), np.stack((i[:-1, 1:], i[1:, :-1], i[1:, 1:]), -1).reshape(-1, 3)))
    for k, f in enumerate(faces): P.append(np.column_stack(f)); T.append(t + k * len(a)); UV.append(np.column_stack(((a + 1) / 2, (1 - b) / 2)))
    P = np.vstack(P); T = np.vstack(T); UV = np.vstack(UV); P /= (np.abs(P) ** hard).sum(1, keepdims=True) ** (1 / hard); S = np.array(size, float) / 2; X = P * S; w = rng.normal(0, 1, (4, 3)) * [3.0, 4.0, 4.0]; ph = rng.uniform(0, 6.28, 4); bump = np.sin(X @ w.T + ph).mean(1) * sag * 2; bump[P[:, 1] < -.9] = 0
    X = X + P * bump[:, None]; out = np.einsum('ij,ij->i', np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]), X[T].mean(1)); T[out < 0] = T[out < 0][:, [0, 2, 1]]; N = smooth_normals(X, T); R = rotation(yaw, lean, roll); X = (X + [0, S[1], 0]) @ R.T + np.asarray(centre); return X, T, N @ R.T, UV


def drape(front_l, front_r, top, foot, rng, depth=.35, bulge=.09):
    """Tarpaulin hung over the front of a row. front_l, front_r: plan positions on the track side, seen from the track."""
    front_l, front_r = np.asarray(front_l, float), np.asarray(front_r, float); e = front_r - front_l; L = np.linalg.norm(e); e /= L; out = np.array([-e[1], e[0]]); nu, prof = max(6, int(L / .16)), [(-depth, .02, 0), (-.05, .05, .1), (.03, -.04, .2), (.05, -.2, .45), (.05, -.45, .7), (.06, -.75, .9), (.07, -1.0, 1.0)]; u = np.linspace(0, 1, nu + 1); ph = rng.uniform(0, 6.28, 3); scallop = .16 * np.abs(np.sin(u * np.pi * max(1, round(L / 1.1)) + ph[0])); P = []
    for z, y, k in prof:
        w = z + bulge * k * (.6 * np.sin(u * 9 * L + ph[1]) + .4 * np.sin(u * 17 * L + ph[2])); q = front_l + e * (u * L)[:, None] + out * w[:, None]; h = top + (y * (top - foot) if y < 0 else y) + scallop * k * .5; P.append(np.column_stack((q[:, 0], h, q[:, 1])))
    P = np.array(P); m = len(prof); i = np.arange(m * (nu + 1)).reshape(m, nu + 1); T = np.concatenate((np.stack((i[:-1, :-1], i[1:, :-1], i[:-1, 1:]), -1).reshape(-1, 3), np.stack((i[:-1, 1:], i[1:, :-1], i[1:, 1:]), -1).reshape(-1, 3))); X = P.reshape(-1, 3); c = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]); f = c[:, 0] * out[0] + c[:, 2] * out[1] + c[:, 1] * .6 < 0
    T[f] = T[f][:, [0, 2, 1]]; uv = np.stack(np.meshgrid(u * max(1, L / 1.6), np.linspace(0, 1, m)), -1).reshape(-1, 2); return X, T, smooth_normals(X, T), uv


def panel_cover(p0, p1, toward, y0, H, D, rng, kind='fold', quarter=0, lean=0.0):
    """Cloth stretched over a box from plan point p0 to p1 (front edge), D deep away from the direction toward. Crisp edges, folds modelled in the front; lean: how far the upper edge lies back. Returns P, T, N, UV."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float); e = p1 - p0; L = np.linalg.norm(e); e /= L; out = np.array([-e[1], e[0]]); out = out if out @ np.asarray(toward, float) > 0 else -out; nu, nv = max(12, int(L / .036)), 9; u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1)); x, y = u * L, v * H; w = .010 * np.sin(np.pi * v) * (1 + .6 * np.sin(6.28 * u + rng.uniform(0, 6)))
    for _ in range(dict(fold=6, plain=1, some=4, swag=3, pleat=13)[kind]):                                       # upright folds, most near the ends
        c = rng.uniform(.03, .97) if kind == 'pleat' or rng.random() < .3 else abs((rng.random() < .5) - .03 - abs(rng.normal(0, .10))); w += rng.uniform(.010, .026) * np.exp(-((x - c * L - rng.normal(0, .16) * (y - H / 2)) / rng.uniform(.026, .048)) ** 2) * np.exp(-((v - rng.uniform(.15, .8)) / .5) ** 2)
    if kind in ('fold', 'some', 'swag'):
        for _ in range(5 if kind != 'some' else 2):                                                                # folds running out from an upper corner
            r = rng.random() < .5; X = (L - x) if r else x; a = rng.uniform(.35, 1.25); dist = X * math.sin(a) - y * math.cos(a); w += rng.uniform(.010, .022) * np.exp(-(dist / rng.uniform(.022, .038)) ** 2) * np.exp(-np.hypot(X, y) / .75)
    if kind == 'swag':
        for q in np.linspace(.10, .78, 6): w += .020 * np.exp(-((y - H * (q + .22 * (1 - (2 * u - 1) ** 2))) / .034) ** 2)
    w = w * np.clip(v / .05, 0, 1) - lean * (1 - v); hem = .025 * np.sin(u * 9 + rng.uniform(0, 6)) + .012 * np.sin(u * 23); q = p0 + e * x.ravel()[:, None] + out * w.ravel()[:, None]; F = np.column_stack((q[:, 0], (y0 + H - y * (1 - .02 - hem / H * (v > .99))).ravel(), q[:, 1])); i = np.arange((nu + 1) * (nv + 1)).reshape(nv + 1, nu + 1); T = np.concatenate((np.stack((i[:-1, :-1], i[1:, :-1], i[:-1, 1:]), -1).reshape(-1, 3), np.stack((i[:-1, 1:], i[1:, :-1], i[1:, 1:]), -1).reshape(-1, 3)))
    c = np.cross(F[T[:, 1]] - F[T[:, 0]], F[T[:, 2]] - F[T[:, 0]]); f = c[:, 0] * out[0] + c[:, 2] * out[1] < 0; T[f] = T[f][:, [0, 2, 1]]; parts = [(F, T, smooth_normals(F, T), np.column_stack(((quarter + .02 + .96 * u.ravel()) / 4, v.ravel())))]
    a, b = p0, p1; at, bt = a - out * lean, b - out * lean; a2, b2 = p0 - out * D, p1 - out * D; P3 = lambda q, h: [q[0], h, q[1]]
    for quad, n in (([P3(at, y0 + H), P3(bt, y0 + H), P3(b2, y0 + H - .01), P3(a2, y0 + H - .01)], [0, 1, 0]), ([P3(a, y0), P3(at, y0 + H), P3(a2, y0 + H - .01), P3(a2, y0)], [-e[0], 0, -e[1]]), ([P3(b, y0), P3(bt, y0 + H), P3(b2, y0 + H - .01), P3(b2, y0)], [e[0], 0, e[1]]), ([P3(a2, y0), P3(a2, y0 + H - .01), P3(b2, y0 + H - .01), P3(b2, y0)], [-out[0], 0, -out[1]])):
        P = np.array(quad, float); t = np.array([[0, 1, 2], [0, 2, 3]]); c = np.cross(P[1] - P[0], P[2] - P[0]); t = t if c @ np.array(n) > 0 else t[:, [0, 2, 1]]; parts.append((P, t, np.tile(np.array(n, float), (4, 1)), np.column_stack(((quarter + np.array([.1, .9, .9, .1])) / 4, [.12, .12, .30, .30]))))
    P, T, N, UV, o = [], [], [], [], 0
    for q in parts: P.append(q[0]); T.append(q[1] + o); N.append(q[2]); UV.append(q[3]); o += len(q[0])
    return np.vstack(P), np.vstack(T), np.vstack(N), np.vstack(UV)


def cloth(p0, p1, upper, lower, rng, bulge=.07):
    """Tarpaulin hanging on the front of a row from plan point p0 to p1; upper, lower: functions of the running share 0..1 giving heights. The visible side is to the left of the direction p0 -> p1 as in drape()."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float); e = p1 - p0; L = np.linalg.norm(e); e /= L; out = np.array([-e[1], e[0]]); nu, m = max(8, int(L / .13)), 9; u = np.linspace(0, 1, nu + 1); ph = rng.uniform(0, 6.28, 4); up, lo = upper(u), lower(u); P = []
    for k in np.linspace(0, 1, m): w = .02 + bulge * math.sin(math.pi * min(1, .12 + .80 * k)) * (1 + .55 * np.sin(u * 5.2 * L + ph[1] + 1.6 * k) + .35 * np.sin(u * 11 * L + ph[2] - k)) + .05 * k; q = p0 + e * (u * L)[:, None] + out * w[:, None]; P.append(np.column_stack((q[:, 0], up * (1 - k) + lo * k, q[:, 1])))
    X = np.array(P).reshape(-1, 3); i = np.arange(m * (nu + 1)).reshape(m, nu + 1); T = np.concatenate((np.stack((i[:-1, :-1], i[1:, :-1], i[:-1, 1:]), -1).reshape(-1, 3), np.stack((i[:-1, 1:], i[1:, :-1], i[1:, 1:]), -1).reshape(-1, 3))); c = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]); f = c[:, 0] * out[0] + c[:, 2] * out[1] < 0; T[f] = T[f][:, [0, 2, 1]]; return X, T, smooth_normals(X, T), np.stack(np.meshgrid(u * max(1, L / 1.6), np.linspace(0, 1, m)), -1).reshape(-1, 2)


def beam(path, heights):
    """W-shaped guard rail along a path (plan points n x 2, ground heights n); the corrugated side faces both ways."""
    d = np.gradient(path, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); nrm = np.column_stack((-d[:, 1], d[:, 0])); prof = np.array([(.00, .44), (.05, .47), (.05, .52), (.012, .57), (.012, .61), (.05, .66), (.05, .71), (.00, .74), (-.00, .74), (-.05, .71), (-.05, .66), (-.012, .61), (-.012, .57), (-.05, .52), (-.05, .47), (-.00, .44)]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]; m = len(prof)
    X = np.stack([np.column_stack((path[:, 0] + nrm[:, 0] * o, heights + y, path[:, 1] + nrm[:, 1] * o)) for o, y in prof], 1); i = np.arange(X.shape[0] * m).reshape(-1, m); a, b, c, e = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(); T = np.vstack((np.column_stack((a, c, b)), np.column_stack((b, c, e)))); X = X.reshape(-1, 3); axis = np.repeat(np.column_stack((path[:, 0], heights + .59, path[:, 1])), m, 0); f = np.einsum('ij,ij->i', np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]), X[T].mean(1) - axis[T].mean(1)); T = T if f.sum() > 0 else T[:, [0, 2, 1]]; uv = np.column_stack((np.repeat(s / 2, m), np.tile(np.linspace(0, .6, m), len(path)))); return X, T, uv


def prism(profile, width, centre, yaw, taper=None):
    """Side view (x forward, y up) pushed out to a body; taper: factor of the half width per point."""
    p = np.asarray(profile, float); k = len(p); hw = width / 2 * (np.ones(k) if taper is None else np.asarray(taper)); L, R = np.column_stack((p[:, 0], p[:, 1], -hw)), np.column_stack((p[:, 0], p[:, 1], hw)); V, T = [], []
    for i in range(k): j = (i + 1) % k; q = len(V) * 4; V.append(np.array([L[i], L[j], R[j], R[i]])); T += [[q, q + 1, q + 2], [q, q + 2, q + 3]]
    V = np.concatenate(V); base = len(V); V = np.vstack((V, L, R)); mid = [[0, i, i + 1] for i in range(1, k - 1)]; T += [[base + a, base + b, base + c] for a, b, c in mid] + [[base + k + a, base + k + c, base + k + b] for a, b, c in mid]; T = np.array(T); c0 = np.array([p[:, 0].mean(), p[:, 1].mean(), 0]); f = np.einsum('ij,ij->i', np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), V[T].mean(1) - c0) < 0; T[f] = T[f][:, [0, 2, 1]]; X = V[T].reshape(-1, 3); return X @ rotation(yaw).T + np.asarray(centre), np.arange(len(X)).reshape(-1, 3)


class Builder:
    def __init__(self, g, elev, add_mesh, box_mesh, merge_parts, tyre_mesh):
        self.g, self.elev, self.add_mesh, self.box, self.merge, self.tyre = g, elev, add_mesh, box_mesh, merge_parts, tyre_mesh; self.rng = np.random.default_rng(517); self.shrubs = []; self.metrics = {}; self.parked = {}

    def h(self, xz): return float(self.elev.ground_height(np.asarray(xz, float)[None])[0])

    def path(self, pts, step): p, t, s, L = self.g.smooth_path(np.asarray(pts, float), .1); q = np.arange(step / 2, L, step) if L > step else np.array([L / 2]); return np.column_stack([np.interp(q, s, p[:, k]) for k in (0, 1)]), np.column_stack([np.interp(q, s, t[:, k]) for k in (0, 1)])

    def put(self, name, parts, mat):
        """parts: (P, T) or (P, T, N, UV)"""
        parts = [q for q in parts if q is not None]
        if not parts: return
        p, t = self.merge([q[:2] for q in parts]); kw = {}
        if len(parts[0]) == 4: kw = dict(normals=np.vstack([q[2] for q in parts]), uv=np.vstack([q[3] for q in parts]))
        elif len(parts[0]) == 3: kw = dict(uv=np.vstack([q[2] for q in parts]))
        self.add_mesh(name, p, t, mat, **kw)

    def check(self, name, pts, r, area=None):
        bad = [q for q in np.asarray(pts, float) if (self.g.PAVEMENT if area is None else area).intersection(Point(q).buffer(r)).area > .01]
        if bad: raise ValueError(f'{name} stands on the track near {np.round(bad[0], 1)}')

    def tyres(self, name, pts, tiers, white=.10, step=.68, jitter=.05, top=0.0, collide=True, area=None):
        q, _ = self.path(pts, step); rng = self.rng; self.check(name, q, .34, area); out = {0: [], 1: []}
        for c in q:
            k = int(rng.integers(tiers[0], tiers[1] + 1)); base = self.h(c) - .02 + top; w = rng.random() < white
            for j in range(k):
                p, t = self.tyre([0, 0, 0], .225, outer=rng.uniform(.31, .35), inner=.19); R = rotation(rng.uniform(0, 360), *(rng.normal(0, 2.0, 2) if j else (0, 0))); out[int(w or rng.random() < white * .4)].append((p @ R.T + [c[0] + rng.normal(0, jitter), base + j * .222, c[1] + rng.normal(0, jitter)], t))
        for k, mat in ((0, 'TYRE_DARK'), (1, 'TYRE_WHITE')): self.put(('1WALL_' if collide else '') + f'{name}_{k}', out[k], mat)

    def rail(self, name, pts, mat, step=.8, post='STEEL'):
        p, t, s, L = self.g.smooth_path(np.asarray(pts, float), .1); q = np.linspace(0, L, max(2, int(L / step) + 1)); xy = np.column_stack([np.interp(q, s, p[:, k]) for k in (0, 1)]); self.check(name, xy, .06); hh = np.array([self.h(c) for c in xy]); self.put('1WALL_' + name, [beam(xy, hh)], mat); posts = []
        for c, a in zip(*self.path(pts, 2.0)): posts.append(self.box([c[0], self.h(c) + .36, c[1]], [.11, .78, .09], yaw_of(a)))
        self.put('1WALL_' + name + '_POSTS', posts, post)

    def blocks(self, name, pts, step, size, colours, gap=.03, wobble=2.5, sag=.03, hard=7.0, hvar=.05):
        """row of wrapped blocks; colours: a material, a list that is cycled, or a function of the running length"""
        q, t = self.path(pts, step); rng = self.rng; self.check(name, q, size[1] * .45); out = {}
        for i, (c, d) in enumerate(zip(q, t)):
            mat = colours if isinstance(colours, str) else colours(i * step) if callable(colours) else colours[i % len(colours)]; out.setdefault(mat, []).append(soft_block([c[0], self.h(c) - .03, c[1]], [step - gap, size[0] * (1 + rng.normal(0, hvar)), size[1]], yaw_of(d) + rng.normal(0, wobble), rng, sag=sag, hard=hard))
        for mat, l in out.items(): self.put(f'1WALL_{name}_{mat}', l, mat)

    def board(self, name, spec, front, back, posts=(.15, .85), post=(.11, .11), post_mat='STEEL', thick=.05, foot=None):
        """front is seen with 'left' on the left hand"""
        a, b = np.array(spec['left'], float), np.array(spec['right'], float); d = (b - a) / np.linalg.norm(b - a); n = np.array([-d[1], d[0]]) * thick / 2; lo, hi = spec['bottom'], spec['top']; f = lambda p, q: np.array([[p[0], lo, p[1]], [q[0], lo, q[1]], [q[0], hi, q[1]], [p[0], hi, p[1]]]); uv = [[0, 1], [1, 1], [1, 0], [0, 0]]
        for s, P, T, mat in ((1, f(a + n, b + n), [[0, 1, 2], [0, 2, 3]], front), (-1, f(b - n, a - n), [[0, 1, 2], [0, 2, 3]], back)):
            T = np.array(T); c = np.cross(P[1] - P[0], P[2] - P[0]); T = T if c[0] * n[0] * s + c[2] * n[1] * s > 0 else T[:, [0, 2, 1]]; self.add_mesh(f'{name}_{"FRONT" if s > 0 else "BACK"}', P, T, mat, uv)
        rim = [self.box([*((a + b) / 2)[:1], y, ((a + b) / 2)[1]], [np.linalg.norm(b - a) + .06, .06, thick + .03], yaw_of(d)) for y in (lo, hi)] + [self.box([p[0], (lo + hi) / 2, p[1]], [.06, hi - lo, thick + .03], yaw_of(d)) for p in (a, b)]; self.put(name + '_RIM', rim, post_mat)
        c_ = -n / np.linalg.norm(n) * (thick / 2 + post[1] / 2) if np.linalg.norm(n) else 0; pp = []
        for k in posts: q = a + (b - a) * k + c_; h0 = self.h(q) - .2; pp.append(self.box([q[0], (h0 + (foot or hi - .1)) / 2, q[1]], [post[0], (foot or hi - .1) - h0, post[1]], yaw_of(d)))
        self.put('1WALL_' + name + '_POSTS', pp, post_mat)

    def car(self, xz, heading, colour, kind='saloon'):
        """simple parked car; heading = direction of its nose in degrees (0 east, 90 south)"""
        h = self.h(xz); L, W, H = dict(saloon=(4.3, 1.70, 1.38), hatch=(3.7, 1.64, 1.48), van=(3.9, 1.68, 1.95), jeep=(3.6, 1.66, 1.78))[kind]; l = L / 2; c = [xz[0], h, xz[1]]
        body = [(-l, .32), (-l + .02, .78), (-l + .12, .90), (.9, .92), (l - .25, .80), (l, .62), (l, .30), (l - .3, .20), (-l + .3, .20)]; g_ = dict(saloon=[(-l + .55, .88), (-l + 1.25, H - .03), (.05, H), (.95, .90)], hatch=[(-l + .1, .88), (-l + .45, H - .03), (.1, H), (.95, .90)], van=[(-l + .06, .88), (-l + .12, H - .03), (1.1, H), (1.55, .90)], jeep=[(-l + .05, .88), (-l + .08, H), (.35, H), (.6, .90)])[kind]
        roof = [(g_[1][0] + .02, g_[1][1] - .02), (g_[1][0] + .04, g_[1][1] + .02), (g_[2][0] - .04, g_[2][1] + .02), (g_[2][0] - .02, g_[2][1] - .02)]; self.parked.setdefault(colour, []).extend([prism(body, W, c, heading, [.94, .98, 1, 1, .96, .90, .90, .94, .94]), prism(roof, W * .80, c, heading)]); self.parked.setdefault('CAR_GLASS', []).append(prism(g_, W, c, heading, [.96, .80, .80, .96]))
        for sx in (-l + .72, l - .78):
            for sz in (-1, 1):
                a = np.arange(10) * math.tau / 10; ring = np.column_stack((sx + .30 * np.cos(a), .30 + .30 * np.sin(a))); self.parked.setdefault('SHED_DARK', []).append(prism(ring, .20, np.array([0, 0, 0.]), 0)); P, T = self.parked['SHED_DARK'][-1]; self.parked['SHED_DARK'][-1] = ((P + [0, 0, sz * (W / 2 - .10)]) @ rotation(heading).T + c, T)


def screens(b):
    """Weathered slat walls on the edge of the upper car park, both with their top at about the same level."""
    rng = b.rng; slats, uv, posts = [], [], []

    def wall(p0, p1, tops):
        p0, p1 = np.array(p0, float), np.array(p1, float); L = np.linalg.norm(p1 - p0); d = (p1 - p0) / L; k = len(tops); w = L / k; yaw = yaw_of(d)
        for i, top in enumerate(tops):
            c = p0 + d * (i + .5) * w; h0 = b.h(c); t_ = rng.normal(0, .10)
            for y in np.arange(h0 + .22, top, .205):
                if rng.random() < .012 or (y > top - .9 and rng.random() < .05): continue
                p, t = b.box([0, 0, 0], [w - .03, rng.uniform(.172, .200), .03], 0); p[:, 1] += p[:, 0] * (rng.normal(0, .010) + t_ * .02); u = np.column_stack((p[:, 0] / 3.2 + rng.random(), (p[:, 1] + .1) / 1.64 + rng.integers(0, 8) / 8)); slats.append((p @ rotation(yaw).T + [c[0], y, c[1]], t)); uv.append(u)
        for i in range(k + 1):
            q = p0 + d * i * w; top = max(tops[max(0, i - 1)], tops[min(k - 1, i)]) + rng.uniform(.10, .45); h0 = b.h(q) - .3; off = np.array([d[1], -d[0]]) * .07; P, T = b.box([0, 0, 0], [.10, top - h0, .10], 0); posts.append((P @ rotation(yaw, rng.normal(0, .8), rng.normal(0, .8)).T + [q[0] + off[0], (top + h0) / 2, q[1] + off[1]], T))
    wall(*SCREEN_WEST[:2], [8.0, 8.1, 6.75] + [8.2 + .04 * i + rng.normal(0, .08) for i in range(4)]); wall(*SCREEN_WEST[1:], [8.4 + .03 * i + rng.normal(0, .10) for i in range(9)]); wall(*SCREEN_EAST, [7.9 - .03 * i + rng.normal(0, .07) for i in range(10)]); p, t = b.merge(slats); b.add_mesh('TIMBER_SCREENS', p, t, 'TIMBER_DARK', np.vstack(uv)); b.put('1WALL_TIMBER_SCREEN_POSTS', posts, 'POST_DARK')
    # climbers and bushes in front of the wall
    a, c = np.array(SCREEN_WEST[0]), np.array(SCREEN_WEST[-1]); d = (c - a) / np.linalg.norm(c - a); wp = np.array(SCREEN_WEST, float); ws = np.r_[0, np.cumsum(np.linalg.norm(np.diff(wp, axis=0), axis=1))]; along = lambda s: np.array([np.interp(s, ws, wp[:, 0]), np.interp(s, ws, wp[:, 1])]); nrm = np.array([-d[1], d[0]]); nrm = nrm if nrm @ (np.array([110., -100]) - a) > 0 else -nrm
    for s in np.arange(12, 46, 1.05):                   # dead creepers: single ones from the middle, a closed cover in the west
        k = np.clip((s - 14) / 14, 0, 1); q = along(s)
        for top in (8.45, 6.7):
            if b.h(q) + 1.0 < top and rng.random() < (.10 + .52 * k) * (1 if top > 8 else .6): b.shrubs.append((*(q + nrm * rng.uniform(.10, .28)), top - rng.uniform(0, .5), rng.uniform(.85, 1.25), 'creeper', *nrm))
    for s in np.arange(4, 46, .62):                      # frames st 724-756: free at the east end, more and more overgrown towards the west
        k = np.clip((s - 5) / 14, 0, 1); q = along(s)
        if rng.random() < .06 + .30 * k:
            for y in np.arange(8.35 - rng.uniform(0, .9), b.h(q) + .5, -1.15):
                if rng.random() < .22 + .40 * k: b.shrubs.append((*(q + nrm * rng.uniform(.04, .16)), y, rng.uniform(.62, 1.05), 'vine', *nrm))
    for s in np.arange(9, 46, 1.05):
        if rng.random() < (.26 if s < 24 else .42): b.shrubs.append((*(along(s) + nrm * rng.uniform(.6, 2.2)), rng.uniform(1.2, 2.4) if s < 24 else rng.uniform(1.6, 3.6), rng.uniform(.8, 1.35), rng.choice(['green', 'dark', 'dark'])))
    a, c = np.array(SCREEN_EAST[0]), np.array(SCREEN_EAST[1]); d = (c - a) / np.linalg.norm(c - a)
    for s in np.arange(6, 34, 2.1):
        if rng.random() < .34: b.shrubs.append((*(a + d * s + [0, rng.uniform(.8, 2.6)]), rng.uniform(.9, 1.9), rng.uniform(.6, 1.0), rng.choice(['green', 'mix', 'dark'])))


def platform(b):
    s = PLATFORM; yaw = s['yaw']; u = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))]); v = np.array([u[1], -u[0]]); L, W = s['size']; D = s['deck']; o = np.array(s['corner']); at = lambda du, dv, y: [*(o + u * du + v * dv)[:1], y, (o + u * du + v * dv)[1]]; ground = lambda du, dv: b.h(o + u * du + v * dv) - .1; steel, wood, white, dark, blue, red = [], [], [], [], [], []; box = b.box; rng = b.rng
    for du in (.12, L * .34, L * .62, L - .12):
        for dv in (.12, W - .12): h0 = ground(du, dv); steel.append(box(at(du, dv, (h0 + D) / 2), [.11, D - h0, .11], yaw))
    steel += [box(at(L / 2, dv, D - .16), [L, .18, .08], yaw) for dv in (.12, W - .12)]; wood += [box(at(L / 2, W * (i + .5) / 9, D - .03), [L + .3, .05, W / 9 - .02], yaw) for i in range(9)]; wood.append(box(at(L / 2, -.05, D - .06), [L + .3, .16, .05], yaw))
    for q0, q1 in (((0, 0), (L, 0)), ((L, 0), (L, W)), ((0, W), (L, W)), ((0, 0), (0, W * .45))):      # railing of upright pales, partly missing
        q0, q1 = np.array(q0, float), np.array(q1, float); e = q1 - q0; l = np.linalg.norm(e); ry = yaw if abs(e[0]) > 0 else yaw + 90
        for y in (.12, .98): white.append(box(at(*(q0 + e / 2), D + y), [l, .06, .05], ry))
        for k in np.arange(.08, l, .17):
            if rng.random() < .90: q = q0 + e / l * k; (white if (q[0] > L * .33 or rng.random() < .25) else wood).append(box(at(*q, D + .55 + rng.normal(0, .02)), [.085, .92, .022], ry))
    n = 11                                                                                                      # stair along the west end, up from the north
    lo, hi = ground(-.55, W + .5) + .1, D
    for k in range(n): f = (k + .5) / n; steel.append(box(at(-.55, W + .5 - f * W, lo + (hi - lo) * f), [.8, .04, .28], yaw))
    for du in (-.95, -.15):
        p0, p1 = np.array(at(du, W + .6, lo)), np.array(at(du, .4, hi)); e = p1 - p0; l = np.linalg.norm(e); R = rotation(yaw - 90, 0, math.degrees(math.asin(e[1] / l)))
        if (R @ [1, 0, 0]) @ e < 0: R = rotation(yaw + 90, 0, math.degrees(math.asin(e[1] / l)))
        for y, w in ((0, .16), (.95, .05)): P, T = box([0, 0, 0], [l, w, .05], 0); steel.append((P @ R.T + (p0 + p1) / 2 + [0, y, 0], T))
    h1 = ground(L * .8, 0); blue += [box(at(L * .74, -.02, h1 + .75), [L * .52, 1.35, .03], yaw), box(at(L + .02, W / 2, h1 + .75), [W, 1.35, .03], yaw + 90)]; dark += [box(at(L * .72, W - .05, (h1 + D) / 2 + .2), [L * .54, D - h1 - .6, .04], yaw)]
    white += [box(at(du, .05, D + 1.22), [.42, .30, .26], yaw) for du in (L * .36, L * .78)] + [box(at(L + .25, .1, D + 1.0), [.40, .24, .24], yaw + 20)]; red.append(box(at(L - .02, .02, D + .95), [.08, 2.1, .08], yaw)); P = np.array([at(L - .06, .03, D + 1.95), at(L - .06, .03, D + 1.05), at(L - 1.25, .03, D + 1.02)]); dark.append((np.vstack((P, P[::-1])), np.array([[0, 1, 2], [3, 4, 5]])))
    for name, parts, mat in (('STEEL', steel, 'FRAME_DARK'), ('DECK', wood, 'PALE_WOOD'), ('RAILING', white, 'RAIL_WEATHERED'), ('NET', blue, 'NET_BLUE'), ('SHADE', dark, 'SHED_DARK'), ('POLE', red, 'POST_RED')): b.put('PLATFORM_' + name, parts, mat)


def island4(b):
    rng = b.rng; b.tyres('NOSE_TYRES', ISLAND4_NOSE_TYRES, (3, 3), white=.14, step=.64); b.rail('ISLAND4_RAIL', ISLAND4_RAIL, 'RAIL_WHITE')      # the white rail shows above them (frames st 412-436)
    c = np.array(ISLAND4_RAIL[0]) + [-.12, .16]; b.put('ISLAND4_RAIL_END', [b.box([c[0], b.h(c) + .60, c[1]], [.36, .40, .30], yaw_of(np.array([1.6, -1.8])))], 'RAIL_WHITE')
    b.tyres('MOUND_END_TYRES', [(208.95, -42.55), (208.5, -41.25)], (3, 3), white=0, step=.64, jitter=.03)      # in front of the end of the bank, 60 cm high (frame st 456)
    p, t, s, L = b.g.smooth_path(np.array(ISLAND4_NORTH_FACE), .1); north = np.column_stack((t[:, 1], -t[:, 0])); at = lambda q, o=0.0: (p[(j := int(np.clip(round(q / .1), 0, len(p) - 1)))] + t[j] * (q - s[j]) + north[j] * o)      # north: towards the track; o = 0 is the front face
    out = {}; tall = {}; run = lambda q: t[int(np.clip(round(q / .1), 0, len(p) - 1))]
    for k, (a, e, kind, hh) in enumerate(NORTH_ROW):
        c = at((a + e) / 2, -.40); d = at(e, -.40) - at(a, -.40); y0 = b.h(c); wall = 'TARP_RUST_DARK' if kind == 'dark' else 'TARP_RUST'; out.setdefault(wall, []).append(soft_block([c[0], y0 - .06, c[1]], [np.hypot(*d) - .03, hh + .06, .78], yaw_of(d) + rng.normal(0, 1.2), rng, hard=15, sag=.022, n=6)); tall[k] = (a, e, y0 + hh)
        l, r = at(a, .02), at(e, .02); l, r = (l, r) if np.array([-(r - l)[1], (r - l)[0]]) @ north[len(p) // 2] > 0 else (r, l); ph = rng.uniform(0, 6.28)
        if kind == 'full': out.setdefault('TARP_GREEN', []).append(cloth(l, r, lambda u: y0 + hh + .02 + .02 * np.sin(u * 9 + ph), lambda u: y0 + .03 + .16 * np.abs(np.sin(u * np.pi * max(1, round((e - a) / 1.0)) + ph)), rng)); out['TARP_GREEN'].append(soft_block([c[0], y0 + hh - .05, c[1]], [e - a, .10, .84], yaw_of(d), rng, hard=9, sag=.03))
        if kind == 'half': out.setdefault('TARP_GREEN', []).append(cloth(l, r, lambda u: y0 + hh * (.20 + .46 * np.abs(2 * u - 1) ** 2.6), lambda u: y0 + .03 + .08 * np.abs(np.sin(u * 7 + ph)), rng, bulge=.07))      # only its ends and a hem are left
        if kind == 'low': out.setdefault('TARP_GREEN', []).append(cloth(l, r, lambda u: y0 + hh * (.70 - .06 * np.sin(u * 5 + ph)), lambda u: y0 + .03 + .10 * np.abs(np.sin(u * 7 + ph)), rng, bulge=.09))
    for mat, l in out.items(): b.put(('1WALL_' if mat != 'TARP_GREEN' else '') + 'NORTH_ROW_' + mat, l, mat)
    top, planks = [], []; roof = lambda q: max([v[2] for v in tall.values() if v[0] - .2 <= q <= v[1] + .2] or [b.h(at(q, -.4)) + .2])
    for q, layers in NORTH_TOP:                                                                                  # black tyres thrown on the blocks, white boards between them
        for k in range(layers): P, T = b.tyre([0, 0, 0], .215, outer=rng.uniform(.30, .35), inner=.19); R = rotation(rng.uniform(0, 360), *rng.normal(0, 6, 2)); c = at(q + rng.normal(0, .10), -.40 + rng.normal(0, .08)); top.append((P @ R.T + [c[0], roof(q) + .02 + .20 * k, c[1]], T))
    rail = LineString(ISLAND4_SOUTH_RAIL); spots = [np.array(q[:2]) for q in ISLAND4_HEAP]; behind = lambda c: rail.distance(Point(c)) > .62 and (rail.interpolate(rail.project(Point(c))).coords[0][1] > c[1]) and all(np.hypot(*(c - o)) > .85 for o in spots)
    for a, e, layers in NORTH_BACK:                                                                              # heaps that look over the row
        for q in np.arange(a, e, .60):
            for k in range(layers - int(rng.choice([0, 1, 2], p=[.35, .4, .25]))): P, T = b.tyre([0, 0, 0], .215, outer=rng.uniform(.30, .35), inner=.19); R = rotation(rng.uniform(0, 360), *rng.normal(0, 5, 2)); c = at(q + rng.normal(0, .06), -1.30 + rng.normal(0, .06)); top.append((P @ R.T + [c[0], b.h(c) + .01 + .205 * k, c[1]], T))
    for q in np.arange(.8, L, .66):                                                                              # loose tyres in the middle of the island
        for o in (-1.35, -2.0, -2.65, -3.3, -3.95):
            c = at(q + rng.normal(0, .10), o + rng.normal(0, .10))
            if o == -1.35 and any(a - .4 < q < e + .4 for a, e, _ in NORTH_BACK) or not behind(c): continue
            for k in range(int(rng.choice([0, 1, 2, 3], p=[.52, .26, .15, .07]))): P, T = b.tyre([0, 0, 0], .215, outer=rng.uniform(.30, .35), inner=.19); R = rotation(rng.uniform(0, 360), *rng.normal(0, 7, 2)); top.append((P @ R.T + [c[0] + rng.normal(0, .04), b.h(c) + .01 + .20 * k, c[1] + rng.normal(0, .04)], T))
    heap = {}
    for x, z, l, w, hh, yaw, mat in ISLAND4_HEAP: heap.setdefault('TARP_' + mat, []).append(soft_block([x, b.h([x, z]) - .05, z], [l, hh + .05, w], yaw + rng.normal(0, 3), rng, hard=12, sag=.03, n=6))
    for mat, l in heap.items(): b.put('ISLAND4_HEAP_' + mat, l, mat)
    for q in (27.0, 25.2, 24.6, 20.1, 17.0, 11.0, 9.2, 5.9): c = at(q, -.50); d = run(q); planks.append(b.box([c[0], roof(q) + .05, c[1]], [rng.uniform(.9, 1.5), .035, .19], yaw_of(d) + rng.normal(0, 4)))
    b.put('NORTH_ROW_TYRES', top, 'TYRE_DARK'); b.put('NORTH_ROW_PLANKS', planks, 'PREFAB_WHITE'); c0, c1 = at(4.80, .02), at(4.42, .30); y0, y1 = b.h(c0) + .84, b.h(c1) + .06; d = c1 - c0; n_ = np.hypot(*d); P, T = b.box([0, 0, 0], [np.hypot(n_, y0 - y1), .05, .42], 0); a_ = math.atan2(y1 - y0, n_); R = np.array([[math.cos(a_), -math.sin(a_), 0], [math.sin(a_), math.cos(a_), 0], [0, 0, 1]]); b.put('NORTH_ROW_BOARD', [(P @ R.T @ rotation(yaw_of(d)).T + [(c0[0] + c1[0]) / 2, (y0 + y1) / 2, (c0[1] + c1[1]) / 2], T)], 'TARP_ORANGE')
    # south side, towards the final corner: covers hung over the white rail, in the order of the averaged video strips
    b.rail('ISLAND4_RAIL_SOUTH', ISLAND4_SOUTH_RAIL[:6] + [(197.85, -22.83)], 'RAIL_WHITE'); b.rail('ISLAND4_RAIL_EAST', [(217.3, -47.4), (218.6, -50.2)], 'RAIL_WHITE'); p2, t2, s2, L2 = b.g.smooth_path(np.array(ISLAND4_SOUTH_FACE), .1); south = np.column_stack((-t2[:, 1], t2[:, 0])); south = south if south[len(p2) // 2] @ np.array([1.0, 1.0]) > 0 else -south; sat = lambda q, o=0.0: (p2[(j := int(np.clip(round(q / .1), 0, len(p2) - 1)))] + t2[j] * (q - s2[j]) + south[j] * o); b.check('SOUTH_COVERS', p2, .1); out = {}; tyres = []
    for a, e, mat, hh, kind in SOUTH_ROW:
        if mat == 'TYRES':
            for k in range(hh): P, T = b.tyre([0, 0, 0], .215, outer=rng.uniform(.30, .33), inner=.19); c = sat((a + e) / 2 + rng.normal(0, .03), -.36); tyres.append((P @ rotation(rng.uniform(0, 360), *rng.normal(0, 4, 2)).T + [c[0], b.h(c) + .01 + .205 * k, c[1]], T))
            continue
        if mat == 'HEAP':                                                                                            # collapsed blocks, overgrown
            for k in range(9): q = sat(rng.uniform(a + .15, e - .1), -rng.uniform(.15, .85)); out.setdefault('TARP_' + str(rng.choice(['RUST_DARK', 'BROWN', 'RUST'], p=[.5, .35, .15])), []).append(soft_block([q[0], b.h(q) - .10, q[1]], [rng.uniform(.45, .85), rng.uniform(.26, hh + .10), rng.uniform(.30, .55)], rng.uniform(0, 360), rng, hard=11, sag=.06, n=5, lean=rng.normal(0, 9), roll=rng.normal(0, 9)))
            continue
        c = sat((a + e) / 2, -.30); d = sat(e, -.30) - sat(a, -.30); l = np.hypot(*d); y0 = b.h(c); parts = out.setdefault('TARP_' + mat, [])
        if kind in ('fold', 'swag', 'some'): parts.append(panel_cover(sat(a, -.01), sat(e, -.01), south[int(np.clip(round(a / .1), 0, len(p2) - 1))], y0 - .02, hh + .02, .50, rng, kind, lean=.18)); continue
        n = max(1, round(l / 1.7))
        for i in range(n): f = (i + .5) / n; q = sat(a + (e - a) * f, -.30); parts.append(soft_block([q[0], b.h(q) - .05, q[1]], [l / n - .02, (hh + .05) * (1 + rng.normal(0, .04)), .60], yaw_of(d) + rng.normal(0, 2.0), rng, hard=10, sag=.05, n=6, lean=-11 + rng.normal(0, 2)))
        if kind == 'torn': [out.setdefault('TARP_RUST' if f < .5 else 'TARP_RUST_DARK', []).append(soft_block([*(lambda q: (q[0], y0 + hh - .10, q[1]))(sat(a + (e - a) * f, -.36))], [l * .46, .19, .44], yaw_of(d) + rng.normal(0, 5), rng, hard=11, sag=.07, n=6, lean=rng.normal(0, 4), roll=rng.normal(0, 4))) for f in (.27, .73)]      # the cover is torn, the block shows on top
        if kind == 'tyres':
            for f in (.28, .74): P, T = b.tyre([0, 0, 0], .215, outer=.33, inner=.19); q = sat(a + (e - a) * f, -.34); tyres.append((P @ rotation(rng.uniform(0, 360), *rng.normal(0, 4, 2)).T + [q[0], y0 + hh + .01, q[1]], T))
    for mat, l in out.items(): b.put('1WALL_SOUTH_COVERS_' + mat, l, mat)
    for x, z, n in ((216.95, -39.55, 3), (216.1, -39.55, 2), (213.75, -39.65, 3), (214.05, -40.45, 2)):                      # at the foot of the gate and in front of the covers
        for k in range(n): P, T = b.tyre([0, 0, 0], .215, outer=rng.uniform(.30, .33), inner=.19); tyres.append((P @ rotation(rng.uniform(0, 360), *rng.normal(0, 4, 2)).T + [x + rng.normal(0, .02), b.h([x, z]) + .01 + .205 * k, z + rng.normal(0, .02)], T))
    b.put('SOUTH_COVERS_TYRES', tyres, 'TYRE_DARK')
    for q, w in ((25.3, .55), (25.7, .75), (26.0, .5)): c = sat(q, -.45); b.shrubs.append((c[0], c[1], w * 1.3, w * .7, 'light'))
    b.board('BRM', BRM, 'BOARD_BRM', 'BOARD_BRM', posts=(.22, .78), post=(.12, .12), post_mat='RAIL_WHITE', foot=BRM['bottom'] + .04); b.board('LED', LED, 'BOARD_LED', 'BOARD_BACK', posts=(.25, .75), post=(.14, .10), post_mat='PALLET')


def upper_boards(b):
    rng = b.rng; b.board('DUNLOP', DUNLOP, 'BOARD_DUNLOP', 'BOARD_BACK_NAVY', posts=(.078, .32, .546, .746, .935), post=(.16, .14), post_mat='RAIL_WHITE'); p, t, s, L = b.g.smooth_path(np.array(HP2_EXIT_TYRES, float), .1); at = lambda e: (p[(j := int(np.clip(round((L - e) / .1), 0, len(p) - 1)))], t[j]); out, planks = {}, []; mats = dict(D='TYRE_DARK', W='TYRE_WHITE', G='TYRE_GREY', B='TYRE_BLUE'); b.check('HP2_EXIT_WALL', p, .3)
    def lay(c, y, kind, tilt=2.5, k=1): P, T = b.tyre([0, 0, 0], .215, outer=rng.uniform(.30, .34), inner=.19); out.setdefault(kind, []).append((P @ rotation(rng.uniform(0, 360), *rng.normal(0, tilt, 2)).T + [c[0], y, c[1]], T))
    for e, tyres, board in HP2_EXIT_STACKS:
        e -= .90
        c, d = at(e); c = c + rng.normal(0, .04, 2); y = b.h(c) - .03; lean = rng.normal(0, .025, 2); tyres = tyres[0] + tyres if len(tyres) < 3 else tyres      # the lowest layer stands in the grass
        for k, q in enumerate(tyres): lay(c + lean * k + rng.normal(0, .022, 2), y + .205 * k, q)
        if board: planks.append(b.box([c[0], y + .205 * len(tyres) + .03, c[1]], [rng.uniform(.8, 1.2), .035, .17], yaw_of(d) + rng.normal(0, 5)))
    c, d = at(.0); lay(c, b.h(c) - .02, 'D'); lay(c + d * .42, b.h(c + d * .42) + .06, 'D', 16)
    for e in np.arange(13.9, L, .21):                                                                            # the collapsed west part, one or two layers, overgrown
        c, d = at(e + rng.normal(0, .08)); nrm = np.array([d[1], -d[0]]); c = c + nrm * rng.normal(0, .20); lay(c, b.h(c) - .05 + rng.choice([0, .19, .38, .55], p=[.22, .26, .30, .22]), rng.choice(['D', 'G', 'B'], p=[.80, .16, .04]), 11)
    for e in (15.2, 17.9): c, d = at(e); planks.append(b.box([c[0], b.h(c) + .62, c[1] - .1], [1.4, .035, .18], yaw_of(d) + 8))
    c, d = at(16.4); lay(c + [0, -.35], b.h(c) + .50, 'W')
    for q, l in out.items(): b.put('1WALL_HP2_EXIT_TYRES_' + q, l, mats[q])
    b.put('HP2_EXIT_PLANKS', planks, 'PREFAB_WHITE')
    for e in np.arange(16, L - 1, .75):                                                                          # young light green shoots behind and between them
        if rng.random() < (.45 if e < 23 else .85): c, d = at(e); b.shrubs.append((c[0] - .1, c[1] - rng.uniform(.35, 1.0), rng.uniform(.55, 1.0), rng.uniform(.30, .50), 'light'))
    q = np.array(DUNLOP['left']); r = np.array(DUNLOP['right']); d = (r - q) / np.linalg.norm(r - q); n_ = np.array([d[1], -d[0]]); beams = []      # boards on the crest of the earth bank behind it
    for a, e in ((-1.0, 3.4), (4.1, 6.6), (7.0, 12.2)): c = q + d * (a + e) / 2 + n_ * .35; beams.append(b.box([c[0], b.h(c) + .05, c[1]], [e - a, .10, .16], yaw_of(d)))
    b.put('HP2_EXIT_CREST_BOARDS', beams, 'RAIL_WHITE')
    boxes = []
    for (x, z), d, l, hh in MOUND_BOXES:
        e = np.array(d) / np.linalg.norm(d); w = l / 5
        for k in range(5): c = np.array([x, z]) + e * (k - 2) * w; foot = b.h(c); boxes.append(b.box([c[0], foot + hh / 2 - .03, c[1]], [w - .055, hh + .06, .30], yaw_of(e) + rng.normal(0, 1.5)))
        c = np.array([x, z]) - e * (l / 2 + .7); boxes.append(b.box([c[0], b.h(c) + .05, c[1]], [1.5, .07, .22], yaw_of(e) + 5))
    b.put('1WALL_MOUND_BOXES', boxes, 'PREFAB_WHITE')


def east_straight(b):
    """Seven orange covers on the left after the S bend, a collapsed heap before them."""
    pts = [(190.85, -98.74), (193.2, -98.69), (195.3, -98.67), (197.2, -98.71), (199.2, -98.77), (201.1, -98.78), (203.0, -98.78), (205.1, -98.96), (206.0, -99.05)]      # foot of the covers 0.33 m in front of this line: joints solved together on five frames of two laps (st 864-876), 1.3 px
    pts = np.array(pts); rng = b.rng; heap, green = [], []; d = pts[0] - pts[1]; d /= np.linalg.norm(d); back = np.array([d[1], -d[0]]); back = back if back[1] < 0 else -back; p, t, s, L = b.g.smooth_path(pts, .1); covers = []
    for k, kind in enumerate(('fold', 'fold', 'some', 'plain', 'some', 'swag', 'pleat')):
        q0, q1 = (p[int(np.clip(round((.2 + 2.0 * k + o) / .1), 0, len(p) - 1))] - back * .31 for o in (0, 1.975)); covers.append(panel_cover(q0, q1, -back, min(b.h(q0), b.h(q1)) - .03, .80 + rng.normal(0, .012), .60, rng, kind, k % 4))
        if 0 and kind == 'swag': c = (q0 + q1) / 2 + back * .25; covers.append(soft_block([c[0], b.h(q0) + .90, c[1]], [1.1, .13, .42], yaw_of(d) + 4, rng, hard=3, sag=.10))
    b.put('1WALL_EAST_COVERS', covers, 'CLOTH_ORANGE'); b.shrubs.append((225.2, 16.9, 7.0, 2.3, 'mix')); b.shrubs.append((226.6, 17.6, 5.2, 1.7, 'mix'))      # big tree beside the timing tower: two onboard frames and the aerial photo
    dark = []
    for k in range(9): c = pts[0] + d * (1.7 + k * .74) + back * rng.uniform(-.10, .50); (heap if rng.random() < .62 else dark).append(soft_block([c[0], b.h(c) - .04 + rng.choice([0, .12, .30]), c[1]], [rng.uniform(1.1, 1.6), rng.uniform(.13, .20), rng.uniform(.72, .95)], yaw_of(d) + rng.normal(0, 30), rng, hard=14, sag=.028, lean=rng.normal(0, 15), roll=rng.normal(0, 17)))      # mats and boards thrown together, frames st 844-860
    c = pts[0] + d * .62 + back * .1; dark.append(soft_block([c[0], b.h(c) - .05, c[1]], [.52, .84, .70], yaw_of(d) + 4, rng, hard=13, sag=.02)); c = pts[0] + d * 1.55 + back * .18; heap.append(soft_block([c[0], b.h(c) - .02, c[1]], [1.25, .62, .16], yaw_of(d) + 9, rng, hard=14, sag=.03, lean=16)); b.put('1WALL_EAST_HEAP_DARK', dark, 'TARP_RUST_DARK'); ph = rng.uniform(0, 6)
    l, r = pts[0] + d * 1.75 - back * .30, pts[0] + d * .55 - back * .34; l, r = (l, r) if np.array([-(r - l)[1], (r - l)[0]]) @ back < 0 else (r, l); y0 = b.h(l); green.append(cloth(l, r, lambda u: y0 + .56 + .16 * np.sin(u * 7 + ph) + .07 * np.sin(u * 17), lambda u: y0 + .02 + .12 * np.abs(np.sin(u * 5 + ph)), rng, bulge=.17)); c = pts[0] + d * 1.2 - back * .1; green.append(soft_block([c[0], b.h(c) + .42, c[1]], [1.0, .30, .6], yaw_of(d) + 14, rng, hard=2.3, sag=.15)); b.put('EAST_HEAP_GREEN', green, 'TARP_GREEN')
    b.put('1WALL_EAST_HEAP', heap, 'TARP_RUST'); c = pts[0] + d * 7.6 + back * .2; b.put('1WALL_EAST_HEAP_WHITE', [soft_block([c[0], b.h(c) - .05, c[1]], [1.7, .34, .8], yaw_of(d) + 6, rng, hard=5, sag=.05)], 'TARP_WHITE')
    cones, feet = [], []
    for c in CONES:
        h = float(b.elev.road_height(np.array(c)[None])[0]); a = np.arange(14) * math.tau / 13; P, UV = [], []
        for r, y, v in ((.155, .03, 1.0), (.035, .70, 0.0)): P.append(np.column_stack((c[0] + r * np.cos(a), np.full(14, h + y), c[1] + r * np.sin(a)))); UV.append(np.column_stack((a / 6.283, np.full(14, v))))
        i = np.arange(13); T = np.vstack((np.column_stack((i, i + 14, i + 1)), np.column_stack((i + 1, i + 14, i + 15)))); cones.append((np.vstack(P), T, np.vstack(UV))); feet.append(b.box([c[0], h + .018, c[1]], [.38, .036, .38], 20))
    b.put('CONES', cones, 'CONE_RED'); b.put('CONE_FEET', feet, 'CONE_RED')


def pit_mouth(b):
    """Low cushions behind the line, two green covers, dark stack at the tip, old tyres, logs and white bags across the end."""
    rng = b.rng; out = {}; add = lambda mat, *a, **k: out.setdefault(mat, []).append(soft_block(*a, **k)); q, t = b.path(MOUTH_CUSHIONS, .74)
    for i, (c, d) in enumerate(zip(q, t)): add(('CLOTH_CREAM', 'TARP_ORANGE', 'CLOTH_CREAM', 'TARP_TEAL', 'CLOTH_CREAM')[i % 5], [c[0], b.h(c) - .03, c[1]], [.72, .37 + rng.normal(0, .02), .50], yaw_of(d) + rng.normal(0, 3), rng, hard=5, sag=.045)
    for i in (1, 3, 4):
        if i < len(q): c, d = q[i], t[i]; add('SHED_DARK', [c[0], b.h(c) + .32, c[1]], [.95, .10, .34], yaw_of(d) + rng.normal(0, 5), rng, hard=6, sag=.03)
    for k, (a, c, hh, w) in enumerate(MOUTH_GREEN):
        a, c = np.array(a), np.array(c); m = (a + c) / 2; d = c - a; add('TARP_GREEN', [m[0], b.h(m) - .04, m[1]], [np.linalg.norm(d), hh, w], yaw_of(d), rng, hard=10 if k == 0 else 7, sag=.02 + .02 * k)
        if k: add('TARP_WHITE', [m[0], b.h(m) + hh - .07, m[1]], [np.linalg.norm(d) * .92, .08, w * .8], yaw_of(d) + 3, rng, hard=5, sag=.04); add('SHED_DARK', [a[0] + d[0] * .32, b.h(m) + hh, a[1] + d[1] * .32], [.62, .15, .5], yaw_of(d) - 12, rng, hard=5, sag=.05)
    for x, z, l, hh, mat in ((135.55, 8.25, .8, .46, 'POST_DARK'), (134.75, 7.75, .7, .34, 'PALLET'), (134.2, 7.3, .5, .26, 'POST_DARK')): add(mat, [x, b.h((x, z)) - .03, z], [l, hh, .5], rng.uniform(20, 60), rng, hard=5, sag=.06)
    q, t = b.path(MOUTH_RUBBLE, .52); tyres = []
    for c, d in zip(q, t):
        r = rng.random(); c = c + np.array([d[1], -d[0]]) * rng.uniform(-.45, .25); h = b.h(c); yaw = yaw_of(d) + rng.normal(0, 22)
        if 149.6 < c[0] < 151.9 and r < .75: add('CLOTH_BAG', [c[0], h - .04, c[1]], [rng.uniform(.6, .95), rng.uniform(.26, .42), rng.uniform(.45, .6)], yaw, rng, hard=3.2, sag=.07, lean=rng.normal(0, 8), roll=rng.normal(0, 8))
        elif r < .42: tyres.append(c)
        elif r < .74: add('POST_DARK', [c[0], h - .04, c[1]], [rng.uniform(.9, 1.7), rng.uniform(.18, .30), rng.uniform(.18, .30)], yaw, rng, hard=3, sag=.05, lean=rng.normal(0, 5), roll=rng.normal(0, 8))
        elif r < .84: add('PALLET', [c[0], h - .04, c[1]], [rng.uniform(.6, 1.1), rng.uniform(.14, .32), .6], yaw, rng, hard=6, sag=.03, lean=rng.normal(0, 9))
        else: add('SOIL_CLOD', [c[0], h - .06, c[1]], [rng.uniform(.6, 1.2), rng.uniform(.18, .34), .7], yaw, rng, hard=2.6, sag=.08)
    for mat, l in out.items(): b.put('1WALL_MOUTH_' + mat, l, mat)
    P = []
    for c in tyres:
        for k in range(int(rng.integers(1, 3))): p, t_ = b.tyre([0, 0, 0], .215, outer=.32, inner=.19); R = rotation(rng.uniform(0, 360), *rng.normal(0, 9, 2)); P.append((p @ R.T + [c[0] + rng.normal(0, .08), b.h(c) - .03 + k * .21, c[1] + rng.normal(0, .08)], t_))
    b.put('1WALL_MOUTH_TYRES', P, 'TYRE_DARK')
    for k in range(26):                                                     # growth that has taken over the rubble
        s_ = rng.random(); i = min(int(s_ * (len(q) - 1)), len(q) - 1); c = q[i] + np.array([0, rng.uniform(.8, 3.6)]); b.shrubs.append((c[0], c[1], rng.uniform(.8, 2.2), rng.uniform(.6, 1.1), rng.choice(['mix', 'green', 'dark'])))


def south_side(b):
    """Prefab hut on the bank, white cubes on the filled ground behind it, heap of pallets and tyres, pit exit wall and tower, sheds."""
    box = b.box; rng = b.rng; x0, x1 = CABIN['x']; z0, z1 = CABIN['z']; H = CABIN['height']; base = float(np.mean([b.h((x0, z0)), b.h((x1, z0)), b.h(((x0 + x1) / 2, z0))])) + .15; cx, cz = (x0 + x1) / 2, (z0 + z1) / 2; b.put('1WALL_HUT', [box([cx, base + H / 2 - .1, cz], [x1 - x0, H + .2, z1 - z0])], 'PREFAB_WHITE'); b.put('HUT_ROOF', [box([cx, base + H + .05, cz], [x1 - x0 + .3, .12, z1 - z0 + .4])], 'RAIL_GALV'); glass, frames = [], []
    for x, w in ((92.2, 1.2), (89.2, 1.45), (85.75, 1.45)):
        for side in (z0 - .02, z1 + .02): glass.append(box([x, base + 1.45, side], [w, .95, .03])); frames += [box([x + e * w / 2, base + 1.45, side], [.07, 1.05, .07]) for e in (-1, 0, 1)] + [box([x, base + 1.45 + e * .5, side], [w + .07, .07, .07]) for e in (-1, 1)]
    for x in np.arange(-46, 67, .92):                   # long red-leaved hedge on the crest of the bank, 3-4 m high (st 84, 116, 604)
        if 20 < x < 29 or rng.random() < .06: continue
        b.shrubs.append((x + rng.normal(0, .2), 22.0 + rng.normal(0, .3), rng.uniform(2.1, 3.1) if x < 30 else 10.1 - b.h((x, 22.0)) + rng.uniform(-.45, .35), rng.uniform(1.0, 1.5), 'crest'))
    glass.append(box([83.3, base + 1.35, z0 - .02], [.85, 1.1, .03])); frames += [box([83.3 + e * .5, base + 1.0, z0 - .02], [.07, 2.0, .07]) for e in (-1, 1)]; glass.append(box([x1 + .02, base + 1.5, z0 + .9], [.03, .95, .95])); frames += [box([x1 + .02, base + 1.5, z0 + .9 + e * .48], [.06, 1.02, .06]) for e in (-1, 0, 1)] + [box([x1 + .02, base + 1.5 + e * .48, z0 + .9], [.06, .06, 1.0]) for e in (-1, 1)]; b.put('HUT_GLASS', glass, 'FINAL_WINDOW'); b.put('HUT_FRAMES', frames, 'RAIL_GALV')
    cubes = []

    def cube(cx, cz, sx, sy, sz, yaw=0, teeth=True, y0=None):
        h = (b.h((cx, cz)) if y0 is None else y0) - .15; cubes.append(box([cx, h + sy / 2, cz], [sx, sy, sz], yaw)); a = math.radians(yaw); u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        if teeth and False:
            for sgn in (-1, 1):
                for t in np.arange(-sx / 2 + .25, sx / 2, .9): q = np.array([cx, cz]) + u * t + v * sgn * (sz / 2 - .2); cubes.append(box([q[0], h + sy + .15, q[1]], [.42, .30, .36], yaw))
    for cx, cz, sx, top, sz, yaw in ((123.2, 25.8, 6.0, 8.8, 3.0, 10), (119.4, 28.8, 5.6, 7.7, 3.0, 8), (113.6, 28.6, 3.6, 7.9, 3.2, 0), (106.2, 28.8, 9.6, 8.7, 3.6, 0), (94.6, 29.5, 8.0, 8.1, 3.4, 0), (85.2, 30.0, 7.4, 7.5, 3.4, 0), (133.4, 28.8, 9.6, 7.3, 3.2, -3), (145.6, 28.0, 9.2, 6.1, 3.2, 0), (156.6, 28.2, 9.0, 6.0, 3.2, 2)): cube(cx, cz, sx, top - b.h((cx, cz)) + .15, sz, yaw)
    b.put('1WALL_CUBES', cubes, 'CUBE_WHITE')
    b.shrubs += [(171.0, 12.6, 3.3, 1.45, 'green'), (167.2, 12.3, 3.4, 1.5, 'green'), (169.0, 14.0, 2.7, 1.2, 'dark'), (131.5, 19.0, 3.2, 1.9, 'green'), (135.0, 18.4, 2.4, 1.6, 'mix')]
    pit_mouth(b)
    # open sheds south of the pit exit (positions from the aerial photo); the two western ones are built in pit_area.pit_sheds
    for name, x0, x1, z0, z1, H, mat in (('EAST_SHED', 234.4, 254.4, 6.4, 10.2, 2.9, 'ROOF_WHITE'), ('LEAN_TO', 226.4, 233.1, 10.2, 12.1, 2.8, 'ROOF_GREY'), ('TEAL_SHED', 236.0, 254.4, 11.3, 16.5, 3.0, 'ROOF_TEAL')):      # outlines from the official photo from straight above, 2026
        h = b.h(((x0 + x1) / 2, (z0 + z1) / 2)); b.put('1WALL_' + name + '_BACK', [box([(x0 + x1) / 2, h + H / 2, z1], [x1 - x0, H, .12])], 'SHED_DARK'); b.put(name + '_ROOF', [box([(x0 + x1) / 2, h + H + .08, (z0 + z1) / 2], [x1 - x0 + .8, .14, z1 - z0 + 1.0])], mat); b.put('1WALL_' + name + '_POSTS', [box([x, h + H / 2, z0], [.12, H, .12]) for x in np.arange(x0 + .1, x1 + .1, (x1 - x0 - .2) / max(2, round((x1 - x0) / 3.6)))], 'STEEL')
    for xz, a, c, k in (((210.6, 6.7), -92, 'CAR_RED', 'saloon'), ((213.4, 6.8), -88, 'CAR_BLACK', 'saloon'), ((216.6, 6.7), -90, 'CAR_BLUE', 'van'), ((219.8, 6.8), -91, 'CAR_BLACK', 'hatch'), ((223.0, 6.7), -89, 'CAR_WHITE', 'saloon'), ((207.6, 6.3), -80, 'CAR_KHAKI', 'jeep'), ((235.6, 7.9), -90, 'CAR_SILVER', 'saloon'), ((239.0, 7.9), -91, 'CAR_WHITE', 'van'), ((245.2, 7.8), -89, 'CAR_BLACK', 'saloon'), ((248.6, 7.9), -90, 'CAR_RED', 'hatch'),
                          ((243.0, -24.6), 41, 'CAR_WHITE', 'saloon'), ((246.3, -27.7), 40, 'CAR_BLACK', 'saloon'), ((249.0, -30.4), 42, 'CAR_WHITE', 'hatch'), ((238.4, -18.8), 41, 'CAR_SILVER', 'saloon'), ((257.6, -39.8), 41, 'CAR_BLUE', 'saloon'), ((254.7, -36.8), 40, 'CAR_WHITE', 'van')):
        b.car(xz, a, c, k)


def soil_banks(b):
    """Loose clods on the heaps of bare earth (the heaps themselves are part of the ground, geometry.RIDGES)."""
    rng = b.rng; gold = (1 + 5 ** .5) / 2; V = np.array([[-1, gold, 0], [1, gold, 0], [-1, -gold, 0], [1, -gold, 0], [0, -1, gold], [0, 1, gold], [0, -1, -gold], [0, 1, -gold], [gold, 0, -1], [gold, 0, 1], [-gold, 0, -1], [-gold, 0, 1]]) / math.sqrt(1 + gold ** 2)
    F = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    for r, line in b.g.RIDGES:
        if not r.get('soil'): continue
        parts = []; n = int(line.length * r['reach_m'] * 2 * 2.6 * r.get('clods_per_m2', 4.5) * (.45 if 'exit' in r['name'] else .6)); s = rng.uniform(-r['reach_m'] * .6, line.length + r['reach_m'] * .6, n); q = np.clip(rng.normal(0, .42, n), -1, 1) * r['reach_m'] * .92
        for a, o in zip(s, q):
            c = np.array(line.interpolate(float(np.clip(a, 0, line.length))).coords[0]); e = np.array(line.interpolate(float(np.clip(a + .3, .3, line.length))).coords[0]) - np.array(line.interpolate(float(np.clip(a + .3, .3, line.length)) - .3).coords[0]); e /= np.linalg.norm(e); c = c + e * (a - np.clip(a, 0, line.length)) + np.array([-e[1], e[0]]) * o
            if b.g.ALL_PAVED.distance(Point(c)) < .5: continue
            w = min(.12, .022 + rng.exponential(.022)); X = V * (w * rng.uniform(.62, 1.3, (12, 1))) * [1, rng.uniform(.40, .70), 1]; parts.append((X @ rotation(rng.uniform(0, 360)).T + [c[0], b.h(c) + w * .16, c[1]], F))
        p, t = b.merge(parts); b.add_mesh('CLODS_' + r['name'], p, t, 'SOIL_CLOD', cast_shadows=False, lod_out=90.0)


def bank_growth(b):
    """The bank left of the home straight (frames st 20-140, heights from lines of sight, 26 Dec 2026): closed growth from behind the strip of grass up to the red crest, one big thicket after the hut, bushes with red tips behind it."""
    rng = np.random.default_rng(88); X0, X1 = CABIN['x']; Z0, Z1 = CABIN['z']
    cells = [[x, z] for x in np.arange(79.6, 95.6, .4) for z in np.arange(10.7, 12.9, .3)]; b.put('HUT_GROUND', [(np.array([[x + i * .4, b.h((x + i * .4, z + k * .3)) + .035, z + k * .3] for i, k in ((0, 0), (1, 0), (1, 1), (0, 1))]), np.array([[0, 2, 1], [0, 3, 2]])) for x, z in cells], 'GRAVEL')      # pale trodden earth in front of the hut (frames st 20-44)
    def one(x, z, h, w, pal):
        if not (X0 - w - .3 < x < X1 + w + .3 and Z0 - w - .9 < z < Z1 + w + .2): b.shrubs.append((x, z, h, w, pal))
    from shapely import distance, points
    for x in np.arange(-46, 67, 1.45):                   # strip of grass 2.4 m wide, then knee to chest high growth, single bigger bushes: the red crest stays in view
        for z in np.arange(6.4, 20.6, 1.4):
            q = np.array([x, z]) + rng.normal(0, .38, 2); e = float(distance(b.g.ALL_PAVED, points([q]))[0]); wave = .5 + .5 * np.sin(q[0] / 4.7 + 1.3 * np.sin(q[1] / 3.1)) * np.cos(q[1] / 2.9 + q[0] / 11); big = rng.random() < .05 and e > 5
            w = rng.uniform(1.3, 1.7) if big else rng.uniform(.75, 1.15); room = e - w - 2.1
            if room < 0 or rng.random() > (.8 if big else .07 + .10 * wave): continue
            one(q[0], q[1], rng.uniform(1.9, 2.7) if big else min(.50 + .42 * room, .85 + .75 * wave) * rng.uniform(.8, 1.15), w, rng.choice(['green', 'dark'] if big else ['green', 'mix', 'light', 'dark'], p=[.5, .5] if big else [.32, .34, .16, .18]))
    for x in np.arange(68, 78, 1.9):
        for z in np.arange(9.6, 21, 1.9): k = np.clip((z - 7.5) / 8, 0, 1) * np.clip((79.5 - x) / 5, .55, 1); one(x + rng.normal(0, .35), z + rng.normal(0, .35), (2.0 + 2.9 * k) * rng.uniform(.86, 1.08), rng.uniform(1.5, 2.2), rng.choice(['green', 'dark'], p=[.4, .6]))
    for x in np.arange(78, 108, 1.8):
        for z in (17.8, 19.6, 21.2): one(x + rng.normal(0, .4), z + rng.normal(0, .3), rng.uniform(2.6, 4.4) * np.clip((110 - x) / 12, .5, 1), rng.uniform(1.2, 1.8), rng.choice(['crest', 'green', 'dark'], p=[.45, .30, .25]))


def build(g, elev, add_mesh, box_mesh, merge_parts, tyre_mesh):
    b = Builder(g, elev, add_mesh, box_mesh, merge_parts, tyre_mesh); screens(b); platform(b); island4(b); upper_boards(b); east_straight(b); south_side(b); pit_area.build(b); soil_banks(b)
    for c, l in b.parked.items(): b.put('1WALL_PARKED_' + c, l, c)
    bank_growth(b); return b.shrubs
