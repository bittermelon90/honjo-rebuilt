"""CSP settings of the track: 3D grass, rain. Light values are in the KN5 (measured in the game with a colour board, default filter, 3_clear and
7_heavy_clouds, 2026-12-24). Only GRASS_NEAR gets a brighter value under CSP: the 3D blades show about .7 of the colour of the ground below them.
"""
from pathlib import Path

VERSION = '1.0.1'
CSP_AMBIENT = 0.15
CSP_DIFFUSE = 0.2166667


def write_csp_config(path, materials):
    names = ', '.join(m['name'] for m in materials)
    text = f'''[ABOUT]
AUTHOR=bittermelon90
VERSION={VERSION}
NOTES=Unofficial. Shapes measured from GSI tiles, aerial photos and onboard video; grip is estimated

[LIGHTING]
LIT_MULT=1
SPECULAR_MULT=1

; 3D grass on the near ground (2026-12-24). Clumps: own texture grass_fx.dds (make_grass_fx.py), basic clumps tinted by CSP with the
; colour of the ground below. Layer mask of the ground: R mown grass = A (islands), G weeds = B (banks), B soil and A gravel stay bare.
; Bare earth stays bare through the colour test of CSP (standard main threshold; with -1 grass grew on every heap, 2026-12-26).
[GRASS_FX]
GRASS_MATERIALS=GRASS_NEAR, GRASS_EARS, GRASS_SHORT
OCCLUDING_MATERIALS=ASPHALT, ASPHALT_ROUGH, KERB_PAINT, RING_SOIL, CEMENT
ORIGINAL_GRASS_MATERIALS=
MASK_BLUR=0.4
MASK_MIN_LUMINANCE=-1
MASK_MAX_LUMINANCE=1
SHAPE_SIZE=1.4, 2.6
SHAPE_TIDY=0
SHAPE_CUT=0
TRIM_PERIOD=365
TEXTURE=grass_fx.dds
TEXTURE_GRID=8, 3

; straw, rye grass, sorrel, dock
[GRASS_FX_TEXTURE_GROUP_0]
PIECE_0=1, 1
PIECE_1=2, 1
PIECE_2=5, 1
PIECE_3=1, 2
PIECE_4=2, 2
PIECE_5=5, 2
PIECE_6=7, 1
PIECE_6_CHANCE=0.25
PIECE_7=7, 2
PIECE_7_CHANCE=0.25
PIECE_8=8, 1
PIECE_8_CHANCE=0.2
PIECE_9=8, 2
PIECE_9_CHANCE=0.2

; white grass plumes, fleabane, small yellow flowers
[GRASS_FX_TEXTURE_GROUP_1]
PIECE_0=3, 1
PIECE_1=3, 2
PIECE_2=4, 1
PIECE_3=4, 2
PIECE_4=6, 1
PIECE_4_CHANCE=0.2
PIECE_5=6, 2
PIECE_5_CHANCE=0.2

[GRASS_FX_CONFIGURATION_A]
SHAPE_SIZE=1.2, 2.6
SHAPE_TIDY=0
SHAPE_CUT=0
TRIM_PERIOD=365
TEXTURE_BASE_CHANCE=1
TEXTURE_GROUP_0_CHANCE=0.16
TEXTURE_GROUP_1_CHANCE=0.05

[GRASS_FX_CONFIGURATION_B]
SHAPE_SIZE=2.6, 5.0
SHAPE_TIDY=0
SHAPE_CUT=0
TRIM_PERIOD=365
TEXTURE_BASE_CHANCE=1
TEXTURE_GROUP_0_CHANCE=0.45
TEXTURE_GROUP_1_CHANCE=0.07

; cogon grass in ear left of the middle straight (video st 510-600: the strip is almost white)
[GRASS_FX_TEXTURE_GROUP_2]
PIECE_0=3, 1
PIECE_0_SIZE_MULT=1.25
PIECE_1=3, 2
PIECE_1_SIZE_MULT=1.25
PIECE_2=5, 2
PIECE_2_CHANCE=0.25

[GRASS_FX_CONFIGURATION_C]
SHAPE_SIZE=2.2, 3.6
SHAPE_TIDY=0
SHAPE_CUT=0
TRIM_PERIOD=365
TEXTURE_BASE_CHANCE=1
TEXTURE_GROUP_0_CHANCE=0.06
TEXTURE_GROUP_2_CHANCE=0.62

; short grass around the covers inside the final corner
[GRASS_FX_CONFIGURATION_D]
SHAPE_SIZE=0.8, 1.7
SHAPE_TIDY=0
SHAPE_CUT=0
TRIM_PERIOD=365
TEXTURE_BASE_CHANCE=1
TEXTURE_GROUP_0_CHANCE=0.05
TEXTURE_GROUP_1_CHANCE=0.08

[GRASS_FX_ADJUSTMENT_...]
MATERIALS=GRASS_SHORT
USE_MULTILAYER_MASK=1
MASK_R=D, 4
MASK_G=D, 4
MASK_B=-9
MASK_A=-20

[GRASS_FX_ADJUSTMENT_...]
MATERIALS=GRASS_EARS
USE_MULTILAYER_MASK=1
MASK_R=C, 4
MASK_G=C, 4
MASK_B=-6
MASK_A=-20

[GRASS_FX_ADJUSTMENT_...]
MATERIALS=GRASS_NEAR
USE_MULTILAYER_MASK=1
MASK_R=A, 4
MASK_G=B, 4
MASK_B=-12
MASK_A=-20

[SHADER_REPLACEMENT_0]
ACTIVE=1
MATERIALS=GRASS_NEAR, GRASS_EARS, GRASS_SHORT
PROP_0=ksAmbient, .39
PROP_1=ksDiffuse, .205

; shine of the asphalt toward the sun: the kn5 holds the value for the game without CSP (.08), this one gives the brightness of the
; onboard video under CSP (main straight, st 980: 97-122 near to far)
[SHADER_REPLACEMENT_1]
ACTIVE=1
MATERIALS=ASPHALT, ASPHALT_ROUGH
PROP_0=tarmacSpecularMultiplier, .4

[RAIN_FX]
PUDDLES_MATERIALS=ASPHALT, ASPHALT_ROUGH
SOAKING_MATERIALS=ASPHALT, ASPHALT_ROUGH
SMOOTH_MATERIALS=WHITE_PAINT, KERB_PAINT, LINE_WORN, LINE_OLD
ROUGH_MATERIALS=GRASS_NEAR, GRASS_EARS, GRASS_SHORT, GSI_TERRAIN
'''
    Path(path).write_text(text, encoding='ascii')


if __name__ == '__main__':
    import json
    root = Path(__file__).resolve().parents[1]
    materials = json.loads((root/'source/scene/scene.json').read_text(encoding='utf-8'))['materials']
    write_csp_config(root/'content/tracks/honjo_rebuilt/extension/ext_config.ini', materials)
