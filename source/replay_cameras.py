"""Trackside cameras for replays (data/cameras.ini) and the names of the lap sections (data/sections.ini). 2026-12-26

Until now one camera stood for the whole lap. Ten places: at the end of each straight the cars come towards the camera, in each
corner the camera stands inside and turns with them. Zoom from the distance: about nine metres of height fill the picture.

The places are given in metres of the lap (0 = on the main straight), the game counts from the timing line under the gate (st 990) along the AI line: spline() converts.
"""
import json
import math
import numpy as np

# name, from, to (metres of the lap), world x, z, height above the ground
CAMERAS = [
    ('Start and finish', None, 1075.9, 121.0, 9.5, 5.5), ('End of the main straight', 0, 146, -57.5, 4.5, 3.4), ('Corner 1', 146, 262, -4.0, -17.0, 2.8), ('Back straight', 262, 424, 208.0, -37.0, 3.4), ('Corner 2', 424, 526, 162.0, -43.0, 2.6),
    ('Middle straight', 526, 645, 9.0, -61.0, 3.4), ('Corner 3', 645, 737, 53.0, -72.0, 2.8), ('S bend', 737, 802, 133.0, -101.0, 3.0), ('East straight', 802, 908, 256.0, -101.0, 3.2), ('Final corner', 908, None, 214.0, -62.0, 2.8)]
SECTIONS = [('Main straight', None, 150), ('Corner 1', 150, 262), ('Back straight', 262, 440), ('Corner 2', 440, 526), ('Middle straight', 526, 636), ('Corner 3', 636, 705), ('S bend', 705, 826), ('East straight', 826, 902), ('Final corner', 902, None)]      # None = timing line


def spline(g):
    """station of the timing line, function from metres of the lap to the position 0..1 on the AI line"""
    xz = np.asarray(json.loads((g.SOURCE / 'driven_line_2026.json').read_text(encoding='utf-8'))['xz'], float); t0 = g.to_world([g.TRACE['timing_pixels'][0]])[0]; C = np.asarray(g.CENTER); S = np.asarray(g.STATIONS)
    xz = np.roll(xz, -int(np.argmin(np.linalg.norm(xz - t0, axis=1))), axis=0); d = np.linalg.norm(np.diff(np.vstack((xz, xz[:1])), axis=0), axis=1); s = np.r_[0, np.cumsum(d)[:-1]] / d.sum()
    return float(S[np.argmin(np.linalg.norm(C - t0, axis=1))]), lambda st: float(s[np.argmin(np.linalg.norm(xz - C[np.argmin(np.abs(S - st % float(g.LENGTH)))], axis=1))])


def cameras(g, elev):
    out = ['[HEADER]', 'VERSION=3', f'CAMERA_COUNT={len(CAMERAS)}', 'SET_NAME=Trackside', '']; start, at = spline(g)
    for i, (name, a, b, x, z, h) in enumerate(CAMERAS):
        s0, s1 = 0. if i == 0 else s1, 1. if b is None else at(b); assert s0 < s1, (name, s0, s1); a = start if a is None else a; b = start if b is None else b; k = (g.STATIONS >= a) & (g.STATIONS <= b); p = g.CENTER[k]; y = float(elev.ground_height(np.array([[x, z]]))[0]) + h; r = elev.road_height(p); d = np.sqrt((p[:, 0] - x) ** 2 + (p[:, 1] - z) ** 2 + (r - y) ** 2)
        aim = np.array([p[:, 0].mean() - x, r.mean() + .6 - y, p[:, 1].mean() - z]); aim /= np.linalg.norm(aim); fov = lambda q: math.degrees(2 * math.atan(4.5 / q)); lo, hi = max(fov(d.max()), 3.0), min(fov(d.min()), 34.0)
        out += [f'[CAMERA_{i}]', f'NAME={name}', f'POSITION={x:.3f},{y:.3f},{z:.3f}', 'FORWARD=%.5f,%.5f,%.5f' % tuple(aim), 'UP=0,1,0', f'MIN_FOV={lo:.2f}', f'MAX_FOV={hi:.2f}', f'IN_POINT={s0:.5f}', f'OUT_POINT={s1:.5f}', 'SHADOW_SPLIT0=30', 'SHADOW_SPLIT1=100', 'SHADOW_SPLIT2=380', 'NEAR_PLANE=0.2', 'FAR_PLANE=35000',
                'MIN_EXPOSURE=0.2', 'MAX_EXPOSURE=0.45', 'DOF_FACTOR=0', 'DOF_RANGE=250', 'DOF_FOCUS=20', 'DOF_MANUAL=0', 'SPLINE=', 'SPLINE_ROTATION=0', 'FOV_GAMMA=0.5', 'SPLINE_ANIMATION_LENGTH=10', 'IS_FIXED=0', '']
    return '\n'.join(out)


def sections(g):
    at = spline(g)[1]; return '\n'.join(f'[SECTION_{i}]\nIN={0 if a is None else at(a):.4f}\nOUT={1 if b is None else at(b):.4f}\nTEXT={n}\n' for i, (n, a, b) in enumerate(SECTIONS))


if __name__ == '__main__':
    import geometry as g
    print(cameras(g, g.Elevation())); print(sections(g))
