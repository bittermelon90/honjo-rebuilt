"""surroundings.py : what lies round the course, from the official aerial photos of 2026 (numbers only: surroundings_2026.json): white stacks and the solar field on the plain south of the main straight, grey shed, black heap, parking bays of the paddock"""
import json, math
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
J = json.loads((Path(__file__).parent / 'surroundings_2026.json').read_text(encoding='utf-8'))


def textures(folder, material):
    rng = np.random.default_rng(251); n = 512; y, x = np.mgrid[0:n, 0:n] / n; w = lambda s: gaussian_filter(rng.normal(0, 1, (n, n)), s, mode='wrap') * s * 3.5
    # stacks: columns 1.1 m wide, layers 1.1 m high (texture = 4.4 m x 4.4 m), dirt running down
    col, row = (x * 4) % 1, (y * 4) % 1; t = 1 - .34 * np.exp(-(np.minimum(col, 1 - col) / .035) ** 2) - .30 * np.exp(-(np.minimum(row, 1 - row) / .03) ** 2) - .05 * np.abs(col - .5) + .025 * w(3) + .03 * gaussian_filter(rng.normal(0, 1, (n, n)), (26, 2), mode='wrap') * 14
    Image.fromarray((np.array([214, 217, 220]) * t[..., None]).clip(0, 255).astype('u1')).save(folder / 'stack.png'); material('STACK_WHITE', (205, 208, 211), 'stack.png', .02)
    # solar tables: modules 1 m wide with light frames, dark blue
    fr = (np.minimum((x * 4) % 1, 1 - (x * 4) % 1) < .025) | (np.minimum((y * 2) % 1, 1 - (y * 2) % 1) < .02); c = np.where(fr[..., None], np.array([120, 126, 134]), np.array([26, 32, 48]) * (1 + .05 * w(20)[..., None])); Image.fromarray(c.clip(0, 255).astype('u1')).save(folder / 'solar.png'); material('SOLAR_PANEL', (34, 40, 56), 'solar.png', .35)


def build(g, elev, add_mesh, box_mesh, merge_parts, paved_height=None):
    H = lambda x, z: float(elev.ground_height(np.array([[x, z]]))[0]); rng = np.random.default_rng(77); out = {}
    # white stacks: sub-stacks about 4.4 m wide with a narrow gap, tops 5.5 m above the ground; the row along the bank (x > 80, z < 34) was measured in the May frames (props.py)
    P, T, U, k = [], [], [], 0
    for x0, x1, z0, z1 in J['stacks']:
        if x0 > 80 and z0 < 34: continue
        n = max(1, round((x1 - x0) / 4.4)); base = min(H(x, z) for x in (x0, x1) for z in (z0, z1)) - .3; top = np.mean([H(x, z) for x in (x0, x1) for z in (z0, z1)]) + J['stack_height']
        for i in range(n):
            a, b = x0 + (x1 - x0) * i / n + .1, x0 + (x1 - x0) * (i + 1) / n - .1; h = top - (1.1 if rng.random() < .16 else 0) + rng.uniform(-.12, .12); q0, q1 = z0 + rng.uniform(0, .5), z1 - rng.uniform(0, .5)
            for f in (((a, q0), (b, q0)), ((b, q0), (b, q1)), ((b, q1), (a, q1)), ((a, q1), (a, q0))):
                (xa, za), (xb, zb) = f; L = math.hypot(xb - xa, zb - za) / 4.4; P += [(xa, base, za), (xb, base, zb), (xb, h, zb), (xa, h, za)]; U += [(0, (h - base) / 4.4), (L, (h - base) / 4.4), (L, 0), (0, 0)]; T += [(k, k + 2, k + 1), (k, k + 3, k + 2), (k, k + 1, k + 2), (k, k + 2, k + 3)][:2]; k += 4
            P += [(a, h, q0), (b, h, q0), (b, h, q1), (a, h, q1)]; U += [(0, 0), ((b - a) / 4.4, 0), ((b - a) / 4.4, (q1 - q0) / 4.4), (0, (q1 - q0) / 4.4)]; T += [(k, k + 2, k + 1), (k, k + 3, k + 2)]; k += 4
    P, T, U = np.array(P, float), np.array(T), np.array(U, float); nrm = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); mid = P[T].mean(1); out['stacks'] = len(T) // 10; N = np.zeros_like(P); np.add.at(N, T.ravel(), np.repeat(nrm, 3, 0)); N /= np.linalg.norm(N, axis=1)[:, None]
    add_mesh('STACKS_WHITE', P, T, 'STACK_WHITE', U, normals=N)
    # solar field: one long table per row and block, tilted to the south
    S = J['solar']; P, T, U, k = [], [], [], 0
    for z in np.arange(S['z0'], S['z1'], S['pitch']):
        if S['gap'][0] < z < S['gap'][1]: continue
        for x0, x1 in S['blocks']:
            X = np.arange(x0, x1 + 11.9, 12.).clip(None, x1); zz = z + S['slope'] * (X - S['x_ref']); y = np.array([H(a, b) for a, b in zip(X, zz)])
            for i in range(len(X) - 1):
                if X[i + 1] - X[i] < .5: continue
                P += [(X[i], y[i] + S['high'], zz[i] - S['width'] / 2), (X[i + 1], y[i + 1] + S['high'], zz[i + 1] - S['width'] / 2), (X[i + 1], y[i + 1] + S['low'], zz[i + 1] + S['width'] / 2), (X[i], y[i] + S['low'], zz[i] + S['width'] / 2)]; u0, u1 = X[i] / 4, X[i + 1] / 4; U += [(u0, 0), (u1, 0), (u1, 1), (u0, 1)]; T += [(k, k + 2, k + 1), (k, k + 3, k + 2)]; k += 4
    P, T, U = np.array(P, float), np.array(T), np.array(U, float); nrm = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); N = np.zeros_like(P); np.add.at(N, T.ravel(), np.repeat(nrm, 3, 0)); N /= np.linalg.norm(N, axis=1)[:, None]; add_mesh('SOLAR_TABLES', P, T, 'SOLAR_PANEL', U, normals=N); out['solar_quads'] = len(T) // 2
    return out


def paddock_lines(g):
    """white parking bays of the paddock (world x, z); read from the photo from straight above, pitch 2.53 m"""
    from shapely.geometry import LineString
    u, p, out = np.array([.7716, .6361]), np.array([1.606, -1.948]), []; area = g.PADDOCK.union(g.PITS).buffer(-.15)
    for o, n, length, spine in ((np.array([217.86, -9.0]), 14, 4.9, None), (np.array([230.29, -8.29]), 17, 10.1, (0, 16)), (np.array([248.57, -6.43]), 16, 10.1, (0, 15.3)), (np.array([257.7, -42.6]), 13, 10.1, None)):
        q = [(o + p * k, o + p * k + u * length) for k in range(n)]
        if spine: q.append((o + p * spine[0] + u * 5.05, o + p * spine[1] + u * 5.05))
        for a, b in q:
            c = LineString((a, b)).intersection(area); out += [np.array(s.coords) for s in getattr(c, 'geoms', [c]) if s.length > .8]
    return out
