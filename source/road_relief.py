"""Heights of the road measured from the onboard video of 2026 where the 1 m lidar model cannot show them (steps, kerbs behind the white line, edges). 2026-12-25

road_relief.json: list of areas. Each has a reference line (world x, z), stations s (m along it), distances t (m to its left, negative = right) and a table dh[s][t] (m) on top of the smooth
surface; `fade` = metres over which the table runs out at (start, end, right side, left side). `step`: line t_step(s) where the table jumps; `inner` and `outer` are then two tables
and the step face is `face_m` wide. Heights are medians of seven laps, spread about 1-2 cm."""
from pathlib import Path
import json
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree
FILE = Path(__file__).with_name('road_relief.json')


def smooth(x): c = np.clip(x, 0, 1); return c * c * (3 - 2 * c)


class Area:
    def __init__(self, d):
        self.d = d; P = np.asarray(d['line'], float); s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; n = max(2, int(s[-1] / .1) + 1); u = np.linspace(0, s[-1], n)
        self.P = np.column_stack([np.interp(u, s, P[:, i]) for i in (0, 1)]); self.u = u; T = np.gradient(self.P, axis=0); k = np.ones(9) / 9; T = np.column_stack([np.convolve(np.pad(T[:, i], 4, 'edge'), k, 'valid') for i in (0, 1)]); T /= np.linalg.norm(T, axis=1)[:, None]
        self.N = np.column_stack((T[:, 1], -T[:, 0])); self.tree = cKDTree(self.P); self.s = np.asarray(d['s'], float); self.t = np.asarray(d['t'], float); self.f = {k: RegularGridInterpolator((self.s, self.t), np.asarray(d[k], float), bounds_error=False, fill_value=None) for k in ('dh', 'inner', 'outer') if k in d}
        self.box = np.r_[self.P.min(0), self.P.max(0)] + np.array([-1, -1, 1, 1]) * (abs(self.t).max() + 1)

    def st(self, xz):
        d, i = self.tree.query(xz); T = np.column_stack((-self.N[i, 1], self.N[i, 0])); r = xz - self.P[i]; return self.u[i] + (r * T).sum(1), (r * self.N[i]).sum(1)

    def step_at(self, s): return np.interp(s, self.d['step']['s'], self.d['step']['t'])

    def table(self, xz):
        """rows inside the area, weight 0..1 (runs out at the borders) and the measured height above the smooth surface"""
        b = self.box; k = np.flatnonzero((xz[:, 0] > b[0]) & (xz[:, 1] > b[1]) & (xz[:, 0] < b[2]) & (xz[:, 1] < b[3]))
        if not len(k): return k, np.zeros(0), np.zeros(0)
        s, t = self.st(xz[k]); a, e, r, l = self.d['fade']; ok = (s > self.s[0]) & (s < self.s[-1]) & (t > self.t[0]) & (t < self.t[-1]); k, s, t = k[ok], s[ok], t[ok]; q = np.column_stack((s, t))
        if 'step' in self.d: w = np.clip((t - self.step_at(s)) / self.d['face_m'], 0, 1); h = self.f['inner'](q) * (1 - w) + self.f['outer'](q) * w
        else: h = self.f['dh'](q)
        f = lambda x, m: smooth(x / m) if m else np.ones(len(x))
        return k, f(s - self.s[0], a) * f(self.s[-1] - s, e) * f(t - self.t[0], r) * f(self.t[-1] - t, l), h

    def height(self, xz): out = np.zeros(len(xz)); k, w, h = self.table(xz); out[k] = w * h; return out

    def offset_line(self, t, s0=None, s1=None, step=.25):
        """world line at the distance t(s) from the reference line"""
        a, b = (self.s[0] if s0 is None else s0), (self.s[-1] if s1 is None else s1); s = np.linspace(a, b, max(2, int(np.ceil((b - a) / step)) + 1)); i = np.clip(np.searchsorted(self.u, s), 0, len(self.u) - 1); return self.P[i] + self.N[i] * np.broadcast_to(t(s) if callable(t) else t, s.shape)[:, None]

    def step_polygon(self, out=3.6):
        """ground beyond the step: its inner border is the upper edge of the step"""
        if 'step' not in self.d: return None
        a, b = self.d['step']['s'][0], self.d['step']['s'][-1]; return np.vstack((self.offset_line(self.step_at, a, b), self.offset_line(lambda s: self.step_at(s) + out, a, b, 1.0)[::-1]))

    def lines(self, step=.25):
        """edges of the step face as world lines (to be kept as edges in the mesh)"""
        if 'step' not in self.d: return []
        a, b = self.d['step']['s'][0], self.d['step']['s'][-1]; return [self.offset_line(lambda s: self.step_at(s) + o, a, b, step) for o in (0, self.d['face_m'])]


class Relief:
    def __init__(self, elev=None): self.areas = [Area(d) for d in json.loads(FILE.read_text(encoding='utf-8'))['areas']] if FILE.exists() else []

    def road(self, xz):
        xz = np.atleast_2d(np.asarray(xz, float)); return sum((a.height(xz) for a in self.areas), np.zeros(len(xz)))

    def extra(self, xz):
        """smooth corrections of the road level (areas marked `extra`): the ground beside the asphalt goes with them"""
        xz = np.atleast_2d(np.asarray(xz, float)); return sum((a.height(xz) for a in self.areas if a.d.get('extra')), np.zeros(len(xz)))

    def ground(self, xz):
        """weight and height for the ground beside the asphalt: measured heights count fully inside an area and run out at its border"""
        xz = np.atleast_2d(np.asarray(xz, float)); W, H = np.zeros(len(xz)), np.zeros(len(xz))
        for a in (q for q in self.areas if not q.d.get('extra')): k, w, h = a.table(xz); m = w > W[k]; W[k[m]] = w[m]; H[k[m]] = h[m]
        return W, H

    def lines(self): return [q for a in self.areas for q in a.lines()]
