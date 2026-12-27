"""Drive-off test of the built model (2026-12-24): walks across the edge of the asphalt every 0.25 m around the whole lap and the pit
lane, from 0.4 m inside to 2 m outside, and measures the top of the drivable meshes of the finished kn5.
Fails on holes (no drivable surface), on steps of more than STEP_M that are not a kerb, and on slopes steeper than 1:1 right at the edge.
usage: validate_edges.py [kn5]"""
import io, json, struct, sys
from pathlib import Path
import numpy as np, shapely
import geometry as g
STEP_M, REACH_M = .04, 17.0
KN5 = Path(sys.argv[1]) if len(sys.argv) > 1 else g.ROOT / 'content/tracks/honjo_rebuilt/honjo_rebuilt.kn5'

def drivable(path):
    f = io.BytesIO(Path(path).read_bytes()); u = lambda: struct.unpack('<I', f.read(4))[0]; s = lambda: f.read(u()).decode('utf8')
    assert f.read(6) == b'sc6969'; u(); u()
    for _ in range(u()): u(); s(); f.seek(u(), 1)
    for _ in range(u()):
        s(); s(); f.seek(6, 1)
        for _ in range(u()): s(); f.seek(40, 1)
        for _ in range(u()): s(); u(); s()
    def node(): k, n, c = u(), s(), u(); assert f.read(1) == b'\x01'; return k, n, c
    k, root, children = node(); f.read(64); out = {}
    for _ in range(children):
        k, name, c = node()
        if k == 1: f.read(64); continue
        f.seek(3, 1); n = u(); v = np.frombuffer(f.read(n * 44), '<f4').reshape(n, 11)[:, :3].astype(float); fa = np.frombuffer(f.read(u() * 2), '<u2').reshape(-1, 3); f.seek(33, 1)
        if name.startswith('1') and 'WALL' not in name: out.setdefault(name, []).append(v[fa])
    return {k: np.concatenate(v) for k, v in out.items()}

def main():
    M = drivable(KN5); names = list(M); T = np.concatenate([M[n] for n in names]); N = np.repeat(np.arange(len(names)), [len(M[n]) for n in names]); kerb = np.array(['KERB' in n or 'SAUSAGE' in n or 'KAMA' in n for n in names])
    A = g.ALL_PAVED; line = shapely.LineString(g.CENTER); D = np.arange(-.4, 2.0001, .05); P0 = []; NR = []
    for q in getattr(A, 'geoms', [A]):
        for r in (q.exterior, *q.interiors):
            L = shapely.LineString(r.coords); s = np.arange(0, L.length, .25); P = shapely.get_coordinates(shapely.line_interpolate_point(L, s)); Q = shapely.get_coordinates(shapely.line_interpolate_point(L, (s + .1) % L.length)); t = Q - P
            t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]; n = np.column_stack([t[:, 1], -t[:, 0]]); n[shapely.contains_xy(A, *(P + n * .05).T)] *= -1; P0.append(P); NR.append(n)
    P0 = np.concatenate(P0); NR = np.concatenate(NR); keep = shapely.distance(line, shapely.points(P0)) < REACH_M; P0, NR = P0[keep], NR[keep]
    X = (P0[:, None] + NR[:, None] * D[None, :, None]).reshape(-1, 2); xz = T[:, :, [0, 2]]; near = shapely.distance(line, shapely.points(xz.mean(1))) < REACH_M + 45; T, xz, N = T[near], xz[near], N[near]
    e1, e2 = xz[:, 1] - xz[:, 0], xz[:, 2] - xz[:, 0]; det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]; ok = np.abs(det) > 1e-9; T, xz, N, e1, e2, det = T[ok], xz[ok], N[ok], e1[ok], e2[ok], det[ok]
    tree = shapely.STRtree(shapely.box(xz[:, :, 0].min(1) - 1e-4, xz[:, :, 1].min(1) - 1e-4, xz[:, :, 0].max(1) + 1e-4, xz[:, :, 1].max(1) + 1e-4)); H = np.full(len(X), -np.inf); K = np.zeros(len(X), bool)
    for i in range(0, len(X), 120000):
        a, b = tree.query(shapely.points(X[i:i + 120000]), predicate='intersects'); a = a + i; w = X[a] - xz[b, 0]; u_ = (w[:, 0] * e2[b, 1] - w[:, 1] * e2[b, 0]) / det[b]; v_ = (e1[b, 0] * w[:, 1] - e1[b, 1] * w[:, 0]) / det[b]
        m = (u_ > -2e-3) & (v_ > -2e-3) & (u_ + v_ < 1 + 2e-3); a, b, u_, v_ = a[m], b[m], u_[m], v_[m]; h = T[b, 0, 1] + u_ * (T[b, 1, 1] - T[b, 0, 1]) + v_ * (T[b, 2, 1] - T[b, 0, 1]); np.maximum.at(H, a, h); K[a[kerb[N[b]]]] = True
    H = H.reshape(len(P0), -1); K = K.reshape(H.shape); hole = ~np.isfinite(H); H[hole] = np.nan; d1 = np.diff(H, axis=1); a1 = np.abs(np.nan_to_num(d1)); pad = np.pad(a1, ((0, 0), (1, 1)))
    jump = np.clip(a1 - np.maximum(pad[:, :-2], pad[:, 2:]), 0, None); steep = np.where((D[:-1] > -.12) & (D[:-1] < .5), a1, 0)      # a jump between two samples 5 cm apart that the slope beside it does not explain; a slope steeper than 1:1 right at the edge
    kn = K.copy()
    for _ in range(3): kn[:, 1:] |= K[:, :-1]; kn[:, :-1] |= K[:, 1:]; K = kn.copy()
    kk = kn[:, 1:] | kn[:, :-1]; jump[kk] = 0; steep[kk] = 0; st = g.STATIONS[np.array([np.hypot(*(g.CENTER - p).T).argmin() for p in P0])]; fails = []; worst = jump.max(1)
    for what, bad, val, arr in (('step', worst > STEP_M, worst, jump), ('steep edge', steep.max(1) > .05, steep.max(1), steep), ('hole', hole.any(1), hole.sum(1) * .05, hole)):
        i = np.flatnonzero(bad)
        if not len(i): continue
        cut = np.flatnonzero((np.diff(i) > 8) | (np.hypot(*np.diff(P0[i], axis=0).T) > 3)) + 1
        for grp in np.split(i, cut): m = grp[len(grp) // 2]; j = grp[val[grp].argmax()]; fails.append(dict(what=what, station_m=round(float(st[m]), 1), at=[round(float(v), 1) for v in P0[m]], length_m=round(len(grp) * .25, 1), worst_m=round(float(val[j]), 3), outside_edge_m=round(float(D[arr[j].argmax()]), 2)))
    fails.sort(key=lambda q: -q['worst_m']); rep = dict(status='FAIL' if fails else 'PASS', kn5=KN5.name, edge_checked_m=round(len(P0) * .25), limit_step_m=STEP_M, largest_step_m=round(float(worst.max()), 3), fails=fails)
    (g.ROOT / 'verification/edge_report.json').write_text(json.dumps(rep, indent=1), encoding='utf-8'); print('edges', rep['status'], '%d m of edge, largest step %.3f m, %d places' % (rep['edge_checked_m'], rep['largest_step_m'], len(fails)))
    for q in fails[:14]: print('  ', q)
    return 0 if not fails else 1

if __name__ == '__main__': sys.exit(main())
