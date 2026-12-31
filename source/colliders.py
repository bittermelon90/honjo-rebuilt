"""colliders.py : invisible upright bands for heaps of low things (2026-12-31).

Pallets, tyres, bags and soil lying about have slanting faces: as colliders they were a ramp, a car that met them head-on at 60 km/h flew 7 m high. For the groups in GROUPS the visible things only show, and one smooth invisible band, as on the tracks that come with
the game, stands round their outline. All other walls collide with their own shape; that is fine since surfaces.ini no longer lists WALL."""
import numpy as np, shapely
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union

GROUPS = ('1WALL_MOUTH_', '1WALL_EAST_HEAP', '1WALL_EAST_COVERS')      # the covers go on from the heap without a gap: one band for both
HEIGHT, BELOW, REACH, PIECE = 1.25, .60, 1.05, 2.4      # top above the ground, foot below it, part of an object that a car body can meet, longest piece (the band follows the slope)
SKIN, BRIDGE, SMOOTH = .02, .85, .04                    # added thickness, half of the widest gap that is closed (a car is 1.5 m wide or more), simplification of the outline


def _parts(p, t):
    """connected pieces of a mesh (equal positions are one corner)"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    _, inv = np.unique(np.round(p, 5), axis=0, return_inverse=True); inv = inv.ravel(); q = inv[t]; n = inv.max() + 1
    lab = connected_components(coo_matrix((np.ones(len(q) * 2), (np.r_[q[:, 0], q[:, 1]], np.r_[q[:, 1], q[:, 2]])), shape=(n, n)), directed=False)[1][q[:, 0]]
    for k in np.unique(lab): yield t[lab == k]


def footprint(mesh, ground):
    out = []; p = mesh['vertices']; h = None
    for t in _parts(p, mesh['triangles']):
        c = p[np.unique(t)]; low = c[np.argmin(c[:, 1])]; h = ground(low[[0, 2]])
        if low[1] > h + REACH or c[:, 1].max() < h + .06: continue          # beams overhead, things in the ground
        xy = p[t][:, :, [0, 2]]; mid = p[t][:, :, 1].min(1) < h + REACH + .6 + .1 * np.ptp(c[:, [0, 2]], axis=0).max(); xy = xy[mid]
        rings = np.concatenate((xy, xy[:, :1]), 1); out.append(shapely.union_all(shapely.buffer(shapely.linestrings(rings), SKIN, quad_segs=1, cap_style='square', join_style='mitre'), grid_size=.001)); out += [q for q in shapely.polygons(rings) if q.is_valid and q.area > 1e-6]
    return shapely.union_all(out, grid_size=.001) if out else None


def build(g, elev, meshes):
    """turns the meshes of GROUPS into visible-only ones and appends the bands; returns a short report"""
    ground = lambda q: float(elev.ground_height(np.asarray(q, float))[0]); solid = [m for m in meshes if m['name'].startswith(GROUPS)]; prints = []
    for m in solid:
        f = footprint(m, ground)
        if f is not None and not f.is_empty: prints.append(f)
        m['name'] = m['name'][1:]
    raw = shapely.union_all(prints, grid_size=.001); raw = raw.simplify(.012); near = raw.buffer(.02, quad_segs=1); road = shapely.box(*raw.bounds).intersection(g.PAVEMENT).simplify(.01); shapely.prepare(road); keep = []
    for r in (BRIDGE, 4.0):          # first gaps too narrow for a car; then shallow recesses in front of something that goes on behind them (a missing cover in front of the rail)
        fill = raw.buffer(r, quad_segs=8).buffer(-r, quad_segs=8).difference(raw)
        for f in getattr(fill, 'geoms', [fill]):
            if f.area < 1e-4 or (r > BRIDGE and road.intersects(f) and f.intersection(road).area > .05): continue
            if r == BRIDGE or (f.buffer(-.28).is_empty and f.boundary.intersection(near).length > .45 * f.length): keep.append(f)
    whole = shapely.union_all([raw] + [f.buffer(.005) for f in keep], grid_size=.001); polys = [q for q in getattr(whole, 'geoms', [whole]) if q.area > .002]; n = 0; faces = 0; length = 0
    for q in polys:
        q = Polygon(q.exterior, [r for r in q.interiors if Polygon(r).area > 6]).simplify(SMOOTH); rings = [(np.asarray(shapely.geometry.polygon.orient(q).exterior.coords), 1)] + [(np.asarray(r.coords), 1) for r in shapely.geometry.polygon.orient(q).interiors]; V, T, N = [], [], []
        for c, _ in rings:
            for a, b in zip(c[:-1], c[1:]):
                L = np.hypot(*(b - a))
                if L < 1e-4: continue
                k = max(1, int(np.ceil(L / PIECE))); e = a + (b - a) * np.linspace(0, 1, k + 1)[:, None]; hh = np.array([ground(x) for x in e]); d = (b - a) / L; out = np.array([d[1], 0, -d[0]]); length += L      # exterior runs counter-clockwise in (x, z): outside is to the right of the way
                for i in range(k):
                    o = 4 * len(N) ; V += [[e[i][0], hh[i] - BELOW, e[i][1]], [e[i + 1][0], hh[i + 1] - BELOW, e[i + 1][1]], [e[i + 1][0], hh[i + 1] + HEIGHT, e[i + 1][1]], [e[i][0], hh[i] + HEIGHT, e[i][1]]]
                    t = np.array([[0, 1, 2], [0, 2, 3]]); v = np.array(V[-4:]); s = np.cross(v[1] - v[0], v[2] - v[0]) @ out; T.append((t if s > 0 else t[:, [0, 2, 1]]) + o); N.append(np.tile(out, (4, 1)))
        V, T, N = np.array(V), np.concatenate(T), np.concatenate(N); meshes.append(dict(name=f'1WALL_BAND_{n:03}', vertices=V, triangles=T, normals=N, uv=np.zeros((len(V), 2)), material='STEEL', cast_shadows=False, lod_out=10000., render=False)); n += 1; faces += len(T)
    return {'objects_now_visible_only': len(solid), 'faces_before': int(sum(len(m['triangles']) for m in solid)), 'bands': n, 'faces': faces, 'length_m': round(length, 1), 'paved_overlap_m2': round(whole.intersection(g.PAVEMENT).area, 3)}
