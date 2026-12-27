"""Render original plant and ground textures with Blender (Cycles). 2026-12-23

blender -b --factory-startup --python source/foliage_blender.py -- <job> [<job> ...]
Every plant is generated here leaf by leaf (no scanned or downloaded assets). Lighting is a soft sky
plus an overhead glow, so the images carry only ambient shading and the game adds the sun.
Output: source/textures/foliage_raw/<name>.png and <name>.json (metres covered by the image).
"""
import bpy, json, math, sys, time
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent / 'textures/foliage_raw'
OUT.mkdir(parents=True, exist_ok=True)
UP = np.array([0, 0, 1.0])


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


# ------------------------------------------------------------------ Blender plumbing
def reset():
    for block in (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.lights, bpy.data.cameras):
        for item in list(block): block.remove(item)


def setup(samples=128, transparent=True):
    s = bpy.context.scene
    s.render.engine = 'CYCLES'
    pref = bpy.context.preferences.addons['cycles'].preferences
    for kind in ('OPTIX', 'CUDA'):
        try:
            pref.compute_device_type = kind; pref.get_devices()
            if any(d.type == kind for d in pref.devices): break
        except TypeError: pass
    for d in pref.devices: d.use = d.type != 'CPU'
    s.cycles.device = 'GPU'; s.cycles.samples = samples; s.cycles.use_denoising = False
    s.cycles.max_bounces = 5; s.cycles.transmission_bounces = 3; s.cycles.diffuse_bounces = 3
    s.render.film_transparent = transparent; s.render.resolution_percentage = 100
    s.view_settings.view_transform = 'Standard'; s.view_settings.look = 'None'
    s.render.image_settings.file_format = 'PNG'; s.render.image_settings.color_mode = 'RGBA'
    w = bpy.data.worlds.get('sky') or bpy.data.worlds.new('sky'); s.world = w; w.use_nodes = True
    n = w.node_tree; n.nodes.clear()
    tc = n.nodes.new('ShaderNodeTexCoord'); sep = n.nodes.new('ShaderNodeSeparateXYZ')
    ramp = n.nodes.new('ShaderNodeValToRGB'); mr = n.nodes.new('ShaderNodeMapRange')
    bg = n.nodes.new('ShaderNodeBackground'); out = n.nodes.new('ShaderNodeOutputWorld')
    mr.inputs['From Min'].default_value = -1; mr.inputs['From Max'].default_value = 1
    ramp.color_ramp.elements[0].color = (.20, .19, .14, 1); ramp.color_ramp.elements[0].position = .42
    ramp.color_ramp.elements[1].color = (1, 1, 1, 1); ramp.color_ramp.elements[1].position = .62
    n.links.new(tc.outputs['Generated'], sep.inputs[0]); n.links.new(sep.outputs['Z'], mr.inputs['Value'])
    n.links.new(mr.outputs[0], ramp.inputs[0]); n.links.new(ramp.outputs[0], bg.inputs[0]); n.links.new(bg.outputs[0], out.inputs[0])
    bg.inputs[1].default_value = 0.85
    sun = bpy.data.lights.new('top', 'SUN'); sun.energy = 3.0; sun.angle = math.radians(50)
    so = bpy.data.objects.new('top', sun); s.collection.objects.link(so)
    return s


def mesh_object(name, v, f, col, mat):
    me = bpy.data.meshes.new(name); k = f.shape[1]
    me.vertices.add(len(v)); me.vertices.foreach_set('co', np.asarray(v, 'f4').ravel())
    me.loops.add(f.size); me.loops.foreach_set('vertex_index', np.asarray(f, 'i4').ravel())
    me.polygons.add(len(f)); me.polygons.foreach_set('loop_start', np.arange(len(f), dtype='i4') * k)
    me.update(calc_edges=True)
    a = me.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT')
    a.data.foreach_set('color', np.column_stack((col, np.ones(len(col)))).astype('f4').ravel())
    me.materials.append(mat)
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o)
    return o


def plant_material(translucent=0.35):
    m = bpy.data.materials.new('plant'); m.use_nodes = True; t = m.node_tree; t.nodes.clear()
    a = t.nodes.new('ShaderNodeAttribute'); a.attribute_name = 'Col'
    d = t.nodes.new('ShaderNodeBsdfDiffuse'); o = t.nodes.new('ShaderNodeOutputMaterial')
    t.links.new(a.outputs['Color'], d.inputs['Color'])
    if translucent:
        tr = t.nodes.new('ShaderNodeBsdfTranslucent'); mix = t.nodes.new('ShaderNodeMixShader')
        mul = t.nodes.new('ShaderNodeVectorMath'); mul.operation = 'MULTIPLY'; mul.inputs[1].default_value = (1.25, 1.2, .55)
        mix.inputs[0].default_value = translucent
        t.links.new(a.outputs['Color'], mul.inputs[0]); t.links.new(mul.outputs[0], tr.inputs['Color'])
        t.links.new(d.outputs[0], mix.inputs[1]); t.links.new(tr.outputs[0], mix.inputs[2]); t.links.new(mix.outputs[0], o.inputs[0])
    else:
        t.links.new(d.outputs[0], o.inputs[0])
    return m


def shoot(name, res, width_m, height_m, center, direction, extra=None):
    """Orthographic picture; direction = view direction (unit)."""
    s = bpy.context.scene
    cam = bpy.data.cameras.new('cam'); cam.type = 'ORTHO'; cam.ortho_scale = max(width_m, height_m)
    co = bpy.data.objects.new('cam', cam); s.collection.objects.link(co)
    from mathutils import Vector
    d = Vector(direction); co.location = Vector(center) - d * 60; cam.clip_end = 200
    co.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    s.camera = co; s.render.resolution_x, s.render.resolution_y = res
    s.render.filepath = str(OUT / (name + '.png')); bpy.ops.render.render(write_still=True)
    meta = {'width_m': width_m, 'height_m': height_m}; meta.update(extra or {})
    (OUT / (name + '.json')).write_text(json.dumps(meta))
    bpy.data.objects.remove(co)


# ------------------------------------------------------------------ plant geometry
def leaf_quads(pos, axis, normal, length, width, col, fine=False):
    side = unit(np.cross(axis, normal)); nrm = unit(np.cross(side, axis)); L, W = length[:, None], width[:, None]; n = len(pos)
    if fine:
        t = [0, .28, .66, 1, .66, .28]; s = [0, .5, .42, 0, -.42, -.5]; b = [0, 0, -.05, -.16, -.05, 0]
        v = np.stack([pos + axis * L * t[i] + side * W * s[i] + nrm * (W * abs(s[i]) * .25 + L * b[i]) for i in range(6)], 1).reshape(-1, 3)
        i = np.arange(n)[:, None] * 6
        return v, np.vstack((i + [[0, 1, 2, 3]], i + [[0, 3, 4, 5]])), np.repeat(col, 6, 0)
    v = np.stack([pos, pos + axis * L * .42 + side * W * .5 + nrm * W * .1, pos + axis * L, pos + axis * L * .42 - side * W * .5 + nrm * W * .1], 1).reshape(-1, 3)
    return v, np.arange(n)[:, None] * 4 + np.array([[0, 1, 2, 3]]), np.repeat(col, 4, 0)


def grow(points, seeds, seed_parent, bf=.42):
    """Greedy balanced spanning tree: short twigs, but no detours on the way to the trunk."""
    P = [np.asarray(p, float) for p in seeds]; parent = list(seed_parent); plen = [0.0]
    for i in range(1, len(P)): plen.append(plen[parent[i]] + np.linalg.norm(P[i] - P[parent[i]]) * .55)
    n = len(points); cost = np.full(n, np.inf); best = np.zeros(n, int); done = np.zeros(n, bool)
    for i, p in enumerate(P):
        c = np.linalg.norm(points - p, axis=1) + bf * plen[i]; u = c < cost; cost[u] = c[u]; best[u] = i
    for _ in range(n):
        i = int(np.argmin(np.where(done, np.inf, cost))); done[i] = True; k = len(P)
        P.append(points[i]); parent.append(int(best[i])); plen.append(plen[best[i]] + np.linalg.norm(points[i] - P[best[i]]))
        c = np.linalg.norm(points - points[i], axis=1) + bf * plen[-1]; u = c < cost; cost[u] = c[u]; best[u] = k
    P = np.array(P); parent = np.array(parent); tips = np.zeros(len(P))
    has = np.zeros(len(P), bool); has[parent[parent >= 0]] = True; tips[~has] = 1
    for i in range(len(P) - 1, 0, -1): tips[parent[i]] += tips[i]
    return P, parent, tips


def limbs(P, parent, tips, r_tip, col, rng, power=2.3, sides=6):
    i = np.arange(1, len(P)); a, b = P[parent[i]], P[i]; ra = r_tip * tips[parent[i]] ** (1 / power); rb = r_tip * tips[i] ** (1 / power)
    ra = np.minimum(ra, rb * 1.6 + r_tip)
    d = unit(b - a); u = unit(np.cross(d, np.where(abs(d[:, 2:]) > .9, [[1, 0, 0]], [[0, 0, 1]]))); w = np.cross(d, u)
    ang = np.arange(sides) * 2 * math.pi / sides
    ring = lambda c, r: c[:, None] + (u[:, None] * np.cos(ang)[None, :, None] + w[:, None] * np.sin(ang)[None, :, None]) * r[:, None, None]
    v = np.concatenate((ring(a, ra), ring(b, rb)), 1).reshape(-1, 3); m = len(i); base = np.arange(m)[:, None, None] * 2 * sides
    q = np.array([[k, (k + 1) % sides, sides + (k + 1) % sides, sides + k] for k in range(sides)])[None]
    c = np.asarray(col) * rng.uniform(.75, 1.25, (m, 1)); return v, (base + q).reshape(-1, 4), np.repeat(c, 2 * sides, 0)


def leaf_colors(rng, n, base, var=.22, yellow=.12, dry=0.0, dry_col=(.22, .15, .07)):
    c = np.asarray(base)[None] * np.exp(rng.normal(0, var, (n, 1)))
    c = c * (1 + rng.normal(0, 1, (n, 1)) * np.array([[yellow, yellow * .35, -yellow * .3]]))
    k = rng.random(n) < dry; c[k] = np.asarray(dry_col) * rng.uniform(.7, 1.3, (k.sum(), 1))
    return np.clip(c, .004, .8)


def crown_points(rng, center, rx, rz, lobes, n, floor):
    C = [np.asarray(center)]; R = [np.array([rx * .60, rx * .60, rz * .66])]
    for k in range(lobes):
        a = 2 * math.pi * (k / lobes) + rng.uniform(-.5, .5); e = rng.uniform(-.75, 1.30)
        d = np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)]); q = rng.uniform(.30, .46)
        C.append(center + d * [rx * .66, rx * .66, rz * .70]); R.append(np.array([rx * q, rx * q, rx * q * rng.uniform(.75, 1.0)]))
    C, R = np.array(C), np.array(R); w = R[:, 0] ** 2; w[0] *= .45; out = []
    while sum(map(len, out)) < n:
        i = rng.choice(len(C), n, p=w / w.sum()); d = unit(rng.normal(size=(n, 3))); p = C[i] + d * R[i] * rng.random((n, 1)) ** .17
        out.append(p[p[:, 2] > floor])
    return np.vstack(out)[:n]


def tree_parts(p):
    rng = np.random.default_rng(p['seed']); H = p['H']; rx, rz = p['crown']; center = np.array([0, 0, H - rz])
    parts = []
    if p['kind'] == 'broad':
        pts = crown_points(rng, center, rx, rz, p['lobes'], p['N'], p['base'] * H)
        top = center[2] + rz * .25; m = 11; z = np.linspace(0, top, m); w = np.cumsum(rng.normal(0, .05 * H / m, (m, 2)), 0); w[0] = 0
        seeds = np.column_stack((w, z)); par = [-1] + list(range(m - 1))
        if p.get('stems'):
            seeds = [[0, 0, 0]]; par = [-1]
            for a in np.arange(p['stems']) * 2 * math.pi / p['stems'] + rng.uniform(0, 1):
                k = 0
                for t in (.3, .6, .9):
                    seeds.append([math.cos(a) * rx * .5 * t, math.sin(a) * rx * .5 * t, H * .55 * t]); par.append(k); k = len(seeds) - 1
        P, parent, tips = grow(pts, seeds, par); clusters = [(P[tips <= 2], p['K']), (P[(tips > 2) & (tips <= 7)], p['K'] // 3)]
        parts.append(limbs(P, parent, tips, p.get('r_tip', .011), p.get('bark', (.055, .042, .030)), rng))
    else:   # conifer: whorls of drooping branches
        seeds = np.column_stack((np.zeros((14, 2)), np.linspace(0, H * .98, 14))); P, parent = [q for q in seeds], [-1] + list(range(13)); tipsP = []
        for z in np.sort(rng.uniform(p['base'] * H, H * .985, p['N'])):
            a = rng.uniform(0, 2 * math.pi); r = rx * (1 - (z / H - p['base'] * .6)) ** .75 * rng.uniform(.62, 1.05) * (1 if z / H > p['base'] + .06 else .7); k = int(np.argmin(abs(seeds[:, 2] - z)))
            m = max(3, int(r / .32)); last = k
            for t in np.linspace(1 / m, 1, m):
                q = np.array([math.cos(a) * r * t, math.sin(a) * r * t, z + r * (.16 * t - .42 * t * t)]) + rng.normal(0, .04, 3)
                P.append(q); parent.append(last); last = len(P) - 1
                if t > .22: tipsP.append(q)
        P = np.array(P); parent = np.array(parent); tips = np.ones(len(P))
        for i in range(len(P) - 1, 0, -1): tips[parent[i]] += tips[i]
        clusters = [(np.array(tipsP), p['K'])]; parts.append(limbs(P, parent, tips, .006, (.07, .042, .028), rng, 2.2))
    foliage = []
    for q, K in clusters:
        if not len(q) or K < 1: continue
        n = len(q) * K; pos = np.repeat(q, K, 0) + rng.normal(0, p['spread'], (n, 3)) * [1, 1, .72]
        o = unit(pos - center * [1, 1, .8]); axis = unit(o * .55 + rng.normal(0, .62, (n, 3)) - UP * p.get('droop', .3)); nor = unit(UP * .8 + o * .45 + rng.normal(0, .5, (n, 3)))
        L = p['leaf'][0] * rng.uniform(.65, 1.25, n); W = p['leaf'][1] * L / p['leaf'][0] * rng.uniform(.85, 1.15, n)
        col = leaf_colors(rng, n, p['col'], p.get('var', .22), p.get('yellow', .12), p.get('dry', .01))
        out = np.linalg.norm((pos - center) / [rx, rx, rz], axis=1); col = col * (0.72 + .42 * np.clip(out, 0, 1.1))[:, None]   # fresh growth outside
        keep = pos[:, 2] > .02; foliage.append(leaf_quads(pos[keep], axis[keep], nor[keep], L[keep], W[keep], col[keep], p.get('fine', False)))
    return parts, foliage


def join(parts):
    v, f, c, o = [], [], [], 0
    for a, b, d in parts: v.append(a); f.append(b + o); c.append(d); o += len(a)
    return np.vstack(v), np.vstack(f), np.vstack(c)


G1, G2, DARK, LIME, RED = (.118, .172, .044), (.098, .150, .040), (.056, .092, .030), (.165, .215, .054), (.185, .088, .044)
TREES = {
    'konara_a': dict(kind='broad', seed=11, H=10.0, crown=(4.1, 4.0), base=.17, lobes=15, N=1150, K=46, leaf=(.115, .060), spread=.19, col=G1),
    'konara_b': dict(kind='broad', seed=23, H=11.5, crown=(3.9, 4.9), base=.08, lobes=16, N=1250, K=46, leaf=(.115, .060), spread=.19, col=G2),
    'kunugi':   dict(kind='broad', seed=37, H=13.0, crown=(3.6, 5.6), base=.10, lobes=17, N=1250, K=44, leaf=(.130, .050), spread=.20, col=(.130, .178, .046)),
    'kashi_a':  dict(kind='broad', seed=41, H=9.0, crown=(3.9, 4.0), base=.04, lobes=15, N=1200, K=52, leaf=(.105, .046), spread=.17, col=DARK),
    'kashi_b':  dict(kind='broad', seed=59, H=10.5, crown=(3.5, 4.8), base=.03, lobes=15, N=1200, K=52, leaf=(.105, .046), spread=.17, col=(.070, .108, .034)),
    'edge_a':   dict(kind='broad', seed=67, H=7.0, crown=(3.6, 3.5), base=.0, lobes=15, N=1100, K=46, leaf=(.105, .058), spread=.17, col=LIME),
    'sugi_a':   dict(kind='conifer', seed=71, H=15.0, crown=(2.5, 7.0), base=.14, N=420, K=34, leaf=(.150, .030), spread=.10, col=(.040, .062, .022), yellow=.2, droop=.5),
    'sugi_b':   dict(kind='conifer', seed=83, H=13.0, crown=(2.7, 6.2), base=.08, N=420, K=34, leaf=(.150, .030), spread=.10, col=(.050, .072, .024), yellow=.2, droop=.5),
    'bush_a':   dict(kind='broad', seed=91, H=2.6, crown=(1.8, 1.45), base=.0, lobes=9, N=520, K=34, leaf=(.075, .042), spread=.09, col=G1, stems=5, r_tip=.006),
    'bush_b':   dict(kind='broad', seed=97, H=2.0, crown=(2.0, 1.15), base=.0, lobes=10, N=520, K=34, leaf=(.085, .055), spread=.10, col=LIME, stems=6, r_tip=.006),
    'bush_c':   dict(kind='broad', seed=101, H=3.2, crown=(1.7, 1.75), base=.0, lobes=10, N=560, K=34, leaf=(.080, .036), spread=.10, col=DARK, stems=4, r_tip=.007),
    'red_a':    dict(kind='broad', seed=103, H=3.0, crown=(2.0, 1.6), base=.0, lobes=10, N=520, K=30, leaf=(.085, .042), spread=.11, col=RED, stems=5, r_tip=.007, var=.3, yellow=.2, dry=.12),
}


def job_tree(name):
    p = TREES[name]; reset(); s = setup(128); wood, foliage = tree_parts(p)
    mesh_object('wood', *join(wood), plant_material(0)); mesh_object('leaves', *join(foliage), plant_material(.35))
    H = p['H']; size = max(H * 1.05, p['crown'][0] * 2.7); views = [('', (0, 1, 0)), ('_r', (1, 0, 0))]
    for suffix, d in views[:1 if name.startswith(('bush', 'red')) else 2]:
        shoot(name + suffix, (1024, 1024), size, size, (0, 0, size / 2 - .02 * H), d, {'height_real_m': H})


# Leafy sprays: the cards of the nearby 3D shrubs and trees.
SPRAYS = {'spray_green': (G1, .085, .050, 0.0), 'spray_dark': (DARK, .085, .036, 0.0), 'spray_lime': (LIME, .090, .058, 0.0), 'spray_red': (RED, .080, .042, .15), 'spray_dry': ((.17, .135, .065), .085, .028, .5)}


def job_spray(name):
    col, L0, W0, dry = SPRAYS[name]; reset(); setup(160); rng = np.random.default_rng(sum(map(ord, name)))
    pts = unit(rng.normal(size=(150, 3))) * rng.random((150, 1)) ** .45 * [.62, .62, .22]; pts = pts + [0, .0, .0]
    P, parent, tips = grow(pts, [[0, -.62, 0], [0, -.38, .02], [.02, -.12, .04]], [-1, 0, 1], .3)
    q = P[tips <= 3]; K = 8; n = len(q) * K; pos = np.repeat(q, K, 0) + rng.normal(0, .055, (n, 3))
    o = unit(pos - [0, -.5, 0]); axis = unit(o * .8 + rng.normal(0, .5, (n, 3))); nor = unit(UP + rng.normal(0, .42, (n, 3)))
    L = L0 * rng.uniform(.7, 1.3, n); c = leaf_colors(rng, n, col, .22, .14, dry)
    mesh_object('wood', *limbs(P, parent, tips, .0035, (.06, .045, .03), rng), plant_material(0))
    mesh_object('leaves', *leaf_quads(pos, axis, nor, L, W0 * L / L0, c, True), plant_material(.35))
    shoot(name, (512, 512), 1.55, 1.55, (0, 0, 0), (0, 0, -1))


# Wild shrubs as in the 2026 videos: long branches with compound (feather) leaves in flat layers, bare twigs, young shoots, hanging vines. 2026-12-24
# name: view, colour, kind
WILD = {'fan_g': ('top', (.112, .150, .048), 'branch'), 'fan_d': ('top', (.060, .084, .034), 'branch'), 'layer_g': ('side', (.112, .150, .048), 'branch'), 'layer_d': ('side', (.060, .084, .034), 'branch'), 'layer_o': ('side', (.130, .128, .052), 'branch'),
        'shoot_g': ('side', (.128, .170, .050), 'shoot'), 'twig_a': ('side', (.13, .10, .06), 'twig'), 'vine_g': ('side', (.105, .150, .042), 'vine')}


def compound(rng, base, axis, up, length, pairs, leaf, col, droop=.9):
    """Pinnate leaves: base points, directions; returns leaflet quads and the stalks as limbs."""
    n = len(base); t = np.linspace(.22, 1, pairs); parts = []; V = []
    side = unit(np.cross(axis, up)); nor = unit(np.cross(side, axis))
    at = lambda q: base + axis * (length * q)[:, None] - UP * (length * droop * .42 * q ** 2)[:, None]
    for j, q in enumerate(t):
        p = at(np.full(n, q)); d = unit(axis - UP * (droop * .84 * q)); sz = leaf[0] * (1 - .45 * abs(q - .5) * 1.4)
        for sg in (-1, 1) if j < pairs - 1 else (0,):
            a = unit(d * .45 + side * sg * .95 + rng.normal(0, .16, (n, 3)) - UP * .14) if sg else d; L = sz * rng.uniform(.8, 1.2, n); c = col * rng.uniform(.82, 1.20, (n, 1)); parts.append(leaf_quads(p, a, unit(nor + rng.normal(0, .30, (n, 3))), L, leaf[1] * L / leaf[0], c))
    for q in (0., .5): a, b = at(np.full(n, q)), at(np.full(n, q + .5)); V.append((a, b))
    return parts, V


def stalks(pairs, r, col):
    out = []
    for a, b in pairs:
        n = len(a); P = np.vstack((a, b)); d = unit(b - a); u = unit(np.cross(d, np.where(abs(d[:, 2:]) > .9, [[1., 0, 0]], [[0, 0, 1.]]))); w = np.cross(d, u); v = np.stack([q + (u * math.cos(k) + w * math.sin(k)) * r for q in (a, b) for k in (0, 2.09, 4.19)], 1).reshape(-1, 3)
        i = np.arange(n)[:, None, None] * 6; out.append((v, (i + np.array([[[0, 1, 4, 3], [1, 2, 5, 4], [2, 0, 3, 5]]])).reshape(-1, 4), np.tile(col, (n * 6, 1))))
    return out


def job_wild(name):
    view, col, kind = WILD[name]; reset(); setup(192); rng = np.random.default_rng(sum(map(ord, name)) + 5); leaves, wood = [], []; X, Y, Z = np.eye(3)
    if kind == 'branch':                    # grows along +x, 1.6 m long, flat, tip hanging; from the side three of them over each other
        for off, scale, lift in (((0, 0, 0), 1.0, .16),) if view == 'top' else (((0, 0, 0), 1.0, .10), ((.02, .1, .20), .86, .26), ((.0, -.1, .38), .66, .34), ((.03, .05, -.16), .74, -.02)):
            L = 1.52 * scale; nodes = np.linspace(.12, 1, max(6, int(13 * scale))); spine = lambda t: np.array(off) + np.column_stack((t * L, .05 * np.sin(t * 4 + 1), lift * t - .30 * scale * t ** 2.2)); q = spine(nodes); wood += [(q[:-1], q[1:])]; wood.append((spine(np.array([0.])), q[:1])); B, D = [q[-1:]], [np.array([[1., .1, -.3]])]
            for i, t in enumerate(nodes[1:-1]):
                for sg in (-1, 1):
                    ln = (.52 * math.sin(math.pi * (.16 + .78 * t)) + .10) * rng.uniform(.65, 1.2) * scale; d = unit(np.array([.78, sg * .75, rng.normal(.10, .16 if view == 'top' else .34)])); m = max(2, int(ln / .10)); k = np.linspace(0, 1, m + 1); tw = q[i + 1] + d * (k * ln)[:, None] - UP * (.20 * ln * k ** 2)[:, None] + rng.normal(0, .008, (m + 1, 3)); wood.append((tw[:-1], tw[1:]))
                    for j in range(1, m + 1): s2 = 1 if j % 2 else -1; e = d * .75 + np.cross(d, UP) * s2 * .8 + UP * rng.normal(.05, .30) if j < m else d; B.append(tw[j:j + 1]); D.append(unit(e)[None])
            B, D = np.vstack(B), unit(np.vstack(D) + rng.normal(0, .12, (len(B), 3))); keep = rng.random(len(B)) < (.80 if view == 'top' else .62); B, D = B[keep], D[keep]; c = leaf_colors(rng, len(B), col, .20, .16, .05, (.16, .115, .055)); a, v = compound(rng, B, D, np.tile(UP, (len(B), 1)), rng.uniform(.19, .29, len(B)), 6, (.082, .036), c, .9 if view == 'top' else 1.3); leaves += a; wood += v
        size, cen = 2.15, (.86, 0, -.02)
    elif kind == 'shoot':                   # a few upright young stems with leaves all round
        for x0, h, lean in ((-.30, 1.00, -.20), (-.16, 1.34, -.10), (-.04, 1.60, .04), (.08, 1.42, .10), (.18, 1.14, .18), (.32, .86, .26)):
            k = np.linspace(0, 1, 20); st = np.column_stack((x0 * .4 + (x0 * .6 + lean) * k ** 1.5, rng.normal(0, .01, 20).cumsum(), h * k)); wood.append((st[:-1], st[1:])); B = st[3:]; a = np.arange(len(B)) * 2.4 + rng.uniform(0, 6); D = unit(np.column_stack((np.cos(a), np.sin(a), .35 + .7 * k[3:]))); c = leaf_colors(rng, len(B), col, .18, .16); p, v = compound(rng, B, D, np.tile(UP, (len(B), 1)), .31 * (1.15 - .6 * k[3:]), 6, (.078, .034), c, 1.3); leaves += p; wood += v
        size, cen = 1.8, (0, 0, .85)
    elif kind == 'twig':
        pts = unit(rng.normal(size=(130, 3))) * rng.random((130, 1)) ** .5 * [.66, .30, .66] + [0, 0, .70]; P, parent, tips = grow(pts, [[0, 0, 0], [.02, 0, .22], [-.03, 0, .46]], [-1, 0, 1], .5); mesh_object('w2', *limbs(P, parent, tips, .0034, (.135, .108, .082), rng), plant_material(0)); q = P[tips <= 2]; n = len(q); D = unit(rng.normal(size=(n, 3)) - UP * .5); leaves.append(leaf_quads(q, D, unit(rng.normal(size=(n, 3))), rng.uniform(.04, .08, n), rng.uniform(.018, .03, n), leaf_colors(rng, n, col, .3, .1))); size, cen = 1.6, (0, 0, .74)
    else:                                   # kudzu curtain: big leaflets in threes, thinning downwards
        for _ in range(17):
            x0 = rng.uniform(-.55, .55); ln = rng.uniform(.6, 1.55); k = np.linspace(0, 1, 18); st = np.column_stack((x0 + .10 * np.sin(k * rng.uniform(3, 7) + rng.uniform(0, 6)), rng.uniform(-.1, .1) + .05 * np.sin(k * 5), 1.6 - ln * k)); wood.append((st[:-1], st[1:])); B = np.repeat(st[1:], 2, 0) + rng.normal(0, .035, (34, 3)); n = len(B); D = unit(np.column_stack((rng.normal(0, .8, n), -abs(rng.normal(.5, .3, n)), rng.normal(-.35, .35, n)))); c = leaf_colors(rng, n, col, .22, .16, .06, (.16, .12, .05))
            for sg in (-1, 0, 1): ax = unit(D + np.cross(D, UP) * sg * .9); leaves.append(leaf_quads(B + D * .03, ax, unit(np.column_stack((np.zeros(n), -np.ones(n), np.full(n, .7))) + rng.normal(0, .3, (n, 3))), rng.uniform(.075, .125, n), rng.uniform(.065, .10, n), c, True))
        size, cen = 1.85, (0, 0, .82)
    if wood: mesh_object('wood', *join(stalks(wood, .0042 if kind != 'vine' else .003, (.085, .066, .045))), plant_material(0))
    mesh_object('leaves', *join(leaves), plant_material(.35)); shoot(name, (640, 640), size, size, cen, (0, 0, -1) if view == 'top' else (0, 1, 0))


def blades(rng, root, height, width, bend, col_base, col_tip, seg=5, lean=None):
    n = len(root); a = rng.uniform(0, 2 * math.pi, n); d = np.column_stack((np.cos(a), np.sin(a), np.zeros(n)))
    if lean is not None: d = unit(d + lean)
    side = np.column_stack((-d[:, 1], d[:, 0], np.zeros(n))); v, c = [], []
    for i in range(seg + 1):
        t = i / seg; w = width * (1 - t ** 1.7) * (.75 + .5 * math.sin(math.pi * min(1, t * 1.3)))
        p = root + d * (bend * height * t ** 2)[:, None] + UP * (height * (t - .38 * bend * t ** 2.2))[:, None]
        tint = col_base * (1 - t) + col_tip * t; v += [p - side * w[:, None] / 2, p + side * w[:, None] / 2]; c += [tint, tint]
    v = np.stack(v, 1).reshape(-1, 3); c = np.stack(c, 1).reshape(-1, 3); b = np.arange(n)[:, None] * 2 * (seg + 1)
    return v, np.vstack([b + np.array([[2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2]]) for i in range(seg)]), c


GREEN_BLADE, STRAW = np.array([.115, .165, .038]), np.array([.36, .285, .145])
WEEDS = {   # name: (count, height range, bend, dry share, seed heads, flowers)
    'weed_green':  (1500, (.35, .85), .45, .16, .08, 0), 'weed_mix': (1500, (.35, .95), .50, .45, .22, 0),
    'weed_dry':    (1300, (.40, 1.05), .55, .88, .35, 0), 'weed_flower': (1300, (.30, .75), .40, .18, .05, 90),
    'susuki':      (1000, (.60, 1.15), .85, .35, .10, 0), 'weed_low': (1700, (.12, .38), .50, .22, .05, 25)}


def job_weed(name):
    count, (h0, h1), bend, dry, heads, flowers = WEEDS[name]; reset(); setup(160); rng = np.random.default_rng(sum(map(ord, name)))
    tuft = rng.uniform(-1.05, 1.05, 34); k = rng.integers(0, 34, count); x = tuft[k] + rng.normal(0, .07 if name != 'susuki' else .10, count); y = rng.normal(0, .22, count)
    hs = rng.uniform(.65, 1.0, 34)[k]; H = rng.uniform(h0, h1, count) * hs; root = np.column_stack((x, y, np.zeros(count)))
    isdry = (rng.random(count) < dry)[:, None]; base = np.where(isdry, STRAW * .8, GREEN_BLADE * .8); tip = np.where(isdry, STRAW * 1.15, GREEN_BLADE * 1.25)
    v = np.exp(rng.normal(0, .2, (count, 1))); parts = [blades(rng, root, H, rng.uniform(.006, .013, count) * (1.4 if name == 'susuki' else 1), rng.uniform(.4, 1.3, count) * bend, base * v, tip * v)]
    m = int(count * heads * .5)
    if m:   # stalks with seed heads
        i = rng.integers(0, count, m); r = root[i]; h = rng.uniform(h1 * .8, h1 * 1.12, m); b = rng.uniform(.05, .22, m); c = np.tile(STRAW, (m, 1)) * rng.uniform(.75, 1.2, (m, 1))
        s = blades(rng, r, h, np.full(m, .004), b, c * .8, c); parts.append(s); tipv = s[0].reshape(m, -1, 3)[:, -3:-1].mean(1); q = 26
        pos = np.repeat(tipv, q, 0) + np.column_stack((rng.normal(0, .012, m * q), rng.normal(0, .012, m * q), rng.uniform(-.10, .03, m * q))); ax = unit(rng.normal(0, .35, (m * q, 3)) + UP)
        parts.append(leaf_quads(pos, ax, unit(rng.normal(size=(m * q, 3))), np.full(m * q, .022), np.full(m * q, .008), np.repeat(c * 1.1, q, 0)))
    if flowers:   # small white daisies (fleabane) as on the outside of the S bend
        r = np.column_stack((rng.uniform(-1.1, 1.1, flowers), rng.normal(0, .2, flowers), np.zeros(flowers))); h = rng.uniform(h0, h1 * 1.05, flowers); g = np.tile(GREEN_BLADE, (flowers, 1))
        s = blades(rng, r, h, np.full(flowers, .005), rng.uniform(.03, .15, flowers), g, g); parts.append(s); tipv = s[0].reshape(flowers, -1, 3)[:, -2:].mean(1); q = 12
        a = np.tile(np.arange(q) * 2 * math.pi / q, flowers); ax = np.column_stack((np.cos(a), np.sin(a) * .7, np.sin(a) * .6 + .15)); parts.append(leaf_quads(np.repeat(tipv, q, 0), unit(ax), np.tile([0, -1.0, .4], (flowers * q, 1)), np.full(flowers * q, .017), np.full(flowers * q, .008), np.full((flowers * q, 3), .72)))
    mesh_object('w', *join(parts), plant_material(.3)); shoot(name, (1024, 512), 2.4, 1.2, (0, 0, .59), (0, 1, 0))


# ------------------------------------------------------------------ single tufts (2026-12-24): round clumps instead of 2.4 m wide rows, so dense planting never shows straight tops or cut sides
TUFTS = {   # n blades, height range, root spread, dry share, seed heads, flowers, blade width, picture width and height in metres
    'tuft_a': (300, (.26, .64), .13, .16, .03, 0, (.005, .011), 1.4, 1.0), 'tuft_b': (330, (.22, .56), .17, .30, .05, 0, (.005, .011), 1.4, 1.0), 'tuft_c': (300, (.30, .76), .14, .50, .16, 0, (.005, .010), 1.4, 1.0),
    'tuft_d': (260, (.32, .82), .14, .90, .30, 0, (.004, .009), 1.4, 1.0), 'tuft_e': (320, (.24, .60), .20, .40, .10, 0, (.005, .012), 1.4, 1.0), 'tuft_s': (380, (.09, .26), .20, .12, .01, 0, (.004, .009), 1.0, .5), 'tuft_t': (360, (.09, .30), .19, .42, .04, 0, (.004, .008), 1.0, .5),
    'tuft_f': (260, (.18, .46), .19, .20, .04, 40, (.004, .009), 1.4, 1.0), 'reed_a': (210, (.85, 1.75), .17, .72, .12, 0, (.010, .019), 2.6, 2.1), 'reed_b': (190, (.75, 1.60), .22, .88, .16, 0, (.009, .017), 2.6, 2.1), 'reed_g': (230, (.80, 1.55), .18, .28, .06, 0, (.010, .020), 2.6, 2.1)}
TUFTS.update({'tuft_w': (230, (.16, .42), .19, .26, .03, 0, (.004, .009), 1.4, 1.0), 'tuft_p': (230, (.16, .44), .19, .48, .06, 0, (.004, .009), 1.4, 1.0)})
# silky ears above the leaves, dense along the middle straight in May: count, height range, ear length, ear half width, colour, scatter of the colour
PLUMES = {'tuft_w': (74, (.38, .70), .085, .0085, (.80, .745, .60), .12), 'tuft_p': (92, (.36, .68), .095, .0065, (.63, .475, .405), .20)}
BROAD = {'broad_a': (17, (.45, .95), .17, (.105, .034), (.075, .125, .034), 1.5, 1.2), 'broad_b': (22, (.35, .80), .22, (.075, .040), (.095, .150, .040), 1.5, 1.2), 'broad_c': (12, (.70, 1.35), .16, (.130, .030), (.085, .125, .038), 1.8, 1.7)}


def job_tuft(name):
    reset(); setup(140); rng = np.random.default_rng(sum(map(ord, name)) + 7)
    if name in BROAD:                                      # leafy weeds: mugwort, goldenrod
        n, (h0, h1), r0, (ll, lw), col, W, Hm = BROAD[name]; root = np.column_stack((rng.normal(0, r0, (n, 2)), np.zeros(n))); h = rng.uniform(h0, h1, n) * (1 - .8 * np.clip(np.hypot(root[:, 0], root[:, 1]) - r0, 0, .5)); lean = root * [3.2, 3.2, 0]; stem = np.tile(np.array([.13, .13, .06]), (n, 1)); s = blades(rng, root, h, np.full(n, .008), rng.uniform(.10, .35, n), stem * .7, stem, seg=6, lean=lean); parts = [s]
        mid = s[0].reshape(n, -1, 2, 3).mean(2); k = rng.integers(62, 96, n); i = np.repeat(np.arange(n), k); t = rng.uniform(.12, 1, len(i)) ** .8 * 5.999; j = t.astype(int); f = (t - j)[:, None]; pos = mid[i, j] * (1 - f) + mid[i, j + 1] * f; a = rng.uniform(0, 2 * math.pi, len(i)); ax = unit(np.column_stack((np.cos(a), np.sin(a), rng.uniform(-.25, .7, len(i))))); size = rng.uniform(.6, 1.15, len(i)) * (1.15 - .55 * t / 6)
        c = leaf_colors(rng, len(i), col, .22, .14, .07); parts.append(leaf_quads(pos + ax * (ll * size)[:, None] * .5, ax, unit(rng.normal(0, .5, (len(i), 3)) + UP), ll * size, lw * size, c))
    else:
        n, (h0, h1), r0, dry, heads, flowers, (w0, w1), W, Hm = TUFTS[name]; root = np.column_stack((rng.normal(0, r0, (n, 2)), np.zeros(n))); q = np.hypot(root[:, 0], root[:, 1]) / r0; H = rng.uniform(h0, h1, n) * np.clip(1.12 - .20 * q, .5, 1.1); lean = root / r0 * [.9, .9, 0]
        isdry = (rng.random(n) < dry)[:, None]; base = np.where(isdry, STRAW * .72, GREEN_BLADE * .70); tip = np.where(isdry, STRAW * 1.15, GREEN_BLADE * 1.30); v = np.exp(rng.normal(0, .22, (n, 1))); bend = rng.uniform(.25, 1.25, n) * (.55 if name.startswith('reed') else .60); parts = [blades(rng, root, H, rng.uniform(w0, w1, n), bend, base * v, tip * v, seg=7, lean=lean)]
        m = int(n * heads * .5)
        if m:
            i = rng.integers(0, n, m); h = rng.uniform(h1 * .85, h1 * 1.18, m); c = np.tile(STRAW, (m, 1)) * rng.uniform(.75, 1.2, (m, 1)); s = blades(rng, root[i], h, np.full(m, .0045), rng.uniform(.08, .35, m), c * .8, c, lean=lean[i]); parts.append(s); tipv = s[0].reshape(m, -1, 3)[:, -3:-1].mean(1); k = 34; big = 2.0 if name.startswith('reed') else 1.0
            pos = np.repeat(tipv, k, 0) + np.column_stack((rng.normal(0, .013 * big, (m * k, 2)), rng.uniform(-.11 * big, .03, m * k))); parts.append(leaf_quads(pos, unit(rng.normal(0, .35, (m * k, 3)) + UP), unit(rng.normal(size=(m * k, 3))), np.full(m * k, .022 * big), np.full(m * k, .008 * big), np.repeat(c * 1.1, k, 0)))
        if flowers:
            r = np.column_stack((rng.normal(0, r0 * 1.2, (flowers, 2)), np.zeros(flowers))); h = rng.uniform(h0 * 1.4, h1 * 1.25, flowers); c = np.tile(GREEN_BLADE, (flowers, 1)); s = blades(rng, r, h, np.full(flowers, .005), rng.uniform(.03, .2, flowers), c, c); parts.append(s); tipv = s[0].reshape(flowers, -1, 3)[:, -2:].mean(1); k = 12
            a = np.tile(np.arange(k) * 2 * math.pi / k, flowers); ax = np.column_stack((np.cos(a), np.sin(a) * .7, np.sin(a) * .6 + .15)); parts.append(leaf_quads(np.repeat(tipv, k, 0), unit(ax), np.tile([0, -1.0, .4], (flowers * k, 1)), np.full(flowers * k, .027), np.full(flowers * k, .014), np.full((flowers * k, 3), .80)))
        if name in PLUMES:
            m, (p0, p1), pl, pw, pc, pv = PLUMES[name]; r = np.column_stack((rng.normal(0, r0 * 1.25, (m, 2)), np.zeros(m))); h = rng.uniform(p0, p1, m); c = np.tile(GREEN_BLADE * .6 + STRAW * .4, (m, 1)); s = blades(rng, r, h, np.full(m, .0042), rng.uniform(.03, .30, m), c * .8, c, seg=7, lean=r / r0 * [.5, .5, 0]); parts.append(s); top = s[0].reshape(m, -1, 2, 3).mean(2); k = 70
            t = rng.random((m, k)); tip, low = top[:, -1], top[:, -3]; d = unit(tip - low); L = pl * rng.uniform(.7, 1.3, m); pos = tip[:, None] - d[:, None] * (t * L[:, None])[..., None]; rad = pw * (.35 + 1.1 * np.sin(np.pi * np.clip(t, .06, .97)) ** .8) * rng.uniform(.75, 1.25, (m, 1)); a = rng.uniform(0, 2 * math.pi, (m, k)); off = np.stack((np.cos(a), np.sin(a), np.zeros_like(a)), -1) * (rad * rng.random((m, k)) ** .5)[..., None]
            q = m * k; col = np.asarray(pc) * np.exp(rng.normal(0, pv, (m, 1, 1)) + rng.normal(0, .10, (m, k, 1))) * np.array([1, 1 + .02 * 0, 1]); ax = unit((off / np.maximum(rad, 1e-5)[..., None] * .55 + d[:, None] * .9 + rng.normal(0, .16, (m, k, 3))).reshape(q, 3)); parts.append(leaf_quads((pos + off).reshape(q, 3), ax, unit(rng.normal(size=(q, 3)) + [0, -1.2, .3]), np.full(q, .017), np.full(q, .0062), np.clip(col, 0, .92).reshape(q, 3)))
    mesh_object('w', *join(parts), plant_material(.3)); shoot(name, (int(W * 512), int(Hm * 512)), W, Hm, (0, 0, Hm / 2 - .01), (0, 1, 0))


# ------------------------------------------------------------------ tileable ground (seen from above)
def wrap_instances(objs, tile):
    for o in objs:
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                if i or j:
                    d = bpy.data.objects.new(o.name + f'{i}{j}', o.data); d.location = (i * tile, j * tile, 0); bpy.context.scene.collection.objects.link(d)


def wrap_noise(rng, n, sigma):
    k = np.fft.fftfreq(n)[:, None] ** 2 + np.fft.fftfreq(n)[None] ** 2
    a = np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, n))) * np.exp(-2 * math.pi ** 2 * sigma ** 2 * k)).real; return a / a.std()


def ground_sheet(rng, tile, n, relief, col, var):
    h = sum(wrap_noise(rng, n, s) * w for s, w in relief); x = np.arange(n + 1) * tile / n; i = np.arange(n + 1) % n
    X, Y = np.meshgrid(x, x); Z = h[i][:, i]; tone = np.exp(var * (wrap_noise(rng, n, n / 14) * .7 + wrap_noise(rng, n, 1.2) * .6))[i][:, i]
    v = np.column_stack((X.ravel(), Y.ravel(), Z.ravel())); a = (np.arange(n)[:, None] * (n + 1) + np.arange(n)).ravel()
    return v, np.column_stack((a, a + 1, a + n + 2, a + n + 1)), np.asarray(col)[None] * tone.ravel()[:, None], h


def pebbles(rng, tile, count, r0, r1, col, var, h, grid):
    t = (1 + 5 ** .5) / 2; iv = unit(np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1.]]))
    fi = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    r = r0 * (r1 / r0) ** (rng.random(count) ** 1.7); p = rng.uniform(0, tile, (count, 2)); ij = (p / tile * grid).astype(int) % grid; z = h[ij[:, 1], ij[:, 0]] + r * rng.uniform(-.25, .25, count)
    a = rng.uniform(0, 2 * math.pi, count); ca, sa = np.cos(a), np.sin(a); s = rng.uniform(.65, 1.3, (count, 3)) * [1, 1, .7]; V = iv[None] * (1 + rng.normal(0, .12, (count, 12, 1))) * s[:, None] * r[:, None, None]
    X = V[..., 0] * ca[:, None] - V[..., 1] * sa[:, None]; Y = V[..., 0] * sa[:, None] + V[..., 1] * ca[:, None]
    v = np.stack((X + p[:, :1], Y + p[:, 1:], V[..., 2] + z[:, None]), -1).reshape(-1, 3); c = np.asarray(col)[None] * np.exp(rng.normal(0, var, (count, 1))) * (1 + rng.normal(0, .05, (count, 3)))
    return v, (np.arange(count)[:, None, None] * 12 + fi[None]).reshape(-1, 3), np.repeat(c, 12, 0)


def lawn(rng, tile, count, h0, h1, width, bend, dry, clump, tint=1.0):
    root = rng.uniform(0, tile, (count, 2)); n = 128; field = wrap_noise(rng, n, 7); field2 = wrap_noise(rng, n, 4); ij = (root / tile * n).astype(int) % n; f = field[ij[:, 1], ij[:, 0]]; g = field2[ij[:, 1], ij[:, 0]]
    keep = rng.random(count) < np.clip(1 + clump * g, .15, 1); root, f, g = root[keep], f[keep], g[keep]; m = len(root)
    H = rng.uniform(h0, h1, m) * np.clip(1 + .25 * g, .5, 1.6); d = (rng.random(m) < np.clip(dry + .16 * f, .02, .98))[:, None]
    v = np.exp(rng.normal(0, .22, (m, 1))) * tint; base = np.where(d, STRAW * .7, GREEN_BLADE * .62) * v; tip = np.where(d, STRAW * 1.1, GREEN_BLADE * 1.35) * v
    return blades(rng, np.column_stack((root, np.zeros(m))), H, rng.uniform(*width, m), rng.uniform(.6, 1.5, m) * bend, base, tip, 4)


GROUND = {'g_grass': 2.4, 'g_weed': 3.2, 'g_soil': 3.2, 'g_gravel': 2.4, 'g_canopy': 40.0}


def job_ground(name):
    tile = GROUND[name]; reset(); setup(96, False); rng = np.random.default_rng(sum(map(ord, name))); objs = []; dull = plant_material(0); leafy = plant_material(.25)
    if name == 'g_grass':
        v, f, c, _ = ground_sheet(rng, tile, 256, ((9, .006), (2, .002)), (.075, .058, .034), .25); objs += [mesh_object('s', v, f, c, dull), mesh_object('l', *lawn(rng, tile, 62000, .05, .13, (.0028, .0052), .95, .20, .35), leafy)]
    elif name == 'g_weed':
        v, f, c, _ = ground_sheet(rng, tile, 256, ((9, .010), (2, .003)), (.095, .070, .040), .25); objs += [mesh_object('s', v, f, c, dull), mesh_object('l', *lawn(rng, tile, 46000, .12, .36, (.004, .009), 1.25, .52, .55), leafy)]
    elif name == 'g_soil':
        v, f, c, h = ground_sheet(rng, tile, 512, ((40, .022), (9, .007), (2, .0026)), (.175, .118, .068), .22); objs += [mesh_object('s', v, f, c, dull)]
        objs += [mesh_object('p', *pebbles(rng, tile, 5200, .004, .030, (.20, .155, .105), .25, h, 512), dull), mesh_object('l', *lawn(rng, tile, 5200, .05, .22, (.003, .007), 1.1, .72, 1.6), leafy)]
    elif name == 'g_gravel':
        v, f, c, h = ground_sheet(rng, tile, 512, ((30, .008), (4, .003)), (.215, .185, .145), .16); objs += [mesh_object('s', v, f, c, dull), mesh_object('p', *pebbles(rng, tile, 21000, .004, .021, (.30, .27, .225), .27, h, 512), dull)]
    else:   # forest canopy from above, for the ground below far woods
        v, f, c, _ = ground_sheet(rng, tile, 64, ((6, .3),), (.012, .018, .008), .2); objs += [mesh_object('s', v, f, c, dull)]; kinds = []
        for k in ('konara_a', 'konara_b', 'kashi_a', 'kashi_b', 'edge_a'):
            wood, fol = tree_parts(dict(TREES[k], N=700, K=40, leaf=(.17, .09))); o = mesh_object(k, *join(fol), leafy); kinds.append(o.data); bpy.data.objects.remove(o)
        m = 7
        for i in range(m):
            for j in range(m):
                o = bpy.data.objects.new('t', kinds[rng.integers(5)]); o.location = ((i + .5 + rng.uniform(-.38, .38)) * tile / m, (j + .5 + rng.uniform(-.38, .38)) * tile / m, rng.uniform(-6.5, -3)); o.rotation_euler = (0, 0, rng.uniform(0, 6.28)); o.scale = (rng.uniform(.85, 1.15),) * 3
                bpy.context.scene.collection.objects.link(o)
                for a in (-1, 0, 1):
                    for b in (-1, 0, 1):
                        if a or b: d = o.copy(); d.location.x += a * tile; d.location.y += b * tile; bpy.context.scene.collection.objects.link(d)
    wrap_instances(objs, tile); shoot(name, (2048, 2048), tile, tile, (tile / 2, tile / 2, 0), (0, 0, -1), {'tile_m': tile})


if __name__ == '__main__':
    for job in sys.argv[sys.argv.index('--') + 1:]:
        t0 = time.time()
        (job_tree if job in TREES else job_wild if job in WILD else job_spray if job in SPRAYS else job_weed if job in WEEDS else job_tuft if job in TUFTS or job in BROAD else job_ground)(job)
        print('JOB', job, round(time.time() - t0, 1), 's', flush=True)
