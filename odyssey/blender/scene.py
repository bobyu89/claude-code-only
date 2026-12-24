"""Builds the Troy shot in Blender (Cycles) and renders beauty + depth per frame.

usage: blender --background --python scene.py -- WORKDIR ASSETS START END STEP [--scale 100] [--spp 40] [--tag beauty]
"""
import argparse, math, os, sys, time
import bpy
import numpy as np
from mathutils import Matrix
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')]
import geo, layout as L

ap = argparse.ArgumentParser()
ap.add_argument('work'); ap.add_argument('assets')
ap.add_argument('start', type=int); ap.add_argument('end', type=int); ap.add_argument('step', type=int)
ap.add_argument('--scale', type=int, default=100); ap.add_argument('--spp', type=int, default=40)
ap.add_argument('--tag', default='beauty'); ap.add_argument('--save'); ap.add_argument('--thr', type=float, default=.07); ap.add_argument('--mins', type=int, default=7); ap.add_argument('--frames')
A = ap.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else None)

bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene
rng = np.random.default_rng(L.SEED)


# ------------------------------------------------------------------ helpers
def coll(name):
    c = bpy.data.collections.new(name)
    S.collection.children.link(c)
    return c


def mesh_from(name, m, mats, smooth=False):
    v = m.verts() if isinstance(m, geo.Mesh) else m[0]
    f, mi = (m.f, m.m) if isinstance(m, geo.Mesh) else (m[1], None)
    me = bpy.data.meshes.new(name)
    cnt = np.fromiter((len(q) for q in f), np.int32, len(f))
    li = np.fromiter((i for q in f for i in q), np.int32, int(cnt.sum()))
    me.vertices.add(len(v)); me.loops.add(len(li)); me.polygons.add(len(f))
    me.vertices.foreach_set('co', np.asarray(v, np.float32).ravel())
    me.loops.foreach_set('vertex_index', li)
    me.polygons.foreach_set('loop_start', np.concatenate([[0], np.cumsum(cnt)[:-1]]).astype(np.int32))
    if mi is not None:
        me.polygons.foreach_set('material_index', np.asarray(mi, np.int32))
    me.polygons.foreach_set('use_smooth', np.full(len(f), smooth))
    for q in mats:
        me.materials.append(q)
    me.update(calc_edges=True)
    return me


def grid_mesh(name, V, nx, ny, mat):
    me = bpy.data.meshes.new(name)
    i = (np.arange(ny - 1)[:, None] * nx + np.arange(nx - 1)[None]).ravel()
    q = np.stack([i, i + 1, i + 1 + nx, i + nx], 1).astype(np.int32)
    me.vertices.add(nx * ny); me.loops.add(q.size); me.polygons.add(len(q))
    me.vertices.foreach_set('co', V.astype(np.float32).ravel())
    me.loops.foreach_set('vertex_index', q.ravel())
    me.polygons.foreach_set('loop_start', np.arange(0, q.size, 4, dtype=np.int32))
    me.polygons.foreach_set('use_smooth', np.ones(len(q), bool))
    me.materials.append(mat)
    me.update(calc_edges=True)
    return me


def obj(name, me, c, loc=(0, 0, 0), rot=(0, 0, 0), s=1.0):
    o = bpy.data.objects.new(name, me)
    o.location, o.rotation_euler, o.scale = loc, rot, (s, s, s) if np.isscalar(s) else s
    c.objects.link(o)
    return o


class Mat:
    """Tiny node-graph helper."""

    def __init__(self, name):
        self.m = bpy.data.materials.new(name)
        self.m.use_nodes = True
        self.t = self.m.node_tree
        self.b = next(n for n in self.t.nodes if n.type == 'BSDF_PRINCIPLED')
        self.out = next(n for n in self.t.nodes if n.type == 'OUTPUT_MATERIAL')

    def n(self, kind, **kw):
        q = self.t.nodes.new('ShaderNode' + kind)
        for k, v in kw.items():
            setattr(q, k, v)
        return q

    def link(self, a, b):
        self.t.links.new(a, b)

    def setv(self, sock, v):
        if hasattr(v, 'links'):
            self.link(v, sock)
        else:
            sock.default_value = (*v, 1) if isinstance(v, (tuple, list)) and len(v) == 3 and sock.type == 'RGBA' else v

    def math(self, op, a, b=0.0, c=None, clamp=False):
        q = self.n('Math', operation=op, use_clamp=clamp)
        self.setv(q.inputs[0], a); self.setv(q.inputs[1], b)
        if c is not None:
            self.setv(q.inputs[2], c)
        return q.outputs[0]

    def mix(self, f, a, b, mode='MIX'):
        q = self.n('Mix', data_type='RGBA', blend_type=mode)
        self.setv(q.inputs[0], f)
        i = [s for s in q.inputs if s.type == 'RGBA']
        self.setv(i[0], a); self.setv(i[1], b)
        return next(s for s in q.outputs if s.type == 'RGBA')

    def ramp(self, f, lo, hi):
        q = self.n('MapRange', interpolation_type='SMOOTHSTEP')
        self.setv(q.inputs[0], f); q.inputs[1].default_value, q.inputs[2].default_value = lo, hi
        return q.outputs[0]

    def noise(self, co, scale, detail=4, rough=.55):
        q = self.n('TexNoise')
        self.setv(q.inputs['Vector'], co)
        q.inputs['Scale'].default_value, q.inputs['Detail'].default_value, q.inputs['Roughness'].default_value = scale, detail, rough
        return q.outputs[0]

    def tex(self, name, kind, co, metres, box=True):
        p = f'{A.assets}/{name}_{kind}.jpg'
        im = bpy.data.images.load(p, check_existing=True)
        im.colorspace_settings.name = 'sRGB' if kind == 'Diffuse' else 'Non-Color'
        mp = self.n('Mapping'); self.setv(mp.inputs['Vector'], co); mp.inputs['Scale'].default_value = (1 / metres,) * 3
        q = self.n('TexImage', image=im)
        if box:
            q.projection, q.projection_blend = 'BOX', .25
        self.link(mp.outputs[0], q.inputs[0])
        return q.outputs[0]

    def hsv(self, c, h=.5, s=1.0, v=1.0):
        q = self.n('HueSaturation'); q.inputs['Hue'].default_value = h; q.inputs['Saturation'].default_value = s
        self.setv(q.inputs['Value'], v); self.setv(q.inputs['Color'], c)
        return q.outputs[0]

    def bump(self, h, strength, dist):
        q = self.n('Bump'); q.inputs['Strength'].default_value = strength; q.inputs['Distance'].default_value = dist
        self.setv(q.inputs['Height'], h); self.link(q.outputs[0], self.b.inputs['Normal'])
        return self

    def done(self, col=None, rough=None, emit=None, estr=None):
        if col is not None: self.setv(self.b.inputs['Base Color'], col)
        if rough is not None: self.setv(self.b.inputs['Roughness'], rough)
        if emit is not None: self.setv(self.b.inputs['Emission Color'], emit)
        if estr is not None: self.setv(self.b.inputs['Emission Strength'], estr)
        return self.m


def objco(m): return m.n('TexCoord').outputs['Object']
def world(m): return m.n('NewGeometry').outputs['Position']
def rnd(m): return m.n('ObjectInfo').outputs['Random']


def soot(m, col, amount=.75, scale=.13):
    """Darken by world-space smoke staining."""
    f = m.ramp(m.noise(world(m), scale, 5), .42, .68)
    return m.mix(m.math('MULTIPLY', f, amount), col, (.012, .010, .009))


def textured(name, tex, metres, tint=(1, 1, 1), sat=1.0, val=1.0, stain=.5, bump=.6, dist=.05, vary=.3, rough=None):
    m = Mat(name); co = objco(m)
    c = m.hsv(m.tex(tex, 'Diffuse', co, metres), s=sat, v=m.math('ADD', m.math('MULTIPLY', rnd(m), vary), val - vary / 2))
    c = m.mix(1.0, c, tint, 'MULTIPLY')
    m.bump(m.tex(tex, 'Displacement', co, metres), bump, dist)
    return m.done(soot(m, c, stain), rough if rough is not None else m.tex(tex, 'Rough', co, metres))


def ember_mat(name, base, strength, lo=.52, hi=.72, scale=.9):
    m = Mat(name); co = world(m)
    n = m.noise(co, scale, 6, .62)
    f = m.ramp(n, lo, hi)
    m.bump(n, .8, .3)
    e = m.mix(f, (1.0, .10, .008), (1.0, .42, .08))
    return m.done(base, .95, e, m.math('MULTIPLY', m.math('POWER', f, 2.0), strength))


# ------------------------------------------------------------------ materials
M_wall = textured('mudbrick', 'worn_plaster_wall', 3.2, (1.0, .84, .66), .7, .95, .55)
def roof_mat():
    m = Mat('clay roof'); co = objco(m); wp = world(m)
    c = m.hsv(m.tex('brown_mud_dry', 'Diffuse', co, 4.0), s=.7, v=m.math('ADD', m.math('MULTIPLY', rnd(m), .75), .75))
    c = m.mix(m.math('MULTIPLY', m.ramp(m.noise(wp, .42, 6, .6), .48, .60), .62), c, (.40, .33, .25))      # fresh plaster
    c = m.mix(m.math('MULTIPLY', m.ramp(m.noise(wp, .75, 6, .65), .52, .66), .75), c, (.055, .042, .032))    # damp and soot
    c = m.mix(m.ramp(m.noise(wp, 5.5, 3, .7), .60, .70), c, (.30, .22, .11))                                 # straw temper
    m.bump(m.math('ADD', m.tex('brown_mud_dry', 'Displacement', co, 4.0), m.noise(wp, 1.4, 5)), 1.0, .12)
    return m.done(soot(m, c, .55), .92)


M_roof = roof_mat()
M_wood = textured('timber', 'raw_plank_wall', 2.0, (.75, .6, .48), .8, .75, .4)
M_stone = textured('limestone', 'medieval_blocks_05', 5.2, (.95, .90, .82), .55, .85, .45, 1.0, .18, .1)
M_brick = textured('breastwork', 'worn_plaster_wall', 4.0, (.98, .80, .62), .8, .9, .45)
M_walk = textured('wall walk', 'brown_mud_dry', 3.0, (.95, .88, .78), .6, 1.1, .5)
M_char = Mat('charcoal'); M_char.bump(M_char.noise(objco(M_char), 3, 5), .8, .1); M_char = M_char.done((.014, .012, .011), .85)
M_ember = ember_mat('embers', (.012, .010, .009), 7.0)
M_clay = Mat('terracotta'); M_clay = M_clay.done(M_clay.mix(rnd(M_clay), (.42, .17, .08), (.30, .16, .09)), .6)
_c = Mat('dyed cloth'); _r = _c.n('ValToRGB'); _c.link(rnd(_c), _r.inputs[0]); _r.color_ramp.interpolation = 'CONSTANT'
for i, c in enumerate([(.42, .05, .03), (.50, .36, .16), (.07, .10, .22), (.52, .44, .32), (.36, .12, .05), (.16, .20, .10)]):
    e = _r.color_ramp.elements[i] if i < 2 else _r.color_ramp.elements.new(i / 6)
    e.position, e.color = i / 6, (*c, 1)
M_cloth = _c.done(_r.outputs[0], .9)
BLD = [M_wall, M_roof, M_wood, M_cloth, M_clay, M_char, M_ember]


def ground_mat():
    m = Mat('ground'); p = world(m)
    at = lambda n: m.n('Attribute', attribute_name=n).outputs['Fac']
    big = m.noise(p, .018, 5); small = m.noise(p, .25, 5)
    grass = m.hsv(m.tex('aerial_grass_rock', 'Diffuse', p, 17, False), h=.47, s=.55, v=.75)
    rp = m.n('Mapping'); m.link(p, rp.inputs[0]); rp.inputs['Rotation'].default_value = (0, 0, 1.1)
    dirt = m.mix(m.ramp(m.noise(p, .05, 5), .42, .58), m.tex('dirt_aerial_02', 'Diffuse', p, 23, False), m.tex('dirt_aerial_02', 'Diffuse', rp.outputs[0], 41, False))
    dirt = m.mix(.45, m.hsv(dirt, s=.8, v=.95), m.hsv(m.tex('brown_mud_dry', 'Diffuse', p, 6, False), s=.8, v=.8))
    pave = m.hsv(m.tex('medieval_blocks_05', 'Diffuse', p, 7.5, False), s=.5, v=.62)
    rocks = m.hsv(m.tex('aerial_rocks_02', 'Diffuse', p, 46, False), s=.45, v=.8)
    sand = m.hsv(m.tex('aerial_beach_01', 'Diffuse', p, 26, False), h=.49, s=1.3, v=.72)
    burn = m.hsv(m.tex('burned_ground_01', 'Diffuse', p, 5, False), s=.7, v=.55)
    c = m.mix(m.ramp(big, .44, .60), grass, dirt)
    nz = m.n('SeparateXYZ'); m.link(m.n('NewGeometry').outputs['Normal'], nz.inputs[0])
    c = m.mix(m.ramp(m.math('ADD', nz.outputs[2], m.math('MULTIPLY', small, .25)), 1.06, .93), c, rocks)
    c = m.mix(m.math('ADD', at('city'), m.math('MULTIPLY', m.math('SUBTRACT', small, .5), .8), clamp=True), c, dirt)
    c = m.mix(m.ramp(m.math('ADD', at('shore'), m.math('MULTIPLY', small, 14)), 58, 40), c, sand)
    c = m.mix(m.math('MULTIPLY', at('street'), .5), c, m.hsv(dirt, s=.6, v=1.35))
    pv = m.ramp(m.math('ADD', at('pave'), m.math('MULTIPLY', m.math('SUBTRACT', small, .5), 1.5)), .42, .58)
    c = m.mix(pv, c, pave)
    c = m.mix(m.math('MULTIPLY', at('city'), m.math('MULTIPLY', m.ramp(m.noise(p, .11, 7, .66), .48, .66), .72)), c, (.030, .024, .020))   # trampled ash
    c = m.mix(m.ramp(m.math('ADD', at('burn'), m.math('MULTIPLY', small, .5)), .55, .95), c, burn)
    wet = m.ramp(m.math('ADD', at('shore'), m.math('MULTIPLY', small, 3)), 9, 3)
    c = m.mix(m.math('MULTIPLY', wet, .62), c, (.012, .011, .010))
    h = m.mix(m.ramp(at('shore'), 60, 45), m.tex('dirt_aerial_02', 'Displacement', p, 23, False), m.tex('aerial_beach_01', 'Displacement', p, 26, False))
    h = m.mix(pv, h, m.hsv(m.tex('medieval_blocks_05', 'Displacement', p, 7.5, False), v=.6))
    m.bump(m.math('ADD', h, m.math('MULTIPLY', m.noise(p, .9, 6), .7)), .8, .5)
    ef = m.math('MULTIPLY', m.ramp(at('burn'), .78, 1.0), m.ramp(m.noise(p, .5, 7, .65), .58, .74))
    return m.done(c, m.math('SUBTRACT', .92, m.math('MULTIPLY', wet, .68)), (1.0, .16, .02), m.math('MULTIPLY', ef, 3.0))


def write_ripples(fr):
    import OpenImageIO as oiio
    r = np.fromfile(f'{A.work}/ocean/{fr:04d}_b.f16', np.float16).reshape(512, 512)[::-1].astype(np.float32)
    o = oiio.ImageOutput.create('x.exr'); s = oiio.ImageSpec(512, 512, 3, 'float'); s.attribute('compression', 'zips')
    p = ripples(fr)
    if not o.open(p, s) or not o.write_image(np.stack([r, r, r], -1)) or not o.close():
        raise RuntimeError(o.geterror())


ripples = lambda fr: f'{A.work}/ripples_{A.tag}_{os.getpid()}_{fr:04d}.exr'      # a new name each frame: Cycles keeps pictures by name
SEA0 = 78                                             # first frame with water in view
F0 = max(A.start, SEA0) if not A.frames else max(SEA0, min([int(q) for q in A.frames.split(',') if int(q) >= SEA0] or [SEA0]))


def water_mat():
    m = Mat('sea')
    uv = m.n('UVMap', uv_map='foam').outputs[0]
    img = bpy.data.images.load(f'{A.work}/ocean/{F0:04d}_foam.tif'); img.colorspace_settings.name = 'Non-Color'
    ft = m.n('TexImage', image=img, extension='CLIP'); m.link(uv, ft.inputs[0])
    p = world(m)
    far = m.n('Attribute', attribute_name='far').outputs['Fac']
    # distant whitecaps where the simulated foam map ends
    wc = m.math('MULTIPLY', m.math('MULTIPLY', m.ramp(m.noise(p, .05, 9, .68), .66, .74), far), .5)
    foam = m.math('MAXIMUM', ft.outputs[0], wc)
    write_ripples(F0)
    rip = bpy.data.images.load(ripples(F0)); rip.colorspace_settings.name = 'Non-Color'
    mp = m.n('Mapping'); m.link(p, mp.inputs[0]); mp.inputs['Scale'].default_value = (1 / 47,) * 3
    r1 = m.n('TexImage', image=rip); m.link(mp.outputs[0], r1.inputs[0])
    mp2 = m.n('Mapping'); m.link(p, mp2.inputs[0]); mp2.inputs['Scale'].default_value = (1 / 113,) * 3; mp2.inputs['Rotation'].default_value = (0, 0, .5)
    r2 = m.n('TexImage', image=rip); m.link(mp2.outputs[0], r2.inputs[0])
    hh = m.math('ADD', r1.outputs[0], m.math('MULTIPLY', r2.outputs[0], 2.0))
    hh = m.math('ADD', hh, m.math('MULTIPLY', m.math('MULTIPLY', m.noise(p, .06, 5), far), 3.2))
    hh = m.math('ADD', hh, m.math('MULTIPLY', foam, .12))
    m.bump(hh, 1.0, 1.0)
    dep = m.n('Attribute', attribute_name='depth').outputs['Fac']
    deep = m.mix(m.ramp(dep, 7, .2), (.0022, .0105, .0165), (.020, .060, .062))
    col = m.mix(foam, deep, (.74, .77, .78))
    m.b.inputs['IOR'].default_value = 1.333
    return m.done(col, m.math('ADD', m.math('ADD', .125, m.math('MULTIPLY', foam, .6)), m.math('MULTIPLY', far, .10))), img, rip


# ------------------------------------------------------------------ terrain
C_land, C_sea, C_ships = coll('land'), coll('sea'), coll('ships')
Z, D = L.terrain()
FI = L.fires()
sx, sy = slice(60, 941), slice(0, 860)
gx, gy = np.meshgrid(L.TX0 + np.arange(L.TNX)[sx], L.TY0 + np.arange(L.TNY)[sy])
z = Z[sy, sx]
me = grid_mesh('terrain', np.stack([gx, gy, z], -1), z.shape[1], z.shape[0], ground_mat())
R = np.hypot(gx / 1.12, gy)
city = np.clip(1.25 - L.smooth(120, 235, np.hypot(gx, gy * 1.05)), 0, 1) * L.smooth(48, 75, D[sy, sx])
th = np.arctan2(gy, gx)
street = np.exp(-(np.abs((th * 5 / math.pi + .5 + .10 * np.sin(R * .05)) % 1 - .5) * R * math.pi / 5 / 3.0) ** 2) * L.smooth(24, 40, R) * (R < 230) + np.exp(-((R - 26) / 9) ** 2) * .8
burn = np.zeros_like(z)
for f in FI:
    burn = np.maximum(burn, np.exp(-((gx - f['x']) ** 2 + (gy - f['y'] - f['size'] * .08) ** 2) / (f['size'] * .30) ** 2) * (1 if not f.get('horse') else .72))
pave = np.maximum(1 - L.smooth(23, 31, np.hypot(gx / 1.05, gy + 4)), .8 * np.clip(street, 0, 1) * (R < 96))
for n, a in dict(pave=pave, city=city, shore=D[sy, sx], street=np.clip(street, 0, 1), burn=burn).items():
    me.attributes.new(n, 'FLOAT', 'POINT').data.foreach_set('value', a.astype(np.float32).ravel())
obj('terrain', me, C_land)

# ------------------------------------------------------------------ walls, palace, houses
obj('citadel wall', mesh_from('citadel wall', geo.citadel_wall(L.ground), [M_stone, M_brick, M_walk, M_wood]), C_land)
PAL = [M_brick, M_roof, M_wood, M_cloth, M_clay, M_char, M_ember]
blocks = []
for (x, y, w, d, r, b) in [(-50, 34, 17, 36, .35, True), (-20, 54, 13, 26, 1.75, False), (52, 26, 15, 32, -.5, True), (-62, -14, 12, 24, 1.3, True), (40, -52, 12, 26, 2.2, False), (18, 62, 11, 20, 1.45, False)]:
    obj('megaron', mesh_from('megaron', geo.megaron(rng, w, d, rng.uniform(7, 9), b), PAL), C_land, (x, y, float(L.ground(x, y)) + .5), (0, 0, r))
    blocks.append((x, y, .5 * math.hypot(w, d) * .82 + 3))
H_ok = [mesh_from(f'house{i}', geo.house(rng), BLD) for i in range(18)]
H_bad = [mesh_from(f'ruin{i}', geo.house(rng, True), BLD) for i in range(9)]
spots = []
for r0 in (37, 50, 63, 76):
    n = int(2 * math.pi * r0 * 1.05 / 13.2)
    for k in range(n):
        a = 2 * math.pi * (k + rng.uniform(-.12, .12)) / n + r0
        spots.append((r0 * 1.12 * math.cos(a), r0 * math.sin(a), a + math.pi / 2 + rng.normal(0, .08), 0))
cand = rng.uniform((-245, -215), (245, 172), (9000, 2))
keep = []
for x, y in cand:
    r = math.hypot(x / 1.12, y)
    a = math.atan2(y, x)
    dl = L.ground(x, y)
    if r < 107 or r > 232 or rng.random() < ((r - 125) / 125) ** 2 or dl < 6.2:
        continue
    j, i = int(y - L.TY0), int(x - L.TX0)
    if D[j, i] < 58:
        continue
    if abs((a * 5 / math.pi + .5 + .10 * math.sin(r * .05)) % 1 - .5) * r * math.pi / 5 < 6.0:
        continue
    if all((x - u) ** 2 + (y - v) ** 2 > 12.6 ** 2 for u, v in keep):
        keep.append((x, y))
spots += [(x, y, math.atan2(y, x) + math.pi / 2 + rng.normal(0, .16), 1) for x, y in keep]
nh = 0
for x, y, a, out in spots:
    if any((x - u) ** 2 + (y - v) ** 2 < q * q for u, v, q in blocks) or math.hypot(x, y + 5) < 29:
        continue
    hot = max(math.exp(-((x - f['x']) ** 2 + (y - f['y']) ** 2) / (f['size'] * .36) ** 2) for f in FI)
    bad = rng.random() < hot * 1.3 + .08
    me = (H_bad if bad else H_ok)[rng.integers(0, 9 if bad else 18)]
    gz = min(float(L.ground(x + u, y + v)) for u in (-3, 3) for v in (-3, 3))
    obj('house', me, C_land, (x, y, gz + .2), (0, 0, a + rng.integers(0, 2) * math.pi), (rng.uniform(.88, 1.12), rng.uniform(.88, 1.12), rng.uniform(.9, 1.15)))
    nh += 1

DB = [mesh_from(f'debris{i}', geo.debris(rng), BLD) for i in range(14)]
for k in range(1150):
    if k < 90: a, r = rng.uniform(0, 6.283), rng.uniform(19, 30)
    else: a, r = rng.uniform(0, 6.283), math.sqrt(rng.uniform(30 ** 2, 225 ** 2))
    x, y = r * 1.05 * math.cos(a), r * math.sin(a)
    if D[int(y - L.TY0), int(x - L.TX0)] < 50 or 86 < math.hypot(x / 1.12, y) < 102: continue
    obj('debris', DB[rng.integers(0, 14)], C_land, (x, y, float(L.ground(x, y))), (0, 0, rng.uniform(0, 6.3)), rng.uniform(.7, 1.5))

# ------------------------------------------------------------------ vegetation, rocks, camp
M_bark = Mat('bark').done((.07, .05, .035), .9)
_l = Mat('leaves'); _l.b.inputs['Subsurface Weight'].default_value = 0
M_leaf = _l.done(_l.mix(rnd(_l), (.055, .075, .030), (.030, .050, .022)), .7)
T = [mesh_from(f'olive{i}', geo.tree(rng, 0), [M_bark, M_leaf]) for i in range(4)] + [mesh_from(f'cypress{i}', geo.tree(rng, 1), [M_bark, M_leaf]) for i in range(2)]
house_xy = np.array([(s[0], s[1]) for s in spots])
nt = 0
for x, y in rng.uniform((-420, -400), (420, 200), (5200, 2)):
    r = math.hypot(x / 1.12, y)
    j, i = int(y - L.TY0), int(x - L.TX0)
    if (r < 114) or D[j, i] < 46 or rng.random() > (.16 if r < 230 else .42) or ((house_xy - (x, y)) ** 2).sum(1).min() < 64:
        continue
    obj('tree', T[rng.integers(0, 4) if rng.random() < .82 else rng.integers(4, 6)], C_land, (x, y, float(L.ground(x, y))), (0, 0, rng.uniform(0, 6.3)), rng.uniform(.8, 1.5)); nt += 1
M_rock = textured('sea rock', 'aerial_rocks_02', 9, (.62, .60, .58), .4, .7, .3, 1, .3, .3)
RK = [mesh_from(f'rock{i}', geo.rock(rng), [M_rock]) for i in range(8)]
for _ in range(420):
    x = rng.uniform(-300, 300)
    y = 214 + rng.normal(0, 13) + 16 * math.sin(x / 63 + .6) + 9 * math.sin(x / 24)
    if abs(x) < 70 and rng.random() < .75:
        continue
    s = rng.uniform(.4, 1.6) ** 2 * (1.7 if abs(x) > 90 else .7)
    obj('rock', RK[rng.integers(0, 8)], C_land, (x, y, float(L.ground(x, y)) + .1 * s), rng.uniform(0, 6, 3), s)

M_hull = textured('pitch-black hull', 'weathered_brown_planks', 2.4, (.10, .085, .075), .5, .9, .2, .8, .05, .2, .42)
M_deck = textured('deck', 'weathered_brown_planks', 2.0, (.95, .80, .62), .7, 1.05, .15)
M_trim = Mat('ochre trim').done((.40, .10, .035), .5)
M_rope = Mat('rope and spars').done((.20, .13, .075), .8)
M_eye = Mat('painted eye').done((.80, .78, .70), .5)
_s = Mat('shields'); _v = _s.n('ValToRGB'); _s.link(_s.noise(objco(_s), .9, 0), _v.inputs[0]); _v.color_ramp.interpolation = 'CONSTANT'
for i, (p, c) in enumerate([(0, (.48, .26, .08)), (.42, (.36, .04, .02)), (.52, (.60, .50, .36)), (.6, (.50, .30, .10))]):
    e = _v.color_ramp.elements[i] if i < 2 else _v.color_ramp.elements.new(p)
    e.position, e.color = p, (*c, 1)
_s.b.inputs['Metallic'].default_value = .55
M_shield = _s.done(_v.outputs[0], .35)
M_flame = Mat('ship fire').done((0, 0, 0), 1, (1.0, .36, .07), 26.0)


def sail_mat(flag):
    m = Mat('sail flagship' if flag else 'sail'); co = objco(m)
    sp = m.n('SeparateXYZ'); m.link(co, sp.inputs[0]); X, Z_ = sp.outputs[0], sp.outputs[2]
    linen = m.mix(m.noise(co, .7, 6), (.50, .41, .29), (.66, .57, .43))
    linen = m.mix(m.math('MULTIPLY', m.ramp(m.noise(co, .35, 5), .5, .75), .55), linen, (.16, .12, .08))
    seam = m.ramp(m.math('ABSOLUTE', m.math('SUBTRACT', m.math('FRACT', m.math('MULTIPLY', X, .72)), .5)), .035, .012)
    red = (.36, .035, .020)
    if flag:      # dolphin, the emblem ancient writers give Odysseus' shield, inside a disc
        im = bpy.data.images.load(f'{A.work}/dolphin.png'); im.colorspace_settings.name = 'Non-Color'
        cb = m.n('CombineXYZ'); m.link(m.math('ADD', m.math('DIVIDE', X, 7.6), .5), cb.inputs[0]); m.link(m.math('ADD', m.math('DIVIDE', m.math('SUBTRACT', Z_, 6.6), 6.6), .5), cb.inputs[1])
        ti = m.n('TexImage', image=im, extension='CLIP'); m.link(cb.outputs[0], ti.inputs[0])
        linen = m.mix(ti.outputs[0], linen, red)
        edge = m.ramp(m.math('ABSOLUTE', X), 4.55, 4.6)
        linen = m.mix(edge, linen, red)
    else:
        st = m.math('SUBTRACT', m.math('ABSOLUTE', m.math('SUBTRACT', m.math('FRACT', m.math('MULTIPLY', X, .30)), .5)), 0.0)
        st = m.ramp(st, .20, .215)
        linen = m.mix(m.math('MULTIPLY', st, m.math('GREATER_THAN', rnd(m), .38)), linen, red)
    c = m.mix(m.math('MULTIPLY', seam, .5), linen, (.10, .07, .05))
    m.bump(m.noise(co, 2.2, 5), .5, .12)
    b = m.n('BsdfTranslucent'); m.setv(b.inputs[0], c)
    mx = m.n('MixShader'); mx.inputs[0].default_value = .36
    m.done(c, .85)
    m.link(m.b.outputs[0], mx.inputs[1]); m.link(b.outputs[0], mx.inputs[2]); m.link(mx.outputs[0], m.out.inputs[0])
    return m.m


SM = lambda f: [M_hull, M_deck, M_trim, sail_mat(f), M_rope, M_shield, M_eye, M_clay, M_flame]
plain = SM(False)
for x, y, r, tl in [(-64, 186, .2, .22), (-30, 190, -.1, -.2), (52, 182, -.3, .25), (84, 190, .1, -.2), (112, 202, .35, .2), (-122, 198, .3, .2), (24, 193, .06, .18)]:
    obj('beached hull', mesh_from('beached hull', geo.ship(rng, sail=False), plain), C_land, (x, y, float(L.ground(x, y)) + .95), (0, tl, r))
M_skin = Mat('skin').done((.34, .18, .11), .6)
_t = Mat('tunics'); M_tunic = _t.done(_t.mix(_t.noise(world(_t), .5, 0), (.50, .40, .28), (.28, .07, .04)), .9)
_k = Mat('cloaks'); M_cloak = _k.done(_k.mix(rnd(_k), (.030, .022, .020), (.10, .030, .018)), .95)
M_torch = Mat('torch').done((0, 0, 0), 1, (1.0, .38, .08), 34.0)
PE = []
for i in range(10):
    m = geo.Mesh(); geo.figure(m, 0, 0, 0, rng, stride=[.12, .34, -.34][i % 3], s=1.5)
    m.tube([(0, .05, 2.5), (0, .02, 2.2), (0, -.18, 1.3), (0, -.42, .35)], [.16, .34, .46, .62], 9, 0)       # cloak
    if i % 4 == 0:       # torch bearer
        m.tube([(.45, .3, 1.7), (.55, .5, 2.9)], .05, 5, 0); m.tube([(.55, .5, 2.8), (.55, .5, 3.1), (.5, .3, 3.8)], [.16, .26, .02], 7, 2)
    PE.append(mesh_from(f'person{i}', m, [M_cloak, M_skin, M_torch]))
people = []
for k in range(640):
    if k < 230:      # crowd ringing the horse, scattering when it falls
        a, r = rng.uniform(0, 2 * math.pi), rng.uniform(17, 28)
        x, y = 1 + r * math.cos(a), -5 + r * math.sin(a) * .95
        v = rng.uniform(2.6, 4.6); vx, vy, t0 = v * math.cos(a), v * math.sin(a), rng.uniform(.5, 1.3)
        if -10 < y < 15 and abs(x) < 17: continue
    elif k < 520:    # streets, fleeing outwards
        s = rng.integers(0, 10); r = rng.uniform(34, 185); a = (s + .0) * math.pi / 5 - .10 * math.sin(r * .05) * math.pi / 5 + rng.normal(0, 1.6) / r
        x, y = 1.0 * r * math.cos(a), r * math.sin(a); v = rng.uniform(2, 4.5); vx, vy, t0 = v * math.cos(a), v * math.sin(a), 0
    else:            # beach stragglers
        x, y = rng.uniform(-90, 95), rng.uniform(172, 198); a = rng.uniform(.6, 2.5); v = rng.uniform(.3, 3); vx, vy, t0 = v * math.cos(a), v * math.sin(a), 0
    if 88 < math.hypot(x / 1.12, y) < 100: continue
    people.append((obj('person', PE[rng.integers(0, 10)], C_land), x, y, vx, vy, t0, rng.uniform(0, 6.3)))

# ------------------------------------------------------------------ braziers around the square
for k in range(9):
    a = 2 * math.pi * (k + .35) / 9
    x, y = 1 + 25.5 * math.cos(a), -4 + 24 * math.sin(a); gz = float(L.ground(x, y))
    m = geo.Mesh(); m.tube([(0, 0, 0), (0, 0, 1.3)], .12, 6, 0); m.tube([(0, 0, 1.25), (0, 0, 1.5), (0, 0, 1.75)], [.25, .62, .7], 10, 0); m.tube([(0, 0, 1.7), (0, 0, 2.1), (.1, 0, 2.9)], [.55, .5, .03], 8, 1)
    obj('brazier', mesh_from('brazier', m, [M_char, M_flame]), C_land, (x, y, gz))
    la = bpy.data.lights.new('brazier', 'POINT'); la.color, la.energy, la.shadow_soft_size = (1, .42, .12), 1700, .4
    lo = obj('brazier', la, C_land, (x, y, gz + 3.4)); lo.visible_camera = False

# a burning street south of the square: low light that throws the horse's side view across the paving
sil = bpy.data.lights.new('silhouette', 'SPOT'); sil.color, sil.shadow_soft_size = (1, .47, .15), .45
sil.spot_size, sil.spot_blend = math.radians(40), .8
sil_o = obj('silhouette', sil, C_land); sil_o.visible_camera = False
SIL = 1.9e6

# ------------------------------------------------------------------ horse
_h = Mat('horse timber'); hc = objco(_h)
hs = _h.n('SeparateXYZ'); _h.link(hc, hs.inputs[0])
w = _h.hsv(_h.tex('weathered_brown_planks', 'Diffuse', hc, 3.4), s=.95, v=1.9)
ang = _h.math('ARCTAN2', _h.math('SUBTRACT', hs.outputs[2], 11.3), hs.outputs[1])
gr = _h.ramp(_h.math('ABSOLUTE', _h.math('SUBTRACT', _h.math('FRACT', _h.math('MULTIPLY', ang, 4.2)), .5)), .06, .02)
w = _h.mix(gr, w, (.012, .008, .006))
burnf = _h.ramp(_h.noise(hc, .22, 6, .62), .54, .68)
w = _h.mix(burnf, w, (.016, .012, .010))
cr = _h.math('MULTIPLY', _h.ramp(_h.noise(hc, .8, 7, .68), .56, .70), burnf)
_h.bump(_h.math('SUBTRACT', _h.tex('weathered_brown_planks', 'Displacement', hc, 3.4), gr), 1.0, .22)
M_horse = _h.done(w, .75, (1.0, .22, .03), _h.math('MULTIPLY', cr, 9.0))
M_iron = Mat('bronze bands'); M_iron.b.inputs['Metallic'].default_value = .9; M_iron = M_iron.done((.42, .24, .10), .35)
hm = geo.horse()
hme = mesh_from('trojan horse', hm, [M_horse, M_wood, M_iron])
hme.polygons.foreach_set('use_smooth', np.asarray(hm.m) == 0)
hob = obj('trojan horse', hme, C_land)
hgz = float(L.ground(L.HORSE_POS[0], L.HORSE_POS[1] + 8)) + .25

_p = np.array([L.HORSE_POS[0] + 2, L.HORSE_POS[1] - 74, hgz + 82])
from mathutils import Vector
sil_o.location = _p; sil_o.rotation_euler = Vector(np.array([L.HORSE_POS[0] + 1, L.HORSE_POS[1] + 12, hgz + 2]) - _p).to_track_quat('-Z', 'Y').to_euler()

# ------------------------------------------------------------------ ocean
g = np.fromfile(f'{A.work}/ocean/grid.f32', np.float32)
NX, NY = int(g[0]), int(g[1]); xs, ys = g[2:2 + NX], g[2 + NX:]
M_sea, foam_img, rip_img = water_mat(); rip_fr = F0
X, Y = np.meshgrid(xs, ys)
FLAT = np.stack([X, Y, X * 0], -1).astype(np.float32)
sea_at = lambda fr: FLAT + np.fromfile(f'{A.work}/ocean/{fr:04d}_d.f16', np.float16).reshape(NY, NX, 3)
sea = grid_mesh('sea', sea_at(F0), NX, NY, M_sea)
sea.attributes.new('depth', 'FLOAT', 'POINT').data.foreach_set('value', np.where((np.abs(X) < 480) & (Y < 880), np.maximum(0, -L.ground(X, Y)), 20).astype(np.float32).ravel())
far = np.maximum(np.maximum(L.smooth(120, 153, np.abs(X)), L.smooth(730, 782, Y)), 0)
sea.attributes.new('far', 'FLOAT', 'POINT').data.foreach_set('value', far.astype(np.float32).ravel())
uv = np.stack([(X + 153.6) / (2048 * .15), (Y - 170) / (4096 * .15)], -1).reshape(-1, 2).astype(np.float32)
li = np.empty(len(sea.loops), np.int32); sea.loops.foreach_get('vertex_index', li)
sea.uv_layers.new(name='foam').data.foreach_set('uv', uv[li].ravel())
obj('sea', sea, C_sea)

# ------------------------------------------------------------------ fleet
fleet, OF = [], None
for i, s in enumerate(L.fleet()):
    me = mesh_from(f'ship{i}', geo.ship(rng, i == 0), SM(True) if i == 0 else plain)
    o = obj(f'ship{i}', me, C_ships)
    ov, of = geo.oars(0)
    oa = mesh_from(f'oars{i}', (ov, of), [M_rope]); q = obj(f'oars{i}', oa, C_ships); q.parent = o
    cm = geo.crew(rng); ce = mesh_from(f'crew{i}', cm, [M_tunic, M_skin]); c = obj(f'crew{i}', ce, C_ships); c.parent = o
    la = bpy.data.lights.new('lantern', 'POINT'); la.color, la.energy, la.shadow_soft_size = (1, .42, .12), 900, .35
    lo = obj('lantern', la, C_ships, (0, -12.2, 5.1)); lo.parent = o; lo.visible_camera = False
    fleet.append((s, o, oa, ce, cm.verts().astype(np.float32)))
bobs = np.loadtxt(f'{A.work}/ocean/ships.txt').reshape(-1, len(fleet), 3)

# ------------------------------------------------------------------ light
heat = np.loadtxt(f'{A.work}/fire/heat.txt'); heat /= heat.mean()
flames = []
for f in FI:
    la = bpy.data.lights.new('fire', 'POINT'); la.color = (1.0, .37, .085); la.shadow_soft_size = f['size'] * .05
    up = 12.0 if f.get('horse') else f['size'] * .17      # light the flank of the horse that faces the sky
    lo = obj('fire', la, C_land, (f['x'] - (7 if f.get('horse') else 0), f['y'] + f['size'] * .05, f['z'] + up)); lo.visible_camera = False
    flames.append((f, la, 24.0 * f['size'] ** 2 * f['k']))
moon = bpy.data.lights.new('moon', 'SUN'); moon.color, moon.energy, moon.angle = (.60, .76, 1.0), .58, .03
az, el = math.radians(80), math.radians(38)
def aim(v):      # rotation that points a lamp's -Z along v
    from mathutils import Vector
    return Vector(v).to_track_quat('-Z', 'Y').to_euler()
obj('moon', moon, C_land, rot=aim((-math.cos(az) * math.cos(el), -math.sin(az) * math.cos(el), -math.sin(el))))
glow = bpy.data.lights.new('burning city', 'SUN'); glow.color, glow.energy, glow.angle = (1.0, .42, .12), 3.0, .22
go = obj('burning city', glow, C_land, rot=aim((.04, 1, -.44)))
rc = bpy.data.collections.new('lit by city'); rc.children.link(C_ships); rc.children.link(C_sea)
go.light_linking.receiver_collection = rc
Wd = bpy.data.worlds.new('sky'); S.world = Wd; Wd.use_nodes = True; nt_ = Wd.node_tree
bg = next(n for n in nt_.nodes if n.type == 'BACKGROUND'); en = nt_.nodes.new('ShaderNodeTexEnvironment'); en.image = bpy.data.images.load(f'{A.assets}/kloppenheim_07_puresky.hdr')
tc, mp = nt_.nodes.new('ShaderNodeTexCoord'), nt_.nodes.new('ShaderNodeMapping'); mp.inputs['Rotation'].default_value = (0, 0, math.radians(-116))
hs_ = nt_.nodes.new('ShaderNodeMix'); hs_.data_type = 'RGBA'; hs_.blend_type = 'MULTIPLY'; hs_.inputs[0].default_value = 1
ci = [s for s in hs_.inputs if s.type == 'RGBA']; ci[1].default_value = (.62, .84, 1.12, 1)
nt_.links.new(tc.outputs['Generated'], mp.inputs[0]); nt_.links.new(mp.outputs[0], en.inputs[0]); nt_.links.new(en.outputs[0], ci[0])
nt_.links.new(next(s for s in hs_.outputs if s.type == 'RGBA'), bg.inputs[0]); SKY0 = .25
bg.inputs[1].default_value = SKY0

# ------------------------------------------------------------------ camera and render settings
cd = bpy.data.cameras.new('cam'); cd.lens, cd.sensor_width, cd.clip_end, cd.clip_start = L.LENS, L.SENSOR, 30000, .5
cam = obj('cam', cd, S.collection); S.camera = cam
CAM = L.camera()
S.render.engine = 'CYCLES'; cy = S.cycles; cy.device = 'CPU'
cy.samples, cy.use_adaptive_sampling, cy.adaptive_threshold, cy.adaptive_min_samples = A.spp, True, A.thr, A.mins
cy.use_denoising, cy.denoiser, cy.denoising_input_passes, cy.denoising_prefilter = True, 'OPENIMAGEDENOISE', 'RGB_ALBEDO_NORMAL', 'FAST'
cy.max_bounces, cy.diffuse_bounces, cy.glossy_bounces, cy.transmission_bounces, cy.transparent_max_bounces = 3, 1, 2, 1, 4
cy.caustics_reflective = cy.caustics_refractive = False
if A.spp == 1:                                       # depth only, for the volume pass
    cy.use_denoising = cy.use_adaptive_sampling = False; cy.max_bounces = 0
    S.view_layers[0].material_override = Mat('plain').done((.5, .5, .5), 1)       # no textures, no emitters to gather
cy.sample_clamp_indirect, cy.sample_clamp_direct, cy.use_light_tree = 3.0, 12.0, True
S.render.use_persistent_data = True
S.render.resolution_x, S.render.resolution_y, S.render.resolution_percentage = L.W, L.H, A.scale
S.view_settings.view_transform = 'Raw' if 'Raw' in [i.name for i in bpy.types.ColorManagedViewSettings.bl_rna.properties['view_transform'].enum_items] else 'Standard'
S.view_layers[0].use_pass_z = True
im = S.render.image_settings
if hasattr(im, 'media_type'): im.media_type = 'MULTI_LAYER_IMAGE'
im.file_format, im.color_depth = 'OPEN_EXR_MULTILAYER', '16'      # depth stays 32 bit
im.exr_codec = 'ZIP'


def pose(fr):
    t = fr / L.FPS
    v = CAM[fr]; M = L.cam_matrix(v)
    cam.matrix_world = Matrix([[*M[0], v[0]], [*M[1], v[1]], [*M[2], v[2]], [0, 0, 0, 1]])
    a = math.radians(L.horse_angle(t))                 # topple about the sledge edge at local y = +4.1
    hob.matrix_world = Matrix.Translation((L.HORSE_POS[0], L.HORSE_POS[1] + 4.1, hgz)) @ Matrix.Rotation(-a, 4, 'X') @ Matrix.Translation((0, -4.1, 0))
    for (o, x, y, vx, vy, t0, ph) in (people if fr < 140 else []):
        d = max(0.0, t - t0)
        px, py = x + vx * d, y + vy * d
        run = d > 0 and math.hypot(vx, vy) > 1
        o.location = (px, py, float(L.ground(px, py)) + (.10 * abs(math.sin(ph + t * 9)) if run else 0))
        o.rotation_euler = (-.16 if run else 0, 0, math.atan2(vy, vx) - math.pi / 2 + (.16 * math.sin(ph + t * 9) if run else 0))
    for i, (s, o, oa, ce, cv) in enumerate(fleet):
        x, y = L.ship_state(s, t); bz, pit, rol = bobs[fr, i]
        o.location, o.rotation_euler, o.scale = (x, y, bz * .85 - .05), (pit, rol, math.radians(s['yaw'])), (s['s'],) * 3
        ph = (t / 1.55 + s['phase']) % 1
        oa.vertices.foreach_set('co', geo.oars(ph)[0].astype(np.float32).ravel()); oa.update()
        w_ = cv.copy(); rowers = w_[:, 2] < 2.3; lean = np.clip(w_[:, 2] - .95, 0, 1.1) * rowers
        w_[:, 1] -= lean * .42 * math.cos(2 * math.pi * ph) - lean * .05
        ce.vertices.foreach_set('co', w_.ravel()); ce.update()
    for f, la, e in flames:
        k = heat[(fr + f['off']) % len(heat)] ** 1.5
        if f.get('horse'): k *= .12 + 1.4 * float(L.smooth(1.8, 2.4, t))
        la.energy = e * k * (.92 + .16 * math.sin(t * 17 + f['off']) * math.sin(t * 11.3 + f['x']))
    sil.energy = SIL * (heat[(fr + 13) % len(heat)] ** .7) * float(1 - L.smooth(2.4, 4.6, t) * .75)
    # distant lightning answers from ahead of the fleet
    fl = L.lightning(t)
    bg.inputs[1].default_value = SKY0 * (1 + 2.6 * fl)
    moon.energy = .58 * (1 + 1.3 * fl)
    if fr < SEA0: return
    sea.vertices.foreach_set('co', sea_at(fr).ravel()); sea.update()
    global rip_fr
    write_ripples(fr); rip_img.filepath = ripples(fr); rip_img.reload()
    if rip_fr != fr: os.remove(ripples(rip_fr)); rip_fr = fr
    foam_img.filepath = f'{A.work}/ocean/{fr:04d}_foam.tif'; foam_img.reload()


print(f'scene: {nh} houses, {nt} trees, {len(people)} people, {len(bpy.data.objects)} objects', flush=True)
if A.save:
    pose(A.start); bpy.ops.wm.save_as_mainfile(filepath=A.save, compress=True)
os.makedirs(f'{A.work}/{A.tag}', exist_ok=True)
# coarse-to-fine order, so that a watchable preview exists early
order = [int(q) for q in A.frames.split(',')] if A.frames else sorted(range(A.start, A.end, A.step), key=lambda f: (next(i for i, s in enumerate((8, 4, 2, 1)) if f % s == 0), f))
for fr in order:
    out = f'{A.work}/{A.tag}/{fr:04d}.exr'
    if os.path.exists(out): continue
    t0 = time.time(); pose(fr); t1 = time.time()
    S.render.filepath = out[:-4] + '_tmp.exr'; bpy.ops.render.render(write_still=True)
    os.replace(out[:-4] + '_tmp.exr', out)
    print(f'FRAME {fr} pose {t1 - t0:.1f}s render {time.time() - t1:.1f}s', flush=True)
if os.path.exists(ripples(rip_fr)):
    os.remove(ripples(rip_fr))
