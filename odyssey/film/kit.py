"""Everything a segment builds with inside Blender: meshes, materials, light, ships, sea, land.   import kit as K

render.py calls K.start(...) and then segN.build(K); the segment returns pose(shot, t).  Anything put into K.coll(name, shot=n) is only
rendered in that shot. Materials are made on first use: K.mat('wood').  Mesh generators (ship, house, tree, rock ...) are in K.geo.
"""
import functools, math, os, sys
import bpy
import numpy as np
from mathutils import Matrix, Vector
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, '..', 'blender'), os.path.join(HERE, '..')]
import cam, geo, land as landmod, water
from cam import L, smooth

S = None; ASSETS = WORK = TAG = ''; SMALL = False; SHOT = {}; UPDATE = []; WORLDS = {}; SWITCH = []; heat = np.ones(336)


def start(work, assets, tag='beauty', small=False):
    global S, ASSETS, WORK, TAG, SMALL, heat
    bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene; WORK, ASSETS, TAG, SMALL = work, assets, tag, small
    h = os.path.join(work, 'heat.txt')
    if os.path.exists(h): heat = np.loadtxt(h); heat /= heat.mean()


def rng(seed=1): return np.random.default_rng(seed)


# ------------------------------------------------------------------ objects
def coll(name, shot=None):
    """Collection; shot = number or tuple of the shots it appears in (default: all)."""
    c = bpy.data.collections.new(name); S.collection.children.link(c)
    if shot is not None: SHOT[c] = (shot,) if isinstance(shot, int) else tuple(shot)
    return c


def on(c, shot): return c not in SHOT or shot in SHOT[c]


def mesh(name, m, mats, smooth_=False):
    """geo.Mesh, or (verts, faces), with a list of materials (names or materials)."""
    v = m.verts() if isinstance(m, geo.Mesh) else m[0]
    f, mi = (m.f, m.m) if isinstance(m, geo.Mesh) else (m[1], None)
    me = bpy.data.meshes.new(name); cnt = np.fromiter((len(q) for q in f), np.int32, len(f)); li = np.fromiter((i for q in f for i in q), np.int32, int(cnt.sum()))
    me.vertices.add(len(v)); me.loops.add(len(li)); me.polygons.add(len(f))
    me.vertices.foreach_set('co', np.asarray(v, np.float32).ravel()); me.loops.foreach_set('vertex_index', li)
    me.polygons.foreach_set('loop_start', np.concatenate([[0], np.cumsum(cnt)[:-1]]).astype(np.int32))
    if mi is not None: me.polygons.foreach_set('material_index', np.asarray(mi, np.int32))
    sm = np.isin(np.asarray(mi), smooth_) if isinstance(smooth_, (list, tuple)) else np.full(len(f), smooth_); me.polygons.foreach_set('use_smooth', sm)
    for q in mats: me.materials.append(mat(q))
    me.update(calc_edges=True)
    return me


def grid(name, V, material):
    """Smooth quad grid from an (ny, nx, 3) array."""
    ny, nx = V.shape[:2]; me = bpy.data.meshes.new(name)
    i = (np.arange(ny - 1)[:, None] * nx + np.arange(nx - 1)[None]).ravel(); q = np.stack([i, i + 1, i + 1 + nx, i + nx], 1).astype(np.int32)
    me.vertices.add(nx * ny); me.loops.add(q.size); me.polygons.add(len(q))
    me.vertices.foreach_set('co', V.astype(np.float32).ravel()); me.loops.foreach_set('vertex_index', q.ravel())
    me.polygons.foreach_set('loop_start', np.arange(0, q.size, 4, dtype=np.int32)); me.polygons.foreach_set('use_smooth', np.ones(len(q), bool))
    me.materials.append(mat(material)); me.update(calc_edges=True)
    return me


def attr(me, **kw):
    """Per-vertex float attributes, read in a material with m.at(name)."""
    for n, a in kw.items():
        (me.attributes.get(n) or me.attributes.new(n, 'FLOAT', 'POINT')).data.foreach_set('value', np.asarray(a, np.float32).ravel())


def move(me, V):
    """New vertex positions."""
    me.vertices.foreach_set('co', np.asarray(V, np.float32).ravel()); me.update()


def obj(name, data, c, loc=(0, 0, 0), rot=(0, 0, 0), s=1.0, parent=None):
    o = bpy.data.objects.new(name, data); o.location, o.rotation_euler, o.scale = loc, rot, (s,) * 3 if np.isscalar(s) else s
    c.objects.link(o)
    if parent: o.parent = parent
    return o


# ------------------------------------------------------------------ node helper (as in ../blender/scene.py)
class Mat:
    def __init__(self, name):
        self.m = bpy.data.materials.new(name); self.m.use_nodes = True; self.t = self.m.node_tree
        self.b = next(n for n in self.t.nodes if n.type == 'BSDF_PRINCIPLED'); self.out = next(n for n in self.t.nodes if n.type == 'OUTPUT_MATERIAL')

    def n(self, kind, **kw):
        q = self.t.nodes.new('ShaderNode' + kind)
        for k, v in kw.items(): setattr(q, k, v)
        return q

    def link(self, a, b): self.t.links.new(a, b)

    def setv(self, sock, v):
        if hasattr(v, 'links'): self.link(v, sock)
        else: sock.default_value = (*v, 1) if isinstance(v, (tuple, list)) and len(v) == 3 and sock.type == 'RGBA' else v

    def math(self, op, a, b=0.0, c=None, clamp=False):
        q = self.n('Math', operation=op, use_clamp=clamp); self.setv(q.inputs[0], a); self.setv(q.inputs[1], b)
        if c is not None: self.setv(q.inputs[2], c)
        return q.outputs[0]

    def add(self, *a): return functools.reduce(lambda x, y: self.math('ADD', x, y), a)
    def mul(self, *a): return functools.reduce(lambda x, y: self.math('MULTIPLY', x, y), a)

    def mix(self, f, a, b, mode='MIX'):
        q = self.n('Mix', data_type='RGBA', blend_type=mode); self.setv(q.inputs[0], f); i = [s for s in q.inputs if s.type == 'RGBA']
        self.setv(i[0], a); self.setv(i[1], b)
        return next(s for s in q.outputs if s.type == 'RGBA')

    def ramp(self, f, lo, hi):
        q = self.n('MapRange', interpolation_type='SMOOTHSTEP'); self.setv(q.inputs[0], f); q.inputs[1].default_value, q.inputs[2].default_value = lo, hi
        return q.outputs[0]

    def noise(self, co, scale, detail=4, rough=.55):
        q = self.n('TexNoise'); self.setv(q.inputs['Vector'], co)
        q.inputs['Scale'].default_value, q.inputs['Detail'].default_value, q.inputs['Roughness'].default_value = scale, detail, rough
        return q.outputs[0]

    def tex(self, name, kind, co, metres, box=True, turn=0.0):
        im = bpy.data.images.load(f'{ASSETS}/{name}_{kind}.jpg', check_existing=True); im.colorspace_settings.name = 'sRGB' if kind == 'Diffuse' else 'Non-Color'
        mp = self.n('Mapping'); self.setv(mp.inputs['Vector'], co); mp.inputs['Scale'].default_value = (1 / metres,) * 3; mp.inputs['Rotation'].default_value = (0, 0, turn)
        q = self.n('TexImage', image=im); self.link(mp.outputs[0], q.inputs[0])
        if box: q.projection, q.projection_blend = 'BOX', .25
        return q.outputs[0]

    def hsv(self, c, h=.5, s=1.0, v=1.0):
        q = self.n('HueSaturation'); q.inputs['Hue'].default_value = h; q.inputs['Saturation'].default_value = s; self.setv(q.inputs['Value'], v); self.setv(q.inputs['Color'], c)
        return q.outputs[0]

    def bump(self, h, strength, dist):
        q = self.n('Bump'); q.inputs['Strength'].default_value = strength; q.inputs['Distance'].default_value = dist
        self.setv(q.inputs['Height'], h); self.link(q.outputs[0], self.b.inputs['Normal'])
        return self

    def steps(self, f, cols):
        """Constant colour ramp: cols = [(position, colour), ...]"""
        r = self.n('ValToRGB'); self.link(f, r.inputs[0]); r.color_ramp.interpolation = 'CONSTANT'
        for i, (p, c) in enumerate(cols):
            e = r.color_ramp.elements[i] if i < 2 else r.color_ramp.elements.new(p); e.position, e.color = p, (*c, 1)
        return r.outputs[0]

    def done(self, col=None, rough=None, emit=None, estr=None):
        for k, v in (('Base Color', col), ('Roughness', rough), ('Emission Color', emit), ('Emission Strength', estr)):
            if v is not None: self.setv(self.b.inputs[k], v)
        return self.m

    def at(self, name): return self.n('Attribute', attribute_name=name).outputs['Fac']
    def objco(self): return self.n('TexCoord').outputs['Object']
    def world(self): return self.n('NewGeometry').outputs['Position']
    def rnd(self): return self.n('ObjectInfo').outputs['Random']
    def xyz(self, v): q = self.n('SeparateXYZ'); self.link(v, q.inputs[0]); return q.outputs


def soot(m, col, amount=.75, scale=.13):
    """Darken by world-space smoke staining."""
    return m.mix(m.mul(m.ramp(m.noise(m.world(), scale, 5), .42, .68), amount), col, (.012, .010, .009))


def textured(name, tex, metres, tint=(1, 1, 1), sat=1.0, val=1.0, stain=.5, bump=.6, dist=.05, vary=.3, rough=None):
    """Poly Haven texture (box-projected, object space) with tint, per-object brightness and soot."""
    m = Mat(name); co = m.objco()
    c = m.hsv(m.tex(tex, 'Diffuse', co, metres), s=sat, v=m.add(m.mul(m.rnd(), vary), val - vary / 2)); c = m.mix(1.0, c, tint, 'MULTIPLY')
    m.bump(m.tex(tex, 'Displacement', co, metres), bump, dist)
    return m.done(soot(m, c, stain) if stain else c, rough if rough is not None else m.tex(tex, 'Rough', co, metres))


def ember(name, base=(.012, .010, .009), strength=7.0, lo=.52, hi=.72, scale=.9):
    m = Mat(name); n = m.noise(m.world(), scale, 6, .62); f = m.ramp(n, lo, hi); m.bump(n, .8, .3)
    return m.done(base, .95, m.mix(f, (1.0, .10, .008), (1.0, .42, .08)), m.mul(m.math('POWER', f, 2.0), strength))


def plain(name, col, rough=.8, metal=0.0, emit=None, estr=None):
    m = Mat(name); m.b.inputs['Metallic'].default_value = metal
    return m.done(col, rough, emit, estr)


def sail(flag=False, linen=((.50, .41, .29), (.66, .57, .43)), red=(.36, .035, .020)):
    m = Mat('sail flagship' if flag else 'sail'); co = m.objco(); X, _, Z = m.xyz(co)
    c = m.mix(m.noise(co, .7, 6), *linen); c = m.mix(m.mul(m.ramp(m.noise(co, .35, 5), .5, .75), .55), c, (.16, .12, .08))
    seam = m.ramp(m.math('ABSOLUTE', m.math('SUBTRACT', m.math('FRACT', m.mul(X, .72)), .5)), .035, .012)
    if flag:      # dolphin, the emblem ancient writers give Odysseus' shield, inside a disc
        im = bpy.data.images.load(f'{WORK}/dolphin.png', check_existing=True); im.colorspace_settings.name = 'Non-Color'
        cb = m.n('CombineXYZ'); m.link(m.add(m.math('DIVIDE', X, 7.6), .5), cb.inputs[0]); m.link(m.add(m.math('DIVIDE', m.math('SUBTRACT', Z, 6.6), 6.6), .5), cb.inputs[1])
        ti = m.n('TexImage', image=im, extension='CLIP'); m.link(cb.outputs[0], ti.inputs[0])
        c = m.mix(m.ramp(m.math('ABSOLUTE', X), 4.55, 4.6), m.mix(ti.outputs[0], c, red), red)
    else:
        st = m.ramp(m.math('ABSOLUTE', m.math('SUBTRACT', m.math('FRACT', m.mul(X, .30)), .5)), .20, .215)
        c = m.mix(m.mul(st, m.math('GREATER_THAN', m.rnd(), .38)), c, red)
    c = m.mix(m.mul(seam, .5), c, (.10, .07, .05)); m.bump(m.noise(co, 2.2, 5), .5, .12); m.done(c, .85)
    b = m.n('BsdfTranslucent'); m.setv(b.inputs[0], c); mx = m.n('MixShader'); mx.inputs[0].default_value = .36
    m.link(m.b.outputs[0], mx.inputs[1]); m.link(b.outputs[0], mx.inputs[2]); m.link(mx.outputs[0], m.out.inputs[0])
    return m.m


def _roof():
    m = Mat('clay roof'); co, wp = m.objco(), m.world()
    c = m.hsv(m.tex('brown_mud_dry', 'Diffuse', co, 4.0), s=.7, v=m.add(m.mul(m.rnd(), .75), .75))
    c = m.mix(m.mul(m.ramp(m.noise(wp, .42, 6, .6), .48, .60), .62), c, (.40, .33, .25)); c = m.mix(m.mul(m.ramp(m.noise(wp, .75, 6, .65), .52, .66), .75), c, (.055, .042, .032))
    c = m.mix(m.ramp(m.noise(wp, 5.5, 3, .7), .60, .70), c, (.30, .22, .11)); m.bump(m.add(m.tex('brown_mud_dry', 'Displacement', co, 4.0), m.noise(wp, 1.4, 5)), 1.0, .12)
    return m.done(soot(m, c, .3), .92)


def _by_rnd(name, cols, rough): m = Mat(name); return m.done(m.steps(m.rnd(), [(i / len(cols), c) for i, c in enumerate(cols)]), rough)
def _two(name, a, b, rough): m = Mat(name); return m.done(m.mix(m.rnd(), a, b), rough)
def _tunic(): m = Mat('tunics'); return m.done(m.mix(m.noise(m.world(), .5, 0), (.50, .40, .28), (.28, .07, .04)), .9)


def _shield():
    m = Mat('shields'); m.b.inputs['Metallic'].default_value = .55
    return m.done(m.steps(m.noise(m.objco(), .9, 0), [(0, (.48, .26, .08)), (.42, (.36, .04, .02)), (.52, (.60, .50, .36)), (.6, (.50, .30, .10))]), .35)


MATS = dict(
    wall=lambda: textured('mudbrick', 'worn_plaster_wall', 3.2, (1.0, .84, .66), .7, .95, .35), roof=_roof,
    wood=lambda: textured('timber', 'raw_plank_wall', 2.0, (.75, .6, .48), .8, .75, .3),
    stone=lambda: textured('limestone', 'medieval_blocks_05', 5.2, (.95, .90, .82), .55, .85, .3, 1.0, .18, .1),
    char=lambda: plain('charcoal', (.014, .012, .011), .85), ember=lambda: ember('embers'),
    clay=lambda: _two('terracotta', (.42, .17, .08), (.30, .16, .09), .6),
    cloth=lambda: _by_rnd('dyed cloth', [(.42, .05, .03), (.50, .36, .16), (.07, .10, .22), (.52, .44, .32), (.36, .12, .05), (.16, .20, .10)], .9),
    rock=lambda: textured('sea rock', 'aerial_rocks_02', 9, (.62, .60, .58), .4, .7, .3, 1, .3, .3),
    hull=lambda: textured('pitch-black hull', 'weathered_brown_planks', 2.4, (.10, .085, .075), .5, .9, .2, .8, .05, .2, .42),
    deck=lambda: textured('deck', 'weathered_brown_planks', 2.0, (.95, .80, .62), .7, 1.05, .15),
    trim=lambda: plain('ochre trim', (.40, .10, .035), .5), rope=lambda: plain('rope and spars', (.20, .13, .075), .8), eye=lambda: plain('painted eye', (.80, .78, .70), .5),
    shield=_shield, flame=lambda: plain('ship fire', (0, 0, 0), 1, 0, (1.0, .36, .07), 26.0), torch=lambda: plain('torch', (0, 0, 0), 1, 0, (1.0, .38, .08), 34.0),
    sail=lambda: sail(False), sail_flag=lambda: sail(True), skin=lambda: plain('skin', (.34, .18, .11), .6), tunic=_tunic,
    cloak=lambda: _two('cloaks', (.030, .022, .020), (.10, .030, .018), .95), bronze=lambda: plain('bronze', (.42, .24, .10), .35, .9),
    bark=lambda: plain('bark', (.07, .05, .035), .9), leaf=lambda: _two('leaves', (.055, .075, .030), (.030, .050, .022), .7))
_made = {}


def mat(q):
    if not isinstance(q, str): return q
    if q not in _made: _made[q] = MATS[q]()
    return _made[q]


HOUSE = ['wall', 'roof', 'wood', 'cloth', 'clay', 'char', 'ember']                          # slots of geo.house, geo.megaron, geo.debris
SHIP = ['hull', 'deck', 'trim', 'sail', 'rope', 'shield', 'eye', 'clay', 'flame']           # slots of geo.ship


# ------------------------------------------------------------------ light
def aimed(v): return Vector(v).to_track_quat('-Z', 'Y').to_euler()


def sun(c, col=(.60, .76, 1.0), energy=.58, az=80, el=38, angle=.03, only=None):
    """Sun or moon standing at azimuth az (degrees from +X towards +Y) and elevation el. only: collections it lights."""
    la = bpy.data.lights.new('sun', 'SUN'); la.color, la.energy, la.angle = col, energy, angle; a, e = math.radians(az), math.radians(el)
    o = obj('sun', la, c, rot=aimed((-math.cos(a) * math.cos(e), -math.sin(a) * math.cos(e), -math.sin(e))))
    if only:
        r = bpy.data.collections.new('lit'); [r.children.link(q) for q in only]; o.light_linking.receiver_collection = r
    return o


def sky(hdr='kloppenheim_07_puresky', strength=.25, tint=(.62, .84, 1.12), turn=-116, shot=None):
    """HDRI sky (assets/<hdr>.hdr) for one shot or all; returns the background node: .inputs[1].default_value is the strength."""
    w = bpy.data.worlds.new('sky'); w.use_nodes = True; t = w.node_tree; bg = next(n for n in t.nodes if n.type == 'BACKGROUND')
    en = t.nodes.new('ShaderNodeTexEnvironment'); en.image = bpy.data.images.load(f'{ASSETS}/{hdr}.hdr', check_existing=True)
    tc, mp = t.nodes.new('ShaderNodeTexCoord'), t.nodes.new('ShaderNodeMapping'); mp.inputs['Rotation'].default_value = (0, 0, math.radians(turn))
    mx = t.nodes.new('ShaderNodeMix'); mx.data_type = 'RGBA'; mx.blend_type = 'MULTIPLY'; mx.inputs[0].default_value = 1; ci = [s for s in mx.inputs if s.type == 'RGBA']; ci[1].default_value = (*tint, 1)
    for a, b in ((tc.outputs['Generated'], mp.inputs[0]), (mp.outputs[0], en.inputs[0]), (en.outputs[0], ci[0]), (next(s for s in mx.outputs if s.type == 'RGBA'), bg.inputs[0])): t.links.new(a, b)
    bg.inputs[1].default_value = strength; WORLDS[shot] = w; S.world = S.world or w
    return bg


def point(c, loc, energy, col=(1, .42, .12), size=.4, parent=None, spot=None, to=None):
    """Lamp; with spot (degrees) and to (point): a spotlight."""
    la = bpy.data.lights.new('lamp', 'SPOT' if spot else 'POINT'); la.color, la.energy, la.shadow_soft_size = col, energy, size
    o = obj('lamp', la, c, loc, parent=parent); o.visible_camera = False
    if spot: la.spot_size, la.spot_blend = math.radians(spot), .6; o.rotation_euler = aimed(Vector(to) - Vector(loc))
    return o


def flicker(f, t, off=0):
    return float(heat[(int(t * cam.FPS) + off) % len(heat)] ** 1.5 * (.92 + .16 * math.sin(t * 17 + off) * math.sin(t * 11.3 + f)))


class fires:
    """Lamps for the segment's fire list (the same dicts that volumes() returns), flickering with the simulated flames."""

    def __init__(s, c, get, power=24.0):
        """get(t) -> list of fire dicts, always the same length and order"""
        s.get, s.power, s.c = get, power, c; s.o = [point(c, (0, 0, 0), 0, (1.0, .37, .085), f['size'] * .05) for f in get(0)]; UPDATE.append(s)

    def update(s, t, view):
        for f, o in zip(s.get(t), s.o):
            o.location = (f['x'], f['y'] + f['size'] * .05, f['z'] + f['size'] * .17); o.data.energy = s.power * f['size'] ** 2 * f.get('k', 1) * flicker(f['x'], t, f.get('off', 0))


# ------------------------------------------------------------------ ships and people
class ship:
    """Black ship with oars, crew and stern lantern, following a cam.Track on a water.Sea. flag: the dolphin sail of Odysseus.
    lamp: watts of the stern fire, None = unlit (daylight).
    Set .heel, .trim, .sink (radians, radians, metres; numbers or functions of t) to wreck it; it vanishes at track.gone."""

    def __init__(s, c, track, sea, flag=False, sail_=True, crew=True, lamp=900, row=True):
        r = rng(track.seed * 7 + 3); s.t, s.sea, s.row, s.c = track, sea, row, c; s.heel = s.trim = s.sink = 0.0
        s.o = obj('ship', mesh('ship', geo.ship(r, flag, sail_), ['sail_flag' if flag and q == 'sail' else 'char' if q == 'flame' and not lamp else q for q in SHIP]), c); s.o.scale = (track.s,) * 3
        s.oars = mesh('oars', geo.oars(0), ['rope']); obj('oars', s.oars, c, parent=s.o); s.lamp = point(c, (0, -12.2, 5.1), lamp, size=.35, parent=s.o) if lamp else None
        s.crew = None
        if crew:
            m = geo.crew(r); s.cv = m.verts().astype(np.float32); s.crew = mesh('crew', m, ['tunic', 'skin']); obj('crew', s.crew, c, parent=s.o)
        s.parts = [s.o, *s.o.children]; UPDATE.append(s)

    def update(s, t, view):
        k = s.t; on = t <= k.gone
        for o in s.parts: o.hide_render = not on
        if not on: return
        val = lambda q: q(t) if callable(q) else q; x, y, a, v = k.state(t); c, n = math.cos(a), math.sin(a)
        l, w = np.array([9, -9, 0, 0, 0, 0]) * k.s, np.array([0, 0, 0, 0, -3.5, 3.5]) * k.s; h = s.sea.height(x - l * n + w * c, y + l * c + w * n, t)
        s.o.location = (x, y, float(h.mean()) * .85 - .05 - val(s.sink)); s.o.rotation_euler = (math.atan2(h[0] - h[1], 18 * k.s) * .8 + val(s.trim), math.atan2(h[4] - h[5], 7 * k.s) * .55 + val(s.heel), a)
        ph = (t / k.stroke + k.phase) % 1 if s.row else .25
        if s.row or not getattr(s, 'posed', 0): move(s.oars, geo.oars(ph)[0]); s.posed = 1
        if s.crew and s.row:
            q = s.cv.copy(); lean = np.clip(q[:, 2] - .95, 0, 1.1) * (q[:, 2] < 2.3); q[:, 1] -= lean * .42 * math.cos(2 * math.pi * ph) - lean * .05; move(s.crew, q)


def people(n=10, torch=True, seed=5):
    """Cloaked figure meshes 1.5 x life size, so that they read from the air."""
    r, out = rng(seed), []
    for i in range(n):
        m = geo.Mesh(); geo.figure(m, 0, 0, 0, r, stride=[.12, .34, -.34][i % 3], s=1.5); m.tube([(0, .05, 2.5), (0, .02, 2.2), (0, -.18, 1.3), (0, -.42, .35)], [.16, .34, .46, .62], 9, 0)
        if torch and i % 4 == 0: m.tube([(.45, .3, 1.7), (.55, .5, 2.9)], .05, 5, 0); m.tube([(.55, .5, 2.8), (.55, .5, 3.1), (.5, .3, 3.8)], [.16, .26, .02], 7, 2)
        out.append(mesh(f'person{i}', m, ['cloak', 'skin', 'torch']))
    return out


class flotsam:
    """Planks, oars and jars of a broken ship: spread from (x, y) after time t0 and float."""

    def __init__(s, c, sea, x, y, t0, n=60, spread=16, seed=1, drift=(0, 0)):
        r = rng(seed); s.sea, s.t0, s.c, s.drift = sea, t0, c, drift; kinds = []; a = r.uniform(0, 6.3, n); d = spread * np.sqrt(r.uniform(.02, 1, n))
        for i in range(6):
            m = geo.Mesh(); m.box((0, 0, 0), (r.uniform(.2, .55), r.uniform(1.6, 5.5), .13), 0)
            if i % 2: m.box((.3, .4, .1), (1.3, .22, .12), 0, rot=.2)
            kinds.append(mesh('plank', m, [['deck', 'hull', 'wood'][i % 3]]))
        m = geo.Mesh(); geo.jar(m, 0, 0, -.4, 1.2); kinds.append(mesh('jar', m, ['clay'] * 5))
        s.p = [(obj('flotsam', kinds[r.integers(0, 7)], c, s=r.uniform(.7, 1.4)), x + d[i] * math.cos(a[i]), y + d[i] * math.sin(a[i]), x, y, r.uniform(0, 6.3), r.uniform(.7, 2.2)) for i in range(n)]; UPDATE.append(s)

    def update(s, t, view):
        u = t - s.t0
        for o, x, y, x0, y0, a, w in s.p:
            o.hide_render = u < 0
            if u < 0: continue
            k = 1 - math.exp(-u * 1.1 / w); X, Y = x0 + (x - x0) * k + s.drift[0] * u, y0 + (y - y0) * k + s.drift[1] * u; hop = 5 * w * max(0, u * (1 - u / (.5 + .3 * w)))
            o.location = (X, Y, float(s.sea.height(X, Y, t)) + .05 + hop); o.rotation_euler = (.12 * math.sin(t * w + a) + hop * .5, .12 * math.cos(t * w * 1.3 + a) + hop * .3, a + .1 * u * w)


# ------------------------------------------------------------------ sea and land
def _save(p, a, kind, **at):
    import OpenImageIO as oiio
    o = oiio.ImageOutput.create(p); s = oiio.ImageSpec(a.shape[1], a.shape[0], a.shape[2], kind)
    for k, v in at.items(): s.attribute(k.replace('_', ':'), v)
    if not o.open(p, s) or not o.write_image(np.ascontiguousarray(a)) or not o.close(): raise RuntimeError(o.geterror())


class sea:
    """Blender side of a water.Sea. deep, shallow, foam: colours, or functions of t; rough: roughness of the clear water (0.05 calm .. 0.13 windy).
    beyond: (extra roughness, swell) of the smooth water outside the detailed window; by default the roughness follows the wave height, so that
    a calm sea shows no step under a low sun. (0, 3) puts more sparkle into the sun path."""

    def __init__(s, c, model, deep=(.0022, .0105, .0165), shallow=(.020, .060, .062), foam=(.74, .77, .78), rough=.125, caps=.5, beyond=None):
        s.m, s.n, s.px = model, 300 if SMALL else 600, 1024 if SMALL else 2048
        s.f, s.old, s.stem, s.k = [], [], f'{WORK}/sea_{TAG}_{os.getpid()}_{len(UPDATE)}', 0
        uv, far = water.Sea.layout(s.n); s.me = None; s.c, s.uv, s.far, s.arg = c, uv.reshape(-1, 2).astype(np.float32), far, (deep, shallow, foam, rough, caps, beyond or (.10 * min(1, max(0, model.rms - .15) / .31), 1.0)); UPDATE.append(s)

    def material(s, deep, shallow, foam_, rough, caps, beyond):
        m = Mat('sea'); p = m.world(); far = m.at('far'); im = []
        for f in s.f: q = bpy.data.images.load(f); q.colorspace_settings.name = 'Non-Color'; im.append(q)
        s.im = im; ft = m.n('TexImage', image=im[0], extension='CLIP'); m.link(m.n('UVMap', uv_map='foam').outputs[0], ft.inputs[0])
        wc = m.mul(m.ramp(m.noise(p, .05, 9, .68), .66, .74), far, caps); foam = m.math('MAXIMUM', ft.outputs[0], wc)                      # distant whitecaps beyond the foam map

        def rip(size, turn, ch):
            mp = m.n('Mapping'); m.link(p, mp.inputs[0]); mp.inputs['Scale'].default_value = (1 / size,) * 3; mp.inputs['Rotation'].default_value = (0, 0, turn)
            q = m.n('TexImage', image=im[1]); m.link(mp.outputs[0], q.inputs[0]); r = m.n('SeparateColor'); m.link(q.outputs[0], r.inputs[0]); return r.outputs[ch]
        s.fade = m.n('Value'); long = m.mul(m.math('MAXIMUM', far, s.fade.outputs[0]), beyond[1])
        h = m.add(rip(47, 0, 0), m.mul(rip(113, .5, 0), 2.0), m.mul(rip(420, 0, 1), long), m.mul(m.noise(p, .06, 5), far, 3.2), m.mul(foam, .12))
        m.bump(h, 1.0, 1.0); m.b.inputs['IOR'].default_value = 1.333
        s.tone = [(m.n('RGB').outputs[0], q) for q in (deep, shallow, foam_)]
        col = m.mix(foam, m.mix(m.ramp(m.at('depth'), 9, .2), s.tone[0][0], s.tone[1][0]), s.tone[2][0])
        return m.done(col, m.add(m.mul(foam, .6), m.mul(far, beyond[0]), rough))

    def update(s, t, view):
        d = s.m.frame(view, t, s.px, s.n); s.k += 1; old, s.f = s.f, [f'{s.stem}_{s.k}{q}' for q in ('foam.tif', 'ripple.exr')]      # a fresh name each time: Cycles keeps pictures by name
        _save(s.f[0], d['foam'][..., None], 'uint8', compression='zip', tiff_zipquality=1); r = d['ripple'][::-1]; _save(s.f[1], np.stack([r[..., 0], r[..., 1], r[..., 0]], -1), 'float', compression='zips')
        if s.me is None:
            s.me = grid('sea', d['V'], s.material(*s.arg)); li = np.empty(len(s.me.loops), np.int32); s.me.loops.foreach_get('vertex_index', li)
            s.me.uv_layers.new(name='foam').data.foreach_set('uv', s.uv[li].ravel()); attr(s.me, far=s.far, depth=d['depth']); s.o = obj('sea', s.me, s.c)
        else:
            attr(s.me, depth=d['depth']); move(s.me, d['V']); [(setattr(q, 'filepath', f), q.reload()) for q, f in zip(s.im, s.f)]
        for o, q in s.tone: o.default_value = (*(q(t) if callable(q) else q), 1)
        s.fade.outputs[0].default_value = d['fade']; s.old += old; s.clean()

    def clean(s):
        for f in s.old[:]:
            try: os.remove(f); s.old.remove(f)
            except FileNotFoundError: s.old.remove(f)
            except OSError: pass                      # Windows: still open, next time

    def close(s): s.old += s.f; s.clean()


def ground_mat(grass=(.47, .55, .75), dirt=.95, rock=(.45, .8), sand=(1.3, .72), green=.5, dark=0.0):
    """Coast and island ground. grass: hue, saturation, value; green: share of vegetation; dark: 0..1 scorched or gloomy."""
    m = Mat('ground'); p = m.world(); big, small = m.noise(p, .018, 5), m.noise(p, .25, 5); shore, sandy = m.at('shore'), m.at('beach')
    gr = m.hsv(m.tex('aerial_grass_rock', 'Diffuse', p, 17, False), *grass)
    di = m.mix(m.ramp(m.noise(p, .05, 5), .42, .58), m.tex('dirt_aerial_02', 'Diffuse', p, 23, False), m.tex('dirt_aerial_02', 'Diffuse', p, 41, False, 1.1)); di = m.hsv(di, s=.8, v=dirt)
    ro = m.mix(m.ramp(m.noise(p, .04, 4), .4, .6), m.tex('aerial_rocks_02', 'Diffuse', p, 46), m.tex('aerial_rocks_02', 'Diffuse', p, 19))
    ro = m.hsv(m.mix(.75, ro, m.hsv(m.tex('aerial_rocks_02', 'Diffuse', p, 6.5), v=1.5), 'OVERLAY'), s=rock[0], v=m.mul(m.add(m.ramp(m.noise(p, .35, 8, .7), .3, .75), .45), rock[1] * 1.15))
    sa = m.hsv(m.tex('aerial_beach_01', 'Diffuse', p, 26, False), h=.49, s=sand[0], v=sand[1])
    c = m.mix(m.ramp(m.add(big, m.mul(small, .3)), .75 - .5 * green, .95 - .5 * green), gr, di)
    up = m.xyz(m.n('NewGeometry').outputs['Normal'])[2]; steep = m.ramp(m.add(up, m.mul(small, .3)), 1.06, .88)
    c = m.mix(m.math('MAXIMUM', steep, m.mul(m.ramp(m.add(shore, m.mul(small, 16)), 24, 12), m.math('SUBTRACT', 1, sandy))), c, ro)
    c = m.mix(m.mul(m.ramp(m.add(shore, m.mul(small, 14)), 42, 26), m.ramp(sandy, .35, .6), m.ramp(up, .8, .95)), c, sa)
    crack = m.ramp(m.noise(p, .16, 9, .72), .62, .46); c = m.mix(m.mul(crack, steep, .55), c, (.018, .016, .015))
    wet = m.ramp(m.add(shore, m.mul(small, 4)), 8, 3); c = m.mix(m.mul(wet, .66), c, (.012, .011, .010))
    if dark: c = m.mix(dark, c, m.mix(small, (.020, .017, .015), (.05, .04, .034)))
    h = m.mix(steep, m.tex('dirt_aerial_02', 'Displacement', p, 23, False), m.tex('aerial_rocks_02', 'Displacement', p, 19))
    m.bump(m.add(h, m.mul(m.noise(p, .9, 7, .62), .9), m.mul(m.tex('aerial_rocks_02', 'Displacement', p, 6.5), .45)), .9, .7)
    return m.done(c, m.math('SUBTRACT', .92, m.mul(wet, .6)))


def terrain(c, ld, material=None, rocks=True, low=-9):
    """Mesh of a land.Land with its sea rocks; returns the object."""
    keep = ld.Z > low; j, i = np.where(keep.any(1))[0], np.where(keep.any(0))[0]; q = np.s_[j[0]:j[-1] + 1, i[0]:i[-1] + 1]
    X, Y = np.meshgrid(ld.x[q[1]], ld.y[q[0]]); me = grid('land', np.stack([X, Y, ld.Z[q]], -1), material or ground_mat()); attr(me, shore=ld.D[q], beach=ld.beach[q])
    if rocks and ld.rocks:
        r = rng(ld.seed + 40); R = [mesh('rock', stack(r), ['rock']) for _ in range(9)]
        for x, y, s in ld.rocks: obj('rock', R[r.integers(0, 9)], c, (x, y, float(ld.ground(x, y)) * .25 - .1 * s), (r.uniform(-.25, .25), r.uniform(-.25, .25), r.uniform(0, 6.3)), (s, s * r.uniform(.7, 1.1), s * r.uniform(.7, 1.5)))
    return obj('land', me, c)


def stack(r):
    """Craggy sea rock of radius about 1."""
    m = geo.Mesh(); m.merge(geo.rock(r), np.diag([.95, .95, 1.25]))
    for _ in range(4): a = r.uniform(0, 6.3); m.merge(geo.rock(r), geo.rotm(*r.uniform(-.6, .6, 2), a) * r.uniform(.3, .6), (.62 * math.cos(a), .62 * math.sin(a), r.uniform(-.1, .5)))
    return m


def scatter(c, ld, meshes, n, seed=1, scale=(.8, 1.4), shore=(18, 1e9), height=(1, 1e9), slope=.8, density=None, tilt=0.0, sink=0.0, gap=0.0):
    """Random instances on land: shore and height ranges in metres, largest slope, density(x, y) 0..1, smallest gap. Returns [(object, x, y)]."""
    r = rng(seed); x, y = r.uniform(ld.x0, ld.x[-1], n * 60), r.uniform(ld.y0, ld.y[-1], n * 60); D, z = ld.dist(x, y), ld.ground(x, y)
    sl = np.hypot(ld.ground(x + 1, y) - z, ld.ground(x, y + 1) - z); ok = (D > shore[0]) & (D < shore[1]) & (z > height[0]) & (z < height[1]) & (sl < slope)
    if density: ok &= r.random(len(x)) < density(x, y)
    out = []
    for i in np.where(ok)[0]:
        if len(out) >= n: break
        if gap and any((x[i] - a) ** 2 + (y[i] - b) ** 2 < gap * gap for _, a, b in out): continue
        out.append((obj('scatter', meshes[r.integers(0, len(meshes))], c, (x[i], y[i], z[i] - sink), (*r.uniform(-tilt, tilt, 2), r.uniform(0, 6.3)), r.uniform(*scale)), x[i], y[i]))
    return out


def trees(n=6, cypress=.2, seed=2):
    r = rng(seed); return [mesh('tree', geo.tree(r, int(i >= n * (1 - cypress))), ['bark', 'leaf']) for i in range(n)]


def houses(n=8, burnt=False, seed=3):
    r = rng(seed); return [mesh('house', geo.house(r, burnt), HOUSE) for _ in range(n)]
