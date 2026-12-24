"""Segment 2, 10 to 20 s: the flower and the eye (BIBLE section 6).

    f0-7      bridge: the finished last frame of segment 1, pushed in, one more bolt, up to white.  No render.
              Copy segment 1's work/final/0239.png to WORK/bridge.png (any size). run.py renders without it but stops before the composite.
    f8-87     shot 0, 2A: twelve ships moored as a flower round a bank of lotus
    f88-159   shot 1, 2B: the Cyclops' eye (all of it in props_beings.cyclops)
    f160-239  shot 2, 2C: his shadow on the shoal, two rocks
"""
import math, os
import numpy as np
import cam, land, water
import props_beings as B
import props_ships as P
from cam import Bolt, Shot, Track, smooth
from land import noise

F = 24.0
keys = lambda *q: [(k[0] / F, *k[1:]) for k in q]
SHOTS = [Shot(8 / F, 88 / F, keys((8, 0, 0, 150, 0, -20), (30, 0, -1, 133, 0, -10.5), (46, 0, -1.4, 123, 0, -4), (58, 0, -1, 92, 0, 0), (72, 0, 0, 48, 0, 3.5), (87, 0, 0, 25.2, 0, 6)), ease=4),
         Shot(88 / F, 160 / F, keys((88, -15, -4, 7.6, 0, 14), (106, -10.8, .3, 14.6, 0, 8), (122, -4, 3.3, 16.8, 0, 3), (134, -.8, 1.9, 11.8, 0, 1), (143, 0, .2, 8.0, 0, -1), (150, 0, 0, 6.2, 0, -3), (159, 0, 0, 4.8, 0, -5)), ease=4),
         Shot(160 / F, 240 / F, keys((160, 0, 62, 205, 0, 0), (184, 0, 62, 202, 0, 0), (200, 2, 66, 195, 0, 1), (218, 2, 76, 170, 0, 2), (239, 1, 98.5, 140, 0, 3)), ease=4, shake=[(196.5 / F, .5, 7)])]
SKIES, NEEDS = ['kloppenheim_07_puresky', 'wasteland_clouds_puresky'], {'bridge.png': (0, 8)}
key = B.key                                                   # smooth steps through (frame, value) pairs

# ------------------------------------------------------------------ 2A: bank of lotus at the origin, bows at r = 14, the flagship at the bottom, run up on the sand
BANK, HEART = 13.0, 4.2
FLOWER = []
for i in range(12):
    a = math.radians(30 * i); s = 1.16 if i == 9 else 1.0; r_ = (11 if i == 9 else 14) + 16.2 * s; yaw = 30 * i + 90 + 3 * math.sin(i * 2.4 + 1) * (i != 9)
    FLOWER.append(Track(run=(r_ * math.cos(a), r_ * math.sin(a), yaw, 0), yaw=yaw, s_=s, seed=30 + i, phase=.452))
DRAG = np.array([-5.4, 3.7]), np.array([-.906, .423]), 1.15     # the one who is awake: start at f8, direction, m/s


def lap(X, Y, t):
    """Thin foam where the still water touches the bank."""
    r = np.hypot(X, Y) + 1.6 * noise(X, Y, 11, 5, 4); return 0, .34 * np.exp(-((r - 13.3 - .25 * math.sin(1.1 * t)) / .22) ** 2) * (.6 + noise(X, Y, 3, 8, 3))


SEA_A = water.Sea(rms=.03, caps=.02, tracks=FLOWER, extra=lap)

# ------------------------------------------------------------------ 2C: a sunlit strip of cliff at the lower edge, the giant on it (only his shadow is seen), clear shoal to the north
HIT = 196 / F, (11.0, 123.0); LET1, TAKE, LET2, END = 180, 200, 214, 239; RIM, FOOT, STONE = 14.0, (-13.0, -12.0), (-43.0, -9.0, 19.5)       # frames of both throws; cliff height, where he stands, where the second crag lies


class Thrown(Track):
    def state(s, t): x, y, a, v = super().state(t); return x, y, a, min(v, 5 - 4.55 * float(smooth(HIT[0] - .05, HIT[0] + .35, t)))           # driven backwards she draws no bow wave and no puddles


FLAG = Thrown([(160 / F, 9, 80), (196 / F, 9, 87.5), (203 / F, 8.8, 86.4), (225 / F, 6.0, 81.8), (240 / F, 4.6, 81.4)], s_=1.16, seed=1, phase=.452, yaw=lambda t: -2 + 13 * float(smooth(196 / F, 222 / F, t)))
AWAY = [Track(run=(x, y - 160 / F * 5.5, -3, 5.5), seed=q) for x, y, q in ((105, 118, 3), (121, 104, 6), (136, 123, 8))]     # three of the fleet flee at the top right, wakes outside the last frame
CLIFF = land.Land((-210, -70, 210, 40), lambda X, Y: 5.5 - Y + 4.2 * noise(X, Y, 34, 3, 4) + 9 * smooth(35, 110, np.abs(X)) * noise(X, Y, 80, 9, 2), res=.5, seed=4, beach=0, cliff=RIM,
                  shape=lambda X, Y, D, z: (lambda q: np.where(D > 0, q, np.maximum(z, q)))(-8 + (RIM + 8 + 1.4 * noise(X, Y, 45, 6, 3) + 1.0 * noise(X, Y, 9, 7, 4)) * (.42 * smooth(-2.2, 1.8, D + 1.3 * noise(X, Y, 7, 8, 4)) + .58 * smooth(1.8, 5.4, D + 1.8 * noise(X, Y, 11, 18, 4))))).scatter_rocks(70, (.6, 3.4), (-11, 2))


class Fading(water.Splash):
    """Torn foam instead of a disc, spreading and drifting; gone before the join."""
    def add(s, X, Y, t):
        a = t - s.t; n = noise(X, Y, 9, 71, 4); m = noise(X, Y, 2.6, 72, 3); r = 1 + .30 * n + .10 * m; z, f = super().add(s.x + (X - s.x) * r, s.y + (Y - s.y - 1.5 * a) * r, t); return np.maximum(z, -1.1), f * np.clip(1.1 + .8 * n + .5 * m, .3, 1.7) * (1 - .8 * float(smooth(226 / F, 238 / F, t)))


SPLASH = Fading(*HIT[1], HIT[0], 6.4)
def settle(X, Y, t): return 0, -4 * float(smooth(224 / F, 236 / F, t)) * smooth(72, 66, Y)               # the last of her wake dies: nothing but the crag may stand in the join


SEA_C = water.Sea(rms=.10, caps=.03, tracks=[FLAG, *AWAY], lands=[CLIFF], splashes=[SPLASH], surf=.9, trail=17, extra=settle)


def shoal_bed(land_):
    """Pale sand 2 to 4 m down, bars and channels turned against the axes so that no grid shows."""
    import props_water as W
    base = W.sand(2.6, 0, 78, land=land_)
    def f(X, Y):
        u, v = .82 * X + .57 * Y, -.57 * X + .82 * Y; z = 1.4 * noise(u, v * 1.6, 64, 31, 4) + .55 * noise(u + 40, v * 1.4, 23, 32, 4) + .22 * noise(u, v * 2.2, 6.5, 33, 3); return base(X, Y) - 5 * smooth(-1, 2, land_.dist(np.clip(X, land_.x0, land_.x[-1]), np.clip(Y, land_.y0, land_.y[-1]))) + np.minimum(z - .7 * smooth(70, 150, np.abs(X)), 1.5) * smooth(9, 26, Y)
    return f


def pose(t):
    """The shepherd: holds the crag up, flings it, reaches down for another, heaves it up, flings it at us and staggers back."""
    f = t * F; mix = lambda a, b, u: {a: 1 - u + 1e-3, b: u + 1e-3}; s = lambda a, b: float(smooth(a, b, f))
    if f < 177: return mix('crouch', 'lift', .72 + .28 * s(158, 173))
    if f < LET1: return mix('lift', 'crouch', .13 * s(176, 179.5))
    if f < 186: return mix('lift', 'fling', s(LET1 - .5, LET1 + 3.5))
    if f < TAKE: return mix('fling', 'reach', s(186, 197))
    if f < 206: return mix('reach', 'heave', s(TAKE, 206))
    if f < LET2: return mix('heave', 'lift', s(206, 211.5))
    if f < 222: return mix('lift', 'fling', s(LET2 - .5, LET2 + 3.5))
    return mix('fling', 'crouch', s(222, 234))


def stand(t): return (*FOOT[:1], FOOT[1] - 52 * float(smooth(224, 238, t * F)), RIM + .3)


def hold(t):
    """Where the crag is while he has it: between his hands, a little above; before that on the ground beside him."""
    j = B.skeleton(pose(t)); q = (j['handR'] + j['handL']) / 2 * 55 * (1.3, 1, 1) + stand(t) + (0, 0, 4.2); f = t * F
    return q if f < LET1 or f > 206 else np.array(STONE) + (q - STONE) * float(smooth(TAKE + 1, 206, f))


def rock1(t):
    """Flight from his hands to the water ahead of the bow, wide of the ship, then gone."""
    a = hold(LET1 / F - 1e-4); b = np.array([*HIT[1], 0.0]); u = float(np.clip((t - LET1 / F) / (HIT[0] - LET1 / F), 0, 1.15)); u = 1 - (1 - u) ** 1.25 if u < 1 else 1 + (u - 1) * .6
    return np.array([a[0] + (b[0] - a[0]) * u ** 2.6, a[1] + (b[1] - a[1]) * u, a[2] * (1 - u) + 34 * u * (1 - u)])


def rock2(t):
    """Up from the lower edge into the lens; slows as it nears the top of its arc, so that it fills the last frame, centred."""
    a = hold(LET2 / F); u = float(np.clip((t * F - LET2) / (END - LET2), 0, 1.06)); g = 1 - abs(1 - u) ** 1.75 * np.sign(1 - u); return a * (1 - g) + np.array([1.33, np.interp(t * F, range(LET2, END + 1), [SHOTS[2].view(q)[1] for q in range(LET2, END + 1)]) - .3, 113.0]) * g          # y: straight below the camera at the end


# ------------------------------------------------------------------ building blocks
def noise3(p, size, seed, octaves=4):
    """Smooth noise in space for (n, 3) points, about -1..1."""
    G = np.random.default_rng(seed).standard_normal((32, 32, 32)).astype(np.float32); o = 0; a = 1.0
    for k in range(octaves):
        q = p / size * 2 ** k + 7.3 * k + 9; i = np.floor(q).astype(int); f = q - i; f = f * f * (3 - 2 * f); s = 0
        for c in range(8): d = np.array([c & 1, c >> 1 & 1, c >> 2]); j = (i + d) & 31; s = s + G[j[:, 0], j[:, 1], j[:, 2]] * np.prod(np.where(d, f, 1 - f), 1)
        o = o + a * s; a *= .5
    return o * .75


def boulder(K, name, seed, mt, level=6, planes=26, cut=(.74, .97)):
    """Broken block of radius about 1: a ball split along planes, chipped, cracked, then weathered."""
    import bmesh, bpy
    b = bmesh.new(); bmesh.ops.create_icosphere(b, subdivisions=level, radius=1); me = bpy.data.meshes.new(name); b.to_mesh(me); b.free()
    v = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', v); v = v.reshape(-1, 3); r = np.random.default_rng(seed); warp = v + .10 * np.stack([noise3(v, .45, seed + 20 + i, 3) for i in range(3)], 1)
    def split(n, lo, hi, k): d = r.normal(0, 1, (n, 3)); d /= np.linalg.norm(d, axis=1)[:, None]; q = r.uniform(lo, hi, n) / np.maximum(warp @ d.T, 1e-3); return -np.log(np.exp(-np.minimum(q, 3) * k).sum(1)) / k
    R = np.minimum(split(planes, *cut, 60) + .03, split(90, .90, 1.02, 90) + .02); q = noise3(v, .33, seed + 2, 5); crack = 1 - np.minimum(np.abs(noise3(v, .6, seed + 3, 4)) * 7, 1); chip = np.maximum(noise3(v, .20, seed + 5, 3) - .35, 0)
    R = np.minimum(R, 1.06) + .030 * q - .050 * crack ** 2 - .05 * chip + .012 * noise3(v, .06, seed + 4, 3); K.move(me, v * R[:, None]); me.polygons.foreach_set('use_smooth', np.ones(len(me.polygons), bool)); K.attr(me, crack=crack); me.materials.append(mt); return me


def rock_mat(K, dark=False):
    """Brown crag, pale where it was broken, earth in its cracks. The join wants its shaded side near (.030, .022, .016). dark: the one that ends the segment."""
    m = K.Mat('dark crag' if dark else 'crag'); p = m.objco(); k = 1; a = m.n('RGBToBW'); m.link(m.mix(.5, m.tex('aerial_rocks_02', 'Diffuse', p, 1.1 * k), m.tex('aerial_rocks_02', 'Diffuse', p, .37 * k)), a.inputs[0]); g = m.math('POWER', m.mul(a.outputs[0], 3.6), 1.6)
    c = m.mix(m.ramp(m.noise(p, 1.9, 7, .65), .35, .68), *(((.036, .021, .011), (.080, .049, .027)) if dark else ((.060, .040, .026), (.135, .092, .060)))); c = m.mix(1.0, c, m.mix(m.math('MINIMUM', g, 1.0), (.45, .43, .40), (1.5, 1.45, 1.4)), 'MULTIPLY')
    e = m.ramp(m.noise(p, 1.3, 6, .7), .55, .66); c = m.mix(m.mul(e, .7), c, (.060, .034, .018)); c = m.mix(m.mul(m.ramp(m.at('crack'), .15, .8), .8), c, (.020, .013, .009))
    m.bump(m.add(m.tex('aerial_rocks_02', 'Displacement', p, 1.1 * k), m.mul(m.tex('aerial_rocks_02', 'Displacement', p, .37 * k), .5), m.mul(m.noise(p, 11, 8, .72), .7)), 1.0, .06); return m.done(c, .88)


def lotus(K):
    """Meshes: four rose blooms, three gold ones, five leaves, buds; radius 1."""
    def petal(V, F_, A, a, L, w, el0, el1, lift, tone, r):
        s = np.linspace(0, 1, 6); el = np.radians(el0 + (el1 - el0) * s); ds = np.concatenate([[0], np.full(5, L / 5)]); rho = .10 + np.cumsum(np.cos(el) * ds); z = lift + np.cumsum(np.sin(el) * ds); hw = w * np.sin(np.pi * np.clip(s * .94 + .04, 0, 1) ** .72) ** .9; hw[-1] = .012
        n0 = sum(map(len, V)); q = np.array([-1, 0, 1.0]); R = np.repeat(rho[:, None], 3, 1); W = hw[:, None] * q; Z = z[:, None] + .32 * hw[:, None] * np.abs(q) + r.normal(0, .008, (6, 3)); c, n = math.cos(a), math.sin(a)
        V.append(np.stack([R * c - W * n, R * n + W * c, Z], -1).reshape(-1, 3)); A.append(np.stack([np.repeat(s, 3), np.full(18, tone)], 1)); F_ += [(n0 + 3 * i + j, n0 + 3 * i + j + 3, n0 + 3 * i + j + 4, n0 + 3 * i + j + 1) for i in range(5) for j in range(2)]

    def tint(name, base, mid, tip, core, pale=None):
        m = K.Mat(name); s, tn = m.at('along'), m.at('part'); q = m.rnd(); w = m.math('FRACT', m.mul(q, 7.31))
        if pale: mid, tip = (m.mix(m.ramp(w, .30, .62), a, b) for a, b in zip(pale, (mid, tip)))
        c = m.mix(m.ramp(s, .15, .62), base, mid); c = m.mix(m.mul(m.ramp(s, .45, 1.0), m.add(.25, m.mul(q, .95))), c, tip); c = m.mix(m.mul(m.ramp(m.noise(m.objco(), 7, 3), .5, .8), .25), c, base)
        c = m.mix(m.ramp(tn, .5, .6), c, core); m.b.inputs['Roughness'].default_value = .55; m.setv(m.b.inputs['Base Color'], c); b = m.n('BsdfTranslucent'); m.link(c, b.inputs[0]); mx = m.n('MixShader'); mx.inputs[0].default_value = .35; m.link(m.b.outputs[0], mx.inputs[1]); m.link(b.outputs[0], mx.inputs[2]); m.link(mx.outputs[0], m.out.inputs[0]); return m.m
    rose = tint('lotus rose', (.86, .74, .60), (.80, .47, .44), (.62, .075, .15), (.78, .46, .05), ((.86, .78, .66), (.84, .56, .48))); gold = tint('lotus gold', (.80, .44, .06), (.86, .50, .06), (.74, .26, .015), (.88, .60, .12), ((.90, .70, .30), (.88, .52, .10))); out = []
    for k in range(7):
        r = np.random.default_rng(60 + k); V, F_, A = [], [], []; op = r.uniform(.8, 1.15)
        for n, L, w, e0, e1, z in ((9, .92, .27, 14, 26, .0), (8, .78, .25, 34, 52, .05), (6, .58, .21, 58, 86, .08)):
            for i in range(n): petal(V, F_, A, (i + r.uniform(-.14, .14)) / n * 2 * math.pi + n, L * r.uniform(.88, 1.08), w * r.uniform(.9, 1.1), e0 * op, e1 * op, z, 0, r)
        for i in range(20): petal(V, F_, A, i / 20 * 2 * math.pi, .20 * r.uniform(.8, 1.2), .022, 40, 10, .16, 1, r)
        n0 = sum(map(len, V)); a = np.arange(12) / 12 * 2 * math.pi; V.append(np.concatenate([np.stack([.05 * np.cos(a), .05 * np.sin(a), 0 * a + .08], 1), np.stack([.145 * np.cos(a), .145 * np.sin(a), 0 * a + .30], 1), [[0, 0, .31]]])); A.append(np.column_stack([np.zeros(25), np.full(25, 1.0)])); F_ += [(n0 + i, n0 + (i + 1) % 12, n0 + 12 + (i + 1) % 12, n0 + 12 + i) for i in range(12)] + [(n0 + 12 + i, n0 + 12 + (i + 1) % 12, n0 + 24) for i in range(12)]
        me = K.mesh('lotus', (np.concatenate(V), F_), [rose if k < 4 else gold], True); A = np.concatenate(A); K.attr(me, along=A[:, 0], part=A[:, 1]); out.append(me)
    m = K.Mat('lotus leaf'); p = m.objco(); x, y, _ = m.xyz(p); an = m.mul(m.math('ARCTAN2', y, x), 17 / 6.28319); d = m.math('SQRT', m.add(m.mul(x, x), m.mul(y, y))); vein = m.mul(m.ramp(m.math('ABSOLUTE', m.math('SUBTRACT', m.math('FRACT', m.add(an, 20)), .5)), .10, .02), m.ramp(d, 1.1, .1))
    c = m.mix(m.rnd(), (.040, .105, .030), (.115, .185, .050)); c = m.mix(m.mul(m.ramp(m.noise(p, 1.5, 5), .5, .75), .45), c, (.17, .15, .045)); c = m.mix(m.mul(vein, .55), c, (.20, .27, .12)); c = m.mix(m.ramp(d, .93, 1.02), c, (.16, .10, .04)); m.bump(vein, .5, .03); m.b.inputs['Coat Weight'].default_value = .15; leaf = m.done(c, .38); pads = []
    for k in range(5):
        r = np.random.default_rng(80 + k); n = 34; a = np.linspace(.10, 2 * math.pi - .10, n); w = 1 + .05 * np.sin(3 * a + k) + .035 * np.sin(8 * a + 2 * k); V = [np.array([[0, 0, -.05]])]
        for q, z in ((.35, -.03), (.75, .02), (1.0, .07 + .05 * k / 4)): V.append(np.stack([q * w * np.cos(a), q * w * np.sin(a), z + .05 * q * np.sin(5 * a + k) + .03 * np.sin(9 * a)], 1))
        F_ = [(0, 1 + i, 2 + i) for i in range(n - 1)] + [(1 + j * n + i, 1 + j * n + n + i, 2 + j * n + n + i, 2 + j * n + i) for j in range(2) for i in range(n - 1)]; pads.append(K.mesh('leaf', (np.concatenate(V), F_), [leaf], True))
    return out[:4], out[4:], pads


def fused(K, V, F_, voxel, soft=3):
    """Overlapping parts melted into one skin: vertices, faces."""
    import bpy
    me = K.mesh('melt', (V, F_), [], True); o = K.obj('melt', me, K.S.collection); m = o.modifiers.new('fuse', 'REMESH'); m.mode, m.voxel_size = 'VOXEL', voxel; m = o.modifiers.new('soft', 'SMOOTH'); m.factor, m.iterations = .5, soft
    q = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); v = np.empty(len(q.vertices) * 3, np.float32); q.vertices.foreach_get('co', v); f = [tuple(p.vertices) for p in q.polygons]; o.to_mesh_clear(); bpy.data.objects.remove(o); bpy.data.meshes.remove(me); return v.reshape(-1, 3), f


def sleeper(K, kind, r, lifted=False, h=1.86):
    """A man asleep on the ground, head towards +Y, lowest point at z = 0. kind: 0 on his back, 1 curled on one side, 2 face down. lifted: arms held up beyond his head."""
    j = lambda q=.12: r.uniform(-q, q); w = lambda: math.radians(r.uniform(18, 62)); d = lambda a, y=-.08: (math.sin(a), y, -math.cos(a)); up = lambda: math.radians(r.uniform(105, 165)); q = {}
    for k in ('', 'l'): a = up() if r.random() < .40 else w(); q[k + 'arm'] = d(a); q[k + 'fore'] = d(a + r.uniform(-.2, 1.5) * (1 if a < 1.6 else .8), .02); q[k + 'thigh'] = (.16 + abs(j(.18)), .06, -1); q[k + 'shin'] = (.06 + j(.10), -.04, -1)
    if kind != 1 and r.random() < .6: q['thigh'], q['shin'] = (.75, .10, -.75), (-.45, -.02, -.9)                             # one knee drawn out sideways
    if kind == 1: q.update(thigh=(.05, .95, -.45), shin=(0, -.55, -.85), lthigh=(.05, .70, -.75), lshin=(0, -.55, -.85), arm=(-.05, .85, -.25), fore=(-.1, .30, .9), larm=(.05, .75, .15), lfore=(-.3, .45, .7))
    if lifted: q.update(arm=(.05, .62, .78), fore=(-.15, .62, .78), larm=(.05, .62, .78), lfore=(-.15, .62, .78), thigh=(.14, 0, -1), lthigh=(.10, 0, -1), shin=(.08, 0, -1), lshin=(-.02, 0, -1))
    J = B.skeleton(dict(q, spine=(j(.08), .16 if kind == 1 else 0, 1), head=(j(.5), .25 * (kind == 1), .9), twist=j(9))); hip = J['hip']; rt, fw, S = J['axes']; V, F_ = B.body(J, 1.06, .8); m = P.Build(r); tone, skin = r.random(), r.uniform(.2, .8)
    mm = lambda v: (np.asarray(v) - hip) * h; e = r.random() * 6.3; a = np.arange(26) / 26 * 2 * math.pi; rows = [(-.20, .125, .070), (-.12, .122, .078), (-.03, .114, .082), (.06, .100, .078), (.15, .114, .086), (.24, .130, .086), (.275, .098, .066)]; T = []                         # tunic from the shoulders to the knee
    legs = (J['kneeR'] + J['kneeL']) / 2 - hip; legs = legs / np.linalg.norm(legs); lean = abs(J['kneeR'] - J['kneeL'])[0] * .30
    for z, rx, ry in rows: c = (S * z if z > 0 else -legs * z); k = 1 + .05 * np.sin(5 * a + e + 9 * z) + .04 * np.sin(9 * a - e); T.append(c + rt * (np.cos(a) * k * (rx + lean * (z < -.05)))[:, None] + fw * (np.sin(a) * k * ry)[:, None])
    v, f = fused(K, mm(V), F_, .020); m.add(v, f, P.SKIN, skin)
    if r.random() < .8: m.add(np.concatenate(T) * h, [(26 * i + k, 26 * i + (k + 1) % 26, 26 * i + 26 + (k + 1) % 26, 26 * i + 26 + k) for i in range(6) for k in range(26)], P.TUNIC, tone)
    else: n = 3; m.add(np.concatenate(T[:n + 1]) * h, [(26 * i + k, 26 * i + (k + 1) % 26, 26 * i + 26 + (k + 1) % 26, 26 * i + 26 + k) for i in range(n) for k in range(26)], P.TUNIC, tone)
    hd = J['head'] - J['neck']; hd /= np.linalg.norm(hd); H = np.stack([rt, np.cross(hd, rt), hd], 1); top = mm(J['head']); m.ball(top - H[:, 1] * .035 + hd * .02, np.array([.108, .112, .128]), P.HAIR, H, tone=.3); m.ball(top + H[:, 1] * .070 - hd * .085, np.array([.062, .052, .075]), P.HAIR, H, tone=.3)
    roll = {0: 0, 1: 1.25 * (1 if r.random() < .5 else -1), 2: math.pi}[kind]; c, n = math.cos(roll), math.sin(roll); M = np.array([[c, 0, n], [0, 1, 0], [-n, 0, c]]) @ np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0.0]]); v = [x @ M.T for x in m.v]; low = np.percentile(np.concatenate(v)[:, 2], 3); m.v = [np.column_stack([x[:, :2], np.maximum(x[:, 2] - low, -.03)]) for x in v]; return m


WALK = [dict(spine=(0, .55, .85), head=(0, .75, .6), arm=(.05, .35, -.92), fore=(-.05, .45, -.88), thigh=(.12, a, -.9), shin=(.06, a - .5, -.95), lthigh=(.12, b, -.9), lshin=(.06, b - .5, -.95)) for a, b in ((.62, .02), (.02, .62))]

def walk(u): return {k: np.array(WALK[0][k]) * (1 - u) + np.array(WALK[1][k]) * u for k in WALK[0]}


def P_cloth(K):
    m = K.Mat('worn cloaks'); p = m.objco(); c = m.steps(m.rnd(), [(0, (.46, .39, .28)), (.3, (.26, .055, .030)), (.5, (.36, .24, .11)), (.68, (.16, .15, .13)), (.82, (.50, .44, .34))]); n = m.noise(p, 2.2, 6, .6); m.bump(n, .8, .08); return m.done(m.mix(m.mul(m.ramp(n, .4, .7), .4), c, (.12, .09, .06)), .9)


def lattice(R, gap, seed, jit=.28):
    """Points filling a disc like cells: hexagonal, shaken."""
    n = int(R / gap) + 2; i, j = np.meshgrid(np.arange(-n * 2, n * 2 + 1), np.arange(-n * 2, n * 2 + 1)); r = np.random.default_rng(seed); x, y = (i + .5 * (j % 2)) * gap, j * gap * .866; k = np.hypot(x, y) < R; x, y = x[k], y[k]
    return x + r.uniform(-jit, jit, len(x)) * gap, y + r.uniform(-jit, jit, len(x)) * gap


# ------------------------------------------------------------------ the scene
def flower(K, W):
    """Shot 2A."""
    import geo
    c = K.coll('lotus', 0); r = K.rng(21); K.sky('wasteland_clouds_puresky', .55, (.86, .95, 1.10), 40, shot=0); K.sun(c, (1, .90, .74), 4.5, -132, 40, .010)
    base = W.sand(2.5, .85, 46, bank=(0, 0, BANK, .42)); bed = lambda X, Y: base(X, Y) - 2.6 * smooth(26, 105, np.hypot(X, Y) + 22 * noise(X, Y, 70, 15, 3)) - .25 * smooth(8, 13, np.hypot(X, Y)); top = lambda x, y: float(bed(np.array([x]), np.array([y]))[0])
    W.clearwater(c, SEA_A, bed, extent=(-135, -105, 135, 105), res=.9, weed=.55, bright=2.35, absorb=(.155, .034, .040), milk=.011, veil=(.008, .105, .085), caustics=.85)
    decks = []
    for i, k in enumerate(FLOWER): decks.append(P.ship(K, c, k, SEA_A, 'awning', flag=i == 9, stripes=True, oars='moored', crew=False)); [setattr(o, 'color', (o.color[0], (i * .382 + .1) % 1 * (i != 9), (i * .618) % 1, 1)) for o in decks[-1].all]      # each awning faded and cut its own way
    rose, gold, pads = lotus(K); men = []; d0, dd, dv = DRAG; way = lambda x, y: np.hypot(*((np.array([x, y]) - d0) - np.clip((np.array([x, y]) - d0) @ dd, -2.6, 8.5) * dd))       # distance from the trail in the flowers
    lying = []
    for i in range(9): lying.append(P._mesh(K, 'sleeper', sleeper(K, (0, 0, 1, 0, 2, 0, 1, 0, 2)[i], np.random.default_rng(200 + i))))
    x, y = lattice(11.6, 2.35, 4, .34)
    for i in r.permutation(len(x)):
        if len(men) < 38 and np.hypot(x[i], y[i]) > 3.4 and way(x[i], y[i]) > 1.7: a = r.uniform(0, 6.3); men.append((x[i], y[i], a, r.uniform(.96, 1.06))); K.obj('sleeper', lying[r.integers(0, 9)], c, (x[i], y[i], top(x[i], y[i]) + .03), (0, 0, a), men[-1][3])
    near = lambda x, y: min(float(np.hypot(*(np.array([x + math.sin(a) * q, y - math.cos(a) * q]) - (mx, my)))) - .24 for mx, my, a, s in men for q in (.75, .35, -.1, -.5, -.85)) if men else 9
    cloth = [P_cloth(K)]                    # cloaks they lie on
    for k in range(6):
        u, v = np.meshgrid(np.linspace(-1, 1, 13), np.linspace(-1, 1, 21)); V = np.stack([u * (.62 + .06 * np.sin(v * 5 + k)), v * (1.05 + .06 * np.cos(u * 4 + k)), .02 + .045 * noise(u * 1.0, v, .5, k + 3, 3) + .02], -1); me = K.grid('cloak', V, cloth[0])
        for n, (mx, my, a, s) in enumerate(men):
            if n % 6 == k: K.obj('cloak', me, c, (mx, my, top(mx, my)), (0, 0, a + r.uniform(-.4, .4)), r.uniform(.9, 1.15))
    def put(me, x, y, z, s, tilt=.15): return K.obj('lotus', me, c, (x, y, z), (*r.uniform(-tilt, tilt, 2), r.uniform(0, 6.3)), s)
    x, y = lattice(16.5, .66, 5); R = np.hypot(x, y) + 1.4 * noise(x, y, 9, 12, 3)
    for a, b, q in zip(x, y, R):                              # leaves: closed near the heart, open towards the sand, some afloat
        if r.random() < (.95 - .70 * float(smooth(8.5, 12.2, q))) * (1 if q < 12.6 else .55 * (noise(a, b, 7, 33, 2) > .25)) and near(a, b) > .10 and way(a, b) > .62: put(pads[r.integers(0, 5)], a, b, max(top(a, b) + r.uniform(.06, .20), .035), r.uniform(.30, .56), .10 if q > 12.4 else .22)
    x, y = lattice(HEART + 1.1, .50, 6, .34); R = np.hypot(x, y) + .75 * noise(x, y, 2.4, 44, 3); G = R < HEART + .1            # the heart: gold, its edge broken by the roses
    for a, b, q in zip(x[G], y[G], R[G]):
        if r.random() < .97 - .35 * float(smooth(HEART - .9, HEART, q)): put(gold[r.integers(0, 3)], a, b, top(a, b) + r.uniform(.14, .34), r.uniform(.26, .40) + .24 * r.random() ** 3, .30)
        elif r.random() < .6: put(pads[r.integers(0, 5)], a, b, top(a, b) + r.uniform(.10, .24), r.uniform(.24, .40), .3)
    x, y = lattice(15.5, .70, 7, .40); inner = np.hypot(x, y) + .75 * noise(x, y, 2.4, 44, 3); drift = noise(x, y, 3.2, 51, 3); R = np.hypot(x, y) + 1.2 * noise(x, y, 6, 14, 3)
    for a, b, q, e, d in zip(x, y, R, inner, drift):
        if e > HEART + .1 and r.random() < (.62 + .75 * d - .40 * float(smooth(6.5, 11.8, q))) * (1 if q < 12.4 else .4 * (noise(a, b, 7, 33, 2) > .25)) and near(a, b) > .42 and way(a, b) > .85: put(rose[r.integers(0, 4)], a, b, max(top(a, b) + r.uniform(.12, .30), .07), r.uniform(.24, .46) + .22 * r.random() ** 3, .28)
    jars = []                                                 # jars and baskets of the landing party, mooring lines to stones
    for i in range(3): m = geo.Mesh(); geo.jar(m, 0, 0, 0, .58 + .10 * i); jars.append(K.mesh('jar', m, ['clay'] * 5, True))
    stone = K.textured('mooring stone', 'aerial_rocks_02', 3, (.75, .70, .62), .5, .9, 0)
    for i, k in enumerate(FLOWER):
        a = math.radians(30 * i + 5 * math.sin(i * 3.1)); p = np.array([11.9 * math.cos(a), 11.9 * math.sin(a)]); z = top(*p); b = P.Build(np.random.default_rng(i)); e = k.at(0) * ((11.6 if i == 9 else 14.6) / np.hypot(*k.at(0))); b.rope((*e, 2.5 * k.s), (*p, z + .25), .045, .25, 9); K.obj('line', P._mesh(K, 'line', b), c)
        K.obj('stone', K.mesh('stone', geo.rock(K.rng(i)), [stone]), c, (*p, z + .1), (0, 0, i), (.42, .34, .30))
        for j in range(int(r.integers(1, 4))): q = a + r.uniform(-.13, .13) + .10; d = r.uniform(11.2, 12.6); s = r.random() < .5; K.obj('jar', jars[j], c, (d * math.cos(q), d * math.sin(q), top(d * math.cos(q), d * math.sin(q)) + (.16 if s else 0)), (1.45 if s else 0, 0, r.uniform(0, 6.3)), r.uniform(.8, 1.1))
        for l, x_, tn in ((9.9, .1, .3), (11.6, -.2, 2.9), (6.4, .0, .05))[:2 + (i % 3 == 0)]:             # asleep on the fore deck
            K.obj('sleeper', lying[r.integers(0, 9)], c, (x_, l - .2, (P.sheer(l) - .02) if l > 9 else 1.12), (0, 0, tn + r.uniform(-.25, .25)), .98, parent=decks[i].o)
    fish = K.mesh('fish', ([(0, .5, 0), (.09, .1, 0), (.05, -.3, 0), (.10, -.5, 0), (-.10, -.5, 0), (-.05, -.3, 0), (-.09, .1, 0)], [(0, 6, 5, 4, 3, 2, 1)]), [K.plain('fish', (.03, .045, .04), .5)]); swarm = []
    for sx, sy, a, n in ((33, 52, .6, 70), (-61, 17, 2.4, 80), (38, -47, 4.0, 60), (-20, -13, 1.2, 45)):
        for i in range(n): g = r.normal(0, 1, 2) * (4.2, 2.0); swarm.append((K.obj('fish', fish, c, s=r.uniform(.35, .75)), sx + g[0], sy + g[1], a + r.normal(0, .18), r.uniform(0, 6.3)))
    pair = K.obj('dragged', None, c); turn = math.atan2(-dd[0], dd[1]); pair.rotation_euler = (0, 0, turn); K.obj('dragged', P._mesh(K, 'dragged', sleeper(K, 0, np.random.default_rng(301), True)), c, (0, -1.55, .02), parent=pair)     # he is pulled by the wrists
    where = lambda t: d0 + dd * dv * (t - 8 / F); step = lambda t: .5 + .5 * math.sin((t - 8 / F) * 1.15 * math.pi)
    B.giant(K, c, lambda t: walk(step(t)), 1.86, lambda t: (*where(t), top(*where(t))), math.degrees(turn) + 180, bulk=1.08, voxel=95, locks=26, dress=.09, seed=4)

    def pose_(t):
        p = where(t); pair.location = (*p, top(*p))
        for o, x, y, a, h in swarm: b = a + .25 * math.sin(.7 * t + .2 * x); o.location = (x - math.sin(a) * 1.3 * t, y + math.cos(a) * 1.3 * t, -1.2 - .5 * math.sin(h)); o.rotation_euler = (0, 0, b + .18 * math.sin(t * 9 + h))
    return pose_


def shadow(K, W):
    """Shot 2C."""
    c = K.coll('shoal', 2); K.sky('wasteland_clouds_puresky', .55, (.92, .97, 1.05), 40, shot=2); K.sun(c, (1, .96, .90), 4.6, -90, 33, .010)
    W.clearwater(c, SEA_C, shoal_bed(CLIFF), extent=(-195, -30, 195, 215), res=1.0, weed=.52, bright=2.3, absorb=(.20, .040, .040), milk=.016, veil=(.008, .115, .110), caustics=.85, cell=1.6)
    K.terrain(c, CLIFF, K.ground_mat(green=.55)); T = K.trees(8, 0); thick = lambda x, y: smooth(-.1, .35, noise(x, y, 26, 5, 3))
    K.scatter(c, CLIFF, T, 70, seed=3, scale=(.45, .95), shore=(5.5, 22), height=(9, 60), slope=2, density=lambda x, y: thick(x, y) * (np.abs(x - FOOT[0]) > 24), sink=.3); K.scatter(c, CLIFF, T, 260, seed=4, scale=(.12, .32), shore=(5, 22), height=(8, 60), slope=2.5, density=lambda x, y: .15 + thick(x, y), sink=.2)
    P.ship(K, c, FLAG, SEA_C, 'sail', flag=True, tilt=lambda t: 25 + 9 * _bump(t) * math.sin(6 * (t - HIT[0])), oars=lambda t: (1 - .9 * _bump(t) , 0, .35 * _bump(t)), trim=lambda t: .24 * _kick(t), heel=lambda t: .20 * _kick(t - .12))
    for k in AWAY: P.ship(K, c, k, SEA_C, 'sail', tilt=22)
    B.giant(K, c, pose, 55, stand, broad=1.3, bulk=1.42, locks=190, dress=.17, seed=3)
    mt = rock_mat(K); n = 5 if K.SMALL else 7; one, two = K.obj('rock 1', boulder(K, 'crag', 5, mt, 5 if K.SMALL else 6), c, s=(8.8, 7.6, 7.2)), K.obj('rock 2', boulder(K, 'crag 2', 11, rock_mat(K, True), n + 1 - (n == 7)), c, s=8.08)
    r = K.rng(9); clods = []; soil = K.plain('soil', (.085, .052, .030), 1); lumps = [boulder(K, 'clod', 40 + i, soil, 2) for i in range(4)]
    for i in range(70): d = r.normal(0, 1, 3); d /= np.linalg.norm(d); clods.append((K.obj('clod', lumps[i % 4], c), .12 + .45 * r.random() ** 3, d, r.uniform(0, .45), r.uniform(.6, 2.6), r.uniform(-6, 6, 3)))

    def place1(t): f = t * F; one.hide_render = f > HIT[0] * F + .6; one.location = hold(t) if f < LET1 else rock1(t); u = max(t - LET1 / F, 0); one.rotation_euler = (-5.5 * u, 1.6 * u, .4 + .8 * u)

    def place2(t):
        f = t * F; two.location = hold(t) if f < LET2 else rock2(t); u = max(f - LET2, 0) / F; two.rotation_euler = (-1.15 + .9 * u, .5 * u, math.radians(60) * (t - LET2 / F))
        for o, size, d, lag, v, w in clods:                         # earth and stones that come loose and fall behind
            u = t - LET2 / F - lag; o.hide_render = u < 0 or f > 238; o.scale = (size * (1 - float(smooth(231, 238.5, f))) + 1e-3,) * 3
            if u >= 0: a = LET2 / F + lag; q = rock2(a) + d * 7.6; vel = (rock2(a + .06) - rock2(a)) / .06; o.location = q + vel * .88 * u + d * v * u - np.array([0, 0, 9 * u * u]); o.rotation_euler = w * u
    wet, b1, b2 = W.burst(c, *HIT[1], HIT[0], 5.8, n=.6 if K.SMALL else 1), W.blur([one], place1, .24), W.blur([two, *[q[0] for q in clods]], place2, .20)
    return lambda t: (b1(t), b2(t), wet(t))


def _kick(t): u = t - HIT[0] - .10; return 0.0 if u < 0 else math.exp(-1.7 * u) * math.sin(5.6 * u)
def _bump(t): return key(t * F, (196, 0), (199, 1), (214, 1), (232, .2))


def build(K):
    import props_water as W
    a = flower(K, W); c = K.coll('face', 1); K.sky(strength=.05, shot=1); B.cyclops(K, c); b = shadow(K, W); R = K.S.render

    def show(shot, t):
        f = t * F; R.use_motion_blur = shot == 2 and K.TAG != 'z' and (LET1 - 1 < f < HIT[0] * F + 1 or f > LET2 - 1)                   # only while a crag flies: it costs time in every picture
        a(t) if shot == 0 else b(t) if shot == 2 else None
    return show


# ------------------------------------------------------------------ air
def volumes(shot, t):
    f = t * F
    if shot == 1: return B.air(t)
    if shot == 0:                                             # the last of the mist, lying on the water outside the flower
        k = 1 - .55 * float(smooth(10, 60, f)); Q = [dict(shape='slab', at=(x, y, 5), size=(sx, sy, 3.2), density=.030 * k, scale=26, cover=(.02, .60), drift=(1.6, .8, 0), color=(1, 1, 1), yaw=w, seed=i, shade=.2) for i, (x, y, sx, sy, w) in enumerate(((-88, 34, 62, 30, 20), (84, 46, 58, 26, -25), (-66, -58, 60, 24, -15), (92, -44, 56, 30, 30)))]
        return dict(puffs=Q, sun=dict(az=-132, el=40, color=(.62, .57, .48)), sky=(.17, .20, .23))
    a, Q = t - HIT[0], []; x, y = HIT[1]
    if 0 <= a < 3:                                            # mist around the thrown water, then blown away
        Q.append(dict(shape='ball', at=(x, y + 1 + 4 * a, 3 + 8 * min(a, 1)), size=(8 + 9 * a, 8 + 9 * a, 5 + 7 * min(a, 1)), density=.34 * math.exp(-1.5 * a) * float(smooth(0, .15, a)), scale=6, cover=(-.02, .55), drift=(1, 3, 4), color=(1, 1, 1), shade=.7, soft=.7))
    if f > LET2: u = (f - LET2) / F; q = rock2(t) * .8 + rock2(t - 3 / F) * .2 - (0, 0, 7); Q.append(dict(shape='ball', at=tuple(q), size=(9, 9, 8), density=.040 * math.exp(-1.2 * u) * float(smooth(0, .1, u)), scale=3.5, cover=(.10, .60), drift=(0, 3, 9), color=(.62, .45, .30), soft=.7, seed=4))       # dust off the crag
    return dict(puffs=Q, sun=dict(az=-90, el=33, color=(.68, .66, .62)), sky=(.16, .20, .24))


def sparks():
    x, y = HIT[1]; return B.embers(1) + [dict(kind='spray', at=(x, y, 0), n=1600, spread=7, t0=HIT[0], speed=24, size=[.08, .26], gain=.42, cold=[.5, .52, .54], hot=[.62, .64, .65], shot=2),
                                         dict(kind='mote', at=(0, 0, 2), n=260, spread=10, size=[.02, .05], cold=[.5, .34, .10], hot=[.7, .55, .2], gain=.5, shot=0)]


# ------------------------------------------------------------------ grade, fades, bridge
GRADES = {0: dict(exposure=1.25, shadows=(0, .002, .004), saturation=1.08, vignette=.26), 1: dict(exposure=B.exposure, shutter=lambda t: .12 + .22 * float(smooth(128 / F, 146 / F, t))), 2: dict(exposure=1.24, shadows=(0, .002, .005), saturation=1.04, vignette=.26, near=125)}
FADES = [(156.5 / F, 159.5 / F, 1, 0, (1, 1, 1)), (160.3 / F, 167 / F, 0, 1, (1, 1, 1))]
PALE, CREAM = np.array([225, 230, 235], np.float32) / 255, np.array([1.0, .968, .905], np.float32)
LAST1 = np.array([1.94, 439.1, 50.4, 76.8, 2.5, 26.0])                                                      # segment 1's camera in that frame
CRACK = Bolt(3 / F, (-95, 1500, 620), (-14, 1330, 0), k=1.25, again=((1 / F, .9), (2 / F, .9)), seed=23, width=5)


def overlay(img, t):
    f = int(round(t * F)); h, w = img.shape[:2]
    if f >= 30: return img
    import post
    if f < 8:                                                 # push in about pixel (640, 150) of 1280 x 720
        p = os.path.join(WORK, 'bridge.png'); z = 1.0065 ** (f + 1); X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)); q = lambda n: w * 640 / 1280 if n else h * 150 / 720
        if os.path.exists(p): a = post.pixels(p); a = post.resize(np.stack([a[c] for c in 'RGB'], -1).astype(np.float32), (w, h), 'area' if a['R'].shape[1] > w else 'cubic'); img = post.sample(a, (X - q(1)) / z + q(1), (Y - q(0)) / z + q(0), 'cubic')
        if f >= 3:
            v = LAST1.copy(); b = post.bolt(np.zeros((h, w, 3), np.float32), np.full((h, w), 1e6, np.float32), v, CRACK, t); b = post.sample(b, (X - q(1)) / z + q(1), (Y - q(0)) / z + q(0), 'linear')
            glow = np.exp(-((X / w - .5) / .30) ** 2 - ((Y / h - .24) / .34) ** 2)[..., None]; k = (0, 0, 0, .20, .42, .70, .90, 1.0)[f]; c = np.clip(k * (1 + .55 * glow * (1 - k)), 0, 1); img = 1 - (1 - np.clip(img, 0, 1)) * (1 - np.clip(b / (1 + b), 0, 1)); g = 1 + 3.2 * k; img = img * g / (1 + img * (g - 1)); c = c ** 1.45; img = img * (1 - c) + PALE * c                     # the sea lights up first, then goes white
        return img.astype(np.float32)
    n = 160; x, y = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-.5625, .5625, 90)); r = np.hypot(x, y); a = np.arctan2(y, x); u = (f - 8) / 21.0                       # sunlit mist, opening from the centre
    m = r + .34 * (post.fbm(x * 2.6 / (1 + .5 * u) + 20, y * 2.6 / (1 + .5 * u) + 9 - .3 * u, 7) - .5) * 2; o = -1.0 + 2.75 * u ** .85; m = smooth(o - .1, o + .95, m) if f > 8 else np.ones_like(r); m = post.resize(m.astype(np.float32), (w, h), 'cubic')[..., None]; q = float(smooth(8, 15, f)); return img * (1 - m) + (PALE * (1 - q) + CREAM * q) * m
