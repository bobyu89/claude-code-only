"""Segment 2, 10 to 20 s: the flower and the eye (BIBLE section 6).

    f0-7      bridge: the finished last frame of segment 1, pushed in, one more bolt, up to white.  No render.
              Copy segment 1's work/final/0239.png to WORK/bridge.png (any size). Without that file the bridge is only the flash.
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
SHOTS = [Shot(8 / F, 88 / F, keys((8, 0, 0, 150, 0, -20), (34, 0, 0, 124, 0, -9), (52, 0, 0, 86, 0, -2), (70, 0, 0, 44, 0, 3), (87, 0, 0, 24, 0, 6)), ease=4),
         Shot(88 / F, 160 / F, keys((88, -15, -4, 7.6, 0, 14), (108, -9, -2.5, 16, 0, 8), (122, -2, -.5, 19, 0, 3), (138, 0, 0, 10.5, 0, 0), (150, 0, 0, 6.2, 0, -3), (159, 0, 0, 4.8, 0, -5)), ease=4),
         Shot(160 / F, 240 / F, keys((160, 0, 78, 205, 0, 0), (184, 0, 78, 202, 0, 0), (200, 2, 80, 196, 0, 1), (218, 2, 78, 172, 0, 2), (239, 1, 70, 140, 0, 3)), ease=4, shake=[(196.5 / F, .5, 7)])]
SKIES = ['kloppenheim_07_puresky', 'wasteland_clouds_puresky']
key = B.key                                                   # smooth steps through (frame, value) pairs

# ------------------------------------------------------------------ 2A: bank of lotus at the origin, bows at r = 14, the flagship at the bottom
BANK, HEART = 13.0, 4.2
FLOWER = []
for i in range(12):
    a = math.radians(30 * i); s = 1.16 if i == 9 else 1.0; r_ = 14 + 16.2 * s; yaw = 30 * i + 90 + 3 * math.sin(i * 2.4 + 1) * (i != 9)
    FLOWER.append(Track(run=(r_ * math.cos(a), r_ * math.sin(a), yaw, 0), yaw=yaw, s_=s, seed=30 + i, phase=.452))
DRAG = np.array([-5.4, 3.7]), np.array([-.906, .423]), 1.15     # the one who is awake: start at f8, direction, m/s


def lap(X, Y, t):
    """Thin foam where the still water touches the bank."""
    r = np.hypot(X, Y) + 1.6 * noise(X, Y, 11, 5, 4); return 0, .34 * np.exp(-((r - 13.3 - .25 * math.sin(1.1 * t)) / .22) ** 2) * (.6 + noise(X, Y, 3, 8, 3))


SEA_A = water.Sea(rms=.03, caps=.02, tracks=FLOWER, extra=lap)

# ------------------------------------------------------------------ 2C: cliff south of y = 0 (never seen, only its shadow), giant on it, shoal to the north
HIT = 196 / F, (6.0, 125.0); LET1, TAKE, LET2 = 181, 205, 212
FLAG = Track([(160 / F, 6, 88), (196 / F, 6, 95.5), (203 / F, 6.0, 94.2), (225 / F, 5.4, 86.5), (240 / F, 5.2, 84.8)], s_=1.16, seed=1, phase=.452, yaw=lambda t: -2 + 9 * float(smooth(196 / F, 222 / F, t)))
AWAY = [Track(run=(x - .42 * 160 / F * 5, y - .9 * 160 / F * 5, -25, 5), seed=q) for x, y, q in ((92, 168, 3), (113, 163, 6), (134, 169, 8))]     # three of the fleet leave at the top right
CLIFF = land.Land((-210, -70, 210, 30), lambda X, Y: 1.0 - Y + 3.2 * noise(X, Y, 34, 3, 4) + 5 * smooth(40, 110, np.abs(X)) * noise(X, Y, 80, 9, 2), res=1.0, seed=4, beach=0, cliff=25,
                  shape=lambda X, Y, D, z: np.where(D > 0, (25 + 1.6 * noise(X, Y, 45, 6, 3) + 1.3 * noise(X, Y, 9, 7, 4)) * smooth(-.5, 3.4, D + 1.2 * noise(X, Y, 6, 8, 3)), z)).scatter_rocks(46, (.7, 3.2), (-9, 1))


class Fading(water.Splash):
    def add(s, X, Y, t): k = 1 - float(smooth(225 / F, 238 / F, t)); z, f = super().add(X, Y, t); return z * k, f * k              # gone before the join: nothing but water round the last crag


SPLASH = Fading(*HIT[1], HIT[0], 5.2)
SEA_C = water.Sea(rms=.12, caps=.05, tracks=[FLAG, *AWAY], lands=[CLIFF], splashes=[SPLASH], surf=.55)


def pose(t):
    """The shepherd: holds the crag up, leans back, throws, stoops for another, lifts it, throws at us."""
    f = t * F
    if f < 176: return {'lift': 1.0}
    if f < LET1: k = float(smooth(177, LET1, f)); return {'lift': 1 - k, 'throw': k + 1e-3}
    if f < TAKE: k = float(smooth(190, TAKE, f)); return {'throw': 1 - k + 1e-3, 'stoop': k + 1e-3}
    if f < LET2: k = float(smooth(TAKE, LET2 - 1, f)); return {'stoop': 1 - k + 1e-3, 'lift': k + 1e-3}
    k, q = float(smooth(LET2, LET2 + 5, f)), float(smooth(225, 238, f)); return {'lift': 1 - k + 1e-3, 'throw': k * (1 - q) + 1e-3, 'stoop': k * q + 1e-3}


def rock1(t, start):
    """Flight from his hands to the water ahead of the bow, then settled on the bottom."""
    T0 = LET1 / F; u = np.clip((t - T0) / (HIT[0] - T0), 0, 1); e = np.array([*HIT[1], 0.0]); p = start + (e - start) * u; p[2] = start[2] * (1 - u) + 30 * u * (1 - u)
    if t > HIT[0]: q = t - HIT[0]; p = np.array([HIT[1][0], HIT[1][1] + 1.5 * (1 - math.exp(-4 * q)), -4.6 * (1 - math.exp(-7 * q)) - 4.2 * float(smooth(1.0, 1.7, q))])
    return p


def rock2(t, start):
    """Up from the lower edge into the lens; slows as it nears the top of its arc, so that it fills the last frame, centred."""
    u = float(np.clip((t * F - LET2) / (239 - LET2), 0, 1.06)); g = 1 - abs(1 - u) ** 1.75 * np.sign(1 - u); return start * (1 - g) + np.array([1.13, 70.05, 113.0]) * g


# ------------------------------------------------------------------ building blocks
def noise3(p, size, seed, octaves=4):
    """Smooth noise in space for (n, 3) points, about -1..1."""
    G = np.random.default_rng(seed).standard_normal((32, 32, 32)).astype(np.float32); o = 0; a = 1.0
    for k in range(octaves):
        q = p / size * 2 ** k + 7.3 * k + 9; i = np.floor(q).astype(int); f = q - i; f = f * f * (3 - 2 * f); s = 0
        for c in range(8): d = np.array([c & 1, c >> 1 & 1, c >> 2]); j = (i + d) & 31; s = s + G[j[:, 0], j[:, 1], j[:, 2]] * np.prod(np.where(d, f, 1 - f), 1)
        o = o + a * s; a *= .5
    return o * .75


def boulder(K, name, seed, mt, level=6):
    """Broken block of radius 1, nearly round: a ball cut by planes, then weathered."""
    import bmesh, bpy
    b = bmesh.new(); bmesh.ops.create_icosphere(b, subdivisions=level, radius=1); me = bpy.data.meshes.new(name); b.to_mesh(me); b.free()
    v = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', v); v = v.reshape(-1, 3); r = np.random.default_rng(seed)
    n = r.normal(0, 1, (34, 3)); n /= np.linalg.norm(n, axis=1)[:, None]; h = r.uniform(.875, .99, 34); c = np.maximum(v @ n.T, 1e-3); R = 1.02 + .05 * noise3(v, .8, seed + 1)
    cut = h / c; R = np.minimum(R, -np.log(np.exp(-cut * 30).sum(1)) / 30 + .035); q = noise3(v, .33, seed + 2, 5); crack = 1 - np.minimum(np.abs(noise3(v, .5, seed + 3, 4)) * 5, 1)
    R = R + .022 * q - .030 * crack ** 2 + .008 * noise3(v, .06, seed + 4, 3); K.move(me, v * R[:, None]); me.polygons.foreach_set('use_smooth', np.ones(len(me.polygons), bool)); me.materials.append(mt); return me


def rock_mat(K, metres=1.0):
    """Brown-black rock with earth in its cracks (colour of the join: .030, .022, .016). metres: size of the object."""
    m = K.Mat('dark crag'); p = m.objco(); k = 1 / metres; a = m.n('RGBToBW'); m.link(m.mix(.55, m.tex('aerial_rocks_02', 'Diffuse', p, 1.5 * k), m.tex('aerial_rocks_02', 'Diffuse', p, .52 * k)), a.inputs[0]); g = m.math('POWER', m.mul(a.outputs[0], 3.6), 2.0)
    c = m.mix(m.ramp(m.noise(p, 2.4, 7, .65), .35, .68), (.021, .0155, .0115), (.043, .032, .024)); c = m.mix(1.0, c, m.mix(m.math('MINIMUM', g, 1.0), (.35, .35, .35), (1.45, 1.42, 1.38)), 'MULTIPLY')
    e = m.ramp(m.noise(p, 1.7, 6, .7), .55, .66); c = m.mix(m.mul(e, .7), c, (.050, .031, .017)); m.bump(m.add(m.tex('aerial_rocks_02', 'Displacement', p, 1.5 * k), m.mul(m.tex('aerial_rocks_02', 'Displacement', p, .52 * k), .5), m.mul(m.noise(p, 14, 7, .7), .4)), 1.0, .07); return m.done(c, .88)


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


def sleeper(m, kind, r, s=1.12):
    """A man asleep on the ground, head towards +Y, z = 0 below him: on his back, on his side, face down."""
    j = lambda q=.05: r.uniform(-q, q); w = [-1, 1]; b = r.random() < .5
    if kind == 0:
        up = [r.random() < .35 for _ in w]; hands = [(q * r.uniform(.55, .85), .75 + j(.2), .07) if u else (q * r.uniform(.30, .62), -.05 + j(.25), .08) for q, u in zip(w, up)]; bend = r.integers(0, 3)
        knees = [(q * (.17 + .14 * (bend == i)), -.42 + .04 * (bend == i), .13 + .28 * (bend == i)) for i, q in enumerate(w)]; feet = [(q * .18 + j(), -.84 + .26 * (bend == i), .07) for i, q in enumerate(w)]
        return P.man(m, np.array([0, 0, .15]) * s, np.array([j(), .42, .16]) * s, np.array([j(.07), .78, .17]) * s, np.array(hands) * s, np.array(knees) * s, np.array(feet) * s, elbow=(0, 0, -.02), bare=b, s=s)
    q = 1 if r.random() < .5 else -1                          # curled up on one side
    return P.man(m, np.array([0, 0, .18]) * s, np.array([q * .10, .40, .20]) * s, np.array([q * .20, .73, .17]) * s, np.array([(q * .50, .52 + j(), .08), (q * .46, .40 + j(), .20)]) * s, np.array([(q * .42, -.10 + j(), .10), (q * .36, -.18 + j(), .26)]) * s, np.array([(q * .12, -.50, .07), (q * .02, -.56, .18)]) * s, elbow=(0, 0, 0), bare=b, s=s)


def dragging(t):
    """The one who is awake walks backwards towards +Y and pulls a sleeper by the wrists: same mesh at any time."""
    m = P.Build(np.random.default_rng(6)); u = t * 1.15 / 1.0 * math.pi; st, s = math.sin(u), 1.12; b = .03 * math.sin(2 * u)
    foot = lambda x, k: ((x, .16 + .30 * k, .05 + .10 * max(0, math.cos(u) * (1 if x > 0 else -1))),); knee = lambda x, k: ((x, -.06 + .16 * k, .50),)
    P.man(m, np.array([0, .02, .86]) * s, np.array([0, .26 + b, 1.18]) * s, np.array([0, .30 + b, 1.52]) * s, np.array([(-.13, -.46, .66), (.13, -.46, .66)]) * s, np.array(knee(-.13, -st) + knee(.13, st)) * s, np.array(foot(-.14, -st) + foot(.14, st)) * s, tone=.02, s=s)
    P.man(m, np.array([0, -1.66, .16]) * s, np.array([.02, -1.24, .27]) * s, np.array([.05 + b, -.92, .24]) * s, np.array([(-.13, -.50, .62), (.13, -.50, .62)]) * s, np.array([(-.14, -2.08, .14), (.16, -2.10, .18)]) * s, np.array([(-.18, -2.50, .07), (.22, -2.48, .07)]) * s, elbow=(0, 0, .02), bare=True, s=s); return m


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
    for i in range(9): m = P.Build(np.random.default_rng(100 + i)); sleeper(m, int(i % 3 == 2), np.random.default_rng(200 + i)); lying.append(P._mesh(K, 'sleeper', m))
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
        a = math.radians(30 * i + 5 * math.sin(i * 3.1)); p = np.array([11.9 * math.cos(a), 11.9 * math.sin(a)]); z = top(*p); b = P.Build(np.random.default_rng(i)); e = k.at(0) * (14.6 / np.hypot(*k.at(0))); b.rope((*e, 2.5 * k.s), (*p, z + .25), .045, .25, 9); K.obj('line', P._mesh(K, 'line', b), c)
        K.obj('stone', K.mesh('stone', geo.rock(K.rng(i)), [stone]), c, (*p, z + .1), (0, 0, i), (.42, .34, .30))
        for j in range(int(r.integers(1, 4))): q = a + r.uniform(-.13, .13) + .10; d = r.uniform(11.2, 12.6); s = r.random() < .5; K.obj('jar', jars[j], c, (d * math.cos(q), d * math.sin(q), top(d * math.cos(q), d * math.sin(q)) + (.16 if s else 0)), (1.45 if s else 0, 0, r.uniform(0, 6.3)), r.uniform(.8, 1.1))
        for l, x_, tn in ((9.9, .1, .3), (11.6, -.2, 2.9), (6.4, .0, .05))[:2 + (i % 3 == 0)]:             # asleep on the fore deck
            K.obj('sleeper', lying[r.integers(0, 9)], c, (x_, l - .2, (P.sheer(l) - .02) if l > 9 else 1.12), (0, 0, tn + r.uniform(-.25, .25)), .98, parent=decks[i].o)
    fish = K.mesh('fish', ([(0, .5, 0), (.09, .1, 0), (.05, -.3, 0), (.10, -.5, 0), (-.10, -.5, 0), (-.05, -.3, 0), (-.09, .1, 0)], [(0, 6, 5, 4, 3, 2, 1)]), [K.plain('fish', (.03, .045, .04), .5)]); swarm = []
    for sx, sy, a, n in ((33, 52, .6, 70), (-61, 17, 2.4, 80), (38, -47, 4.0, 60), (-20, -13, 1.2, 45)):
        for i in range(n): g = r.normal(0, 1, 2) * (4.2, 2.0); swarm.append((K.obj('fish', fish, c, s=r.uniform(.35, .75)), sx + g[0], sy + g[1], a + r.normal(0, .18), r.uniform(0, 6.3)))
    pair = K.obj('awake', None, c); q0 = dragging(0); mesh = P._mesh(K, 'awake', q0); K.obj('awake', mesh, c, parent=pair); pair.rotation_euler = (0, 0, math.atan2(-dd[0], dd[1]))

    def pose_(t):
        u = t - 8 / F; p = d0 + dd * dv * u; pair.location = (*p, top(*p) + .02); K.move(mesh, dragging(u).verts())
        for o, x, y, a, h in swarm: b = a + .25 * math.sin(.7 * t + .2 * x); o.location = (x - math.sin(a) * 1.3 * t, y + math.cos(a) * 1.3 * t, -1.2 - .5 * math.sin(h)); o.rotation_euler = (0, 0, b + .18 * math.sin(t * 9 + h))
    return pose_


def shadow(K, W):
    """Shot 2C."""
    c = K.coll('shoal', 2); K.sky('wasteland_clouds_puresky', .62, (.84, .94, 1.12), 40, shot=2); lamp = K.sun(c, (1, .96, .90), 4.5, -90, 33, .010)
    W.shoal(c, SEA_C, W.sand(3.6, 2.6, 78, land=CLIFF), shallow=(.27, .52, .46), deep=(.016, .150, .165), mottle=.80, caustics=.42, weed=.55)
    K.terrain(c, CLIFF, K.ground_mat(green=.4)); clear = lambda x, y: (np.abs(x) > 21) * smooth(-.15, .35, noise(x, y, 40, 5, 2)); T = K.trees(8, 0)
    K.scatter(c, CLIFF, T, 90, seed=3, scale=(.7, 1.25), shore=(3.5, 26), height=(15, 60), slope=2.5, density=clear, sink=.3); K.scatter(c, CLIFF, T, 160, seed=4, scale=(.2, .5), shore=(3, 20), height=(15, 60), slope=2.5, density=lambda x, y: .6 * (np.abs(x) > 15), sink=.3)
    P.ship(K, c, FLAG, SEA_C, 'sail', flag=True, tilt=lambda t: 25 + 9 * _bump(t) * math.sin(6 * (t - HIT[0])), oars=lambda t: (1 - .9 * _bump(t) , 0, .35 * _bump(t)), trim=lambda t: .20 * _kick(t), heel=lambda t: .10 * _kick(t - .12))
    for k in AWAY: P.ship(K, c, k, SEA_C, 'sail', tilt=22)
    g = B.giant(K, c, pose, 55, lambda t: (-5, -3 - 17 * float(smooth(229, 238, t * F)), 24.6), broad=1.3, bulk=1.42, locks=190, dress=.17, seed=3); mt = rock_mat(K); me = boulder(K, 'crag', 5, mt); one, two = K.obj('rock 1', me, c, s=(10.2, 7.2, 6.6)), K.obj('rock 2', boulder(K, 'crag 2', 11, mt), c, s=7.75)
    r = K.rng(9); clods = []; soil = K.plain('soil', (.035, .022, .012), 1); lumps = [boulder(K, 'clod', 40 + i, soil, 2) for i in range(4)]
    for i in range(90): d = r.normal(0, 1, 3); d /= np.linalg.norm(d); clods.append((K.obj('clod', lumps[i % 4], c, s=.10 + .55 * r.random() ** 4), d, r.uniform(0, .30), r.uniform(1.5, 7), r.uniform(-6, 6, 3)))
    hold = lambda t: np.array(g.hold(t)) + (0, 0, 3.2); far = 1e4

    def place1(t):
        f = t * F; one.hide_render = False; one.location = hold(t) if f < LET1 else rock1(t, hold(LET1 / F)); u = max(min(t, HIT[0]) - LET1 / F, 0); one.rotation_euler = (-2.4 * u, .5 * u, .4)

    def place2(t):
        f = t * F; two.hide_render = f < TAKE; two.location = hold(t) if f < LET2 else rock2(t, hold(LET2 / F)); two.rotation_euler = (.35 * max(f - LET2, 0) / F, 0, math.radians(60) * (t - LET2 / F))
        for o, d, lag, v, w in clods:
            u = t - LET2 / F - lag; o.hide_render = u < 0 or f > 238
            if u >= 0: q = rock2(LET2 / F + lag * .8, hold(LET2 / F)) + d * 7.2; vel = (rock2(LET2 / F + lag + .06, hold(LET2 / F)) - rock2(LET2 / F + lag, hold(LET2 / F))) / .06; o.location = q + vel * .72 * u + d * v * u - np.array([0, 0, 11 * u * u]); o.rotation_euler = w * u
    m = K.Mat('shadow of the splash'); al = m.n('Value'); tr, mx = m.n('BsdfTransparent'), m.n('MixShader'); m.setv(mx.inputs[0], m.mul(m.ramp(m.noise(m.objco(), 2.6, 6, .7), .40, .60), al.outputs[0])); m.link(tr.outputs[0], mx.inputs[1]); m.link(m.b.outputs[0], mx.inputs[2]); m.link(mx.outputs[0], m.out.inputs[0]); sp = boulder(K, 'plume', 3, m.m, 4)
    card = K.obj('plume', sp, c); card.visible_camera = card.visible_glossy = card.visible_diffuse = False

    def cast(t): a = t - HIT[0]; card.hide_render = not 0 < a < 1.7; w, h = plume(max(a, 0)); card.location = (*HIT[1], h * .45); card.scale = (w * 1.1, w * 1.1, h * .55); al.outputs[0].default_value = .8 * math.exp(-.9 * max(a, 0))
    b1, b2 = W.blur([one], place1), W.blur([two, *[q[0] for q in clods]], place2)
    
    def sun(t): e = math.radians(33 + 43 * float(smooth(221, 238.5, t * F))); lamp.rotation_euler = K.aimed((0, math.cos(e), -math.sin(e)))        # the shadows run back to the cliff while the crag hides them: clean water round it at the join
    return lambda t: (b1(t), b2(t), cast(t), sun(t))


def plume(a): return 7.0 + 8.5 * (1 - math.exp(-1.6 * a)), 27 * math.sin(min((a + .05) / 1.75, 1) * math.pi) ** .62 + 1.0          # width and height of the splash, a seconds old
def _kick(t): u = t - HIT[0] - .10; return 0.0 if u < 0 else math.exp(-1.7 * u) * math.sin(5.6 * u)
def _bump(t): return key(t * F, (196, 0), (199, 1), (214, 1), (232, .2))


def build(K):
    import props_water as W
    a = flower(K, W); c = K.coll('face', 1); K.sky(strength=.05, shot=1); B.cyclops(K, c); b = shadow(K, W)
    return lambda shot, t: a(t) if shot == 0 else b(t) if shot == 2 else None


# ------------------------------------------------------------------ air
def volumes(shot, t):
    f = t * F
    if shot == 1: return B.air(t)
    if shot == 0:                                             # the last of the mist, lying on the water outside the flower
        k = 1 - .55 * float(smooth(10, 60, f)); Q = [dict(shape='slab', at=(x, y, 5), size=(sx, sy, 3.2), density=.055 * k, scale=26, cover=(.02, .60), drift=(1.6, .8, 0), color=(1, .97, .90), yaw=w, seed=i, shade=.2) for i, (x, y, sx, sy, w) in enumerate(((-88, 34, 62, 30, 20), (84, 46, 58, 26, -25), (-66, -58, 60, 24, -15), (92, -44, 56, 30, 30)))]
        return dict(puffs=Q, sun=dict(az=-132, el=40, color=(.62, .57, .48)), sky=(.17, .20, .23))
    a, Q = t - HIT[0], []; x, y = HIT[1]
    if 0 <= a < 3:
        w, h = plume(a)
        Q.append(dict(shape='crown', at=(x, y, 0), size=(w, w, h), density=1.5 * math.exp(-a * 1.1), scale=3.0, cover=(-.10, .34), drift=(0, 0, 11), color=(1, 1, 1), soft=.19, shade=.6))
        Q.append(dict(shape='ball', at=(x + 1.5 * a, y + 1 + 3 * a, 4 + 7 * a), size=(9 + 10 * a, 9 + 10 * a, 5 + 5 * a), density=.22 * math.exp(-1.6 * a) * float(smooth(0, .12, a)), scale=6, cover=(-.05, .50), drift=(1, 2, 3), color=(1, 1, 1), shade=.5))
    return dict(puffs=Q, sun=dict(az=-90, el=33, color=(.68, .66, .62)), sky=(.16, .20, .24))


def sparks():
    x, y = HIT[1]; return B.embers(1) + [dict(kind='spray', at=(x, y, 0), n=2600, spread=7.5, t0=HIT[0], speed=26, size=[.10, .42], gain=.42, cold=[.5, .52, .54], hot=[.62, .64, .65], shot=2),
                                         dict(kind='mote', at=(0, 0, 2), n=260, spread=10, size=[.02, .05], cold=[.5, .34, .10], hot=[.7, .55, .2], gain=.5, shot=0)]


# ------------------------------------------------------------------ grade, fades, bridge
GRADES = {0: dict(exposure=1.25, shadows=(0, .002, .004), saturation=1.08, vignette=.26), 1: dict(exposure=B.exposure), 2: dict(exposure=1.15, shadows=(0, .002, .005), saturation=1.04, vignette=.26)}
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
