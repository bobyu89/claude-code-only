"""Segment 3, 20 to 30 s: the bag of winds and the harbour of the giants (BIBLE section 7).

    f0-107    shot 0, 3A: the ox-hide bag on the flagship's deck, the burst, home's three fires, the storm with a clear eye
    f98-239   shot 1, 3B: eleven ships in a bowl of cliffs, eleven shadows stand up, eleven hits; the flagship rows on alone
"""
import math
import numpy as np
import cam, land, water
import props_beings as B
import props_ships as P
from cam import Shot, Track, smooth
from land import noise

F = 24.0
keys = lambda *q: [(k[0] / F, *k[1:]) for k in q]
SHOTS = [Shot(0, 108 / F, keys((0, 0, -6, 5.4, 0, 3), (10, 0, -3.5, 5.4, 0, 2), (20, 0, -1, 5.6, 0, 2), (28, 0, .8, 8.8, 1, 3), (37, 0, -1, 21, 8, 5), (47, 0, -14, 56, 19, 10), (58, 0, -30, 112, 27, 18), (70, 0, -26, 168, 21, 30), (84, 0, 0, 236, 6, 48), (95, 0, 10, 274, 0, 64), (107, 0, 10, 296, 0, 78)), ease=3),
         Shot(98 / F, 240 / F, keys((98, 0, 2, 285, 0, -16), (122, 0, 20, 278, 0, -7), (146, 0, 27, 275, 0, -3), (192, 2, 34, 246, 0, 0), (214, 10, 86, 187, 0, 0), (228, 16, 126, 139, 0, 0), (239, 18, 144, 118, 0, 0)), ease=4)]
SKIES, TEXTURES = ['kloppenheim_07_puresky', 'wasteland_clouds_puresky'], P.TEXTURES + ['clay_plaster']
key = B.key                                                   # smooth steps through (frame, value) pairs
S_ = lambda a, b, x: float(smooth(a, b, x))
rot = lambda a: np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])

# ------------------------------------------------------------------ 3A: the flagship runs along +Y, the bag 6 m aft of midships; at f20 all winds at once
SNAP = 20 / F; EYE = np.array([0.0, 10.0]); BAG = np.array([0, -6.0]); BLAST = np.array([0.0, -1.0]); GUST = 41.0      # centre of the storm, bag from midships, where it bursts, speed of the ring wave


class Blown(Track):
    """On course +Y at 6 m/s until the ring wave passes; then carried clockwise round the eye of the storm to `end` (x, y, heading) at f100."""

    def __init__(s, start, end, **kw):
        super().__init__(run=(0, 0, 0, 6), **kw); s.p, s.e, s.hit = np.array(start, float), np.array(end[:2], float), SNAP + float(np.hypot(*(np.array(start) - BLAST))) / GUST; s.yaw = lambda t: end[2] * s.u(t) + 9 * math.sin(2.1 * (t - s.hit) + s.seed) * float(smooth(0, 1.2, t - s.hit))
        q = s.p + (0, 6 * (s.hit - SNAP)) - EYE; e = s.e - EYE; s.a0, s.r0, s.r1 = math.atan2(q[1], q[0]), np.hypot(*q), np.hypot(*e); s.da = -((s.a0 - math.atan2(e[1], e[0])) % (2 * math.pi))

    def u(s, t): v = np.clip((np.asarray(t, float) - s.hit) / (100 / F - s.hit), 0, 1.15); return np.where(v < 1, 1 - (1 - np.minimum(v, 1)) ** 2 * (1 + .5 * np.minimum(v, 1)), 1 + .02 * (v - 1))

    def at(s, t):
        t = np.asarray(t, float); v = s.u(t); r = s.r0 + (s.r1 - s.r0) * v; a = s.a0 + s.da * v; far = np.stack([EYE[0] + r * np.cos(a), EYE[1] + r * np.sin(a)], -1); return np.where((t < s.hit)[..., None], s.p + np.stack([0 * t, 6 * (t - SNAP)], -1), far)


FLAG_A = Track([(0, 0, 0), (37 / F, 0, 9.25), (52 / F, .8, 12.2), (76 / F, 4.5, 13.5), (108 / F, 8, 11)], s_=1.16, seed=1, phase=.903, yaw=lambda t: -62 * S_(30 / F, 100 / F, t) + 5 * math.sin(2.3 * t) * S_(1.3, 2, t))
def scatter():
    """Eleven ships at f20 (x, y), carried about 55 degrees round the eye: three near its middle, eight along its rim, headings thrown about."""
    A = np.array([(-22, 14), (21, 6), (-4, -29), (-14, 50), (20, 46), (-42, 28), (42, 30), (-41, -10), (36, -20), (-24, -32), (24, -40)], float); q = A + (0, 6) - EYE; w = np.arctan2(q[:, 1], q[:, 0]); r = np.random.default_rng(12); E = np.zeros((11, 3))
    for I, R, m in ((np.arange(3), 25, 60), (np.arange(3, 11), 48, 52)):
        o = I[np.argsort(w[I])]; n = len(I); e = np.arange(n) * 2 * math.pi / n; e += np.angle(np.exp(1j * (w[o] - e)).sum()) - math.radians(m) + r.normal(0, .07, n); d = R + r.uniform(-4, 5, n) * (1 if n > 3 else .6); E[o] = np.stack([EYE[0] + d * np.cos(e), EYE[1] + d * np.sin(e), np.degrees(0 * e)], 1)
    E[:, 2] = (-64, -118, -28, -150, -38, -95, -50, 34, -201, -12, -78); return [Blown(tuple(a), tuple(e), seed=(41, 44, 43, 48, 42, 46, 49, 47, 50, 52, 45)[i], s_=(1, 1.03, .97, 1)[i % 4]) for i, (a, e) in enumerate(zip(A, E))]


FLEET = scatter()

HOME = land.Land((-230, -60, 230, 300), lambda X, Y: Y - 92 - 12 * smooth(8, 60, X) - 4 * noise(X, Y, 80, 5, 4) - 3 * noise(X, Y, 24, 6, 3), res=1.0, seed=8, beach=.75, cliff=9, hills=[(-60, 175, 30, 70), (60, 160, 24, 60), (-140, 150, 20, 60)]).scatter_rocks(50, (.8, 3.0))
HEARTHS = [(-46, 98), (-24, 95), (2, 100)]


def front(t): return GUST * max(t - SNAP, 0)                  # radius of the ring wave


def squall(X, Y, t):
    """The burst runs out over the sea as one white wave, with torn streaks behind it; later long lines of foam round the eye."""
    if t < SNAP: return 0, 0
    x, y = X - BLAST[0], Y - BLAST[1]; r = np.hypot(x, y) + 1e-3; R = front(t); q = r - R - 1.6 * noise(X, Y, 17, 3, 3); k = math.exp(-max(t - SNAP - .9, 0) * .55); a = np.arctan2(y, x)
    rays = noise(a * 60, r * .10, 7, 21, 4); w = np.exp(-(q / 2.6) ** 2); f = 1.15 * w * k + np.where(q < 0, np.exp(q / 26), 0) * np.clip(.55 * rays + .16, 0, 1) * k * smooth(4, 14, r)
    u, v = X - EYE[0], Y - EYE[1]; d = np.hypot(u, v) + 1; b = np.arctan2(v, u) + 1.1 * np.log(d) + .5 * t; g = S_(2.2, 3.6, t); f = f + g * np.clip(noise(b * 34, d * .55, 9, 23, 5) - .25, 0, 1) * .55 * smooth(12, 40, d)
    for i, T in enumerate([FLAG_A, *FLEET]):                  # white water where the gale presses a hull sideways through the sea
        h = getattr(T, 'hit', SNAP + .4)
        if t < h: continue
        x, y, yaw, _ = T.state(t); j = np.nonzero((np.abs(X - x) < 24) & (np.abs(Y - y) < 24)); 
        if not len(j[0]): continue
        P, Q = X[j] - x, Y[j] - y; l, m = (Q * math.cos(yaw) - P * math.sin(yaw)) / T.s, (P * math.cos(yaw) + Q * math.sin(yaw)) / T.s; e = np.abs(m) - 2.05 * (1 - np.clip(np.abs(l) / 14.2, 0, 1) ** 2.6) ** .8; n = noise(P + 40 * i, Q + 3 * t, 5, 27, 4); z = (P * (x - EYE[0]) + Q * (y - EYE[1])) / (np.hypot(P, Q) * math.hypot(x - EYE[0], y - EYE[1]) + 1)
        f[j] = np.maximum(f[j], S_(h, h + .4, t) * (np.exp(-(np.maximum(e, 0) / (1.1 + .5 * n)) ** 2) * (.45 + .35 * n) + np.exp(-(np.maximum(e, 0) / 5.5) ** 2) * np.clip(n * 1.1 - .05 - .45 * z, 0, 1) * .8) * (np.abs(l) < 15 + 3 * n))
    return 1.1 * w * k * np.cos(q / 2.6 * .8), f


class Gale(water.Sea):
    """The wave that throws a ship out of her course also wipes out her wake; after that she only drifts."""
    def course(s, k, t): return None if t > getattr(k, 'hit', SNAP + .45) + .12 else super().course(k, t)


SEA_A = Gale(rms=.62, V=12, caps=1.0, tracks=[FLAG_A, *FLEET], lands=[HOME], extra=squall, trail=11, surf=.55, calm=lambda X, Y, t: .40 + .75 * smooth(4, -14, np.hypot(X - BLAST[0], Y - BLAST[1]) - front(t)) * S_(SNAP, SNAP + .3, t))


# ------------------------------------------------------------------ 3B: harbour, ships (index: A1-A6 0-5, B1-B5 6-10), who throws what when
SUN_B = -90, 38; TAN = math.tan(math.radians(38)); H = P.harbour(45, north=.3)
BERTH = [((i - 2.5) * 8.9 + .5 * math.sin(i * 5.1), 5.6 + 1.3 * math.sin(i * 2.3 + 1), 3.0 * math.sin(i * 3.7)) for i in range(6)] + [((i - 2) * 8.1 + .5 * math.sin(i * 4.3), 41.2 + 1.2 * math.sin(i * 2.9), 3.0 * math.sin(i * 2.9 + 2)) for i in range(5)]
HITS = [(140, 4, 8), (149, 9, 1), (157, 0, 3), (164, 6, 2), (170, 2, 5), (175, 5, 9), (180, 10, 10), (184, 1, 4), (188, 8, 7), (192, 3, 6), (202, 7, 0)]                                       # frame, ship, giant (0-10 from west to east)
MISS = [(146, (31, 25), 10), (177, (-31, 30), 1)]             # and two that only hit water
LOST = {n: f / F for f, n, _ in HITS}; FLY = 17               # frames in the air
RIMX = np.linspace(-43.5, 43.5, 11) + .7 * np.sin(np.arange(11) * 2.7); P.cliffs(H)
RIMY = np.array([-math.sqrt((float(H.R(x, -math.sqrt(68 ** 2 - x * x))) + H.back[1][np.argmin(np.hypot(H.back[0][:, 0] - x, H.back[0][:, 1] + math.sqrt(66 ** 2 - x * x)))] + 2.0) ** 2 - x * x) for x in RIMX])      # a stride behind the edge
RISE = [128, 119, 126, 121, 129, 118, 127, 124, 111, 125, 130]                                                 # one, three, eleven
VISIT = {g: sorted([(f - FLY, np.array([*BERTH[n][:2], 1.0])) for f, n, q in HITS if q == g] + [(f - FLY, np.array([*p, 0.0])) for f, p, q in MISS if q == g], key=lambda q: q[0]) for g in range(11)}


def berthed(i):
    x, y, a = BERTH[i]; return Track(run=(x, y, a, 0), seed=(11, 14, 12, 19, 16, 23, 25, 21, 28, 22, 31)[i], yaw=lambda t: a + jolt(i, t)[2])


def jolt(i, t):
    """Heel and trim (radians), swing (degrees) that the hits around ship i give her."""
    h = p = y = 0; f = t * F
    for a, (x, z) in [(f_, BERTH[n][:2]) for f_, n, _ in HITS if n != i] + [(f_, q) for f_, q, _ in MISS]:
        dx, dy = BERTH[i][0] - x, BERTH[i][1] - z; d = math.hypot(dx, dy); u = t - a / F - d / 34
        if u > 0 and d < 48: k = 1 / (1 + (d / 11) ** 1.5) * math.exp(-1.3 * u); h += .42 * k * math.sin(5.2 * u) * math.copysign(1, dx); p += .16 * k * math.sin(4.1 * u) * math.copysign(1, dy); y += 9 * k * math.sin(1.9 * u) * math.copysign(1, dx * dy + .1)
    return h, p, y


SHIPS = [berthed(i) for i in range(11)]
for i, k in enumerate(SHIPS): k.gone = LOST[i] + 9
FLAG_B = Track([(158 / F, 19.5, 104), (172 / F, 19.2, 105.6), (188 / F, 18.5, 112), (206 / F, 18.1, 124.0), (239 / F, 18, 144.6), (244 / F, 18, 147.7)], s_=1.16, seed=1, phase=.903, yaw=lambda t: 30 * (1 - S_(163 / F, 196 / F, t)) + 1.2 * math.sin(1.3 * t) * S_(236 / F, 190 / F, t))


class Torn(water.Splash):
    """Splash whose foam is a torn, widening ring round a boiling patch, never a disc; it thins out while it drifts."""
    def add(s, X, Y, t):
        a = t - s.t; n, m = noise(X, Y, 7, int(s.t * 24) % 50, 4), noise(X, Y, 2.2, 72, 3); z, _ = super().add(X, Y, t); r = np.hypot(X - s.x, Y - s.y) * (1 + .16 * n); q = s.size; R = q * (.9 + 2.3 * (1 - math.exp(-1.15 * a)))
        ring = np.exp(-((r - R) / (.24 * q + .5 * a)) ** 2) * (1.25 + .9 * n) * math.exp(-a / 1.5); boil = (1 - smooth(.35, 1.0, r / R)) * np.clip(1.0 + 1.5 * n + .8 * m - .38 * a, 0, 1.6) * math.exp(-a / 3.2); web = (1 - smooth(.7, 1.6, r / R)) * np.clip(m + .5 * n - .1, 0, 1) * .7 * math.exp(-a / 3)
        return z * .8, np.maximum(ring + boil, web) * float(smooth(0, .07, a))


SPLASHES = [Torn(*BERTH[n][:2], f / F, 4.6) for f, n, _ in HITS] + [Torn(*p, f / F, 4.4) for f, p, _ in MISS]


def bowl(X, Y, t):
    """Rings of small waves that cross the basin after every hit, and light scum where the water touches the rock."""
    z = 0
    for q in SPLASHES:
        a = t - q.t
        if 0 < a < 5: d = np.hypot(X - q.x, Y - q.y); z = z + .16 * math.exp(-.55 * a) * np.cos((d - 11 * a) * 1.15) * np.exp(-((d - 9.5 * a) / (4 + 2.2 * a)) ** 2)
    r = np.hypot(X, Y); return z * (r < 61), .30 * np.exp(-((r - 60.6 + .8 * noise(X, Y, 9, 5, 3)) / .55) ** 2) * (Y < 60) * (.5 + noise(X, Y, 4, 8, 3))


SEA_B = water.Sea(rms=.40, caps=.5, lands=[H], tracks=[*SHIPS, FLAG_B], splashes=SPLASHES, extra=bowl, trail=9, calm=lambda X, Y, t: .045 + .955 * smooth(66, 98, Y))


def basin(X, Y):
    """Bed of the harbour: pale sand with bars, darker towards the walls, falling away outside."""
    u, v = .82 * X + .57 * Y, -.57 * X + .82 * Y; r = np.hypot(X, Y); d = Y - 84 + 9 * noise(X, Y, 46, 34, 4)
    z = -2.4 + 1.2 * noise(u, v * 1.5, 40, 31, 4) + .55 * noise(u, v * 1.8, 11, 33, 4) - 1.5 * smooth(30, 4, np.hypot(X, Y + 24)); k = smooth(-22, 24, d); return np.minimum(z, -.5) - 21 * k * k


# ------------------------------------------------------------------ the giants
LEG = dict(thigh=(.44, .16, -1), shin=(.10, -.14, -1), lthigh=(.46, -.10, -1), lshin=(.16, -.20, -1))
B.POSES.update({'3 squat': dict(spine=(0, .95, .22), head=(0, 1, -.35), arm=(.55, .55, -.70), fore=(-.45, .60, -.60), thigh=(.62, .80, .05), shin=(.05, -.75, -.62), lthigh=(.60, .78, 0), lshin=(.05, -.75, -.62)),
                '3 grip': dict(spine=(.05, .55, .80), head=(0, .6, .75), arm=(.30, .62, -.70), fore=(-.28, .75, -.45), thigh=(.55, .55, -.62), shin=(.12, -.52, -.85), lthigh=(.55, .40, -.72), lshin=(.14, -.50, -.86)),
                '3 aloft': dict(spine=(0, -.05, 1), head=(0, .30, 1), arm=(.40, .05, 1), fore=(-.10, .06, 1), **LEG),
                '3 aloft b': dict(spine=(.09, -.05, 1), head=(-.05, .30, 1), arm=(.52, .05, 1), fore=(-.30, .06, 1), larm=(.34, .05, 1), lfore=(-.02, .06, 1), thigh=(.58, .2, -1), shin=(.1, -.2, -1), lthigh=(.34, -.1, -1), lshin=(.2, -.2, -1)),
                '3 hurl': dict(spine=(-.10, .55, .85), head=(-.1, .8, .6), arm=(.42, .85, .35), fore=(.20, 1, .10), larm=(.85, .10, .25), lfore=(.7, .3, .75), thigh=(.55, .45, -.9), shin=(.1, -.1, -1), lthigh=(.62, -.45, -.8), lshin=(.35, -.6, -.75)),
                '3 watch': dict(spine=(0, -.04, 1), head=(0, .3, 1), arm=(.62, -.05, -.80), fore=(-.62, .25, -.55), **LEG),
                '3 jeer': dict(spine=(-.05, -.08, 1), head=(0, .1, 1), arm=(.72, 0, .75), fore=(.30, 0, 1), larm=(.70, 0, -.72), lfore=(-.6, .2, -.5), **LEG)})
TALL = 22.0 + 1.4 * np.sin(np.arange(11) * 2.3)


def acts(g):
    """Pose keys of giant g: (frame, pose), blended smoothly in between."""
    up = '3 aloft b' if g % 3 == 1 else '3 aloft'; r = RISE[g]; K = [(0, '3 squat'), (r, '3 squat'), (r + 3, '3 grip'), (r + 7, up)]
    for n, (rel, _) in enumerate(VISIT[g]):
        if n: K += [(rel - 17, '3 grip'), (rel - 13, '3 grip'), (rel - 7, up)]
        K += [(rel - 1.5, up), (rel + 2.5, '3 hurl'), (rel + 6, '3 hurl')]
        if n + 1 == len(VISIT[g]): K += [(rel + 14, '3 watch' if g % 2 else '3 jeer'), (rel + 30, '3 jeer' if g % 2 else '3 watch'), (rel + 48, '3 watch')]
    return K


ACTS = [acts(g) for g in range(11)]


def mood(g, t):
    f = t * F; K = ACTS[g]; i = max(k for k in range(len(K)) if K[k][0] <= f or k == 0); a, b = K[i], K[min(i + 1, len(K) - 1)]
    if a[1] == b[1]: return a[1]
    u = S_(a[0], b[0], f); return {a[1]: 1 - u + 1e-3, b[1]: u + 1e-3}


def feet(g, t):
    """He squats a little way back, where his shadow does not reach the water, and steps up to the edge as he rises."""
    u = 1 - S_(RISE[g] + 1, RISE[g] + 8, t * F); y = RIMY[g] - (13 + 5 * math.sin(g * 2.9 + 1)) * u; x = RIMX[g] * (1 + .14 * u) + 2.6 * math.sin(g * 5.3) * u; return np.array([x, y, H.ground(np.array([x]), np.array([y]))[0] + .1])
ROCK = [2.9 + .25 * math.sin(g * 1.9) for g in range(11)]


def held(g, t):
    """Middle of the rock that giant g has in his hands: between them on the ground, on top of them overhead."""
    J = B.skeleton(mood(g, t)); q = (J['handR'] + J['handL']) / 2; at = feet(g, t); p = at + q * TALL[g]; return p + (0, 0, ROCK[g] * (.15 + .75 * S_(.55, 1.1, q[2]))) if q[2] > .2 else np.array([*p[:2], max(p[2], at[2] + ROCK[g] * .75)])


def flight(g, n, t):
    """Rock n of giant g: on the ground, in his hands, in the air, under water. Position, seconds since it left him."""
    rel, to = VISIT[g][n]; f = t * F
    if n and f < rel - 13: p = feet(g, (rel - 13) / F); return p + (2.5, 5.5, ROCK[g] * .7), 0.0
    if n and f < rel - 10: p = feet(g, t) + (2.5, 5.5, ROCK[g] * .7); return p + (held(g, t) - p) * S_(rel - 13, rel - 10, f), 0.0
    if f <= rel: return held(g, t), 0.0
    a, u = held(g, rel / F), (f - rel) / FLY; return np.array([a[0] + (to[0] - a[0]) * u, a[1] + (to[1] - a[1]) * u, a[2] * (1 - u) + to[2] * u + 19 * u * (1 - u)]), (f - rel) / F


# ------------------------------------------------------------------ building blocks
def boulder(K, seed, mt, level=4):
    """Broken limestone block of radius about 1: a ball cut by a few planes, its edges knocked off."""
    import bmesh, bpy
    b = bmesh.new(); bmesh.ops.create_icosphere(b, subdivisions=level, radius=1); me = bpy.data.meshes.new('boulder'); b.to_mesh(me); b.free(); v = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', v); v = v.reshape(-1, 3); r = np.random.default_rng(seed)
    d = r.normal(0, 1, (15, 3)); d /= np.linalg.norm(d, axis=1)[:, None]; w = v + .10 * np.stack([noise(v[:, 0] + 3 * i, v[:, 1] + v[:, 2] * 1.7, .8, seed + i, 3) for i in range(3)], 1); q = r.uniform(.66, .98, 15) / np.maximum(w @ d.T, 1e-3)
    R = np.minimum(-np.log(np.exp(-np.minimum(q, 3) * 38).sum(1)) / 38, 1.08) + .035 * noise(v[:, 0] + v[:, 2], v[:, 1] - v[:, 2] * .6, .5, seed + 9, 4); K.move(me, v * R[:, None] * (1.05, .95, .92)); me.polygons.foreach_set('use_smooth', np.ones(len(me.polygons), bool)); me.materials.append(mt); return me


class gulls:
    """White birds wheeling over the basin; their shadows tell how deep it is."""

    def __init__(s, K, c, n=15, seed=8):
        r = K.rng(seed); m = K.plain('gull', (.80, .80, .78), .7); V = [(0, .30, 0), (0, -.34, 0), (.09, .05, .03), (-.09, .05, .03), (.62, .16, .16), (.60, -.10, .15), (-.62, .16, .16), (-.60, -.10, .15), (1.25, -.12, .05), (-1.25, -.12, .05), (.16, -.55, 0), (-.16, -.55, 0)]
        Q = [(0, 3, 1, 2), (2, 1, 5, 4), (3, 6, 7, 1), (4, 5, 8), (6, 9, 7), (1, 11, 10)]; s.o = [(K.obj('gull', K.mesh('gull', (np.array(V) * (1, 1, 1 + .5 * r.uniform(-1, 1)), Q), [m]), c, s=r.uniform(1.0, 1.35)), r.uniform(-34, 34), r.uniform(-14, 52), r.uniform(9, 30), r.uniform(0, 6.3), r.choice([-1, 1]), r.uniform(56, 105)) for _ in range(n)]

    def __call__(s, t):
        for i, (o, x, y, R, a, d, z) in enumerate(s.o): q = a + d * 11.5 / R * t; o.location = (x + R * math.cos(q), y + .8 * R * math.sin(q) + 2 * t, z + 3 * math.sin(q * 2 + i)); o.rotation_euler = (0, d * .38, q + (0 if d > 0 else math.pi)); o.scale[2] = o.scale[0] * (1 + 1.6 * math.sin(t * (13 if i % 3 else 2) + i))


WAYS = [[(-190, -66), (-150, -58), (-118, -34), (-98, -30), (-88, -44), (-76, -66), (-48, -92), (-10, -101), (34, -96), (70, -74), (92, -40), (100, -8), (118, 20), (150, 34), (190, 30)], [(-118, -34), (-112, -6), (-94, 22), (-74, 44), (-46, 62)], [(92, -40), (122, -58), (160, -62), (200, -84)]]
FOLDS = [(-119, -61, 9.5), (128, 1, 11.0), (-104, 44, 7.5)]; HUTS = [(-139, -20, 7.5), (-128, -5, 5.6), (137, -40, 7.0)]


def trodden(X, Y):
    """1 on the giants' paths, in their folds and round their huts."""
    d = np.full(np.shape(X), 99.0)
    for w in WAYS:
        q = np.array(w, float); u = np.linspace(0, len(q) - 1, 12 * len(q)); q = np.stack([np.interp(u, np.arange(len(q)), np.convolve(np.pad(q[:, i], 1, 'edge'), (.25, .5, .25), 'valid')) for i in (0, 1)], 1)
        for a, b in zip(q[:-1], q[1:]): e = b - a; k = np.clip(((X - a[0]) * e[0] + (Y - a[1]) * e[1]) / max(e @ e, 1e-6), 0, 1); d = np.minimum(d, np.hypot(X - a[0] - k * e[0], Y - a[1] - k * e[1]))
    o = 1 - smooth(1.3, 3.4, d + 1.1 * noise(X, Y, 9, 5, 3))
    for x, y, r in FOLDS + HUTS: o = np.maximum(o, 1 - smooth(r * .8, r * 1.35, np.hypot(X - x, Y - y) + 1.6 * noise(X, Y, 7, 6, 3)))
    return o


def pasture(K, c):
    """What the giants live on: folds of piled stone with sheep, round huts, olives along the paths."""
    import geo
    r = K.rng(33); z = lambda x, y: float(H.ground(np.array([x]), np.array([y]))[0]); mt = K.mat('ps block'); S = [K.mesh('stone', geo.rock(K.rng(50 + i)), [mt]) for i in range(5)]; put = lambda x, y, s, h=0: K.obj('stone', S[r.integers(0, 5)], c, (x, y, z(x, y) + h), tuple(r.uniform(0, 6.3, 3)), s)
    wool = K.Mat('wool'); wool = wool.done(wool.mix(wool.rnd(), (.62, .57, .47), (.36, .30, .23)), 1); b = geo.Mesh(); a = np.linspace(0, 6.283, 9)[:-1]; b.loft([[(rx * math.cos(q), y, .55 + rz * math.sin(q)) for q in a] for y, rx, rz in ((-.62, .08, .08), (-.5, .27, .27), (-.1, .33, .33), (.35, .30, .30), (.55, .14, .16), (.80, .11, .12), (.95, .05, .05))], 0) if hasattr(b, 'loft') else b.tube([(0, -.62, .55), (0, -.45, .56), (0, 0, .58), (0, .38, .58), (0, .55, .68), (0, .85, .66)], [.08, .28, .34, .30, .14, .08], 8, 0); sheep = K.mesh('sheep', b, [wool], True)
    for x, y, R in FOLDS:
        g = r.uniform(0, 6.3); n = int(6.3 * R / .62)
        for i in range(n):
            q = g + .35 + (6.283 - .5) * i / n; k = R * (1 + .07 * math.sin(3 * q + x)); [put(x + k * math.cos(q) + r.normal(0, .12), y + .85 * k * math.sin(q) + r.normal(0, .12), r.uniform(.42, .72), h) for h in ((.1, .75) if r.random() < .8 else (.1,))]
        for i in range(int(R * 3.2)): q, k = r.uniform(0, 6.3), R * .8 * r.random() ** .5; X, Y = x + k * math.cos(q), y + .85 * k * math.sin(q); K.obj('sheep', sheep, c, (X, Y, z(X, Y)), (0, 0, r.uniform(0, 6.3)), r.uniform(1.0, 1.35))
        q = r.uniform(0, 6.3)
        for i in range(16): X, Y = x + 1.9 * R * math.cos(q) + r.normal(0, 5), y + 1.9 * R * math.sin(q) + r.normal(0, 3.5); K.obj('sheep', sheep, c, (X, Y, z(X, Y)), (0, 0, q + r.normal(0, .7)), r.uniform(1.0, 1.35))
    for x, y, R in HUTS:                              # corbelled like beehives, ring on ring
        a = np.linspace(0, 2 * math.pi, 73); h = np.linspace(0, 1, 40); rad = R * np.sqrt(np.clip(1 - h ** 1.7, 0, 1)); st = .20 * (np.abs(((h * 16) % 1) - .5) * 2) ** 3; A_, Hh = np.meshgrid(a, h); rr = (rad - st)[:, None] * (1 + .04 * noise(np.cos(A_) * 5 + x, np.sin(A_) * 5 + Hh * 9, 3, 7, 3)); door = np.exp(-((((A_ + x) % 6.283) - 1.57) / .16) ** 2) * (Hh < .42); rr = rr - door * 1.6
        K.obj('hut', K.grid('hut', np.stack([rr * np.cos(A_), rr * np.sin(A_), Hh * R * .95], -1), mt), c, (x, y, z(x, y) - .3))
    T = K.trees(6, 0, 9); near = lambda x, y: (1 - trodden(x, y)) * smooth(-.15, .5, noise(x, y, 38, 81, 4)) * (np.hypot(x, y) < 210) * (y > -140) * (np.hypot(x, y) > 80)
    K.scatter(c, H, T, 170, seed=6, scale=(.42, .85), shore=(9, 1e9), height=(6, 1e9), slope=1.0, density=near, sink=.3, gap=3.2)


def dusk(t): return S_(205 / F, 234 / F, t)                    # the cloud's shadow, and the open sea, on the way to Circe


def build_b(K, W):
    """Shot 1: the harbour."""
    c = K.coll('harbour', 1); K.sky('wasteland_clouds_puresky', .70, (1.02, 1.04, .90), 40, shot=1); sky = K.WORLDS[1].node_tree.nodes; bg = next(q for q in sky if q.type == 'BACKGROUND'); sun = K.sun(c, (1, .975, .93), 4.6, *SUN_B, .009)
    mix = lambda a, b: lambda t: tuple(p + (q - p) * dusk(t) for p, q in zip(a, b))
    W.shoal(c, SEA_B, basin, shallow=mix((.185, .400, .325), (.013, .052, .056)), deep=mix((.008, .062, .070), (.013, .052, .056)), mottle=1.0, caustics=.24, weed=.62); P.rock(K, c, H, path=trodden); pasture(K, c)
    for i, k in enumerate(SHIPS):
        s = P.ship(K, c, k, SEA_B, 'awning' if i in (1, 3, 5, 6, 8, 10) else 'furled', oars='shipped', crew='row' if i % 2 else True, brace=90, hoist=3.4, breaks=LOST[i], heel=lambda t, i=i: jolt(i, t)[0] * .55, trim=lambda t, i=i: jolt(i, t)[1] * .6)
        s.spread, s.roll, s.settle, s.turn = (lambda u: 5.2 * (1 - math.exp(-1.9 * u))), (lambda u, i=i: (58 + 14 * math.sin(i * 2.1)) * S_(0, 1.2, u)), (lambda u: 1.8 * S_(.1, 1.9, u)), (17, 26, 13, 22, 19, 28)[i % 6] * (1 if i % 2 else -1)          # so few seconds: she must be seen to break
        for o in s.all: o.color = (o.color[0], (i * .37 + .15) % 1, (i * .618) % 1, 1)
        x, y, _ = BERTH[i]; K.flotsam(c, SEA_B, x, y, LOST[i], 44, 9, seed=60 + i)
    P.ship(K, c, FLAG_B, SEA_B, 'furled', flag=True, brace=90, hoist=3.4, oars=lambda t: (S_(170 / F, 178 / F, t), 1 - S_(160 / F, 170 / F, t), 0))
    q = K.Mat('dusty skin'); p = q.objco(); n = q.noise(p, .9, 7, .7); q.bump(n, .8, .12); skin = q.done(q.mix(q.ramp(n, .36, .62), (.20, .135, .085), (.47, .39, .30)), .9); cloth = B.hide_mat(K, 22); mt = K.mat('ps block'); G = []
    for g in range(11): G.append(B.giant(K, c, lambda t, g=g: mood(g, t), float(TALL[g]), lambda t, g=g: tuple(feet(g, t)), lambda t, g=g: 55 * math.sin(g * 4.1) * (1 - S_(RISE[g] - 2, RISE[g] + 5, t * F)), skin=skin, bulk=1.12, broad=1.0, voxel=64 if K.SMALL else 90, cloth=cloth, seed=20 + g, locks=30, dress=.085))
    R = [(g, n, K.obj('rock', boulder(K, 30 + 3 * g + n, mt), c, s=ROCK[g]), K.rng(90 + 5 * g + n).uniform(-3, 3, 3)) for g in range(11) for n in range(len(VISIT[g]))]

    def fly(t):
        for g, n, o, w in R: p, u = flight(g, n, t); o.location = p; o.rotation_euler = tuple(np.array([g, n + g * 1.7, g * 2.3]) - np.array([abs(w[0]) + 3, w[1], w[2]]) * u); o.hide_render = u > FLY / F + .03
    thrown = W.blur([o for _, _, o, _ in R], fly, .30); wet = [W.burst(c, *(BERTH[n][:2]), f / F, 4.0, 24, (.10 * math.sin(f), .34), n=.20 if K.SMALL else .33, seed=f) for f, n, _ in HITS] + [W.burst(c, *p, f / F, 3.8, 25, (.10 * math.sin(f), .34), n=.20 if K.SMALL else .33, seed=f) for f, p, _ in MISS]; birds = gulls(K, c)
    for q in wet: e = next(n for n in q.me.materials[0].node_tree.nodes if n.type == 'BSDF_PRINCIPLED').inputs; e['Emission Color'].default_value = (1, .985, .95, 1); e['Emission Strength'].default_value = .15          # light scattered many times inside white water

    def pose(t):
        f = t * F; K.S.render.use_motion_blur = K.TAG != 'z' and any(VISIT[g][n][0] - 1 < f < VISIT[g][n][0] + FLY + 1 for g, n, _, _ in R); thrown(t); birds(t); [q(t) for q in wet]
        u = dusk(t); sun.data.energy = 4.6 * (1 - .80 * u); bg.inputs[1].default_value = .70 * (1 - .30 * u)
    return pose


# ------------------------------------------------------------------ the bag, in the flagship's own metres; it stands on her platform
SKIN, NECK = np.array([0, BAG[1] / 1.16, 1.13]), np.array([.56, .50, .66])       # where it stands, which way its neck leans
def breath(t): return 1 + .012 * math.sin(5.2 * t) + .010 * math.sin(8.7 * t + 1)
def opened(t): return key(t * F, (19, 0), (20, .12), (22, .75), (24, 1.0), (28, .85), (33, .45))
def limp(t): return S_(22 / F, 35 / F, t)


def bag(a, q, t, out=0.0):
    """Point of the hide at angle a and way q (0 under it, .72 the throat, 1 the frill), `out` metres off it. Arrays; local to the ship."""
    a, q = np.broadcast_arrays(np.asarray(a, float), np.asarray(q, float)); w, e = limp(t), opened(t); u = np.clip(q / .72, 0, 1); el = -math.pi / 2 + u * math.pi * .86; rt = .062 + .30 * e
    c, s = np.cos(a), np.sin(a); g = smooth(.70, 1.0, u); r = .915 * np.cos(el).clip(0) ** .74 * breath(t); r = r * (1 - g) + rt * g; h = .53 + .53 * np.sin(el) * (1 + .12 * (np.sin(el) > 0) * np.sin(el))
    fold = smooth(.70, 1.0, u); k = a * 23 + 1.1 * np.sin(3 * a + 1) + .8 * np.sin(5 * a); pl = np.cos(k) * .6 + np.cos(2.13 * k + 2) * .4
    r = r * (1 + (.006 * smooth(.45, .75, u) + .15 * fold * (1 - .5 * fold)) * pl * (1 - .6 * e)) + .035 * np.sin(4 * a + 2 + 3 * u) * np.sin(math.pi * u) + (.075 * noise(c * 1.3 + 3 + 1.9 * t, s * 1.3 + 2 * u, .9, 5, 3) + .014 * noise(c * 3 + 7, s * 3 + 5 * u, .5, 6, 4)) * np.sin(math.pi * u) ** .7      # something moves in there
    v = np.clip((q - .72) / .28, 0, 1); f = smooth(.16, .70, v); tip = smooth(.72, 1, v); r = np.where(q > .72, (rt * (1 + .06 * pl) + (.125 + .20 * e) * f * (1 + .20 * np.sin(7 * a + 1) + .07 * np.sin(12 * a))) * (1 - tip * (.93 - .55 * e)), r) + out      # throat, then the bunched frill, folded in on itself
    h = h * (1 - w * .72 * smooth(0, .5, u)) + .05 * w * noise(c * 2 + 9 * t * 1.0, s * 2 + u, .8, 9, 3); r = r * (1 + .22 * w * np.sin(math.pi * u)); lift = np.where(q > .72, (.50 - .36 * e) * (v - .18 * tip + .03 * f * np.sin(12 * a)), 0)
    b = smooth(.78, 1.0, u); X = np.stack([r * c, r * s, h], -1); ax = NECK * (1 - .55 * w) + np.array([0, 0, .55 * w]); ax = ax / np.linalg.norm(ax); e1 = np.cross([0, 1, 0], ax); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
    top = np.array([.05, .03, 1.09 * (1 - .70 * w)]); Y = top + ax * lift[..., None] + e1 * (r * c)[..., None] + e2 * (r * s)[..., None]; return SKIN + X * (1 - b[..., None]) + Y * b[..., None]


def tubes(P, r, m=6):
    """Vertices of (n, k, 3) polylines as pipes of radius r."""
    d = np.gradient(P, axis=1); d /= np.linalg.norm(d, axis=-1, keepdims=True) + 1e-9; up = np.where(np.abs(d[..., 2:]) > .9, [1.0, 0, 0], [0, 0, 1.0]); e = np.cross(d, up); e /= np.linalg.norm(e, axis=-1, keepdims=True) + 1e-9; g = np.cross(d, e); a = np.arange(m) / m * 2 * math.pi
    return (P[:, :, None] + r * (e[:, :, None] * np.cos(a)[:, None] + g[:, :, None] * np.sin(a)[:, None])).reshape(-1, 3)
def tube_faces(n, k, m=6): return [(b + i * m + j, b + i * m + (j + 1) % m, b + (i + 1) * m + (j + 1) % m, b + (i + 1) * m + j) for b in range(0, n * k * m, k * m) for i in range(k - 1) for j in range(m)]


SEAMS = np.array([.35, 1.02, 1.80, 2.41, 3.15, 3.88, 4.49, 5.22, 5.85])
def seam(a0, q): return a0 + .10 * np.sin(5 * q + a0 * 3) + .05 * np.sin(13 * q + a0)


def stitches(t):
    q = np.linspace(.16, .66, 34)[None] * np.ones((9, 1)); a = seam(SEAMS[:, None], q); d = .034 / (.12 + np.cos(-math.pi / 2 + q / .72 * math.pi * .86).clip(0)); q, a, d = q.ravel(), a.ravel(), d.ravel(); k = np.array([-1, -.45, .45, 1.0]); o = np.array([-.006, .012, .012, -.006])
    return bag(a[:, None] + d[:, None] * k, q[:, None] + .004 * k, t, o)


def silver(t):
    """The cord: six turns round the throat, two ends lying over the shoulder. After f20 it flies off in loops."""
    n = 260; u = np.linspace(0, 1, n); a = u * 6 * 2 * math.pi; w = bag(a, .724 + .062 * u + .003 * np.sin(u * 47), min(t, SNAP), .013); E = []
    for a0, a1, q1 in ((.6, 1.5, .37), (5.6, 4.6, .42)): v = np.linspace(0, 1, 70); E.append(bag(a0 + (a1 - a0) * v + .16 * np.sin(v * 9 + a0) * v, .738 + (q1 - .738) * v ** .8, min(t, SNAP), .015))
    P = [w[None], E[0][None], E[1][None]]
    if t > SNAP:
        x = t - SNAP; c = bag(0, .72, SNAP)
        P = [c + (p - c) * (1 + 7 * x * (.4 + .6 * abs(math.sin(i + 1)))) + np.array([2.5 * (i - 1) + 1.0, 1.5 - i, 7.5]) * x + .55 * min(x * 6, 1) * np.stack([np.sin(np.linspace(0, 9, p.shape[1]) + i + 20 * x), np.cos(np.linspace(0, 7, p.shape[1]) + 17 * x), np.sin(np.linspace(0, 5, p.shape[1]))], -1) for i, p in enumerate(P)]
        for _ in range(int(min(x * F, 1) * 40)): P = [np.concatenate([p[:, :1], (p[:, :-2] + 2 * p[:, 1:-1] + p[:, 2:]) / 4, p[:, -1:]], 1) for p in P]          # pulled out of the pleats it runs smooth
    return P


def capsules(L):
    """Outline union of (x0, y0, x1, y1, r0, r1) limbs as flat polygons: vertices, faces."""
    V, Q = [], []
    for x0, y0, x1, y1, r0, r1 in L:
        g = math.atan2(y1 - y0, x1 - x0); n = len(V); a = np.linspace(math.pi / 2, 3 * math.pi / 2, 9) + g; b = np.linspace(-math.pi / 2, math.pi / 2, 9) + g; V += [(x0 + r0 * math.cos(q), y0 + r0 * math.sin(q), 0) for q in a] + [(x1 + r1 * math.cos(q), y1 + r1 * math.sin(q), 0) for q in b]; Q.append(tuple(range(n, n + 18)))
    return np.array(V), Q


def hand(t, side):
    """A forearm and an open hand feeling its way, wrist at the origin, fingers along +X (metres)."""
    L = [(-1.2, -.10, -.05, 0, .060, .036), (-.04, 0, .085, .004, .038, .046), (.05, -.022, .09, -.022, .026, .026)]; w = 6.5 * t + side * 2
    for i, (y, l, sp) in enumerate(((.036, .078, .20), (.013, .090, .06), (-.012, .084, -.07), (-.035, .066, -.24))):
        c = .35 + .35 * math.sin(w - i * .8); a = sp; x, z = .115, y * 1.05
        for k, m in enumerate((1, .72, .55)): q = l * .52 * m * (1 - .32 * c * (k > 0)); a += -.10 * c * k * (1 if side > 0 else 1); X, Z = x + q * math.cos(a), z + q * math.sin(a); L.append((x, z, X, Z, .0125 - .0014 * k, .0115 - .0016 * k)); x, z = X, Z
    a = .95 + .15 * math.sin(w); L += [(.015, .030, .015 + .062 * math.cos(a), .030 + .062 * math.sin(a), .017, .014), (.015 + .062 * math.cos(a), .030 + .062 * math.sin(a), .015 + .062 * math.cos(a) + .045 * math.cos(a - .5), .030 + .062 * math.sin(a) + .045 * math.sin(a - .5), .013, .010)]
    V, Q = capsules(L); return V * (1, side, 1), Q


def hide_mat(K):
    """Ox-hide, sewn from panels: worn brown, darker in its folds, greased and shining a little."""
    m = K.Mat('ox-hide'); p = m.objco(); a, b = m.noise(p, 1.6, 7, .62), m.noise(p, 9, 8, .7); fine = m.noise(p, 55, 5, .7)
    c = m.mix(m.ramp(a, .34, .66), (.050, .026, .013), (.150, .080, .040)); c = m.mix(m.mul(m.ramp(m.noise(p, 3.1, 6, .66), .56, .68), .6), c, (.24, .155, .085)); c = m.mix(m.mul(m.ramp(b, .50, .72), .55), c, (.028, .016, .010))
    pan = m.at('panel'); c = m.hsv(c, v=m.add(.72, m.mul(pan, .62))); c = m.mix(m.mul(m.at('seam'), .85), c, (.014, .009, .006)); c = m.mix(m.mul(m.at('fold'), .75), c, (.012, .007, .004))
    m.bump(m.add(m.mul(b, .55), m.mul(fine, .30), m.mul(m.at('seam'), -1.1), m.mul(m.ramp(m.noise(p, 21, 4, .5), .45, .55), .22)), .9, .035); m.b.inputs['Coat Weight'].default_value = .12; m.b.inputs['Coat Roughness'].default_value = .35; return m.done(c, m.add(.40, m.mul(b, .35)))


def silver_mat(K):
    m = K.Mat('silver cord'); p = m.objco(); m.b.inputs['Metallic'].default_value = .9; n = m.noise(p, 70, 2); m.bump(n, 1, .010); return m.done(m.mix(m.ramp(n, .35, .65), (.42, .43, .45), (.86, .87, .90)), .26)


def bag_scene(K, c, ship):
    """Bag, cord, ropes, lamp and the hands' shadows. Returns pose(t)."""
    A = np.linspace(0, 2 * math.pi, 361); Q = np.concatenate([np.linspace(.03, .70, 118), np.linspace(.705, 1, 26)]); a, q = np.meshgrid(A, Q); me = K.grid('ox-hide', bag(a, q, 0), hide_mat(K)); d = np.abs(np.angle(np.exp(1j * (a[..., None] - seam(SEAMS, q[..., None]))))) * np.cos(-math.pi / 2 + np.clip(q / .72, 0, 1) * math.pi * .86).clip(.1)[..., None]
    no = (np.mod(a[..., None] - seam(SEAMS, q[..., None]), 2 * math.pi)).argmin(-1); k = a * 23 + 1.1 * np.sin(3 * a + 1) + .8 * np.sin(5 * a); fold = smooth(.35, -.8, np.cos(k) * .6 + np.cos(2.13 * k + 2) * .4) * smooth(.50, .70, q) * np.where(q > .75, .12, 1); K.attr(me, seam=np.exp(-(d.min(-1) / .016) ** 2) * (q < .70), panel=np.modf(no * .618 + .2)[0], fold=fold)
    O = [K.obj('bag', me, c, parent=ship.o)]; st = stitches(0); ms = K.mesh('stitches', (tubes(st, .0055, 5), tube_faces(len(st), 4, 5)), [K.plain('waxed thread', (.42, .32, .20), .6)], True); O.append(K.obj('stitches', ms, c, parent=ship.o)); mt = silver_mat(K); cord = []
    for p in silver(0): cord.append(K.mesh('cord', (tubes(p, .0125, 8), tube_faces(1, p.shape[1], 8)), [mt], True)); O.append(K.obj('cord', cord[-1], c, parent=ship.o))
    hemp = K.mat('ps rope')
    coil = [((.17 + .0092 * w) * math.cos(6.283 * w) + .014 * math.sin(9 * w), (.17 + .0092 * w) * math.sin(6.283 * w) + .010 * math.sin(7 * w), .018 + .040 * w) for w in np.linspace(0, 6.7, 200)]; [K.obj('coil', K.mesh('coil', (tubes(np.array(coil)[None], .019, 8), tube_faces(1, 200, 8)), [hemp], True), c, tuple(SKIN + q), (0, 0, g), parent=ship.o) for q, g in (((1.34, .62, 0), 0), ((-1.28, -.70, 0), 2))]
    aim = SKIN + (0, 0, .85); L = aim + np.array([-2.15, .10, 2.05]); lamp = K.point(c, tuple(L), 60, (1, .60, .27), .022, parent=ship.o); fill = K.point(c, tuple(SKIN + (2.1, .5, 2.3)), 60, (1, .55, .26), .12, parent=ship.o); black = K.plain('unlit', (0, 0, 0), 1); H_ = []; w = (aim - L) / np.linalg.norm(aim - L); ex = np.cross([0, 1.0, 0], w); ex = -ex / np.linalg.norm(ex); ey = np.cross(w, ex); mid = L + .46 * (aim - L)       # card between lamp and bag, square to the light
    if ey[1] < 0: ey = -ey
    for side in (1, -1): V, Q_ = hand(0, side); h = K.mesh('hand', (V, Q_), [black]); o = K.obj('hand', h, c, parent=ship.o); o.visible_camera = o.visible_diffuse = o.visible_glossy = False; H_.append((h, side)); O.append(o)

    def pose(t):
        gone = t > 40 / F
        for o in O: o.hide_render = gone or o.name.startswith('cord') and t > 26 / F
        lamp.data.energy = 330 * K.flicker(1, t, 40) ** .35 * (1 - S_(20 / F, 25 / F, t)); lamp.hide_render = gone or t > 25 / F; fill.data.energy = 60 * (1 - S_(20 / F, 25 / F, t))
        if gone: return
        K.move(me, bag(a, q, t).reshape(-1, 3)); K.move(ms, tubes(stitches(t), .0055, 5))
        for m, p in zip(cord, silver(t)): K.move(m, tubes(p, .0125, 8))
        for h, side in H_:
            f = t * F; s = .62 + .09 * math.sin(2.1 * t + side); far = key(f, (0, .48), (10, .33 if side > 0 else .38), (17, .20 if side > 0 else .26), (19.5, .17 if side > 0 else .22), (21, .9)); g = math.radians((-52 if side > 0 else 55) + 4 * math.sin(3 * t + side)); x = np.array([math.cos(g), math.sin(g)]); y = np.array([-x[1], x[0]]); V = hand(t, side)[0] * 1.75; p = (V[:, :1] - far - .20) * x + V[:, 1:2] * y; K.move(h, mid + ex * p[:, :1] + ey * p[:, 1:2])
    return pose


def day(t): return S_(21 / F, 34 / F, t)                       # with the winds comes a grey daylight


def build_a(K, W):
    """Shot 0: bag, fleet, home, storm."""
    c = K.coll('winds', 0); bg = K.sky('kloppenheim_07_puresky', .10, (.88, .97, 1.08), -60, shot=0); sun = K.sun(c, (.98, .96, .92), 1.0, 180, 25, .05)
    K.sea(c, SEA_A, deep=(.0040, .0165, .0225), shallow=(.02, .07, .07), foam=(.72, .76, .78)); near = lambda l, side, t: (2 if t < 26.6 / F else 1) if -9.4 < l < .9 else 0; near.all = True            # nobody stands or rows beside the bag; the oars there are drawn in
    kick = lambda k, hit: (lambda t: 0 if t < hit else .44 * math.exp(-1.1 * (t - hit)) * math.sin(3.6 * (t - hit)) * k)
    flag = P.ship(K, c, FLAG_A, SEA_A, 'nostay', flag=True, platform=(-9.0, -1.5), absent=near, tilt=lambda t: 14 + (30 * math.exp(-1.2 * (t - SNAP)) * math.sin(9 * (t - SNAP)) if t > SNAP else 0) * S_(SNAP, SNAP + .3, t), oars=lambda t: (1 - .8 * S_(SNAP, SNAP + .4, t), 0, .5 * S_(SNAP, SNAP + .8, t)), heel=lambda t: kick(.5, SNAP)(t), lamp=lambda t: 300 * (1 - S_(24 / F, 60 / F, t)))
    for i, k in enumerate(FLEET):
        s = P.ship(K, c, k, SEA_A, 'sail', crew=True if i % 3 else 'row', stripes=i in (0, 3, 4, 6, 9), tilt=lambda t, k=k, i=i: 20 + (34 * math.exp(-.8 * (t - k.hit)) * math.sin(8 * (t - k.hit)) + 9 * math.sin(3.1 * t + i) if t > k.hit else 0), oars=lambda t, k=k: (1 - .75 * S_(k.hit, k.hit + .5, t), 0, .6 * S_(k.hit, k.hit + 1, t)), heel=kick(1 if i % 2 else -1, k.hit), trim=lambda t, k=k: .5 * kick(1, k.hit + .1)(t))
        for o in s.all: o.color = (o.color[0], (i * .43 + .2) % 1, (i * .618) % 1, 1)
    K.terrain(c, HOME, K.ground_mat(green=.45)); K.scatter(c, HOME, K.trees(6, .3, 4), 420, seed=3, scale=(.6, 1.3), shore=(8, 200), height=(2, 90), slope=1.2, density=lambda x, y: smooth(-.2, .3, noise(x, y, 45, 5, 3)) * np.min([np.hypot(x - a, y - b) > 9 for a, b in HEARTHS], 0), sink=.3); hs = K.houses(6, seed=5); r = K.rng(8); z = lambda x, y: float(HOME.ground(np.array([x]), np.array([y]))[0])
    for a, b in HEARTHS:
        for j in range(4): q = .15 + j * .95 + r.normal(0, .12); x, y = a + (10 + 8 * r.random()) * math.cos(q), b + 3 + (9 + 15 * r.random()) * math.sin(q); K.obj('house', hs[r.integers(0, 6)], c, (x, y, z(x, y) - .2), (0, 0, r.uniform(0, 6.3)), .8)
    K.fires(c, hearths, 90); act = bag_scene(K, c, flag); cloth = [P._mesh(K, 'cloak', _rag(j)) for j in range(5)]; rag = [(K.obj('rag', cloth[j % 5], c), r.uniform(.12, .5), (lambda q: np.array([9 * math.cos(q), 8 * math.sin(q), r.uniform(10, 19)]))(r.uniform(0, 6.3)), r.uniform(-9, 9, 3), r.uniform(-1.6, 1.6, 2)) for j in range(16)]

    def loose(t):                                             # cloaks, bits of rope and planking torn upwards with the first breath
        for o, lag, v, w, p in rag:
            u = t - SNAP - lag; o.hide_render = u < 0 or u > 2.4
            if not o.hide_render: k = (1 - math.exp(-.9 * u)) / .9; o.location = (p[0] + v[0] * k, 4.0 + BAG[1] + p[1] + 6 * u + v[1] * k, 2.2 + v[2] * k - 2.2 * u * u); o.rotation_euler = tuple(w * u)
    fly = W.blur([q[0] for q in rag], loose, .30)

    def pose(t):
        d = day(t); K.S.render.use_motion_blur = K.TAG != 'z' and 20 <= t * F < 50; act(t); fly(t); sun.data.energy = .15 + 4.2 * d; bg.inputs[1].default_value = .17 + .93 * d
    return pose


def _rag(j):
    r = np.random.default_rng(70 + j); m = P.Build(r)
    if j < 3: u, v = np.meshgrid(np.linspace(-1, 1, 11), np.linspace(-1, 1, 15)); V = np.stack([u * .62, v * .85, .22 * np.sin(2.4 * v + 1.3 * u + j) + .12 * np.sin(5 * u + j)], -1).reshape(-1, 3); m.add(V, [(i * 11 + k, i * 11 + k + 1, i * 11 + k + 12, i * 11 + k + 11) for i in range(14) for k in range(10)], P.TUNIC, r.random())
    elif j == 3: m.tube([(math.cos(q) * .5, math.sin(q * 1.4) * .5, q * .12) for q in np.linspace(0, 6, 22)], .025, 6, P.ROPE)
    else: m.tube([(0, -1.9, 0), (0, 1.9, 0)], .05, 7, P.SPAR)
    return m


def hearths(t): return [dict(x=x, y=y, z=float(HOME.ground(np.array([x]), np.array([y]))[0]) - .2, size=9.0, k=1 - S_(80 / F, 86 / F, t), off=17 * i) for i, (x, y) in enumerate(HEARTHS)]


def build(K):
    import props_water as W
    P_ = {0: build_a(K, W), 1: build_b(K, W)}
    return lambda shot, t: P_[shot](t) if shot in P_ else None


# ------------------------------------------------------------------ air
def volumes(shot, t):
    f = t * F; Q = []
    if shot == 1:
        for q in SPLASHES:                                    # mist round the thrown water, blown north, then gone
            a = t - q.t
            if 0 <= a < 2.6: Q.append(dict(shape='ball', at=(q.x, q.y + 2.5 * a, 2.5 + 6 * min(a, 1)), size=(5.5 + 7 * a, 6.5 + 9 * a, 4 + 6 * min(a, 1)), density=.80 * math.exp(-2.9 * a) * S_(0, .06, a), scale=4.5, cover=(-.02, .55), drift=(1, 3, 3), color=(1, 1, 1), shade=.35, soft=.7, seed=int(q.t * 24)))
        for x, y, R in HUTS[::2]:                             # smoke of the giants' hearths
            for i in range(5): u = (t * .22 + i / 5) % 1; Q.append(dict(shape='ball', at=(x + 5 * u, y + 34 * u, 45 + R + 26 * u), size=(1.6 + 7 * u,) * 2 + (1.6 + 5 * u,), density=.20 * (1 - u) ** 1.5 * S_(0, .1, u), scale=2 + 5 * u, cover=(0, .6), drift=(1, 7, 5), color=(.80, .82, .86), shade=.4, seed=i))
        return dict(puffs=Q, sun=dict(az=SUN_B[0], el=SUN_B[1], color=tuple(1.35 * (1 - .9 * dusk(t)) * q for q in (1, .97, .92))), sky=(.16, .20, .24))
    d = day(t); u = t - SNAP; x, y = BAG[0], BAG[1] + 5 + 6 * u * (1 - .5 * S_(0, 1.4, u)); sky = tuple(.02 + .30 * d * q for q in (.86, .95, 1.05)); sun = dict(az=180, el=25, color=tuple(.05 + .74 * d * q for q in (1, .97, .92)))
    if 0 < u < 1.6:                                           # white breath straight up past the lens, then a skirt of torn spray round the ship
        k = math.exp(-1.6 * u) * S_(0, .045, u) * (1 - S_(.5, 1.25, u)); h = min(4 + 46 * u, 40)
        for i, (a, w) in enumerate(((0, 1.0), (1.3, .8), (2.9, .9), (4.4, .75), (5.4, .85))): Q.append(dict(shape='column', at=(x + (.35 + 1.6 * u) * math.cos(a), y + (.35 + 1.6 * u) * math.sin(a), 1.5 + h / 2), size=((.45 + 1.7 * u) * w, (.45 + 1.7 * u) * w, h / 2), density=1.5 * k, scale=.5 + 1.6 * u, cover=(-.04, .48), glow=tuple(.10 * (1 - S_(.2, .6, u)) * q for q in (1, .92, .82)), drift=(2 * math.cos(a), 2 * math.sin(a), 38), color=(1, 1, 1), shade=.4, seed=i))
    if u > 0 and front(t) < 170: R = max(front(t), 3); Q.append(dict(shape='ring', at=(BLAST[0], BLAST[1], 1.0 + .012 * R), size=(R, R, 1.6 + .022 * R), density=.36 * math.exp(-.45 * u) * S_(0, .2, u), scale=3.5 + .03 * R, cover=(-.05, .50), soft=min(.55, 2.4 / R + .05), drift=(0, 0, 3), color=(1, 1, 1), shade=.4))
    f = t * F
    if f > 50:
        for i, (z, dz, R1) in enumerate(((58, 26, 66), (102, 34, 58), (17, 15, 67))):          # the lowest deck is spray torn off the sea; it hides the coast
            R = key(f, (50, 330), (60, 190), (69, 118), (76, 84), (84, R1 * 1.10), (98, R1), (107, R1)) ; w = -math.radians(key(f, (50, 0), (60, 70), (72, 150), (84, 205), (98, 235), (107, 240))) * (1 - .12 * i)
            Q.append(dict(shape='storm', at=(*EYE, z), size=(R, R, dz), density=(.085 if i < 2 else .085 + .16 * S_(76, 88, f)) * S_(50, 62, f), scale=(42, 34, 26)[i], cover=((-.12, .42), (-.12, .42), (-.25 - .25 * S_(76, 88, f), .30))[i], soft=.16, swirl=(w + i * 1.1, 1.35), color=(1, 1, 1), shade=.8, seed=30 + i))
    return dict(puffs=Q, sun=sun, sky=sky, fires=hearths(t) if f > 40 and f < 88 else [])


def sparks():
    return [dict(kind='spray', at=(0, -1, 2), n=1500, spread=1.2, t0=SNAP, speed=26, size=[.01, .05], gain=.5, cold=[.5, .52, .55], hot=[.7, .72, .75], shot=0)] + [dict(kind='spray', at=(q.x, q.y, 0), n=520, spread=4, t0=q.t, speed=17, size=[.06, .18], gain=.40, cold=[.5, .52, .54], hot=[.62, .64, .65], shot=1) for q in SPLASHES]


GRADES = {0: dict(near=lambda t: key(t * F, (20, 90), (36, 0)), exposure=lambda t: key(t * F, (34, 1.12), (44, 1.55), (68, 1.55), (84, 1.12)), shadows=(.001, .002, .004), saturation=1.03, vignette=.28), 1: dict(exposure=1.30, shadows=(.002, .003, .004), saturation=1.10, vignette=.24)}
