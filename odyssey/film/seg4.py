"""Segment 4, 30 to 40 s: three enchantments (BIBLE section 8).

    f0-29     shot 0, 4A: twenty-two men walk up a pale path through dark oaks
    f22-86    shot 1, 4A: same camera, a little later: they drink in Circe's court; their shadows turn into pigs, then they do; the black cistern
    f82-162   shot 2, 4B: the pit of blood, one sword, the endless dead
    f154-239  shot 3, 4C: the Sirens' islet, eleven dead ships under clear water, ours rows past; the light goes
"""
import math, os
import numpy as np
import cam, land, water
import props_beings as B
import props_seg4 as Q
import props_ships as P
from cam import Shot, Track, smooth
from land import noise

F = 24.0
keys = lambda *q: [(k[0] / F, *k[1:]) for k in q]
CIRCE = keys((0, 0, -15, 40, 0, 0), (22, 0, -9, 38, 0, 0), (36, 0, 1, 33, 0, 1), (50, 0, 5, 28, 0, 2), (64, 0, 5, 27, 0, 3), (76, 0, 6, 22, 0, 6), (87, 0, 6, 17, 0, 9))
SHOTS = [Shot(0, 30 / F, CIRCE, ease=4), Shot(22 / F, 87 / F, CIRCE, ease=4),
         Shot(82 / F, 163 / F, keys((82, 0, 0, 14, 0, 8), (100, 0, 0, 13, 0, 11), (114, .4, -1.6, 18.5, 5, 14), (130, 2.7, -8.8, 37.4, 14, 17), (146, 3.8, -9.3, 57.1, 10, 22), (163, 1.2, -2.4, 76, 2, 26)), ease=4),
         Shot(154 / F, 240 / F, keys((154, 0, 0, 95, 0, -10), (167, 1, 4.5, 91, 0, -8), (180, 3, 11, 85, 0, -6), (194, 5.2, 19, 78, 0, -4), (208, 7.2, 26.5, 71, 0, -2), (226, 8, 33.5, 62, 0, 0), (239, 8, 38, 60, 0, 0)), ease=4)]
SKIES, TEXTURES = ['kloppenheim_07_puresky', 'wasteland_clouds_puresky'], ['burned_ground_01', 'marble_cliff_05', 'rustic_stone_wall', 'clay_plaster']
key = B.key                                                   # smooth steps through (frame, value) pairs
S_ = lambda a, b, x: float(smooth(a, b, x))

# ------------------------------------------------------------------ 4A
COURT, RC, WELL = (0.0, 6.0), 13.0, 1.17; SUN_A = -90, 26; MEN = 1.25; STAFF = np.array([1.62, 6.72]); KNOCK, WAVE = 46, 1.36        # frame of the knock, metres per frame of the gold
ROWS = [(x, y) for y in (-3.0, 3.0, 9.0) for x in np.arange(-3, 4) * 3.3]; ROWS = [(x * (.86 if y == -3 else .95 if y == 9 else 1), y) if y != 3 else ({0.0: -1.75}.get(round(x, 1), x + (-1.35 if -4 < x < 0 else -.7 if -7 < x < 0 else -.35 if x < 0 else .25)), y) for x, y in ROWS]


def guests():
    """Place, side he faces, own numbers of the 21 in the court and the one who stayed on the path."""
    r = np.random.default_rng(6); G = []
    for i, (x, y) in enumerate(ROWS + [(.1, -12.0)]):
        face = -1 if r.random() < .5 else 1; G.append(dict(p=np.array([x + r.uniform(-.10, .10), y + r.uniform(-.45, .45)]), face=face, turn=r.uniform(-38, 38), robe=float(r.random() < .33), fat=r.uniform(.88, 1.14), tone=(i * .618 + .1) % 1, pink=r.random(), s=r.uniform(.94, 1.05), late=r.uniform(0, 2.2), arm=r.uniform(-1, 1), cup=float(r.random() < .72), ph=r.uniform(0, 6.3), seed=i))
    for g in G: g['hit'] = KNOCK + float(np.hypot(*(g['p'] + (0, .8) - STAFF))) / WAVE
    return G


def circe(K):
    lit = K.coll('court', (0, 1)); wood = K.coll('forest', (0, 1)); rim = K.coll('rim oaks', (0, 1)); c0, c1 = K.coll('walkers', 0), K.coll('guests', 1); r = K.rng(14)
    for n in (0, 1): K.sky('wasteland_clouds_puresky', .30, (.80, .95, 1.12), 40, shot=n)
    s1 = K.sun(lit, (1, .72, .42), 5.6, *SUN_A, .012, only=[lit, c0, c1]); K.sun(lit, (1, .74, .46), 2.4, *SUN_A, .02, only=[wood, rim])      # evening on the stones; the wood three stops under it
    b = K.bpy.data.collections.new('shades the court'); [b.children.link(q) for q in (lit, rim, c0, c1)]; s1.light_linking.blocker_collection = b                         # the southern trees would hide the whole court
    pave, gold = Q.paving_mat(K, COURT, tuple(STAFF)); stone = K.textured('kerb', 'rustic_stone_wall', 2.2, (1.15, 1.0, .78), .7, 1.25, 0, .8, .03, .35); Q.court_mesh(K, lit, RC, WELL, COURT, pave, stone)
    pool = K.plain('black water', (.0015, .002, .0022), .04); K.obj('water', K.mesh('water', ([(1.3 * math.cos(a), 1.3 * math.sin(a), 0) for a in np.linspace(0, 6.2832, 64, False)], [tuple(range(64))]), [pool]), lit, (*COURT, -.75))
    x, y = np.meshgrid(np.arange(-36, 36.1, .3), np.arange(-38, 34.1, .3)); d = np.hypot(x - COURT[0], y - COURT[1]); m = K.Mat('forest floor'); p = m.world(); q = m.hsv(m.tex('dirt_aerial_02', 'Diffuse', p, 9, False), s=.9, v=.42); q = m.mix(m.ramp(m.noise(p, .5, 6, .7), .42, .62), q, (.030, .040, .012)); q = m.mix(m.ramp(m.noise(p, 9, 3, .7), .60, .70), q, (.13, .085, .035)); m.bump(m.noise(p, 3, 7, .7), 1, .10)
    K.obj('floor', K.grid('floor', np.stack([x, y, -.02 + .10 * noise(x, y, 4, 3, 4) + .25 * smooth(RC + .5, RC + 5, d) * smooth(1.2, 3, np.abs(x)) - 1.2 * (d < RC - .6)], -1), m.done(q, .95)), wood)
    v, w = np.meshgrid(np.arange(-40, -6.0, .15), np.linspace(-1, 1, 25), indexing='ij'); hw = 1.02 + .16 * noise(v, 0 * v + np.sign(w) * 9, 3.2, 8, 4); m = K.Mat('path'); p = m.world(); e = m.math('ABSOLUTE', m.at('w')); n = m.noise(p, 1.4, 6, .7)      # trodden pale earth
    q = m.mix(m.ramp(n, .35, .7), (.60, .50, .36), (.40, .31, .20)); q = m.mix(m.ramp(m.noise(p, 11, 3), .60, .68), q, (.68, .61, .49)); q = m.mix(m.mul(m.ramp(m.add(e, m.mul(m.math('SUBTRACT', n, .5), 1.2)), .75, 1.0), .85), q, (.07, .065, .025)); m.bump(m.add(n, m.mul(m.noise(p, 12, 4), .4)), .8, .05)
    me = K.grid('path', np.stack([w * hw + .10 * np.sin(v * .5), v, .07 - .05 * w ** 2 - .02 * np.exp(-((np.abs(w) - .45) / .16) ** 2) + .02 * noise(v, w, 1.2, 4, 3)], -1), m.done(q, .95)); K.attr(me, w=w); K.obj('path', me, lit)
    side = np.concatenate([np.stack([s * (1.08 + r.normal(0, .07, 90)), np.sort(r.uniform(-38, -7, 90))], 1) for s in (-1, 1)]); Q.swarm(K, lit, 'stones', [K.mesh('stone', K.geo.rock(r), [stone], True) for _ in range(5)], np.column_stack([side, 0 * side[:, 0] + .03]), r.uniform(0, 6.3, len(side)), r.uniform(.05, .17, len(side)))
    # oaks: big ones, dense, right up to the court; undergrowth between
    lf = Q.oak_mat(K); oaks = [Q.oak(i, 3000 if K.SMALL else 5600).mesh(K, 'oak', [lf], False) for i in range(7)]; free = lambda a, b, k: (np.hypot(a - COURT[0], b - COURT[1]) > RC + k) & (np.abs(a - .1 * np.sin(b * .5)) > .85 + k * .95)
    A = Q.spaced(420, lambda a, b: free(a, b, 1.5) * 1.0, 3.15, (-33, -36, 33, 32), 5); big = r.uniform(1.9, 3.0, len(A)); south = (A[:, 1] < -2) & (np.hypot(*(A - COURT).T) < 17.4) & (np.abs(A[:, 0]) > 11); T = r.uniform(0, 6.3, len(A)); kind = r.integers(0, 7, len(A)); rise = r.uniform(-.2, 1.6, len(A)); put = lambda i: np.column_stack([A[i], -.35 * big[i] + rise[i]])
    big = np.minimum(big, np.where(np.abs(A[:, 0]) < 9, np.abs(A[:, 0]) * .95 + .35, 9)); Q.swarm(K, wood, 'oaks', oaks, put(~south), T[~south], big[~south], kind[~south], 2); Q.swarm(K, rim, 'rim oaks', oaks, put(south), T[south], big[south] * .9, kind[south], 3)
    U = Q.spaced(900, lambda a, b: free(a, b, .25) * 1.0, .95, (-31, -36, 31, 31), 9); Q.swarm(K, wood, 'bushes', oaks, np.column_stack([U, 0 * U[:, 0] - .3]), r.uniform(0, 6.3, len(U)), r.uniform(.35, .80, len(U)), None, 4)
    tiles = K.Mat('roof tiles'); tiles.done(tiles.mix(tiles.mul(tiles.ramp(tiles.noise(tiles.world(), 1.1, 6, .7), .5, .7), .6), tiles.mix(tiles.at('tone'), (.38, .15, .075), (.60, .32, .18)), (.13, .11, .06)), .85); a, s, w = Q.portico()
    for g, mt in ((a, tiles.m), (s, stone), (w, 'wood')): K.obj('house', g.mesh(K, 'house', [mt]), lit, (0, 15.0, .05))
    fur = Q.fleece_mat(K, 'wolf', (.30, .25, .18), (.10, .08, .06)); [K.obj('wolf', Q.lying_wolf(i).mesh(K, 'wolf', [fur]), lit, (x, y, .05), (0, 0, a), 1.12) for i, (x, y, a) in enumerate(((-11.3, 7.2, 2.2), (-10.4, 12.0, .4), (10.9, 12.6, 4.4), (11.6, 5.3, 5.6)))]
    jar = []; terra = K.textured('jars', 'clay_plaster', 1.2, (.55, .27, .15), 1.0, .9, .5)
    for i in range(3): T = Q.Tubes(); T.tube([(0, 0, h) for h in (0, .05, .3, .62, .82, .92, 1.0, 1.04, 1.03, .9)], np.array([.10, .15, .30, .33, .24, .12, .10, .145, .11, .08]) * (1 + .12 * i), None, (1, 0, 0), 18); [T.tube([(s * .10, 0, .97), (s * .26, 0, .95), (s * .28, 0, .78)], .022, None, (0, 1, 0), 6) for s in (-1, 1)]; jar.append(T.mesh(K, 'jar', [terra]))
    [K.obj('jar', jar[i % 3], lit, (x, y, .05), (0, 0, i * 1.3), z) for i, (x, y, z) in enumerate(((-6.1, 14.0, .9), (-6.6, 13.5, 1.0), (-5.6, 14.4, .8), (6.6, 14.2, 1.0), (7.1, 13.7, .85)))]
    lv = Q.Tubes(); lv.add([(-.06, 0, 0), (0, .034, .012), (.07, 0, .02), (0, -.034, .012)], [(0, 1, 2, 3)]); fall = K.Mat('fallen leaves'); fall.done(fall.mix(fall.rnd(), (.10, .055, .018), (.30, .17, .045)), .8); e = Q.spaced(1700, lambda a, b: (np.hypot(a, b - 6) < 12.7) * (np.hypot(a, b - 6) > 1.7) * np.clip(.10 + 1.3 * noise(a, b, 5, 41, 4) + .35 * smooth(8, 12.5, np.hypot(a, b - 6)), 0, 1), .05, (-13, -7, 13, 19), 12, 8); Q.swarm(K, lit, 'leaves', [lv.mesh(K, 'leaf', [fall.m], False)], np.column_stack([e, 0 * e[:, 0] + .075]), r.uniform(0, 6.3, len(e)), r.uniform(.8, 1.7, len(e)))
    # the men
    skin = Q.beast_mat(K); clay = K.plain('cups', (.30, .12, .055), .5); G = guests(); two = K.rng(8); walk, men, cups = [], [], []
    def body(name, c, g, **kw): V, Fc, part = Q.beast(0, seed=g['seed'], fat=g['fat'], robe=g['robe'], **kw); me = K.mesh(name, (V, Fc), [skin], True); K.attr(me, part=part); o = K.obj(name, me, c, s=MEN * g['s']); o.color = (0, g['tone'], g['pink'], 1); return o
    disc = Q.Tubes(); disc.tube([(0, 0, -.03), (.0, 0, .0), (0, 0, .035), (0, 0, .07), (0, 0, .09)], [.40, .42, .36, .22, .05], None, (0, 1, 0), 28); spear = Q.Tubes(); spear.tube([(0, 0, -.95), (0, 0, 1.0), (0, 0, 1.02)], .016, None, (1, 0, 0), 6); spear.tube([(0, 0, 1.0), (0, 0, 1.1), (0, 0, 1.28)], [.012, .035, .002], [.012, .008, .002], (1, 0, 0), 6)
    pack = Q.Tubes(); pack.tube([(-.05, -.24, 0), (0, -.10, .03), (0, .12, .02), (.03, .27, 0)], [.05, .17, .18, .06], None, (0, 0, 1), 12, fold=.06, k=5); disc, spear, pack = disc.mesh(K, 'round shield', ['ps shield' if 'ps shield' in K.MATS else 'shield']), spear.mesh(K, 'spear', ['rope']), pack.mesh(K, 'sack', ['cloth'])
    for i in range(22):
        g = dict(G[i], ph=two.uniform(-.5, .5), dx=two.normal(0, .06), dy=two.normal(0, .09)); o = body('walker', c0, g, cup=0); walk.append((o, g)); z = 1.02 if g['robe'] else 1
        if i % 11 in (0, 2, 3, 5, 8, 9): K.obj('shield', disc, c0, (-.23 * z, 0, 1.22), (0, -1.45, two.uniform(0, 6)), .92, o).color = (two.random(), 0, 0, 1)
        elif i % 11 in (1, 6): K.obj('sack', pack, c0, (-.20 * z, 0, 1.38), (0, .2, 0), 1.05, o)
        if i % 3 == 1: K.obj('spear', spear, c0, (.02, -.24, 1.45), (0, 1.32 + two.uniform(-.1, .1), 0), 1, o)
    bowl = Q.bowl().mesh(K, 'bowl', [clay])
    for g in G:
        o = body('guest', c1, g, cup=g['cup']); o.visible_shadow = False; men.append((o, g)); h = K.obj('bowl', bowl, c1, s=MEN); h.visible_shadow = False; cups.append(h); f0 = g['face']; man = lambda t, g=g: Q.shadow_man(.5 + .5 * g['cup'] + .12 * math.sin(1.7 * t + g['ph']) * (1 - g['cup']), g['arm'], .15 + .04 * math.sin(g['ph']), .02 * math.sin(1.1 * t + g['ph']))
        P.cutout(K, c1, lambda t, g=g, man=man: [q * g['s'] * (.97 - .13 * turned(g, t * F)) for q in Q.shadow_blend(man(t), Q.shadow_pig(.94 + .12 * g['pink'], .05 * math.sin(5 * t + g['ph'])), turned(g, t * F), g['face'])], (*(g['p'] + (0, .34)), .05), *SUN_A)
    white = Q.cloth_mat(K); ME = Q.robed().mesh(K, 'circe', [white]); K.obj('circe', ME, c1, (1.95, 7.25, .06), (0, 0, math.radians(238)), 1.22); st = Q.Tubes(); st.tube([(0, 0, 0), (.01, 0, 1.2), (0, 0, 2.05)], [.022, .026, .022], None, (1, 0, 0), 8); st.ball((0, 0, 2.10), (.07, .07, .09)); staff = K.obj('staff', st.mesh(K, 'staff', [K.plain('gold', (.80, .50, .16), .3, .9)]), c1, s=1.22)
    glow = K.point(c1, (*STAFF, .5), 0, (1, .62, .22), .25); w0 = np.array([math.cos(math.radians(238)), math.sin(math.radians(238))])

    def show(shot, t):
        f = t * F
        if shot == 0:
            for i, (o, g) in enumerate(walk):
                y = -20.9 + 1.18 * (i // 2) + 1.6 * t + g['dy']; a = 2 * math.pi * (t * .98) + g['ph'] + math.pi * (i % 2); o.location = (.47 * (1 if i % 2 else -1) + g['dx'] + .10 * math.sin(y * .5), y, .06 + .02 * abs(math.cos(a))); o.rotation_euler = (0, .03, math.pi / 2 + .05 * math.sin(a))
                K.move(o.data, Q.beast(0, 0, math.sin(a), g['fat'], .3 * math.sin(g['ph']), g['robe'], seed=g['seed'])[0])
            return
        for (o, g), h in zip(men, cups):
            u = S_(66 + g['late'], 73.5 + g['late'], f); run = S_(74, 80, f) * (math.sin(9 * t + g['ph'])) * .5; cup = np.clip(g['cup'] * (.84 + .16 * math.sin(1.9 * t + g['ph'])) + (1 - g['cup']) * (.35 + .2 * math.sin(1.1 * t + g['ph'])), 0, 1) * (1 - S_(60, 66, f)); base = 0 if g['face'] > 0 else 180
            o.location = (*g['p'], .055); o.rotation_euler = (0, 0, math.radians(base + g['turn'] * (1 - .85 * u) + 4 * run)); o.color = (S_(.35, .8, u), g['tone'], g['pink'], 1); K.move(o.data, Q.beast(u, cup, run * u, g['fat'], .5 * math.sin(1.3 * t + g['ph']) * (1 - u), g['robe'], seed=g['seed'])[0])
            q = S_(62 + g['late'], 68 + g['late'], f) ** 2; a = o.rotation_euler[2]; k = MEN * g['s']; l = np.array([.29 + .55 * q, -.06 - .25 * q, 1.12 + .37 * cup if q == 0 else (1.12 + .37 * cup) * (1 - q) + .05]) * k; h.location = (g['p'][0] + l[0] * math.cos(a) - l[1] * math.sin(a), g['p'][1] + l[0] * math.sin(a) + l[1] * math.cos(a), .05 + l[2]); h.rotation_euler = (2.2 * q, .5 * cup, g['ph'])
        up = .50 * S_(36, 43, f) * (1 - smooth(44.2, 46, f)) + .10 * S_(47, 52, f); e = (.35 * 1.22 + .05, -.42 * 1.22); staff.location = (STAFF[0], STAFF[1], .05 + float(up)); staff.rotation_euler = (.05, -.04, 0); K.move(ME, robe_at(float(up)))
        gold[0].default_value = WAVE * max(f - KNOCK, 0) - (1.5 if f < KNOCK else 0); gold[1].default_value = 4.5 * S_(KNOCK - .5, KNOCK + 1, f) * (1 - S_(60, 76, f)); glow.data.energy = 340 * S_(KNOCK - .5, KNOCK + .5, f) * math.exp(-max(f - KNOCK, 0) / 7)

    k0 = math.radians(-238); hand = lambda z: ((STAFF[0] - 1.95) / 1.22, (STAFF[1] - 7.25) / 1.22, z); turn = lambda v: (v[0] * math.cos(k0) - v[1] * math.sin(k0), v[0] * math.sin(k0) + v[1] * math.cos(k0), v[2])
    robe_at = lambda up: Q.robed(arm=turn(hand(1.30 + up / 1.22))).verts(); K.move(ME, robe_at(0)); return show


def turned(g, f): return float(np.clip((f - g['hit']) / 6.5, 0, 1))                                            # his shadow: 0 man .. 1 pig


# ------------------------------------------------------------------ 4B
RING0, RING1 = 5.7, 10.4


def ring(t): return RING0 + (RING1 - RING0) * S_(150 / F, 161 / F, t)


def crowd(n):
    """Where the dead stand: thick behind the ring, thinner and in drifts further out, some lanes, no pattern."""
    gap = lambda x, y: .76 + .021 * np.maximum(np.hypot(x, y) - 9, 0) ** .95; ins = lambda x, y: (np.hypot(x, y) > 6.0) * (np.hypot(x, y) < 78) * np.clip(1.15 - .55 * smooth(14, 60, np.hypot(x, y)) * (.45 + 1.2 * noise(x, y, 14, 5, 4)) - .95 * smooth(.30, .5, noise(x, y, 6, 9, 3)) * smooth(9, 14, np.hypot(x, y)), 0, 1)
    a = Q.spaced(420, lambda x, y: ins(x, y) * (np.hypot(x, y) < 12.5), .72, (-13, -13, 13, 13), 2, 30); b = Q.spaced(n, lambda x, y: ins(x, y) * (np.hypot(x, y) >= 12.3), gap, (-78, -78, 78, 78), 3, 14); return np.concatenate([a, b])


def dead(K):
    c = K.coll('the pit', 2); r = K.rng(5); K.sky('kloppenheim_07_puresky', .016, (.72, .92, 1.15), -116, shot=2); pass
    K.point(c, (0, 2, 62), 75000, (.58, .80, 1.0), 3.0, None, 74, (0, 0, 0)).visible_glossy = False; glint = K.point(c, (2.5, 7, 19), 1500, (.75, .85, 1.0), .9); red = K.point(c, (0, .1, 1.15), 1, (1, .13, .045), .35); low = K.point(c, (0, .1, .6), 1, (1, .10, .03), .4); gore, soil, flesh = K.coll('the blood', 2), K.coll('the earth', 2), K.coll('the crowd', 2); hm = K.coll('him', 2)
    for q, on in ((red, (flesh, hm)), (low, (soil,)), (glint, (gore,))): g = K.bpy.data.collections.new('lit red'); [g.children.link(i) for i in on]; q.light_linking.receiver_collection = g          # the pool itself stays dark
    x = np.sinh(np.linspace(-1, 1, 420) * 3.6) / math.sinh(3.6) * 130; x, y = np.meshgrid(x, x); d = np.hypot(x, y) * (1 + .06 * noise(x, y, 1.2, 4, 3)); z = .10 * noise(x, y, 5, 3, 5) * smooth(1.0, 3, d) + .035 * noise(x, y, .7, 6, 3) + .17 * np.exp(-((d - 1.22) / .22) ** 2) - .62 * (1 - smooth(.86, 1.08, d)); z -= .05 * np.exp(-((d - 5.0) / .5) ** 2)
    m = K.Mat('black earth'); p = m.world(); a = m.tex('burned_ground_01', 'Diffuse', p, 3.4, False); b = m.tex('burned_ground_01', 'Diffuse', p, 7.3, False, 1.2); q = m.hsv(m.mix(m.ramp(m.noise(p, .3, 3), .4, .6), a, b), s=.35, v=.22); q = m.mix(m.mul(m.ramp(m.noise(p, .8, 6, .7), .50, .66), .6), q, (.030, .029, .028)); q = m.mix(m.mul(m.ramp(m.at('d'), 2.6, 1.2), m.ramp(m.noise(p, 1.6, 5, .7), .40, .60)), q, (.045, .004, .003)); wet = m.ramp(m.at('d'), 2.4, 1.0)
    m.bump(m.add(m.tex('burned_ground_01', 'Displacement', p, 3.4, False), m.mul(m.noise(p, 2.5, 7, .7), .8)), 1.0, .07); me = K.grid('earth', np.stack([x, y, z], -1), m.done(q, m.add(.92, m.mul(wet, -.50)))); K.attr(me, d=d); K.obj('earth', me, soil)
    bl = K.Mat('blood'); bl.b.inputs['Specular IOR Level'].default_value = .7; n = bl.noise(bl.world(), 2.2, 4); bl.bump(n, .5, .05); K.obj('blood', K.mesh('blood', ([(1.15 * math.cos(a), 1.15 * math.sin(a), 0) for a in np.linspace(0, 6.2832, 72, False)], [tuple(range(72))]), [bl.done(bl.mix(n, (.10, .002, .002), (.17, .004, .003)), .16, (.5, .008, .004), .012)]), gore, (0, 0, -.13))
    for i, (q, at, yaw) in enumerate((((.27, .245, .205), (2.15, .55, 0), 2.75), ((.050, .043, .038), (-2.05, .95, 0), -.35))): K.obj('sheep', Q.sheep_body(i).mesh(K, 'sheep', [Q.fleece_mat(K, f'fleece {i}', q, tuple(.35 * a for a in q))]), hm, (at[0], at[1], .02), (0, 0, yaw), 1.18)
    him = Q.cloth_mat(K, 'odysseus', ((.13, .022, .016), (.42, .24, .15), (.022, .014, .010))); o = K.obj('odysseus', Q.seer().mesh(K, 'odysseus', [him]), hm, (-.30, -1.72, .02), (0, 0, -.12), 1.12); sw = Q.sword_arm(); part = sw.attrs()['part']; blade = K.Mat('sword arm'); q = blade.at('part')
    blade.setv(blade.b.inputs['Metallic'], blade.mul(blade.math('GREATER_THAN', q, 3.5), .35)); arm = K.obj('sword arm', sw.mesh(K, 'sword arm', [blade.done(blade.mix(blade.math('GREATER_THAN', q, 3.5), blade.mix(blade.math('GREATER_THAN', q, .5), (.42, .24, .15), blade.mix(blade.math('GREATER_THAN', q, 1.5), (.13, .022, .016), (.05, .03, .02))), (.92, .90, .86)), blade.add(.75, blade.mul(blade.math('GREATER_THAN', q, 3.5), -.50)))]), hm, (.21, .10, 1.40), parent=o)
    XY = crowd(1500 if K.SMALL and os.environ.get('SEG4_FEW') else 6600); N = len(XY); R, A = np.hypot(*XY.T), np.arctan2(XY[:, 1], XY[:, 0]); sm = Q.shade_mat(K); names = Q.KINDS; kinds = [Q.shade(i, k).mesh(K, 'shade', [sm]) for i, k in enumerate(names)]; kind = np.where(r.random(N) < .92 - .76 * smooth(7.2, 17, R), r.integers(0, 18, N), r.integers(18, len(names), N)); print('the dead:', N); size = np.array([r.normal(1.16, .085)] * 1 + list(r.normal(1.16, .085, N - 1))); face = r.normal(0, .30, N); ph = r.uniform(0, 6.3, N); amp = r.uniform(.4, 1.3, N); bend = r.normal(.10, .11, N); tilt = r.normal(0, .09, N)
    def place(t):
        g = ring(t); push = g - RING0; a = .5 * noise(XY[:, 0] + 2.0 * t, XY[:, 1] - 1.3 * t, 9, 31, 3); s = np.sin(.55 * R - 2.3 * t + 3 * a + .3 * ph); near = np.exp(-(R - 6) / 14); q = R + push * np.exp(-(R - 6) / 11) - .30 * amp * (s + .5 * np.sin(3.1 * t + ph)) * (.35 + near); q = np.maximum(q, g + .25 * (1 + np.sin(ph * 3)) + .10 * np.sin(2.3 * t + ph)); b = A + .020 * np.sin(.9 * t + 2 * ph) * near
        fear = S_(150 / F, 156 / F, t) * near; return np.column_stack([q * np.cos(b), q * np.sin(b), 0 * q]), np.column_stack([tilt + .05 * np.sin(1.7 * t + ph), bend + .10 * s * near + .05 * np.sin(2.6 * t + ph) - .42 * fear, b + math.pi + face + .10 * np.sin(1.2 * t + ph)])
    I = R < 14; a, b = place(3.4); sh, far = [Q.swarm(K, q, 'the dead', kinds, a[i], b[i], size[i], kind[i]) for q, i in ((flesh, I), (c, ~I))]; bark = K.plain('poplar', (.13, .135, .14), .9)
    for i, (x, y, h) in enumerate(((-9.6, 7.4, 13), (13.4, 1.5, 12))): K.obj('poplar', Q.poplar(i + 3, h).mesh(K, 'poplar', [bark]), c, (x, y, 0), (.05, .04, i))

    def show(t):
        a, b = place(t); sh.pose(a[I], b[I]); far.pose(a[~I], b[~I]); up = S_(149 / F, 158 / F, t); arm.rotation_euler = (math.radians(6 * math.sin(1.3 * t) * (1 - up) + 74 * up), 0, math.radians(3 * math.sin(.9 * t) - 14 * up)); k = (.88 + .12 * math.sin(6.3 * t) * math.sin(2.1 * t)) * (1 - .8 * S_(152 / F, 162 / F, t)); red.data.energy = 210 * k * (1 + 2.0 * S_(100 / F, 135 / F, t)); low.data.energy = 34 * k * (1 + 2.0 * S_(100 / F, 135 / F, t))
    return show


# ------------------------------------------------------------------ 4C
SUN_C = -90, 70; dusk = lambda t: S_(212 / F, 233 / F, t); GRASS = 12.0
OURS = Track(run=(28, 43 - 8 * 239 / F, 0, 8), s_=1.16, seed=1, phase=.355, yaw=lambda t: key(t * F, (189, 0), (196, 6), (199, 5.2), (206, -.6), (210, 0)))
WRECKS = [(-34, -8), (-28, 18), (-10, 30), (12, 28), (17, 5), (-18, -26), (10, -24), (38, -6), (44, 20), (16, 48), (40, 40)]


def threads(X, Y, t):
    """Thin lines of foam along the wind, parallel to the ship, on the water that has gone black."""
    k = S_(218 / F, 233 / F, t)
    if k <= 0: return 0, 0
    n = noise(X + .8 * np.sin(Y * .13), Y * .13, 4.5, 44, 2); return 0, k * (np.exp(-(n / .075) ** 2) * .75 + .45 * np.exp(-((n - .55) / .06) ** 2)) * smooth(-.75, .15, noise(X, Y, 13, 45, 3)) * smooth(-.5, .15, noise(X, Y * .5, 1.5, 46, 3))


SEA_C = water.Sea(rms=.15, V=9, wdir=math.pi / 2, caps=.25, tracks=[OURS], calm=lambda X, Y, t: .07 + .93 * S_(214 / F, 233 / F, t), extra=threads, trail=7)


def wings(i, t):
    """Outline of the winged shadow i on the sand; beats twice, then glides."""
    b = 6.2 * t + 2.1 * i; k = S_(-.2, .5, math.sin(2.2 * t + i)); return Q.siren(.55 * math.sin(b) * k + .18, 0) * 1.85 * S_(*((192, 199), (201, 209))[i], t * F)


def flight(i, t):
    """x, y, heading of shadow i: up from the islet, over the ship, out to the right; the second one, nine frames later, cuts across her bow."""
    f = t * F; q = lambda f: np.array([key_(f, (182, -6), (196, 6), (209, 28), (226, 66)), key_(f, (182, 0), (196, 14), (209, 31.5), (226, 50))]) if i == 0 else np.array([key_(f, (193, 2), (205, 5), (218, 24.5), (236, 60)), key_(f, (193, 4), (205, 26), (218, 46), (236, 44))])
    a = q(f); d = q(f + 1) - q(f - 1); return a[0], a[1], math.degrees(math.atan2(-d[0], d[1]))


def key_(f, *k): a = np.array(k, float); return float(cam.L.pchip(a[:, 0], a[:, 1], np.array([np.clip(f, a[0, 0], a[-1, 0])]))[0])


def sirens(K, W):
    c = K.coll('islet', 3); r = K.rng(31); up = K.sky('wasteland_clouds_puresky', .62, (.95, 1.0, 1.05), 40, shot=3); noon, spark = K.sun(c, (1, .965, .90), 6.0, *SUN_C, .010), K.sun(c, (1, .965, .90), 6.0, *SUN_C, .010); noon.visible_glossy = spark.visible_diffuse = False      # the glitter goes before the light does
    base = W.sand(7.6, .85, 46, bank=(0, 0, 14.6, .50)); bed = lambda X, Y: base(X, Y) - .9 * smooth(20, 80, np.hypot(X, Y)); see = lambda t: 1 - S_(211 / F, 231.5 / F, t); top = lambda x, y: bed(np.array(x, float), np.array(y, float))
    W.clearwater(c, SEA_C, bed, clear=see, extent=(-92, -66, 92, 92), absorb=(.105, .026, .022), milk=.009, veil=(.010, .150, .135), caustics=.75, cell=1.5, focus=.5, weed=0, bright=2.75, res=.8, rings=dict(at=(0, 0), waves=(3.1, 4.3, 6.7), height=.042, speed=25, gain=lambda t: S_(160 / F, 184 / F, t) * see(t)))
    x, y = np.meshgrid(np.arange(-15.4, 15.41, .16), np.arange(-15.4, 15.41, .16)); d = np.hypot(x, y) + .9 * noise(x, y, 6, 3, 4); hill = lambda x, y: .66 + 1.9 * np.clip(1 - (np.hypot(x, y) / GRASS) ** 2, 0, 1) ** 1.2 + .30 * noise(x, y, 4, 8, 4)
    m = K.Mat('meadow'); p = m.world(); q = m.mix(m.ramp(m.noise(p, .35, 5, .65), .38, .64), (.022, .055, .010), (.115, .170, .034)); q = m.mix(m.ramp(m.noise(p, .16, 4, .6), .50, .66), q, (.17, .19, .060)); q = m.mix(m.ramp(m.noise(p, 1.6, 6, .7), .52, .68), q, (.20, .22, .065)); e = m.add(m.at('d'), m.mul(m.math('SUBTRACT', m.noise(p, .8, 6, .75), .5), 2.6)); so = m.mix(m.ramp(m.noise(p, 1.1, 5, .7), .35, .7), (.20, .145, .085), (.36, .285, .185))
    q = m.mix(m.ramp(e, GRASS - .5, GRASS + .1), q, so); m.bump(m.noise(p, 6, 6, .75), 1, .10); me = K.grid('meadow', np.stack([x, y, np.where(d < GRASS, hill(x, y), np.maximum(top(x, y) + .16, hill(x, y) - .25 * (d - GRASS))) - 1.3 * smooth(13.9, 15.2, d) - 6 * smooth(15, 18, d)], -1), m.done(q, .9)); K.attr(me, d=d); K.obj('meadow', me, c)      # the ground under the bones is dark with what lay there
    g = Q.spaced(12000, lambda a, b: (np.hypot(a, b) + .9 * noise(a, b, 6, 3, 4) < GRASS) * (.35 + .65 * smooth(-.3, .3, noise(a, b, 3, 12, 3))), .13, (-13, -13, 13, 13), 8, 14); tm = K.Mat('grass'); q = tm.mix(tm.rnd(), (.055, .125, .018), (.21, .27, .060)); q = tm.mix(tm.math('GREATER_THAN', tm.rnd(), .9), q, (.36, .33, .13)); tm.done(q, .6); Q.swarm(K, c, 'grass', [K.mesh('tuft', Q.tuft(i), [tm.m]) for i in range(6)], np.column_stack([g, hill(*g.T) - .03]), r.uniform(0, 6.3, len(g)), r.uniform(.7, 1.6, len(g)))
    e = Q.spaced(1500, lambda a, b: (np.hypot(a, b) < 11.6) * (.10 + .9 * smooth(.0, .8, noise(a, b, 5, 21, 5, gain=.75))), .11, (-12, -12, 12, 12), 9); fl = []
    for i, q in enumerate(((.88, .84, .76), (.80, .62, .10), (.62, .10, .12), (.55, .38, .70))): T = Q.Tubes(); [T.tube([(.035 * math.cos(a), .035 * math.sin(a), .34), (.10 * math.cos(a), .10 * math.sin(a), .37)], [.02, .030], [.006, .006], (-math.sin(a), math.cos(a), 0), 5) for a in np.arange(5) * 1.2566]; T.ball((0, 0, .35), (.03, .03, .02), n=6); fl.append(T.mesh(K, 'flower', [K.plain(f'petal {i}', q, .7)]))
    Q.swarm(K, c, 'flowers', fl, np.column_stack([e, hill(*e.T)]), r.uniform(0, 6.3, len(e)), r.uniform(.55, 1.1, len(e)), (2.2 * (noise(e[:, 0], e[:, 1], 5, 33, 2) + .9) + r.normal(0, .8, len(e))).astype(int).clip(0, 3))
    band = lambda a, b: (lambda q: np.exp(-((q - 13.0) / .85) ** 2) * (q > 11.9) * (q < 14.4))(np.hypot(a, b) + .5 * noise(a, b, 6, 3, 4)); h = Q.spaced(1500, band, .26, (-16, -16, 16, 16), 10); parts = Q.bones(); bm = Q.bone_mat(K); n = len(parts); w = np.array([3, 3, 1.6, 1.6, 1.2, 1.0, .5, .8, .55, .55, .55][:n]); Q.swarm(K, c, 'bones', [q.mesh(K, 'bone', [bm]) for q in parts], np.column_stack([h, np.maximum(top(*h.T) + .16, hill(*h.T) - .25 * (np.hypot(*h.T) + .9 * noise(*h.T, 6, 3, 4) - GRASS)) + .03]), r.uniform(0, 6.3, len(h)), r.uniform(1.15, 1.6, len(h)), r.choice(n, len(h), p=w / w.sum()))
    old = Q.wreck_mat(K)                                      # every bow points at the islet
    for i, (x, y) in enumerate(WRECKS): a = math.atan2(x, -y) + (1.75 if i == 4 else .55 * math.sin(i * 2.4 + .7)); e = np.array([-math.sin(a), math.cos(a)]) * 11; z0, z1 = top([x - e[0], x + e[0]], [y - e[1], y + e[1]]); K.obj('wreck', Q.dead_ship(i).mesh(K, 'wreck', [old]), c, (x, y, (z0 + z1) / 2 + .15), (math.atan2(z1 - z0, 22), math.radians((-1) ** i * (2 + 2.5 * (i % 3))), a), (.96, .92, 1.0, .88, .98)[i % 5])
    P.ship(K, c, OURS, SEA_C, 'furled', flag=True, lamp=lambda t: 950 * S_(214 / F, 220 / F, t) * K.flicker(0, t), bound=lambda t: 7 * math.sin(5.1 * t) * S_(180 / F, 192 / F, t) + 12 * S_(184 / F, 194 / F, t) * (1 - S_(212 / F, 226 / F, t)))
    for i in (0, 1): h = 13.0; P.cutout(K, c, lambda t, i=i: wings(i, t), lambda t, i=i: (flight(i, t)[0], flight(i, t)[1] - h / math.tan(math.radians(SUN_C[1])), h), *SUN_C[:1], flat=True, turn=lambda t, i=i: flight(i, t)[2])

    def show(t): k = dusk(t); noon.data.energy = 6.0 * (1 - .93 * k); noon.data.color = tuple(a + (b - a) * k for a, b in zip((1, .965, .90), (.55, .74, 1.0))); noon.data.angle = .010 + .3 * k ** 3; spark.data.energy = 6.0 * (1 - S_(212 / F, 226 / F, t)); up.inputs[1].default_value = .62 * (1 - .86 * k)
    return show


# ------------------------------------------------------------------ all of it
def build(K):
    import props_water as W
    on = os.environ.get('SEG4', 'abc'); a, b, c = (q() if n in on else (lambda *_: None) for n, q in (('a', lambda: circe(K)), ('b', lambda: dead(K)), ('c', lambda: sirens(K, W))))      # SEG4=b builds one scene only, for tests

    def pose(shot, t):
        K.S.cycles.use_light_tree = shot != 2                      # two lamps in the pit would take all samples from the cold light above the dead
        return a(shot, t) if shot < 2 else (b, c)[shot - 2](t)
    return pose


def volumes(shot, t):
    if shot < 2: return dict(puffs=[dict(shape='ball', at=(5.2 + 3.4 * u, 17.5 - 1.5 * u + 3 * u * u, 6 + 13 * u), size=(.5 + 2.6 * u,) * 3, density=.42 * (1 - u) ** 1.4 * S_(0, .12, u), scale=.8 + 2.2 * u, cover=(-.02, .55), drift=(.5, .2, 1.6), color=(.86, .85, .84), shade=.4, seed=i) for i in range(8) for u in [(t * .16 + i / 8) % 1]], sun=dict(az=SUN_A[0], el=SUN_A[1], color=(1.0, .74, .46)), sky=(.14, .16, .19))
    if shot == 2: return dict(puffs=[dict(shape='mist', at=(0, 0, .0), size=(95, 95, 1.0), density=.30, scale=5.5, cover=(-.05, .60), drift=(.5, .25, 0), color=(.55, .66, .74), shade=.3, seed=4)], sun=dict(az=70, el=58, color=(.018, .024, .030)), sky=(.016, .020, .025), lights=[dict(at=(0, 0, .7), color=(.10, .010, .003), radius=.8)])


GRADES = {0: dict(exposure=1.45, saturation=1.06, shadows=(0, .0020, .0030)), 1: dict(exposure=lambda t: 1.45 - .35 * S_(30 / F, 50 / F, t), saturation=1.06, shadows=(0, .0020, .0030)),
          2: dict(exposure=1.65, saturation=.80, shadows=(.0, .0022, .0046), contrast=.16, vignette=.36), 3: dict(exposure=lambda t: 1.05 + 1.25 * dusk(t), saturation=.95, shadows=lambda t: (0, .002 + .0015 * dusk(t), .003 + .005 * dusk(t)), vignette=.20)}
