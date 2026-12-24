"""Mesh generators for Troy, the horse, the ships and the crowd (numpy, no Blender dependency)."""
import math
import numpy as np


class Mesh:
    """Accumulates quads/tris with a material slot per face."""

    def __init__(self):
        self.v, self.f, self.m, self.n = [], [], [], 0

    def add(self, v, f, mat=0):
        v = np.asarray(v, float).reshape(-1, 3)
        self.v.append(v)
        for q in f:
            self.f.append(tuple(int(i) + self.n for i in q))
            self.m.append(mat)
        self.n += len(v)
        return self

    def box(self, c, s, mat=0, rot=0.0, taper=0.0, tilt=None):
        x, y, z = np.array(s) / 2
        k = 1 - taper
        v = np.array([[-x, -y, -z], [x, -y, -z], [x, y, -z], [-x, y, -z], [-x * k, -y * k, z], [x * k, -y * k, z], [x * k, y * k, z], [-x * k, y * k, z]])
        if tilt is not None:
            v = v @ rotm(*tilt).T
        a, b = math.cos(rot), math.sin(rot)
        v = np.stack([v[:, 0] * a - v[:, 1] * b, v[:, 0] * b + v[:, 1] * a, v[:, 2]], 1) + np.array(c)
        return self.add(v, [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], mat)

    def tube(self, pts, r, n=6, mat=0, cap=True):
        pts = np.asarray(pts, float)
        r = np.broadcast_to(r, len(pts))
        V = []
        for i, p in enumerate(pts):
            d = pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]
            d = d / (np.linalg.norm(d) + 1e-9)
            a = np.cross(d, [0, 0, 1.0] if abs(d[2]) < .9 else [1.0, 0, 0])
            a /= np.linalg.norm(a)
            b = np.cross(d, a)
            for k in range(n):
                t = 2 * math.pi * k / n
                V.append(p + r[i] * (math.cos(t) * a + math.sin(t) * b))
        F = [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k) for i in range(len(pts) - 1) for k in range(n)]
        if cap:
            F += [tuple(range(n))[::-1], tuple((len(pts) - 1) * n + k for k in range(n))]
        return self.add(V, F, mat)

    def merge(self, o, M=None, t=(0, 0, 0)):
        v = np.concatenate(o.v)
        if M is not None:
            v = v @ np.asarray(M).T
        v = v + np.asarray(t)
        self.v.append(v)
        self.f += [tuple(i + self.n for i in q) for q in o.f]
        self.m += o.m
        self.n += len(v)
        return self

    def verts(self):
        return np.concatenate(self.v)


def rotm(rx, ry, rz):
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    return np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])


# material slots for buildings
WALL, ROOF, WOOD, CLOTH, CLAY, CHAR, EMBER = range(7)


def jar(m, x, y, z, s=1.0):
    h = np.array([0, .12, .45, .8, .95, 1.05]) * s
    r = np.array([.16, .3, .42, .3, .16, .2]) * s
    m.tube(np.stack([np.full(6, x), np.full(6, y), z + h], 1), r, 7, CLAY)


def shell(m, w, d, h, t=.42, floor=None, roofmat=ROOF, parapet=.55, rng=None, broken=False):
    """Four walls with a parapet and a sunken flat roof."""
    for sx, sy, lx, ly in [(0, -1, w, t), (0, 1, w, t), (-1, 0, t, d - 2 * t), (1, 0, t, d - 2 * t)]:
        L = max(lx, ly)
        if broken:
            n = max(3, int(L / 1.3))
            e = np.linspace(-L / 2, L / 2, n + 1)
            hh = h * np.clip(.62 + .4 * np.cumsum(rng.normal(0, .42, n)) / math.sqrt(n), .25, 1.08)
            for i in range(n):
                c, l = (e[i] + e[i + 1]) / 2, e[i + 1] - e[i] + .02
                p = (c, sy * (d / 2 - t / 2)) if lx > ly else (sx * (w / 2 - t / 2), c)
                m.box((*p, hh[i] / 2 - 1), (l if lx > ly else t, t if lx > ly else l, hh[i] + 2), WALL if rng.random() < .6 else CHAR)
        else:
            m.box((sx * (w / 2 - t / 2), sy * (d / 2 - t / 2), (h + parapet) / 2 - 1), (lx, ly, h + parapet + 2), WALL)
    if not broken:
        m.box((0, 0, h - .15), (w - 2 * t + .02, d - 2 * t + .02, .3), roofmat)


def house(rng, burnt=False, big=1.0):
    m = Mesh()
    w, d, h = rng.uniform(7.5, 12) * big, rng.uniform(6, 9.5) * big, rng.uniform(3.4, 5.2)
    if burnt:
        shell(m, w, d, h, rng=rng, broken=True)
        m.box((0, 0, .15), (w - .8, d - .8, .3), EMBER)
        for _ in range(rng.integers(8, 13)):      # fallen charred beams
            a, L = rng.uniform(0, math.pi), rng.uniform(3, min(w, d))
            m.box((rng.uniform(-w / 3.2, w / 3.2), rng.uniform(-d / 3.2, d / 3.2), rng.uniform(.6, h * .75)), (L, .28, .3), CHAR if rng.random() < .75 else EMBER, tilt=(0, rng.uniform(-.5, .5), a))
        for _ in range(10):
            m.box((rng.uniform(-w / 2.4, w / 2.4), rng.uniform(-d / 2.4, d / 2.4), .4), rng.uniform(.4, 1.5, 3) * (1, 1, .6), CHAR if rng.random() < .6 else WALL, rot=rng.uniform(0, 3))
        return m
    shell(m, w, d, h)
    for x in np.arange(-w / 2 + .7, w / 2 - .4, 1.05):     # projecting roof beams
        m.box((x, 0, h - .45), (.2, d + rng.uniform(.7, 1.0), .2), WOOD)
    if rng.random() < .55:                             # upper room
        uw, ud, uh = w * rng.uniform(.38, .55), d * rng.uniform(.5, .85), rng.uniform(2.3, 2.9)
        u = Mesh()
        shell(u, uw, ud, uh, parapet=.35)
        for x in np.arange(-uw / 2 + .5, uw / 2 - .2, .95):
            u.box((x, 0, uh - .35), (.17, ud + .8, .17), WOOD)
        m.merge(u, t=((w - uw) / 2 * rng.choice([-1, 1]), (d - ud) / 2 * rng.choice([-1, 1]), h))
    else:                                              # hatch and ladder
        x, y = rng.uniform(-w / 4, w / 4), rng.uniform(-d / 4, d / 4)
        m.box((x, y, h + .06), (1.3, 1.3, .12), CHAR)
        for s in (-.3, .3):
            m.box((x + s, y + .9, h + .4), (.08, 2.6, .08), WOOD, tilt=(.5, 0, 0))
        for k in range(5):
            m.box((x, y + .1 + k * .42, h + .02 + k * .2), (.7, .07, .07), WOOD)
    for _ in range(rng.integers(1, 6)):
        jar(m, rng.uniform(-w / 2.6, w / 2.6), rng.uniform(-d / 2.6, d / 2.6), h, rng.uniform(.7, 1.15))
    for _ in range(rng.integers(3, 8)):                # mats, bundles and stacked timber
        x, y, a = rng.uniform(-w / 2.8, w / 2.8), rng.uniform(-d / 2.8, d / 2.8), rng.uniform(0, 3.1)
        k = rng.random()
        if k < .45:
            m.box((x, y, h + .04), (rng.uniform(1.1, 2.4), rng.uniform(.7, 1.4), .07), CLOTH, rot=a)
        elif k < .75:
            for q in range(5):
                m.box((x + q * .22 * math.cos(a + 1.57), y + q * .22 * math.sin(a + 1.57), h + .1), (rng.uniform(1.6, 2.8), .16, .16), WOOD, rot=a + rng.normal(0, .05))
        else:
            m.box((x, y, h + .3), (rng.uniform(.6, 1.2), rng.uniform(.5, .9), .6), WOOD, rot=a)
    if rng.random() < .4:                              # awning on poles
        aw, ad = rng.uniform(2.4, 4), rng.uniform(2, 3)
        x, y = rng.uniform(-w / 5, w / 5), rng.uniform(-d / 5, d / 5)
        g = 7
        U, V = np.meshgrid(np.linspace(-.5, .5, g), np.linspace(-.5, .5, g))
        Z = h + 1.9 - .5 * (1 - 4 * U ** 2) * (1 - 4 * V ** 2) + .05 * np.sin(U * 25)
        m.add(np.stack([x + U * aw, y + V * ad, Z], -1).reshape(-1, 3), [(j * g + i, j * g + i + 1, (j + 1) * g + i + 1, (j + 1) * g + i) for j in range(g - 1) for i in range(g - 1)], CLOTH)
        for a in (-.5, .5):
            for b in (-.5, .5):
                m.box((x + a * aw, y + b * ad, h + .95), (.09, .09, 1.95), WOOD)
    if rng.random() < .5:                              # walled yard with lean-to and clutter
        yw, yd = w * rng.uniform(.7, 1), rng.uniform(4, 6.5)
        s = rng.choice([-1, 1])
        for cx, cy, lx, ly in [(-yw / 2, 0, .35, yd), (yw / 2, 0, .35, yd), (0, yd / 2 * s, yw + .35, .35)]:
            m.box((cx, s * (d / 2 + yd / 2) + cy, .3), (lx, ly, 3.4), WALL)
        m.box((-yw / 4, s * (d / 2 + yd * .8), 2.0), (yw / 2.2, yd * .36, .14), WOOD, tilt=(.12, 0, 0))
        for _ in range(3):
            jar(m, rng.uniform(-yw / 2.5, yw / 2.5), s * (d / 2 + rng.uniform(.8, yd - .8)), 0, rng.uniform(.8, 1.3))
    m.box((rng.uniform(-w / 4, w / 4), -d / 2 - .02, .95), (1.15, .1, 2.1), CHAR)
    return m


def debris(rng):
    """A few metres of rubble: broken timber, mud brick, pots and cloth."""
    m = Mesh()
    for _ in range(rng.integers(12, 24)):
        x, y = rng.normal(0, 1.7, 2)
        k = rng.random()
        if k < .42:
            m.box((x, y, rng.uniform(.05, .35)), (rng.uniform(.9, 3.2), rng.uniform(.1, .26), .14), WOOD if rng.random() < .5 else CHAR, tilt=(0, rng.uniform(-.2, .2), rng.uniform(0, 3.1)))
        elif k < .84:
            m.box((x, y, .12), rng.uniform(.25, .85, 3) * (1, 1, .7), WALL, tilt=tuple(rng.uniform(-.4, .4, 2)) + (rng.uniform(0, 3),))
        elif k < .93:
            jar(m, x, y, 0, rng.uniform(.6, 1.0))
        else:
            m.box((x, y, .06), (rng.uniform(.8, 1.8), rng.uniform(.5, 1.1), .08), CLOTH, rot=rng.uniform(0, 3))
    return m


def megaron(rng, w=16, d=34, h=8.5, burnt=False):
    """Palace hall: long hall, columned porch, stepped plinth, light well."""
    m = Mesh()
    m.box((0, 0, -.4), (w + 5, d + 9, 2.2), WALL)
    b = Mesh()
    shell(b, w, d, h, t=1.0, parapet=.9, rng=rng, broken=burnt)
    m.merge(b, t=(0, -2, .7))
    if burnt:
        m.box((0, -2, .8), (w - 2, d - 2, .3), EMBER)
        for k in range(26):
            m.box((rng.uniform(-w / 3, w / 3), -2 + rng.uniform(-d / 2.4, d / 2.4), rng.uniform(1.5, h * .8)), (rng.uniform(6, w), .5, .5), CHAR if k % 4 else EMBER, tilt=(0, rng.uniform(-.45, .45), rng.uniform(-.8, .8)))
        for y in np.arange(-d / 2 + 3, d / 2 - 4, 4.2):      # beams still in place
            if rng.random() < .55:
                m.box((0, y - 2, h + .3), (w, .55, .55), CHAR)
    else:
        for y in np.arange(-d / 2 + .8, d / 2 - .6, 1.5):
            m.box((0, y - 2, h + .1), (w + 1.4, .34, .34), WOOD)
        m.box((0, -4, h + 1.5), (5, 5, 1.6), WALL)
        m.box((0, -4, h + 2.35), (3.4, 3.4, .12), CHAR)
    y = d / 2 + .8
    for x in (-w / 2 + 1.2, -w / 6, w / 6, w / 2 - 1.2):
        m.tube([(x, y, .7), (x, y, 1.1), (x, y, h - .6), (x, y, h - .2), (x, y, h + .2)], [.95, .62, .78, 1.1, 1.1], 12, CLOTH)
    m.box((0, y, h + .55), (w + .8, 2.6, .8), WALL)
    return m


def citadel_wall(ground, rx=101, ry=90, n=34, seed=3):
    """Sloped limestone wall with offsets, mud-brick breastwork, crenellations and towers. Slots: 0 stone, 1 brick, 2 walk, 3 wood."""
    rng = np.random.default_rng(seed)
    m = Mesh()
    a = np.linspace(0, 2 * math.pi, n, endpoint=False) + rng.normal(0, .02, n)
    r = 1 + rng.normal(0, .015, n)
    P = np.stack([rx * r * np.cos(a), ry * r * np.sin(a)], 1)
    gates = {int(n * .25) - 1, int(n * .75)}
    for i in range(n):
        p, q = P[i], P[(i + 1) % n]
        L = np.linalg.norm(q - p)
        d = (q - p) / L
        nrm = np.array([d[1], -d[0]])                     # outward
        ang = math.atan2(d[1], d[0])
        off = nrm * (.9 if i % 2 else 0)
        c = (p + q) / 2 + off
        gz = float(min(ground(*(p + nrm * 6)), ground(*(q + nrm * 6)), ground(*c)))
        top = float(ground(*c)) + 8.0
        segs = [(-L / 2 - .6, L / 2 + .6)]
        if i in gates:
            segs = [(-L / 2 - .6, -2.8), (2.8, L / 2 + .6)]
            m.box((*c, top - 1.6), (5.8, 5.2, 1.6), 3, rot=ang)
        for s0, s1 in segs:
            l, mid = s1 - s0, (s0 + s1) / 2
            cc = c + d * mid
            # battered stone base as a custom prism
            hw0, hw1 = 4.6, 2.7
            prof = [(-2.6, gz - 3), (hw0, gz - 3), (hw1, top - 2.2), (-2.6, top - 2.2)]
            V = [(*(cc + d * e * l / 2 + nrm * o), z) for e in (-1, 1) for o, z in prof]
            m.add(V, [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)], 0)
            m.box((*(cc + nrm * 0), top - 1.1), (l, 5.0, 2.2), 1, rot=ang)
            m.box((*(cc + nrm * 0), top + .06), (l, 3.9, .12), 2, rot=ang)
            m.box((*(cc + nrm * 2.2), top + .5), (l, .65, 1.0), 1, rot=ang)
            m.box((*(cc - nrm * 2.25), top + .3), (l, .5, .6), 1, rot=ang)
            for x in np.arange(-l / 2 + .7, l / 2 - .4, 1.9):
                if rng.random() < .93:
                    m.box((*(cc + d * x + nrm * 2.2), top + 1.5), (1.05, .65, 1.1), 1, rot=ang)
        if i % 3 == 0 or i in gates or (i - 1) in gates:      # tower at p
            z = top + 5.5
            s = rng.uniform(9.5, 11.5)
            tc = p + nrm * 2.4
            m.box((*tc, (gz - 3 + z - 3) / 2), (s + 2.2, s + 2.2, z - gz), 0, rot=ang, taper=.13)
            m.box((*tc, z - 1.2), (s, s, 3.6), 1, rot=ang)
            m.box((*tc, z + .65), (s - 1.3, s - 1.3, .14), 2, rot=ang)
            R = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
            for k in range(4):
                for e in np.arange(-s / 2 + .5, s / 2, 1.75):
                    o = np.array([[e, -s / 2 + .33], [e, s / 2 - .33], [-s / 2 + .33, e], [s / 2 - .33, e]][k])
                    m.box((*(tc + R @ o), z + 1.35), (1.0 if k < 2 else .65, .65 if k < 2 else 1.0, 1.5), 1, rot=ang)
            m.box((*(tc + R @ np.array([1.5, 1.2])), z + .8), (1.6, 1.6, .2), 3, rot=ang)
    return m


def horse():
    """Trojan horse as a smooth-union SDF, meshed with marching cubes. Faces +X, stands on a wheeled sledge."""
    h = .17
    x, y, z = np.arange(-11.5, 14, h), np.arange(-4.6, 4.6, h), np.arange(1.2, 23.5, h)
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    P = np.stack([X, Y, Z], -1).astype(np.float32)

    def cap(a, b, ra, rb, sq=1.0):
        a, b = np.array(a, np.float32), np.array(b, np.float32)
        q = P - a
        q2 = q.copy()
        ab = b - a
        t = np.clip((q2 @ ab) / (ab @ ab), 0, 1)
        e = q2 - t[..., None] * ab
        e[..., 1] *= sq
        return np.sqrt((e ** 2).sum(-1)) - (ra + (rb - ra) * t)

    def su(a, b, k):
        t = np.clip(.5 + .5 * (b - a) / k, 0, 1)
        return b + (a - b) * t - k * t * (1 - t)
    D = cap((-5.2, 0, 11.2), (4.2, 0, 11.4), 3.2, 3.1)                     # barrel
    D = su(D, cap((-6.2, 0, 11.6), (-5.4, 0, 11.2), 3.2, 3.2), 1.2)          # croup
    D = su(D, cap((4.6, 0, 11.6), (5.4, 0, 12.2), 3.0, 2.7), 1.2)            # chest
    D = su(D, cap((5.0, 0, 13.0), (8.6, 0, 18.8), 2.75, 1.55, 1.25), 1.3)     # neck
    D = su(D, cap((8.4, 0, 19.5), (9.8, 0, 18.8), 1.7, 1.55, 1.15), .8)       # skull
    D = su(D, cap((9.6, 0, 18.8), (12.4, 0, 16.4), 1.35, .82, 1.1), .7)       # muzzle
    for s in (-1, 1):
        D = su(D, cap((7.9, s * .8, 20.6), (7.7, s * 1.0, 22.4), .55, .12), .25)          # ears
        D = su(D, cap((4.8, s * 1.7, 10.5), (5.3, s * 1.75, 6.3), 1.35, .85), .9)     # fore legs, one step ahead of the other
        D = su(D, cap((5.3, s * 1.75, 6.3), (5.0 + s * .7, s * 1.75, 2.2), .85, .68), .4)
        D = su(D, cap((-6.0, s * 1.8, 11.0), (-5.4, s * 1.85, 6.8), 2.0, 1.0), .9)    # hind legs
        D = su(D, cap((-5.4, s * 1.85, 6.8), (-7.1, s * 1.85, 5.0), 1.0, .78), .4)
        D = su(D, cap((-7.1, s * 1.85, 5.0), (-6.6 + s * .5, s * 1.85, 2.2), .78, .7), .3)
        for hx in (5.0 + s * .7, -6.6 + s * .5):
            D = np.minimum(D, cap((hx, s * 1.8, 2.0), (hx + .25, s * 1.8, 1.7), .95, 1.05))
    D = su(D, cap((-9.0, 0, 12.6), (-10.6, 0, 8.0), .75, .95), .6)             # tail
    D = su(D, cap((-10.6, 0, 8.0), (-10.1, 0, 4.2), .95, .25), .4)
    # crest: thin slab behind the neck, toothed like a helmet plume
    u = (X - 3.0) * .53 + (Z - 13.6) * .85
    w = -(X - 3.0) * .85 + (Z - 13.6) * .53
    tooth = .35 * np.abs(((u * .9) % 1) - .5)
    D = np.minimum(D, np.maximum.reduce([np.abs(Y) - .42, np.abs(w - 1.9 + .06 * (u - 4) ** 2) - 1.5 + tooth, np.abs(u - 4.1) - 4.9]))
    import openvdb                                    # ships with Blender
    g = openvdb.FloatGrid(4 * h)
    g.copyFromArray(np.clip(D, -4 * h, 4 * h).astype(np.float32))
    v, f = g.convertToQuads(0.0)
    v = v * h + np.array([x[0], y[0], z[0]])
    f = f[:, ::-1]
    m = Mesh()
    m.add(v, f[:, ::-1], 0)
    for yy in np.arange(-3.6, 3.7, .72):
        m.box((-.4, yy, 1.25), (21, .66, .34), 1)
    for xx in np.arange(-9.5, 9.6, 3.1):
        m.box((xx, 0, .95), (.6, 8.2, .5), 1)
    for xx in (-7.5, -.4, 6.7):
        m.tube([(xx, -5.1, .9), (xx, 5.1, .9)], .22, 8, 1)
        for s in (-1, 1):
            m.tube([(xx, s * 4.4, 1.0), (xx, s * 4.95, 1.0)], 1.35, 20, 1)
            m.tube([(xx, s * 4.95, 1.0), (xx, s * 5.1, 1.0)], .4, 10, 2)
    for xx in np.arange(-6.5, 5.5, 2.4):               # iron bands around the barrel
        t = np.linspace(0, 2 * math.pi, 29)
        m.tube(np.stack([np.full(29, xx), 3.2 * np.cos(t), 11.3 + 3.22 * np.sin(t)], 1), .10, 5, 2, cap=False)
    return m


# ship slots: 0 hull, 1 deck, 2 trim, 3 sail, 4 rope/mast, 5 shield, 6 eye, 7 clay, 8 flame
def half_beam(l):
    u = np.clip(np.abs(l) / 14.0, 0, 1)
    return 2.05 * (1 - u ** 2.6) ** .8


def sheer(l):
    u = l / 14.0
    return 1.45 + 1.0 * np.clip(u, 0, 1) ** 4 + 1.5 * np.clip(-u, 0, 1) ** 4


def ship(rng, flagship=False, sail=True, wreck=False):
    m = Mesh()
    L = np.linspace(-14, 14, 57)
    prof = [(0, -1.0), (.42, -.85), (.78, -.35), (.95, .4), (1.0, 1.0)]
    n = len(prof)
    V, F = [], []
    for l in L:
        b, s = max(half_beam(l), .10), sheer(l)
        for side in (-1, 1):
            for w, z in prof:
                zz = -1.0 + (z + 1.0) / 2.0 * (s + 1.0)
                zz = zz + (1 - w) * 0 + (.9 * max(0, abs(l) / 14 - .82) / .18 if w < .5 else 0)
                V.append((side * w * b, l, zz))
    k = 2 * n
    for i in range(len(L) - 1):
        for sd in range(2):
            for j in range(n - 1):
                a = i * k + sd * n + j
                q = (a, a + 1, a + k + 1, a + k)
                F.append(q if sd == 0 else q[::-1])
    m.add(V, F, 0)
    # inner skin, deck, gunwale
    for side in (-1, 1):
        G = np.stack([side * (half_beam(L) + .02), L, sheer(L) + .05], 1)
        m.tube(G, .13, 6, 2)
        I = np.concatenate([np.stack([side * np.maximum(half_beam(L) - .16, .02), L, sheer(L)], 1), np.stack([side * np.maximum(half_beam(L) - .3, .02), L, np.full(len(L), .3)], 1)])
        q = [(i, i + 1, i + 1 + len(L), i + len(L)) for i in range(len(L) - 1)]
        m.add(I, q if side > 0 else [a[::-1] for a in q], 0)
    D = np.concatenate([np.stack([s * np.maximum(half_beam(L) - .2, .02), L, np.full(len(L), .32)], 1) for s in (-1, 1)])
    m.add(D, [(i, i + len(L), i + len(L) + 1, i + 1) for i in range(len(L) - 1)], 1)
    for l in np.arange(-10, 11.2, .93):
        w = half_beam(l)
        m.box((0, l, .95), (2 * w - .3, .3, .1), 1)
    m.box((0, 0, 1.02), (.75, 20.5, .1), 1)
    for a, b, z in [(8.8, 13.3, .02), (-13.4, -9.2, .1)]:        # fore and stern decks
        l = np.linspace(a, b, 9)
        w = np.maximum(half_beam(l) - .05, .05)
        zz = sheer(l) - .12 + z
        m.add(np.concatenate([np.stack([-w, l, zz], 1), np.stack([w, l, zz], 1)]), [(i, i + 9, i + 10, i + 1) for i in range(8)], 1)
    t = np.linspace(0, 1, 12)
    m.tube(np.stack([0 * t, -13.6 - 2.3 * np.sin(t * 2.1) + 2.6 * t ** 3, 1.9 + 4.9 * t], 1), .34 - .2 * t, 8, 0)      # curved sternpost
    for a in (-.35, 0, .35):
        m.tube(np.stack([a * t, -13.6 - 2.3 * np.sin(2.1) + 2.6 + 1.6 * t, 6.8 + .7 * np.sin(t * 2.4)], 1), .10 - .05 * t, 5, 2)
    m.tube(np.stack([0 * t, 13.6 + 1.5 * np.sin(t * 1.9), 1.3 + 2.9 * t], 1), .32 - .16 * t, 8, 0)
    m.tube([(0, 13.2, -.2), (0, 15.6, 0), (0, 16.3, .1)], [.4, .25, .08], 8, 0)
    for s in (-1, 1):
        x = half_beam(11.2) * .96
        m.tube([(s * (x - .1), 11.2, 1.25), (s * (x + .1), 11.35, 1.27)], .42, 14, 6)
        m.tube([(s * (x + .1), 11.35, 1.27), (s * (x + .16), 11.4, 1.28)], .2, 10, 0)
    cols = rng.permutation(np.arange(20))
    for i, l in enumerate(np.arange(-8.7, 8.9, 1.86)):
        for s in (-1, 1):
            x = half_beam(l) + .1
            m.tube([(s * x, l, 1.55), (s * (x + .05), l, 1.62), (s * (x + .16), l, 1.72)], [.5, .47, .05], 12, 5)
    for _ in range(9):
        jar(m, rng.uniform(-.9, .9), rng.uniform(-8, 8), .35, .8)
        m.m[-len(range(5 * 7 + 2)):] = [7] * (5 * 7 + 2)
    m.box((.2, -7.6, .9), (1.4, 1.9, 1.0), 4)
    m.tube([(0, -12.4, 2.3), (0, -12.4, 4.1)], .06, 5, 4)
    m.tube([(0, -12.4, 4.05), (0, -12.4, 4.25), (0, -12.4, 4.5), (0, -12.4, 4.95)], [.14, .3, .24, .02], 8, 8)      # stern fire basket
    for s in (-1, 1):                                     # steering oars
        m.tube([(s * 1.1, -11.0, 2.7), (s * 2.3, -12.6, .2), (s * 2.5, -12.9, -.6)], [.07, .08, .1], 5, 4)
    if not sail:
        return m
    ml = 1.0
    m.tube([(0, ml, .3), (0, ml, 11.4)], [.21, .11], 8, 4)
    ys = 10.0
    m.tube([(-5.9, ml + .25, ys - .25), (0, ml + .3, ys + .12), (5.9, ml + .25, ys - .25)], [.07, .14, .07], 6, 4)
    gu, gv = 33, 25
    U, Vv = np.meshgrid(np.linspace(-1, 1, gu), np.linspace(0, 1, gv))
    wid = 5.6 - .5 * Vv ** 2
    bel = np.sin(np.pi * np.clip(Vv * .93 + .05, 0, 1)) ** .8 * (1 - np.abs(U) ** 2.4)
    X = U * wid * (1 - .05 * bel)
    Yy = ml + .35 + 2.9 * bel + .10 * np.sin(U * 17 + Vv * 2) * (1 - Vv * .5) + .5 * Vv
    Z = ys - .1 - .25 * np.abs(U) ** 2 - Vv * 7.3 + .9 * (1 - np.abs(U) ** 2) * Vv ** 3
    m.add(np.stack([X, Yy, Z], -1).reshape(-1, 3), [(j * gu + i, j * gu + i + 1, (j + 1) * gu + i + 1, (j + 1) * gu + i) for j in range(gv - 1) for i in range(gu - 1)], 3)
    R = lambda a, b, r=.045: m.tube([a, tuple((np.array(a) + b) / 2 - np.array([0, 0, .12])), b], r, 4, 4)
    R((0, ml, 11.2), (0, 13.2, 2.6)); R((0, ml, 11.2), (0, -12.8, 3.4))
    for s in (-1, 1):
        R((s * 5.8, ml + .25, ys - .25), (s * 1.3, -11, 2.4)); R((s * 5.0, ml + 1.0, 2.8), (s * 1.6, -8.5, 1.5))
        for l in (-2.5, -.6, 3.2):
            R((0, ml, 10.6), (s * half_beam(l), l, 1.5), .035)
        R((0, ml, 11.2), (s * 5.4, ml + .28, ys - .2), .035)
    return m


def oars(phase, side_n=22):
    """44 oars posed for a stroke phase in [0, 1). Returns (verts, faces)."""
    a = 2 * math.pi * phase
    sweep, lift = .52 * math.cos(a), max(0.0, -math.sin(a)) * .24
    V, F = [], []
    for s in (-1, 1):
        for i in range(side_n):
            l = -9.6 + i * .93
            piv = np.array([s * (half_beam(l) + .05), l, 1.42])
            d = np.array([s * math.cos(sweep), math.sin(sweep), -.36 + lift * 1.6])
            d /= np.linalg.norm(d)
            up = np.array([0, 0, 1.0])
            e = np.cross(d, up)
            e /= np.linalg.norm(e)
            f = np.cross(e, d)
            for t, w, h in [(-1.5, .05, .05), (2.7, .045, .045), (2.75, .15, .03), (4.1, .13, .02)]:
                p = piv + d * t
                V += [p + e * w + f * h, p - e * w + f * h, p - e * w - f * h, p + e * w - f * h]
            b = (len(V) - 16)
            for k in range(3):
                for q in range(4):
                    F.append((b + k * 4 + q, b + k * 4 + (q + 1) % 4, b + k * 4 + 4 + (q + 1) % 4, b + k * 4 + 4 + q))
    return np.array(V), F


def figure(m, x, y, z, rng, seated=False, s=1.0, mat=(0, 1), rot=0.0, stride=.0):
    """Small human: tunic, limbs, head. mat = (cloth, skin)."""
    g = Mesh()
    hip = .52 if seated else .92
    g.tube([(0, 0, hip - .12), (0, 0, hip + .3), (0, 0, hip + .56), (0, 0, hip + .64)], [.2, .19, .23, .09], 7, mat[0])
    g.tube([(0, 0, hip + .64), (0, .01, hip + .74), (0, .02, hip + .88), (0, .02, hip + .97)], [.07, .11, .115, .04], 7, mat[1])
    for sd in (-1, 1):
        if seated:
            g.tube([(sd * .11, 0, hip - .05), (sd * .13, -.45, hip - .02), (sd * .13, -.5, .05)], .075, 5, mat[1])
            g.tube([(sd * .22, 0, hip + .52), (sd * .2, -.32, hip + .32), (sd * .1, -.55, hip + .38)], .055, 5, mat[1])
        else:
            g.tube([(sd * .1, 0, hip), (sd * .11, sd * stride * .5, hip * .5), (sd * .11, sd * stride, .04)], .08, 5, mat[1])
            g.tube([(sd * .24, 0, hip + .53), (sd * .3, -sd * stride * .5, hip + .28), (sd * .27, -sd * stride * .7 + .12, hip + .1)], .055, 5, mat[1])
    m.merge(g, rotm(0, 0, rot) * s, (x, y, z))


def crew(rng):
    m = Mesh()
    for s in (-1, 1):
        for i in range(22):
            l = -9.6 + i * .93
            figure(m, s * (half_beam(l) - .85), l + 1.05 - .55, .42, rng, seated=True, rot=0)
    for x, l, r in [(0, -11.6, 0), (.7, -10.8, .5), (0, 10.6, 0), (-.5, 9.6, .3), (.1, -4, 1.0), (.05, 5.5, 2.0)]:
        figure(m, x, l, 1.55 if abs(l) > 9 else 1.07, rng, rot=r, stride=.12)
    return m


def tree(rng, kind=0):
    """Leaf-card tree: olive (0) or cypress (1). Slots 0 bark, 1 leaf."""
    m = Mesh()
    if kind == 0:
        m.tube([(0, 0, -.5), (.1, 0, .9), (.3, .1, 1.9)], [.32, .24, .16], 6, 0)
        C = rng.normal(0, 1, (7, 3)) * (1.25, 1.25, .5) + (0, 0, 3.3)
        R = rng.uniform(1.0, 1.7, 7)
        N = 850
    else:
        m.tube([(0, 0, -.5), (0, 0, 3)], [.22, .15], 6, 0)
        C = np.stack([np.zeros(9), np.zeros(9), np.linspace(1.2, 8.6, 9)], 1)
        R = np.array([.8, 1.05, 1.12, 1.08, .98, .84, .68, .5, .3])
        N = 800
    k = rng.integers(0, len(C), N)
    d = rng.normal(0, 1, (N, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    p = C[k] + d * (R[k] * rng.uniform(.6, 1.08, N))[:, None] * (1, 1, .8)
    a = rng.normal(0, 1, (N, 3)); a /= np.linalg.norm(a, axis=1)[:, None]
    b = np.cross(a, d + rng.normal(0, .5, (N, 3))); b /= np.linalg.norm(b, axis=1)[:, None]
    s = rng.uniform(.14, .30, N)[:, None]
    V = np.stack([p - a * s, p + b * s * .55, p + a * s, p - b * s * .55], 1).reshape(-1, 3)
    m.add(V, [(4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3) for i in range(N)], 1)
    return m


def rock(rng):
    import bmesh
    p = rng.normal(0, 1, (60, 3))
    p /= np.linalg.norm(p, axis=1)[:, None]
    p *= rng.uniform(.72, 1.05, 60)[:, None] * (1.25, 1.0, .7)
    b = bmesh.new()
    vs = [b.verts.new(q) for q in p]
    b.verts.index_update()
    F = [tuple(v.index for v in f.verts) for f in bmesh.ops.convex_hull(b, input=vs)['geom'] if isinstance(f, bmesh.types.BMFace)]
    b.free()
    F = [f if np.dot(np.cross(p[f[1]] - p[f[0]], p[f[2]] - p[f[0]]), p[list(f)].mean(0)) > 0 else f[::-1] for f in F]
    return Mesh().add(p, F, 0)
