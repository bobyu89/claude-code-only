"""Giants (P3) and the Cyclops' face with the stake and its five bearers (shot 2B).   import props_beings as B   (numpy only at the top)

    g = B.giant(K, c, pose, h=55, at=(0, -3, 25), broad=1.3)  pose: stand, up, lift, fling, reach, heave, stoop, throw, crouch, a mix {'up': .7, 'stoop': .3}, or a function of t that returns one of them
    e = B.cyclops(K, c)                                       everything of shot 2B; eye at the origin, face up, forehead towards +Y; frames are film/BIBLE.md's 88-159
    The segment adds: K.sky(strength=.05), GRADES = {n: dict(exposure=B.exposure)}, volumes -> B.air(t), sparks -> B.embers(n), FADES to white from f156.5 to f159.5
"""
import math
import numpy as np
import cam
from cam import smooth as ss
from land import noise

F0 = 88                                                       # first frame of shot 2B in its segment
R, RI, W = 1.6, .60, 1.28                                     # eyeball, iris, half width of the opening (metres)
HEARTH, TIP = (-15.0, -4.0, 0.0), 'tip'


# ------------------------------------------------------------------ timing of 2B, in frames of the segment
def key(f, *k):
    """Smooth interpolation through (frame, value) pairs."""
    a = np.array(k, float); i = int(np.clip(np.searchsorted(a[:, 0], f) - 1, 0, len(a) - 2)); u = float(ss(a[i, 0], a[i + 1, 0], f))
    return a[i, 1] * (1 - u) + a[i + 1, 1] * u


def opened(f): return key(f, (144.6, 0), (146.4, .11), (147.3, .13), (151.2, .95), (152.6, 1.04), (155, 1.0), (159, .94))
def pupil(f): return key(f, (147, .33), (148.6, .32), (150, .27), (153.5, .165), (159, .15)) + .004 * math.sin(f * 1.7)
def gaze(f): return key(f, (148, 5.0), (150, -3.0), (153, -6.5), (159, -8.0)), key(f, (148, 9.0), (150, 1.0), (153, .5))      # degrees to the right, up
def breath(f): return .175 * (1 - math.cos((f - 101.6) / 52.8 * 2 * math.pi))                                               # one per 2.2 s, top at f128


# ------------------------------------------------------------------ skin relief
def worley(n, k, seed, jit=.9):
    """Tiling cell noise: distances to the nearest and second nearest point, and the number of the nearest."""
    r = np.random.default_rng(seed); p = r.uniform(.5 - jit / 2, .5 + jit / 2, (k, k, 2)).astype(np.float32); u = (np.arange(n, dtype=np.float32) + .5) / n * k
    X, Y = np.meshgrid(u, u); return _worley(X, Y, k, p)


def _worley(X, Y, k, p):
    i, j = np.floor(X).astype(int), np.floor(Y).astype(int); a = np.full(X.shape, 9., np.float32); b = a.copy(); c = np.zeros(X.shape, int)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            q = p[(j + dj) % k, (i + di) % k]; d = np.hypot(X - i - di - q[..., 0], Y - j - dj - q[..., 1]); m = d < a
            b = np.where(m, a, np.minimum(b, d)); c = np.where(m, (j + dj) % k * k + (i + di) % k, c); a = np.minimum(a, d)
    return a, b, c


def skin_tile(n=1024, seed=4):
    """Tiling close-up of skin: plates between fine furrows, finer creases, pores. Returns height, pores (0..1)."""
    x = (np.arange(n) + .5) / n * 2 * math.pi; X, Y = np.meshgrid(x, x); r = np.random.default_rng(seed); w = np.zeros((2, n, n), np.float32)
    for _ in range(26): a, b = r.integers(-6, 7, 2); w[r.integers(0, 2)] += np.sin(a * X + b * Y + r.uniform(0, 6.3)) * .35 / (1 + math.hypot(a, b))
    u = np.stack([X, Y]) / (2 * math.pi)

    def plates(k, sx, wd, sd, wp):
        p = np.random.default_rng(sd).uniform(.08, .92, (k, k, 2)).astype(np.float32); a, b, c = _worley((u[0] * k + w[0] * k * wp).astype(np.float32), (u[1] * k + w[1] * k * wp).astype(np.float32), k, p)
        return 1 - np.exp(-((b - a) / wd) ** 1.3), a, c
    h1, a, c = plates(30, 1, .20, 1, .05); h2, *_ = plates(71, 1, .26, 2, .03); g, d, e = plates(23, 1, .3, 9, .04)
    pick = np.random.default_rng(5).random(23 * 23)[e]; pore = np.exp(-(d / (.07 + .09 * pick)) ** 2) * (pick > .35); tone = np.random.default_rng(6).random(900)[c]
    h = .52 * h1 + .28 * h2 + .16 * tone * h1 - .55 * pore
    return (h - h.min()) / (h.max() - h.min()), pore


def line(P, a, b, w, depth, bend=0.0, seed=0, wob=.05, lip=.45):
    """Wrinkle from a to b: a valley of half width w with raised shoulders. Adds to P['z']."""
    X, Y = P['x'], P['y']; a, b = np.array(a, float), np.array(b, float); d = b - a; L = math.hypot(*d); d /= L; m = L * .15 + abs(bend) + wob + 5 * w
    x0, x1, y0, y1 = min(a[0], b[0]) - m, max(a[0], b[0]) + m, min(a[1], b[1]) - m, max(a[1], b[1]) + m
    q = np.where((X > x0) & (X < x1) & (Y > y0) & (Y < y1)); x, y = X[q] - a[0], Y[q] - a[1]; u = (x * d[0] + y * d[1]) / L; v = -x * d[1] + y * d[0]
    r = np.random.default_rng(seed); v = v - bend * 4 * u * (1 - u) - wob * (np.sin(u * L * 3.1 + r.uniform(0, 6)) + .5 * np.sin(u * L * 7.7 + r.uniform(0, 6)) + .25 * np.sin(u * L * 17 + r.uniform(0, 6)))
    t = ss(-.02, .16, u) * ss(1.03, .55, u) * (.8 + .3 * np.sin(u * L * 5 + r.uniform(0, 6))); ww = w * (.55 + .45 * t)
    P['z'][q] += depth * t * (lip * np.exp(-np.abs(v / (2.6 * ww)) ** 1.6) - (1 + lip) * np.exp(-np.abs(v / ww) ** 1.25)); P['cut'][q] = np.maximum(P['cut'][q], t * min(1, depth / .05) * np.exp(-(v / ww) ** 2))


def axis(*k):
    """Coordinates whose spacing follows (position, step) pairs."""
    p, st = np.array(k, float).T; x = [p[0]]
    while x[-1] < p[-1]: x.append(x[-1] + np.interp(x[-1], p, st))
    return np.array(x)


# ------------------------------------------------------------------ the face
class face:
    """Skin of a man lying on his back, as a height field that is cut open along the lids. Rows count outwards from the lid margin in *resting* skin
    coordinates (closed eye), so pores and wrinkles travel with the skin when the lids fold."""
    K = 9                                                     # rows across the thickness of a lid

    def __init__(s, q=1.0):
        fine = .0085 * q; s.x = axis((-26, .20 * q), (-20, .12 * q), (-17.5, .07 * q), (-7, .05 * q), (-4.6, .022 * q), (-2.3, fine), (2.3, fine), (4.6, .022 * q), (8, .07 * q), (12, .12 * q), (22, .3 * q))
        o = axis((0, fine * .8), (1.9, fine), (3.2, .016 * q), (5, .035 * q), (10.5, .08 * q), (15, .2 * q)); k = s.K; e = (np.arange(k) + .5) / k * .012; s.rim = (np.arange(k) + .5) / k
        s.sd = np.concatenate([-(o[::-1] + .012), -e[::-1], e, o + .012]); s.n0 = len(o); s.X, S = np.meshgrid(s.x, s.sd); s.S = np.abs(S); s.up = S > 0
        u = np.clip(np.abs(s.x) / W, 0, 1); s.g = 1 - u ** 2                                                                        # 0 at the corners of the eye
        s.yc = (-.33 * s.g ** .8 + .05 * s.x / W * np.exp(-(s.x / 2.5) ** 2) - .05 * np.exp(-(s.x / 1.1) ** 2)).astype(np.float32)               # line of the closed eye
        s.Y = s.yc + S; s.relief(); s.base = s.F(s.X, s.Y)

    def F(s, X, Y):
        """Big forms of the face without the lids."""
        g = lambda x, y, a, b: np.exp(-((X - x) / a) ** 2 - ((Y - y) / b) ** 2)
        yb = 2.05 - .085 * X ** 2 * ss(5, 2, np.abs(X)) + .10 * X * np.exp(-(X / 2.5) ** 2)                                         # brow ridge, higher on the right
        z = -.56 + .92 * np.exp(-(X / 3.6) ** 4) * np.exp(-np.abs((Y - yb) / np.where(Y > yb, 1.15, .62)) ** 2.0) + .62 * ss(1.9, 3.2, Y) * np.exp(-(X / 4.4) ** 4)
        nx = X - .10 * ss(-1.5, -3.2, Y) + .06 * ss(-3.0, -4.4, Y); z += (1.02 * ss(-1.15, -3.3, Y) + .42 * ss(-3.0, -4.9, Y)) * ss(-6.0, -4.9, Y - .55 * nx ** 2) * np.exp(-np.abs(nx / (.40 + .55 * ss(-1.4, -4.9, Y) + .12 * np.exp(-((Y + 2.9) / .45) ** 2))) ** 2.3)      # nose, once broken
        z += .38 * g(.06, -4.75, .55, .55) + .62 * (g(-.95, -4.80, .36, .46) + g(1.01, -4.75, .36, .46)) - .45 * (g(-.55, -5.35, .22, .16) + g(.62, -5.32, .22, .16)) - .30 * (g(-1.30, -4.6, .22, .6) + g(1.36, -4.55, .22, .6))
        z += .60 * (g(-3.0, -2.0, 1.5, 1.15) + g(3.1, -1.9, 1.5, 1.2)) - .20 * (g(-1.15, -1.75, .55, .8) + g(1.15, -1.75, .55, .8)) - .10 * g(1.9, .1, .7, .8) - .06 * g(-1.9, .2, .7, .8)
        side = np.maximum(np.abs(X) - 3.9, 0); z -= np.where(X > 0, .20 * side ** 2, .09 * side ** 2 * ss(-8.5, -5, X) + 1.1 * ss(-5, -7, X)); z -= .10 * np.maximum(Y - 4.2, 0) ** 2 + .13 * np.maximum(-Y - 5.5, 0) ** 2
        ridge = np.exp(-np.abs((Y + .7 + .04 * (X + 8)) / 2.1) ** 3); r = ss(-4.8, -7.5, X)                                        # rock on which he lies, with the runners' path
        rock = -4.6 + 4.1 * ridge + .9 * noise(X, Y, 5, 3, 5) + .5 * noise(X, Y, 1.3, 8, 4, True) * (1 - .75 * ridge) + 4.2 * g(HEARTH[0], HEARTH[1], 3.2, 2.6)
        rock = np.minimum(rock, .12 + .10 * noise(X, Y, .8, 7, 4)); z = z * (1 - r) + rock * r
        return np.maximum(z, -4.8 + .5 * noise(X, Y, 3, 5, 5)).astype(np.float32)

    def relief(s):
        X, Y = s.X, s.Y; P = dict(x=X, y=Y, z=np.zeros(X.shape, np.float32), cut=np.zeros(X.shape, np.float32)); r = np.random.default_rng(12); near = ss(6.5, 4.5, np.hypot(X, Y * 1.1))
        P['z'] += .060 * noise(X, Y, 1.5, 31, 3) + .026 * noise(X, Y, .42, 32, 4) - .05 * np.maximum(noise(X, Y, .9, 33, 3, True) - .55, 0)
        for side, n, spread, seed in ((-1, 12, 64, 0), (1, 10, 58, 40)):                                                             # crow's feet
            for i in range(n):
                a = math.radians((i / (n - 1) - .5) * 2 * spread + r.uniform(-4, 4) + 4); l = r.uniform(.75, 1.75) * (1.15 - .45 * abs(i / (n - 1) - .45)); st = r.uniform(.05, .34)
                p = np.array([side * (W + .06 + st * math.cos(a)), .02 + .05 * side + (st + .10) * math.sin(a) * 1.5]); d = np.array([side * math.cos(a), math.sin(a)])
                line(P, p, p + d * l, r.uniform(.020, .038), r.uniform(.030, .070), r.uniform(-.10, .10), seed + i)
        for k, (ry, dep) in enumerate(((.74, .035), (.92, .060), (1.08, .035), (1.26, .075), (1.45, .04), (1.72, .045))):               # folds under the eye
            for j in range(2 + k % 2):
                a0, a1 = sorted(r.uniform(200, 340, 2)); a0, a1 = a0 - 18, a1 + 18; pts = [(1.36 * (1 + .30 * k / 5) * math.cos(math.radians(q)), .02 + ry * math.sin(math.radians(q))) for q in np.linspace(a0, a1, 3)]
                chord = np.array(pts[2]) - pts[0]; mid = (np.array(pts[2]) + pts[0]) / 2 - pts[1]; sag = math.hypot(*mid); line(P, pts[0], pts[2], r.uniform(.022, .042), dep * r.uniform(.8, 1.1), -sag, 80 + 5 * k + j, .02)
        for k in range(6): y = 1.02 + .13 * k; line(P, (-1.5 + r.uniform(-.2, .3), y - .35 - .03 * k), (1.5 + r.uniform(-.3, .2), y - .30), .020, .030, .30 - .02 * k, 120 + k, .025)      # upper lid
        for k in range(5): y = -1.62 - .19 * k; line(P, (-.62 - .05 * k, y - .05), (.66 + .04 * k, y + r.uniform(-.08, .04)), .032, .055 - .006 * k, r.uniform(-.02, .12), 140 + k, .03)       # root of the nose
        for i in range(3): line(P, (-.34 + .30 * i, 1.55), (-.42 + .40 * i, 2.9), .05, .07, .05 * (i - 1), 150 + i, .04)
        for k in range(5): y = 3.25 + .52 * k; line(P, (-3.7, y - .35), (3.6, y - .2), .055, .11, .45, 160 + k, .07)                 # forehead
        for i in range(70):                                                                                                           # short stray creases
            x, y = r.uniform(-4.4, 4.4), r.uniform(-3.4, 2.6)
            if math.hypot(x / 1.5, y) < .95: continue
            a = math.atan2(y, x * .8) + math.pi / 2 * (abs(x) < 1.2) + r.normal(0, .35); l = r.uniform(.25, .7); line(P, (x, y), (x + l * math.cos(a), y + l * math.sin(a)), .016, r.uniform(.012, .028), 0, 200 + i, .02)
        line(P, (-1.72, 3.3), (-2.45, -1.7), .026, .045, .16, 300, .05, .5)                                                            # old scar through the brow
        t = noise(X, Y, .55, 41, 3); P['z'] += .010 * np.maximum(t - .55, 0) * 4; s.scar = np.exp(-(((X + 2.08 + .145 * (Y - .8)) + .05) / .10) ** 2) * ss(3.4, 2.9, Y) * ss(-1.9, -1.3, Y)
        s.rel, s.cut = P['z'] * near, P['cut'] * near

    def fur(s, X, Y):
        """0..1: how much hair and beard covers the head and the rock around it."""
        w = .6 * noise(X, Y, 2.5, 61, 4); path = np.abs(Y + .7 + .04 * (X + 8)) + w; a = ss(1.35, 2.3, path) * ss(-4.0, -4.8, X); b = ss(.90, 1.12, np.hypot(X / np.where(Y > 0, 4.9, 4.4 - .45 * np.clip(-Y, 0, 2)), Y / np.where(Y > 0, 4.5, 4.75)) + .08 * w) * np.maximum(ss(1.15, 1.7, np.abs(X)), np.maximum(Y > 0, ss(-5.35, -5.75, Y - .35 * X ** 2)))
        return np.maximum(a, b * np.maximum(ss(-5.6, -4.4, X), ss(.9, 1.5, path))) * ss(2.7, 3.5, np.hypot(X - HEARTH[0], Y - HEARTH[1]))

    def ball(s, X, Y, gz=(0, 0)):
        """Height of the eyeball with its cornea."""
        r2 = np.minimum(X ** 2 + Y ** 2, R * R * .96); cx, cy = R * math.sin(math.radians(gz[0])), R * math.sin(math.radians(gz[1])); return np.sqrt(R * R - r2) - R + .13 * np.exp(-(((X - cx) ** 2 + (Y - cy) ** 2) / .34) ** 1.4)

    def shape(s, f):
        """Vertices at frame f."""
        o = opened(f); gz = gaze(f); X, S, up = s.X, s.S, s.up; g = s.g; x = s.x / W; k = s.K
        yu = s.yc + o * np.maximum(.555 * g ** .70 * (1 - .14 * x) + .02 - s.yc, 0) * (g > 0); yl = s.yc - o * np.maximum(s.yc + .54 * g ** .80 * (1 + .14 * x), 0) * (g > 0)
        D = np.where(up, yu - s.yc, s.yc - yl); pl = np.where(up, .12 + .13 * g, .10 + .05 * g); ln = 1.62 * D + .12
        w = ss(0, 1, (S - pl) / ln); d = S + D * (1 - w); y = np.where(up, s.yc + d, s.yc - d); m = S - 0 * S; dm = d - D        # dm: distance from the lid margin now
        zb = s.ball(X, y, gz); th = .115 + .10 * ss(0, .9, dm); lid = zb + th
        fold = np.where(up, -.16 * np.exp(-((dm - pl) / .05) ** 2) + .24 * ss(pl, pl + .10, dm) * np.exp(-((dm - pl) / .55) ** 2), -.045 * np.exp(-((dm - pl - .05) / .035) ** 2) + .06 * ss(pl + .03, pl + .16, dm) * np.exp(-((dm - pl) / .30) ** 2))
        lid = lid + fold * np.minimum(D / .35, 1) * np.where(up, 1, .9 + .1); F = np.where(S > 2.6, s.base, s.F(X, y)) if o > 1e-4 or not hasattr(s, 'z0') else s.base
        q = np.hypot(X / (W + .45), (y + .02) / 1.12); k_ = .16 + .34 * (1 - min(o * 1.5, 1)); b = ss(1.45, .72, q); h = np.clip(.5 + .5 * (lid - F) / k_, 0, 1); zz = F * (1 - h) + lid * h + k_ * h * (1 - h); z = zz * b + F * (1 - b)
        z = np.maximum(z + s.rel * (1 - .75 * ss(.10, .0, dm)), zb + .05 - 3 * np.maximum(np.hypot(X, y) - 1.35, 0)); n0 = s.n0                                                                      # rounded wet edge: rows n0 .. n0 + 2 K
        for side, rows, yy, sg, rw in ((0, slice(n0, n0 + k), yl, 1, .10), (1, slice(n0 + k, n0 + 2 * k), yu, -1, .03)):
            t = s.rim[::-1] if side == 0 else s.rim; t = (t if side else t)[:, None]; e = np.minimum(np.minimum(o * 2, 1) * g * 1.6, 1) * (g > 0); t = np.broadcast_to(t, (k, len(g)))      # t: 0 inside .. 1 outside
            Yr = yy + sg * rw * e * (1 - t); zi = s.ball(X[rows], Yr, gz); zo = z[n0 - 1 if side == 0 else n0 + 2 * k]; r = np.sqrt(np.clip(1 - (1 - t) ** 2.2, 0, 1)); z[rows] = np.where(e > 0, (zi - .01) * (1 - r) + zo * r, z[rows]); y[rows] = np.where(e > 0, Yr, y[rows])
        s.z0 = 1; return np.stack([X, y, z], -1).astype(np.float32)

    def masks(s):
        X, Y, S = s.X, s.Y, s.S; e = np.hypot(X / (W + .3), Y / .95); rim = np.zeros(X.shape, np.float32); n0, k = s.n0, s.K; g = (s.g > 0) * np.minimum(s.g * 5, 1)
        rim[n0:n0 + 2 * k] = g; rim = np.maximum(rim, .8 * g * np.exp(-(S / .035) ** 2)); nz = np.exp(-(X / 1.1) ** 2) * ss(-1.7, -3.6, Y)
        red = np.clip(.75 * np.exp(-(S / .22) ** 2) * g + .45 * ss(1.35, .8, e) + .5 * nz + .25 * noise(X, Y, .8, 51, 4), 0, 1); dark = np.clip(.45 * ss(1.1, .7, e) * (S > .1) + .75 * np.exp(-((e - 1.05) / .42) ** 2) + .25 * noise(X, Y, 1.4, 52, 4) + .55 * ss(1.0, 1.7, Y) * ss(3.0, 2.2, Y) * np.exp(-(X / 3.2) ** 4), 0, 1)
        return dict(rim=rim, red=red, dark=dark, cut=s.cut, scar=s.scar, rock=ss(-5.2, -7.2, X + .5 * noise(X, Y, 1.2, 53, 3)) * np.ones_like(Y), oil=ss(2.4, .7, e), fur=s.fur(X, Y))


def sheet(K, name, V, uv, material, hole=None):
    """Smooth quad grid with UVs; hole: mask of faces to leave out."""
    import bpy
    ny, nx = V.shape[:2]; i = (np.arange(ny - 1)[:, None] * nx + np.arange(nx - 1)[None]); i = i[~hole] if hole is not None else i.ravel(); q = np.stack([i, i + 1, i + 1 + nx, i + nx], 1).astype(np.int32); me = bpy.data.meshes.new(name)
    me.vertices.add(nx * ny); me.loops.add(q.size); me.polygons.add(len(q)); me.vertices.foreach_set('co', V.astype(np.float32).ravel()); me.loops.foreach_set('vertex_index', q.ravel())
    me.polygons.foreach_set('loop_start', np.arange(0, q.size, 4, dtype=np.int32)); me.polygons.foreach_set('use_smooth', np.ones(len(q), bool)); me.materials.append(material); me.update(calc_edges=True)
    me.uv_layers.new(name='UVMap').data.foreach_set('uv', uv.reshape(-1, 2)[q.ravel()].astype(np.float32).ravel()); return me


def picture(K, name, a):
    """Numpy array (h, w) or (h, w, 3), 0..1 -> image for a TexImage node, kept in WORK."""
    import bpy, os
    a = a[..., None].repeat(3, -1) if a.ndim == 2 else a; p = f'{K.WORK}/{name}_{os.getpid()}.exr'; K._save(p, a[::-1].astype(np.float32), 'half', compression='zips'); im = bpy.data.images.load(p); im.colorspace_settings.name = 'Non-Color'; im.pack(); os.remove(p); return im


def skin_mat(K):
    m = K.Mat('giant skin'); b = m.b.inputs; h, pore = skin_tile(); im = picture(K, 'skin', np.stack([h, pore, h], -1).astype(np.float32)); uv = m.n('UVMap').outputs[0]; rim, red, dark, oil, rock, cut = (m.at(q) for q in ('rim', 'red', 'dark', 'oil', 'rock', 'cut')); p = m.objco()

    def tile(size, turn):
        mp = m.n('Mapping'); m.link(uv, mp.inputs[0]); mp.inputs['Scale'].default_value = (1 / size, 1.25 / size, 1); mp.inputs['Rotation'].default_value = (0, 0, turn); t = m.n('TexImage', image=im); m.link(mp.outputs[0], t.inputs[0]); r = m.n('SeparateColor'); m.link(t.outputs[0], r.inputs[0]); return r.outputs[0], r.outputs[1]
    (h1, p1), (h2, p2) = tile(1.9, .3), tile(3.1, 1.2); mixf = m.ramp(m.noise(p, .8, 3), .4, .6); hh = m.add(m.mul(h1, m.math('SUBTRACT', 1, m.mul(mixf, .6))), m.mul(h2, mixf, .8)); po = m.math('MAXIMUM', p1, m.mul(p2, mixf))
    c = m.mix(m.ramp(m.noise(p, 1.1, 6, .6), .3, .7), (.235, .120, .070), (.40, .225, .135)); c = m.mix(m.mul(red, .65), c, (.42, .105, .065)); c = m.mix(m.mul(dark, .62), c, (.105, .046, .036))
    c = m.mix(m.mul(m.ramp(m.noise(p, 3.7, 4, .7), .60, .70), .45), c, (.13, .062, .038)); c = m.mix(m.mul(m.ramp(m.noise(p, 9, 2), .66, .74), .5), c, (.09, .04, .026))                       # age spots, moles
    c = m.mix(m.mul(m.ramp(hh, .75, .35), .55), c, (.10, .040, .026)); c = m.mix(m.mul(po, .6), c, (.05, .022, .016)); c = m.mix(m.mul(cut, .55), c, (.10, .032, .022)); c = m.mix(m.mul(m.at('scar'), .2), c, (.50, .27, .20))
    rc = m.mix(m.ramp(m.noise(p, 5, 6, .7), .32, .68), (.24, .060, .045), (.56, .25, .18)); c = m.mix(rim, c, m.mix(m.mul(m.ramp(m.noise(p, 26, 2), .56, .66), .5), rc, (.62, .46, .30)))
    ro = m.hsv(m.tex('aerial_rocks_02', 'Diffuse', p, 7), s=.35, v=.24); c = m.mix(rock, c, m.mix(m.ramp(m.noise(p, .9, 6, .6), .35, .7), m.mix(1, ro, (1.0, .72, .52), 'MULTIPLY'), (.030, .022, .018))); c = m.mix(m.mul(m.at('fur'), .82), c, (.020, .012, .008))
    ruf = m.add(.50, m.mul(hh, -.10), m.mul(oil, -.10), m.mul(m.noise(p, 2.3, 4), .14), m.mul(rim, -.30), m.mul(rock, .3))
    b['Subsurface Weight'].default_value = 1; b['Subsurface Radius'].default_value = (1, .36, .20); b['Subsurface Scale'].default_value = .055; m.b.subsurface_method = 'BURLEY'; m.setv(b['Subsurface Weight'], m.math('SUBTRACT', 1, rock))
    m.setv(b['Coat Roughness'], m.add(.29, m.mul(rim, -.19))); m.setv(b['Coat Weight'], m.add(m.mul(oil, .34), m.mul(rim, .66)))
    ht = m.add(m.mul(hh, m.math('SUBTRACT', 1, m.mul(rim, .85)), m.math('SUBTRACT', 1, rock), .034), m.mul(m.noise(p, 5, 3, .6), .030), m.mul(m.noise(p, 1.9, 5, .6), .05), m.mul(m.tex('aerial_rocks_02', 'Displacement', p, 7), rock, .35)); m.bump(ht, 1.0, 1.0)
    return m.done(c, ruf)


# ------------------------------------------------------------------ the eye
class eye:
    """Eyeball: sclera with a soft limbus, clear cornea, iris disc behind it that opens and closes. Local axes: looking along +Z, centre of the ball at the origin."""

    def __init__(s, K, c, parent):
        s.K = K; s.o = K.obj('eye', None, c, (0, 0, -R), parent=parent); th = np.linspace(0, 2 * math.pi, 361); r = axis((0, .015), (.45, .015), (.75, .01), (1.42, .03)); T, Q = np.meshgrid(th, r); s.th = th
        z = np.sqrt(R * R - np.minimum(Q, 1.55) ** 2); rc = .80; cap = np.sqrt(np.maximum(rc * rc - Q ** 2, 0)); cap = cap - math.sqrt(rc * rc - RI ** 2) + math.sqrt(R * R - RI ** 2) - .015 - 9 * (Q > .78); k = .05; h = np.clip(.5 + .5 * (cap - z) / k, 0, 1); z = z * (1 - h) + cap * h + k * h * (1 - h)
        V = np.stack([Q * np.cos(T), Q * np.sin(T), z], -1); me = sheet(K, 'eyeball', V, np.stack([T, Q], -1), s.white()); K.attr(me, r=Q); K.obj('eyeball', me, c, parent=s.o)
        s.u = np.linspace(0, 1, 90); s.zr = math.sqrt(R * R - RI ** 2); T, U = np.meshgrid(th, s.u); s.me = sheet(K, 'iris', s.iris(.3), np.stack([T / (2 * math.pi), U], -1), s.colour()); K.attr(s.me, u=U); K.obj('iris', s.me, c, parent=s.o)
        a = np.linspace(0, 2 * math.pi, 49)[:-1]; K.obj('pupil', K.mesh('pupil', (np.stack([.5 * np.cos(a), .5 * np.sin(a), a * 0 + s.zr - .20], 1), [tuple(range(48))]), [K.plain('pupil', (.002, .001, .001), 1)]), c, parent=s.o)

    def iris(s, rp):
        T, U = np.meshgrid(s.th, s.u); wob = 1 + .018 * np.sin(3 * T + 1) + .012 * np.sin(7 * T); r = rp * wob * (1 - U) + (RI + .085) * U; fib = s.fibre if hasattr(s, 'fibre') else 0
        z = s.zr - .155 + .115 * U ** 1.6 - .07 * ss(.84, 1, U) - .05 * np.exp(-(U / .06) ** 2) + .020 * np.exp(-((U - .30) / .07) ** 2) + .012 * np.sin(U * 26 * (.6 + rp)) * ss(.45, .7, U) * ss(1, .9, U)      # dish: light from the left gathers on the right, as in a real eye
        return np.stack([r * np.cos(T), r * np.sin(T), z], -1)

    def colour(s):
        """Iris painted in (angle, radius): crossing fibres, collarette, crypts, flecks, dark rim."""
        n, k = 2048, 512; a, u = np.meshgrid(np.arange(n) / n * 2 * math.pi, (np.arange(k) + .5) / k); r = np.random.default_rng(3); h = np.zeros((k, n), np.float32)
        per = lambda f, sd, w=0.0: (lambda g, x: g[np.floor(x).astype(int) % f] * (1 - (x % 1)) + g[(np.floor(x).astype(int) + 1) % f] * (x % 1))(np.random.default_rng(sd).random(f), a / (2 * math.pi) * f + w)
        warp = .9 * np.sin(5 * a + 2) * u + .7 * np.sin(11 * a + u * 5) * u
        for f, sd, w in ((90, 1, .16), (170, 2, .26), (330, 3, .32), (640, 4, .30)): h += w * (1 - np.abs(2 * per(f, sd, warp * f / 60 + u * (1.2 if sd % 2 else -1.2) + .35 * np.sin(u * 9 + 4 * a)) - 1))
        col = .30 + .035 * np.sin(6 * a) + .03 * np.sin(13 * a + 1) + .05 * per(40, 8); inner = ss(col + .03, col - .03, u); cr = np.zeros((k, n), np.float32)
        for _ in range(58):                                                                                                                # crypts: lens-shaped gaps
            a0, u0 = r.uniform(0, 2 * math.pi), r.choice([r.uniform(.30, .48), r.uniform(.5, .85)]); da = (a - a0 + math.pi) % (2 * math.pi) - math.pi; cr = np.maximum(cr, r.uniform(.4, 1) * np.exp(-((da / r.uniform(.02, .055)) ** 2 + ((u - u0) / r.uniform(.04, .11)) ** 2) ** 1.5))
        h = h * (1 - .75 * cr); h = (h - h.min()) / (h.max() - h.min()); s.h = h; amber, gold, brown, deep = map(np.array, ((.50, .215, .040), (.80, .46, .115), (.20, .070, .018), (.030, .012, .006)))
        q = lambda f, x, y: x * (1 - f[..., None]) + y * f[..., None]; c = q(ss(.25, .80, h), brown, amber); c = q(ss(.70, 1, h) * (.25 + .6 * ss(.95, .5, u)), c, gold); c = q(inner * (.15 + .5 * h), c, gold * [.75, .52, .38]); c = q(np.exp(-((u - col) / .022) ** 2) * .55 * per(60, 9), c, gold * 1.1)
        c = q(ss(.55, .95, u) * .88, c, deep * [1.2, 1.5, 1.6]); c = c * (1 - .55 * ss(.35, 1, np.sin(a)) * ss(.0, .6, u))[..., None]; c = q(np.exp(-(u / .035) ** 2) * .95, c, deep * .4); c = c * (.75 + .5 * per(23, 12)[..., None]); K = s.K; m = K.Mat('iris'); im = picture(K, 'iris', np.concatenate([c, ], -1).astype(np.float32)); ih = picture(K, 'irish', h)
        uv = m.n('UVMap').outputs[0]; t = m.n('TexImage', image=im); m.link(uv, t.inputs[0]); g = m.n('TexImage', image=ih); m.link(uv, g.inputs[0]); m.bump(g.outputs[0], 1.0, .035); m.b.inputs['Specular IOR Level'].default_value = .2; return m.done(t.outputs[0], .55)

    def white(s):
        K = s.K; m = K.Mat('eye white'); p = m.objco(); r = m.at('r'); b = m.b.inputs; x, y, _ = m.xyz(p); st = m.n('Mapping'); m.link(p, st.inputs[0]); st.inputs['Scale'].default_value = (.55, 1, 1); q = st.outputs[0]; away = m.ramp(r, .62, 1.25)
        vein = lambda sc, w, d: m.ramp(m.math('ABSOLUTE', m.math('SUBTRACT', m.noise(q, sc, d, .62), .5)), w, 0.0)
        v = m.math('MAXIMUM', m.mul(vein(1.7, .022, 7), m.ramp(m.noise(p, 1.3, 2), .36, .50)), m.mul(vein(4.2, .030, 6), .8, m.ramp(m.noise(p, 2.1, 2), .40, .55))); v = m.mul(v, m.add(.25, m.mul(away, .75)))
        c = m.mix(away, (.66, .60, .53), (.60, .43, .34)); c = m.mix(m.mul(m.ramp(m.noise(p, 1.6, 5), .45, .75), .35), c, (.60, .42, .22)); c = m.mix(m.mul(away, m.ramp(m.noise(p, 2.5, 6, .7), .4, .75), .55), c, (.55, .17, .12)); c = m.mix(v, c, (.36, .020, .014))
        lim = m.add(r, m.mul(m.math('SUBTRACT', m.noise(p, 3.5, 4), .5), .07)); c = m.mix(m.ramp(lim, .685, .585), c, (.055, .034, .026)); b['Subsurface Weight'].default_value = .7; b['Subsurface Radius'].default_value = (1, .5, .35); b['Subsurface Scale'].default_value = .05; m.b.subsurface_method = 'BURLEY'
        b['Coat Weight'].default_value = 1; b['Coat Roughness'].default_value = .035; b['Coat IOR'].default_value = 1.38; m.done(c, .35); n = m.n('Bump'); n.inputs['Strength'].default_value = .5; n.inputs['Distance'].default_value = .02
        m.link(m.add(m.mul(m.noise(p, 2.4, 3), .6), m.mul(v, .25)), n.inputs['Height']); m.link(n.outputs[0], b['Coat Normal']); m.link(n.outputs[0], b['Normal'])
        tr, gl, mx, fr, mm = m.n('BsdfTransparent'), m.n('BsdfGlossy'), m.n('MixShader'), m.n('Fresnel'), m.n('MixShader'); gl.inputs['Roughness'].default_value = .02; fr.inputs[0].default_value = 1.40; m.link(fr.outputs[0], mx.inputs[0]); m.link(tr.outputs[0], mx.inputs[1]); m.link(gl.outputs[0], mx.inputs[2])
        m.link(m.ramp(lim, .535, .625), mm.inputs[0]); m.link(mx.outputs[0], mm.inputs[1]); m.link(m.b.outputs[0], mm.inputs[2]); m.link(mm.outputs[0], m.out.inputs[0]); return m.m

    def update(s, f):
        g = gaze(f); s.o.rotation_euler = (-math.radians(g[1]), math.radians(g[0]), 0); s.K.move(s.me, s.iris(pupil(f)).reshape(-1, 3))


# ------------------------------------------------------------------ hair
def strands(K, c, name, root, tip, radius, material, m=9, curl=.0, bend=(0, 0, 0), clump=None, seed=1, parent=None, freq=1.5):
    """Hair curves from root (n, 3) towards tip (n, 3). bend: sag added along the strand, clump: (tuft size in strands, 0..1 pull), curl in metres."""
    import bpy
    n = len(root); r = np.random.default_rng(seed); u = np.linspace(0, 1, m)[None, :, None]; root, tip = np.asarray(root, float), np.asarray(tip, float)
    if clump is not None: g = np.arange(n) // clump[0]; k = np.bincount(g); q = np.stack([np.bincount(g, tip[:, i]) for i in range(3)], 1) / k[:, None]; tip = tip + (q[g] - tip) * clump[1]; ph = r.uniform(0, 6.3, (k.size, 3))[g]
    else: ph = r.uniform(0, 6.3, (n, 3))
    d = tip - root; P = root[:, None] + d[:, None] * u + np.asarray(bend).reshape(-1, 1, 3) * u * u
    w = curl * u[..., 0] ** 1.1; a = u[..., 0] * 2 * math.pi * freq * r.uniform(.8, 1.2, (n, 1)); P[..., 0] += w * (np.sin(a + ph[:, :1]) - np.sin(ph[:, :1])); P[..., 1] += w * (np.sin(a * 1.1 + ph[:, 1:2]) - np.sin(ph[:, 1:2])); P[..., 2] += .5 * w * (np.sin(a * .9 + ph[:, 2:]) - np.sin(ph[:, 2:]))
    h = bpy.data.hair_curves.new(name); h.add_curves([m] * n); h.points.foreach_set('position', P.astype(np.float32).ravel()); rad = np.broadcast_to(np.asarray(radius, float).reshape(-1, 1), (n, 1)) * (1 - .88 * u[..., 0] ** 1.6); a = h.attributes.get('radius') or h.attributes.new('radius', 'FLOAT', 'POINT'); a.data.foreach_set('value', rad.astype(np.float32).ravel())
    h.materials.append(material); return K.obj(name, h, c, parent=parent)


def hair_mat(K, name, melanin=.9, red=.6, rough=.32, tint=None):
    m = K.Mat(name); q = m.n('BsdfHairPrincipled'); q.parametrization = 'MELANIN'; q.inputs['Melanin'].default_value, q.inputs['Melanin Redness'].default_value, q.inputs['Roughness'].default_value, q.inputs['Radial Roughness'].default_value = melanin, red, rough, .45
    q.inputs['Random Color'].default_value, q.inputs['Random Roughness'].default_value = .5, .3; m.link(m.n('HairInfo').outputs['Random'], q.inputs['Random']); m.link(q.outputs[0], m.out.inputs[0]); return m.m


# ------------------------------------------------------------------ bodies: the giants (P3) and the men at the stake share one anatomy
# A pose is a set of directions for the bones: x to his right, y forward, z up. Limbs are given for the right side; 'l' + name overrides the left.
POSES = dict(
    stand=dict(spine=(0, .03, 1), head=(0, .10, 1), arm=(.50, -.04, -1), fore=(.22, .38, -1), thigh=(.24, .06, -1), shin=(.12, -.08, -1), lthigh=(.20, -.02, -1), lshin=(.14, -.12, -1)),
    up=dict(spine=(.02, -.10, 1), head=(0, .34, 1), arm=(.95, .10, .42), fore=(-.62, .16, 1), thigh=(.50, .22, -1), shin=(.10, -.18, -1), lthigh=(.46, -.10, -1), lshin=(.20, -.24, -1)),
    lift=dict(spine=(.02, -.10, 1), head=(0, .34, 1), arm=(.80, .12, .80), fore=(-.62, .16, 1), thigh=(.55, .22, -1), shin=(.12, -.18, -1), lthigh=(.55, -.10, -1), lshin=(.22, -.24, -1)),            # these four were drawn as silhouettes, for a shadow
    fling=dict(spine=(.10, .18, 1), head=(0, .4, .9), arm=(.70, .35, .80), fore=(.30, .45, .95), larm=(.80, .35, .70), lfore=(.45, .45, .90), thigh=(.42, .50, -.9), shin=(.10, -.16, -1), lthigh=(.60, -.34, -.86), lshin=(.32, -.52, -.82)),
    reach=dict(spine=(-.62, .10, .78), head=(-.75, .2, .62), arm=(.95, -.1, .30), fore=(.80, -.1, .55), larm=(.75, .10, -.80), lfore=(.30, .10, -1), thigh=(.75, .10, -.66), shin=(.45, -.10, -.90), lthigh=(.80, .20, -.60), lshin=(-.10, -.12, -1)),
    heave=dict(spine=(-.18, 0, 1), head=(-.1, .2, 1), arm=(.55, .3, -.85), fore=(-.75, .4, .1), larm=(.62, .3, -.75), lfore=(-.45, .4, .35), thigh=(.68, .10, -.72), shin=(.30, -.10, -.92), lthigh=(.74, .20, -.68), lshin=(.02, -.12, -1)),
    stoop=dict(spine=(.05, .80, .52), head=(0, 1, .25), arm=(.34, .42, -.85), fore=(-.10, .30, -1), thigh=(.42, .52, -.80), shin=(.16, -.46, -.90), lthigh=(.36, .30, -.90), lshin=(.20, -.50, -.90)),
    throw=dict(spine=(-.22, .34, .92), head=(-.1, .5, .85), twist=26, arm=(.72, .55, .62), fore=(.42, .70, .72), larm=(.95, -.25, -.30), lfore=(.70, .25, -.75), thigh=(.40, .50, -.84), shin=(.10, -.16, -1), lthigh=(.56, -.34, -.86), lshin=(.30, -.52, -.82)),
    crouch=dict(spine=(0, .72, .70), head=(0, .6, .8), arm=(.40, .55, -.72), fore=(-.05, .70, -.72), thigh=(.50, .78, -.36), shin=(.10, -.62, -.78), lthigh=(.46, .66, -.55), lshin=(.12, -.70, -.72)))
SIDED = ('arm', 'fore', 'thigh', 'shin')


def _u(v): v = np.asarray(v, float); return v / (np.linalg.norm(v) + 1e-9)


def pose(p):
    """Name, full pose, or {name: weight, ...} -> one pose; bones turn along the shortest way, lengths are kept."""
    if isinstance(p, str): p = {p: 1.0}
    if 'spine' in p: return p
    out = {'twist': sum(w * POSES[k].get('twist', 0) for k, w in p.items())}
    for b in ('spine', 'head', *SIDED, *('l' + q for q in SIDED)): out[b] = _u(sum(w * _u(POSES[k].get(b, POSES[k].get(b[1:]))) for k, w in p.items() if w))
    return out


def ik(a, target, l1, l2, pole):
    """Elbow of a two-bone limb that reaches from a to target, bent towards pole; also the point really reached."""
    d = np.asarray(target, float) - a; L = min(np.linalg.norm(d), (l1 + l2) * .995); d = _u(d); k = (l1 * l1 - l2 * l2 + L * L) / (2 * L); h = math.sqrt(max(l1 * l1 - k * k, 0)); n = _u(np.asarray(pole, float) - d * np.dot(pole, d)); return a + d * k + n * h, a + d * L


def skeleton(p, grab=None):
    """Joints of a man of height 1 standing with his lowest foot on z = 0. grab: {'R': point, 'L': point} for the hands (same frame, from the hip)."""
    p = pose(p); S = _u(p['spine']); hip = np.zeros(3); fwd = _u(np.array([0, 1, 0]) - S * S[1]); rt = np.cross(fwd, S); a = math.radians(p.get('twist', 0)); rt, fwd = rt * math.cos(a) + fwd * math.sin(a), fwd * math.cos(a) - rt * math.sin(a); J = dict(hip=hip, belly=hip + S * .10, chest=hip + S * .215, neck=hip + S * .315)
    J['head'] = J['neck'] + _u(_u(p['head']) * .75 + S * .25) * .095; J['axes'] = (rt, fwd, S); J['face'] = _u(np.cross(S * .3 + _u(p['head']) * .7, rt))
    for s, sx in (('R', 1), ('L', -1)):
        g = lambda b: _u(np.array(p.get('l' + b, p[b]) if sx < 0 else p[b], float) * (sx, 1, 1)); sh = J['chest'] + S * .062 + rt * sx * .124; up = np.array(g('arm')); sh = sh + S * .035 * max(up[2], 0)
        if grab: J['elbow' + s], J['hand' + s] = ik(sh, np.asarray(grab[s]), .165, .150, (sx * .7, -.35, -.6))
        else: J['elbow' + s] = sh + up * .165; J['hand' + s] = J['elbow' + s] + g('fore') * .150
        J['shoulder' + s] = sh; h = hip + np.array([sx * .052, 0, -.02]); J['hip' + s] = h; J['knee' + s] = h + g('thigh') * .245; J['ankle' + s] = J['knee' + s] + g('shin') * .240
    low = min(J['ankleR'][2], J['ankleL'][2]) - .042
    for k in J:
        if k not in ('axes', 'face'): J[k] = J[k] - np.array([0, 0, low])
    return J


def _loft(V, F, P, A, B_, side, n=12):
    """Closed tube through points P with half widths A (along side) and B_ (across); the vertex count depends on len(P) only."""
    P, A, B_ = np.asarray(P, float), np.asarray(A, float), np.asarray(B_, float); o = sum(map(len, V)); t = np.gradient(P, axis=0); t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9; s = np.asarray(side, float); s = s - t * (t @ s)[:, None]; s /= np.linalg.norm(s, axis=1)[:, None] + 1e-9; b = np.cross(t, s)
    a = np.arange(n) / n * 2 * math.pi; k = len(P); V.append((P[:, None] + s[:, None] * (A[:, None] * np.cos(a))[..., None] + b[:, None] * (B_[:, None] * np.sin(a))[..., None]).reshape(-1, 3))
    F += [(o + i * n + j, o + i * n + (j + 1) % n, o + (i + 1) * n + (j + 1) % n, o + (i + 1) * n + j) for i in range(k - 1) for j in range(n)] + [tuple(range(o, o + n))[::-1], tuple(range(o + (k - 1) * n, o + k * n))]


def _blob(V, F, c, r, ax, n=10):
    """Ellipsoid at c with radii r along the axes ax."""
    u = np.linspace(-1, 1, 7); q = np.sqrt(np.clip(1 - u * u, .02, 1)); _loft(V, F, np.asarray(c) + np.outer(u * r[2], ax[2]), r[0] * q, r[1] * q, ax[0], n)


def body(J, bulk=1.0, spread=.5):
    """Overlapping muscles around the joints (height 1), to be fused by a voxel remesh. spread: 0 fist .. 1 open hand."""
    V, F = [], []; rt, fw, S = J['axes']; k = bulk; h, c, nk = J['hip'], J['chest'], J['neck']; at = lambda p, x, y, z: p + rt * x + fw * y + S * z
    _loft(V, F, [at(h, 0, 0, -.045), at(h, 0, 0, 0), at(h, 0, .004, .055), at(J['belly'], 0, .006, .02), at(c, 0, .004, -.035), at(c, 0, 0, .03), at(c, 0, -.006, .075), at(nk, 0, -.008, -.004)], np.array([.074, .088, .080, .080, .108, .122, .098, .040]) * k, np.array([.050, .062, .056, .056, .070, .072, .054, .036]) * k, rt, 18)
    _loft(V, F, [at(nk, 0, -.01, -.03), nk, J['head'] - _u(J['head'] - nk) * .035], [.052 * k, .036 * k, .034 * k], [.046 * k, .036 * k, .036 * k], rt); f = J['face']; up = _u(np.cross(rt, f)); hd = J['head']
    _blob(V, F, hd + up * .010 - f * .004, (.041, .052, .056), (rt, f, up), 14); _blob(V, F, hd - up * .026 + f * .012, (.032, .034, .034), (rt, f, up), 12); _blob(V, F, hd + f * .050 - up * .004, (.009, .014, .015), (rt, f, up), 8); _blob(V, F, hd + f * .038 + up * .017, (.032, .012, .010), (rt, f, up), 10)
    for s, x in (('R', 1), ('L', -1)):
        sh, el, ha, hp, kn, an = (J[q + s] for q in ('shoulder', 'elbow', 'hand', 'hip', 'knee', 'ankle')); d, e = _u(el - sh), _u(ha - el); side = _u(np.cross(d, e) + 1e-3 * rt) if np.linalg.norm(np.cross(d, e)) > .05 else _u(np.cross(d, fw)); m = lambda a, b, t: a + (b - a) * t
        _loft(V, F, [at(nk, x * .012, -.012, -.002), at(c, x * .070, -.012, .082), at(sh, 0, 0, .012)], [.030 * k, .034 * k, .026 * k], [.024 * k, .030 * k, .024 * k], fw)                                                                             # trapezius
        _blob(V, F, sh + d * .018 + rt * x * .006, (.046 * k, .046 * k, .058 * k), (np.cross(d, side), side, d)); _blob(V, F, at(c, x * .052, .048 * k, .022), (.056 * k, .026 * k, .042 * k), (rt, fw, S)); _blob(V, F, at(c, x * .088, -.022, -.030), (.036 * k, .038 * k, .085 * k), (rt, fw, S))
        _loft(V, F, [sh, m(sh, el, .25), m(sh, el, .55), m(sh, el, .85), el], np.array([.034, .040, .041, .030, .029]) * k, np.array([.036, .046, .047, .031, .028]) * k, side); _loft(V, F, [el, m(el, ha, .22), m(el, ha, .55), ha], np.array([.029, .037, .028, .018]) * k, np.array([.029, .035, .026, .021]) * k, side)
        pa = _u(np.cross(side, e)); _loft(V, F, [ha - e * .004, ha + e * .022, ha + e * .046], [.018 * k, .027 * k, .024 * k], [.016 * k, .015 * k, .013 * k], side, 10)
        for i, q in enumerate((-1.2, -.4, .4, 1.2)): r = ha + e * .042 + side * q * .0145 * k; g = _u(e * (.4 + .6 * spread) + side * q * .16 * spread + pa * (1 - spread) * .9); g2 = _u(e * spread + pa * (1 - spread) * 1.4 - e * (1 - spread) * .6); _loft(V, F, [r, r + g * .024, r + g * .024 + g2 * .026], [.0088 * k] * 2 + [.006 * k], [.0088 * k] * 2 + [.006 * k], side, 6)
        r = ha + e * .014 + side * .020 * k; g = _u(side * 1.0 + e * .7 + pa * .4); _loft(V, F, [r, r + g * .026, r + g * .026 + e * .020], [.011 * k, .009 * k, .006 * k], [.011 * k, .009 * k, .006 * k], pa, 6)
        t, w = _u(kn - hp), _u(an - kn); sd = _u(rt - t * np.dot(rt, t)); fr = np.cross(sd, t) * -1; _blob(V, F, hp - fw * .034 * k + rt * x * .006 + S * .010, (.050 * k, .046 * k, .056 * k), (rt, fw, S))
        _loft(V, F, [hp + S * .02, m(hp, kn, .18), m(hp, kn, .45), m(hp, kn, .8), kn], np.array([.052, .060, .056, .040, .036]) * k, np.array([.054, .062, .058, .043, .038]) * k, sd, 14); sd = _u(rt - w * np.dot(rt, w)); bk = _u(np.cross(sd, w)); bk = bk if np.dot(bk, fw) < 0 else -bk
        _loft(V, F, [kn, m(kn, an, .28) + bk * .010, m(kn, an, .6) + bk * .004, an], np.array([.036, .041, .028, .022]) * k, np.array([.037, .046, .031, .024]) * k, sd, 12); ft = _u(np.array([rt[0] * 0 + x * .28, 1, 0]) if fw[1] > .2 else fw * (1, 1, 0))
        _loft(V, F, [an - ft * .030 + (0, 0, -.022), an - (0, 0, .018), an + ft * .055 - (0, 0, .024), an + ft * .100 - (0, 0, .031)], np.array([.021, .025, .034, .028]) * k, [.020, .026, .018, .010], np.cross(ft, (0, 0, 1)), 10)
    return np.concatenate(V), F


def hide(J, bulk=1.0, seed=1, n=34, long=.15):
    """Ragged kilt that follows the thighs."""
    r = np.random.default_rng(seed); a = np.arange(n) / n * 2 * math.pi; rt, fw, S = J['axes']; h = J['hip']; P = []; tR, tL = _u(J['kneeR'] - J['hipR']), _u(J['kneeL'] - J['hipL']); bend = np.clip(1 + S @ _u(tR + tL), 0, 1) * np.clip(-np.sin(a), 0, 1)[:, None]
    for j, (u, w, dp) in enumerate(((-.3, .084, .064), (0, .092, .072), (.35, .102, .084), (.7, .108, .092), (1, .112, .098))):
        k = .5 + .5 * np.cos(a); dr = tR * k[:, None] + tL * (1 - k[:, None]); jag = 1 + (j == 4) * (r.uniform(-.2, .75, n) * np.where(np.arange(n) % 2, 1, -.6)); P.append(h + S * .03 + dr * (long * u * jag)[:, None] + rt * (np.cos(a) * w * bulk)[:, None] + fw * (np.sin(a) * dp * bulk)[:, None] - (S * 1.0 + fw * .15) * bend * max(math.sin(min(u, 1) * 1.9), 0) * .115)
    F = [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(4) for i in range(n)]; return np.concatenate(P), F


def mane(J, n=70, seed=2, beard=True, size=1.0):
    """Wild hair and beard as tapering locks: roots and tips (height 1)."""
    r = np.random.default_rng(seed); rt, up, f = J['axes'][0], None, J['face']; up = _u(np.cross(rt, f)); hd = J['head']; V, F = [], []
    for i in range(n):
        b = beard and i % 3 == 0
        if b: x = r.uniform(-1, 1); d = _u(rt * x * .8 + f * (.75 - .5 * abs(x)) - up * r.uniform(.4, 1.0)); p = hd + rt * x * .030 + f * .022 * (1 - x * x) - up * .030; g = _u(d + f * .1 + np.array([0, 0, -1.1])); L = r.uniform(.035, .070)
        else: th = r.uniform(0, 2 * math.pi); u = r.uniform(-.35, 1); d = _u(rt * 1.25 * math.cos(th) * math.sqrt(1 - u * u * .98) - f * (.25 + .7 * abs(math.sin(th))) * math.sqrt(1 - u * u * .98) + up * u); p = hd + d * .044 + up * .012; g = _u(d * .85 - f * .30 - up * .55 + np.array([0, 0, -.25]) + r.normal(0, .30, 3)); L = r.uniform(.045, .105) * (1 - .6 * float(ss(.2, .9, u)))
        L *= size * (1 - .6 * float(ss(-.1, .5, g[2]))); _loft(V, F, [p - d * .012, p + d * .012, p + d * .018 + g * L * .5, p + d * .02 + g * L * .8 + r.normal(0, .006, 3), p + d * .022 + g * L], [.018, .019, .014, .008, .001], [.014, .014, .010, .006, .001], _u(np.cross(d, g) + 1e-3), 6)
    return np.concatenate(V), F


class giant:
    """P3. A powerful man h metres tall, his feet at `at`; looks towards +Y, turned by yaw degrees (counter-clockwise).
    pose: see the top of the file. .hands(t): world points of both hands, .hold(t): the point between them, for the rock he carries
    (above his head the hands are .34 h * broad apart; centre a rock of that width .14 h above the point). broad: widens him; a shadow under a low sun is stretched lengthwise and looks thin without 1.3 at 33 degrees."""

    def __init__(s, K, c, pose='stand', h=55.0, at=(0, 0, 0), yaw=0.0, bulk=1.24, broad=1.0, spread=.6, voxel=170, skin=None, cloth=None, hair=None, seed=1, grab=None, locks=96, dress=.115, update=True):
        s.K, s.c, s.p, s.h, s.bulk, s.spread, s.grab, s.seed, s.locks, s.dress = K, c, pose, h, bulk, spread, grab, seed, locks, dress; s.at, s.yaw, s.broad = at, yaw, broad; J = s.joints(0); V, F = body(J, bulk, spread); s.o = K.obj('giant', None, c)
        s.me = K.mesh('giant', (V * h, F), [skin or giant_skin(K, h)], True); o = K.obj('giant body', s.me, c, parent=s.o); m = o.modifiers.new('fuse', 'REMESH'); m.mode, m.voxel_size, m.use_smooth_shade = 'VOXEL', h / voxel, True; m = o.modifiers.new('soft', 'SMOOTH'); m.factor, m.iterations = .5, 4
        V, F = hide(J, bulk, seed, long=dress); s.kilt = K.mesh('hide', (V * h, F), [cloth or hide_mat(K, h)], True); K.obj('hide', s.kilt, c, parent=s.o); V, F = mane(J, locks, seed + 1); s.hair = K.mesh('mane', (V * h, F), [hair or K.plain('mane', (.022, .014, .010), .7)], True); K.obj('mane', s.hair, c, parent=s.o)
        if update: K.UPDATE.append(s)

    def joints(s, t): p = s.p(t) if callable(s.p) else s.p; return skeleton(p, s.grab(t) if s.grab else None)
    def place(s, t): return np.array(s.at(t) if callable(s.at) else s.at, float), math.radians(s.yaw(t) if callable(s.yaw) else s.yaw)
    def world(s, q, t): a, y = s.place(t); q = np.asarray(q) * s.h * (s.broad, 1, 1); return a + np.array([q[0] * math.cos(y) - q[1] * math.sin(y), q[0] * math.sin(y) + q[1] * math.cos(y), q[2]])
    def hands(s, t): J = s.joints(t); return s.world(J['handR'], t), s.world(J['handL'], t)
    def hold(s, t): a, b = s.hands(t); return (a + b) / 2

    def update(s, t, view=None):
        J = s.joints(t); a, y = s.place(t); s.o.location, s.o.rotation_euler, s.o.scale = a, (0, 0, y), (s.broad, 1, 1); key_ = np.concatenate([np.ravel(v) for v in J.values()])
        if hasattr(s, 'last') and np.allclose(key_, s.last): return
        s.last = key_
        for me, V in ((s.me, body(J, s.bulk, s.spread)[0]), (s.kilt, hide(J, s.bulk, s.seed, long=s.dress)[0]), (s.hair, mane(J, s.locks, s.seed + 1)[0])): s.K.move(me, V * s.h)


def giant_skin(K, h=55.0):
    m = K.Mat('giant body'); p = m.objco(); k = 55 / h; c = m.mix(m.ramp(m.noise(p, .25 * k, 6, .65), .3, .7), (.13, .062, .036), (.27, .145, .085)); c = m.mix(m.mul(m.ramp(m.noise(p, .9 * k, 5, .7), .5, .7), .5), c, (.06, .035, .024)); m.bump(m.add(m.noise(p, 1.6 * k, 8, .65), m.mul(m.noise(p, .35 * k, 4), 1.5)), .7, .5 / k); return m.done(c, .55)


def hide_mat(K, h=55.0): m = K.Mat('goat hide'); p = m.objco(); k = 55 / h; n = m.noise(p, 1.2 * k, 7, .7); m.bump(n, 1, .5 / k); return m.done(m.mix(m.ramp(n, .35, .65), (.045, .028, .018), (.17, .115, .070)), .9)


# ------------------------------------------------------------------ shot 2B
def _flame():
    """Flat flame shape that only the eye sees (the fire itself is a volume added later)."""
    z = np.linspace(0, 1, 14); w = 1.15 * np.sin(np.pi * np.clip(z * .92 + .10, 0, 1)) ** .8 * (1 - z) ** .35; x = .35 * np.sin(z * 5) * z; V = np.concatenate([np.stack([x * 0, x - w, z * 5], 1), np.stack([x * 0, x + w, z * 5], 1)])
    return V, [(i, i + 14, i + 15, i + 1) for i in range(13)]


class cyclops:
    def __init__(s, K, c, q=None, f0=F0):
        s.K, s.c, s.f0 = K, c, f0; s.root = K.obj('head', None, c); s.F = face(q or (1.7 if K.SMALL else 1.0)); F = s.F; V = F.shape(140); ny, nx = V.shape[:2]; hole = np.zeros((ny - 1, nx - 1), bool); hole[F.n0 + F.K - 1] = (F.g[:-1] > .02) & (F.g[1:] > .02)
        s.me = sheet(K, 'face', V, np.stack([F.X, F.Y], -1), skin_mat(K), hole); K.attr(s.me, **F.masks()); K.obj('face', s.me, c, parent=s.root); s.eye = eye(K, c, s.root); s.hair(); s.stake(); s.men(); s.hearth(); K.UPDATE.append(s)

    def ground(s, x, y):
        """Height of the resting skin."""
        F = s.F; j = np.searchsorted(F.x, x).clip(0, len(F.x) - 1); d = np.asarray(y) - F.yc[j]; i = np.searchsorted(F.sd, d).clip(0, len(F.sd) - 1); return s.V0[i, j, 2]

    def hair(s):
        K, c, F = s.K, s.c, s.F; s.V0 = F.shape(140); r = np.random.default_rng(8); mt = hair_mat(K, 'brow hair', .36, .5, .28)
        n = 7500; t = r.uniform(-1, 1, n); x = 3.05 * np.sign(t) * np.abs(t) ** .9; yb = 2.05 - .085 * x ** 2 + .10 * x * np.exp(-(x / 2.5) ** 2); y = yb + .10 * noise(x, x * 0, .8, 71, 3) + .06 + r.normal(0, .30, n) * (1.15 - .75 * np.abs(t)) * r.choice([1, 1, 1, 1.9], n); keep = r.random(n) < (y > yb - .50) * ss(-1.9, -.6, noise(x, y, .5, 72, 3)) - .6 * np.exp(-((x + 1.98) / .05) ** 2); x, y, t = x[keep], y[keep], t[keep]
        o = np.lexsort((np.round(y * 7), np.round(x * 7))); x, y, t = x[o], y[o], t[o]; n = len(x); z = s.ground(x, y); L = r.uniform(.45, 1.25, n) * r.choice([1, 1, 1.35], n) * (1 - .30 * np.abs(t)) * (1 - .55 * np.exp(-(x / .45) ** 2)); a = np.radians(90 - 66 * np.tanh(x * 1.6) + 24 * noise(x, y, .7, 73, 2) + r.normal(0, 15, n)); e = r.uniform(.15, 1.0, n)
        d = np.stack([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)], 1) * L[:, None]; root = np.stack([x, y, z - .02], 1); strands(K, c, 'brow', root, root + d, r.uniform(.004, .0095, n), mt, 9, .07, (0, -.12, -.22), (9, .55), 3, s.root)
        n = 4200; x, y = r.uniform(-22, 9.5, n), r.uniform(-9.5, 9.5, n)                     # hair and beard in tufts: from 15 m a wood on a slope
        fur = F.fur(x, y); ok = r.random(n) < fur; x, y = x[ok], y[ok]; k = len(x); fur = fur[ok]; m = 26; z = s.ground(x, y)
        big = r.uniform(.6, 1.35, k) * (.35 + .65 * fur) * np.where(x < -4.7, 1.1, .95); rx, ry = r.normal(0, .17, (2, k, m)); root = np.stack([x[:, None] + rx * 1.5, y[:, None] + ry * 1.5, np.repeat(z[:, None] - .05, m, 1)], -1); ln = np.clip(1.15 - .55 * np.hypot(rx, ry) / .25 + r.normal(0, .12, (k, m)), .25, 1.3) * big[:, None]
        out = np.stack([x * .10 + r.normal(0, .28, k), y * .10 + r.normal(0, .28, k), np.ones(k)], -1); top = root * (1, 1, 1) + out[:, None] * ln[..., None]; top[..., :2] -= np.stack([rx, ry], -1) * (.6 + 1.0 * r.random((k, m, 1))); strands(K, c, 'forest', root.reshape(-1, 3), top.reshape(-1, 3), r.uniform(.008, .020, k * m), hair_mat(K, 'beard', .22, .5, .30), 7, .18, (0, 0, -.12), None, 6, s.root, 1.1)
        n = 4500; x, y = r.uniform(-4.6, 4.6, n), r.uniform(-3.6, 3.4, n); k = np.hypot(x / 1.7, y / 1.35) > 1; x, y = x[k], y[k]; n = len(x); z = s.ground(x, y); a = np.arctan2(y, x) + r.normal(0, .5, n); L = r.uniform(.05, .15, n)
        strands(K, c, 'down', np.stack([x, y, z - .005], 1), np.stack([x + L * np.cos(a), y + L * np.sin(a), z + L * r.uniform(.3, .8, n)], 1), r.uniform(.0018, .0034, n), hair_mat(K, 'down', .35, .4, .3), 5, .03, (0, 0, -.04), None, 9, s.root)
        black = hair_mat(K, 'lashes', .90, .5, .25); s.lash = [(black, side, r.uniform(-.96, .96, k), r.normal(0, 1, (k, 4))) for side, k in ((1, 165), (-1, 84))]; s.lo = []

    def lashes(s, V, o):
        """Rebuilt from the lid margin in every picture."""
        import bpy
        F = s.F
        for old in s.lo: d = old.data; bpy.data.objects.remove(old); bpy.data.hair_curves.remove(d)
        s.lo = []
        for mt, side, u, q in s.lash:
            o_ = np.argsort(u); u, q = u[o_], q[o_]; j = np.searchsorted(F.x, u * W); i = F.n0 + 2 * F.K + 1 if side > 0 else F.n0 - 2; root = V[i, j].copy(); root[:, 1] += side * .015 * q[:, 0]; L = (.50 if side > 0 else .30) * (1 - .45 * u ** 2) * np.clip(1 + .28 * q[:, 1], .3, 1.6)
            w = min(o, 1); d = np.stack([.62 * u + .16 * q[:, 2], side * ((-.55 + 1.17 * w if side > 0 else .62) + .10 * q[:, 3]), np.full(len(u), .55 + .2 * w if side > 0 else .5)], 1) * L[:, None]; s.lo.append(strands(s.K, s.c, 'lashes', root, root + d, .0080 if side > 0 else .0048, mt, 9, .02, np.array([0, side * .20 * (2 * w - 1 if side > 0 else 1), .10]) * (1 if side > 0 else .5), (3, .6), 5, s.root))

    def stake(s):
        K, c = s.K, s.c; import geo
        s.st = K.obj('stake', None, c); m = geo.Mesh(); z = np.linspace(0, -8, 60); r = np.where(z > -1.2, .045 + .095 * np.clip(-z / 1.2, 0, 1) ** .7, .14 + .009 * -z) * (1 + .07 * np.sin(z * 9) + .05 * np.sin(z * 23 + 1)); rr = np.random.default_rng(2)
        m.tube(np.stack([z, .05 * np.sin(z * 1.1), .04 * np.sin(z * .7 + 1)], 1), r, 28, 0); me = K.mesh('stake', m, [s.wood()], True); K.obj('stake', me, c, parent=s.st)
        s.tip = K.point(c, (-.25, .0, .45), 170, (1, .52, .20), .22, parent=s.st); s.fill = K.point(c, (-6, 3.5, 9), 420, (1, .50, .22), 3.0); s.fill.visible_glossy = False; s.cold = K.point(c, (7, 7, 5), 130, (.38, .58, 1), 1.2); s.cold.visible_glossy = False; s.flame = K.obj('flame reflected in the eye', K.mesh('flame', _flame(), [K.plain('flame', (0, 0, 0), 1, 0, (1, .40, .10), 9)]), c, (HEARTH[0], HEARTH[1], .3)); s.flame.visible_camera = s.flame.visible_diffuse = s.flame.visible_shadow = False

    def men(s):
        K, c = s.K, s.c; s.team = []; sk = K.Mat('sweating skin'); p = sk.objco(); sk.bump(sk.noise(p, 9, 5), .5, .03); sk.b.inputs['Coat Weight'].default_value = .4; sk.b.inputs['Coat Roughness'].default_value = .3; sk = sk.done(sk.mix(sk.noise(p, 3, 4), (.20, .095, .050), (.33, .17, .10)), .5); hair = K.plain('men hair', (.020, .012, .008), .6)
        for i, back in enumerate((3.35, 4.4, 5.45, 6.5, 7.55)):
            sd = 1 if i % 2 else -1; m = K.Mat(f'tunic {i}'); p = m.objco(); n = m.noise(p, 2.2, 5); m.bump(n, .8, .12); cl = m.done(m.mix(n, *[((.15, .11, .07), (.33, .26, .18)), ((.16, .030, .018), (.30, .07, .035)), ((.12, .11, .09), (.26, .23, .19))][i % 3]), .9)
            g = giant(K, c, lambda t: 'stand', 2.28 + .06 * (i % 3), bulk=1.08, spread=0, voxel=95, skin=sk, cloth=cl, hair=hair, seed=20 + i, locks=46, dress=.20, update=False); s.team.append((g, back, sd, i))

    def run(s, f):
        """Tip of the stake, its direction, and the metres run so far."""
        q = f; tx = _tip(f) + (.012 * math.sin(q * 2.1) + .010 * math.sin(q * 3.7)) * (f < 152); tz = key(f, (104, .95), (130, 1.05), (144, 1.60), (152.8, 1.75), (156.6, .62)); pitch = key(f, (104, 1.0), (130, 2.0), (144, 5.5), (152.8, 6.0), (156.6, -4.0))
        return np.array([tx, .18 + .03 * math.sin(f * .9), tz + breath(f)]), math.radians(pitch), math.radians(11)

    def crew(s, f, t):
        tip, a, b = s.run(f); d = np.array([math.cos(a) * math.cos(b), math.cos(a) * math.sin(b), math.sin(a)]); side = np.array([-d[1], d[0], 0]); go = (s.run(f + 1)[0][0] - s.run(f - 1)[0][0]) * 12                  # metres per second
        for g, back, sd, i in s.team:
            p = tip - d * back; q = p + side * sd * .46; z = float(s.ground(q[0], q[1])) + breath(f); amp = float(np.clip(go / 3.6, .16, 1)); u = (tip[0] * .60 + .23 * i + .5 * (sd > 0)) * 2 * math.pi; sw = math.sin(u); up = max(math.cos(u), 0), max(-math.cos(u), 0)
            leg = lambda w, k: ((.06, .80 * w * amp + .42 * k * amp + .10, -1), (.02, .55 * w * amp - 1.5 * k * amp - .22, -1)); (th, sh), (lt, ls) = leg(sw, up[0]), leg(-sw, up[1]); H = g.h; yaw = math.radians(math.degrees(b) - 90); foot = np.array([q[0], q[1], z + .10 * amp * abs(math.cos(u))])
            po = dict(spine=(0, .30 + .16 * amp, .95), head=(0, .35, 1), twist=-sd * 12 + 8 * sw * amp, thigh=th, shin=sh, lthigh=lt, lshin=ls, arm=(.3, .4, -1), fore=(.0, 1, .1)); J0 = skeleton(po); hipz = J0['hip']
            loc = lambda w: (lambda v: np.array([v[0] * math.cos(yaw) + v[1] * math.sin(yaw), -v[0] * math.sin(yaw) + v[1] * math.cos(yaw), v[2]]) / H - hipz)(w - foot); fr, bk = loc(p + d * .62), loc(p + d * .12); g.p, g.at, g.yaw = po, foot, math.degrees(yaw); g.grab = (lambda t, r=(dict(R=fr, L=bk) if sd > 0 else dict(R=bk, L=fr)): r); g.update(t)

    def hearth(s):
        K, c = s.K, s.c; import geo; r = np.random.default_rng(4); m = geo.Mesh(); z0 = float(s.ground(HEARTH[0], HEARTH[1]))
        for i in range(12): a = i / 12 * 2 * math.pi + r.uniform(-.28, .28); L = r.uniform(.85, 1.36); q = np.array([math.cos(a), math.sin(a), 0]); m.tube([q * L + (0, 0, .10), q * L * .55 + (0, 0, .22), q * .12 + (0, 0, .42)], r.uniform(.6, 1.15) * np.array([.12, .13, .07]), 9, 0)
        for i in range(140): a, d = r.uniform(0, 6.3), .95 * math.sqrt(r.random()); m.merge(geo.rock(r), geo.rotm(*r.uniform(0, 3, 3)) * r.uniform(.05, .13), (d * math.cos(a), d * math.sin(a), .16 - .12 * d))
        n = geo.Mesh()
        for i in range(26): a = i / 26 * 2 * math.pi + r.uniform(-.1, .1); d = r.uniform(1.66, 1.95); n.merge(geo.rock(r), geo.rotm(*r.uniform(0, 3, 3)) * r.uniform(.15, .34), (d * math.cos(a), d * math.sin(a), -.02))
        w = K.Mat('hearth wood'); p = w.objco(); x, y, z = w.xyz(p); d = w.math('SQRT', w.add(w.mul(x, x), w.mul(y, y))); q = w.noise(p, 4.5, 7, .7); hot = w.mul(w.ramp(w.add(d, w.mul(q, 1.1)), 1.65, .75), w.ramp(q, .40, .62)); s.heat = w.n('Value'); w.bump(q, 1, .08)
        at = (HEARTH[0], HEARTH[1], z0); K.obj('hearth', K.mesh('hearth', m, [w.done(w.mix(q, (.012, .009, .007), (.050, .036, .026)), .9, w.mix(hot, (1, .08, .008), (1, .36, .06)), w.mul(hot, hot, s.heat.outputs[0]))]), c, at); K.obj('hearth stones', K.mesh('hearth stones', n, [K.textured('sooty stone', 'aerial_rocks_02', 3, (.40, .31, .25), .5, .5, .6)]), c, at); s.fire = K.point(c, (at[0], at[1], at[2] + 3.6), 2600, (1, .42, .12), 1.8); s.fire.visible_glossy = False

    def wood(s):
        K = s.K; m = K.Mat('olive stake'); p = m.objco(); x, _, _ = m.xyz(p); st = m.n('Mapping'); m.link(p, st.inputs[0]); st.inputs['Scale'].default_value = (.35, 3, 3); g = m.noise(st.outputs[0], 3.0, 7, .65); c = m.mix(g, (.10, .055, .030), (.24, .15, .085)); n = m.noise(p, 7, 6, .7)
        hot = m.ramp(m.add(x, m.mul(n, .9)), -.95, .35); char = m.ramp(m.add(x, m.mul(n, .8)), -2.3, -1.2); c = m.mix(char, c, (.012, .010, .009)); m.bump(m.add(g, m.mul(n, .6)), 1.0, .06)
        return m.done(c, .85, m.mix(m.ramp(hot, .1, .9), (1, .10, .010), (1, .36, .07)), m.mul(m.math('POWER', hot, 1.6), m.ramp(m.noise(p, 5, 6, .72), .38, .60), 4))

    def update(s, t, view):
        f = t * cam.FPS - s.f0 + F0; K = s.K; V = s.F.shape(f); K.move(s.me, V.reshape(-1, 3)); s.eye.update(f); s.lashes(V, opened(f)); s.root.location = (0, 0, breath(f))
        tip, a, b = s.run(f); s.st.location = tip; s.st.rotation_euler = (0, -a, b); s.crew(f, t); s.tip.data.energy = key(f, (150, 225), (156, 120)) * (.9 + .2 * K.flicker(3, t)); k = K.flicker(7, t); s.fire.data.energy = 2600 * (.6 + .4 * k); s.fill.data.energy = key(f, (126, 40), (143, 130)); s.heat.outputs[0].default_value = 5 + 2 * k


def air(t, f0=F0):
    """volumes() of shot 2B: hearth, a veil of smoke lit by it, steam that fills the picture from frame 155.5 on."""
    f = t * cam.FPS - f0 + F0; a = (f - 155.7) / 3.2; q = max(a, 0); P = [dict(shape='slab', at=(-9, -1, 3.2), size=(12, 9, 1.6), density=.035, scale=5, cover=(.10, .60), drift=(.5, .3, .1), color=(.5, .5, .55))]
    if a > 0: P += [dict(shape='ball', at=(-.75 + .1 * q, .2, .55 + .8 * q), size=(.45 + 2.6 * q, .40 + 2.3 * q, .4 + 1.5 * q), density=1.7 * min(q * 2.5, 1), scale=1.1, cover=(-.02 - .3 * q, .42), drift=(.5, 0, 2.5), color=(1.3, 1.25, 1.2), glow=(.30 * q ** 2.5, .28 * q ** 2.5, .26 * q ** 2.5), soft=.8)]
    return dict(fires=[dict(x=HEARTH[0], y=HEARTH[1], z=.25, size=4.2, off=40, k=1.0, soot=.5)], puffs=P, sun=dict(az=80, el=38, color=(.0004, .0005, .0007)), sky=(.0006, .0008, .0011), lights=[dict(at=(_tip(f) - .3, .2, 1.8), color=np.array((.30, .13, .035)) * (1 + 6 * q), radius=.8 + q)])


def exposure(t, f0=F0):
    """Grade for shot 2B: GRADES = {n: dict(exposure=B.exposure)}; one low key from the hearth to the open eye."""
    return key(t * cam.FPS - f0 + F0, (88, 1.5), (102, 2.7), (124, 3.7), (140, 2.6), (150, 2.15), (159, 1.9))


def embers(shot=None):
    """sparks() of shot 2B."""
    k = {} if shot is None else dict(shot=shot); return [dict(kind='ember', at=(HEARTH[0], HEARTH[1], .4), n=260, spread=.7, **k)]


def _tip(f): return key(f, (100, -10.2), (104, -9.0), (134, -3.35), (146, -2.62), (149.8, -2.50), (153.2, -3.10), (156.6, -.78))
