"""Heightfield islands and coasts (numpy only). A Land knows ground height, signed distance to the waterline, and its sea rocks."""
import math
import numpy as np
from cam import L, smooth as ss


def noise(X, Y, size, seed, octaves=5, ridged=False, gain=.5):
    """World-space fractal noise, about -1..1 (ridged: 0..1). `size` is the largest feature in metres."""
    rng = np.random.default_rng(seed); out = np.zeros(np.broadcast(X, Y).shape, np.float32); a = 1.0; tot = 0
    for o in range(octaves):
        g = rng.standard_normal((64, 64)).astype(np.float32); c, s = math.cos(o * 1.1 + seed), math.sin(o * 1.1 + seed)
        u, v = (X * c - Y * s) / size * 2 ** o + 31.7 * o, (X * s + Y * c) / size * 2 ** o + 12.3 * o
        i, j = np.floor(u).astype(np.int32), np.floor(v).astype(np.int32); fu, fv = (u - i).astype(np.float32), (v - j).astype(np.float32)
        fu, fv = fu * fu * (3 - 2 * fu), fv * fv * (3 - 2 * fv); q = lambda a_, b_: g[(j + b_) & 63, (i + a_) & 63]
        n = (q(0, 0) * (1 - fu) + q(1, 0) * fu) * (1 - fv) + (q(0, 1) * (1 - fu) + q(1, 1) * fu) * fv
        out += a * ((1 - np.minimum(np.abs(n) * 1.25, 1)) if ridged else n * .75); tot += a if ridged else a * a; a *= gain
    return out / (tot if ridged else math.sqrt(tot))


def signed_distance(f, res):
    """Distance in metres to the zero line of f, positive where f > 0 (jump flooding)."""
    ny, nx = f.shape; ins = f > 0; e = np.zeros_like(ins)
    d = ins[:, 1:] != ins[:, :-1]; e[:, 1:] |= d; e[:, :-1] |= d
    d = ins[1:] != ins[:-1]; e[1:] |= d; e[:-1] |= d
    J, I = np.meshgrid(np.arange(ny, dtype=np.int32), np.arange(nx, dtype=np.int32), indexing='ij')
    sj, si = np.where(e, J, -30000), np.where(e, I, -30000); best = (sj - J).astype(np.float32) ** 2 + (si - I).astype(np.float32) ** 2
    k = 2 ** int(math.ceil(math.log2(max(nx, ny))) - 1)
    while k:
        for dj in (-k, 0, k):
            for di in (-k, 0, k):
                if not (dj or di) or abs(dj) >= ny or abs(di) >= nx: continue
                a, b = slice(max(0, dj), min(ny, ny + dj)), slice(max(0, di), min(nx, nx + di))
                c, d = slice(max(0, -dj), min(ny, ny - dj)), slice(max(0, -di), min(nx, nx - di))
                pj, pi = sj[a, b], si[a, b]; q = (pj - J[c, d]).astype(np.float32) ** 2 + (pi - I[c, d]).astype(np.float32) ** 2
                m = q < best[c, d]; best[c, d][m] = q[m]; sj[c, d][m] = pj[m]; si[c, d][m] = pi[m]
        k //= 2
    D = np.sqrt(best) * res * np.where(ins, 1, -1)
    for ax in (0, 1):                                 # take the stairs off
        for _ in range(2): p = np.pad(D, [(1, 1) if a == ax else (0, 0) for a in (0, 1)], 'edge'); q = (lambda i: p[i]) if ax == 0 else (lambda i: p[:, i]); D = (q(np.s_[:-2]) + 2 * D + q(np.s_[2:])) / 4      # no wrap-around: land may touch one edge
    return D.astype(np.float32)


class Land:
    """coast(X, Y): any function that is > 0 on land.  extent: x0, y0, x1, y1.  Heights in metres.

    beach   0..1 (or function of X, Y): share of the coast that is sand; the rest is cliff
    cliff   height of the cliffs      rough  metres of rock relief
    hills   (x, y, height, radius) mounds      shape(X, Y, D, z) -> z  last word on the height, for anything special
    """

    def __init__(s, extent, coast, res=1.0, seed=1, beach=.35, cliff=14, rough=5.0, hills=(), shape=None, slope=.16):
        s.x0, s.y0, x1, y1 = extent; s.res, s.seed = res, seed; s.nx, s.ny = int((x1 - s.x0) / res) + 1, int((y1 - s.y0) / res) + 1
        s.x, s.y = s.x0 + np.arange(s.nx) * res, s.y0 + np.arange(s.ny) * res; X, Y = np.meshgrid(s.x, s.y); s.rocks = []
        f = coast(X, Y); D = s.D = signed_distance(f, res)
        b = beach(X, Y) if callable(beach) else ss(-.35, .35, noise(X, Y, 130, seed + 5, 3) + (beach - .5) * 3)
        n1, n2, rg = noise(X, Y, 90, seed + 1), noise(X, Y, 16, seed + 2, 4), noise(X, Y, 46, seed + 3, 6, True, .45)
        sand = 4.2 * ss(0, 42, D) + .035 * np.maximum(D, 0) + .12 * n2 * ss(3, 25, D)
        edge = D + 3.2 * n2 + 6 * (rg - .55)
        rock = cliff * (.75 + .35 * n1) * (.62 * ss(0, 6, edge) + .38 * ss(7, 26, edge + 4 * n2)) + rough * (rg - .45) * (.35 + 1.0 * ss(30, 5, D)) * ss(0, 8, D) + .9 * n2 * ss(0, 5, D)
        z = sand * b + rock * (1 - b)
        for x, y, h, r in hills:
            q = np.hypot(X - x, Y - y) / r * (1 + .16 * n1)
            z = z + h * np.exp(-1.9 * q ** 1.7) * (.80 + .40 * rg) * ss(0, 24, D)
        z = np.where(D > 0, np.maximum(z, .05 * D), np.maximum(D * slope * (1 + 2.2 * (1 - b)), -24) + .25 * n2 * ss(0, 6, -D))
        if shape: z = shape(X, Y, D, z)
        s.Z, s.beach = z.astype(np.float32), b.astype(np.float32)

    def scatter_rocks(s, n, r=(1.0, 5.0), off=(-26, 3), seed=4, where=None):
        """Sea rocks along the cliffs; surf breaks around them."""
        g = np.random.default_rng(seed); C = np.argwhere((s.D > off[0]) & (s.D < off[1]) & (s.beach < .5) & (where(*np.meshgrid(s.x, s.y)) if where else True))
        for j, i in C[g.integers(0, len(C), n)] if len(C) else ():
            s.add_rock(s.x[i] + g.uniform(-.5, .5), s.y[j] + g.uniform(-.5, .5), r[0] + (r[1] - r[0]) * g.random() ** 2.5)
        return s

    def add_rock(s, x, y, r):
        s.rocks.append((float(x), float(y), float(r))); k = int((r + 48) / s.res); i, j = int((x - s.x0) / s.res), int((y - s.y0) / s.res)
        b = np.s_[max(0, j - k):j + k, max(0, i - k):i + k]; X, Y = np.meshgrid(s.x[b[1]], s.y[b[0]])
        s.D[b] = np.maximum(s.D[b], np.minimum(r * .85 - np.hypot(X - x, Y - y), .5))
        return s

    def _lin(s, p, o, n):
        q = np.clip((np.asarray(p, float) - o) / s.res, 0, n - 1.001); i = q.astype(int); return i, (q - i).astype(np.float32)

    def sample(s, Q, x, y):
        (i, u), (j, v) = s._lin(x, s.x0, s.nx), s._lin(y, s.y0, s.ny)
        return (Q[j, i] * (1 - u) + Q[j, i + 1] * u) * (1 - v) + (Q[j + 1, i] * (1 - u) + Q[j + 1, i + 1] * u) * v

    def grid(s, Q, xs, ys):
        """Same on a tensor grid, much faster."""
        (i, u), (j, v) = s._lin(xs, s.x0, s.nx), s._lin(ys, s.y0, s.ny); v = v[:, None]
        a = Q[j[:, None], i[None]] * (1 - v) + Q[j[:, None] + 1, i[None]] * v; b = Q[j[:, None], i[None] + 1] * (1 - v) + Q[j[:, None] + 1, i[None] + 1] * v
        return a * (1 - u) + b * u

    def ground(s, x, y): return s.sample(s.Z, x, y)
    def dist(s, x, y): return s.sample(s.D, x, y)


def island(cx, cy, r, seed=1, wob=.42, stretch=(1, 1), turn=0.0, margin=95, coast=None, **kw):
    """Irregular island of mean radius r; more keywords as for Land. coast(X, Y) adds to the outline in metres (bays, capes)."""
    c, s_ = math.cos(turn), math.sin(turn); R = r * max(stretch) * (1 + 1.1 * wob) + margin

    def f(X, Y):
        x, y = X - cx, Y - cy; u, v = (x * c + y * s_) / stretch[0], (-x * s_ + y * c) / stretch[1]
        g = r - np.hypot(u, v) + r * wob * noise(X, Y, r * 1.05, seed + 11, 5, gain=.55) + 3.5 * noise(X, Y, 22, seed + 12, 3)
        return g + coast(X, Y) if coast else g
    return Land((cx - R, cy - R, cx + R, cy + R), f, seed=seed, **kw)
