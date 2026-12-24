"""The sea for any place and moment (numpy only). Nothing is simulated step by step: waves, whitecaps, wakes, surf, splashes and
whirlpools are closed-form functions of time, so any frame can be made on its own, in about a second, inside the render process.

    sea = Sea(rms=.46, wdir=1.95, tracks=[...], lands=[...], vortex=Vortex(...), splashes=[Splash(...)])
    f = sea.frame(view, t)      mesh + foam map for the window seen by the camera (see kit.sea)
    sea.height(x, y, t)         for things that float
"""
import functools, math
import numpy as np
import cam
from ocean import Cascade, POOL, lace, lin, rows, ss

F32, G = np.float32, 9.81
STROKE = 1.55


class Splash:
    """Something of radius `size` metres hits the water at (x, y) at time t: crater, ring wave, foam. Pair it with a 'crown' puff."""

    def __init__(s, x, y, t, size, k=1.0): s.x, s.y, s.t, s.size, s.k = x, y, t, size, k

    def reach(s, a): return s.size * 3 + 6.5 * a + 4

    def add(s, X, Y, t):
        """height, foam"""
        a = t - s.t; r = np.hypot(X - s.x, Y - s.y); q = s.size
        c = q * .7 + 5.5 * a; w = q * .55 + .5 * a
        ring = .34 * q * s.k * math.exp(-a * .75) * ss(0, .15, a) / math.sqrt(1 + c / q)
        z = ring * np.cos(np.clip((r - c) / w, -2.4, 1.6) * 1.9) * np.exp(-((r - c) / w / 1.5) ** 2)
        z += q * s.k * np.exp(-(r / q / .75) ** 2) * (-1.0 * math.sin(min(a / .55, 1) * math.pi) + 1.5 * math.exp(-((a - .95) / .28) ** 2) - .5 * math.exp(-((a - 1.7) / .3) ** 2))
        R = q * (1.1 + 2.0 * (1 - math.exp(-1.5 * a)))
        th = np.arctan2(Y - s.y, X - s.x); wob = 1 + .10 * np.sin(th * 7 + s.x) + .08 * np.sin(th * 17 + s.y) + .05 * np.sin(th * 31)
        f = 1.9 * s.k * math.exp(-a / 5.5) * (1 - ss(.45, 1.08, r / R * wob)) + .8 * s.k * math.exp(-a / 1.3) * np.exp(-((r - c - .3 * w) / (.35 * w)) ** 2)
        return z, f * float(ss(0, .08, a))


class Vortex:
    """Whirlpool. R outer radius, depth of the funnel, core radius of the throat, spin turns per second of the pattern,
    arms number of foam arms, gain(t) 0..1 strength over time."""

    def __init__(s, x, y, R, depth, core=None, spin=.10, arms=5, gain=None, sense=1):
        s.x, s.y, s.R, s.depth, s.core, s.spin, s.arms, s.gain, s.sense = x, y, R, depth, core or R * .22, spin, arms, gain or (lambda t: 1.0), sense

    def polar(s, X, Y):
        dx, dy = X - s.x, Y - s.y; return np.hypot(dx, dy) + 1e-3, np.arctan2(dy, dx) * s.sense

    def surface(s, r): return -s.depth * (1 / (1 + (r / s.core) ** 1.7)) * (1 - ss(.55 * s.R, s.R, r))
    def omega(s, r): return 2 * math.pi * s.spin * 2.2 / (.35 + (r / s.core) ** 1.25)        # water near the throat runs fastest

    def add(s, X, Y, t, n):
        """height, foam, lace pattern carried round by the current. n(X, Y) samples the standing lace."""
        g = float(s.gain(t)); r, th = s.polar(X, Y); q = r / s.R; w = 1 - ss(.7, 1.0, q); u = np.log(r / s.core)
        ph = s.arms * (th + 2.1 * u) - 2 * math.pi * s.spin * s.arms * t
        ph = ph + .45 * np.sin(2 * th + 3 * u - 1.3 * t * s.spin * 6.28) + .22 * np.sin(5 * th - 4 * u - 2.2 * t * s.spin * 6.28)
        crest = (.5 + .5 * np.cos(ph)); fine = .5 + .5 * np.cos(ph * 3 + 9 * u + 1.7)
        z = g * (s.surface(r) + w * s.depth * .05 * (crest ** 2 - .4) * ss(.15, .5, q))
        T = 3.2; lay = 0
        for k in (0, .5):                             # two lace layers, each re-born while the other is in full strength
            p = (t / T + k) % 1; a = -s.omega(r) * (p - .5) * T * s.sense * g; ca, sa = np.cos(a), np.sin(a); dx, dy = X - s.x, Y - s.y
            lay = lay + n(s.x + dx * ca - dy * sa + 37 * k, s.y + dx * sa + dy * ca) * (1 - abs(2 * p - 1))
        f = w * (1.15 * crest ** 2.0 * (.35 + .65 * fine) * ss(.10, .35, q) + .30 * fine * ss(1, .5, q) + .26 + .16 * blot(u * 30 + 200, (th - .35 * t) / 6.2832 * 120, 120) + .55 * np.exp(-((r / s.core - 1.0) / .55) ** 2) * (.6 + .4 * crest)) * (1 - .75 * np.exp(-(r / s.core / .55) ** 2))
        return z, f * g, lay, w * g


@functools.lru_cache(1)
def blotch():
    """Tileable cloudy noise, mean 0, about -2..2; 512 x 512."""
    q = sum(w * cam.L._noise((512, 512), sg, 70 + i) for i, (sg, w) in enumerate([(22, .75), (9, .55), (4, .38), (1.8, .22)]))
    return (q / q.std()).astype(F32)


def blot(x, y, size):
    """blotch at free points, tile of `size` metres"""
    q = blotch(); a, b = lin(np.asarray(x) / size * 512, 512, True), lin(np.asarray(y) / size * 512, 512, True)
    return (q[b[0], a[0]] * (1 - a[2]) + q[b[0], a[1]] * a[2]) * (1 - b[2]) + (q[b[1], a[0]] * (1 - a[2]) + q[b[1], a[1]] * a[2]) * b[2]


@functools.lru_cache(8)
def kelvin(speed, n=512, d=.5):
    """Steady wave pattern behind a ship of unit scale: height on an n x n/2 grid, along (row 0 = 24 m ahead) x across."""
    kx, ky = np.meshgrid(2 * np.pi * np.fft.fftfreq(n // 2, d), 2 * np.pi * np.fft.fftfreq(n, d)); k = np.hypot(kx, ky); k[0, 0] = 1
    P = np.exp(-(kx * 1.7) ** 2 / 2) * np.exp(-(ky * 1.5) ** 2 / 2) * (np.exp(1j * ky * -12.0) - .8 * np.exp(1j * ky * 11.0))      # bow presses, stern draws
    om = -ky * speed - .16j                                                            # the damping keeps the waves behind the ship
    h = np.fft.ifft2(P * k / (G * k - om ** 2) * np.exp(-(k * .30) ** 2)).real
    y = (np.fft.fftfreq(n) * n * d); h = np.fft.fftshift(h, 1); o = np.argsort(-((y + 24) % (n * d)), kind='stable')
    a = 24 - np.arange(n) * d; h = h[np.round(a / d).astype(int) % n]                 # rows from 24 m ahead to 232 m behind
    a_ = np.arange(n // 2) * d - n / 4 * d
    h = h * ss(232, 170, np.arange(n) * d)[:, None] * (1 - ss(48, 62, np.abs(a_)))[None]
    return (h * min(1, speed / 7) * .55 / np.percentile(np.abs(h), 99.7)).astype(F32)


class Sea:
    """rms: wave height (0.05 mirror calm, 0.2 fair, 0.46 fresh breeze, 0.9 storm).  V: wind speed (longer waves).  wdir: direction the
    waves run to, radians from +X.  caps: whitecaps 0..3.  ripple: small waves.  level(t): sea level.  calm(X, Y, t): 0..1 wave height.
    extra(X, Y, t): (height, foam) of anything else.  gust: patchiness."""

    def __init__(s, rms=.46, V=10.5, wdir=1.95, chop=1.15, ripple=1.5, caps=1.0, tracks=(), lands=(), vortex=None, splashes=(), calm=None,
                 extra=None, seed=11, trail=45.0, wake=1.0, surf=1.0, far=None, gust=.6, t_off=40.0):
        s.rms, s.chop, s.caps, s.tracks, s.lands, s.splashes, s.calm, s.extra = rms, chop, caps, list(tracks), list(lands), list(splashes), calm, extra
        s.vortex = vortex if isinstance(vortex, (list, tuple)) else [vortex] if vortex else []
        s.trail, s.wake, s.surf, s.far, s.gust, s.t_off, s.seed = trail, wake, surf, far, gust, t_off, seed
        s.A = Cascade(512, 420, 0, 2 * np.pi / 3.6, wdir, seed, V); s.B = Cascade(512, 47, 2 * np.pi / 3.6, 1e9, wdir - .2, seed + 1, V)
        k = rms / s.A.eval(0).h.std(); s.A.scale(k); s.B.scale(k * ripple * (.46 / max(rms, .05)) ** .5)
        s.brk = F32(np.quantile(s.A.eval(40, chop).J, min(.3, .028 * max(caps, .05)))); s._J, s._t = {}, None
        L1, L2 = lace(1024), lace(1024).T[::-1]
        s.lace = [(153.6, [L1 * F32(.95)]), (57.3, [L2 * F32(.95)])]                   # tile size, mip chain
        for _, m in s.lace:
            while len(m[-1]) > 32: a = m[-1]; m.append((a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]) / 4)

    # ---- waves
    def _waves(s, t):
        if s._t != t: s.A.eval(t + s.t_off, s.chop); s._t = t
        return s.A

    def height(s, x, y, t):
        """Surface height for floating things (no own wake)."""
        A = s._waves(t); x, y = np.asarray(x, float), np.asarray(y, float); z = A.at(A.h, x, y) * s._damp(x, y, t)
        for v in s.vortex: z = z + v.gain(t) * v.surface(v.polar(x, y)[0])
        if s.extra: z = z + s.extra(x, y, t)[0]
        return z

    def _damp(s, X, Y, t):
        d = 1.0
        for l in s.lands: d = d * (ss(.2, 5, -l.ground(X, Y)) * .85 + .15)
        for v in s.vortex: d = d * (1 - .8 * v.gain(t) * (1 - ss(.5, 1.0, v.polar(X, Y)[0] / v.R)))
        return d * s.calm(X, Y, t) if s.calm else d

    def whitecaps(s, t, step=.4, n=22):
        """Foam tile left by the last seconds of breaking crests."""
        t = t + s.t_off; k0 = math.floor(t / step); out = np.zeros_like(s.A.a, shape=(512, 512), dtype=F32)
        for k in range(k0 - n + 1, k0 + 1):
            if k not in s._J:
                if len(s._J) > 3 * n: s._J.pop(next(iter(s._J)))
                keep = s.A.__dict__.copy(); s._J[k] = np.maximum(s.brk - s.A.eval(k * step, s.chop).J, 0); s.A.__dict__.update({q: keep[q] for q in ('h', 'dx', 'dy', 'J') if q in keep})
            a = t - k * step; out += s._J[k] * F32(ss(0, step, a) * math.exp(-a / 4.0) * (1 - a / (n * step)))
        return out * F32(11 * step * min(1, s.caps * 2))

    def _lace(s, d):
        """Sampler of the foam pattern for pixels of d metres: tensor grid or free points."""
        m = [(T, q[int(np.clip(math.floor(math.log2(max(d * len(q[0]) / T, 1)) + .35), 0, len(q) - 1))]) for T, q in s.lace]
        w = (.55, .45) if d < .16 else (.70, .30) if d < .30 else (.85, .15)

        def grid(xs, ys):
            o = 0
            for (T, q), k in zip(m, w):
                a, b = lin(xs / T * len(q), len(q), True), lin(ys / T * len(q), len(q), True)
                r = q[:, a[0]] * (1 - a[2]) + q[:, a[1]] * a[2]; o = o + F32(k) * (r[b[0]] * (1 - b[2])[:, None] + r[b[1]] * b[2][:, None])
            return o

        def free(X, Y):
            o = 0
            for (T, q), k in zip(m, w):
                a, b = lin(X / T * len(q), len(q), True), lin(Y / T * len(q), len(q), True)
                o = o + F32(k) * ((q[b[0], a[0]] * (1 - a[2]) + q[b[0], a[1]] * a[2]) * (1 - b[2]) + (q[b[1], a[0]] * (1 - a[2]) + q[b[1], a[1]] * a[2]) * b[2])
            return o
        return grid, free

    # ---- ships
    def course(s, k, t):
        """Points of a wake, bow to stern and back in time: x, y, distance behind midships (scaled), age."""
        a = np.arange(0, s.trail, .25); u = t - a; q = u <= k.gone; a, u = a[q], u[q]
        if len(a) < 2: return None
        P = k.at(u); x, y, yaw, v = k.state(t)
        if v < .3 and np.hypot(*(P[0] - P[-1])) < 2: return None
        d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))]); keep = [0]; th = np.unwrap(np.arctan2(*np.gradient(P, axis=0).T)) if v > .3 else a * 0
        for i in range(1, len(a)):                    # long steps on straight runs, short ones in turns
            j = keep[-1]
            if d[i] - d[j] > .5 and (d[i] - d[j] > 14 * k.s or abs(th[i] - th[j]) > .05 or i == len(a) - 1): keep.append(i)
        if len(keep) < 2: return None
        f = np.array([-math.sin(yaw), math.cos(yaw)])
        n = [(*(P[0] + f * e * k.s), -e * k.s, 0.0) for e in (20, 10)] if t <= k.gone else []
        return np.array(n + [(*P[i], d[i], a[i]) for i in keep]), v

    def ribbons(s, k, t, half, x0, y0, dx, dy, nx, ny):
        """For every piece of a wake inside a pixel window yield (slices, distance behind, lateral, age, seam mask)."""
        c = s.course(k, t)
        if c is None: return
        P, _ = c; T = np.diff(P[:, :2], axis=0); T /= np.maximum(np.linalg.norm(T, axis=1), 1e-3)[:, None]
        N = np.concatenate([T[:1], T[1:] + T[:-1], T[-1:]]); N /= np.maximum(np.linalg.norm(N, axis=1), 1e-3)[:, None]        # mitre planes (a ship thrown back turns its trail by 180 degrees)
        for i in range(len(T)):
            p, q = P[i], P[i + 1]
            b = np.array([p[:2], q[:2]]); lo, hi = b.min(0) - half, b.max(0) + half
            i0, i1, j0, j1 = max(0, int((lo[0] - x0) / dx)), min(nx, int((hi[0] - x0) / dx) + 2), max(0, int((lo[1] - y0) / dy)), min(ny, int((hi[1] - y0) / dy) + 2)
            if i0 >= i1 or j0 >= j1: continue
            X, Y = (x0 + np.arange(i0, i1) * dx - p[0]).astype(F32)[None], (y0 + np.arange(j0, j1) * dy - p[1]).astype(F32)[:, None]
            a = X * F32(N[i][0]) + Y * F32(N[i][1]); e = -((X - F32(q[0] - p[0])) * F32(N[i + 1][0]) + (Y - F32(q[1] - p[1])) * F32(N[i + 1][1]))
            m = (a >= 0) & (e > 0); w = X * F32(T[i][1]) - Y * F32(T[i][0]); m &= np.abs(w) < half
            if not m.any(): continue
            u = np.clip(a / np.maximum(a + e, 1e-3), 0, 1)
            yield np.s_[j0:j1, i0:i1], F32(p[2]) + u * F32(q[2] - p[2]), w, F32(p[3]) + u * F32(q[3] - p[3]), m

    def _wake_foam(s, F, k, t, x0, y0, dx, dy):
        ny, nx = F.shape; sc = k.s; v = k.state(t)[3]; live = float(ss(.5, 4, v)) * s.wake; here = t <= k.gone
        for q, d, w, a, m in s.ribbons(k, t, 15 * sc, x0, y0, dx, dy, nx, ny):
            if not live and a.min() < .5 and here: continue
            l, w = -d / sc, w / sc; b = np.abs(w)
            w2 = w + np.minimum(a * .07, 1.4) * .8 * blot(d, 40 * k.seed + w * .3, 95); b2 = np.abs(w2)          # the trail wanders as it ages
            patch = .85 + .30 * blot(d, w2 * 1.6 + 23 * k.seed, 34) + .16 * blot(d * 1.7, w2 * 2.4 + 9 * k.seed, 21)
            hw = 1.7 + .75 * np.sqrt(np.maximum(a, 0) + .05); beh = ss(-9, -14, l) if here else 1.0
            f = beh * (np.exp(-(b2 / hw) ** 4) * (1.75 * np.exp(-a / 3.5) + .78 * np.exp(-a / 17)) * patch                                       # churned water
                       + .85 * np.exp(-((b2 - hw * 1.5) / (.28 + .055 * np.maximum(a, 0) ** .8)) ** 2) * np.exp(-a / 12) * (.8 + .3 * patch))              # shear lines on both sides
            if here:
                u = np.clip(np.abs(l / 14.2), 0, 1); e = b - 2.05 * (1 - u ** 2.6) ** .8
                f = f + live * np.where((u < 1) & (e > -.4) & (e < .85), (.16 + .85 * ss(4, 13, l)) * (1 - e / .85), 0)                               # along the hull
            arm = b - (13.8 - l) * .34 * (1 - ss(14, 60, 13.8 - l) * .35)
            f = f + live * (l < 13.9) * 1.05 * np.exp(-(arm / (.30 + .012 * np.maximum(13.8 - l, 0))) ** 2) * np.exp(-np.maximum(13.8 - l, 0) / 16) * (.75 + .35 * np.sin(l * 1.9 + k.seed))     # bow wave
            if dx < .28 and v > 1.0:                   # puddles where the oars bit
                D = d - k.phase; per = k.stroke * v / sc
                for n in (0, 1, 2):
                    st = math.floor(t / k.stroke + k.phase) - n; ta = t - (st - k.phase) * k.stroke; off = l + v * ta / sc                            # stroke n happened ta seconds ago
                    if ta < 0: continue
                    i = np.clip(np.round((off + 9.6) / .93), 0, 21); j = np.sin(i * 12.9 + st * 7.7 + np.sign(w) * 3.1 + k.seed); r = np.hypot(off - (-9.6 + i * .93 + .30 * j), (b - 5.1 - .55 * np.sin(j * 40)) * .7); g = .30 + .06 * j + .26 * ta
                    f = f + live * np.maximum(.34 + .30 * j, 0) * math.exp(-ta / 1.3) * (.25 + 1.5 * blot(off * 2.1 + 7 * st, w * 2.6 + k.seed, 23)) * np.exp(-((r - g * .4) / (g * .8)) ** 2)
            np.maximum(F[q], np.where(m, f, 0), out=F[q])

    # ---- one picture
    def window(s, v, base=1.0):
        """Ground window for a view, in size steps of 12 % and snapped, so that the pattern does not crawl."""
        x0, y0, x1, y1 = cam.footprint(v, far=s.far)
        lv = lambda q: base * 1.12 ** math.ceil(math.log(max(q, 20) / base, 1.12))
        w, h = lv(x1 - x0), lv(y1 - y0); w, h = max(w, h / 2.2), max(h, w / 2.2)
        return (x0 + x1) / 2, (y0 + y1) / 2, w, h

    def frame(s, view, t, px=2048, mesh=600, grow=62):
        """dict: V (ny, nx, 3) vertices, foam (px, px) uint8 for the central window, uv, far, depth, ripple (512, 512, 2)."""
        cx, cy, w, h = s.window(view); dx, dy = w / px, h / px; cx, cy = round(cx / dx / 8) * dx * 8, round(cy / dy / 8) * dy * 8
        x0, y0 = cx - w / 2, cy - h / 2; xs, ys = x0 + np.arange(px) * dx, y0 + np.arange(px) * dy
        A = s._waves(t); caps = s.whitecaps(t); grid, free = s._lace(max(dx, dy)); F = np.zeros((px, px), F32); D = None
        a, b = lin(xs / A.L * A.n, A.n, True), lin(ys / A.L * A.n, A.n, True); cx_ = caps[:, a[0]] * (1 - a[2]) + caps[:, a[1]] * a[2]
        xc, yc = xs[::16], ys[::16]; Xc, Yc = np.meshgrid(xc, yc); from land import noise
        g = 1 + s.gust * 1.5 * noise(Xc, Yc + 3 * t, 260, s.seed, 3) + .4 * noise(Xc, Yc, 37, s.seed + 1, 3); g = np.clip(g, 0, 3) * (s.calm(Xc, Yc, t) if s.calm else 1)
        gx, gy = lin(np.arange(px) / 16, len(xc), False), lin(np.arange(px) / 16, len(yc), False); gu = A.grid(np.broadcast_to(g, (len(yc), len(xc))).astype(F32), gx, gy)

        def base(q): F[q] = (cx_[b[0][q]] * (1 - b[2][q])[:, None] + cx_[b[1][q]] * b[2][q][:, None]) * gu[q]
        rows(px, base)
        list(POOL.map(lambda k: s._wake_foam(F, k, t, x0, y0, dx, dy), s.tracks))
        N = grid(xs, ys)
        for z in s.splashes:
            q = s._box(z.x, z.y, z.reach(t - z.t), x0, y0, dx, dy, px) if 0 <= t - z.t < 16 else None
            if q: X, Y = np.meshgrid(xs[q[1]], ys[q[0]]); F[q] = np.maximum(F[q], z.add(X, Y, t)[1])
        for v in s.vortex:
            q = s._box(v.x, v.y, v.R, x0, y0, dx, dy, px)
            if q:
                def part(j):
                    r = np.s_[q[0].start + j.start:q[0].start + j.stop, q[1]]; X, Y = np.meshgrid(xs[r[1]], ys[r[0]])
                    _, f, n, k = v.add(X, Y, t, free); F[r] = F[r] * (1 - .6 * k) + f; N[r] = N[r] * (1 - k) + n * k
                rows(q[0].stop - q[0].start, part)
        if s.extra:
            X, Y = np.meshgrid(xs[::4], ys[::4]); e = np.asarray(s.extra(X, Y, t)[1], F32); i = lin(np.arange(px) / 4, px // 4, False); F += A.grid(np.broadcast_to(e, X.shape), i, i)
        for l in s.lands: s._surf(F, N, l, xs, ys, t)
        img = np.empty((px, px), np.uint8)

        def paint(q):
            v, n, b = np.minimum(F[q], 1.6), N[q], fine[0](q); v = v * (1 + fine[1] * b); u = ss(n - .04, n + 1.0, v)                         # torn edges, bubbly inside
            img[px - q.stop:px - q.start] = (255 * np.clip(np.maximum(u * np.minimum(1, .34 + .62 * v) * (1 + .5 * fine[1] * (b - .5 + v * .4)), .09 * ss(.02, .5, v)), 0, 1))[::-1]
        k = float(ss(.45, .10, max(dx, dy))); bl = blotch(); fg = [(T, lin(xs / T * 512, 512, True), lin(ys / T * 512, 512, True)) for T in (41.0, 11.3)]
        def fine_(q):
            o = 0
            for (T, a, b), w_ in zip(fg, (.6, .7)): o = o + F32(w_) * ((bl[b[0][q]][:, a[0]] * (1 - b[2][q])[:, None] + bl[b[1][q]][:, a[0]] * b[2][q][:, None]) * (1 - a[2]) + (bl[b[0][q]][:, a[1]] * (1 - b[2][q])[:, None] + bl[b[1][q]][:, a[1]] * b[2][q][:, None]) * a[2])
            return o
        fine = (fine_, F32(.16 + .22 * k)); rows(px, paint)

        # mesh: even over the window, then widening to the horizon
        d = np.cumsum(1.13 ** np.arange(1, grow + 1)); mx, my = w / (mesh - 1), h / (mesh - 1); e = mx * d; e2 = my * d
        X, Y = [np.concatenate([o - q[::-1], o + np.arange(mesh) * m, o + W_ + q]) for o, q, m, W_ in ((x0, e, mx, w), (y0, e2, my, h))]
        step = lambda q: np.maximum(np.append(np.diff(q), 9e9), np.append(9e9, np.diff(q))); XX, YY = np.meshgrid(X, Y)
        fd = (1 - ss(1.4, 4.5, np.maximum(step(X)[None], step(Y)[:, None]))).astype(F32); dm = s._damp_grid(X, Y, t) * fd
        ax, ay = lin(X / A.L * A.n, A.n, True), lin(Y / A.L * A.n, A.n, True)
        Z = A.grid(A.h, ax, ay) * dm; U, V = A.grid(A.dx, ax, ay) * dm, A.grid(A.dy, ax, ay) * dm
        r = np.s_[grow:grow + mesh, grow:grow + mesh]
        if max(mx, my) < 1.7: s._wake_waves(Z[r], t, x0, y0, mx, my)
        for z in s.splashes:
            if 0 <= t - z.t < 12:
                q = s._box(z.x, z.y, z.reach(t - z.t), x0, y0, mx, my, mesh)
                if q: q = tuple(slice(i.start + grow, i.stop + grow) for i in q); Z[q] += z.add(XX[q], YY[q], t)[0]
        for v in s.vortex: Z += v.add(XX, YY, t, lambda a, b: 0)[0].astype(F32)
        if s.extra: Z += s.extra(XX, YY, t)[0]
        for k in s.tracks:                            # a ship that asks for it (Track.hollow, f(t)) stays dry inside: the surface dips under her hull
            if t <= k.gone and max(mx, my) < 1.1 and getattr(k, 'hollow', None) and k.hollow(t):
                x, y, a, _ = k.state(t); q = s._box(x, y, 14 * k.s, x0, y0, mx, my, mesh)
                if q: q = tuple(slice(i.start + grow, i.stop + grow) for i in q); u, v = (XX + U)[q] - x, (YY + V)[q] - y; c, n = math.cos(a), math.sin(a); l, w = (v * c - u * n) / k.s, (u * c + v * n) / k.s; Z[q] -= 1.3 * ss(.92, .72, np.abs(w) / (2.05 * np.maximum(1 - np.minimum(np.abs(l) / 14, 1) ** 2.6, 1e-3) ** .8))
        out = dict(V=np.stack([XX + U, YY + V, Z], -1).astype(F32), foam=img, fade=1 - float(fd[grow + 1, grow + 1]))
        dep = np.full(XX.shape, 25.0, F32)
        for l in s.lands: dep = np.minimum(dep, np.where((XX > l.x0) & (XX < l.x[-1]) & (YY > l.y0) & (YY < l.y[-1]), np.maximum(0, -l.grid(l.Z, X, Y)), 25))
        out['depth'] = dep; B = s.B.eval(t + s.t_off).h; out['ripple'] = np.stack([B, A.h], -1)
        return out

    @staticmethod
    def layout(mesh=600, grow=62):
        """Per-vertex foam uv and 'far' weight; constant for a mesh size."""
        i = np.arange(-grow, mesh + grow); u = np.where(i < 0, -.5, np.where(i >= mesh, 1.5, i / (mesh - 1))); U, V = np.meshgrid(u, u)
        r = np.maximum(np.abs(U - .5), np.abs(V - .5)); return np.stack([U, V], -1), ss(.30, .49, r)

    def _box(s, x, y, r, x0, y0, dx, dy, n):
        i0, i1, j0, j1 = max(0, int((x - r - x0) / dx)), min(n, int((x + r - x0) / dx) + 1), max(0, int((y - r - y0) / dy)), min(n, int((y + r - y0) / dy) + 1)
        return np.s_[j0:j1, i0:i1] if i0 < i1 and j0 < j1 else None

    def _damp_grid(s, X, Y, t):
        d = np.ones((len(Y), len(X)), F32)
        for l in s.lands: d *= ss(.2, 5, -l.grid(l.Z, X, Y)) * .85 + .15
        XX, YY = np.meshgrid(X, Y)
        for v in s.vortex: d *= 1 - .8 * v.gain(t) * (1 - ss(.5, 1.0, v.polar(XX, YY)[0] / v.R))
        return d * s.calm(XX, YY, t) if s.calm else d

    def _wake_waves(s, Z, t, x0, y0, dx, dy):
        def one(k):
            v = k.state(t)[3]
            if v < 1.5: return []
            K, o = kelvin(round(v * 2) / 2), []
            for q, d, w, a, m in s.ribbons(k, t, 60 * k.s, x0, y0, dx, dy, Z.shape[1], Z.shape[0]):
                r, c = lin(np.maximum((d / k.s + 24) / .5, 0), len(K), False), lin(w / k.s / .5 + K.shape[1] / 2, K.shape[1], False)
                h = (K[r[0], c[0]] * (1 - c[2]) + K[r[0], c[1]] * c[2]) * (1 - r[2]) + (K[r[1], c[0]] * (1 - c[2]) + K[r[1], c[1]] * c[2]) * r[2]
                o.append((q, np.where(m, h * F32(s.wake * k.s), 0)))
            return o
        for o in POOL.map(one, s.tracks):
            for q, h in o: Z[q] += h

    def _surf(s, F, N, l, xs, ys, t):
        i = np.where((xs > l.x0) & (xs < l.x[-1]))[0]; j = np.where((ys > l.y0) & (ys < l.y[-1]))[0]
        if not len(i) or not len(j): return
        i, j0, n = slice(i[0], i[-1] + 1), j[0], len(j); X = xs[i][None].astype(F32); k = s.surf * min(1.3, .45 + s.rms * 1.3)

        def part(q):
            r = np.s_[j0 + q.start:j0 + q.stop, i]; g = -l.grid(l.D, xs[i], ys[r[0]]); b = l.grid(l.beach, xs[i], ys[r[0]]); Y = ys[r[0]][:, None].astype(F32); m = N[r]
            u = (g + 1.7 * t + 5 * np.sin(X * .045 + Y * .031 + .3 * t) + 2.2 * np.sin(X * .13 - Y * .11 - .2 * t) + 7 * m) / 15; u -= np.floor(u)
            sand = ((1 - u) ** 3 * 1.25 + .28) * (1 - ss(12, 40, g)) + 1.1 * (1 - ss(0, 2.5, g))
            v = blot(X + .6 * t, Y, 83) * .5 + blot(X, Y - .4 * t, 29) * .3; e = np.minimum(np.minimum(X - l.x0, l.x[-1] - X), np.minimum(Y - l.y0, l.y[-1] - Y))
            p = .5 + .5 * np.sin(.9 * t + X * .05 - Y * .04)                                                                             # swell lifting against the rock
            rock = 1.15 * (1 - ss(-.5, np.maximum(1.0 + 1.8 * p + 1.5 * v, .3), g + 1.2 * m)) + (.40 + .22 * v) * (1 - ss(3 + 2 * p, np.maximum(15 + 8 * v, 7), g)) + .42 * np.exp(-((g - 5 - 6 * p - 2 * v) / 2.2) ** 2) * (.8 + v)
            F[r] += np.where(g > -4, k * np.maximum(sand * (.9 + .25 * v) * b + rock * (1 - b), 0) * ss(0, 30, e) * (l.grid(l.foam, xs[i], ys[r[0]]) if getattr(l, 'foam', None) is not None else 1), 0)      # foam: optional map 0..1 of a Land, less surf in still water
        rows(n, part)
