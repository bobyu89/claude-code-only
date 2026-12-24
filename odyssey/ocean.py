"""Ocean for the fleet shot, numpy only, so it runs inside Blender's own Python.

FFT wind sea + dispersive ship wakes (the Kelvin pattern emerges from the deep-water dispersion relation) + advected foam
from hulls, oars, whitecaps and surf.      blender --background --python ocean.py -- WORK
"""
import math, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import layout as L

G = 9.81
F32 = np.float32
SEA0 = 78                                                     # first frame with water in view
WX, WY, DW, X0, Y0 = 1024, 2048, .3, -153.6, 170.0            # wake grid
FX, FY, DF = 2048, 4096, .15                                  # foam grid, same area
TRAIL, WARM = 50.0, 14.0                                      # seconds of foam trail / of full simulation before the shot
STROKE = 1.55
POOL = ThreadPoolExecutor(min(16, os.cpu_count() or 4))


def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def rows(n, f, step=64):
    """Run f(slice) over cache-sized bands of rows on all cores."""
    list(POOL.map(f, [slice(a, min(n, a + step)) for a in range(0, n, step)]))


def lin(pos, n, wrap):
    """Bilinear sampling is separable on grids: returns index and weight along one axis."""
    i = np.floor(pos).astype(int); f = (pos - i).astype(F32)
    return (i % n, (i + 1) % n, f) if wrap else (np.clip(i, 0, n - 1), np.clip(i + 1, 0, n - 1), f)


class Cascade:
    def __init__(self, n, size, kmin, kmax, wdir, seed, V=10.5):
        self.n, self.L = n, size
        k1 = 2 * np.pi / size * np.fft.fftfreq(n, 1 / n)
        kx, ky = np.meshgrid(k1, k1)
        k = np.hypot(kx, ky); k[0, 0] = 1
        c = (kx * math.cos(wdir) + ky * math.sin(wdir)) / k
        P = np.exp(-1 / (k * V * V / G) ** 2) / k ** 4 * np.where(c > 0, c * c, .12 * c * c) * np.exp(-k * k * .0009)
        r = np.random.default_rng(seed).standard_normal((2, n, n))
        h0 = np.where((k >= kmin) & (k < kmax), (r[0] + 1j * r[1]) * np.sqrt(P) / size, 0); h0[0, 0] = 0
        half = np.s_[:, :n // 2 + 1]
        self.a = h0[half].astype(np.complex64)
        self.b = np.conj(np.roll(h0[::-1, ::-1], 1, (0, 1)))[half].astype(np.complex64)
        self.w, self.ux, self.uy = np.sqrt(G * k)[half], (-1j * kx / k)[half].astype(np.complex64), (-1j * ky / k)[half].astype(np.complex64)

    def scale(self, s): self.a *= s; self.b *= s

    def eval(self, t, chop=0.0):
        e = np.exp(1j * self.w * t).astype(np.complex64)
        H = self.a * np.conj(e) + self.b * e
        inv = lambda q: np.fft.irfft2(q, (self.n, self.n)).astype(F32) * F32(self.n * self.n)
        if not chop:
            self.h = inv(H); return self
        self.h, self.dx, self.dy = POOL.map(inv, (H, -chop * self.ux * H, -chop * self.uy * H))
        d = self.n / self.L / 2
        g = lambda q, ax: (np.roll(q, -1, ax) - np.roll(q, 1, ax)) * F32(d)
        self.J = (1 + g(self.dx, 1)) * (1 + g(self.dy, 0)) - g(self.dx, 0) ** 2
        return self

    def grid(self, q, ix, iy):
        """Sample field q on a tensor grid described by lin() tuples."""
        a = q[:, ix[0]] * (1 - ix[2]) + q[:, ix[1]] * ix[2]
        return a[iy[0]] * (1 - iy[2])[:, None] + a[iy[1]] * iy[2][:, None]

    def at(self, q, x, y):
        a, b, f = lin(np.asarray(x) / self.L * self.n, self.n, True); c, d, g = lin(np.asarray(y) / self.L * self.n, self.n, True)
        return (q[c, a] * (1 - f) + q[c, b] * f) * (1 - g) + (q[d, a] * (1 - f) + q[d, b] * f) * g


def lace(n):
    """Tileable cellular lace: 0 on filaments, 1 in cell centres."""
    T = 2 * np.pi
    X, Y = np.meshgrid(np.arange(n) / n, np.arange(n) / n)
    wx = X + .010 * np.sin(T * (3 * Y + 2 * X)) + .006 * np.sin(T * (9 * Y - 5 * X)) + .0025 * np.sin(T * (31 * Y + 17 * X)) + .0012 * np.sin(T * (71 * Y - 53 * X))
    wy = Y + .010 * np.sin(T * (2 * X - 3 * Y) + 1) + .006 * np.sin(T * (11 * X + 4 * Y) + 2) + .0025 * np.sin(T * (37 * X - 13 * Y)) + .0012 * np.sin(T * (67 * X + 59 * Y))

    def cells(c, seed):
        p = np.random.default_rng(seed).random((2, c, c))
        x, y = wx * c, wy * c
        a, b = np.floor(x).astype(int), np.floor(y).astype(int)
        f1, f2 = np.full((n, n), 9.0), np.full((n, n), 9.0)
        for v in (-1, 0, 1):
            for w in (-1, 0, 1):
                q, r = (b + v) % c, (a + w) % c
                d = np.hypot(a + w + p[0][q, r] - x, b + v + p[1][q, r] - y)
                f2 = np.where(d < f1, f1, np.minimum(f2, d)); f1 = np.minimum(f1, d)
        return np.minimum(1, (f2 - f1) * 1.7)
    m = n * DF
    return (.5 * cells(int(m / 2.6), 5) + .3 * cells(int(m / 1.05), 6) + .2 * cells(int(m / 7), 8)).astype(F32)


def axes():
    """Mesh lines: fine over the action, then growing towards the horizon."""
    def grow(x, end, d=.55):
        o = []
        while x < end:
            d *= 1.075; x += d; o.append(x)
        return np.array(o)
    c = np.arange(-190, 190.01, .55); e = grow(c[-1], 9000)
    y = np.arange(172, 775.01, .55)
    return np.concatenate([-e[::-1], c, e]), np.concatenate([y, grow(y[-1], 14000)])


def patch(x, y, r, d, nx, ny):
    """Index window of half size r around a world point, with offsets from that point."""
    i0, i1 = max(0, int((x - r - X0) / d)), min(nx, int((x + r - X0) / d))
    j0, j1 = max(0, int((y - r - Y0) / d)), min(ny, int((y + r - Y0) / d))
    if i0 >= i1 or j0 >= j1:
        return None
    px, py = np.meshgrid((X0 + np.arange(i0, i1) * d - x).astype(F32), (Y0 + np.arange(j0, j1) * d - y).astype(F32))
    return np.s_[j0:j1, i0:i1], px, py


def main(work, only=None):
    import OpenImageIO as oiio
    out = f'{work}/ocean'; os.makedirs(out, exist_ok=True)
    A = Cascade(512, 420, 0, 2 * np.pi / 3.6, 1.95, 11); B = Cascade(512, 47, 2 * np.pi / 3.6, 1e9, 1.75, 12)
    k = .46 / A.eval(0).h.std(); A.scale(k); B.scale(k * 1.5)
    brk = F32(np.quantile(A.eval(40, 1.15).J, .02))           # waves break where the surface folds hardest
    kx, ky = np.meshgrid(2 * np.pi * np.fft.rfftfreq(WX, DW), 2 * np.pi * np.fft.fftfreq(WY, DW))
    k = np.hypot(kx, ky); k[0, 0] = 1; w = np.sqrt(G * k); dt = 1 / L.FPS; hd = dt / 2
    dmp = np.exp(-hd * (.035 + .02 * k * k)); lp = np.exp(-k * k * .05) * k * k / (k * k + .0064) * G * hd      # no basin-scale slosh in the periodic box
    lp[0, 0] = 0
    Cc, Ce, Cp, lp = [q.astype(F32) for q in (np.cos(w * hd) * dmp, k / w * np.sin(w * hd) * dmp, G / w * np.sin(w * hd) * dmp, lp)]
    eta = np.zeros(k.shape, np.complex64); phi = eta.copy()
    F = np.zeros((FY, FX), F32); F2 = F.copy()
    fx, fy = X0 + np.arange(FX) * DF, Y0 + np.arange(FY) * DF
    jx, jy = lin(fx / A.L * A.n, A.n, True), lin(fy / A.L * A.n, A.n, True)
    lc = np.tile(lace(1024), (4, 2)) * F32(.95)
    xs, ys = axes(); XS, YS = np.meshgrid(xs, ys)
    np.concatenate([[len(xs), len(ys)], xs, ys]).astype(F32).tofile(f'{out}/grid.f32')
    ax, ay = lin(xs / A.L * A.n, A.n, True), lin(ys / A.L * A.n, A.n, True)
    wx, wy = lin((xs - X0) / DW, WX, False), lin((ys - Y0) / DW, WY, False)
    win = ((xs >= X0) & (xs < X0 + (WX - 1) * DW))[None] & ((ys >= Y0) & (ys < Y0 + (WY - 1) * DW))[:, None]
    fd = 1 - ss(1.6, 6, np.maximum(np.append(np.diff(xs), 999)[None], np.append(np.diff(ys), 999)[:, None]))
    fd = (fd * np.where(YS > 890, 1, ss(.3, 5, -L.ground(XS, YS)) * .85 + .15)).astype(F32)
    nsh = int((330 - Y0) / DF)                                # rows that can hold surf
    gx, gy = np.meshgrid(fx, fy[:nsh]); gr = L.ground(gx, gy).astype(F32); shore, sdep = gr > -7, np.maximum(0, -gr / .16)
    edge = (ss(0, 12, np.minimum(np.arange(FX), FX - 1 - np.arange(FX)) * DF)[None] * (1 - ss(FY * DF - 40, FY * DF - 2, np.arange(FY) * DF))[:, None]).astype(F32)
    ships = L.fleet(); stroke = [-10 ** 6] * len(ships); rng = np.random.default_rng(3); bobs = []
    n0, n1 = -int(TRAIL * L.FPS), -int(WARM * L.FPS)
    steps = [(f, 3) for f in range(n0, n1, 3)] + [(f, 1) for f in range(n1, L.NF)]      # the old trail is laid down in coarse steps
    T0 = time.time()
    for fr, m in steps:
        t = fr * dt; h = m * dt; full = m == 1
        ramp = float(ss(-WARM, -WARM + 4, t))
        st8 = []
        for s in ships:
            x, y = L.ship_state(s, t); a = math.radians(s['yaw'])
            st8.append((x, y, math.cos(a), math.sin(a), float(ss(.4, 2.5, -L.ground(x, y)))))
        if full:
            src = np.zeros((2, WY, WX), F32)
            for sub in (0, 1):
                for s, (_, _, c, sn, wet) in zip(ships, st8):
                    x, y = L.ship_state(s, t + sub * hd); q = patch(x, y, 24 * s['s'], DW, WX, WY)
                    if q is None: continue
                    l, v = (-q[1] * sn + q[2] * c) / s['s'], (q[1] * c + q[2] * sn) / s['s']
                    src[sub][q[0]] += (.62 * np.exp(-l * l / 98 - v * v / 4.4) + .75 * np.exp(-(l - 12.5) ** 2 / 3 - v * v / 1.6)) * ramp * wet
            for z in POOL.map(lambda q: np.fft.rfft2(q).astype(np.complex64), src):
                phi -= z * lp
                eta, phi = eta * Cc + phi * Ce, phi * Cc - eta * Cp
            wake = np.fft.irfft2(eta, (WY, WX)).astype(F32)
            A.eval(t + 40, 1.15)
            Jx = A.J[:, jx[0]] * (1 - jx[2]) + A.J[:, jx[1]] * jx[2]
        dec, c1 = F32(math.exp(-h / 19)), F32(.045 * m)

        def spread(b):
            v = F[b] * (1 - 4 * c1)
            v[:, 1:] += c1 * F[b][:, :-1]; v[:, :-1] += c1 * F[b][:, 1:]
            v += c1 * (F[np.maximum(np.arange(b.start, b.stop) - 1, 0)] + F[np.minimum(np.arange(b.start, b.stop) + 1, FY - 1)])
            v *= dec
            if full:
                J = Jx[jy[0][b]] * (1 - jy[2][b])[:, None] + Jx[jy[1][b]] * jy[2][b][:, None]
                v += np.maximum(brk - J, 0) * F32(h * 5)
                v += np.repeat(np.repeat(np.clip(wake[b.start // 2:b.stop // 2] - F32(.34), 0, .5) * F32(h * .9), 2, 0), 2, 1)
            np.subtract(v, np.maximum(v - 1, 0) * F32(.2), out=F2[b])
        rows(FY, spread); F, F2 = F2, F
        for i, (s, (x, y, c, sn, wet)) in enumerate(zip(ships, st8)):
            k = s['s']; q = patch(x, y, 22 * k, DF, FX, FY)
            if q is None or not wet: continue
            l, v = (-q[1] * sn + q[2] * c) / k, np.abs(q[1] * c + q[2] * sn) / k
            u = np.clip(np.abs(l / 14.2), 0, 1)
            e = v - 2.05 * (1 - u ** 2.6) ** .8
            a = np.where((u < 1) & (e > -.4) & (e < .75), (.12 + .75 * ss(5, 13, l)) * (1 - e / .75), 0)
            a += np.where((l < -12) & (l > -17.5), 1.15 * np.exp(-v * v / 1.7), 0)
            arm = v - (13.6 - l) * .34
            a += np.where((l < 13.8) & (l > 3), .95 * np.exp(-arm * arm / .16) * ss(3, 11, l), 0)
            F[q[0]] = np.minimum(1.5, F[q[0]] + a * F32(wet * h * 5))
            n = math.floor(t / STROKE + s['phase'])
            if n != stroke[i]:
                stroke[i] = n
                for side in (-1, 1):
                    for o in range(22):
                        r = rng.random(2) - .5
                        lo, wo = (-9.6 + o * .93 + r[0] * .3) * k, side * (5.1 + r[1] * .5) * k
                        p = patch(x - lo * sn + wo * c, y + lo * c + wo * sn, 1.3, DF, FX, FY)
                        if p: F[p[0]] = np.minimum(1.5, F[p[0]] + 1.15 * wet * np.exp(-(p[1] ** 2 + p[2] ** 2) / (.5 * k) ** 2))
        if fr < 0: continue
        row = []
        for x, y, c, sn, _ in st8:
            H = lambda l, w: float(A.at(A.h, x - l * sn + w * c, y + l * c + w * sn))
            b, e, p, q = H(9, 0), H(-9, 0), H(0, -3.5), H(0, 3.5)
            row += [(b + e + H(0, 0) * 2 + p + q) / 6, math.atan2(b - e, 18) * .8, math.atan2(p - q, 7) * .55]
        bobs.append(row)
        if fr < SEA0 or (only and fr not in only): continue
        img = np.empty((FY, FX), np.uint8)

        def paint(b):
            v = F[b].copy(); n = lc[b]
            if b.start < nsh:
                q = slice(b.start, min(b.stop, nsh)); z = q.stop - q.start
                g = sdep[q]; X = gx[q]
                u = (g + 1.7 * t + 5 * np.sin(X * .045 + .3 * t) + 2.2 * np.sin(X * .13 - .2 * t) + 7 * n[:z] / .95) / 15; u -= np.floor(u)
                v[:z] += np.where(shore[q], ((1 - u) ** 3 * 1.25 + .28) * (1 - ss(12, 40, g)) + 1.1 * (1 - ss(0, 2.5, g)), 0)
            v *= edge[b]
            img[FY - b.stop:FY - b.start] = (255 * np.maximum(ss(n - .04, n + .5, v) * np.minimum(1, .4 + .55 * v), .07 * ss(.02, .5, v)))[::-1]
        rows(FY, paint)
        h_ = A.grid(A.h, ax, ay) * fd + 1.15 * A.grid(wake, wx, wy) * win
        np.stack([A.grid(A.dx, ax, ay) * fd, A.grid(A.dy, ax, ay) * fd, h_], -1).astype(np.float16).tofile(f'{out}/{fr:04d}_d.f16')
        B.eval(t + 40).h.astype(np.float16).tofile(f'{out}/{fr:04d}_b.f16')
        sp = oiio.ImageSpec(FX, FY, 1, 'uint8'); sp.attribute('compression', 'zip'); sp.attribute('tiff:zipquality', 1)
        o = oiio.ImageOutput.create('x.tif'); o.open(f'{out}/{fr:04d}_foam_tmp.tif', sp); o.write_image(img[..., None]); o.close()
        os.replace(f'{out}/{fr:04d}_foam_tmp.tif', f'{out}/{fr:04d}_foam.tif')
        if fr % 24 == 0:
            print(f'OCEAN {fr}/{L.NF} wake max {np.abs(wake).max():.2f} m, ripple rms {B.h.std():.3f} m, foam {F.mean():.3f}, {time.time() - T0:.0f}s', flush=True)
    np.savetxt(f'{out}/ships.txt', bobs, fmt='%.5f')
    print(f'OCEAN done in {time.time() - T0:.0f}s', flush=True)


if __name__ == '__main__':
    a = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    main(a[0], set(map(int, a[1].split(','))) if len(a) > 1 else None)
