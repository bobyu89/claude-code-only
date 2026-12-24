"""Composite: beauty + C++ volumes + Three.js embers -> motion blur, bloom, film grade.

Needs only numpy and OpenImageIO, both bundled with Blender:
    blender --background --python compose.py -- WORK depth TAG frames...          extract depth for the volume pass
    blender --background --python compose.py -- WORK final TAG OUTDIR frames...   write graded PNGs
"""
import functools, math, os, sys, time
import numpy as np
import OpenImageIO as oiio
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import layout as L


# ------------------------------------------------------------------ image helpers
def pixels(p):
    """All channels of all parts of an image file as {name: 2-D float array}."""
    f = oiio.ImageInput.open(p)
    if f is None:
        raise RuntimeError(oiio.geterror())
    ch, i = {}, 0
    while f.seek_subimage(i, 0):
        d = f.read_image(i, 0, 0, f.spec().nchannels, oiio.FLOAT)
        for k, n in enumerate(f.spec().channelnames):
            ch[n] = d[..., k]
        i += 1
    f.close()
    return ch


def read(p):
    ch = pixels(p)
    rgb = np.stack([next(v for k, v in ch.items() if k.endswith(f'Combined.{c}')) for c in 'RGB'], -1)
    z = next(v for k, v in ch.items() if 'epth' in k)
    return np.nan_to_num(rgb, nan=0, posinf=50), np.nan_to_num(z, nan=1e6, posinf=1e6)


def write_png(p, a):
    o = oiio.ImageOutput.create(p); s = oiio.ImageSpec(a.shape[1], a.shape[0], 3, 'uint8'); s.attribute('oiio:ColorSpace', 'sRGB'); s.attribute('png:compressionLevel', 3)
    if not o.open(p, s) or not o.write_image(np.ascontiguousarray(a)) or not o.close():
        raise RuntimeError(o.geterror())


@functools.lru_cache(None)
def taps(kind, n, m):
    """Resampling n -> m samples as (index, weight) tables of shape (taps, m)."""
    r = n / m; c = (np.arange(m) + .5) * r - .5
    if kind == 'area':
        k = int(math.ceil(r)) + 1; i = np.floor(np.arange(m) * r + 1e-9).astype(int)[None] + np.arange(k)[:, None]
        w = np.clip(np.minimum(i + 1, (np.arange(m) + 1) * r) - np.maximum(i, np.arange(m) * r), 0, None) / r
    else:
        h = dict(linear=1, cubic=2, lanczos=4)[kind]
        i = np.floor(c).astype(int)[None] + np.arange(1 - h, h + 1)[:, None]; x = np.abs(c - i)
        if kind == 'linear': w = 1 - x
        elif kind == 'cubic': w = np.where(x <= 1, (1.25 * x - 2.25) * x * x + 1, ((-.75 * x + 3.75) * x - 6) * x + 3)
        else: w = np.sinc(x) * np.sinc(x / 4)
        w = w / w.sum(0)
    return np.clip(i, 0, n - 1), w.astype(np.float32)


def resize(img, size, kind):
    for ax, m in ((0, size[1]), (1, size[0])):
        if img.shape[ax] == m: continue
        i, w = taps(kind, img.shape[ax], m)
        sh = [1] * img.ndim; sh[ax] = m
        img = sum(np.take(img, a, ax) * b.reshape(sh) for a, b in zip(i, w))
    return img


def conv(img, kern, ax):
    """1-D convolution with a symmetric kernel and mirrored borders."""
    r = len(kern) // 2; n = img.shape[ax]
    p = np.pad(img, [(r, r) if a == ax else (0, 0) for a in range(img.ndim)], mode='reflect')
    at = lambda o: p[(slice(None),) * ax + (slice(o, o + n),)]
    out = at(r) * kern[r]
    for k in range(r):
        out += (at(k) + at(2 * r - k)) * kern[k]
    return out


def blur(img, sx, sy=None):
    for ax, s in ((0, sx if sy is None else sy), (1, sx)):
        r = (int(round(s * 8 + 1)) | 1) // 2
        k = np.exp(-.5 * (np.arange(-r, r + 1) / s) ** 2)
        img = conv(img, (k / k.sum()).astype(np.float32), ax)
    return img


def box(img, n):
    k = np.full(n, 1 / n, np.float32)
    return conv(conv(img, k, 0), k, 1)


def spread(img, op):
    """3x3 dilate (np.maximum) or erode (np.minimum)."""
    for ax in (0, 1):
        p = np.pad(img, [(1, 1) if a == ax else (0, 0) for a in range(img.ndim)], mode='edge'); n = img.shape[ax]
        at = lambda o: p[(slice(None),) * ax + (slice(o, o + n),)]
        img = op(op(at(0), at(1)), at(2))
    return img


def sample(img, u, v, kind='linear', wrap=False):
    """Look up img at float pixel positions; borders are repeated (or wrapped)."""
    h, w = img.shape[:2]; f = img.reshape(h * w, -1)
    if kind == 'nearest':
        return img[np.clip(np.rint(v), 0, h - 1).astype(np.int32), np.clip(np.rint(u), 0, w - 1).astype(np.int32)]
    a, b = np.floor(u), np.floor(v); x, y = (u - a).astype(np.float32), (v - b).astype(np.float32); a, b = a.astype(np.int32), b.astype(np.int32)
    if kind == 'linear': o, c = (0, 1), lambda t: (1 - t, t)
    else: o, c = (-1, 0, 1, 2), lambda t: [(((-.75 * q + 3.75) * q - 6) * q + 3) if far else ((1.25 * q - 2.25) * q * q + 1) for q, far in ((1 + t, 1), (t, 0), (1 - t, 0), (2 - t, 1))]
    fit = (lambda i, n: i % n) if wrap else (lambda i, n: np.clip(i, 0, n - 1))
    X = [fit(a + i, w) for i in o]; out = 0
    for j, wy in zip(o, c(y)):
        row = fit(b + j, h) * w
        for i, wx in zip(X, c(x)):
            out = out + np.take(f, row + i, 0) * (wx * wy)[..., None]
    return out if img.ndim == 3 else out[..., 0]


CAM = L.camera()


def velocity(z, fr):
    """Per-pixel screen motion (pixels per frame) from depth reprojection into the neighbouring frame."""
    h, w = z.shape
    f2 = min(fr + 1, L.NF - 1); f1 = f2 - 1
    tx = L.SENSOR / 2 / L.LENS; ty = tx * h / w
    x, y = np.meshgrid((np.arange(w) + .5) / w * 2 - 1, 1 - (np.arange(h) + .5) / h * 2)
    d = np.minimum(z, 9000)
    pc = np.stack([x * tx * d, y * ty * d, -d], -1)
    M1, M2 = L.cam_matrix(CAM[f1]), L.cam_matrix(CAM[f2])
    q = (pc @ M1.T + CAM[f1][:3] - CAM[f2][:3]) @ M2
    zz = np.maximum(-q[..., 2], .5)
    u = (q[..., 0] / zz / tx - x) * w / 2
    v = -(q[..., 1] / zz / ty - y) * h / 2
    return u.astype(np.float32), v.astype(np.float32)


def temporal(img, z, fr, load, k=.85):
    """Average with depth-reprojected neighbour frames; samples are clamped to the local colour range so moving things do not ghost."""
    h, w = z.shape
    tx = L.SENSOR / 2 / L.LENS; ty = tx * h / w
    x, y = np.meshgrid((np.arange(w) + .5) / w * 2 - 1, 1 - (np.arange(h) + .5) / h * 2)
    d = np.minimum(z, 20000)
    P = np.stack([x * tx * d, y * ty * d, -d], -1) @ L.cam_matrix(CAM[fr]).T + CAM[fr][:3]
    lo, hi = spread(img, np.minimum), spread(img, np.maximum)
    acc, ws = img.copy(), np.ones((h, w), np.float32)
    for f2 in (fr - 1, fr + 1):
        n = load(f2)
        if n is None:
            continue
        q = (P - CAM[f2][:3]) @ L.cam_matrix(CAM[f2])
        zz = np.maximum(-q[..., 2], .5)
        u = ((q[..., 0] / zz / tx + 1) * w / 2 - .5).astype(np.float32)
        v = ((1 - q[..., 1] / zz / ty) * h / 2 - .5).astype(np.float32)
        c = sample(n[0], u, v, 'cubic')
        zn = sample(np.minimum(n[1], 20000), u, v, 'nearest')
        ok = (np.abs(zn - zz) < .012 * zz + .25) & (u > 0) & (v > 0) & (u < w - 1) & (v < h - 1)
        wt = ok.astype(np.float32) * k
        acc += np.clip(c, lo, hi) * wt[..., None]
        ws += wt
    return acc / ws[..., None]


def motion_blur(img, z, fr, shutter=.34):
    u, v = velocity(z, fr)
    u, v = box(u, 5), box(v, 5)
    h, w = z.shape
    n = int(np.clip(np.percentile(np.hypot(u, v), 98) * shutter * 1.4, 9, 45)) | 1        # about one sample per pixel of travel
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    out = np.zeros_like(img)
    for s in map(float, np.linspace(-.5, .5, n)):
        out += sample(img, X + u * s * shutter, Y + v * s * shutter)
    return out / n


def bloom(img):
    h, w = img.shape[:2]
    b = np.maximum(img - .9, 0)
    b = b / (1 + b.max(-1, keepdims=True) * .05)
    out = np.zeros_like(img)
    for k, g in [(2, .34), (4, .26), (8, .20), (16, .16), (32, .12)]:
        s = resize(b, (max(8, w // k), max(8, h // k)), 'area')
        s = blur(s, 1.7)
        out += g * resize(s, (w, h), 'cubic')
    st = resize(b, (w // 2, h // 2), 'area')       # faint anamorphic streak
    st = blur(st, w / 34, .6)
    st = resize(st, (w, h), 'linear') * np.array([.55, .75, 1.0], np.float32)
    return img + .42 * out + .05 * st


def film(x):
    """Hable-style shoulder on a soft hue-preserving mix, so flames roll to yellow-white and not to clipped orange."""
    def c(v):
        return np.clip(v * (2.51 * v + .03) / (v * (2.43 * v + .59) + .14), 0, 1)
    lum = x.max(-1, keepdims=True)
    sat = c(x * .62)
    tl = c(lum * .62)
    pres = x / np.maximum(lum, 1e-6) * tl
    return .62 * sat + .38 * (pres + (1 - pres) * np.clip((lum - 6) / 30, 0, 1) ** 1.0)


def grade(img, fr, up=None):
    t = fr / L.FPS
    img = img * (1.45 + .85 * L.smooth(3.4, 4.6, t) - .60 * L.smooth(7.4, 9.0, t))      # open up a little for the dark crossing
    a = film(img)
    lum = (a @ np.array([.2126, .7152, .0722], np.float32))[..., None]
    sh = np.clip(1 - lum * 3.2, 0, 1)
    a = a + sh * np.array([.000, .0035, .0085], np.float32)               # teal in the shadows
    a = lum + (a - lum) * 1.10
    a = np.clip(a, 0, 1) ** (1 / 2.2)
    a = a + (a - .42) * .10 * (1 - np.abs(2 * a - 1))                      # mild contrast
    h, w = a.shape[:2]
    if up and (w, h) != up:
        a = resize(a, up, 'lanczos')
        a = a + .55 * (a - blur(a, 1.15))
        h, w = up[1], up[0]
    X, Y = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
    r2 = (X * X * .8 + Y * Y * .75)
    a = a.astype(np.float32) * (1 - .30 * np.clip(r2, 0, 1.6) ** 1.35)[..., None]
    g = np.random.default_rng(fr).standard_normal((h, w)).astype(np.float32)
    g = blur(g, .75) * 1.5
    a = a + (g * .013)[..., None] * (1.15 - a)
    fade = min(1, (fr + 2) / 9)
    return np.clip(a * fade, 0, 1)


def fbm(x, y, seed, octaves=6):
    rng = np.random.default_rng(seed)
    out, a = np.zeros(x.shape, np.float32), .5
    for o in range(octaves):
        g = rng.random((64, 64), np.float32)
        u, v = (x * 2 ** o) % 64, (y * 2 ** o) % 64
        out += a * sample(g, u.astype(np.float32), v.astype(np.float32), wrap=True)
        a *= .52
    return out


def cloudbank(img, z, fr):
    """Storm wall on the horizon, computed in view angles, plus aerial haze that melts the sea line into it."""
    if CAM[fr][1] < 60:                      # still above the city, no open water in frame
        return img
    h, w = z.shape
    tx = L.SENSOR / 2 / L.LENS; ty = tx * h / w
    x, y = np.meshgrid((np.arange(w) + .5) / w * 2 - 1, 1 - (np.arange(h) + .5) / h * 2)
    d = np.stack([x * tx, y * ty, -np.ones_like(x)], -1) @ L.cam_matrix(CAM[fr]).T
    az = np.degrees(np.arctan2(d[..., 0], d[..., 1])); el = np.degrees(np.arctan2(d[..., 2], np.hypot(d[..., 0], d[..., 1])))
    t = fr / L.FPS
    wx = fbm(az * .11 + 20, el * .16 + 9, 3) * 3.4
    n = fbm(az * .16 + wx + .05 * t + 20, el * .42 + wx * .7 + 5, 4)
    n2 = fbm(az * .16 + wx + .05 * t + 20.10, el * .42 + wx * .7 + 5.22, 4)      # offset towards the moon for shading
    body = np.clip((n - .30) / .34, 0, 1)
    lit = np.clip((n - n2) * 5.5 + .42, 0, 1) * body
    moon = np.exp(-((az - 10) / 24) ** 2)
    c = np.array([.0075, .0115, .018]) + (lit * (.018 + .052 * moon))[..., None] * np.array([.62, .82, 1.05])
    rain = np.clip(1 - el / 2.6, 0, 1) * (.35 + .65 * fbm(az * .9 + el * .10 + 30, el * .02 + 3, 8, 3))
    c = c * (1 - .55 * rain[..., None]) + np.array([.010, .015, .023]) * .55 * rain[..., None]
    f = L.lightning(t)
    bx = 7.0 if t < 9.6 else -13.0
    c = c + (f * np.exp(-((az - bx) / 9) ** 2 - ((el - 4) / 6) ** 2) * (.06 + .55 * lit + .22 * body))[..., None] * np.array([.70, .82, 1.0])
    sky = (z > 1e5).astype(np.float32)
    sky = np.where(z > 3500, spread(sky, np.maximum), sky)      # the row that straddles the horizon belongs to the sky
    sky = blur(sky, .6)[..., None]
    zz = np.minimum(z, 14000)
    haze = (1 - np.exp(-np.maximum(zz - 700, 0) / 5200))[..., None] * (1 - sky) * .85
    hc = np.array([.0095, .0145, .022]) + (moon * .004)[..., None] * np.array([.7, .85, 1]) + (f * .010 * np.exp(-((az - bx) / 10) ** 2))[..., None]
    # far water mirrors the storm wall: darken it with distance and break it up with foreshortened swell
    gx, gy = CAM[fr][0] + d[..., 0] * zz, CAM[fr][1] + d[..., 1] * zz
    hgt = CAM[fr][2] + d[..., 2] * zz
    sea = (hgt < 1.6) * (1 - sky[..., 0]) * L.smooth(225, 320, gy)
    # foam far from the burning city turns from firelight to moonlight; saturated lamp reflections keep their colour
    lum = img @ np.array([.2126, .7152, .0722])
    rb = img[..., 0] / np.maximum(img[..., 2], 1e-4)
    warm = sea * L.smooth(.62, 1.0, rb) * (1 - L.smooth(2.6, 5.0, rb)) * .82
    img = img * (1 - warm[..., None]) + (lum * warm)[..., None] * np.array([.80, .99, 1.22])
    far = np.clip((zz - 140) / 900, 0, 1) ** .7 * sea
    sw = fbm(gx * .011 + gy * .002, gy * .030 - t * .12, 12, 5) - .5 + .8 * (fbm(gx * .0016, gy * .0042, 13, 4) - .5)
    img = img * (1 - far * (1 - np.clip(.20 + 1.15 * sw * np.exp(-zz / 5000), .05, .9)))[..., None]
    img = img * (1 + (f * 2.2 * np.exp(-((az - bx) / 5) ** 2) * np.clip((zz - 60) / 500, 0, 1))[..., None] * np.array([.8, .9, 1]))   # flash glittering on the water
    img = img * (1 - haze) + hc * haze
    return (img * (1 - sky) + c * sky).astype(np.float32)


def storm(img, z, fr):
    """Forked lightning beyond the horizon, projected from world space and hidden by nearer geometry."""
    t = fr / L.FPS
    k = L.lightning(t)
    if k < .01:
        return img
    h, w = z.shape
    rng = np.random.default_rng(5 if t < 9.6 else 6)
    x0 = 800 if t < 9.6 else -1500
    M, C = L.cam_matrix(CAM[fr]), CAM[fr][:3]
    lay = np.zeros((h * 2, w * 2), np.float32)

    def px(p):
        q = (np.asarray(p, float) - C) @ M
        f = w / 2 / (L.SENSOR / 2 / L.LENS)
        return np.array([(w / 2 + q[0] / -q[2] * f) * 2, (h / 2 - q[1] / -q[2] * f) * 2])

    def line(a, b, br, wd):
        x0, y0 = np.maximum(np.floor(np.minimum(a, b)) - 2, 0).astype(int)
        x1, y1 = np.minimum(np.ceil(np.maximum(a, b)) + 3, (w * 2, h * 2)).astype(int)
        if x0 >= x1 or y0 >= y1: return
        X, Y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1)); d = b - a
        s = np.clip(((X - a[0]) * d[0] + (Y - a[1]) * d[1]) / max(d @ d, 1e-6), 0, 1)
        c = br * np.clip(wd / 2 + .5 - np.hypot(X - a[0] - s * d[0], Y - a[1] - s * d[1]), 0, 1)
        lay[y0:y1, x0:x1] = np.maximum(lay[y0:y1, x0:x1], c)

    def bolt(x, zt, zb, wd, br):
        path = np.array([x + 180., x])                    # fractal midpoint displacement
        amp = 150.0
        for _ in range(6):
            mid = (path[1:] + path[:-1]) / 2 + rng.normal(0, amp * .42, len(path) - 1)
            path = np.insert(path, np.arange(1, len(path)), mid)
            amp *= .56
        n = len(path)
        zz = np.linspace(zt, zb, n)
        for i in range(n - 1):
            line(px((path[i], 6500, zz[i])), px((path[i + 1], 6500, zz[i + 1])), br, wd)
            if wd > 1 and rng.random() < .11:
                bolt_b(path[i], zz[i], br * .45)

    def bolt_b(x, zt, br):
        d = rng.choice([-1, 1]) * rng.uniform(16, 34)
        p, q = x, zt
        for _ in range(rng.integers(5, 12)):
            p2, q2 = p + d + rng.normal(0, 16), q - rng.uniform(10, 34)
            line(px((p, 6500, q)), px((p2, 6500, max(q2, 0))), br, 1)
            p, q = p2, q2
    bolt(x0, 1300, 0, 2, 1.0)
    core = blur(resize(lay, (w, h), 'area'), .62)
    core *= blur((z > 4500).astype(np.float32), .7)
    halo = blur(core, 7) * 2.2 + resize(blur(resize(core, (w // 4, h // 4), 'area'), 8.5), (w, h), 'cubic') * 7
    return img + ((core * 9 + halo * .55) * min(k, 1.2))[..., None] * np.array([.72, .84, 1.0], np.float32)


def final(work, tag, fr, up=True):
    def load(f):
        q = f'{work}/{tag}/{f:04d}.exr'
        return read(q) if 0 <= f < L.NF and os.path.exists(q) else None
    img, z = load(fr)
    h, w = z.shape
    up = (w * 3 // 2, h * 3 // 2) if up else None          # 1280x720 -> 1920x1080
    img = cloudbank(temporal(img, z, fr, load), z, fr)
    p = f'{work}/vol/{fr:04d}.exr'
    if os.path.exists(p):
        v = pixels(p); v = resize(np.stack([v[c] for c in 'RGBY'], -1), (w, h), 'area')      # Y holds the transmittance
        img = img * v[..., 3:] + blur(v[..., :3], .6)
    img = storm(img, z, fr)
    img = motion_blur(img, z, fr)
    e = f'{work}/embers/{fr:04d}.jpg'
    if os.path.exists(e):
        q = pixels(e); q = resize(np.stack([q[c] for c in 'RGB'], -1), (w, h), 'area') ** 2.2
        img = img + q * 5.5
    return grade(bloom(img), fr, up)


if __name__ == '__main__':
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    work, mode, tag = argv[:3]
    if mode == 'depth':
        os.makedirs(f'{work}/depth', exist_ok=True)
        for f in map(int, argv[3:]):
            read(f'{work}/{tag}/{f:04d}.exr')[1].tofile(f'{work}/depth/{f:04d}.f32')
    else:
        out = argv[3]
        os.makedirs(out, exist_ok=True)
        for f in map(int, argv[4:]):
            t = time.time()
            write_png(f'{out}/{f:04d}_tmp.png', (final(work, tag, f) * 255 + .5).astype(np.uint8))
            os.replace(f'{out}/{f:04d}_tmp.png', f'{out}/{f:04d}.png')
            print(f'COMP {f} {time.time() - t:.1f}s', flush=True)
