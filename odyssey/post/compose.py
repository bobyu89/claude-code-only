"""Composite: beauty + C++ volumes + Three.js embers -> motion blur, bloom, film grade.

python compose.py WORK depth TAG frames...        extract depth for the volume pass
python compose.py WORK final TAG OUTDIR frames...  write graded PNGs
"""
import math, os, sys
import cv2
import numpy as np
import OpenEXR
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import layout as L

cv2.setNumThreads(1)


def read(p):
    f = OpenEXR.File(p, separate_channels=True)
    ch = {}
    for part in f.parts:
        for k, c in part.channels.items():
            ch[k] = c.pixels
    g = lambda s: next(v for k, v in ch.items() if k.endswith(s) and (s.startswith('Combined') or 'epth' in k)).astype(np.float32)
    rgb = np.stack([g(f'Combined.{c}') for c in 'RGB'], -1)
    z = next(v for k, v in ch.items() if 'epth' in k).astype(np.float32)
    return np.nan_to_num(rgb, nan=0, posinf=50), np.nan_to_num(z, nan=1e6, posinf=1e6)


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
    ker = np.ones((3, 3), np.uint8)
    lo, hi = cv2.erode(img, ker), cv2.dilate(img, ker)
    acc, ws = img.copy(), np.ones((h, w), np.float32)
    for f2 in (fr - 1, fr + 1):
        n = load(f2)
        if n is None:
            continue
        q = (P - CAM[f2][:3]) @ L.cam_matrix(CAM[f2])
        zz = np.maximum(-q[..., 2], .5)
        u = ((q[..., 0] / zz / tx + 1) * w / 2 - .5).astype(np.float32)
        v = ((1 - q[..., 1] / zz / ty) * h / 2 - .5).astype(np.float32)
        c = cv2.remap(n[0], u, v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        zn = cv2.remap(np.minimum(n[1], 20000), u, v, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
        ok = (np.abs(zn - zz) < .012 * zz + .25) & (u > 0) & (v > 0) & (u < w - 1) & (v < h - 1)
        wt = ok.astype(np.float32) * k
        acc += np.clip(c, lo, hi) * wt[..., None]
        ws += wt
    return acc / ws[..., None]


def motion_blur(img, z, fr, shutter=.34):
    u, v = velocity(z, fr)
    u, v = cv2.blur(u, (5, 5)), cv2.blur(v, (5, 5))
    h, w = z.shape
    n = int(np.clip(np.percentile(np.hypot(u, v), 98) * shutter * 1.4, 9, 45)) | 1        # about one sample per pixel of travel
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    out = np.zeros_like(img)
    for s in map(float, np.linspace(-.5, .5, n)):
        out += cv2.remap(img, X + u * s * shutter, Y + v * s * shutter, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out / n


def bloom(img):
    h, w = img.shape[:2]
    b = np.maximum(img - .9, 0)
    b = b / (1 + b.max(-1, keepdims=True) * .05)
    out = np.zeros_like(img)
    for k, g in [(2, .34), (4, .26), (8, .20), (16, .16), (32, .12)]:
        s = cv2.resize(b, (max(8, w // k), max(8, h // k)), interpolation=cv2.INTER_AREA)
        s = cv2.GaussianBlur(s, (0, 0), 1.7)
        out += g * cv2.resize(s, (w, h), interpolation=cv2.INTER_CUBIC)
    st = cv2.resize(b, (w // 2, h // 2), interpolation=cv2.INTER_AREA)       # faint anamorphic streak
    st = cv2.GaussianBlur(st, (0, 0), sigmaX=w / 34, sigmaY=.6)
    st = cv2.resize(st, (w, h)) * np.array([.55, .75, 1.0], np.float32)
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
        a = cv2.resize(a, up, interpolation=cv2.INTER_LANCZOS4)
        a = a + .55 * (a - cv2.GaussianBlur(a, (0, 0), 1.15))
        h, w = up[1], up[0]
    X, Y = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
    r2 = (X * X * .8 + Y * Y * .75)
    a = a.astype(np.float32) * (1 - .30 * np.clip(r2, 0, 1.6) ** 1.35)[..., None]
    g = np.random.default_rng(fr).standard_normal((h, w)).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), .75) * 1.5
    a = a + (g * .013)[..., None] * (1.15 - a)
    fade = min(1, (fr + 2) / 9)
    return np.clip(a * fade, 0, 1)


def fbm(x, y, seed, octaves=6):
    rng = np.random.default_rng(seed)
    out, a = np.zeros(x.shape, np.float32), .5
    for o in range(octaves):
        g = rng.random((64, 64), np.float32)
        u, v = (x * 2 ** o) % 64, (y * 2 ** o) % 64
        out += a * cv2.remap(np.pad(g, ((0, 2), (0, 2)), mode='wrap'), u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR)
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
    sky = (z > 1e5).astype(np.uint8)
    sky = np.where(z > 3500, cv2.dilate(sky, np.ones((3, 3), np.uint8)), sky)      # the row that straddles the horizon belongs to the sky
    sky = cv2.GaussianBlur(sky.astype(np.float32), (0, 0), .6)[..., None]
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
        return int((w / 2 + q[0] / -q[2] * f) * 2 * 16), int((h / 2 - q[1] / -q[2] * f) * 2 * 16)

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
            cv2.line(lay, px((path[i], 6500, zz[i])), px((path[i + 1], 6500, zz[i + 1])), br, wd, cv2.LINE_AA, 4)
            if wd > 1 and rng.random() < .11:
                bolt_b(path[i], zz[i], br * .45)

    def bolt_b(x, zt, br):
        d = rng.choice([-1, 1]) * rng.uniform(16, 34)
        p, q = x, zt
        for _ in range(rng.integers(5, 12)):
            p2, q2 = p + d + rng.normal(0, 16), q - rng.uniform(10, 34)
            cv2.line(lay, px((p, 6500, q)), px((p2, 6500, max(q2, 0))), br, 1, cv2.LINE_AA, 4)
            p, q = p2, q2
    bolt(x0, 1300, 0, 2, 1.0)
    core = cv2.GaussianBlur(cv2.resize(lay, (w, h), interpolation=cv2.INTER_AREA), (0, 0), .62)
    core *= cv2.GaussianBlur((z > 4500).astype(np.float32), (0, 0), .7)
    halo = cv2.GaussianBlur(core, (0, 0), 7) * 2.2 + cv2.GaussianBlur(core, (0, 0), 34) * 7
    return img + ((core * 9 + halo * .55) * min(k, 1.2))[..., None] * np.array([.72, .84, 1.0], np.float32)


def final(work, tag, fr, up=(1920, 1080)):
    def load(f):
        q = f'{work}/{tag}/{f:04d}.exr'
        return read(q) if 0 <= f < L.NF and os.path.exists(q) else None
    img, z = load(fr)
    h, w = z.shape
    img = cloudbank(temporal(img, z, fr, load), z, fr)
    p = f'{work}/vol/{fr:04d}.f32'
    if os.path.exists(p):
        v = np.fromfile(p, np.float32).reshape(h, w, 4)
        v = np.concatenate([cv2.GaussianBlur(v[..., :3], (0, 0), .6), v[..., 3:]], -1)
        img = img * v[..., 3:] + v[..., :3]
    img = storm(img, z, fr)
    img = motion_blur(img, z, fr)
    e = f'{work}/embers/{fr:04d}.png'
    if os.path.exists(e):
        q = cv2.cvtColor(cv2.imread(e), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        q = cv2.resize(q, (w, h), interpolation=cv2.INTER_AREA) ** 2.2
        img = img + q * 5.5
    return grade(bloom(img), fr, up)


if __name__ == '__main__':
    work, mode, tag = sys.argv[1:4]
    if mode == 'depth':
        os.makedirs(f'{work}/depth', exist_ok=True)
        for f in map(int, sys.argv[4:]):
            read(f'{work}/{tag}/{f:04d}.exr')[1].tofile(f'{work}/depth/{f:04d}.f32')
    else:
        out = sys.argv[4]
        os.makedirs(out, exist_ok=True)
        for f in map(int, sys.argv[5:]):
            a = final(work, tag, f)
            cv2.imwrite(f'{out}/{f:04d}.png', cv2.cvtColor((a * 255 + .5).astype(np.uint8), cv2.COLOR_RGB2BGR))
