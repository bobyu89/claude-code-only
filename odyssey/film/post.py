"""Composite of a segment: beauty + volumes + sparks -> motion blur, bloom, grade, fades, dissolves (numpy + OpenImageIO, as compose.py).

    blender --background --python post.py -- SEGMENT WORK TAG OUTDIR [frames...]       writes OUTDIR/0000.png ...
Nothing is blended or blurred across a cut: neighbours and motion come from the same shot only.
"""
import math, os, sys, time
import numpy as np
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'post')]
import cam, seg
from cam import SENSOR, matrix, smooth
from compose import bloom, blur, box, fbm, film, pixels, read, resize, sample, spread, write_png

# Every value may be a number or a function of t. sky: None = the HDRI as rendered, or a dict for bank().
GRADE = dict(exposure=2.0, tint=(1, 1, 1), saturation=1.10, contrast=.10, shadows=(.000, .0035, .0085), bloom=1.0, vignette=.30, grain=.013, sharpen=.55, shutter=.34, near=0,       # near: what is closer than this many metres flies by itself (P8) and gets only the camera blur of that distance
             haze=None,            # (start m, scale m, strongest 0..1, colour)
             sky=None, flash=.35)  # flash: how much lightning lifts the whole picture


def lens(v): return SENSOR / 2 / v[5]


def world_dirs(v, w, h):
    tx = lens(v); x, y = np.meshgrid((np.arange(w) + .5) / w * 2 - 1, 1 - (np.arange(h) + .5) / h * 2)
    return np.stack([x * tx, y * tx * h / w, -np.ones_like(x)], -1) @ matrix(v).T


def project(P, v, w, h):
    q = (P - v[:3]) @ matrix(v); z = np.maximum(-q[..., 2], .5); k = w / 2 / lens(v)
    return w / 2 + q[..., 0] / z * k, h / 2 - q[..., 1] / z * k, z


def temporal(img, z, C, i, load, k=.85):
    """Average with the neighbour pictures of the same shot, reprojected through depth and clamped to the local colour range."""
    h, w = z.shape; v = C.view(i); P = world_dirs(v, w, h) * np.minimum(z, 20000)[..., None] + v[:3]; lo, hi = spread(img, np.minimum), spread(img, np.maximum)
    acc, ws = img.copy(), np.ones((h, w), np.float32)
    for j in (i - 1, i + 1):
        n = load(j)
        if n is None: continue
        x, y, zz = project(P, C.view(j), w, h); x, y = (x - .5).astype(np.float32), (y - .5).astype(np.float32)
        ok = (np.abs(sample(np.minimum(n[1], 20000), x, y, 'nearest') - zz) < .012 * zz + .25) & (x > 0) & (y > 0) & (x < w - 1) & (y < h - 1)
        wt = ok.astype(np.float32) * k; acc += np.clip(sample(n[0], x, y, 'cubic'), lo, hi) * wt[..., None]; ws += wt
    return acc / ws[..., None]


def motion_blur(img, z, C, i, shutter, near=0):
    """Camera motion around this picture; the path is defined past both ends of a shot, so a cut needs no special case."""
    h, w = z.shape; v = C.view(i); P = world_dirs(v, w, h) * np.clip(z, near, 9000)[..., None] + v[:3]
    (x0, y0, _), (x1, y1, _) = project(P, C.view(i - 1), w, h), project(P, C.view(i + 1), w, h)
    u, q = box(((x0 - x1) / -2).astype(np.float32), 5), box(((y0 - y1) / -2).astype(np.float32), 5)
    n = int(np.clip(np.percentile(np.hypot(u, q), 98) * shutter * 1.4, 1, 45)) | 1
    if n < 3: return img
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)); out = np.zeros_like(img)
    for s in map(float, np.linspace(-.5, .5, n)): out += sample(img, X + u * s * shutter, Y + q * s * shutter)
    return out / n


def bank(img, z, v, t, bolts, base=(.0075, .0115, .018), lit=(.043, .057, .073), glow=None, az=10, width=24, cover=.30, scale=1.0, rain=.55, seed=3, drift=.05):
    """Cloud bank above the horizon, painted in view angles. az: compass bearing (0 = +Y, 90 = +X) of the brightest part, width its spread
    in degrees; glow: extra colour hugging the horizon there (dawn, dusk). cover: lower = more cloud."""
    h, w = z.shape; sky = (z > 1e5).astype(np.float32)
    if not sky.any(): return img
    d = world_dirs(v, w, h); a = np.degrees(np.arctan2(d[..., 0], d[..., 1])); e = np.degrees(np.arctan2(d[..., 2], np.hypot(d[..., 0], d[..., 1])))
    a = a / scale; e = e / scale; wx = fbm(a * .11 + 20, e * .16 + 9, seed) * 3.4
    n = fbm(a * .16 + wx + drift * t + 20, e * .42 + wx * .7 + 5, seed + 1); n2 = fbm(a * .16 + wx + drift * t + 20.10, e * .42 + wx * .7 + 5.22, seed + 1)
    body = np.clip((n - cover) / .34, 0, 1); li = np.clip((n - n2) * 5.5 + .42, 0, 1) * body; near = np.exp(-(((a * scale - az + 180) % 360 - 180) / width) ** 2)
    c = np.array(base) + (li * (.25 + .75 * near))[..., None] * np.array(lit)
    if glow is not None: c = c + (near * np.exp(-np.maximum(e, 0) / 7) * (1 - .6 * body))[..., None] * np.array(glow)
    r = np.clip(1 - e / 2.6, 0, 1) * (.35 + .65 * fbm(a * .9 + e * .10 + 30, e * .02 + 3, seed + 5, 3)); c = c * (1 - rain * r[..., None]) + np.array(base) * 1.3 * rain * r[..., None]
    for b in bolts:
        k = b.level(t); q = np.degrees(math.atan2(b.p1[0] - v[0], b.p1[1] - v[1]))
        if k > .01: c = c + (k * np.exp(-(((a * scale - q + 180) % 360 - 180) / 11) ** 2 - ((e - 4) / 7) ** 2) * (.06 + .55 * li + .22 * body))[..., None] * np.array([.70, .82, 1.0])
    sky = blur(np.where(z > 3500, spread(sky, np.maximum), sky), .6)[..., None]
    return (img * (1 - sky) + c * sky).astype(np.float32)


def bolt(img, z, v, b, t):
    """Forked lightning in world space from b.p0 to b.p1, hidden by nearer things."""
    k = b.level(t)
    if k < .01: return img
    h, w = z.shape; r = np.random.default_rng(b.seed); lay = np.zeros((h * 2, w * 2), np.float32); z2 = np.repeat(np.repeat(z, 2, 0), 2, 1); M = matrix(v)
    p0, p1 = np.array(b.p0, float), np.array(b.p1, float); D = np.linalg.norm(p1 - p0); ax = (p1 - p0) / D; s1 = np.cross(ax, (0, 1, 0) if abs(ax[1]) < .8 else (1, 0, 0)); s1 /= np.linalg.norm(s1); s2 = np.cross(ax, s1)

    def line(p, q, br, wd):
        if (p - v[:3]) @ -M[:, 2] < 2 or (q - v[:3]) @ -M[:, 2] < 2: return
        (ax_, ay, az_), (bx, by, bz) = project(p, v, w, h), project(q, v, w, h); a, e = np.array([ax_, ay]) * 2, np.array([bx, by]) * 2; pad = int(wd) + 3
        x0, y0 = np.maximum(np.floor(np.minimum(a, e)) - pad, 0).astype(int); x1, y1 = np.minimum(np.ceil(np.maximum(a, e)) + pad, (w * 2, h * 2)).astype(int)
        if x0 >= x1 or y0 >= y1: return
        X, Y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1)); d = e - a; s = np.clip(((X - a[0]) * d[0] + (Y - a[1]) * d[1]) / max(d @ d, 1e-6), 0, 1)
        c = br * np.clip(wd / 2 + .5 - np.hypot(X - a[0] - s * d[0], Y - a[1] - s * d[1]), 0, 1) * (z2[y0:y1, x0:x1] > min(az_, bz) * .985 - 3)
        lay[y0:y1, x0:x1] = np.maximum(lay[y0:y1, x0:x1], c)

    def path(a, e, amp, n):
        o = np.array([[0., 0.], [0., 0.]])
        for _ in range(n): o = np.insert(o, np.arange(1, len(o)), (o[1:] + o[:-1]) / 2 + r.normal(0, amp * .42, (len(o) - 1, 2)), 0); amp *= .56
        return a + (e - a) * np.linspace(0, 1, len(o))[:, None] + o[:, :1] * s1 + o[:, 1:] * s2
    m = path(p0, p1, D * .115 * b.wild, 6)
    for i in range(len(m) - 1):
        line(m[i], m[i + 1], 1.0, b.width)
        if r.random() < .13:
            q = path(m[i], m[i] + (ax * r.uniform(.06, .22) + (s1 * r.uniform(-1, 1) + s2 * r.uniform(-1, 1)) * .11) * D, D * .045 * b.wild, 5)
            for j in range(len(q) - 1): line(q[j], q[j + 1], .5 * (1 - j / len(q)), max(1, b.width * .5))
    core = blur(resize(lay, (w, h), 'area'), .62); halo = blur(core, 7) * 2.2 + resize(blur(resize(core, (w // 4, h // 4), 'area'), 8.5), (w, h), 'cubic') * 7
    return img + ((core * 9 + halo * .55) * min(k, 1.2))[..., None] * np.array([.72, .84, 1.0], np.float32)


def picture(M, work, tag, i):
    """One graded picture of one shot, display-referred 0..1, at render size."""
    C = M.CUT; n, f = cam.split(i); s = C.shots[n]; t = f / cam.FPS; v = C.view(i); B = cam.bolts(M, n); G = {k: q(t) if callable(q) else q for k, q in {**GRADE, **M.GRADE, **M.GRADES.get(n, {})}.items()}

    def load(j):
        p = f'{work}/{tag}/{j:04d}.exr'; a, g = cam.split(j)
        return read(p) if a == n and s.f0 <= g < s.f1 and os.path.exists(p) else None
    if not os.path.exists(f'{work}/{tag}/{i:04d}.exr'): sys.exit(f'{work}/{tag}/{i:04d}.exr is missing (film frame {f} is made of {[q for q, _ in C.mix(f)]})')
    img, z = load(i); h, w = z.shape; img = temporal(img, z, C, i, load)
    if G['sky'] is not None: img = bank(img, z, v, t, B, **G['sky'])
    if G['haze']: a, b, m, c = G['haze']; q = ((1 - np.exp(-np.maximum(z - a, 0) / b)) * m * (z < 1e5))[..., None]; img = img * (1 - q) + np.array(c) * q
    for b in B: img = bolt(img, z, v, b, t)
    p = f'{work}/vol/{i:04d}.exr'
    if os.path.exists(p): q = pixels(p); q = resize(np.stack([q[c] for c in 'RGBY'], -1), (w, h), 'area' if q['R'].shape[1] >= w else 'cubic'); img = img * np.clip(q[..., 3:], 0, 1) + blur(q[..., :3], .6)
    img = motion_blur(img.astype(np.float32), z, C, i, G['shutter'], G['near']); p = f'{work}/sparks/{i:04d}.jpg'
    if os.path.exists(p): q = pixels(p); img = img + resize(np.stack([q[c] for c in 'RGB'], -1), (w, h), 'area') ** 2.2 * 5.5
    b = bloom(img.astype(np.float32)); img = img + (b - img) * G['bloom']; fl = cam.flash(B, t)
    a = film(img * np.array(G['tint'], np.float32) * G['exposure'] * (1 + G['flash'] * fl)); lum = (a @ np.array([.2126, .7152, .0722], np.float32))[..., None]
    a = a + np.clip(1 - lum * 3.2, 0, 1) * np.array(G['shadows'], np.float32); a = lum + (a - lum) * G['saturation']; a = np.clip(a, 0, 1) ** (1 / 2.2)
    return (a + (a - .42) * G['contrast'] * (1 - np.abs(2 * a - 1))).astype(np.float32), G


def final(M, work, tag, f, up=True):
    out, G, on = 0, {}, M.CUT.mix(f); M.WORK = work
    if not on:                                        # no shot here: black, for overlay() to fill
        e = next((q for q in sorted(os.listdir(f'{work}/{tag}')) if q[:-4].isdigit()), None); h, w = read(f'{work}/{tag}/{e}')[1].shape if e else (cam.H, cam.W); out, G = np.zeros((h, w, 3), np.float32), dict(GRADE, grain=0)
    for i, k in on: a, g = picture(M, work, tag, i); out = out + a * k; G = g if k >= .5 else G or g
    h, w = out.shape[:2]; t = f / cam.FPS
    if up: w, h = w * 3 // 2, h * 3 // 2; out = resize(out, (w, h), 'lanczos'); out = out + G['sharpen'] * (out - blur(out, 1.15))
    X, Y = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h)); out = out * (1 - G['vignette'] * np.clip(X * X * .8 + Y * Y * .75, 0, 1.6) ** 1.35)[..., None].astype(np.float32)
    out = out + (blur(np.random.default_rng(f + M.SEED if hasattr(M, 'SEED') else f).standard_normal((h, w)).astype(np.float32), .75) * 1.5 * G['grain'])[..., None] * (1.15 - out)
    for q in M.FADES:                                 # (t0, t1, from, to[, colour]): 1 = picture, 0 = colour (black)
        if q[0] <= t < q[1] or (t >= q[1] and q[3] < 1 and not any(o[0] >= q[1] and o[0] <= t for o in M.FADES)):
            k = q[2] + (q[3] - q[2]) * float(smooth(q[0], q[1], t)); out = out * k + np.array(q[4] if len(q) > 4 else (0, 0, 0), np.float32) * (1 - k)
    if M.overlay: out = M.overlay(np.clip(out, 0, 1), t)
    return np.clip(out, 0, 1)


if __name__ == '__main__':
    a, work, tag, out, *fr = seg.argv(); M = seg.load(a); os.makedirs(out, exist_ok=True)
    for f in map(int, fr or range(M.CUT.end())):
        t = time.time(); p = f'{out}/{f:04d}'; write_png(p + '_tmp.png', (final(M, work, tag, f) * 255 + .5).astype(np.uint8)); os.replace(p + '_tmp.png', p + '.png')
        print(f'COMP {f} {time.time() - t:.1f}s', flush=True)
