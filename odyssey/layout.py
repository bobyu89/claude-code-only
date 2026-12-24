"""Shared layout for the Troy opening shot: every renderer reads the same camera, fleet and fires.

World units are metres, Z up, +Y points from Troy out to sea.
"""
import json, math, os, sys
import numpy as np

FPS, NF = 24, 240
W, H = 1280, 720
LENS, SENSOR = 26.0, 36.0
SEED = 1184  # traditional date of the fall of Troy, BC

# ---------------------------------------------------------------- terrain
TX0, TY0, TNX, TNY = -500.0, -450.0, 1000, 1350   # 1 m grid
_rng = np.random.default_rng(SEED)


def _noise(shape, sigma, seed):
    n = np.random.default_rng(seed).standard_normal(shape)
    fy, fx = np.fft.fftfreq(shape[0])[:, None], np.fft.rfftfreq(shape[1])[None]
    n = np.fft.irfft2(np.fft.rfft2(n) * np.exp(-2 * (np.pi * sigma) ** 2 * (fx * fx + fy * fy)), shape)      # periodic Gaussian blur
    return n / n.std()


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def terrain():
    x = TX0 + np.arange(TNX)
    y = TY0 + np.arange(TNY)
    X, Y = np.meshgrid(x, y)
    big = _noise(X.shape, 45, 1)
    mid = _noise(X.shape, 12, 2)
    fine = _noise(X.shape, 3.0, 3)
    coast = 214 + 16 * np.sin(X / 63.0 + .6) + 9 * np.sin(X / 24.0) + 7 * mid + 26 * smooth(120, 330, np.abs(X))
    d = coast - Y                                   # >0 on land
    beach = np.where(d > 0, 4.2 * smooth(0, 42, d) + .035 * d, .16 * d)
    beach = np.maximum(beach, -22)
    plain = smooth(38, 85, d) * (6.5 + 2.4 * big + .8 * mid)
    hills = smooth(190, 420, np.hypot(X * .8, np.minimum(Y, 0))) * (14 + 9 * big + 2 * mid)
    r = np.hypot(X / 1.12, Y)
    mound = 24 * (1 - smooth(88, 132, r + 4 * mid))
    z = beach + plain + mound + hills * smooth(60, 160, d) + .16 * fine * smooth(2, 20, d) + .05 * fine
    return z.astype(np.float32), d.astype(np.float32)


_Z = None


def ground(x, y):
    global _Z
    if _Z is None:
        _Z, _ = terrain()
    i = np.clip(np.asarray(x) - TX0, 0, TNX - 1.01)
    j = np.clip(np.asarray(y) - TY0, 0, TNY - 1.01)
    i0, j0 = i.astype(int), j.astype(int)
    fx, fy = i - i0, j - j0
    Z = _Z
    return (Z[j0, i0] * (1 - fx) + Z[j0, i0 + 1] * fx) * (1 - fy) + (Z[j0 + 1, i0] * (1 - fx) + Z[j0 + 1, i0 + 1] * fx) * fy


# ---------------------------------------------------------------- camera
#        t     x     y      z    pitch  yaw   (pitch: 0 = straight down, 90 = horizon)
KEYS = [(0.0, 9, -22, 262, 5, 30),
        (1.0, 5, -20, 176, 7, 18),
        (2.1, 2, -16, 134, 7, 9),
        (3.4, 0, 16, 130, 10, 3),
        (4.7, -5, 122, 124, 26, -2),
        (6.0, -5, 262, 108, 46, -3),
        (7.6, -2, 376, 80, 59, 0),
        (9.1, 1, 425, 58, 73, 1.8),
        (10.0, 2, 440, 50, 77, 2.5)]


def pchip(x, y, q):
    """Monotone cubic interpolation (Fritsch-Carlson, same end rule as SciPy)."""
    h, d = np.diff(x), np.diff(y) / np.diff(x)
    m = np.zeros(len(x))
    w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
    ok = d[1:] * d[:-1] > 0
    m[1:-1][ok] = ((w1 + w2)[ok]) / (w1[ok] / d[:-1][ok] + w2[ok] / d[1:][ok])
    for i, a, b, ha, hb in ((0, d[0], d[1], h[0], h[1]), (-1, d[-1], d[-2], h[-1], h[-2])):
        e = ((2 * ha + hb) * a - ha * b) / (ha + hb)
        m[i] = 0 if e * a <= 0 else 3 * a if a * b < 0 and abs(e) > 3 * abs(a) else e
    i = np.clip(np.searchsorted(x, q, 'right') - 1, 0, len(h) - 1); t = (q - x[i]) / h[i]
    return y[i] * (1 + 2 * t) * (1 - t) ** 2 + m[i] * h[i] * t * (1 - t) ** 2 + y[i + 1] * t * t * (3 - 2 * t) + m[i + 1] * h[i] * t * t * (t - 1)


def camera():
    k = np.array(KEYS, float)
    pad = 48
    t = (np.arange(-pad, NF + pad)) / FPS
    tc = np.clip(t, 0, 10)
    v = np.stack([pchip(k[:, 0], k[:, i], tc) for i in range(1, 6)], 1)
    # continue the end velocities through the padding so smoothing does not stall at the ends
    v[:pad] = v[pad] + (v[pad + 1] - v[pad]) * np.arange(-pad, 0)[:, None]
    v[pad + NF:] = v[pad + NF - 1] + (v[pad + NF - 1] - v[pad + NF - 2]) * np.arange(1, pad + 1)[:, None]
    g = np.exp(-.5 * (np.arange(-36, 37) / 9) ** 2)
    v = np.stack([np.convolve(c, g / g.sum(), 'same') for c in v.T], 1)[pad:pad + NF]
    # impact shake when the horse lands
    tt = np.arange(NF) / FPS
    e = np.where(tt > HORSE_T1, np.exp(-(tt - HORSE_T1) * 5.0), 0)
    v[:, 0] += e * 1.1 * np.sin(tt * 61)
    v[:, 1] += e * .9 * np.sin(tt * 47 + 1)
    v[:, 4] += e * .5 * np.sin(tt * 53 + 2)
    return v


def cam_matrix(v):
    """Return camera-to-world rotation (columns right, up, back) for pitch from nadir and yaw."""
    p, yaw = math.radians(v[3]), math.radians(v[4])
    fwd = np.array([-math.sin(yaw) * math.sin(p), math.cos(yaw) * math.sin(p), -math.cos(p)])
    up = np.array([-math.sin(yaw) * math.cos(p), math.cos(yaw) * math.cos(p), math.sin(p)])
    right = np.cross(fwd, up)
    return np.stack([right, up, -fwd], 1)


# ---------------------------------------------------------------- horse
HORSE_T0, HORSE_T1 = 0.55, 2.0        # starts to lean, hits the ground
HORSE_POS = (-2.0, -17.0)              # faces +X and falls towards +Y, so it reads upright from above


def horse_angle(t):
    if t <= HORSE_T0:
        return 0.0
    if t < HORSE_T1:
        u = (t - HORSE_T0) / (HORSE_T1 - HORSE_T0)
        return 90 * u ** 2.6
    b = t - HORSE_T1
    return 90 - 5.5 * math.exp(-b * 6) * abs(math.sin(b * 11))


# ---------------------------------------------------------------- fleet
SPEED = 7.0
FLEET_END = [  # x, y at t = 10 s, scale   (first entry is the flagship of Odysseus)
    (-3, 531, 1.16), (-46, 548, 1.0), (43, 552, 1.0), (-88, 573, 1.0), (86, 581, .97), (14, 592, .98),
    (-31, 606, 1.0), (57, 622, 1.0), (-72, 639, .98), (104, 646, 1.0), (-6, 657, 1.0), (33, 694, 1.0)]


def fleet():
    rng = np.random.default_rng(7)
    out = []
    for i, (x, y, s) in enumerate(FLEET_END):
        out.append(dict(x=float(x), y1=float(y), s=float(s), yaw=float(rng.uniform(-3, 3)), phase=float(rng.uniform(0, .35)),
                        speed=float(SPEED * rng.uniform(.96, 1.04))))
    return out


def ship_state(s, t):
    a = math.radians(s['yaw'])
    d = (t - 10) * s['speed']
    return s['x'] - math.sin(a) * d, s['y1'] + math.cos(a) * d


# ---------------------------------------------------------------- storm on the horizon
def lightning(t):
    s = 0.0
    for a, k in [(8.55, .40), (9.12, 1.0), (9.25, .6), (9.62, .85)]:
        if t >= a:
            s += k * math.exp(-(t - a) * 9)
    return s


# ---------------------------------------------------------------- fires
def fires():
    """x, y, z, size (metres across the plume box), time offset, mirror, strength"""
    rng = np.random.default_rng(21)
    F = []

    def add(x, y, size, k=1.0, dz=2.0):
        F.append(dict(x=float(x), y=float(y), z=float(ground(x, y) + dz), size=float(size), off=int(rng.integers(0, 90)),
                      mir=int(rng.integers(0, 2)), k=float(k), rot=float(rng.uniform(-16, 16))))
    # citadel
    for x, y, s in [(-52, 34, 62), (-66, -12, 40), (58, 22, 46), (38, -48, 38), (-28, -58, 44), (66, -30, 30), (24, 58, 34),
                    (-30, 66, 30), (-84, 20, 26), (84, 4, 24), (-10, -74, 26), (-56, -48, 24), (44, 48, 22)]:
        add(x, y, s, 1.0, 4)
    # lower city
    for x, y, s in [(-128, 40, 40), (132, 58, 44), (-104, 108, 30), (92, 112, 28), (-150, -40, 34), (150, -34, 36), (30, 128, 24),
                    (-46, 132, 22), (-20, -138, 34), (92, -112, 30), (-96, -110, 28), (178, 20, 26), (-182, 74, 26)]:
        add(x, y, s, .9, 2.5)
    # abandoned Greek camp and ships on the beach
    for x, y, s in [(-64, 184, 15), (52, 180, 16), (110, 200, 14), (-120, 196, 13)]:
        add(x, y, s, .8, 1)
    hx, hy = HORSE_POS[0] - 1, HORSE_POS[1] + 11
    F.append(dict(x=hx, y=hy, z=float(ground(hx, hy) + 1), size=26.0, off=71, mir=1, k=.55, rot=24.0, horse=1))
    return F


def export(path):
    os.makedirs(path, exist_ok=True)
    cam = camera()
    z, d = terrain()
    z.tofile(f'{path}/terrain.f32')
    with open(f'{path}/shot.txt', 'w') as f:
        f.write(f'{NF} {FPS} {W} {H} {LENS} {SENSOR}\n')
        f.write(f'{TX0} {TY0} {TNX} {TNY}\n')
        for v in cam:
            m = cam_matrix(v)
            f.write(' '.join(f'{a:.6f}' for a in [*v[:3], *m[:, 0], *m[:, 1], *m[:, 2]]) + '\n')
        S = fleet()
        f.write(f'{len(S)}\n')
        for s in S:
            f.write(f"{s['x']} {s['y1']} {s['s']} {s['yaw']} {s['phase']} {s['speed']}\n")
        F = fires()
        f.write(f'{len(F)}\n')
        for q in F:
            f.write(f"{q['x']} {q['y']} {q['z']} {q['size']} {q['off']} {q['mir']} {q['k']} {q['rot']} {q.get('horse', 0)}\n")
    json.dump(dict(nf=NF, fps=FPS, w=W, h=H, vfov=math.degrees(2 * math.atan(SENSOR * H / W / 2 / LENS)),
                   cam=[dict(p=list(map(float, v[:3])), m=cam_matrix(v).T.reshape(-1).tolist()) for v in cam],
                   fires=fires(), horse=[*map(float, HORSE_POS), float(ground(*HORSE_POS))], horse_t1=HORSE_T1,
                   fleet=fleet()), open(f'{path}/shot.json', 'w'))
    return cam


if __name__ == '__main__':
    c = export((sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])[0])
    sp = np.linalg.norm(np.diff(c[:, :3], axis=0), axis=1) * FPS
    print('camera speed m/s min/max', sp.min().round(1), sp.max().round(1))
