"""Cameras, cuts, ship courses and lightning times for a segment (numpy only: every stage imports this).

World units are metres, Z up. Pitch 0 looks straight down, 90 at the horizon; yaw turns the top of the picture from +Y towards -X,
exactly as in ../layout.py. Times are seconds from the start of the segment.

A picture is addressed by an id = 1000 * shot + frame. Shots that overlap in time dissolve into each other; otherwise it is a cut.
"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import layout as L

FPS, W, H, SENSOR = L.FPS, L.W, L.H, L.SENSOR
smooth, matrix = L.smooth, L.cam_matrix


def split(i):
    """id -> (shot, frame)"""
    a = max(0, int(i) // 1000); return a, int(i) - 1000 * a      # -1, the picture before the very first, belongs to shot 0


def aim(t, at, dist, pitch=0, yaw=0, lens=26):
    """Camera key that keeps world point `at` in the centre of the picture from `dist` metres away."""
    p = np.array(at if len(at) == 3 else (*at, 0), float) + matrix((0, 0, 0, pitch, yaw))[:, 2] * dist
    return (t, *map(float, p), pitch, yaw, lens)


class Shot:
    """keys: (t, x, y, z, pitch, yaw[, lens=26]).  ease: softening in frames (0 = through the keys exactly).
    shake: (t, metres[, decay=5]) hits.  sway: metres of slow hand-held drift."""

    def __init__(s, t0, t1, keys, ease=9, shake=(), sway=0.0, seed=1):
        s.t0, s.t1, s.f0, s.f1 = t0, t1, round(t0 * FPS), round(t1 * FPS)
        k = np.array([tuple(q) + (26.0,) * (7 - len(q)) for q in keys], float)
        pad = 48; n = s.f1 - s.f0
        t = np.arange(s.f0 - pad, s.f1 + pad) / FPS; tc = np.clip(t, k[0, 0], k[-1, 0])
        if len(k) == 1: v = np.repeat(k[:, 1:], len(t), 0)
        elif len(k) == 2: v = k[0, 1:] + (k[1, 1:] - k[0, 1:]) * ((tc - k[0, 0]) / (k[1, 0] - k[0, 0]))[:, None]
        else: v = np.stack([L.pchip(k[:, 0], k[:, i], tc) for i in range(1, 7)], 1)
        a, b = pad, pad + n - 1                       # carry the end velocities on, so that easing does not stall at a cut
        v[:a] = v[a] + (v[a + 1] - v[a]) * np.arange(-a, 0)[:, None]
        v[b + 1:] = v[b] + (v[b] - v[b - 1]) * np.arange(1, len(v) - b)[:, None]
        if ease:
            g = np.exp(-.5 * (np.arange(-36, 37) / ease) ** 2)
            v = np.stack([np.convolve(c, g / g.sum(), 'same') for c in v.T], 1)
        r = np.random.default_rng(seed).uniform(0, 6.28, (6, 3))
        if sway:
            for c in range(3):
                v[:, c] += sway * sum(np.sin(t * w * (1 + .13 * c) + r[c, j]) / (j + 1.5) for j, w in enumerate((.9, 1.7, 2.9)))
            v[:, 4] += sway * .3 * np.sin(t * .8 + r[3, 0])
        for h in shake:
            e = np.where(t > h[0], np.exp(-(t - h[0]) * (h[2] if len(h) > 2 else 5.0)), 0) * h[1]
            v[:, 0] += e * np.sin(t * 61); v[:, 1] += e * .8 * np.sin(t * 47 + 1); v[:, 4] += e * .45 * np.sin(t * 53 + 2)
        s.v, s.off = v, s.f0 - pad

    def view(s, f):
        """(x, y, z, pitch, yaw, lens) at frame f; also valid a second or two outside the shot."""
        return s.v[int(np.clip(f - s.off, 0, len(s.v) - 1))]


class Cut:
    """All shots of a segment."""

    def __init__(s, shots): s.shots = list(shots)

    def ids(s): return [1000 * i + f for i, q in enumerate(s.shots) for f in range(q.f0, q.f1)]
    def view(s, i): a, f = split(i); return s.shots[a].view(f)
    def end(s): return max(q.f1 for q in s.shots)

    def mix(s, f):
        """[(id, weight)] of the pictures that make film frame f; weights cross-fade where shots overlap."""
        on = [i for i, q in enumerate(s.shots) if q.f0 <= f < q.f1]
        if len(on) < 2: return [(1000 * i + f, 1.0) for i in on]
        a, b = on[-2:]
        k = float(smooth(s.shots[b].f0 - .5, s.shots[a].f1 - .5, f))
        return [(1000 * a + f, 1 - k), (1000 * b + f, k)]


def rays(v, n=9):
    """Unit directions through an n x n lattice over the picture."""
    tx = SENSOR / 2 / v[5]; u = np.linspace(-1, 1, n); x, y = np.meshgrid(u * tx, u * tx * H / W)
    d = np.stack([x, y, -np.ones_like(x)], -1).reshape(-1, 3) @ matrix(v).T
    return d / np.linalg.norm(d, axis=1)[:, None]


def footprint(v, z=0.0, far=None, margin=.04):
    """x0, y0, x1, y1 of the ground seen by the camera, up to a distance `far` (default: enough for a steep view)."""
    h = max(v[2] - z, 1); d = rays(v); far = far or 5 * h + 150
    s = np.where(d[:, 2] < -1e-3, h / np.maximum(-d[:, 2], 1e-3), 1e9); s = np.minimum(s, far)
    p = np.array(v[:2]) + d[:, :2] * s[:, None]
    a, b = p.min(0), p.max(0); m = (b - a) * margin
    return (*(a - m), *(b + m))


class Track:
    """Course of one ship: pts = (t, x, y) keys, or (x, y, yaw degrees, speed) at t = 0 for a straight run.
    s scale, gone: time at which the ship is lost (its wake lives on), dyaw: extra heading in degrees as a function of t.
    yaw: heading in degrees, number or function of t, for a ship that does not point where it moves (thrown back, adrift, turning on the spot)."""

    def __init__(s, pts=None, run=None, s_=1.0, phase=None, gone=1e9, seed=0, stroke=1.55, dyaw=None, yaw=None):
        r = np.random.default_rng(seed + 90)
        s.s, s.phase, s.gone, s.stroke, s.dyaw, s.seed = s_, r.uniform(0, .35) if phase is None else phase, gone, stroke, dyaw, seed
        s.yaw, s.run, s.k = yaw, run, None if pts is None else np.array(pts, float)

    def at(s, t):
        t = np.minimum(np.asarray(t, float), s.gone)
        if s.run:
            x, y, a, v = s.run; a = math.radians(a)
            return np.stack([x - math.sin(a) * v * t, y + math.cos(a) * v * t], -1)
        k = s.k; q = np.clip(t, k[0, 0], k[-1, 0]); lo, hi = np.minimum(t - k[0, 0], 0), np.maximum(t - k[-1, 0], 0); e = 1e-3
        f = (lambda c, u: L.pchip(k[:, 0], k[:, c], u)) if len(k) > 2 else (lambda c, u: np.interp(u, k[:, 0], k[:, c]))
        o = []
        for c in (1, 2):                              # straight on before the first and after the last key
            va, vb = (k[1, c] - k[0, c]) / (k[1, 0] - k[0, 0]), (k[-1, c] - k[-2, c]) / (k[-1, 0] - k[-2, 0])
            o.append(f(c, q) + lo * va + hi * vb)
        return np.stack(o, -1)

    def state(s, t):
        """x, y, yaw (radians), speed"""
        t = min(t, s.gone - .2) if t > s.gone else t
        a, b = s.at(t - .25), s.at(t + .25); d = (b - a) * 2; x, y = s.at(t)
        h, u = d, t
        while np.hypot(*h) < .05 and u > t - 30:      # at rest: keep the heading of the last movement
            u -= .5; h = s.at(u + .25) - s.at(u - .25)
        if s.yaw is not None: return float(x), float(y), math.radians(s.yaw(t) if callable(s.yaw) else s.yaw), float(np.hypot(*d))
        yaw = math.atan2(-h[0], h[1]) if np.hypot(*h) >= .05 else math.radians(s.run[2]) if s.run else 0.0
        return float(x), float(y), yaw + (math.radians(s.dyaw(t)) if s.dyaw else 0), float(np.hypot(*d))


class Bolt:
    """Lightning from p0 (top) to p1 (bottom) at time t; k strength, again: later re-strikes as (delay, strength), shot: only there."""

    def __init__(s, t, p0, p1, k=1.0, again=((.13, .6),), decay=9.0, seed=5, width=2.0, wild=1.0, shot=None):
        s.shot = shot; s.t, s.p0, s.p1, s.k, s.again, s.decay, s.seed, s.width, s.wild = t, p0, p1, k, again, decay, seed, width, wild

    def level(s, t):
        return sum(k * s.k * math.exp(-(t - a) * s.decay) for a, k in [(s.t, 1.0)] + [(s.t + d, q) for d, q in s.again] if t >= a - 1e-6)


def bolts(M, shot):
    return [b for b in M.BOLTS if b.shot in (None, shot)]


def flash(bolts, t):
    return sum(b.level(t) for b in bolts)
