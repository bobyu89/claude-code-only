"""The one continuous score and sound design of the 60 s film (BIBLE section 11): 48 kHz stereo, every sound synthesised here, every event on its film frame.

    python score_film.py MASTER.wav [--parts DIR]     # needs numpy and scipy; under a minute
    python score_film.py MASTER.wav --cut 2 seg2.wav  # one 10 s part out of an existing master, with 20 ms ramps

A Scene is a stretch of film with its own buses (dry, wet = the common hall, deep = the hall made enormous) and its own random seed, so a change in one leaves
the others as they were. A ramp of .004 s ends or starts a scene dead, reverb included: the silences are real zeros. Segment 1 repeats post/score.py number for number.
"""
import argparse, math, os, sys, wave
import numpy as np
from scipy.ndimage import minimum_filter1d
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import layout as L

SR, FPS, DUR = 48000, 24, 60.0
T = lambda seg, f: 10 * (seg - 1) + f / FPS  # local frame of a segment -> film seconds
CATCH = lambda k: BEAT(k) - .45  # the blades enter the water (phase 0 of the oars in props_ships), k even
BEAT = lambda k: 2.0 + .775 * k  # the rowing drum: one grid from the fall of the horse to Ithaca, a stroke is two beats
note = lambda s: 440 * 2 ** (({'C': -9, 'D': -7, 'E': -5, 'F': -4, 'G': -2, 'A': 0, 'B': 2}[s[0]] + s.count('#') - s.count('b') + 12 * (int(s[-1]) - 4)) / 12)
THEME = [('D5', 0), ('A4', 1), ('B4', 1.5), ('F#4', 2), ('G4', 3), ('A4', 3.5), ('B4', 4), ('C#5', 4.5), ('D5', 5)]  # home: pitch, beat
HITS = [(140, 'A5'), (149, 'B4'), (157, 'A1'), (164, 'B1'), (170, 'A3'), (175, 'A6'), (180, 'B5'), (184, 'A2'), (188, 'B3'), (192, 'A4'), (202, 'B2')]
SHIP_X = dict(A1=-20, A2=-12, A3=-4, A4=4, A5=12, A6=20, B1=-16, B2=-8, B3=0, B4=8, B5=16)
MIX = {}  # scene name -> gain, filled by the decorator
rng = np.random.default_rng(0)


# ---------------------------------------------------------------- tools
def lin(t, *pts): p = np.array(pts, float); return np.interp(t, p[:, 0], p[:, 1])
def smooth(a, b, x): u = np.clip((x - a) / (b - a), 0, 1); return u * u * (3 - 2 * u)
def filt(x, kind, f, o=2): return sosfilt(butter(o, f, kind, fs=SR, output='sos'), x, axis=0)
def secs(d): return np.arange(int(SR * d)) / SR
def unit(x, r=.1): return x * (r / (np.sqrt(np.mean(x ** 2)) + 1e-12))  # to an rms
def peak(x): return x / (np.abs(x).max() + 1e-12)
def white(n): return rng.standard_normal(n)
def wander(n, hz): m = max(4, int(n / SR * hz * 2) + 4); p = np.linspace(0, m - 3.01, n); i = p.astype(int); u = p - i; a = rng.standard_normal(m); u = u * u * (3 - 2 * u); return a[i] * (1 - u) + a[i + 1] * u


def eq(x, gain):
    """Zero phase equaliser, gain(f)."""
    n = len(x); k = 2 ** math.ceil(math.log2(n + SR // 4)); g = gain(np.fft.rfftfreq(k, 1 / SR))
    return np.fft.irfft(np.fft.rfft(x, k, axis=0) * (g if x.ndim == 1 else g[:, None]), k, axis=0)[:n]


def pink(n, color=1.0): return unit(eq(white(n), lambda f: np.maximum(f, 25) ** (-color / 2)))


def shape(x, gain, N=2048):
    """Filter that changes in time: gain(f, seconds) on a short-time spectrum."""
    h = N // 4; w = np.sqrt(np.hanning(N + 1)[:-1]); n = len(x); k = math.ceil((n + N) / h) + 4; k -= k % 4; y = np.pad(x, (N, N + k * h))
    X = np.fft.rfft(np.lib.stride_tricks.sliding_window_view(y, N)[::h][:k] * w, axis=1) * gain(np.fft.rfftfreq(N, 1 / SR)[None], ((np.arange(k) - 2) * h / SR)[:, None])
    F = np.fft.irfft(X, N, axis=1) * w / 2; o = np.zeros(len(y))
    for r in range(4): q = F[r::4].ravel(); o[r * h:r * h + len(q)] += q
    return o[N:N + n]


def band(n, fc, width, color=0.0):
    """Noise in a moving band: fc(t) in Hz, width in octaves."""
    return unit(shape(pink(n, color) if color else white(n), lambda f, q: np.exp(-.5 * (np.log2(np.maximum(f, 5) / fc(q)) / width) ** 2)))


def saw(f):
    dt = f / SR; p = (np.cumsum(dt) + rng.uniform()) % 1; o = 2 * p - 1
    a = p < dt; u = p[a] / dt[a]; o[a] -= u + u - u * u - 1
    a = p > 1 - dt; u = (p[a] - 1) / dt[a]; o[a] -= u * u + u + u + 1
    return o


def pan(x, p):
    if x.ndim == 2: a = np.asarray(p) * math.pi / 4; return np.stack([x[:, 0] * np.cos(a) + x[:, 1] * np.maximum(-np.sin(a), 0), x[:, 1] * np.cos(a) + x[:, 0] * np.maximum(np.sin(a), 0)], 1)
    a = (np.clip(p, -1, 1) + 1) * math.pi / 4; return np.stack([x * np.cos(a), x * np.sin(a)], 1)


def fade(x, a=.003, b=.02):
    n = len(x); e = np.minimum(1, np.minimum(np.arange(n) / max(1, a * SR), (n - 1 - np.arange(n)) / (b * SR))); return x * (e if x.ndim == 1 else e[:, None])


# ---------------------------------------------------------------- rooms: one hall for the whole film, and the same hall made enormous
def room(seed, rt, lo, hi, pre):
    r = np.random.default_rng(seed); q = secs(rt * 1.25); o = []
    for _ in range(2):
        x = np.zeros(len(q))
        for a, b, k in ((lo, 500, 1.0), (500, 1800, 1.12), (1800, hi, 1.9)): x += sosfilt(butter(2, (a, b), 'band', fs=SR, output='sos'), r.standard_normal(len(q))) * np.exp(-6.91 * q * k / rt)
        for d, g in zip(r.uniform(.011, .075, 9), r.uniform(-1, 1, 9)): x[int((pre + d) * SR)] += g * 9
        x[:int(pre * SR)] = 0; o.append(x / np.sqrt((x ** 2).sum()))
    return np.stack(o, 1)


ROOMS = dict(wet=room(1, 2.9, 110, 5600, .018), deep=room(2, 5.5, 70, 3400, .045), near=room(3, .55, 160, 6500, .004))


class Scene:
    def __init__(s, t0, t1, seed, a=.02, b=.05):
        global rng
        rng = np.random.default_rng(seed); s.t0, s.t1, s.a, s.b = t0, t1, a, b; s.n = int(round((t1 - t0) * SR)); s.t = t0 + np.arange(s.n) / SR
        s.dry, s.wet, s.deep, s.near = (np.zeros((s.n, 2)) for _ in range(4)); s.duck = np.ones(s.n); s.side = 1.0  # side: width of the stereo picture

    def add(s, x, at=None, g=1.0, p=0.0, wet=.25, deep=0.0, near=0.0, dry=1.0):
        """x: mono or stereo, from film second `at` (default: the whole scene); p: place from -1 left to 1 right, may move."""
        i = 0 if at is None else int(round((at - s.t0) * SR)); j = max(0, -i); i = max(0, i); k = min(len(x) - j, s.n - i)
        if k <= 0: return
        y = pan(x[j:j + k], p[j:j + k] if np.ndim(p) else p); g = g[j:j + k, None] if np.ndim(g) else g; y = y * g
        for bus, v in ((s.dry, dry), (s.wet, wet), (s.deep, deep), (s.near, near)):
            if v: bus[i:i + k] += y * v

    def env(s, *pts): return lin(s.t, *pts)

    def out(s):
        o = s.dry
        for k in ROOMS:
            b = getattr(s, k)
            if b.any(): o = o + np.stack([fftconvolve(b[:, c], ROOMS[k][:, c])[:s.n] for c in (0, 1)], 1)
        if s.side != 1: c = o.mean(1, keepdims=True); o = c + (o - c) * s.side
        o = filt(o, 'high', 24) * s.duck[:, None]; m = lambda v: max(1, int(v * SR)); w = np.ones(s.n)
        w[:m(s.a)] = .5 - .5 * np.cos(np.pi * np.arange(m(s.a)) / m(s.a)); w[-m(s.b):] *= .5 + .5 * np.cos(np.pi * np.arange(1, m(s.b) + 1) / m(s.b))
        return o * w[:, None]


SCENES = []


def scene(t0, t1, gain=1.0, a=.02, b=.05):
    """a, b: seconds of ramp at both ends; .004 is a dead cut on the frame."""
    def deco(fn): SCENES.append((fn.__name__, t0, t1, a, b, fn)); MIX[fn.__name__] = gain; return fn
    return deco


# ---------------------------------------------------------------- instruments
MODES = ((1, 1, 1), (1.594, .62, 1.6), (2.136, .40, 2.1), (2.296, .32, 2.3), (2.653, .24, 2.8), (2.918, .18, 3.2), (3.156, .13, 3.5), (3.5, .10, 4), (4.06, .07, 5))


def frame_drum(f=62, dec=4.5, slap=.35, dur=1.5, bend=.22):
    """Goat skin on a hoop: the partials of a round membrane, sharp when struck, and the flat of the hand."""
    q = secs(dur); f = f * rng.uniform(.99, 1.01); g = np.cumsum(1 + bend * np.exp(-q * 32)) / SR; x = sum(a * np.exp(-q * dec * d) * np.sin(2 * np.pi * f * r * rng.uniform(.99, 1.01) * g + rng.uniform(0, .5)) for r, a, d in MODES)
    h = filt(white(len(q)), 'band', (260, 3400)) * (np.exp(-q * 85) + .10 * np.exp(-q * 16)); return fade(peak(np.tanh(.9 * (x + 2.2 * slap * h))), .0006, .05)


def rowing(k=0, hard=1.0):
    """The drum of segment 1 (same tuning), with a skin around it."""
    q = secs(1.4); f1 = (47, 58)[k % 2]; f = f1 + (92 - f1) * np.exp(-q * 26); p = np.cumsum(f) / SR
    x = np.sin(2 * np.pi * p) * np.exp(-q * 5.2) + .4 * np.sin(2 * np.pi * 1.59 * p) * np.exp(-q * 12.5) + .5 * filt(white(len(q)) * np.exp(-q * 55), 'low', 2600)
    return fade(.72 * np.tanh(1.5 * x) + .33 * hard * frame_drum(f1 * 1.9, 7, .5, 1.4), .0004, .05)


def pluck(f, dur=2.6, g=1.0, bright=1.0, pos=.17):
    """A gut string on a wooden box: partials of a string plucked near its end, each in two planes that beat and die at their own rate."""
    q = secs(dur); o = np.zeros(len(q)); B = 7e-5
    for k in range(1, int(min(34, 11000 / f)) + 1):
        a = math.sin(math.pi * k * pos) / k ** (1.55 - .35 * bright) * math.exp(-(k * f / 7800) ** 2); fk = k * f * math.sqrt(1 + B * k * k); d = (1.25 + .006 * f) * (1 + .055 * k ** 1.6)
        o += a * (.72 * np.sin(2 * np.pi * fk * q) * np.exp(-q * d * 1.5) + .28 * np.sin(2 * np.pi * (fk * 1.0006 + .18) * q + .4) * np.exp(-q * d * .55))
    box = sum(a * np.sin(2 * np.pi * h * q) * np.exp(-q * d) for h, a, d in ((118, .16, 38), (236, .20, 45), (398, .12, 60), (640, .07, 80))); nail = filt(white(len(q)) * np.exp(-q * 420), 'band', (900, 6500)) * .22 * bright
    o = eq(o, lambda h: .75 + sum(a / (1 + ((h - c) / w) ** 2) for c, w, a in ((240, 70, .5), (420, 110, .45), (900, 260, .25), (2300, 700, .2)))); return fade(o * .8 + box + nail, .0007, .25) * g


def strings(s, chord, e, players=5, bright=1500, spread=.8, vib=.0042, trem=0.0, g=1.0, wet=.9, dry=.55, glide=None, **kw):
    """A section of bowed strings: every player has his own tuning, vibrato and bow. `chord` note names or Hz, e the envelope; brighter when louder."""
    o = np.zeros((s.n, 2)); q = s.t - s.t0
    for c in chord:
        f = note(c) if isinstance(c, str) else c
        for j in range(players):
            v = 1 + vib * (.6 + .4 * wander(s.n, .6)) * np.sin(2 * np.pi * (5.1 + .5 * rng.uniform(-1, 1)) * q + rng.uniform(0, 6)) + .0011 * wander(s.n, 1.3) + rng.normal(0, .0021)
            x = saw(f * v * (1 if glide is None else glide)) * (1 + .16 * wander(s.n, 3.1))
            if trem: r = rng.uniform(11, 14); x *= 1 - trem * (.5 + .5 * np.sin(2 * np.pi * np.cumsum(r * (1 + .12 * wander(s.n, 4))) / SR + rng.uniform(0, 6)))
            o += pan(x, spread * ((j + .5) / players * 2 - 1) * (1 if rng.uniform() < .5 else -1))
    hair = np.stack([filt(white(s.n), 'band', (1400, 6500)) for _ in 'lr'], 1)
    body = lambda f: (.25 + 1.0 / (1 + ((f - 105) / 38) ** 2) + .9 / (1 + ((f - 215) / 60) ** 2) + .75 / (1 + ((f - 460) / 150) ** 2) + .5 / (1 + ((f - 900) / 300) ** 2) + .45 / (1 + ((f - 2300) / 700) ** 2))
    a = unit(eq(o, lambda f: body(f) / (1 + (f / (bright * .55)) ** 2))); b = unit(eq(o + hair * .30 * np.abs(o).mean(), lambda f: body(f) / (1 + (f / (bright * 1.8)) ** 2)))
    u = np.clip(e, 0, 1.4)[:, None]; s.add((a * (1 - .6 * u) + b * .6 * u) * u, g=g, wet=wet, dry=dry, **kw)


VOW = dict(a=((800, 90, 1), (1180, 110, .62), (2850, 170, .22), (3800, 240, .12)), o=((460, 75, 1), (830, 95, .5), (2750, 170, .09), (3600, 240, .05)), u=((340, 65, 1), (780, 90, .22), (2600, 170, .04), (3500, 240, .02)),
           e=((520, 75, 1), (1900, 130, .36), (2650, 180, .22), (3700, 240, .1)), i=((320, 60, 1), (2250, 130, .24), (3050, 180, .2), (3800, 240, .1)), m=((270, 75, 1), (1000, 170, .045), (2300, 240, .018), (3300, 300, .008)))


def vowels(track, q, size):
    """Formants along a track ((second, vowel), ...): function gain(f)."""
    p = np.array([a for a, _ in track], float); v = np.array([VOW[b] for _, b in track], float); c = [[np.interp(q, p, v[:, i, j]) for j in range(3)] for i in range(4)]
    return lambda f: sum(a / np.sqrt(1 + ((f - F / size) / (b / size)) ** 2) for F, b, a in c)


def sing(dur, f0, amp, track, tilt=1.0, breath=.10, size=1.0, vib=(5.3, .0065), jit=.003, rough=0.0, top=9500):
    """A voice, harmonic by harmonic: f0 and amp are functions of seconds, size > 1 is a larger throat, rough adds the growl of an octave below."""
    q = secs(dur); n = len(q); f = f0(q) * np.ones(n); on = smooth(.15, .7, q); f = f * (1 + vib[1] * on * np.sin(2 * np.pi * np.cumsum(vib[0] * (1 + .06 * wander(n, 2))) / SR) + jit * wander(n, 7) + jit * .6 * wander(n, 25))
    ph = 2 * np.pi * np.cumsum(f) / SR; k = np.arange(0, n + 63, 64); kc = np.minimum(k, n - 1); fk, qk = f[kc], q[kc]; F = vowels(track, qk, size); a = np.maximum(amp(q), 0) * np.ones(n); ak = np.clip(a[kc], 0, 1); o = np.zeros(n); idx = np.arange(n)
    for h in range(1, int(top / fk.min()) + 1):
        c = F(h * fk) * h ** -tilt * (h * fk < top) * ak ** min(1.5, .04 * h)
        if c.max() > 1e-4: o += np.interp(idx, k, c) * np.sin(h * ph + 1.7 * h * h % 6.28)
    if rough: o *= 1 + rough * np.sin(ph * .5 + 1.2 * wander(n, 12)) * (1 + .5 * wander(n, 18))
    air = unit(shape(white(n), lambda g, w: vowels(track, w, size)(g) * (np.maximum(g, 150) / 900) ** .35)) * (1 + .5 * np.sin(ph)); return (unit(o) + breath * air) * a


def whisper(dur, rate=6.0, size=1.0, hiss=.5):
    """Breath and consonants without words."""
    q = secs(dur); m = int(dur * rate) + 3; at = np.sort(rng.uniform(0, dur, m)); V = [(a, rng.choice(list('aoueie'))) for a in at]; e = sum(rng.uniform(.3, 1) * np.exp(-.5 * ((q - a) / rng.uniform(.022, .06)) ** 2) for a in at)
    x = unit(shape(white(len(q)), lambda f, w: vowels(V, w, size)(f) * (np.maximum(f, 100) / 1500) ** .5 * smooth(150, 500, f))); c = np.zeros(len(q))
    for a in at[::2]: c += rng.uniform(.2, 1) * np.exp(-.5 * ((q - a - .05) / .016) ** 2)
    return fade(x * e + hiss * unit(filt(white(len(q)), 'band', (3800, 9000))) * c, .05, .1)


# ---------------------------------------------------------------- things
def wood(n=40, dur=1.4, lo=250, hi=4200, tail=3.0, mean=.16):
    """Timber breaking: many short bright cracks, each with a knock of the plank in it."""
    x = np.zeros(int(SR * dur) + SR // 5)
    for j in range(n):
        a = min(dur * .95, rng.exponential(mean)) * (j > 0); m = int(SR * rng.uniform(.012, .09)); q = np.arange(m) / SR; f = rng.uniform(lo, lo * 5); u = np.linspace(0, 1, m)
        c = filt(white(m) * np.exp(-6 * u), 'band', (f * .7, min(hi * rng.uniform(.5, 1.6), 9000) + f)) + .7 * np.sin(2 * np.pi * f * rng.uniform(.5, 1.2) * q) * np.exp(-u * 7); i = int(a * SR); x[i:i + m] += fade(c, .0004, .002) * rng.uniform(.3, 1.3) * math.exp(-a * tail)
    return peak(x)


def creak(dur, rate, tones=((172, 1), (268, .8), (431, .6), (742, .35), (1210, .2)), width=.07):
    """Stick and slip, as in the falling horse: rate(u) slips per second for u in 0..1."""
    q = secs(dur); u = q / dur; r = rate(u) * (1 + .18 * wander(len(q), 9)); p = np.cumsum(r) / SR; x = np.exp(-((p % 1) * 16)) - .06; return fade(peak(sum(filt(x, 'band', (f * (1 - width), f * (1 + width))) * g for f, g in tones)), .02, .04)


def knock(tones, dur=.4, noise=.3, lo=300, hi=5000):
    q = secs(dur); x = sum(a * np.sin(2 * np.pi * f * q + rng.uniform(0, .6)) * np.exp(-q * d) for f, a, d in tones); return fade(peak(x + noise * filt(white(len(q)), 'band', (lo, hi)) * np.exp(-q * 160)), .0005, .03)


def bubbles(dur, rate, lo=350, hi=2200, g=lambda t: 1.0):
    """Water that laps and drips: little bubbles that ring and rise in pitch, spread over the picture."""
    x = np.zeros((int(SR * dur) + SR // 4, 2))
    for a in np.sort(rng.uniform(0, dur, rng.poisson(rate * dur))):
        f = math.exp(rng.uniform(math.log(lo), math.log(hi))); q = secs(min(.2, 60 / f)); c = np.sin(2 * np.pi * np.cumsum(f * (1 + rng.uniform(.5, 3) * q)) / SR) * np.exp(-q * f * .055) * np.minimum(1, q * f * .6); i = int(a * SR)
        x[i:i + len(q)] += pan(fade(c, .0005, .003), rng.uniform(-.9, .9)) * rng.uniform(.1, 1) ** 2 * g(a) * (600 / f) ** .5
    return x[:int(SR * dur)]


def surf(s, e, lo=80, hi=5000, period=3.1, g=1.0, hiss=.3, depth=.38, wet=.12, **kw):
    """Open water as in segment 1, left and right on their own swell."""
    x = np.stack([unit(filt(pink(s.n, 1.1), 'band', (lo, hi))) * (1 - depth + depth * np.sin(2 * np.pi * s.t / period + k * 1.3)) + hiss * unit(filt(white(s.n), 'high', 3200)) * (.5 + .5 * np.sin(2 * np.pi * s.t / period + k * 1.3 - .7)) ** 2 for k in (0, 1)], 1); s.add(x, g=e * g, wet=wet, **kw)


def splash(size=1.0, dur=2.2, dark=1.0):
    """A body of water thrown up, and all of it coming down again. The first sample is the moment of impact."""
    q = secs(dur); o = []
    for _ in 'lr':
        up = shape(white(len(q)), lambda f, w: 1 / (1 + (f / (700 + 5200 * dark * np.exp(-np.maximum(w, 0) * 4.5))) ** 2) * smooth(60, 240, f)); down = shape(white(len(q)), lambda f, w: np.exp(-.5 * (np.log2(np.maximum(f, 5) / 2600) / 1.3) ** 2))
        e = np.exp(-q * 5.5 / size ** .5); r = smooth(.06, .30 * size ** .5 + .1, q) * np.exp(-np.maximum(q - .3 * size ** .5, 0) * 2.3 / size ** .4) * (1 + .35 * wander(len(q), 14)); o.append(unit(up) * e + unit(down) * r * .42)
    q2 = bubbles(dur, 60, 250, 2600, lambda a: math.exp(-a * 1.2)); return fade(np.stack(o, 1) * 2.4 + .22 * q2, .0006, .3)


def sub(f0=95, f1=29, dec=2.6, dur=2.4): q = secs(dur); return fade(np.tanh(1.6 * np.sin(2 * np.pi * np.cumsum(f1 + (f0 - f1) * np.exp(-q * 17)) / SR) * np.exp(-q * dec)), .0008, .2)


def whoosh(dur, f, e, width=.7, color=.6):
    """Air torn by something large: f(u) its pitch, e(u) its strength over u = 0..1."""
    n = int(SR * dur); return band(n, lambda q: f(np.clip(q / dur, 0, 1)), width, color) * e(np.arange(n) / n)


def fire(s, e, g=1.0, crack=110, **kw):
    flut = np.clip(1 + .35 * unit(filt(white(s.n), 'low', 9), 1), .3, 2.2); s.add(np.stack([unit(filt(pink(s.n, 1.6), 'band', (45, 900))) for _ in 'lr'], 1), g=e * flut * g, **kw)
    for a in rng.uniform(s.t0, s.t1, int(crack * (s.t1 - s.t0))):
        m = int(SR * rng.uniform(.002, .018)); c = filt(white(m) * np.exp(-np.linspace(0, 7, m)), 'high', rng.uniform(700, 3500)); s.add(c, a, .16 * rng.uniform(.1, 1) ** 2 * np.interp(a, s.t, e) * g, rng.uniform(-.8, .8), **kw)


def thunder(dur, attack=.4, low=130): q = secs(dur); return np.stack([unit(filt(pink(len(q), 1.5), 'band', (42, low))) * smooth(0, attack, q) * np.exp(-np.maximum(q - attack, 0) * 1.1) * (1 + .5 * wander(len(q), 5)) for _ in 'lr'], 1)


def crack(dur=2.5, tear=5, tail=8.5):
    """Lightning close by: the loudest value is the very first sample, then the tear, then the ground."""
    q = secs(dur); o = []
    for _ in 'lr':
        x = white(len(q)) * np.exp(-q * 26) * 1.3 + filt(white(len(q)), 'band', (500, 4200)) * np.exp(-q * tail) * 2.2 + filt(white(len(q)), 'low', 420) * np.exp(-q * 4.2) * 2.4; o.append(x)
    x = np.stack(o, 1)
    for a in np.cumsum(rng.uniform(.008, .034, tear)): i = int(a * SR); m = int(.03 * SR); x[i:i + m] += (white(m) * np.exp(-np.linspace(0, 8, m)) * rng.uniform(.7, 1.4))[:, None] * [1, .8]
    x = np.tanh(x * 1.1); x += .42 * sub(120, 38, 3.2, dur)[:, None] * smooth(0, .01, q)[:, None]; x[0] = np.abs(x).max(); x[1:12] = np.linspace(x[0] * .9, x[12], 11); return fade(peak(x), 0, .3)


# ================================================================ SEGMENT 1, repeated exactly and carried on to the cut at 10.29 s
def troy():
    r = np.random.default_rng(1184); n0 = int(SR * L.NF / L.FPS); n = int(round(T(2, 7) * SR)); t = np.arange(n) / SR; env = lambda *p: lin(t, *p); more = lambda x: np.concatenate([x, x[:n - n0]])  # its noises are periodic, so they go on without a seam
    dry, wet = np.zeros((n, 2)), np.zeros((n, 2)); H = L.HORSE_T1

    def noise(color=0.0):
        f = np.fft.rfftfreq(n0, 1 / SR); f[0] = 1; x = np.fft.irfft(np.fft.rfft(r.standard_normal(n0)) / np.maximum(f, 18) ** (color / 2), n0); return more(x / np.abs(x).max())

    def place(buf, x, at, g=1.0, p=0.0): i = int(at * SR); k = min(len(x), n - i); buf[i:i + max(k, 0)] += pan(x[:k] * g, p)

    fe = env((0, .0), (.25, .85), (2.0, 1), (3.8, .85), (5.2, .28), (6.6, .06), (10, .02)); flutter = 1 + .35 * filt(more(r.standard_normal(n0)), 'low', 9) / .02
    dry += np.stack([filt(noise(1.6), 'band', (45, 900)), filt(noise(1.6), 'band', (45, 900))], 1) * (fe * np.clip(flutter, .3, 2))[:, None] * 1.25
    for _ in range(720):
        at = r.uniform(0, 6.4); m = int(SR * r.uniform(.002, .018)); c = r.standard_normal(m) * np.exp(-np.linspace(0, 7, m)); c = filt(c, 'high', r.uniform(700, 3500)); place(dry, c, at, .30 * r.uniform(.15, 1) ** 2 * np.interp(at, t, fe), r.uniform(-.9, .9))
    k = (t > L.HORSE_T0 - .15) & (t < H); u = np.clip((t - L.HORSE_T0 + .15) / (H - L.HORSE_T0 + .15), 0, 1); ph = np.cumsum(16 + 60 * u ** 2 + 10 * np.sin(t * 9)) / SR; stick = (np.exp(-((ph % 1) * 16)) - .06) * k * (.25 + u)
    groan = sum(filt(stick, 'band', (f * .93, f * 1.07)) * g for f, g in [(172, 1.0), (268, .8), (431, .6), (742, .35), (1210, .2)]); wet += pan(groan * 1.6, -.1); dry += pan(groan * .8, -.1)

    def drum(f0, f1, dec, amt=.25, dur=2.2):
        q = np.arange(int(SR * dur)) / SR; f = f1 + (f0 - f1) * np.exp(-q * 26); x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-q * dec); x += .4 * np.sin(2 * np.pi * np.cumsum(f * 1.59) / SR) * np.exp(-q * dec * 2.4)
        return np.tanh(1.5 * (x + amt * filt(r.standard_normal(len(q)) * np.exp(-q * 55), 'low', 2600)))

    boom = drum(120, 31, 1.7, .9, 3.4); q = np.arange(int(SR * 2.6)) / SR; crash = filt(r.standard_normal(len(q)), 'low', 1500) * np.exp(-q * 3.4) * .55
    for _ in range(60):
        a = int(SR * min(2.3, r.exponential(.32))); m = int(SR * r.uniform(.01, .06)); c = r.standard_normal(m) * np.exp(-np.linspace(0, 6, m)); c = filt(c, 'band', (r.uniform(250, 700), r.uniform(1500, 4200))); crash[a:a + m] += c[:len(crash) - a] * r.uniform(.3, 1.4) * math.exp(-a / SR * 1.3)
    place(dry, boom, H, .95); place(wet, boom, H, .40); place(dry, crash, H, .62, .05); place(wet, crash, H, .55, -.05)
    dry += pan(filt(noise(.6), 'band', (180, 1700)) * np.exp(-((t - 4.35) / .72) ** 2) * 1.3, np.sin((t - 4.35) * 1.4) * .5); se = env((0, 0), (4.4, 0), (5.6, .55), (7.5, .9), (10, 1))
    for s in (0, 1): sw = .62 + .38 * np.sin(2 * np.pi * t / 3.1 + s * 1.3); dry[:, s] += filt(noise(1.1), 'band', (90, 5200)) * se * sw * .62 + filt(noise(.2), 'high', 3200) * se * sw ** 2 * .10
    for i in range(1, 11): a = H + 1.55 * i * .5; v = np.interp(a, [2.4, 5, 8, 10], [.20, .42, .72, .85]) * (.55 if i % 2 else 1); d = drum(92, 58 if i % 2 else 47, 5.2, .5, 1.4); place(dry, d, a, v * .62, .16 if i % 2 else -.12); place(wet, d, a, v * .55)

    def voice(f, g, a):
        p = np.cumsum(f * (1 + .0045 * np.sin(2 * np.pi * 5.1 * t + r.uniform(0, 6)) * np.clip((t - 4) / 2, 0, 1)) * (1 + r.normal(0, .0013))) / SR + r.uniform(); x = 2 * (p % 1) - 1
        return (sum(filt(x, 'band', (c - w, c + w), 1) * k for c, w, k in ((640, 90, 1.0), (1080, 110, .45), (2450, 160, .16))) + .28 * filt(x, 'low', 420)) * g * a

    pad1 = env((0, 0), (2.2, .10), (4.4, .42), (6.4, .75), (7.0, .55), (7.35, 0), (10, 0)); pad2 = env((0, 0), (6.7, 0), (7.4, .85), (8.7, 1.1), (9.75, 1.0), (10, 1.1))  # was .6 at 10: only below the old fade
    for ch, a in [((146.83, 174.61, 220.0, 293.66), pad1), ((116.54, 174.61, 233.08, 293.66, 349.23), pad2)]:
        for f in ch:
            for d in (-1, 0, 1): wet += pan(voice(f * 2 ** (d * 7 / 1200), .085, a), d * .7)
    dr = env((0, .25), (1.6, .6), (3, .55), (6.8, .75), (7.2, .9), (10, 1.0)); f_ = np.where(t < 7.1, 36.71, 29.14)
    for d in (.997, 1.0, 1.0035): p = np.cumsum(f_ * d) / SR; dry += pan(filt(2 * (p % 1) - 1, 'low', 190) * dr * .20, (d - 1) * 150); dry += pan(np.sin(2 * np.pi * p) * dr * .10, 0)
    he = env((0, 0), (5.35, 0), (5.7, .8), (6.5, 1), (7.05, .85), (7.35, .95), (8.7, .7), (9.5, 0), (10, 0)); p = np.cumsum(np.interp(t, [0, 7.05, 7.17, 10], [146.83, 146.83, 220.0, 220.0]) * (1 + .003 * np.sin(2 * np.pi * 4.6 * t))) / SR
    horn = filt(sum(np.sin(2 * np.pi * p * h) / h ** 1.05 * (he ** (.6 + h * .22)) for h in range(1, 15)), 'low', 2100) * .11; wet += pan(horn * 1.5, .22); dry += pan(horn * .5, .22)
    dry += pan(filt(noise(1.8), 'low', 130) * env((0, 0), (8.75, 0), (8.95, .35), (9.3, .5), (9.45, 1), (9.7, .8), (10, .9)) * 2.1, .15)
    m = int(SR * 3.0); q = np.arange(m) / SR; ir = np.stack([filt(r.standard_normal(m), 'band', (110, 5200)) * np.exp(-q * 2.3) for _ in range(2)], 1); ir[:int(.018 * SR)] = 0; ir /= np.sqrt((ir ** 2).sum(0))
    mix = filt(dry + wet * .55 + np.stack([fftconvolve(wet[:, c], ir[:, c])[:n] for c in (0, 1)], 1) * .75, 'high', 24); old = mix[:n0] * env((0, 0), (.06, 1), (9.72, 1), (10, 0))[:n0, None]; g = .80 / np.percentile(np.abs(old), 99.6)
    mix = np.clip(np.tanh(mix * np.minimum(1, t / .06)[:, None] * g * 1.15) / np.tanh(1.6) * .94, -.97, .97) * 10 ** (-1 / 20)
    global rng
    rng = np.random.default_rng(10); i = int(round(T(2, 3) * SR)); c = crack(n / SR - i / SR + .01)[:n - i]; w = np.ones(n); w[i:] = .35; w[i - 48:i] = np.linspace(1, .35, 48); mix *= w[:, None]; mix[i:] += c * .80  # f3: the nearer bolt
    k = int(.004 * SR); mix[-k:] *= (.5 + .5 * np.cos(np.pi * np.arange(1, k + 1) / k))[:, None]; return mix


# ================================================================ SEGMENT 2
@scene(T(2, 8), T(2, 88), 1, a=.35, b=.004)
def lotus(s):
    t = s.t; q = t - s.t0; drug = 1 - .012 * smooth(12.2, 13.7, t) + .0025 * np.sin(2 * np.pi * .7 * t)  # the pitch sinks with the eyelids
    strings(s, ['A5', 'D6'], s.env((10.33, 0), (11.2, .55), (13.2, .75), (13.67, .9)), 3, 5200, .5, .003, g=.32, wet=1.1, glide=drug); strings(s, ['D3', 'B3', 'F#4'], s.env((10.8, 0), (12.4, .5), (13.67, .8)), 4, 900, .9, .003, g=.34, glide=drug)
    for k, (a, n, g) in enumerate([(12, 'D4', 1), (18, 'B4', .9), (30, 'D4', .75), (37, 'B4', .8), (38, 'F#5', .4), (52, 'D4', .7), (61, 'B4', .75), (62.5, 'E5', .4), (77, 'D4', .6)]): s.add(pluck(note(n) * (1 - .012 * smooth(12.2, 13.7, T(2, a))), 2.4, bright=.55, pos=.3), T(2, a), .22 * g, (-.35, .3)[k % 2], wet=.8)
    for a, g in ((BEAT(11), .5), (11.02, .30), (11.23, .20), (11.72, .09)): s.add(rowing(1, .5), a, g * .62, .1, wet=.6)  # f8-30: the drum loses its beat
    s.add(bubbles(3.4, 9, 260, 1100), g=.11, wet=.3); surf(s, s.env((10.33, .3), (11.5, 1), (13.67, .8)), 120, 2600, 2.6, .28, .12)
    f = 226 * (1 + .03 * wander(s.n, 3) + .05 * np.sin(2 * np.pi * .9 * t)) * (1 - .05 * np.tanh((t - 12.3) * 4)); b = eq(saw(f), lambda h: np.exp(-.5 * (np.log2(np.maximum(h, 9) / 520) / 1.0) ** 2))  # one bee flies past
    s.add(unit(b) * (.75 + .25 * wander(s.n, 17)), g=.60 * np.exp(-((t - 12.3) / .62) ** 2), p=np.tanh((t - 12.3) * 2.2) * .85, wet=.10)
    for a in (11.6, 12.9): s.add(whoosh(1.0, lambda u: 700 - 300 * u, lambda u: np.sin(np.pi * u) ** 2, .8), a, .10, -.3 if a < 12 else .35, wet=.7)  # sleepers breathe


def breath(dur, out):
    """A chest as large as a hill. out: air leaves (dark, a rumble in it), otherwise it is drawn in."""
    n = int(SR * dur); e = lambda u: np.sin(np.pi * np.clip(u, 0, 1) ** (.6 if out else 1.3)) ** 1.4; w = lambda u: (.7 + .5 * np.sin(np.pi * u)) * (1 if out else 1.5); x = []
    for _ in 'lr': y = shape(white(n), lambda f, q: (vowels([(0, 'o'), (dur, 'a')], q, 2.4)(f) + .10 * np.exp(-.5 * (np.log2(np.maximum(f, 5) / (900 * w(q / dur))) / .9) ** 2)) * smooth(40, 120, f)); x.append(unit(y))
    u = np.arange(n) / n; flap = 1 + (.45 if out else .1) * np.sin(2 * np.pi * np.cumsum(19 + 6 * wander(n, 3)) / SR); return np.stack(x, 1) * (e(u) * flap)[:, None]


@scene(T(2, 88), T(2, 146) + .022, 0.72, a=.004, b=.004)
def eye(s):
    t = s.t; fire(s, s.env((13.67, 1), (14.4, .75), (15.2, .35), (16.1, .2)), .9, 70, near=.6); low = s.env((13.67, .55), (15.3, .8), (16.08, 1.15))
    strings(s, ['D1', 'D2', 'Eb2'], low, 4, 420, .7, .002, g=.62, near=.4); s.add(np.sin(2 * np.pi * 36.71 * t) * low, g=.11, wet=0)
    for a, d, o, g in ((T(2, 88) - .1, 1.0, True, .9), (14.72, .72, False, 1.0), (T(2, 128) + .06, .72, True, 1.35)): s.add(breath(d, o), a, .95 * g, wet=.35, near=.7)  # 2.2 s apart; f128: the hill rises and sinks
    for k in range(12): a = T(2, 104) + k * .099 + rng.uniform(-.012, .012); s.add(knock(((rng.uniform(90, 140), 1, 40), (rng.uniform(300, 420), .3, 70)), .15, .8, 300, 2600), a, .22 * rng.uniform(.6, 1), -.5 + k * .05, near=.8, wet=.15)  # five men run with the stake
    for k in range(5): s.add(whisper(1.35, 5, .95 + .08 * k), T(2, 103) + k * .05, .34, (-.7, -.25, .1, .45, .75)[k], near=.9, wet=.2)
    for a in (14.85, 15.22, 15.62): s.add(sing(.26, lambda q: 128 - 60 * q, lambda q: np.sin(np.pi * np.clip(q / .26, 0, 1)) ** 1.5, [(0, 'u'), (.26, 'o')], 1.3, 1.2, jit=.01), a, .50, rng.uniform(-.4, .4), near=.9, wet=.2)  # effort, under the breath
    q = secs(.022); s.add(np.sin(2 * np.pi * np.cumsum(500 + 90000 * q) / SR) * np.exp(-q * 160) + .8 * filt(white(len(q)), 'band', (1500, 7000)) * np.exp(-q * 300), T(2, 146), .75, wet=0)  # the lid parts, then six frames of nothing
    s.duck = 1 - smooth(T(2, 145), T(2, 146), t) * .999 * (t < T(2, 146)); s.duck[t >= T(2, 146)] = 1


@scene(T(2, 152), T(2, 160), 0.8, a=.01, b=.004)
def stake(s):
    t = s.t; strings(s, ['D2', 'Ab2', 'A2', 'Eb4', 'E4', 'Bb4'], s.env((16.33, .1), (16.46, .9), (16.5, 1.3), (16.67, .8)), 4, 3200, .9, .002, .5, g=.85, glide=1 + .10 * smooth(16.33, 16.52, t))
    s.add(whoosh(.18, lambda u: 500 + 2400 * u, lambda u: u ** 2, .6), T(2, 156) - .18, 1.4, lin(secs(.18), (0, -1), (.18, 0))); q = secs(.2); x = np.stack([unit(filt(white(len(q)), 'band', (2600, 11000))) for _ in 'lr'], 1) * (np.minimum(1, q / .004) * (1 + .5 * wander(len(q), 40)))[:, None]
    s.add(x, T(2, 156), 1.9, wet=.4); s.add(sub(120, 40, 5, .6), T(2, 156), .5, wet=.2)  # f156: iron in water


@scene(T(2, 156), T(2, 239), 0.7, a=.03, b=.004)
def rock(s):
    t = s.t; d = 3.5; syl = [(16.50, 17.32, 1.0, 'a'), (17.42, 17.72, .62, 'o'), (17.79, 18.06, .55, 'u'), (18.36, 18.66, .5, 'o'), (T(2, 212) - .06, T(2, 212) + .34, 1.0, 'a'), (19.32, 19.62, .5, 'o'), (19.70, 19.96, .55, 'a')]  # the roar becomes a rhythm without words
    amp = lambda q: sum(g * smooth(a, a + .07, q + s.t0) * (1 - smooth(b - .16, b, q + s.t0)) for a, b, g, _ in syl) + .0; tr = [(p - s.t0, v) for a, b, g, v in syl for p in (a, b)]; f0 = lambda q: 64 + 34 * np.exp(-((q + s.t0 - 16.95) / .34) ** 2) + 20 * np.exp(-((q + s.t0 - 18.95) / .2) ** 2) + 5 * np.sin(q * 5)
    for c, z, p in ((1.0, 1.55, 0), (.988, 1.72, -.5), (1.507, 1.35, .5)): s.add(np.tanh(2.6 * unit(sing((s.t1 - s.t0), lambda q: c * f0(q), amp, tr, .5, .42, z, (4, .012), .018, .55, 6500), .3)), g=.36 if c == 1 else .2, p=p, wet=.55, deep=.10)
    surf(s, s.env((16.5, 0), (16.7, .8), (19.96, 1)), 160, 7000, 2.2, .55, .5)  # bright shoal
    for k in (20, 21): s.add(rowing(k), BEAT(k), (.42, .26)[k % 2], .05, wet=.4)
    H = T(2, 196); w = H - T(2, 177); u = lambda q: 1900 * 2 ** (-1.7 * (np.clip(q / w, 0, 1)) ** 1.5); x = band(int(w * SR), u, .05) + .5 * band(int(w * SR), u, .5); s.add(x * (np.arange(len(x)) / len(x)) ** 1.6, H - w, .75, lin(secs(w), (0, -.1), (w, .1)), wet=.4)  # whistle
    s.add(sub(125, 36, 2.2, 1.8), H, .95, wet=.25); s.add(frame_drum(44, 3, .9), H, .5, wet=.5); s.add(splash(2.4, 1.79, 1.2), H, .80, wet=.25); s.add(bubbles(1.6, 45, 300, 3500, lambda a: math.exp(-a)), H + .19, .16)
    strings(s, ['D2', 'A2', 'D3', 'Eb3'], s.env((16.5, 0), (17.3, .35), (18.1, .8), (18.18, .1), (18.8, .3), (19.6, 1.0), (19.96, 1.4)), 4, 1300, .8, .003, .35, g=.55, glide=1 + .06 * smooth(18.9, 19.96, t))
    w = T(2, 239) - T(2, 212); s.add(np.stack([whoosh(w, lambda u: 130 * 2 ** (3.6 * u ** 1.8), lambda u: .04 + u ** 3.2, .9, .8) for _ in 'lr'], 1), T(2, 212), 2.7, wet=.15); s.add(np.sin(2 * np.pi * np.cumsum(34 + 60 * (secs(w) / w) ** 2.5) / SR) * (secs(w) / w) ** 3, T(2, 212), .42, wet=0)  # the second rock comes at the lens


# ================================================================ SEGMENT 3
@scene(T(3, 0), T(3, 20), 0.9, a=.004, b=.003)
def bag(s):
    t = s.t; skin = ((210, 1), (355, .9), (590, .7), (980, .5), (1720, .35))
    for a, d, r0, r1, g in ((20.0, .42, 26, 44, .5), (20.36, .47, 30, 95, 1.0)): s.add(creak(d, lambda u: r0 + (r1 - r0) * u ** 2, skin, .16), a, .30 * g, -.05, near=.7, wet=.12)  # ox-hide under strain
    s.add(creak(.8, lambda u: 11 + 5 * u), 20.0, .10, .4, near=.4, wet=.2)
    for k in range(4): s.add(whisper(.82, 7), 20.0 + .01 * k, .38, (-.65, -.2, .3, .7)[k], near=.8, wet=.15)
    x = np.stack([band(s.n, lambda q: 300 * (1 + .9 * q ** 2), .5, .5) for _ in 'lr'], 1); s.add(x, g=s.env((20, .12), (20.6, .4), (20.83, 1.1)) * (1 + .4 * wander(s.n, 11)), wet=.3); surf(s, np.ones(s.n), 90, 2500, 3.1, .30, .1)  # wind that wants out; the sea alongside
    s.add(rowing(24, .5), BEAT(24), .22, .1, wet=.4); strings(s, ['D2', 'Eb2'], s.env((20, .3), (20.83, .9)), 4, 700, .7, .002, .4, g=.35)


@scene(T(3, 20), T(3, 24), 1.0, a=.0004, b=.02)
def ting(s): q = secs(.06); s.add(sum(a * np.sin(2 * np.pi * f * q) * np.exp(-q * d) for f, a, d in ((2637, 1, 55), (5510, .6, 70), (7180, .4, 90), (9870, .25, 120))) * np.linspace(1, 0, len(q)) + .5 * filt(white(len(q)), 'high', 3000) * np.exp(-q * 700), T(3, 20), .62, 0, wet=0)


@scene(T(3, 24), T(3, 118), .67, a=.002, b=.5)
def winds(s):
    t = s.t; q = t - s.t0; A, B = T(3, 58), T(3, 78); calm = 1 - .80 * smooth(A - .30, A + .02, t) * (1 - smooth(B - .04, B + .03, t)); e = s.env((21, 1.25), (21.5, 1), (23.25, .9), (23.5, 1.3), (24.0, .85), (24.4, .28), (24.9, 0)) * calm
    s.add(sub(95, 36, 2.0, 2.2), T(3, 24), .75, wet=.25); s.add(np.stack([whoosh(1.5, lambda u: 2600 * 2 ** (-3.4 * u), lambda u: np.minimum(1, u * 60) * np.exp(-u * 3.6), 1.1, .3) for _ in 'lr'], 1), T(3, 24), 2.6, wet=.4)  # all winds at once, and the ring that races out
    for k, (f, w) in enumerate(((147, .10), (220, .075), (349, .055), (554, .045))):  # four winds, a quarter turn apart
        g = lambda z, k=k, f=f: f * 2 ** (.42 * np.sin(2 * np.pi * z / (2.1 + .37 * k) + k * 1.7) + .16 * np.sin(z * 7.3 + k)); x = band(s.n, g, w) + .55 * band(s.n, g, .45, .5) + .35 * band(s.n, lambda z: 2.02 * g(z), w)
        s.add(x * np.clip(1 + .45 * wander(s.n, 2.5), .15, 2.4), g=e * .95, p=.9 * np.sin(2 * np.pi * (q / 2.4 + k / 4)), wet=.35)
    s.add(np.stack([unit(filt(pink(s.n, 1.4), 'band', (40, 700))) for _ in 'lr'], 1), g=e * 1.0, wet=.1); s.add(np.stack([unit(filt(white(s.n), 'band', (1800, 9000))) for _ in 'lr'], 1), g=e * .28 * np.clip(1 + .5 * wander(s.n, 4), .2, 2))
    for a in np.sort(rng.uniform(T(3, 26), T(3, 104), 26)):  # twelve drums out of time
        v = .30 * (1 if a < A - .1 or a > B else .22) * (1 - .6 * smooth(23.9, 24.4, a)); s.add(frame_drum(rng.uniform(52, 105), 5.5, .4, 1.0), a, v * rng.uniform(.5, 1), rng.uniform(-.9, .9), wet=.5)
    for a in (21.35, 21.9, 22.2, 23.5, 23.9): s.add(creak(.4, lambda u: 18 + 30 * np.sin(np.pi * u)), a, .16, rng.uniform(-.8, .8), wet=.4)
    b = 6 / FPS  # home, seen for twenty frames: five notes of the theme, exactly twice as fast as in Ithaca, and it is torn off
    for n, k in THEME:
        if A + k * b < B - .01:
            i = int((B + .10 - A - k * b) * SR); x = pluck(note(n), 1.6, bright=1.1); y = np.arange(i) / SR + A + k * b; z = np.interp(np.cumsum(1 + 1.6 * smooth(B - .03, B + .06, y)), np.arange(len(x)), x) * (1 - smooth(B + .01, B + .07, y)); s.add(z, A + k * b, .72 if k == 3 else .52, -.12, wet=.7)
            if k in (0, 2): s.add(pluck(note(n) / 2, 1.2, bright=.6)[:i] * (1 - smooth(B, B + .05, y)), A + k * b, .26, .15, wet=.6)
    strings(s, ['D2', 'A2', 'F#3', 'D4'], s.env((21, 0), (22.1, 0), (22.6, .8), (23.2, 1), (B + .02, 1.1), (B + .07, 0)), 4, 1300, .8, g=.55); strings(s, ['Bb1', 'E3', 'Bb3', 'C#4'], s.env((21, 1.2), (22.1, .7), (22.4, 0), (23.24, 0), (23.32, 1.3), (24.2, .6), (24.8, 0)), 4, 1900, .9, .003, .6, g=.60)
    s.add(whoosh(.5, lambda u: 600 * 2 ** (3 * u), lambda u: np.exp(-((u - .32) / .13) ** 2), .5), B - .16, 1.8, lin(secs(.5), (0, -.8), (.5, .9)), wet=.3); s.add(peak(filt(white(2400) * np.exp(-np.arange(2400) / 300), 'high', 1500)), B, .28, wet=.5)


PULSE = 1.55 / 16  # twelve drums share one stroke of sixteen steps; the flagship keeps the beat of the film


@scene(T(3, 94), T(4, 0), 0.85, a=.25, b=.004)
def harbour(s):
    t = s.t; full = lambda a: float(lin(a, (24.1, .22), (25.2, .5), (25.83, .95), (27, 1.0), (28.5, 1.0))); ship = {n: T(3, f) for f, n in HITS}; order = [n for _, n in HITS]; pat = [(3, 11), (14,), (6,), (2, 10), (7, 15), (5, 13), (9,), (1,), (12, 4), (6, 14), (10, 2)]
    for j, n in enumerate(order):  # eleven drums, each from its ship, until the frame it is hit
        pitch = (66, 72, 78, 88, 98, 104, 110, 118, 131, 139, 82)[j]; dead = ship[n]; first = 24.3 + .085 * ((j * 5) % 11)
        for k in range(0, 8):
            for st in pat[j]:
                a = BEAT(28) + 1.55 * k + st * PULSE + rng.normal(0, .004)
                if first < a < dead - .035: x = frame_drum(pitch, 6, .45, .9); i = max(1, int((dead - a) * SR)); w = np.ones(len(x)); w[i:] = np.exp(-np.arange(len(x) - min(i, len(x))) / (.006 * SR)); s.add(x * w, a, .36 * full(a) * rng.uniform(.8, 1.1), SHIP_X[n] / 23, wet=.35)
    for k in range(29, 37):  # the twelfth: his own, and at last alone
        a = BEAT(k); v = .34 * full(a) if a < T(3, 202) else .62; s.add(rowing(k), a, v * (.72 if k % 2 else 1), .5 * (1 - smooth(27, 28.6, a)), wet=.45 if a < 28.4 else .12)
    surf(s, s.env((23.9, 0), (24.3, .5), (28.4, .5), (29, 1), (30, 1.3)), 90, 3500, 3.1, .42, .2); s.add(bubbles(6, 16, 300, 1800), T(3, 96), .17, wet=.7)  # water in a bowl
    for a, d, g in ((T(3, 107), .34, 1), (T(3, 107) + .40, .26, .8), (T(3, 107) + .72, .2, .5), (28.98, .4, .35)): s.add(sing(d, lambda z: 1150 + 420 * np.sin(np.pi * np.clip(z / d, 0, 1) ** .6) - 330 * z / d, lambda z: np.sin(np.pi * np.clip(z / d, 0, 1) ** .7), [(0, 'i'), (d * .5, 'a'), (d, 'e')], .5, .25, .55, (24, .012), .008), a, .28 * g, .55, wet=1.0)  # one gull
    for f, ch, g in ((126, ['D2', 'A2'], .7), (132, ['D2', 'A2', 'Eb3', 'Ab3'], .9), (138, ['D2', 'A2', 'Eb3', 'Ab3', 'D4', 'E4'], 1.2)): a = T(3, f); strings(s, ch, np.where(t < a, 0, 1) * smooth(a, a + .03, t) * np.exp(-np.maximum(t - a, 0) * 3.0) * g, 4, 2300, .9, .002, g=.95); s.add(sub(80, 30, 3, 1.2), a, .32 * g, wet=.3); s.add(creak(.35, lambda u: 9 + 20 * u, ((95, 1), (150, .8), (260, .5))), a - .06, .16 * g, 0, wet=.6)  # one, three, eleven shadows stand up
    strings(s, ['D2', 'F2', 'Bb2', 'D3'], s.env((23.9, 0), (25.7, 0), (26.4, .5), (27.9, 1.15), (28.03, .2), (28.36, .35), (28.42, 0)), 4, 1500, .9, .003, .55, g=.42)
    for (f, n), g in zip(HITS, (.95, .80, .84, .78, .80, .82, .76, .78, .80, .92, 1.15)):
        a = T(3, f); p = SHIP_X[n] / 26; w = .42 if f in (140, 202) else .22; last = f == 202; s.add(whoosh(w, lambda u: 1500 * 2 ** (-1.8 * u), lambda u: u ** 2.4, .5), a - w, .62 * g, p, wet=.3); s.add(sub(115, 36 if last else 44, 2.4 if last else 9, 2.0 if last else .5), a, (.62 if last else .50) * g, p * .4, wet=.25)
        s.add(wood(34 if last else 20, 1.2 if last else .5, 260, 4200, 4, .09), a, .85 * g, p, wet=.45); s.add(splash(1.6 if last else .8, 2.2 if last else 1.3, 1.1), a, .40 * g, p, wet=.4)
    for f, p in ((146, -.3), (177, .35)): s.add(splash(.9, 1.4, .9), T(3, f), .20, p, wet=.5); s.add(sub(80, 34, 6, .7), T(3, f), .22, p)
    a = T(3, 158); s.add(knock(((210, 1, 22), (430, .6, 35), (1320, .3, 60)), .5, .9), a, .60, .75, wet=.35); q = secs(.5); s.add(np.sin(2 * np.pi * np.cumsum(170 - 90 * q) / SR) * np.exp(-q * 14), a, .28, .75, wet=.3)  # outside, the cable is cut
    strings(s, ['D2'], s.env((28.4, 0), (28.7, .5), (29.4, .75), (30, .6)), 5, 700, .5, g=.45); strings(s, ['A3'], s.env((28.5, 0), (28.75, .75), (29.15, .8), (30, .5)), 2, 1500, .2, .008, g=.24, glide=2 ** (-lin(t, (23, 0), (29.15, 0), (29.27, 4), (29.68, 4), (29.78, 5), (31, 5)) / 12))  # A, F, E: what is left of a lament
    s.add(splash(.4, 1.0, .7), CATCH(36), .16, .1, wet=.1); s.add(whoosh(.7, lambda u: 700 + 500 * u, lambda u: np.sin(np.pi * u) ** 2, .8, .5), CATCH(36) + .05, .26, .1, wet=.1); s.add(creak(.6, lambda u: 14 + 12 * u), CATCH(36) + .03, .09, .1, wet=.1)  # and his oars


# ================================================================ SEGMENT 4
def feet(s, at, g, p, kind='earth', **kw):
    if kind == 'earth': x = knock(((rng.uniform(75, 110), 1, 45),), .16, 1.1, 250, 2200)
    elif kind == 'hoof': x = knock(((rng.uniform(850, 1250), .8, 75), (rng.uniform(1900, 2900), .5, 110), (190, .7, 60)), .12, .5, 800, 6000)
    else: x = knock(((rng.uniform(120, 170), 1, 50), (rng.uniform(420, 700), .35, 90)), .14, .7, 700, 5200); y = filt(white(len(x)), 'band', (1800, 6500)) * np.exp(-((np.arange(len(x)) / SR - .045) / .016) ** 2); x = x + .22 * y
    s.add(x, at, g, p, **kw)


@scene(T(4, 0), T(4, 92), 0.9, a=.006, b=.35)
def circe(s):
    t = s.t; M = T(4, 46); gone = 1 - smooth(T(4, 76), T(4, 88), t)
    for f, r, p, g in ((4700, 88, -.8, 1), (5600, 97, .75, .8), (6900, 74, .1, .45)):  # cicadas
        x = unit(band(s.n, lambda z: f, .06)); m = np.clip(np.sin(2 * np.pi * np.cumsum(r * (1 + .02 * wander(s.n, 2))) / SR), 0, 1) ** 2 * (.55 + .45 * np.sin(2 * np.pi * (5.2 + r % 3) * t + p)); s.add(x * m, g=.20 * g * gone * (1 - .75 * smooth(M, M + .05, t) * (1 - smooth(M + .4, M + 1.0, t))), p=p, wet=.35)
    for k in range(6): a = 30.12 + k * .52; w = .11; s.add(whoosh(.3, lambda u: 1800 + 900 * u, lambda u: np.sin(np.pi * u) ** 2, .5), a - .3, .10 * (a < M), .45, wet=.4); s.add(knock(((235, 1, 30), (520, .6, 45), (910, .3, 60)), .3, .4), a, w * (a < M), .5, wet=.55); s.add(knock(((180, 1, 30), (400, .5, 45)), .3, .3), a + .13, w * .6 * (a < M), .45, wet=.55)  # a loom in the house
    for k in range(3):  # twenty-two men walk up, stop, and drink
        for j in range(9): a = 29.96 + k * .47 + rng.normal(.05, .035); feet(s, a, .11 * rng.uniform(.5, 1) * (a < T(4, 26)), rng.uniform(-.35, .35), wet=.3) if a > 30 else None
    drop = lambda q: 2 ** (-7 / 12 * smooth(M - 30, M - 30 + .55, q)); mel = lambda q: note('A4') * 2 ** (lin(q, (0, 0), (.50, 0), (.60, -2), (.98, -2), (1.08, 1), (1.45, 1), (1.56, 0), (4, 0)) / 12) * drop(q)  # she hums; at f46 the hum bends down a fifth
    s.add(sing(3.7, mel, lambda q: smooth(.02, .3, q) * (1 - .25 * np.exp(-((q - .55) / .05) ** 2)) * (1 - smooth(2.7, 3.6, q)), [(0, 'm'), (M - 30, 'm'), (M - 29.5, 'u'), (3.7, 'm')], 1.1, .16), 30.0, .62, .18, wet=.75)
    s.add(sing(1.8, lambda q: note('D4') / 2 * (1 - .06 * smooth(.2, 1.6, q)), lambda q: smooth(.1, .7, q) * (1 - smooth(1.1, 1.8, q)), [(0, 'm'), (1.8, 'u')], .9, .3, 1.3), M, .42, -.2, wet=1, deep=.15); strings(s, ['Bb2', 'E3', 'G#3'], s.env((30, 0), (M, 0), (M + .5, .8), (33, .8), (33.8, 0)), 4, 1200, .9, .003, .3, g=.40)
    s.add(knock(((320, 1, 14), (740, .5, 25), (1500, .3, 40)), .5, .5), M, .34, .12, wet=.9)  # the staff
    for k in range(34): f = 1900 * 2 ** rng.uniform(0, 1.7); q = secs(.9); s.add(np.sin(2 * np.pi * f * q) * np.exp(-q * rng.uniform(5, 9)) * np.minimum(1, q / .004), M + rng.uniform(.0, .75) ** 1.2, .022, rng.uniform(-.95, .95), wet=1.1)  # gold runs over the paving
    for k in range(46): a = M + .16 + 1.35 * rng.uniform() ** .8; feet(s, a, .20 * rng.uniform(.4, 1) * float(lin(a, (31, 1), (T(4, 76), 1), (33.7, .1))), rng.uniform(-.8, .8), 'hoof', wet=.4)
    for a, d, p in ((T(4, 60), .16, -.4), (T(4, 66), .24, .3), (T(4, 70), .2, -.6), (T(4, 73), .28, .1), (T(4, 79), .2, .5)): s.add(np.tanh(3 * sing(d, lambda q: 118 + 50 * np.sin(np.pi * q / d), lambda q: np.sin(np.pi * np.clip(q / d, 0, 1)) ** .7, [(0, 'u'), (d, 'e')], .4, 1.0, 1.25, (31, .05), .03, .9)), a, .26, p, wet=.45)  # grunts
    s.add(bubbles(.6, 9, 500, 1400), T(4, 76), .3 , wet=.5, deep=.4)


@scene(T(4, 80), T(4, 163), 0.6, a=.25, b=.05)
def dead(s):
    t = s.t; big = smooth(T(4, 100), T(4, 132), t); o = s.t0  # dry at the pit; as we rise the room has no walls
    for k in range(30): a = 34.0 + 2.1 * (k / 30) ** .7; d = s.t1 - a; x = whisper(d, rng.uniform(4, 7), rng.uniform(.9, 1.3), .35); s.add(x, a, .13 * np.minimum(1, secs(d)[:len(x)] / .5) if len(secs(d)) == len(x) else .13, rng.uniform(-1, 1), wet=.2, deep=.30 + .5 * (k > 8))
    for k in (41, 42, 43, 44): a = BEAT(k); [s.add(fade(eq(frame_drum(f, 9, .04, .6, .5), lambda h: 1 / (1 + (h / 170) ** 2)), .008), a + d, g * .80, 0, wet=.04, deep=.12 * (k > 41)) for d, f, g in ((0, 43, 1), (.235, 50, .66))]  # a heart where the drum was
    for f, p, z in ((73.4, -.6, 1.25), (110, .6, 1.2), (146.8, -.3, 1.1), (155.6, .35, 1.1), (220, .1, 1.0)): d = s.t1 - 34.2; s.add(sing(d, lambda q: f * (1 - .02 * smooth(0, d, q)), lambda q: smooth(0, 1.5, q), [(0, 'u'), (d * .6, 'o'), (d, 'a')], 1.0, .55, z, (4.3, .008), .006), 34.2, .26, p, wet=.2, deep=.7)  # the many
    s.add(np.stack([band(s.n, lambda q: 210 + 60 * np.sin(q * 2.2), .5, .7) for _ in 'lr'], 1), g=.10 + .45 * big, wet=0, deep=.5); strings(s, ['D1', 'D2'], .25 + .6 * big, 4, 330, .6, .002, g=.45, wet=.1, deep=.4)
    a = T(4, 150); s.add(sum(g * np.sin(2 * np.pi * f * secs(1.0)) * np.exp(-secs(1.0) * d) for f, g, d in ((1240, 1, 5), (2875, .6, 7), (4390, .4, 9), (6900, .2, 14))) * np.minimum(1, secs(1.0) / .012), a, .15, .05, wet=.2, deep=.6)  # he lifts the sword
    s.add(whoosh(.6, lambda u: 1500 - 900 * u, lambda u: np.sin(np.pi * u ** .5) ** 2, .8), a, .55, 0, deep=.7); s.duck = 1 - smooth(T(4, 154), T(4, 163), t)  # and at the islet all stops


@scene(T(4, 162), T(5, 6), 1.05, a=.05, b=.25)
def sirens(s):
    t = s.t; b = .43; A = T(4, 164); mute = smooth(T(4, 190), T(4, 197), t); near = lin(t, (36.7, .62), (38.0, 1), (39.0, 1), (39.45, .5), (40, .0))  # closest at 38-39 s
    line = [(n, A + k * b) for n, k in THEME[:7]]; low = dict(zip(['D5', 'A4', 'B4', 'F#4', 'G4'], ['F#4', 'F#4', 'G4', 'D4', 'E4']))  # they know more of the way home than the wind let through, but not its end; the theme lies on top
    for who, (p, z, g, lag) in enumerate(((-.34, 1.0, 1.0, 0), (.36, .94, .62, .028))):
        pt = []
        for n, a in line: f = 12 * math.log2(note(n if who == 0 else low[n])); a += lag - A; pt += [(a - .05 if pt else -1, pt[-1][1] if pt else f), (a + .06, f)]
        end = 3.55; pt += [(2.75, pt[-1][1]), (end, pt[-1][1] - 1.6)]; am = lambda q: smooth(0, .22, q) * (1 - smooth(2.7, end, q)) * (1 - .22 * sum(np.exp(-((q + A - a) / .035) ** 2) for _, a in line[1:]))
        x = sing(end, lambda q: 2 ** (lin(q, *pt) / 12), am, [(0, 'u'), (.35, 'a'), (.86, 'o'), (1.0, 'a'), (1.4, 'o'), (2.0, 'a'), (2.6, 'u'), (end, 'u')], .62, .26, z, (5.4 - .4 * who, .0085), .0035); q = secs(end); s.add(x, A, 1.0 * g * np.interp(q + A, t, near)[:len(x)], p, wet=.10, near=.22)
        s.add(whisper(end - .3, 2.4, z, .15), A, .10, p * 1.6, near=.2, wet=0)
    for k in (46, 48):  # his oars; when the song crosses the hull they are heard through wax
        a = CATCH(k); m = float(np.interp(a, t, mute)); y = [(splash(.35, .9, .7), 0, .17), (creak(.6, lambda u: 16 + 12 * u), .03, .10), (whoosh(.7, lambda u: 900, lambda u: np.sin(np.pi * u) ** 2, .9, .5), .05, .07)]
        for x, d, g in y: s.add(x * (1 - m) + filt(x, 'low', 230) * 2.0 * m, a + d, g, .42, wet=.08)
    s.add(creak(.45, lambda u: 16 + 12 * u), 36.80, .08, .45, wet=.05); s.add(bubbles(3.2, 6, 500, 1500), A, .06, wet=.05)
    for a, p0, p1 in ((T(4, 200), -.7, .8), (T(4, 209), -.9, .6)): s.add(whoosh(.8, lambda u: 260 + 160 * np.sin(np.pi * u), lambda u: np.sin(np.pi * u) ** 2 * (1 + .3 * np.sin(u * 21)), .7, .8), a, .42, lin(secs(.8), (0, p0), (.8, p1)), wet=.1)  # two winged shadows
    dark = s.env((36.7, 0), (T(4, 215), 0), (40, 1)); strings(s, ['D1', 'D2', 'A2'], dark, 4, 520, .6, .002, g=.55)


@scene(T(4, 212), T(5, 8), 1.0, a=.3, b=.3)
def ink(s):  # the sea and the drum that go on across the join at 40 s
    surf(s, s.env((38.8, 0), (40, 1), (40.4, 1)), 70, 2500, 3.1, .60, .15)
    for k in (48, 49): s.add(rowing(k), BEAT(k), (.44, .34)[k % 2], .12, wet=.4)


# ================================================================ SEGMENT 5
@scene(T(5, 0), T(5, 146), 0.74, a=.35, b=.004)
def strait(s):
    t = s.t; q = t - 40; X = T(5, 84); up = s.env((40, .10), (40.5, .18), (41.8, .75), (43.4, 1.0), (44.6, 1.05), (45.6, 1.3), (46.08, 1.75)); th = 2 * np.pi * q / 4  # one turn round the field in 4 s
    D = 1 - .75 * smooth(X - .03, X, t) * (1 - smooth(T(5, 94), T(5, 103), t))  # 12 dB down for ten frames
    for k, (lo, hi, c, g) in enumerate(((32, 210, 1.7, 1.25), (110, 900, 1.3, .95), (500, 5200, .7, .42))):
        for m in (0, 1): a = th + m * math.pi + k * .5; x = unit(filt(pink(s.n, c), 'band', (lo, hi))) * np.clip(1 + .28 * wander(s.n, 2.2) + .2 * np.sin(2 * np.pi * q * (1.0 + .5 * k) + a), .2, 2.2); s.add(x, g=up * D * g * (.72 + .28 * np.cos(a)) * (1.05 if m == 0 else .34), p=(.35, .8, .95)[k] * np.sin(a), wet=.18)
    strings(s, ['D1', 'D2', 'Ab2', 'D3'], s.env((40, .1), (42, .7), (43.4, 1.0), (43.5, .2), (44, .9), (46.08, 1.4)), 4, 900, .9, .003, .45, g=.75, glide=2 ** (-.10 * q + .30 * smooth(44, 46.08, t)))
    strings(s, ['A5', 'Bb5', 'E6'], s.env((40, 0), (42.6, 0), (43.0, .5), (X - .02, 1.2), (X, 0), (47, 0)), 3, 6000, .9, .002, .3, g=.42)  # six thin shadows
    sixth = 1.55 / 8
    for j in range(int((X - 40.2) / sixth) + 1):  # sixteen men to a beat, until they are fewer
        a = BEAT(49) + j * sixth
        if 40.1 < a < X - .05: s.add(rowing(49 + j // 4) if j % 4 == 0 else frame_drum(92, 7, .4, .8), a, (.62 if j % 4 == 0 else .15 + .15 * float(smooth(41.5, 43.4, a))), .3 if j % 4 else .15, wet=.3)
    for j in range(12):
        if j not in (1, 3, 4, 7, 8, 10): a = BEAT(54) + j * sixth; s.add(rowing(j // 4) if j % 4 == 0 else frame_drum(92, 7, .4, .8), a, .85 if j % 4 == 0 else .58, .15, wet=.3)  # twelve strokes with six holes in them
    for a, d, g in ((X, .17, 1), (X + .20, .10, .5)): s.add(sing(d, lambda z: 620 + 760 * np.sin(np.pi * np.clip(z / d, 0, 1) ** .55), lambda z: np.minimum(1, z / .006) * (1 - smooth(d * .6, d, z)), [(0, 'e'), (d * .3, 'a'), (d, 'o')], .5, .15, .62, (9, 0), .006), a, 1.15 * g, .62, wet=.7)  # a puppy's yelp
    for k, f in enumerate((84, 85, 86, 88, 89, 91)):  # six necks: a wet crack as each leaves the cave, its bench eight frames later
        a = T(5, f); p = .85 - .06 * k; x = knock(((rng.uniform(160, 240), 1, 40), (rng.uniform(700, 1100), .8, 80), (rng.uniform(1900, 2700), .5, 120)), .25, 1.6, 600, 9000); w = secs(.12); y = np.sin(2 * np.pi * np.cumsum(rng.uniform(260, 420) + 9000 * w * np.exp(-w * 30)) / SR) * np.exp(-w * 35)
        s.add(x, a + .001, .62, p, wet=.45); s.add(fade(y, .002), a + .012, .40, p, wet=.3); s.add(whoosh(8 / FPS, lambda u: 500 * 2 ** (1.4 * u), lambda u: u ** 2, .6), a, .55, lin(secs(8 / FPS), (0, p), (.34, .25)), wet=.2)
        s.add(wood(9, .35, 220, 3000, 5, .05), a + 8 / FPS, .42, .25 - .08 * k, wet=.35); s.add(sub(120, 45, 9, .4), a + 8 / FPS, .34, .2)
    for k, (a, d, f, v) in enumerate(((43.98, .62, 212, 'eo'), (44.07, .70, 176, 'ao'), (44.22, .58, 240, 'iu'), (44.36, .72, 158, 'oa'), (44.54, .60, 226, 'ae'), (44.70, .78, 192, 'uo'))):  # six names, cried once
        s.add(np.tanh(1.8 * unit(sing(d, lambda z: f * 2 ** ((5 * np.sin(np.pi * np.clip(z / d, 0, 1) ** .7) - 5 * smooth(d * .5, d, z)) / 12), lambda z: smooth(0, .05, z) * (1 - .45 * np.exp(-((z - d * .4) / .03) ** 2)) * (1 - smooth(d * .55, d, z)), [(0, v[0]), (d * .36, v[0]), (d * .46, v[1]), (d, v[1])], .55, .3, .98, (6, .02), .012, .15), .35)), a, .235, (.1, .5, .3, .7, .0, .45)[k], wet=.9, deep=.12)


@scene(T(5, 150), T(5, 186), 0.8, a=.002, b=.6)
def eruption(s):
    t = s.t; q = t - s.t0; e = s.env((46.25, 1.0), (46.35, .55), (46.95, 1.3), (47.05, 1.0), (47.75, 0)); s.add(sub(85, 35, 1.8, 1.5), s.t0, .85, wet=.3); s.add(splash(3, 1.45, 1.4), s.t0, .55, wet=.3)
    for c, (w, g) in enumerate(((1.5, 1.5), (.8, .7))): s.add(np.stack([band(s.n, lambda z: (150, 500)[c] * 2 ** (3.0 * smooth(0, .75, z)), w, .8) for _ in 'lr'], 1), g=e * g, wet=.25)  # she throws it all back up, to the lens
    s.add(np.stack([unit(filt(white(s.n), 'high', 2500)) for _ in 'lr'], 1), g=s.env((46.25, .1), (46.85, .55), (47.1, .4), (47.75, 0)), wet=.2); strings(s, ['D2', 'A2', 'Eb3', 'A3', 'D4'], s.env((46.25, .5), (46.95, 1.2), (47.1, 0), (48, 0)), 4, 2200, .9, .002, .5, g=.6, glide=2 ** (.6 * smooth(0, .75, q)))


@scene(T(5, 160), T(6, 34), 1.0, a=.3, b=.5)
def bolt(s):
    t = s.t; Z = T(5, 198); i = int(round((Z - s.t0) * SR)); after = (t >= Z)
    surf(s, s.env((46.6, 0), (47.2, .55), (Z - .01, .45), (Z, 0), (48.6, .15), (50, .55), (51.4, .3)), 60, 1500, 3.1, .42, .08)
    for k, g in ((58, .50), (58.5, .16), (59, .74)): s.add(rowing(int(k), .8), 2 + .775 * k, g, .0, wet=.12, near=.3)  # calm; the next beat never comes
    s.add(crack(2.6, 7, 5.5) * (1 - .6 * smooth(.20, .32, secs(2.6)))[:, None], Z, 1.7, wet=0); s.add(thunder(2.6, .25, 240), Z + .06, 1.0, wet=.25); r = T(5, 206); s.add(filt(crack(1.2, 3), 'low', 6000), r, .75, .15, wet=.4)  # f198: the loudest, dry, on one sample; f206 it strikes again
    s.add(wood(70, 1.6, 180, 5000, 2.0, .3), Z + .10, .50, 0, wet=.12); s.add(creak(.5, lambda u: 14 + 70 * u ** 2), T(5, 200), .30, -.05, wet=.15); s.add(wood(24, .7, 160, 3500, 4, .1), T(5, 212), .42, -.1, wet=.2); s.add(splash(1.2, 1.8, .8), T(5, 212) + .03, .22, -.1, wet=.2)  # the mast goes over the stern
    q = secs(2.2); s.add((np.sin(2 * np.pi * 3520 * q) + .5 * np.sin(2 * np.pi * 5274 * q)) * smooth(0, .15, q) * np.exp(-q * 2.1), Z + .15, .075, wet=0)  # what the ear does afterwards
    e = s.env((48.25, 0), (48.6, .8), (49.0, .55), (T(5, 234), .02), (52, 0)); fire(s, e, .42, 60, wet=.05); s.add(np.stack([unit(filt(white(s.n), 'band', (2500, 9000))) for _ in 'lr'], 1), g=e * .16 * np.clip(1 + .8 * wander(s.n, 6), 0, 3))  # fires hiss out
    s.add(bubbles(2.7, 22, 220, 1400, lambda a: math.exp(-a * .7)), T(5, 206), .22, wet=.05); s.add(bubbles(2.6, 4, 260, 900), 49.6, .10, wet=.1)
    for a, d, o, g in ((49.02, .46, 0, 1.0), (49.56, .62, 1, .9), (50.30, .52, 0, .6), (50.90, .62, 1, .45)):  # one man breathing
        n = int(d * SR); u = np.arange(n) / n; x = shape(white(n), lambda f, w: (vowels([(0, 'e' if o else 'a'), (d, 'a' if o else 'i')], w, 1.02)(f) + .02) * smooth(180, 600, f) * (1.6 if o else 1)); s.add(unit(x) * np.sin(np.pi * u ** (.55 if o else 1.2)) ** 1.5 * (1 + .25 * wander(n, 22)), a, .33 * g, .08, wet=.03, near=.15)
    for a in (49.35, 50.12, 50.85): s.add(creak(.55, lambda u: 8 + 9 * np.sin(np.pi * u)), a, .085, -.15, wet=.12)  # keel against mast


# ================================================================ SEGMENT 6
SEVEN = list(zip((36, 44, 52, 60, 68, 76, 84), ('D4', 'E4', 'F#4', 'G4', 'A4', 'B4', 'C#5')))  # seven years; the octave is kept back


@scene(T(6, 0), T(6, 96), 0.8, a=.4, b=.35)
def calypso(s):
    t = s.t; strings(s, ['A5'], s.env((50, 0), (50.7, .8), (51.4, .8), (52.4, .35), (54, 0)), 2, 5000, .3, .003, g=.24, wet=1.0); s.add(creak(.7, lambda u: 7 + 6 * u), 50.62, .07, .2, wet=.2)  # one high string
    x = np.stack([shape(white(s.n), lambda f, q: np.exp(-.5 * (np.log2(np.maximum(f, 5) / (520 * 2 ** (1.5 * np.sin(2 * np.pi * (q / 1.9 + k * .11)) ** 2))) / 1.1) ** 2), 8192) for k in (0, 1)], 1); e = s.env((50.8, 0), (51.5, .8), (53, 1), (53.9, .25))
    s.add(unit(x), g=e * (.62 + .38 * np.sin(2 * np.pi * (t - 51) / 1.9)) * .62, wet=.35)  # surf, stretched
    for f, n in SEVEN: s.add(pluck(note(n), 2.2, bright=.8), T(6, f), .40, .10 * (f - 60) / 24, wet=.6)
    pt = [(0, 'F#4'), (.55, 'F#4'), (.66, 'A4'), (1.25, 'A4'), (1.37, 'G4'), (1.9, 'G4'), (2.05, 'E4'), (3, 'E4')]; f = lambda q: 2 ** (lin(q, *[(a, 12 * math.log2(note(n))) for a, n in pt]) / 12)  # one kind voice
    s.add(sing(2.75, f, lambda q: smooth(0, .4, q) * (1 - smooth(1.95, 2.7, q)), [(0, 'm'), (.7, 'o'), (1.5, 'u'), (2.75, 'm')], 1.15, .22, 1.02, (5, .007)), T(6, 28), .50, -.2, wet=.65); strings(s, ['D3', 'A3', 'D4'], s.env((50.9, 0), (51.8, .5), (53, .6), (53.7, 0)), 4, 1000, .9, g=.30)


@scene(T(6, 86), 60.0, 0.84, a=.3, b=.05)
def ithaca(s):
    t = s.t; M = T(6, 140); surf(s, s.env((53.6, 0), (54.2, .5), (57, .55), (58.4, 1), (60, .9)), 80, 4200, 3.4, .28, .22)
    s.add(np.stack([band(s.n, lambda q: 380, .9, .6) for _ in 'lr'], 1), g=s.env((53.6, .0), (53.9, .16), (55, .05), (60, .04)), wet=.3)  # mist
    for a, g, p in ((T(6, 96), 1, -.5), (T(6, 96) + .21, .55, -.5), (T(6, 121), .5, -.62), (T(6, 146), .35, -.7)): q = secs(.8); x = sum(b * np.sin(2 * np.pi * 1130 * r * q) * np.exp(-q * d) for r, b, d in ((1, 1, 7), (1.47, .6, 10), (2.09, .5, 12), (2.71, .35, 16), (3.9, .2, 24))) + .3 * filt(white(len(q)), 'high', 2500) * np.exp(-q * 350); s.add(fade(x, .0006), a, .085 * g, p, wet=.8)  # goat bell
    D = T(6, 104); s.add(creak(.34, lambda u: 22 + 38 * np.sin(np.pi * u * .9), ((310, 1), (505, .8), (830, .5), (1480, .3))), D, .15, .35, wet=.5); s.add(knock(((118, 1, 22), (265, .6, 35), (610, .3, 60)), .4, .4), D + .36, .20, .35, wet=.55)  # a door
    for k, f in enumerate((112, 118.5, 125, 131, 136.5)): feet(s, T(6, f), .17, -.62 + .13 * k, 'stone', wet=.4)  # his steps, and hers, lighter
    for k, f in enumerate((114, 119, 124, 128.5, 133, 138)): feet(s, T(6, f), .11, .62 - .11 * k, 'stone', wet=.4)
    b = .5  # f140: two shadows become one; the withheld note, and from it the whole theme, home at the title (f200)
    for n, k in THEME: a = M + k * b; last = k == 5; s.add(pluck(note(n), 1.65 if last else 3.0, bright=.95), a, (.80 if last else .66 if k == 0 else .52), -.08, wet=.7)
    for a, ch in ((0, 'D3 A3'), (2, 'B2 F#3'), (3, 'G2 D3'), (4, 'A2 E3'), (5, 'D2 A2 D3 F#3 A3 D4')): [s.add(pluck(note(n), 1.6 if a == 5 else 2.4, bright=.6, pos=.25), M + a * b + .018 * j, .24, .15 - .05 * j, wet=.7) for j, n in enumerate(ch.split())]
    ch = [(M, ['D2', 'A2', 'D3', 'F#3', 'A3'], M + 1.0), (M + 2 * b, ['B1', 'F#2', 'B2', 'D3', 'F#3', 'B3'], M + 1.5), (M + 3 * b, ['G1', 'G2', 'B2', 'D3', 'G3', 'D4'], M + 2.0), (M + 4 * b, ['A1', 'A2', 'E3', 'G3', 'C#4', 'E4'], M + 2.5), (M + 5 * b, ['D1', 'D2', 'A2', 'D3', 'F#3', 'A3', 'D4', 'F#4'], 60)]
    lev = s.env((M - .01, 0), (M + .55, .40), (T(6, 152), .48), (57.4, .80), (58.33, 1.15), (58.7, 1.1), (59.35, .55), (59.9, 0))
    for a, c, z in ch: strings(s, c, lev * smooth(a - .05, a + (.5 if a == M else .14), t) * (1 - smooth(z - .06, z + .16, t)), 4, 1700, .9, .0045, g=.80, wet=1.0)
    for n, p, z in (('D4', -.5, 1.1), ('F#4', .5, 1.02), ('A4', -.2, 1.0), ('D5', .25, .97)): d = 60 - 58.0; s.add(sing(d, lambda q: note(n) * (1 - .055 * (1 - smooth(.18, .34, q)) * (n in ('D4', 'D5'))), lambda q: smooth(0, .5, q) * (1 - smooth(1.05, 1.9, q)), [(0, 'u'), (.45, 'a'), (1.2, 'a'), (d, 'u')], 1.1, .45, z, (5.1, .006)), 58.0, .30, p, wet=1.0)  # breath of a choir under the title
    for k, g in ((70, .40), (72, .50)): [s.add(fade(eq(rowing(1, .3), lambda h: 1 / (1 + (h / 420) ** 2)), .005), BEAT(k) + d, g * v, 0, wet=.35) for d, v in ((0, 1), (.25, .55))]  # the rowing drum as a heart, twice
    s.duck = 1 - smooth(59.25, 59.96, t) ** 1.5; s.side = .62  # the long wide chord must survive one loudspeaker


# ---------------------------------------------------------------- master
def limit(x, ceiling=10 ** (-2.3 / 20), start=0.0, ahead=.0025, release=.09):
    """True-peak limiter: 4x oversampled peaks, looks ahead, lets go slowly. Before `start` nothing is touched. The ceiling leaves 1.2 dB for what AAC adds at the bolt."""
    pk = np.abs(np.stack([resample_poly(x[:, c], 4, 1) for c in (0, 1)], 1)).max(1).reshape(-1, 4).max(1); need = np.minimum(1, ceiling / np.maximum(pk, 1e-9)); a = int(ahead * SR); need[:int(start * SR)] = 1; g = minimum_filter1d(need, 2 * a + 1)
    H = 32; b = np.minimum.reduceat(g, np.arange(0, len(g), H)); k = math.exp(-H / SR / release); v = 1.0; o = np.empty(len(b))
    for i, z in enumerate(b): v = min(z, 1 - (1 - v) * k); o[i] = v
    g = np.minimum(np.repeat(o, H)[:len(g)], g); w = np.hanning(a + 2)[1:-1]; g = np.convolve(np.pad(g, a, mode='edge'), w / w.sum(), 'same')[a:-a]; g[:int(start * SR)] = 1; return x * g[:, None], g


def render(name):
    for k, (n, t0, t1, a, b, fn) in enumerate(SCENES):
        if n == name: s = Scene(t0, t1, 1000 + 7 * k, a, b); fn(s); return s.out()


def master(parts=None):
    n = int(DUR * SR); m = np.zeros((n, 2)); x = troy() if parts is None else parts['troy']; m[:len(x)] += x
    for name, t0, *_ in SCENES: x = (render(name) if parts is None else parts[name]) * MIX[name]; i = int(round(t0 * SR)); k = min(len(x), n - i); m[i:i + k] += x[:k]
    return limit(m, start=T(2, 0))


def write(path, x):
    d = np.random.default_rng(5).triangular(-1, 0, 1, x.shape) * np.any(x, 1)[:, None]
    with wave.open(path, 'wb') as f: f.setnchannels(2); f.setsampwidth(2); f.setframerate(SR); f.writeframes(np.clip(np.round(x * 32767 + d), -32767, 32767).astype('<i2').tobytes())


def cut(src, k, out):
    """Segment k (1..6) of a master, exactly 10 s, with 20 ms ramps."""
    with wave.open(src) as f: f.setpos((k - 1) * 10 * SR); x = np.frombuffer(f.readframes(10 * SR), '<i2').reshape(-1, 2) / 32767
    r = int(.02 * SR); w = np.ones(len(x)); w[:r] = np.arange(r) / r; w[-r:] = np.arange(r)[::-1] / r
    with wave.open(out, 'wb') as f: f.setnchannels(2); f.setsampwidth(2); f.setframerate(SR); f.writeframes(np.round(x * w[:, None] * 32767).astype('<i2').tobytes())


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('wav'); ap.add_argument('--cut', nargs=2, metavar=('N', 'OUT')); ap.add_argument('--parts', metavar='DIR'); A = ap.parse_args()
    if A.cut: cut(A.wav, int(A.cut[0]), A.cut[1])
    else: x, g = master(); write(A.wav, x); print(f'{A.wav}: {len(x) / SR:.3f} s, peak {20 * math.log10(np.abs(x).max()):.2f} dBFS, limiter at most {20 * math.log10(g.min()):.1f} dB')
    if A.parts: os.makedirs(A.parts, exist_ok=True); [cut(A.wav, k, os.path.join(A.parts, f'score_seg{k}.wav')) for k in range(1, 7)]
