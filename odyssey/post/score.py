"""Score and sound design for the Troy shot, synthesised from scratch and locked to the picture timings."""
import math, os, sys, wave
import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import layout as L

SR, DUR = 48000, L.NF / L.FPS
n = int(SR * DUR)
t = np.arange(n) / SR
rng = np.random.default_rng(1184)


def env(*pts):
    p = np.array(pts, float)
    return np.interp(t, p[:, 0], p[:, 1])


def filt(x, kind, f, o=2):
    return sosfilt(butter(o, f, kind, fs=SR, output='sos'), x)


def noise(color=0.0):
    f = np.fft.rfftfreq(n, 1 / SR)
    f[0] = 1
    s = np.fft.rfft(rng.standard_normal(n)) / np.maximum(f, 18) ** (color / 2)
    x = np.fft.irfft(s, n)
    return x / np.abs(x).max()


def pan(x, p):
    a = (np.clip(p, -1, 1) + 1) * math.pi / 4
    return np.stack([x * np.cos(a), x * np.sin(a)], 1)


def place(buf, x, at, g=1.0, p=0.0):
    i = int(at * SR)
    k = min(len(x), n - i)
    if k > 0:
        buf[i:i + k] += pan(x[:k] * g, p)


dry, wet = np.zeros((n, 2)), np.zeros((n, 2))
H = L.HORSE_T1

# ---- fire: roar, flutter and crackle, left behind as the camera reaches the sea
fe = env((0, .0), (.25, .85), (2.0, 1), (3.8, .85), (5.2, .28), (6.6, .06), (10, .02))
flutter = 1 + .35 * filt(rng.standard_normal(n), 'low', 9) / .02
roar = np.stack([filt(noise(1.6), 'band', (45, 900)), filt(noise(1.6), 'band', (45, 900))], 1)
dry += roar * (fe * np.clip(flutter, .3, 2))[:, None] * 1.25
for _ in range(720):
    at = rng.uniform(0, 6.4)
    m = int(SR * rng.uniform(.002, .018))
    c = rng.standard_normal(m) * np.exp(-np.linspace(0, 7, m))
    c = filt(c, 'high', rng.uniform(700, 3500))
    place(dry, c, at, .30 * rng.uniform(.15, 1) ** 2 * np.interp(at, t, fe), rng.uniform(-.9, .9))

# ---- the horse: groaning timber, then the fall
k = (t > L.HORSE_T0 - .15) & (t < H)
u = np.clip((t - L.HORSE_T0 + .15) / (H - L.HORSE_T0 + .15), 0, 1)
rate = 16 + 60 * u ** 2 + 10 * np.sin(t * 9)
ph = np.cumsum(rate) / SR
stick = (np.exp(-((ph % 1) * 16)) - .06) * k * (.25 + u)
groan = sum(filt(stick, 'band', (f * .93, f * 1.07)) * g for f, g in [(172, 1.0), (268, .8), (431, .6), (742, .35), (1210, .2)])
wet += pan(groan * 1.6, -.1)
dry += pan(groan * .8, -.1)


def drum(f0, f1, dec, noise_amt=.25, dur=2.2):
    m = int(SR * dur); q = np.arange(m) / SR
    f = f1 + (f0 - f1) * np.exp(-q * 26)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-q * dec)
    x += .4 * np.sin(2 * np.pi * np.cumsum(f * 1.59) / SR) * np.exp(-q * dec * 2.4)
    s = rng.standard_normal(m) * np.exp(-q * 55)
    return np.tanh(1.5 * (x + noise_amt * filt(s, 'low', 2600)))


boom = drum(120, 31, 1.7, .9, 3.4)
q = np.arange(int(SR * 2.6)) / SR
crash = filt(rng.standard_normal(len(q)), 'low', 1500) * np.exp(-q * 3.4) * .55
for _ in range(60):          # splintering planks
    a = int(SR * min(2.3, rng.exponential(.32))); m = int(SR * rng.uniform(.01, .06))
    c = filt(rng.standard_normal(m) * np.exp(-np.linspace(0, 6, m)), 'band', (rng.uniform(250, 700), rng.uniform(1500, 4200)))
    crash[a:a + m] += c[:len(crash) - a] * rng.uniform(.3, 1.4) * math.exp(-a / SR * 1.3)
place(dry, boom, H, .95); place(wet, boom, H, .40)
place(dry, crash, H, .62, .05); place(wet, crash, H, .55, -.05)

# ---- the camera leaves the city: rush of air over the wall
wh = filt(noise(.6), 'band', (180, 1700)) * np.exp(-((t - 4.35) / .72) ** 2)
dry += pan(wh * 1.3, np.sin((t - 4.35) * 1.4) * .5)

# ---- sea: swell, hiss and hull wash
se = env((0, 0), (4.4, 0), (5.6, .55), (7.5, .9), (10, 1))
for s in (0, 1):
    sw = .62 + .38 * np.sin(2 * np.pi * t / 3.1 + s * 1.3)
    dry[:, s] += filt(noise(1.1), 'band', (90, 5200)) * se * sw * .62 + filt(noise(.2), 'high', 3200) * se * sw ** 2 * .10

# ---- rowing drum, on the stroke of the fleet, and oar wash
b = .30
hits = [(H + 1.55 * i * .5) for i in range(1, 11)]
for i, a in enumerate(hits):
    if a < DUR - .1:
        v = np.interp(a, [2.4, 5, 8, 10], [.20, .42, .72, .85]) * (1 if i % 2 else .55)
        d = drum(92, 47 if i % 2 else 58, 5.2, .5, 1.4)
        place(dry, d, a, v * .62, -.12 if i % 2 else .16); place(wet, d, a, v * .55)

# ---- low strings and choir: D minor opening into B flat as the fleet appears
def voice(f, g, a, vib=5.1, forms=((640, 90, 1.0), (1080, 110, .45), (2450, 160, .16))):
    v = 1 + .0045 * np.sin(2 * np.pi * vib * t + rng.uniform(0, 6)) * np.clip((t - 4) / 2, 0, 1)
    p = np.cumsum(f * v * (1 + rng.normal(0, .0013))) / SR + rng.uniform()
    s = 2 * (p % 1) - 1
    o = sum(filt(s, 'band', (c - w, c + w), 1) * k for c, w, k in forms) + .28 * filt(s, 'low', 420)
    return o * g * a


pad1 = env((0, 0), (2.2, .10), (4.4, .42), (6.4, .75), (7.0, .55), (7.35, 0), (10, 0))
pad2 = env((0, 0), (6.7, 0), (7.4, .85), (8.7, 1.1), (9.75, 1.0), (10, .6))
for ch, a in [((146.83, 174.61, 220.0, 293.66), pad1), ((116.54, 174.61, 233.08, 293.66, 349.23), pad2)]:
    for f in ch:
        for d in (-1, 0, 1):
            wet += pan(voice(f * 2 ** (d * 7 / 1200), .085, a), d * .7)
dr = env((0, .25), (1.6, .6), (3, .55), (6.8, .75), (7.2, .9), (10, 1.0))
f_ = np.where(t < 7.1, 36.71, 29.14)
for d in (.997, 1.0, 1.0035):
    p = np.cumsum(f_ * d) / SR
    dry += pan(filt(2 * (p % 1) - 1, 'low', 190) * dr * .20, (d - 1) * 150)
    dry += pan(np.sin(2 * np.pi * p) * dr * .10, 0)

# ---- a single bronze horn call as the sails come into view
he = env((0, 0), (5.35, 0), (5.7, .8), (6.5, 1), (7.05, .85), (7.35, .95), (8.7, .7), (9.5, 0), (10, 0))
fh = np.interp(t, [0, 7.05, 7.17, 10], [146.83, 146.83, 220.0, 220.0]) * (1 + .003 * np.sin(2 * np.pi * 4.6 * t))
p = np.cumsum(fh) / SR
horn = sum(np.sin(2 * np.pi * p * h) / h ** 1.05 * (he ** (.6 + h * .22)) for h in range(1, 15))
horn = filt(horn, 'low', 2100) * .11
wet += pan(horn * 1.5, .22); dry += pan(horn * .5, .22)

# ---- thunder answering the lightning, still far away
th = filt(noise(1.8), 'low', 130) * env((0, 0), (8.75, 0), (8.95, .35), (9.3, .5), (9.45, 1), (9.7, .8), (10, .9))
dry += pan(th * 2.1, .15)

# ---- space
m = int(SR * 3.0); q = np.arange(m) / SR
ir = np.stack([filt(rng.standard_normal(m), 'band', (110, 5200)) * np.exp(-q * 2.3) for _ in range(2)], 1)
ir[:int(.018 * SR)] = 0
ir /= np.sqrt((ir ** 2).sum(0))
rev = np.stack([fftconvolve(wet[:, c], ir[:, c])[:n] for c in (0, 1)], 1)
mix = dry + wet * .55 + rev * .75
mix = np.stack([filt(mix[:, c], 'high', 24) for c in (0, 1)], 1)
mix *= env((0, 0), (.06, 1), (9.72, 1), (10, 0))[:, None]
mix = mix / np.percentile(np.abs(mix), 99.6) * .80
mix = np.tanh(mix * 1.15) / np.tanh(1.6) * .94
mix = np.clip(mix, -.97, .97)
with wave.open(sys.argv[1], 'wb') as f:
    f.setnchannels(2); f.setsampwidth(2); f.setframerate(SR)
    f.writeframes((mix * 32767).astype('<i2').tobytes())
r = lambda a, b: 20 * math.log10(np.sqrt((mix[int(a * SR):int(b * SR)] ** 2).mean()) + 1e-9)
print('RMS dB per second:', [round(r(i, i + 1), 1) for i in range(10)], 'peak', round(float(np.abs(mix).max()), 3))
