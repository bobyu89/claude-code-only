"""Water you can see into, pale water that takes a shadow, and blur for fast things (BIBLE P5, P6, P8). Needs bpy: import it inside build(K).

    import props_water as W
    bed = W.sand(3.5)                             the ground as a function z(X, Y), sea level 0; bank= for a sand bank, land= for a K.terrain island
    W.clearwater(c, SEA, bed)                     P5: sand bed, moving caustics, ship shadows on the sand. INSTEAD of K.sea(c, SEA)
    W.clearwater(c, SEA, bed, clear=f)            ... f(t) from 1 to 0: blue-green, the bed sinks, then exactly the ordinary ink K.sea
    W.shoal(c, SEA, bed)                          P6: milky opaque water, a shadow lies crisp on it. INSTEAD of K.sea
    b = W.blur([rock], place)                     P8, in build; then b(t) in pose, instead of place(t)
    W.flow(mesh, f, t)                            P8, in pose, for a mesh that bends (necks): f(t) = all its vertices, object space

How P8 works. Tested as render.py works: persistent data, frames in any order, camera and sea without keys. blur() sets keys at frames 0, 1, 2 of the never
running Blender clock, for the given objects only, from place(t - 1/24), place(t), place(t + 1/24); children follow their parent. flow() writes the vertex
attribute 'velocity', which Cycles understands by itself. So:
- place(t) must be a pure function of t and valid one frame before and after its life; hide_render belongs in place(t) too. Give an object to blur() or move it yourself, not both.
- Everything else stays sharp in Cycles and gets its camera blur in post as before. The two add up: an object that the camera follows is blurred a little too much;
  then pass a smaller k=.
- A mesh shared by several objects cannot use flow(). The depth pass (tag z) is never blurred.

Sea(rms) is fixed for a run. For water that wakes up while it darkens use calm: Sea(rms=.15, calm=lambda X, Y, t: .15 + .85 * ...).
"""
import math
import bpy
import numpy as np
import cam, geo, kit as K, water
from land import noise
from ocean import ss

FAR = 24.0                                    # depth in metres at which nothing is left of the bed (water.Sea calls open sea 25)


def sand(depth=3.5, bars=.5, size=70, seed=3, bank=None, land=None):
    """Bed at -depth with low bars. bank=(x, y, radius, top): a round sand bank or islet foot rising to z = top.
    land: a land.Land (drawn with K.terrain as usual) from whose beach the bed runs out; it lies on the terrain under water and below it on shore."""
    def f(X, Y):
        z = -depth + bars * noise(X, Y, size, seed, 3) + bars * .25 * noise(X, Y, size * .17, seed + 1, 2)
        if bank: r = np.hypot(X - bank[0], Y - bank[1]) + 1.6 * noise(X, Y, 11, seed + 2, 4); z = z + (bank[3] - z) * (1 - ss(bank[2] - 1.5, bank[2] + 2.2 * (bank[3] + depth), r)) ** 1.6
        if land is not None:
            x, y = np.clip(X, land.x0, land.x[-1]), np.clip(Y, land.y0, land.y[-1]); D = land.dist(x, y); g = land.ground(x, y) + np.where(D < 0, .15 * ss(0, 3, -D), -.6); z = np.where((x == X) & (y == Y), np.maximum(z, g), z)
        return z
    return f


def _wrap(m):
    q = K.Mat.__new__(K.Mat); q.m, q.t = m, m.node_tree; q.b = next(n for n in q.t.nodes if n.type == 'BSDF_PRINCIPLED'); q.out = next(n for n in q.t.nodes if n.type == 'OUTPUT_MATERIAL')
    return q


def _src(s): return s.links[0].from_socket


def _sand_colour(m, p, bright, weed, seed=0.0):
    """Rippled sand without a visible tile, light and dark drifts, weed 0..1 meadows of sea grass. Returns colour, height."""
    a, b = m.tex('aerial_beach_01', 'Diffuse', p, 30, False, .35), m.tex('aerial_beach_01', 'Diffuse', p, 43, False, 1.75); k = m.ramp(m.noise(p, .045, 3), .40, .60)
    c = m.mix(1.0, m.hsv(m.mix(k, a, b), s=.75, v=bright), (1.0, .97, .90), 'MULTIPLY')
    c = m.mix(m.mul(m.ramp(m.noise(p, .030, 5, .62), .40, .64), .45), c, (.23, .22, .17))
    h = m.tex('aerial_beach_01', 'Displacement', p, 30, False, .35)
    if weed:
        g = m.add(m.noise(p, .021, 9, .66), m.mul(m.noise(p, .5, 5, .75), .16)); e = .83 - .36 * weed
        c = m.mix(m.mul(m.ramp(g, e, e + .06), .90), c, m.mix(m.ramp(m.noise(p, .8, 5, .7), .35, .7), (.012, .022, .012), (.045, .060, .026)))
    return c, h


class _bedded(K.sea):
    """K.sea that knows its bed: depth per vertex, caustic picture, extra values."""

    def __init__(s, c, model, bed, cell, focus, **kw):
        kw.setdefault('caps', 0); super().__init__(c, model, **kw); s.bed, s.cell, s.focus, s.cf, s.vals, s.high = bed, cell, focus, [], [], 0.0

    def value(s, m, f):
        """Shader value that follows a number or function of t."""
        q = m.n('Value'); s.vals.append((q, f)); return q.outputs[0]

    def material(s, *a):
        m = _wrap(super().material(*a))
        if not a[4]:                                  # caps=0, the default here: no whitecaps and swell towards a horizon, a third faster
            for q in [q for q in m.t.nodes if q.type == 'TEX_NOISE']:
                for l in list(q.outputs[0].links): e = l.to_socket; m.t.links.remove(l); e.default_value = 0
        return m

    def web(s, t):
        """Light on the bed: a million photons bent by the small waves (tile of model.B). Mean 1."""
        B, n = s.m.B, 1024; w = B.w; H = B.a * np.exp(-1j * w * (t + s.m.t_off)) + B.b * np.exp(1j * w * (t + s.m.t_off)); k1 = 2 * np.pi / B.L * np.fft.fftfreq(B.n, 1 / B.n); kx, ky = np.meshgrid(k1[:B.n // 2 + 1], k1)
        H = H * np.exp(-(np.hypot(kx, ky) * s.cell * .16) ** 2)
        def up(q): Q = np.zeros((n, n // 2 + 1), np.complex64); h = B.n // 2; Q[:h, :h] = q[:h, :h]; Q[-h + 1:, :h] = q[-h + 1:, :h]; return np.fft.irfft2(Q, (n, n)).astype(np.float32)
        gx, gy, lap = water.POOL.map(up, (1j * kx * H, 1j * ky * H, -(kx ** 2 + ky ** 2) * H)); d = s.focus / float(lap.std()) * n / B.L
        i = np.arange(n, dtype=np.float32); x, y = (i[None] + gx * d).ravel(), (i[:, None] + gy * d).ravel(); a, b = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64); u, v = x - a, y - b
        o = sum(water.POOL.map(lambda q: np.bincount(((b + q[1]) % n) * n + (a + q[0]) % n, q[2], n * n), ((0, 0, (1 - u) * (1 - v)), (1, 0, u * (1 - v)), (0, 1, (1 - u) * v), (1, 1, u * v)))).reshape(n, n)
        for ax in (0, 1): o = (np.roll(o, 1, ax) + 2 * o + np.roll(o, -1, ax)) / 4
        return np.minimum(o, 6).astype(np.float32)

    def light(s, m, p):
        s.ci = bpy.data.images.load(s.cf[-1]); s.ci.colorspace_settings.name = 'Non-Color'; o = []
        for a in (0, 1.1):                            # two turned copies, now one and now the other: no tile to be seen
            mp = m.n('Mapping'); m.link(p, mp.inputs[0]); mp.inputs['Scale'].default_value = (1 / s.m.B.L,) * 3; mp.inputs['Rotation'].default_value = (0, 0, a)
            q = m.n('TexImage', image=s.ci); m.link(mp.outputs[0], q.inputs[0]); o.append(q.outputs[0])
        k = m.ramp(m.noise(p, .07, 2), .44, .56); w = m.math('SUBTRACT', m.add(m.mul(o[0], m.math('SUBTRACT', 1, k)), m.mul(o[1], k)), 1); return m.mul(w, s.value(m, lambda t: 1.1 / (1 + (s.high / 100) ** 2)), m.add(.35, m.mul(m.noise(p, .11, 3), 1.3)))         # minus the mean, in gusts, calmer from high up where it would only be grain

    def update(s, t, view):
        s.high = view[2]; s.cf.append(f'{s.stem}_{s.k + 1}caustic.exr'); K._save(s.cf[-1], s.web(t)[::-1, :, None], 'half', compression='zips'); first = s.me is None
        super().update(t, view); n = len(s.me.vertices); v = np.empty(n * 3, np.float32); s.me.vertices.foreach_get('co', v); v = v.reshape(-1, 3); d = np.empty(n, np.float32); a = s.me.attributes['depth'].data; a.foreach_get('value', d)
        b = np.clip(-np.asarray(s.bed(v[:, 0], v[:, 1])), 0, 25); a.foreach_set('value', (np.minimum(d, b) if s.m.lands else b).astype(np.float32))
        for k in s.m.tracks:                          # no water inside the ships: a bow wave must not stand on the deck
            if t > k.gone: continue
            x, y, yaw, _ = k.state(t); X, Y = v[:, 0] - x, v[:, 1] - y; i = np.where(X * X + Y * Y < (15 * k.s) ** 2)[0]; X, Y = X[i], Y[i]; l, w = (Y * math.cos(yaw) - X * math.sin(yaw)) / k.s, (X * math.cos(yaw) + Y * math.sin(yaw)) / k.s
            v[i, 2] -= 1.2 * ss(.10, .40, geo.half_beam(np.clip(l, -14, 14)) - np.abs(w)) * (np.abs(l) < 13.2)
        K.move(s.me, v)
        if not first: s.ci.filepath = s.cf[-1]; s.ci.reload()
        for q, f in s.vals: q.outputs[0].default_value = f(t) if callable(f) else f
        s.old += s.cf[:-1]; s.cf = s.cf[-1:]

    def close(s): s.old += s.cf; super().close()


class clearwater(_bedded):
    """P5. bed: z(X, Y). extent: x0, y0, x1, y1 of the sand mesh (it sinks away at its edge).
    clear: 1 = glass, 0 = exactly the ordinary K.sea with colours deep/shallow; a function of t fades: the bed turns blue-green, sinks and is gone.
    absorb: loss per metre of water in r, g, b, counted on the way down and up.  milk: haze per metre (.01 pure .. .08 cloudy), veil its colour.
    caustics: 0..1 strength, cell their size in m, focus .3 soft .. .7 sharp.  weed: 0..1 sea-grass meadows.  bright: sand (1.7 pale, 2.2 white).
    rings: dict(at=(x, y), waves=(3.1, 4.3, 6.7), height=.035, speed=25, gain=f(t)): perfect ripples running out from a point."""

    def __init__(s, c, model, bed, clear=1.0, extent=(-240, -240, 240, 240), absorb=(.17, .044, .034), milk=.022, veil=(.010, .115, .125), caustics=.8, cell=1.3, focus=.5, weed=0.0, bright=1.7, rings=None, res=1.6,
                 deep=(.0022, .0105, .0165), shallow=(.0022, .0105, .0165), rough=.04, **kw):
        s.see = clear if callable(clear) else lambda t: clear
        f = lambda q: lambda t: tuple(a + (b - a) * float(ss(.0, .75, s.see(t))) for a, b in zip(q(t) if callable(q) else q, veil)); r = kw.pop('rough_ink', .125)
        def basin(X, Y): x0, y0, x1, y1 = extent; return bed(X, Y) - 30 * (1 - ss(0, .10, np.minimum(np.minimum(X - x0, x1 - X) / (x1 - x0), np.minimum(Y - y0, y1 - Y) / (y1 - y0))))
        super().__init__(c, model, basin, cell, focus, deep=f(deep), shallow=f(shallow), rough=rough, **kw); s.o_ = absorb, milk, caustics, rings, rough, r
        s.floor = _floor(c, basin, extent, res, bright, weed)

    def material(s, *a):
        m = super().material(*a); (absorb, milk, caustics, rings, rough, ink), p, bs = s.o_, m.world(), m.b; foam = _src(_src(bs.inputs['Base Color']).node.inputs[0]); lp = m.n('LightPath').outputs
        see = s.value(m, s.see); d = m.mul(m.at('depth'), m.math('EXPONENT', m.mul(m.math('SUBTRACT', 1, see), 3.2))); web = m.add(1, m.mul(s.light(m, p), caustics, m.math('EXPONENT', m.mul(m.at('depth'), -.05))))
        bs.inputs['Roughness'].links and m.setv(bs.inputs['Roughness'], m.add(_src(bs.inputs['Roughness']), m.mul(m.math('SUBTRACT', 1, m.ramp(see, 0, .5)), ink - rough)))
        if rings:
            q = m.n('VectorMath', operation='DISTANCE'); m.link(p, q.inputs[0]); q.inputs[1].default_value = (*rings['at'], 0); g = s.value(m, rings.get('gain', 1.0)); run = s.value(m, lambda t: rings.get('speed', 25) * t)
            u = m.math('SUBTRACT', q.outputs['Value'], run); w = m.mul(m.add(*[m.math('COSINE', m.mul(u, 2 * math.pi / l)) for l in rings.get('waves', (3.1, 4.3, 6.7))]), g)
            b = _src(bs.inputs['Normal']).node; m.setv(b.inputs['Height'], m.add(_src(b.inputs['Height']), m.mul(w, rings.get('height', .035) / 1.7))); web = m.mul(web, m.add(1, m.mul(w, .22)))
        N = _src(bs.inputs['Normal']); cc = m.n('CombineColor'); [m.setv(cc.inputs[i], m.math('EXPONENT', m.mul(d, -k))) for i, k in enumerate(absorb)]; tint = cc.outputs[0]
        eye = m.math('MAXIMUM', lp['Is Camera Ray'], lp['Is Glossy Ray'])
        # The eye looks through real refraction. Light, and all else, goes straight through and carries the caustic web to the bed: a short branch of its own, since most rays are of that kind.
        re = m.n('BsdfRefraction'); re.inputs['Roughness'].default_value = 0; re.inputs['IOR'].default_value = 1.333; m.link(tint, re.inputs['Color']); m.link(N, re.inputs['Normal'])
        gl = m.n('BsdfAnisotropic'); gl.inputs['Roughness'].default_value = rough; m.link(N, gl.inputs['Normal']); fr = m.n('Fresnel'); fr.inputs[0].default_value = 1.333; m.link(N, fr.inputs['Normal'])
        def mix(f, x, y): q = m.n('MixShader'); m.setv(q.inputs[0], f); m.link(x.outputs[0], q.inputs[1]); m.link(y.outputs[0], q.inputs[2]); return q
        k = m.mul(m.math('EXPONENT', m.mul(d, -milk)), m.ramp(see, 0, .35), m.ramp(m.at('depth'), FAR, FAR * .7)); ft = next(q for q in m.t.nodes if q.type == 'TEX_IMAGE' and q.image == s.im[0]).outputs[0]; no = lambda q: m.math('SUBTRACT', 1, q, clamp=True)
        tr = m.n('BsdfTransparent'); vm = m.n('VectorMath', operation='SCALE'); m.link(tint, vm.inputs[0]); m.setv(vm.inputs['Scale'], m.mul(web, k, no(ft))); m.link(vm.outputs[0], tr.inputs[0])
        m.link(mix(eye, tr, mix(m.mul(k, no(foam)), bs, mix(fr.outputs[0], re, gl))).outputs[0], m.out.inputs[0]); return m.m

    def update(s, t, view):
        super().update(t, view)
        s.floor.hide_render = s.see(t) < .005


def _floor(c, bed, extent, res, bright, weed):
    x0, y0, x1, y1 = extent; X, Y = np.meshgrid(np.arange(x0, x1 + res, res), np.arange(y0, y1 + res, res))
    m = K.Mat('sand bed'); p = m.world(); col, h = _sand_colour(m, p, bright, weed); m.bump(h, .8, .10); m.b.inputs['Specular IOR Level'].default_value = 0
    return K.obj('bed', K.grid('bed', np.stack([X, Y, bed(X, Y)], -1), m.done(col, 1.0)), c)


class shoal(_bedded):
    """P6. Opaque milky water over a painted bed 1.5 to 5 m deep: a shadow lies crisp on its surface, waves only show in the reflection. shallow: its colour
    in the sun over sand, deep: from about 9 m; both may be functions of t. mottle: how much of the bed shows, caustics: faint moving web, weed as in clearwater."""

    def __init__(s, c, model, bed, shallow=(.16, .36, .34), deep=(.010, .075, .085), mottle=.7, caustics=.16, weed=.25, cell=1.8, focus=.45, rough=.06, **kw):
        super().__init__(c, model, bed, cell, focus, deep=deep, shallow=shallow, rough=rough, **kw); s.o_ = mottle, caustics, weed

    def material(s, *a):
        m = super().material(*a); mottle, caustics, weed = s.o_; p, bs = m.world(), m.b; src = s.tone[1][0]; to = src.links[0].to_socket; d = m.at('depth')
        col, _ = _sand_colour(m, p, 1.0, 0); g = m.n('RGBToBW'); m.link(col, g.inputs[0]); q = m.math('POWER', m.mul(g.outputs[0], 1 / .27), 1.5)                                  # sand, drifts
        q = m.mul(q, m.math('EXPONENT', m.mul(m.math('SUBTRACT', 2.6, d), .22)), m.add(.80, m.mul(m.noise(p, .013, 6, .6), .40)))                                                # bars, clouds of silt
        if weed: n = m.add(m.noise(p, .017, 9, .64), m.mul(m.noise(p, .3, 4, .7), .10)); q = m.mul(q, m.math('SUBTRACT', 1, m.mul(m.ramp(n, .80 - .28 * weed, .86 - .28 * weed), .55)))
        q = m.mul(m.add(1 - mottle, m.mul(q, mottle)), m.add(1, m.mul(s.light(m, p), caustics)))
        v = m.n('VectorMath', operation='SCALE'); m.link(src, v.inputs[0]); m.setv(v.inputs['Scale'], q); m.link(v.outputs[0], to)
        body = m.n('BsdfDiffuse'); m.link(_src(bs.inputs['Base Color']), body.inputs[0]); m.t.links.remove(bs.inputs['Base Color'].links[0]); bs.inputs['Base Color'].default_value = (0, 0, 0, 1)
        ad = m.n('AddShader'); m.link(bs.outputs[0], ad.inputs[0]); m.link(body.outputs[0], ad.inputs[1]); m.link(ad.outputs[0], m.out.inputs[0]); return m.m


# ------------------------------------------------------------------ P8
def shutter(k=.34):
    """Switch on object motion blur (k = share of a frame, as post.GRADE['shutter']). Not in the depth pass."""
    if K.TAG == 'z': return False
    r = K.S.render; r.fps = cam.FPS; r.use_motion_blur, r.motion_blur_shutter, r.motion_blur_position = True, k, 'CENTER'; return True


class blur:
    """Cycles motion blur for objects moved by place(t). Only these are key-framed, at frames 0, 1, 2 around the picture; the camera and the sea are not, so they stay sharp."""

    def __init__(s, objs, place, k=.34):
        s.o, s.place, s.on = list(objs), place, shutter(k); bpy.context.preferences.edit.keyframe_new_interpolation_type = 'LINEAR'

    def __call__(s, t):
        if s.on:
            for f in (0, 2, 1):
                s.place(t + (f - 1) / cam.FPS)
                for o in s.o: [o.keyframe_insert(q, frame=f) for q in ('location', 'rotation_euler', 'scale')]
        else: s.place(t)


def flow(me, f, t, k=.34):
    """Vertices f(t) of a mesh that bends or breaks, blurred by their speed (Cycles reads the attribute 'velocity', metres per second)."""
    K.move(me, f(t))
    if shutter(k):
        a = me.attributes.get('velocity') or me.attributes.new('velocity', 'FLOAT_VECTOR', 'POINT')
        a.data.foreach_set('vector', ((np.asarray(f(t + .5 / cam.FPS)) - np.asarray(f(t - .5 / cam.FPS))) * cam.FPS).astype(np.float32).ravel())


# ------------------------------------------------------------------ a rock hits the water
class burst:
    """Water thrown up as thousands of white lumps on ballistic paths: a ragged crown with fingers, a torn sheet between them, a column when the crater
    closes. Real objects, so it has light, height and a shadow. Pair it with water.Splash (foam, ring wave) and a thin puff of mist.
    radius of the crater, power (m/s of the strongest jets), lean (x, y): share of the speed it keeps from the rock. Call the object with t in pose."""

    def __init__(s, c, x, y, t0, radius=6.0, power=30.0, lean=(0, .22), g=20.0, n=1.0, seed=5):
        r = np.random.default_rng(seed); s.t0, s.g, s.o = t0, g, np.array([x, y, 0.0]); P, V, R, D = [], [], [], []
        def jet(k, az, el, v, size, wide, delay=0.0, back=(.25, 1.0), r0=1.0):
            u = back[0] + (back[1] - back[0]) * r.random(k) ** .8; a, e = az + r.normal(0, wide, k), el + r.normal(0, wide * .7, k); d = np.stack([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)], 1); q = radius * r0 * r.uniform(.7, 1.05, k)
            P.append(np.stack([np.cos(a) * q, np.sin(a) * q, 0 * q], 1)); V.append(d * (v * u)[:, None] + np.array([*lean, 0]) * v * u[:, None]); R.append(size * r.lognormal(0, .45, k) * (1.15 - .65 * u)); D.append(delay + .10 * r.random(k))
        k = lambda q: max(int(q * n), 8)
        for a in np.cumsum(r.uniform(.4, 1.6, 30)) * 2 * math.pi / 30: f = r.lognormal(-.18, .32); jet(k(230 * f), a, r.uniform(.75, 1.28), power * min(f, 1.25), .27, .045)       # fingers
        for a in r.uniform(0, 6.3, 60): jet(k(80), a, r.uniform(.5, 1.35), power * r.uniform(.25, .72), .30, .14)                                                                 # sheet
        jet(k(4200), 0, 1.2, power * .42, .48, 3.0, 0, (.02, 1), .7); jet(k(1500), 0, 1.45, power * .85, .36, 3.0, .42, (.1, 1), .16)                                                 # heart, column
        s.P, s.V, s.R, s.D = (np.concatenate(q) for q in (P, V, R, D)); m = len(s.R); s.R = np.minimum(s.R, 1.0)
        f = (1 + 5 ** .5) / 2; ico = np.array([(-1, f, 0), (1, f, 0), (-1, -f, 0), (1, -f, 0), (0, -1, f), (0, 1, f), (0, -1, -f), (0, 1, -f), (f, 0, -1), (f, 0, 1), (-f, 0, -1), (-f, 0, 1)]) / math.hypot(1, f)
        F = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)])
        s.S = ico[None] * r.uniform(.55, 1.35, (m, 12, 1)); q = K.Mat('white water'); q.b.inputs['Specular IOR Level'].default_value = .3; mt = q.done((.86, .90, .91), .5); b = q.n('BsdfTranslucent'); b.inputs[0].default_value = (.80, .87, .88, 1); mx = q.n('MixShader'); mx.inputs[0].default_value = .5
        q.link(q.b.outputs[0], mx.inputs[1]); q.link(b.outputs[0], mx.inputs[2]); q.link(mx.outputs[0], q.out.inputs[0])
        s.me = K.mesh('white water', (np.zeros((m * 12, 3)), [tuple(map(int, t_)) for t_ in (F[None] + 12 * np.arange(m)[:, None, None]).reshape(-1, 3)]), [mt], True); s.ob = K.obj('white water', s.me, c)

    def __call__(s, t):
        a = t - s.t0; s.ob.hide_render = not -.01 < a < 6
        if s.ob.hide_render: return
        u = np.maximum(a - s.D, 0)[:, None]; k = .32; e = (1 - np.exp(-k * u)) / k; v = s.V * np.exp(-k * u) - np.array([0, 0, s.g]) * u; p = s.o + s.P + s.V * e - np.array([0, 0, s.g / 2]) * u * u        # drag, gravity
        w = np.linalg.norm(v, axis=1)[:, None]; d = v / np.maximum(w, 1e-3); size = s.R[:, None] * (.55 + .75 * np.minimum(u / .25, 1)) * np.exp(-.40 * u) * float(np.clip((1.70 - a) / .5, 0, 1)) * (u > 0) * (p[:, 2:] > -.4)       # torn smaller as it flies
        X = s.S * size[:, None]; X = X + d[:, None] * ((X @ d[..., None]) * np.minimum(w * .020 / np.maximum(size, .05), 3.5)[:, None]); K.move(s.me, (p[:, None] + X).reshape(-1, 3))                 # drawn out along the path, as a shutter would
