"""Shared props 1: every ship of the film, the drifting timber, shadow cards and the ring harbour (BIBLE pieces P1, P2, P4, P7).

    import props_ships as P                          # numpy only, so a segment may import it at the top
    TEXTURES = P.TEXTURES                            # Poly Haven names the harbour needs
    H = P.harbour(45)                                # a land.Land: give it to Sea(lands=[H]); in build(): P.rock(K, coll, H)
    s = P.ship(K, coll, track, SEA, 'furled', flag=True, oars='row', lamp=900)
    P.adrift(K, coll)   P.cutout(K, coll, outline, at, az, el)

Nothing here depends on the order of creation, on object names or on the last frame: same arguments, same picture. In ship coordinates the bow
is +Y, l is the distance from midships, x is to starboard (right), the sea is at 0, all before the track's scale. Angles of arguments in degrees.
"""
import functools, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, '..', 'blender')]
import geo, land
from cam import smooth
from geo import half_beam, sheer

TEXTURES = ['marble_cliff_05', 'marble_cliff_04', 'rocky_terrain_03']
HULL, DECK, TRIM, CLOTH, SPAR, SHIELD, EYE, CLAY, TUNIC, SKIN, HAIR, ROPE = range(12)
SLOTS = ['ps hull', 'ps deck', 'ps trim', 'ps cloth', 'ps spar', 'ps shield', 'eye', 'ps clay', 'ps tunic', 'ps skin', 'ps hair', 'ps rope']
MAST, YARD = 1.0, 10.0                               # l of the mast, height of the yard
BENCH = -9.6 + .93 * np.arange(22)                   # l of the 22 oars of a side
TIMBER = 3.9                                         # metres covered by the plank texture, which shows 13 planks


# ------------------------------------------------------------------ mesh building with per-part attributes
class Build(geo.Mesh):
    """geo.Mesh that also keeps, per vertex, tone (0..1, one value per part) and gu, gv (plank texture running along each board)."""

    def __init__(s, r): super().__init__(); s.r, s.at = r, []

    def add(s, v, f, mat=0, tone=None, uv=None):
        v = np.asarray(v, float).reshape(-1, 3); super().add(v, f, mat); uv = v[:, 1::-1] / TIMBER if uv is None else uv
        s.at.append(np.column_stack([np.full(len(v), s.r.random() if tone is None else tone), uv])); return s

    def merge(s, o, M=None, t=(0, 0, 0)):
        super().merge(o, M, t); s.at.append(np.concatenate(o.at) if isinstance(o, Build) else np.zeros((len(s.v[-1]), 3))); return s

    def plank(s, C, W, th=.05, mat=DECK, tone=None):
        """Board along the centre line C (n, 3); W = half its width: number (across x) or vectors."""
        C = np.asarray(C, float); W = np.asarray(W, float); W = np.outer(np.ones(len(C)) * W, (1, 0, 0)) if W.ndim < 2 else W; d = np.array([0, 0, th]); n = len(C)
        d_ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]) / TIMBER + s.r.random(); k = s.r.integers(0, 13)
        V = np.stack([C - W, C + W, C + W - d, C - W - d], 1).reshape(-1, 3); g = 1 - (.039 + (k + np.array([.1, .9, .9, .1])) / 13)
        F = [(4 * i + a, 4 * i + (a + 1) % 4, 4 * i + 4 + (a + 1) % 4, 4 * i + 4 + a) for i in range(n - 1) for a in range(4)] + [(3, 2, 1, 0), (4 * n - 4, 4 * n - 3, 4 * n - 2, 4 * n - 1)]
        return s.add(V, F, mat, tone, np.stack([np.repeat(d_, 4), np.tile(g, n)], 1))

    def ball(s, c, r, mat, M=None, nu=9, nv=6, tone=None):
        """Ellipsoid with radii r = (x, y, z)."""
        a, b = np.meshgrid(np.arange(nu) / nu * 2 * math.pi, np.linspace(-math.pi / 2, math.pi / 2, nv)); q = np.stack([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)], -1).reshape(-1, 3) * r
        F = [(j * nu + i, j * nu + (i + 1) % nu, (j + 1) * nu + (i + 1) % nu, (j + 1) * nu + i) for j in range(nv - 1) for i in range(nu)]
        return s.add((q if M is None else q @ np.asarray(M).T) + c, F, mat, tone)

    def rope(s, a, b, r=.045, sag=.12, n=6):
        t = np.linspace(0, 1, n)[:, None]; p = np.array(a, float) * (1 - t) + np.array(b, float) * t; p[:, 2] -= (4 * t * (1 - t))[:, 0] * sag; return s.tube(p, r, 5, ROPE)


def _mesh(K, name, m, extra=None, slots=SLOTS, smooth_=(HULL, SPAR, SHIELD, ROPE, CLOTH, TUNIC, SKIN, HAIR, CLAY)):
    """Blender mesh with only the slots it uses, and the attributes."""
    _materials(K); used = sorted(set(m.m)); q = geo.Mesh(); q.v, q.f, q.n, q.m = m.v, m.f, m.n, [used.index(i) for i in m.m]
    me = K.mesh(name, q, [slots[i] for i in used], [used.index(i) for i in used if i in smooth_]); a = np.concatenate(m.at)
    K.attr(me, tone=a[:, 0], gu=a[:, 1], gv=a[:, 2], **(extra or {})); return me


# ------------------------------------------------------------------ materials
def _materials(K):
    if 'ps hull' in K.MATS: return

    def wood(name, tint, sat, val, rough, lo=.62, wet=0.0, bump=.5):
        m = K.Mat(name); co = m.objco(); uv = m.n('CombineXYZ'); m.link(m.at('gu'), uv.inputs[0]); m.link(m.at('gv'), uv.inputs[1]); t = m.at('tone')
        im = m.tex('weathered_brown_planks', 'Diffuse', uv.outputs[0], 1, False); c = m.hsv(im, s=sat, v=m.mul(m.add(m.mul(t, 1.5 * (1 - lo)), lo + .1), val)); c = m.mix(1.0, c, tint, 'MULTIPLY')
        c = m.mix(m.mul(m.ramp(m.noise(co, .45, 6, .62), .50, .72), .45), c, (.030, .024, .019))                       # tar, damp and dirt
        if wet: c = m.mix(wet, c, m.mix(1.0, c, (.34, .33, .32), 'MULTIPLY'))
        m.bump(m.add(m.tex('weathered_brown_planks', 'Displacement', uv.outputs[0], 1, False), m.mul(m.noise(co, 14, 4), .25)), bump, .02)
        return m.done(c, rough if not wet else m.add(rough - .25, m.mul(m.noise(co, 1.5, 4), .4)))

    def cloth(name, kind):
        """kind: 'stripe', 'plain', 'flag'. Attributes: st stripe coordinate in m, bd distance used for the red border, eu ev emblem picture."""
        m = K.Mat(name); co = m.n('VectorMath', operation='ADD'); off = m.n('CombineXYZ'); m.link(m.mul(m.xyz(m.n('ObjectInfo').outputs['Color'])[0], 90), off.inputs[0]); m.link(m.objco(), co.inputs[0]); m.link(off.outputs[0], co.inputs[1]); co = co.outputs[0]
        red = m.mix(m.noise(co, .9, 5), (.30, .026, .016), (.44, .055, .030)); c = m.mix(m.noise(co, .7, 6), (.50, .41, .29), (.70, .61, .47))
        if kind == 'stripe':
            wob = m.mul(m.math('SUBTRACT', m.noise(co, 1.6, 3), .5), .05); st = m.math('ABSOLUTE', m.math('SUBTRACT', m.math('FRACT', m.add(m.mul(m.at('st'), m.add(.30, m.mul(m.xyz(m.n('ObjectInfo').outputs['Color'])[2], .34))), wob)), .5)); c = m.mix(m.ramp(st, .20, .215), c, red)
        if kind == 'flag':
            im = K.bpy.data.images.load(f'{K.WORK}/dolphin.png', check_existing=True); im.colorspace_settings.name = 'Non-Color'
            cb = m.n('CombineXYZ'); m.link(m.at('eu'), cb.inputs[0]); m.link(m.at('ev'), cb.inputs[1]); ti = m.n('TexImage', image=im, extension='CLIP'); m.link(cb.outputs[0], ti.inputs[0])
            c = m.mix(m.ramp(m.at('bd'), -.02, .02), m.mix(ti.outputs[0], c, red), red)
        c = m.mix(m.mul(m.ramp(m.noise(co, .35, 5), .50, .78), .42), c, m.mix(1.0, c, (.42, .36, .30), 'MULTIPLY'))                        # salt and damp stains
        seam = m.ramp(m.math('ABSOLUTE', m.math('SUBTRACT', m.math('FRACT', m.mul(m.at('st'), 1.35)), .5)), .035, .012); c = m.mix(m.mul(seam, .42), c, (.10, .07, .05))
        m.bump(m.add(m.noise(co, 1.7, 6, .6), m.mul(m.noise(co, 9, 3), .10), m.mul(seam, .12)), .6, .10); _, old, _ = m.xyz(m.n('ObjectInfo').outputs['Color']); c = m.mix(m.mul(old, .55), c, m.mix(.5, c, (.50, .37, .23)))      # object colour y: sun-bleached 0..1, z: stripes narrower
        m.done(c, .88)
        b = m.n('BsdfTranslucent'); m.setv(b.inputs[0], c); mx = m.n('MixShader'); mx.inputs[0].default_value = .34; m.link(m.b.outputs[0], mx.inputs[1]); m.link(b.outputs[0], mx.inputs[2]); m.link(mx.outputs[0], m.out.inputs[0])
        return m.m

    def by_tone(name, cols, rough, metal=0.0, dirt=.35):
        m = K.Mat(name); m.b.inputs['Metallic'].default_value = metal; c = m.steps(m.at('tone'), [(i / len(cols), q) for i, q in enumerate(cols)]); n = m.noise(m.objco(), 7, 5, .65); m.bump(n, .35, .03)
        return m.done(m.mix(m.mul(m.ramp(n, .45, .75), dirt), c, (.04, .03, .022)), rough)

    def trim():                                       # ochre paint, rubbed through to the wood
        m = K.Mat('ps trim'); co = m.objco(); uv = m.n('CombineXYZ'); m.link(m.at('gu'), uv.inputs[0]); m.link(m.at('gv'), uv.inputs[1]); w = m.hsv(m.tex('weathered_brown_planks', 'Diffuse', uv.outputs[0], 1, False), s=.8, v=1.5); h = m.tex('weathered_brown_planks', 'Displacement', uv.outputs[0], 1, False)
        n = m.noise(co, 2.4, 7, .70); c = m.mix(m.noise(co, 1.1, 4), (.40, .10, .035), (.27, .060, .024)); c = m.mix(m.mul(m.ramp(m.add(n, m.mul(h, .18)), .60, .72), .8), c, w); c = m.mix(m.mul(m.ramp(m.noise(co, 1.3, 6, .65), .52, .72), .5), c, (.05, .032, .022))
        m.bump(m.add(h, m.mul(n, .5)), .5, .02); return m.done(c, m.add(.45, m.mul(n, .3)))

    def shield():                                     # painted hide with a bronze rim and boss; gu = distance from the centre
        m = K.Mat('ps shield'); R_ = m.at('gu'); paint = m.steps(m.at('tone'), [(0, (.30, .035, .020)), (.28, (.46, .36, .22)), (.55, (.060, .050, .045)), (.75, (.34, .15, .05))]); n = m.noise(m.objco(), 9, 5, .6)
        ring = m.ramp(m.math('ABSOLUTE', m.math('SUBTRACT', R_, .31)), .022, .016); c = m.mix(ring, paint, (.44, .36, .24)); br = m.math('MAXIMUM', m.ramp(R_, .435, .445), m.ramp(R_, .125, .115)); m.setv(m.b.inputs['Metallic'], m.mul(br, .85))
        c = m.mix(br, c, m.mix(n, (.40, .22, .09), (.22, .14, .07))); m.bump(n, .4, .02); return m.done(m.mix(m.mul(m.ramp(n, .5, .75), .4), c, (.04, .03, .022)), m.mix(br, (.62,) * 3, (.36,) * 3))

    def weedy():
        m = K.Mat('ps wreck'); co = m.objco(); n = m.noise(co, .8, 7, .66); c = m.mix(m.ramp(n, .44, .66), (.088, .070, .048), (.062, .074, .040)); c = m.mix(m.ramp(m.noise(co, 2.6, 5, .7), .56, .70), c, (.16, .17, .13))
        m.bump(m.add(n, m.mul(m.noise(co, 6, 4), .5)), 1.0, .10); return m.done(c, .95)
    K.MATS.update({
        'ps hull': lambda: wood('ps hull', (.115, .098, .088), .45, 1.0, .42), 'ps deck': lambda: wood('ps deck', (1.0, .90, .76), .62, 1.75, .74), 'ps trim': trim,
        'ps cloth': lambda: cloth('ps cloth', 'stripe'), 'ps plain': lambda: cloth('ps plain', 'plain'), 'ps flag': lambda: cloth('ps flag', 'flag'),
        'ps spar': lambda: by_tone('ps spar', [(.27, .17, .095), (.22, .14, .08)], .7), 'ps rope': lambda: by_tone('ps rope', [(.33, .25, .15), (.24, .17, .10)], .9),
        'ps shield': shield, 'ps clay': lambda: by_tone('ps clay', [(.42, .17, .08), (.30, .16, .09), (.45, .30, .18)], .6),
        'ps tunic': lambda: by_tone('ps tunic', [(.50, .41, .29), (.27, .075, .040), (.40, .30, .18), (.17, .13, .10), (.55, .48, .37), (.14, .16, .17)], .9), 'ps skin': lambda: by_tone('ps skin', [(.36, .19, .115), (.29, .145, .085), (.24, .115, .065)], .5, 0, .12),
        'ps hair': lambda: by_tone('ps hair', [(.022, .014, .010), (.045, .026, .016), (.012, .009, .008)], .6, 0, 0),
        'ps wet': lambda: wood('ps wet', (.95, .86, .74), .5, 1.6, .50, .74, .45, .9), 'ps wreck': weedy, 'ps limestone': lambda: _limestone(K), 'ps terrace': lambda: _limestone(K, True), 'ps block': lambda: _limestone(K, False, True), 'ps field stone': lambda: _limestone(K, True, True)})


# ------------------------------------------------------------------ men
def man(m, hip, chest, head, hands, knees, feet, up=(0, 0, 1), elbow=(0, 0, -.12), tone=None, bare=False, s=1.0):
    """One person from his joints (metres, life size times s): m is a Build; hands, knees and feet are pairs (left, right)."""
    hip, chest, head = (np.array(q, float) for q in (hip, chest, head)); r = m.r; cl, sk, hr = r.random() if tone is None else tone, r.random(), r.random(); mt = SKIN if bare else TUNIC; ct = sk if bare else cl
    ax = chest - hip; ax /= np.linalg.norm(ax); side = np.mean([np.subtract(q[1], q[0]) for q in (knees, hands)], 0); side -= ax * (side @ ax); n = np.linalg.norm(side); side = side / n if n > .05 else np.cross(ax, up); fr = np.cross(side, ax)
    nk = chest + ax * .20 * s; M = np.stack([side, fr, ax], 1)
    for c, q in ((hip, (.17, .13, .13)), (hip + (chest - hip) * .5, (.155, .115, .20)), (chest, (.205, .135, .20))): m.ball(c, np.array(q) * s, mt, M, tone=ct)
    m.tube([chest + ax * .13 * s, nk + ax * .05 * s, head], [.075 * s, .058 * s, .055 * s], 7, SKIN); hd = head - nk; hd /= np.linalg.norm(hd); H = np.stack([side, np.cross(side, hd), hd], 1)
    m.ball(head, np.array([.082, .10, .125]) * s, SKIN, H, tone=sk); m.ball(head - H[:, 1] * .022 * s + hd * .026 * s, np.array([.094, .105, .118]) * s, HAIR, H, tone=hr); m.ball(head + H[:, 1] * .055 * s - hd * .07 * s, np.array([.055, .05, .07]) * s, HAIR, H, tone=hr)
    for i, sg in enumerate((-1, 1)):
        sh = chest + side * sg * .195 * s + ax * .10 * s; ha, kn, fo = (np.array(q[i], float) for q in (hands, knees, feet)); el = (sh + ha) / 2 + np.array(elbow) * s + side * sg * .06 * s; hj = hip + side * sg * .095 * s
        m.ball(sh, np.array([.075, .075, .08]) * s, mt, M, 7, 5, ct); m.tube([sh, (sh + el) / 2, el, (el + ha) / 2, ha], np.array([.060, .056, .043, .041, .030]) * s, 6, SKIN); m.ball(ha, (.05 * s, .05 * s, .04 * s), SKIN, None, 6, 4, sk)
        m.tube([hj, hj + (kn - hj) * .62], np.array([.105, .098]) * s, 7, mt); m.tube([hj + (kn - hj) * .5, kn, kn + (fo - kn) * .4, fo], np.array([.078, .060, .058, .036]) * s, 6, SKIN)
        d = fo - kn; d = fr - d * (fr @ d) / (d @ d); m.ball(fo + d * .07 * s, (.05 * s, .10 * s, .045 * s), SKIN, M if abs(ax[2]) > .5 else None, 6, 4, sk)
    return m


def _stand(m, x, l, z, rot=0.0, s=1.0, **kw):
    """Standing man facing `rot` radians from +Y, feet at (x, l, z)."""
    r = m.r; a = r.uniform(.1, .35, 2); c, n = math.cos(rot), math.sin(rot); R = lambda x_, y, z_: (x + (x_ * c - y * n) * s, l + (x_ * n + y * c) * s, z + z_ * s)
    return man(m, R(0, 0, .92), R(0, .03, 1.33), R(0, .07, 1.66), (R(-.30, a[0], .98), R(.30, a[1], 1.0)), (R(-.11, .10, .48), R(.11, .02, .48)), (R(-.13, .05, .05), R(.13, -.08, .05)), s=s, **kw)


# ------------------------------------------------------------------ the ship
def _boards(m, r, z, x0, x1, half, lo, hi, w=.27, th=.05, joint=5.0):
    """Lengthwise planking: strips of width w that follow the outline half(l), in lengths of about `joint` metres."""
    n = max(1, round((x1 - x0) / w)); L = np.linspace(-13.6, 13.6, 137)
    for i in range(n):
        x = x0 + (i + .5) * (x1 - x0) / n; a, b = lo(i), hi(i); ok = L[(np.abs(x) + .06 < half(L)) & (L > a) & (L < b)]
        if len(ok) < 3: continue
        q = ok[0] + r.uniform(.8, joint); cut = [ok[0]]
        while q < ok[-1] - .8: cut.append(q); q += r.uniform(.7, 1.2) * joint
        for p, e in zip(cut, [*cut[1:], ok[-1]]):
            l = np.linspace(p + .012, e - .012, 5 if e - p > 2 else 3); m.plank(np.stack([0 * l + x, l, z(l) + r.uniform(-.008, .008)], 1), np.minimum((x1 - x0) / n / 2 - .010, np.maximum(half(l) - abs(x), .03)), th)


def hull(seed, part=None, platform=None, awning=False, canopy=False, cargo=True):
    """The ship without rig, oars and men. part: None whole, -1 stern half, 1 bow half of a ship torn apart at l = 1 +/- .8 (every plank ends
    elsewhere). platform (l0, l1): flush planking instead of benches and cargo there. Returns a Build."""
    r = np.random.default_rng(seed * 7 + 3); m = Build(r); J = np.random.default_rng(seed * 13 + 5).uniform(-.8, .8, 400)
    tear = lambda k: 1 + J[int(k) % 400]; lo = lambda k: tear(k) + .06 if part == 1 else -14.0; hi = lambda k: tear(k) - .06 if part == -1 else 14.0
    span = lambda k: (lambda L: np.concatenate([[lo(k)], L[(L > lo(k) + .05) & (L < hi(k) - .05)], [hi(k)]]))(np.linspace(-14, 14, 57)); has = lambda l, k=7: lo(k) + .15 < l < hi(k) - .15
    prof = [(0, -1.0), (.30, -.90), (.58, -.65), (.78, -.35), (.90, .10), (.96, .50), (1.0, 1.0)]

    def skin(l, w, z): s = sheer(l); return -1 + (z + 1) / 2 * (s + 1) + (.9 * np.maximum(0, np.abs(l) / 14 - .82) / .18 if w < .5 else 0)
    for s in (-1, 1):
        for j in range(6):                            # outer planking, strake by strake
            k = 10 + j * 2 + (s > 0); l = span(k); b = np.maximum(half_beam(l), .10); n = len(l); (w0, z0), (w1, z1) = prof[j], prof[j + 1]; V = np.concatenate([np.stack([s * w0 * b, l, skin(l, w0, z0)], 1), np.stack([s * w1 * b, l, skin(l, w1, z1)], 1)])
            F = [(i, i + n, i + n + 1, i + 1) for i in range(n - 1)]; g = 1 - (.039 + (r.integers(0, 13) + np.repeat([.1, .9], n)) / 13); m.add(V, F if s < 0 else [q[::-1] for q in F], HULL, None, np.stack([np.tile(l, 2) / TIMBER + r.random(), g], 1))
        for j, (z0, z1) in enumerate(((.36, .72), (.72, 1.08), (1.08, 9))):      # inner planking
            k = 30 + j * 2 + (s > 0); l = span(k); n = len(l); q = lambda z, d: np.stack([s * np.maximum(half_beam(l) - d, .02), l, np.minimum(z, sheer(l))], 1); F = [(i, i + 1, i + 1 + n, i + n) for i in range(n - 1)]
            m.add(np.concatenate([q(z1, .14 + .05 * (2 - j)), q(z0, .19 + .05 * (2 - j))]), F if s > 0 else [q_[::-1] for q_ in F], HULL, .9 - .2 * j)
        l = span(50 + s); x = s * (half_beam(l) - .02); m.plank(np.stack([x, l, sheer(l) + .10], 1), .115, .10, TRIM)                          # gunwale cap and wale
        m.tube(np.stack([x + s * .10, l, sheer(l) - .03], 1), .065, 6, TRIM); m.tube(np.stack([x + s * .05, l, sheer(l) - .42], 1), .05, 5, HULL)
        for l in np.arange(-11.6, 11.7, .93):         # frames
            if has(l, 60 + s): b = half_beam(l); m.plank([(s * (b - .27), l, .40), (s * (b - .20), l, .9), (s * (b - .15), l, sheer(l) - .02)], np.array([[0, .06, 0]] * 3), .07 * s, HULL, .8)
        for l in BENCH:                               # thole pin and leather loop
            if has(l, 62 + s) and not awning: x = s * (half_beam(l) - .02); m.tube([(x, l - .13, sheer(l) + .05), (x, l - .13, sheer(l) + .33)], .028, 5, SPAR); m.tube([(x + .07 * math.sin(a), l - .13, sheer(l) + .18 + .07 * math.cos(a)) for a in np.linspace(0, 6.28, 7)], .014, 4, HULL)
    _boards(m, r, lambda l: .42 + 0 * l, -1.85, 1.85, lambda l: half_beam(l) - .20, lambda i: lo(70 + i), lambda i: hi(70 + i))              # floor
    l = span(69); m.add(np.concatenate([np.stack([q * np.maximum(half_beam(l) - .2, .02), l, 0 * l + .355], 1) for q in (-1, 1)]), [(i, i + len(l), i + len(l) + 1, i + 1) for i in range(len(l) - 1)], HULL, .1)      # dark hold under the gaps
    on = lambda l: platform and platform[0] - .3 < l < platform[1] + .3
    for i, l in enumerate(np.arange(-10, 11.2, .93)):
        if has(l, 90 + i) and not on(l): w = half_beam(l) - .22; q = r.uniform(-.02, .02, 2); m.plank([(-w, l + q[0], 1.02), (0, l, 1.02), (w, l + q[1], 1.02)], np.array([[0, -.15, 0]] * 3), .07)      # benches
    for i, x in enumerate((-.25, 0, .25)):            # gangway
        a, b = max(-10.3, lo(130 + i)), min(10.3, hi(130 + i)); c = [a, *[q for q in (-6.1 + i * 1.3, -.4 + i, 4.9 - i * 1.1) if a + .5 < q < b - .5], b]
        for p, q in zip(c, c[1:]):
            if not (platform and p > platform[0] and q < platform[1]): m.plank([(x, p + .012, 1.09), (x + .005, (p + q) / 2, 1.075), (x, q - .012, 1.09)], .117, .06)
    if platform: _boards(m, r, lambda l: 1.10 + 0 * l, -1.95, 1.95, lambda l: half_beam(l) - .06, lambda i: platform[0], lambda i: platform[1], .30, .07, 4.0)
    for a, b, z in ((8.8, 13.3, .02), (-13.4, -9.2, .1)):      # fore and stern deck on their beams
        if has((a + b) / 2):
            _boards(m, r, lambda l: sheer(l) - .10 + z, -1.7, 1.7, lambda l: half_beam(l) - .06, lambda i: a, lambda i: b, .24, .05, 6)
            q = a if a > 0 else b; w = half_beam(q) - .08; m.plank([(-w, q, sheer(q) - .07 + z), (w, q, sheer(q) - .07 + z)], np.array([[0, -.09, 0]] * 2), .16, HULL)
    t = np.linspace(0, 1, 14)
    if part != 1:                                     # stern: post with its fan, steering oars, basket
        m.tube(np.stack([0 * t, -13.6 - 2.3 * np.sin(t * 2.1) + 2.6 * t ** 3, 1.9 + 4.9 * t], 1), .34 - .2 * t, 9, HULL)
        for a in (-.35, 0, .35): m.tube(np.stack([a * t, -13.6 - 2.3 * np.sin(2.1) + 2.6 + 1.6 * t, 6.8 + .7 * np.sin(t * 2.4)], 1), .10 - .05 * t, 6, TRIM)
        m.tube([(0, -12.4, 2.2), (0, -12.4, 4.1)], .05, 6, SPAR)
        for a in np.arange(8) * math.pi / 4: c, n = math.cos(a), math.sin(a); m.tube([(.05 * c, -12.4 + .05 * n, 4.05), (.24 * c, -12.4 + .24 * n, 4.15), (.30 * c, -12.4 + .30 * n, 4.48)], .022, 4, HULL)
        m.tube([(.31 * math.cos(a), -12.4 + .31 * math.sin(a), 4.48) for a in np.linspace(0, 6.283, 13)], .026, 4, HULL)
        for s in (-1, 1): m.tube([(s * .75, -10.6, 3.2), (s * 1.45, -11.3, 2.0), (s * 2.3, -12.7, .2), (s * 2.5, -13.0, -.6)], [.045, .055, .07, .07], 6, SPAR); m.plank([(s * 2.15, -12.4, .45), (s * 2.6, -13.2, -.9)], np.array([[0, .2, .1]] * 2), .04, SPAR)
    if part != -1:                                    # bow: stem, ram, eyes, anchor stone
        m.tube(np.stack([0 * t, 13.6 + 1.5 * np.sin(t * 1.9), 1.3 + 2.9 * t], 1), .32 - .16 * t, 9, HULL); m.tube([(0, 13.2, -.2), (0, 15.6, 0), (0, 16.3, .1)], [.4, .25, .08], 9, HULL)
        for s in (-1, 1): x = half_beam(11.2) * .96; m.tube([(s * (x - .1), 11.2, 1.25), (s * (x + .1), 11.35, 1.27)], .42, 16, EYE); m.tube([(s * (x + .1), 11.35, 1.27), (s * (x + .16), 11.4, 1.28)], .2, 12, HULL)
        z = sheer(10.2) - .05; m.ball((.45, 10.9, z + .16), (.26, .34, .18), HULL, tone=.9); m.tube([(.30 * math.cos(a) * (1 - a / 70) - .35, 9.75 + .30 * math.sin(a) * (1 - a / 70), z + .05 + a * .006) for a in np.linspace(0, 34, 80)], .035, 5, ROPE)
    for i, l in enumerate(np.arange(-8.7, 8.9, 1.86)):
        for s in (-1, 1):
            tn = r.random()
            if has(l, 140 + i): x = half_beam(l) + .12; q = .5 * np.array([.96, 1.0, .985, .90, .72, .46, .22, .21, .13, .02]); d = np.array([.02, .045, .075, .09, .125, .155, .165, .20, .235, .24]); m.tube(np.stack([s * (x + d * .55), l + 0 * d, 1.40 + d * .75], 1), q, 26, SHIELD); m.at[-1][:, 0] = tn; m.at[-1][:, 1] = np.repeat(q, 26)
    if cargo:                                         # jars, bales, coils and spears between the benches
        for i in range(11):
            x, l = r.uniform(.45, 1.1) * r.choice([-1, 1]), r.uniform(-8, 8.2); q = geo.Mesh(); geo.jar(q, 0, 0, 0, .8); q.m = [CLAY] * len(q.f); e = geo.rotm(r.uniform(-.1, .1), r.choice([0, 1.35]), r.uniform(0, 6))
            if has(l, 160) and not on(l): m.merge(q, e, (x, l, .47)); m.at[-1][:, 0] = r.random()
        for i in range(7):
            l = BENCH[r.integers(1, 21)] + .46; x = r.uniform(.5, .95) * r.choice([-1, 1]); q = r.uniform(.20, .34, 3)
            if has(l, 161) and not on(l): m.ball((x, l, .55), q * (1, .8, .7), TUNIC)
            if has(l, 162) and not on(l + 1) and i % 2: m.tube([(.24 * math.cos(a) * (1 - a / 60) - x, l + .24 * math.sin(a) * (1 - a / 60), .48 + a * .006) for a in np.linspace(0, 26, 60)], .028, 5, ROPE)
        for q in (-1, 1):
            if part is None: m.tube([(q * .52, -3.4, 1.12), (q * .56, .2, 1.13), (q * .5, 3.6, 1.12)], .02, 4, SPAR)
    if part is None and not awning and not on(-7.6): m.box((.75, -7.4, .80), (.62, 1.0, .72), DECK); m.box((.75, -7.4, 1.18), (.68, 1.06, .06), HULL)
    # cloth on the hull: extra attributes for these vertices only
    n0 = m.n; X = np.zeros((n0, 4))
    if awning: X = np.concatenate([X, _awning(m)])
    if canopy: X = np.concatenate([X, _canopy(m)])
    m.cloth = np.concatenate([X, np.zeros((m.n - len(X), 4))]); return m


def _sheet(m, V, st, bd, eu, ev):
    """Cloth surface (ny, nx, 3) with its pattern coordinates; returns the attribute rows."""
    ny, nx = V.shape[:2]; m.add(V.reshape(-1, 3), [(j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i) for j in range(ny - 1) for i in range(nx - 1)], CLOTH)
    return np.stack([np.broadcast_to(q, (ny, nx)).ravel() for q in (st, bd, eu, ev)], 1)


def _pad(m, X): return np.concatenate([X, np.zeros((m.n - m.n0 - len(X), 4))])


def _awning(m):
    """The sail spread flat as a sun roof: 11.2 m along the ship, 6.6 m across, over the lowered mast; edges scalloped between the ties."""
    m.n0 = m.n; r = m.r; a, b = np.meshgrid(np.linspace(-1, 1, 41), np.linspace(-1, 1, 65)); ties = np.linspace(-1, 1, 6); q = np.abs(np.cos((b + 1) / 2 * 5 * math.pi)); e = np.abs(np.cos((a + 1) / 2 * 3 * math.pi))
    x = a * (3.35 - .30 * (1 - q) - .25 * (1 - b ** 2)) + .05 * np.sin(b * 9 + m.r.uniform(0, 6)); y = -2.0 + b * (5.6 - .28 * (1 - e)) + .06 * np.sin(a * 7)
    z = 3.30 - .30 * np.abs(a) ** 1.4 - .42 * (1 - q ** 1.5) * np.abs(a) ** 2.2 * .6 - .26 * (4 * np.abs(a) * (1 - np.abs(a))) * (1 - .6 * b ** 6) + .035 * np.sin(b * 23 + a * 5) * np.abs(a) + .05 * land.noise(x, y, 1.6, int(r.integers(1e6)), 3)
    X = _sheet(m, np.stack([x, y, z], -1), x + 1.67, np.maximum(np.abs(a) * 3.3 - 2.55, np.abs(b) * 5.6 - 4.85), x / 4.7 + .5, (y + 2.0) / 4.7 + .5)
    ys = -2.0 + 5.6 * ties
    for l in ys:                                      # ties, and cross spars on props
        for s in (-1, 1): m.rope((s * 3.33, l, 2.87), (s * (half_beam(l) + .02), l + .25, sheer(l) + .1), .022, .02, 3)
    m.tube([(0, 4.6, 2.86), (0, -11.2, 2.96)], [.19, .11], 10, SPAR); m.tube([(.32, 3.4, 2.82), (.26, -8.4, 2.86)], [.075, .06], 7, SPAR)
    for l in (4.1, -10.4): m.tube([(-.55, l, 1.2), (0, l, 2.88)], .05, 5, SPAR); m.tube([(.55, l, 1.2), (0, l, 2.88)], .05, 5, SPAR)
    return _pad(m, X)


def _canopy(m, l0=-10.1, w=1.7):
    """The flagship's mark when her sail is furled: 3.4 x 3.4 m, 2.6 m above the stern deck, red border of .5 m, dolphin."""
    m.n0 = m.n; a, b = np.meshgrid(np.linspace(-1, 1, 25), np.linspace(-1, 1, 25)); h = sheer(l0) + 2.6; k = lambda q: 1 - .05 * (1 - q ** 2)
    x, y = a * w * k(b), l0 + b * w * k(a); z = h - .16 * (1 - a ** 2) * (1 - b ** 2) + .02 * np.sin(a * 8 + b * 3) - .05 * np.maximum(np.abs(a), np.abs(b)) ** 8
    X = _sheet(m, np.stack([x, y, z], -1), x, np.maximum(np.abs(a), np.abs(b)) * w - 1.2, a * w / 2.35 + .5, b * w / 2.35 + .5)
    for s in (-1, 1):
        for q in (-1, 1): m.tube([(s * min(w - .05, half_beam(l0 + q * w) - .05), l0 + q * (w - .08), 1.5), (s * (w - .05), l0 + q * (w - .08), h + .06)], .035, 5, SPAR)
        m.tube([(s * (w - .04), l0 - w, h - .02), (s * (w - .04), l0 + w, h - .02)], .03, 5, SPAR)
    return _pad(m, X)


def rig(seed, stays=True, furled=False, pivot=(0, 0, 0), fallen=False, brace=0.0, hoist=YARD):
    """Mast, yard and standing ropes; with the sail rolled on the yard if furled. brace: degrees the yard is swung round, 90 = along the ship;
    hoist: its height. fallen: broken off at the pivot, without the ropes to the hull."""
    r = np.random.default_rng(seed * 11 + 1); m = Build(r); ml, ys = MAST, hoist; c, n = math.cos(math.radians(brace)), math.sin(math.radians(brace))
    Y = lambda q: (lambda q: q @ np.array([[c, n, 0], [-n, c, 0], [0, 0, 1]]) + (0, ml, ys))(np.asarray(q, float))                    # yard coordinates: along, in front of the mast, up
    m.tube([(0, ml, 1.9 if fallen else .3), (0, ml, 4), (0, ml, 11.4)], [.20, .19, .10], 10, SPAR); m.ball((0, ml, 11.45), (.13, .13, .12), SPAR); m.tube(Y([(-5.9, .25, -.25), (-2, .3, .06), (0, .3, .12), (2, .3, .06), (5.9, .25, -.25)]), [.065, .11, .14, .11, .065], 8, SPAR)
    for z in (-.05, .15): m.tube(Y([(.26 * math.cos(a), .14 + .30 * math.sin(a), z) for a in np.linspace(0, 6.28, 9)]), .035, 4, ROPE)
    if stays: m.rope((0, ml, 11.2), (0, 13.2, 2.6)); m.rope((0, ml, 11.2), (0, -12.8, 3.4))
    for s in (-1, 1):
        m.rope((0, ml, 11.2), Y((s * 5.4, .28, -.2)), .030, .05)
        if not fallen and abs(brace) < 45: m.rope(Y((s * 5.8, .25, -.25)), (s * 1.3, -11, 2.4), .035)
        for l in () if fallen else (-2.5, -.6, 3.2): m.rope((0, ml, 10.6), (s * half_beam(l), l, 1.5), .035, .03)
    X = np.zeros((m.n, 4))
    if furled:                                        # rolled sail: a lumpy sausage under the yard with lashings and a few hanging folds
        n_, k = 111, 12; u = np.linspace(-1, 1, n_); a = np.linspace(0, 2 * math.pi, k); lash = np.abs(((u * 6.5 + .5) % 1) - .5) * 2; f = .5 * land.noise(u * 9, 0 * u, 1.3, seed + 5, 4) + .5
        R = (.17 + .15 * (1 - np.exp(-(lash / .35) ** 2)) * (.7 + .5 * f)) * (1 - .45 * np.abs(u) ** 6); C = np.stack([u * 5.6, .42 + .05 * np.sin(u * 14), -.30 - .22 * u ** 2 - .10 * f], 1)
        V = C[:, None] + np.stack([0 * a + 0 * R[:, None], R[:, None] * np.cos(a) * (1 + .13 * np.sin(3 * a + u[:, None] * 21)), R[:, None] * np.sin(a) * (1.15 + .13 * np.cos(4 * a + u[:, None] * 17))], -1)
        X = np.concatenate([X, _sheet(m, Y(V), C[:, :1], np.abs(u)[:, None] * 5.6 - 4.6, 2, 2)])
        for q in (np.arange(-6, 7) - .5) / 6.5:
            if abs(q) < .97: m.tube(Y([(q * 5.6, .42 + .20 * math.cos(b), -.33 - .22 * q * q + .23 * math.sin(b)) for b in np.linspace(0, 6.28, 9)]), .028, 4, ROPE)
        X = np.concatenate([X, np.zeros((m.n - len(X), 4))])
    m.v = [v - np.array(pivot) for v in m.v]; m.cloth = X; return m


def sail(slack=0.0, seed=1):
    """The set sail around its yard at the origin (turn the object about x to tilt it). slack 0..1: hanging, folded, torn from below."""
    r = np.random.default_rng(seed * 5 + 2); m = Build(r); U, v = np.meshgrid(np.linspace(-1, 1, 57), np.linspace(0, 1, 41)); wid = 5.6 - .5 * v ** 2
    bel = np.sin(np.pi * np.clip(v * .93 + .05, 0, 1)) ** .8 * (1 - np.abs(U) ** 2.4); X = U * wid * (1 - .05 * bel) * (1 - .10 * slack * v)
    Y = .10 + (2.9 - 2.2 * slack) * bel + (.10 + .16 * slack) * np.sin(U * (17 + 9 * slack) + v * 2) * (1 - v * .5 * (1 - slack)) + .5 * v * (1 - slack) + (.05 + .4 * slack) * land.noise(U * 5.6, v * 7, 2.2, seed + 9, 4) * v
    Z = -.1 - .25 * np.abs(U) ** 2 - v * 7.3 + .9 * (1 - np.abs(U) ** 2) * v ** 3; V = np.stack([X, Y, Z], -1); a = _sheet(m, V, X, np.abs(X) - 4.575, X / 7.6 + .5, (Z + 3.4) / 6.6 + .5); m.cloth = a
    if slack:                                         # torn: drop quads along the foot
        n = land.noise(U * 5.6, v * 7, 3.0, seed + 21, 4)[:-1, :-1].ravel(); lim = (v[:-1, :-1].ravel() * 1.5 - .85) * slack; keep = np.where(n > lim)[0]; m.f = [m.f[i] for i in keep]; m.m = [m.m[i] for i in keep]
    return m


def _oar_state(o, t):
    o = o(t) if callable(o) else o
    return {'row': (1, 0, 0, 0), 'rest': (0, 0, 0, 0), 'shipped': (0, 1, 0, 0), 'moored': (0, 0, 1, 1)}[o] if isinstance(o, str) else (*o, 0, 0, 0, 0)[:4]


def oar_verts(phase, amp=1.0, stow=0.0, trail=0.0, half=0, gone=None):
    """44 oars, (44 * 16, 3): amp stroke width (1 = geo.oars), stow 1 = laid along the gunwales, trail 1 = swept aft and pulled in,
    half: every second one stowed. Blendable, all with the same faces."""
    a = 2 * math.pi * phase; sweep, lift = .52 * math.cos(a) * amp, (max(0.0, -math.sin(a)) * amp + 1.0 * (1 - amp)) * .24
    s = np.repeat([-1.0, 1.0], 22); l = np.tile(BENCH, 2); i = np.tile(np.arange(22), 2); st = np.maximum(stow, (i % 2) * half); hb = half_beam(l); O, I = np.ones(44), np.zeros(44)
    jit = np.sin(i * 12.9 + s * 3.1); piv = np.stack([s * (hb + .05), l, 1.62 * O], 1); d = np.stack([s * math.cos(sweep), math.sin(sweep) * O, (-.41 + lift * 1.6) * O], 1)
    b = np.radians(52 + 8 * jit); dt = np.stack([s * np.cos(b), -np.sin(b), -.40 * O], 1); d = d * (1 - trail) + dt * trail; slide = 1.1 * trail
    c = np.clip(l + 1.0, -6.6, 5.4); x = lambda q: half_beam(q) - .36 - .055 * (i % 4); p0, p1 = np.stack([s * x(c + 2.6), c + 2.6, 1.14 + .06 * (i % 3)], 1), np.stack([s * x(c - 3.0), c - 3.0, 1.16 + .06 * ((i + 1) % 3)], 1); ds = p1 - p0; ds /= np.linalg.norm(ds, axis=1)[:, None]
    k = st[:, None]; d /= np.linalg.norm(d, axis=1)[:, None]; piv = (piv - d * slide) * (1 - k) + (p0 + ds * 1.5) * k; d = d * (1 - k) + ds * k; d /= np.linalg.norm(d, axis=1)[:, None]
    e = np.cross(d, (0, 0, 1.0)); e /= np.linalg.norm(e, axis=1)[:, None]; f = np.cross(e, d); V = []
    for t, w, h in ((-1.5, .038, .038), (2.7, .042, .042), (2.85, .135, .025), (4.1, .115, .015)):
        p = piv + d * t; V += [p + e * w + f * h, p - e * w + f * h, p - e * w - f * h, p + e * w - f * h]
    V = np.stack(V, 1)
    if gone is not None: V[gone] = (0, 0, -.6)
    return V.reshape(-1, 3)


OAR_FACES = [(16 * n + k * 4 + q, 16 * n + k * 4 + (q + 1) % 4, 16 * n + k * 4 + 4 + (q + 1) % 4, 16 * n + k * 4 + 4 + q) for n in range(44) for k in range(3) for q in range(4)] + [(16 * n + 15, 16 * n + 14, 16 * n + 13, 16 * n + 12) for n in range(44)]


def rowers(seed, others=True):
    """44 men at the benches (4 x 11 oars, order as in oar_verts), then helmsman, lookouts and two on the gangway. .who = first vertex of each."""
    r = np.random.default_rng(seed * 7 + 4); m = Build(r); who = []
    for s in (-1, 1):
        for l in BENCH:
            who.append(m.n); x, y, z = s * (half_beam(l) - .80), l + .52, .42; j = r.uniform(-.05, .05, 4); h = r.uniform(-.04, .04); q = -s * .10
            man(m, (x, y, z + .68), (x + j[0], y - .02 + j[1], z + 1.10 + h), (x + j[2], y - .07 + j[3], z + 1.44 + h), ((x + .16 + q, y - .55, z + .98), (x - .16 + q, y - .55, z + .98)), ((x + .12, y - .42, z + .66), (x - .12, y - .42, z + .66)), ((x + .12, y - .66, z + .10), (x - .12, y - .66, z + .10)), bare=r.random() < .45)
    for x, l, a in ((0, -11.75, 0), (.62, -8.4, .5), (0, 10.6, 0), (-.5, 9.6, .3), (.1, -4, 1.0), (.05, 5.5, 2.0)) if others else (): who.append(m.n); _stand(m, x, l, sheer(l) + .02 if abs(l) > 9.2 else 1.10, a)
    m.who = np.array([*who, m.n]); return m


class ship:
    """A ship of the film on a cam.Track and a water.Sea.

    kind    'sail'    set sail; tilt = degrees its foot is blown forward and up (number or f(t)); 'nostay' = the same without fore- and backstay
            'awning'  mast lowered, the sail spread as a flat roof;   'furled'  mast, yard, rolled sail; flagship with her stern canopy;   'bare' no rig
            'ribs'    old wreck: keel, rib pairs, posts, weed (no rig, men, oars)
    flag    Odysseus: red side borders and dolphin;  stripes True/False (default: by track.seed)
    oars    'row', 'rest', 'shipped', 'moored', or f(t) -> one of these or (stroke 0..1, stowed 0..1, trailing 0..1), which may be blended
    crew    True, 'row' (oarsmen only) or False;   absent(l, side, t) -> 0 there, 1 man gone, 2 man and oar gone (side -1 left, +1 right)
    lamp    watts of the stern fire: None, number or f(t); 0 puts the flame out
    brace, hoist: yard of a 'furled' ship swung round by so many degrees and at this height; brace=90, hoist=3.4 for ships lying side by side
    platform (l0, l1): flush planking without benches;   bound: f(t) = lean in degrees of the man tied to the mast, or True
    breaks  time at which she is torn in two at l = 1: two halves roll and settle, the mast falls aft. Afterwards crew and oars are gone.
    To steer from outside, numbers or functions of t: heel, trim (radians), sink (metres); after the break: spread (metres apart), roll (degrees),
    settle (metres; default 1.5 within 45 frames), all functions of u = seconds since the break."""

    def __init__(s, K, c, track, sea, kind='sail', flag=False, stripes=None, tilt=0.0, oars='row', crew=True, absent=None, lamp=None, platform=None, bound=None, breaks=None, seed=None, heel=0.0, trim=0.0, sink=0.0, brace=0.0, hoist=YARD):
        s.K, s.c, s.t, s.sea, s.kind, s.tilt, s.oars, s.absent, s.lampf, s.bound, s.breaks, s.heel, s.trim, s.sink = K, c, track, sea, kind, tilt, oars, absent, lamp, bound, breaks, heel, trim, sink
        sd = s.seed = track.seed if seed is None else seed; stripes = np.random.default_rng(sd + 77).random() > .38 if stripes is None else stripes; tint = ((sd * .6180339) % 1, 0, 0, 1)
        track.hollow = lambda t: kind != 'ribs' and (breaks is None or t < breaks)      # Sea.frame keeps the waves out of the open hull
        s.spread, s.roll, s.settle = (lambda u: 3.2 * (1 - math.exp(-1.3 * u))), (lambda u: 46 * float(smooth(0, 1.9, u))), (lambda u: 1.5 * float(smooth(0, 45 / 24, u))); s.turn = 9 + 5 * math.sin(s.seed)          # apart (m), over, down (m), swing
        _materials(K); S = [*SLOTS]; S[CLOTH] = 'ps flag' if flag else 'ps cloth' if stripes else 'ps plain'; rigged = kind in ('sail', 'nostay', 'furled'); s.all = []

        def put(name, m, parent=None, loc=(0, 0, 0), group=None):
            q = m.cloth if hasattr(m, 'cloth') else np.zeros((m.n, 4)); o = K.obj(name, _mesh(K, name, m, dict(st=q[:, 0], bd=q[:, 1], eu=q[:, 2], ev=q[:, 3]), S), c, loc, parent=parent); o.color = tint; s.all.append(o); (group if group is not None else s.whole).append(o); return o
        s.whole, s.halves, s.wreck = [], [], []; s.o = K.obj('ship', None, c); s.o.scale = (track.s,) * 3
        if kind == 'ribs': put('ribs', ribs(sd), s.o); K.UPDATE.append(s); s.om = s.cm = s.lamp = None; s.men = s.flame = s.sheets = None; return
        put('hull', hull(sd, None, platform, kind == 'awning', kind == 'furled' and flag), s.o)
        if rigged: put('rig', rig(sd, kind != 'nostay', kind == 'furled', brace=brace, hoist=hoist), s.o)
        if kind in ('sail', 'nostay'):
            s.sail = put('sail', sail(0, sd), s.o, (0, MAST + .25, YARD)); s.sail.rotation_euler = (math.radians(s._v(tilt, 0)), 0, 0); s.sheets = K.mesh('sheets', s._sheet_ropes(s._v(tilt, 0)), ['ps rope']); s.whole.append(K.obj('sheets', s.sheets, c, parent=s.o)); s.all.append(s.whole[-1])
        else: s.sail = s.sheets = None
        q = Build(np.random.default_rng(sd + 31)); q.add(s._oars(0), OAR_FACES, SPAR); s.om = _mesh(K, 'oars', q); K.attr(s.om, tone=np.repeat(np.random.default_rng(sd + 32).random(44), 16)); s.whole.append(K.obj('oars', s.om, c, parent=s.o)); s.all.append(s.whole[-1])
        s.men = rowers(sd, crew is True) if crew else None; s.cm = None
        if crew: s.cv = s.men.verts(); s.cm = _mesh(K, 'crew', s.men); s.whole.append(K.obj('crew', s.cm, c, parent=s.o)); s.all.append(s.whole[-1])
        s.tied = None
        if bound: q = Build(np.random.default_rng(3)); man(q, (0, .02, .95), (0, .06, 1.37), (0, .16, 1.70), ((-.16, -.22, 1.0), (.16, -.22, 1.0)), ((-.11, .08, .48), (.11, .08, .48)), ((-.10, .02, .05), (.10, .02, .05)), tone=.7, s=1.25); [q.tube([(.33 * math.cos(a), -.05 + .30 * math.sin(a), z) for a in np.linspace(0, 6.28, 10)], .03, 4, ROPE) for z in (1.0, 1.25, 1.45, 1.6)]; s.tied = put('bound man', q, s.o, (0, MAST + .30, 1.09))
        fl = Build(np.random.default_rng(1)); [fl.tube([(x, y, 4.2), (x * 1.3, y * 1.3, 4.5), (x * .6 + .05, y * .6, h)], [.10, .15, .015], 7, 0) for x, y, h in ((0, 0, 5.05), (.12, .05, 4.85), (-.11, .07, 4.8), (.02, -.13, 4.75))]
        coal = Build(np.random.default_rng(2)); [coal.ball((.15 * math.cos(a), -12.4 + .15 * math.sin(a), 4.36), (.10, .10, .08), HULL, tone=0) for a in np.arange(6)]; put('coals', coal, s.o)
        s.flame = K.obj('flame', K.mesh('flame', fl, ['flame']), c, (0, -12.4, 0), parent=s.o) if lamp else None; s.lamp = K.point(c, (0, -12.2, 5.1), 1, size=.35, parent=s.o) if lamp else None
        if breaks is not None:                        # both halves, hinge at the tear; the rig falls about the mast's stump
            for part in (-1, 1):
                e = K.obj('half', None, c, parent=s.o); s.halves.append(e); put('half', hull(sd, part, platform, False, kind == 'furled' and flag and part < 0), e, group=s.wreck)
            stump = Build(np.random.default_rng(4)); stump.tube([(0, MAST - .1, .3), (0, MAST - .1, 1.7), (.05, MAST - .05, 2.1)], [.20, .20, .06], 9, SPAR); put('stump', stump, s.halves[0], group=s.wreck)
            if rigged:
                s.fall = K.obj('fall', None, c, (0, MAST - .1, 1.9), parent=s.halves[0]); put('fallen rig', rig(sd, False, kind == 'furled', (0, MAST - .1, 1.9), True, brace, hoist), s.fall, group=s.wreck)
                if kind != 'furled': put('torn sail', sail(.8, sd), s.fall, (0, .35, YARD - 1.9), group=s.wreck)
            else: s.fall = None
        K.UPDATE.append(s)

    @staticmethod
    def _v(q, t): return q(t) if callable(q) else q

    def _oars(s, t, gone=None):
        amp, stow, trail, half = _oar_state(s.oars, t); return oar_verts((t / s.t.stroke + s.t.phase) % 1, amp, stow, trail, half, gone)

    def _sheet_ropes(s, tilt):
        a = math.radians(tilt); m = geo.Mesh(); y, z = .85, -7.3
        for q in (-1, 1): p = np.array([q * 5.0, MAST + .25 + y * math.cos(a) - z * math.sin(a), YARD + y * math.sin(a) + z * math.cos(a)]); e = np.array([q * 1.6, -8.5, 1.5]); m.tube([p, (p + e) / 2 - (0, 0, .2), e], .035, 5, 0)
        return m

    def update(s, t, view):
        k, K = s.t, s.K; on = t <= k.gone; torn = s.breaks is not None and t >= s.breaks
        for o in s.whole: o.hide_render = not on or torn
        for o in s.wreck: o.hide_render = not on or not torn
        W = float(s._v(s.lampf, t) or 0) if s.lampf and on and not torn else 0
        if s.lamp: s.lamp.data.energy = W; s.lamp.hide_render = s.flame.hide_render = W <= 0
        if s.kind != 'ribs' and s.flame: s.flame.scale = (1, 1, 1)
        if not on: return
        tt = min(t, s.breaks) if torn else t; x, y, a, _ = k.state(tt); c, n = math.cos(a), math.sin(a)                                    # the float as in kit.ship
        l, w = np.array([9, -9, 0, 0, 0, 0]) * k.s, np.array([0, 0, 0, 0, -3.5, 3.5]) * k.s; h = s.sea.height(x - l * n + w * c, y + l * c + w * n, t) if s.sea else np.zeros(6)
        s.o.location = (x, y, float(h.mean()) * .85 - .05 - s._v(s.sink, t)); s.o.rotation_euler = (math.atan2(h[0] - h[1], 18 * k.s) * .8 + s._v(s.trim, t), math.atan2(h[4] - h[5], 7 * k.s) * .55 + s._v(s.heel, t), a)
        if torn:
            u = t - s.breaks; d, r, z = s.spread(u), math.radians(s.roll(u)), s.settle(u); q = float(smooth(0, 1.4, u)); b = .03 * math.sin(1.3 * u + s.seed)
            for e, g in zip(s.halves, (-1, 1)): e.location = (g * .5 * q + (.4 * math.sin(s.seed * 2.1 + g)) * q, g * d * .5, -z); e.rotation_euler = (math.radians(11) * q * g + b, r * (1 if g < 0 else -.8), math.radians(s.turn) * q * -g)
            if s.fall: s.fall.rotation_euler = (math.radians(84) * float(smooth(0, .8, u)) ** 1.6, 0, math.radians(14 * math.sin(s.seed * 1.7 + 1)) * q)
            return
        if s.kind == 'ribs': return
        if s.sail and callable(s.tilt): q = s.tilt(t); s.sail.rotation_euler = (math.radians(q), 0, 0); K.move(s.sheets, s._sheet_ropes(q).verts())
        G = np.array([s.absent(q, e, t) for e in (-1, 1) for q in BENCH]) if s.absent else np.zeros(44, int); amp = _oar_state(s.oars, t)[0]
        K.move(s.om, s._oars(t, G > 1))
        if s.cm:
            ph = (t / k.stroke + k.phase) % 1; q = s.cv.copy(); w = s.men.who[44]; b = q[:w]; lean = np.clip(b[:, 2] - .95, 0, 1.1); b[:, 1] -= amp * lean * .42 * math.cos(2 * math.pi * ph) + lean * .05
            for i in np.where(G)[0]: q[s.men.who[i]:s.men.who[i + 1]] = (0, 0, -.6)
            if getattr(s.absent, 'all', False):                       # the men who do not row, too: helmsman, look-out, watch
                for i in range(44, len(s.men.who) - 1):
                    j = slice(s.men.who[i], s.men.who[i + 1])
                    if s.absent(float(s.cv[j, 1].mean()), 0, t): q[j] = (0, 0, -.6)
            K.move(s.cm, q)
        if s.tied and callable(s.bound): s.tied.rotation_euler = (math.radians(s.bound(t)), math.radians(.6 * s.bound(t)), 0)


def ribs(seed):
    """Old wreck on the sea bed: keel, 14 pairs of ribs broken at different heights, posts, a few bottom planks, the mast beside her."""
    r = np.random.default_rng(seed * 17 + 6); m = Build(r); l = np.linspace(-13.2, 13.2, 40); m.tube(np.stack([0 * l, l, -.80 + .5 * np.abs(l / 14) ** 6], 1), .27, 8, 0); th = np.linspace(0, 1, 11)
    m.tube([(0, -13.0, -.5), (.1, -14.6, .8), (.1, -15.2, 2.2), (.2, -14.9, 3.1)], [.36, .32, .24, .12], 8, 0); m.tube([(0, 13.0, -.5), (0, 14.4, .5), (-.1, 15.0, 1.7)], [.36, .30, .16], 8, 0)
    rib = lambda s, q, u: np.stack(np.broadcast_arrays(s * half_beam(q) * 1.06 * np.sin(np.minimum(u, 1.02) * 1.5) ** .85, q, -.78 + .42 * u + 1.75 * u ** 3), -1)      # u 0 keel .. 1 gunwale
    top = {s: .62 + .42 * np.abs(land.noise(np.linspace(0, 27, 28), 0 * np.arange(28), 9, seed * 5 + s, 3)) for s in (-1, 1)}                                      # whole stretches of her side still stand
    for i, q in enumerate(np.linspace(-12.2, 12.2, 28)):                                                                                                             # 14 pairs of heavy ribs with lighter futtocks between
        for s in (-1, 1):
            e = float(np.clip(top[s][i] + r.normal(0, .10), .35, 1.12)); big = i % 2 == 0
            if big or r.random() < .7: v = rib(s, q, th * e); v[:, 1] += r.normal(0, .10) * th * 2; m.tube(v, np.linspace(.17, .10, 11) * (1 if big else .65), 6, 0)
    for s in (-1, 1):
        for j, u in enumerate(np.linspace(.16, .98, 9)):                                                                                                             # strakes: dense at the bilge, only pieces further up
            for a in np.arange(-12, 11, 4.6):
                b = min(a + r.uniform(3.2, 6.2), 12); q = np.linspace(a, b, 9); k = int((a + b) / 2 + 13.5)
                if land.noise(np.array([(a + b) / 2]), np.array([s * u * 4.0]), 5, seed * 5 + 9, 2)[0] > 1.15 * u - .55 and u < top[s][min(k, 27)] + .1: m.plank(rib(s, q, u + .015 * r.random()) - (0, 0, .10), rib(s, q, u + .047) - rib(s, q, u - .047), .06, 0)
    a = r.uniform(-.5, .5); m.tube([(2.9 + a, -6.5, -.75), (2.3, 0, .55), (1.5, 6.2, 1.2)], [.21, .19, .11], 8, 0); m.tube([(-3.6, 1, -.7), (2.8, 4.2 + a, .9)], [.08, .13], 7, 0)
    for _ in range(12): x, y = r.uniform(-4.5, 4.5), r.uniform(-12, 12); m.plank([(x, y, -.72), (x + r.uniform(-1.6, 1.6), y + r.uniform(-2.5, 2.5), -.66)], np.array([(.12, .05, 0)] * 2), .06, 0)
    m.m = [HULL] * len(m.f); m.cloth = np.zeros((m.n, 4)); return m


def wreck(K, c, at, yaw=0, seed=1, heel=8, s=1.0):
    """The 'ribs' variant as one still object: at = (x, y, z of the sea bed)."""
    m = ribs(seed); S = ['ps wreck'] * len(SLOTS); o = K.obj('wreck', _mesh(K, 'wreck', m, slots=S), c, (at[0], at[1], at[2] + .72 * s), (0, math.radians(heel), math.radians(yaw)), s); return o


# ------------------------------------------------------------------ P2: what is left of the ship
def adrift(K, c, man_=True, at=(0, 0, 0), bob=None):
    """Keel (13.5 m) and mast (11 m) lashed together with 5 rings of rope, 6 rib stubs, and one man lying on them with his arms round the mast.
    Centre at the origin, long axis from (-.83, -6.7) to (.83, 6.7), the sea at z = 0. The same in segments 5 and 6: do not pass anything that
    differs. bob: f(t) -> (metres, roll in degrees). Returns (timber, man or None)."""
    _materials(K); m = Build(np.random.default_rng(12)); n = 28; l = np.linspace(-6.75, 6.75, n); r = m.r; w = .20 + .02 * np.sin(l * 1.7); yaw = -math.atan2(.83, 6.7)
    q = [m.plank(np.stack([0 * l - .06 + dx, l + (.10 if dx > 0 else -.12), .13 + .10 * np.abs(l / 6.75) ** 3 + dz + .015 * np.sin(l * 2.1 + dx * 9)], 1), w / 2, .36, DECK, .35 + dx) for dx, dz in ((-.10, 0), (.10, .025))]
    m.plank([(-.10, 6.6, .20), (-.02, 7.0, .22), (.05, 7.15, .16)], np.array([(.17, 0, 0), (.09, 0, 0), (.03, 0, 0)]), .22, DECK, .5); m.plank([(.02, -6.6, .18), (-.07, -7.05, .15)], np.array([(.15, 0, 0), (.04, 0, 0)]), .2, DECK, .3)           # torn ends
    y = np.linspace(-5.3, 5.7, 24); mx = lambda y_: .47 + .010 * (y_ + 5); m.tube(np.stack([mx(y), y, .17 + .02 * np.sin(y * .6)], 1), np.linspace(.20, .115, 24), 12, SPAR); m.tube([(mx(5.7), 5.7, .17), (mx(5.7) + .05, 5.98, .20)], [.10, .02], 7, SPAR)
    for i, a in enumerate((-4.5, -2.3, .1, 2.5, 4.6)):                                                                 # rope rings: several turns each
        for k in range(5): t = np.linspace(0, 2 * math.pi, 15); m.tube(np.stack([.19 + .56 * np.cos(t) * (1 + .015 * k), a + .075 * (k - 2) + .035 * np.sin(t + k + i), .10 + .29 * np.sin(t)], 1), .034, 5, ROPE)
        if i % 2: m.rope((.62, a + .1, .30), (1.35 + .3 * i, a - .9, .02), .028, .05, 7)
    for a, s, e in ((-5.6, -1, .75), (-3.4, 1, 1.15), (-1.2, -1, 1.05), (1.4, -1, .55), (3.5, -1, .9), (5.4, 1, 1.0)):
        t = np.linspace(0, 1, 6)[:, None]; b = np.array([-.06, a, .02]); m.plank(b + t * np.array([s * e, r.uniform(-.12, .12), 0]) + (t ** 1.6) * np.array([0, 0, .30 * e]), np.array([[0, .10, 0]] * 5 + [[0, .04, 0]]), .13, DECK, .2)
    S = [*SLOTS]; S[DECK] = 'ps wet'; o = K.obj('timber', _mesh(K, 'timber', m, slots=S, smooth_=(SPAR, ROPE)), c, at, (0, 0, yaw)); h = None
    if man_:
        g = Build(np.random.default_rng(21)); f = 1.25; P = lambda x, y_, z: (.30 + x * f, y_ * f + .2, z)               # prone along the timber, head towards +Y, drawn at x1.25
        man(g, P(-.02, -.42, .52), P(.02, .02, .58), P(-.05, .40, .60), (P(.34, .30, .24), P(-.18, .34, .28)), (P(-.24, -.84, .42), P(.17, -.88, .44)), (P(-.33, -1.26, .22), P(.10, -1.34, .34)), up=(0, 0, 1), elbow=(0, .06, -.02), tone=.70, bare=True, s=f)
        q = np.linspace(0, 2 * math.pi, 13); hp = np.array(P(-.02, -.42, .52)); ny, nx = 9, 17; a, b = np.meshgrid(np.linspace(-.35, math.pi + .35, nx), np.linspace(-1, 1, ny))                      # torn wet cloth round the hips
        V = np.stack([hp[0] + np.cos(a) * (.225 + .05 * (b < -.2)) * f + .02 * np.sin(b * 9 + a * 3), hp[1] + b * .25 * f + .03 * np.sin(a * 6), hp[2] + np.sin(a) * .155 * f + .012 * np.sin(b * 11 + a * 4)], -1)
        g.add(V.reshape(-1, 3), [(j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i) for j in range(ny - 1) for i in range(nx - 1)], TUNIC, .70); h = K.obj('castaway', _mesh(K, 'castaway', g), c, at, (0, 0, yaw))
    if bob:
        class rock_:
            def update(s, t, view):
                z, a = bob(t)
                for q in (o, h):
                    if q: q.location = (at[0], at[1], at[2] + z); q.rotation_euler = (0, math.radians(a), yaw)
        u = rock_(); u.c = c; K.UPDATE.append(u)
    return o, h


# ------------------------------------------------------------------ P4: shadows without a body
class cutout:
    """Card that is seen by nothing but the light: only its shadow is in the picture.

    outline (n, 2) metres, or f(t) -> the same number of points (or a list of such outlines, for several pieces); x to the right as the shadow is
    seen in the picture when it falls upwards, second coordinate up. at: (x, y, z) of its foot, or f(t). az: where the sun stands (as K.sun).
    el given: the outline is the shadow itself, in metres on flat ground, and the card is made as high as this sun needs.
    flat=True: a horizontal card, for things that fly; the shadow is the outline itself (second coordinate towards +Y at turn 0)."""

    def __init__(s, K, c, outline, at, az, el=None, flat=False, turn=0.0):
        s.K, s.c, s.f, s.at, s.flat, s.turn = K, c, outline, at, flat, turn; a = math.radians(az); s.r = np.array([-math.sin(a), math.cos(a), 0]); s.up = np.array([0, 0, math.tan(math.radians(el)) if el else 1.0])
        q = s._get(0); n = np.cumsum([0] + [len(p) for p in q]); s.me = K.mesh('cutout', (s._verts(q), [tuple(range(a, b)) for a, b in zip(n, n[1:])]), [K.plain('cutout', (0, 0, 0), 1) if 'cutout' not in K.bpy.data.materials else K.bpy.data.materials['cutout']])
        s.o = o = K.obj('cutout', s.me, c)
        for k in ('camera', 'glossy', 'diffuse', 'transmission', 'volume_scatter'): setattr(o, f'visible_{k}', False)
        o.visible_shadow = True; K.UPDATE.append(s)

    def _get(s, t): q = s.f(t) if callable(s.f) else s.f; return [np.asarray(p, float) for p in (q if np.ndim(q[0][0]) else [q])]

    def _verts(s, q):
        p = np.concatenate(q)
        if s.flat: return np.column_stack([p, np.zeros(len(p))])
        return p[:, :1] * s.r + p[:, 1:] * s.up

    def update(s, t, view):
        if callable(s.f): s.K.move(s.me, s._verts(s._get(t)))
        s.o.location = s.at(t) if callable(s.at) else s.at
        if s.flat: s.o.rotation_euler = (0, 0, math.radians(s.turn(t) if callable(s.turn) else s.turn))


# ------------------------------------------------------------------ P7: the ring harbour
RING, MOUTH, COAST, LIP = 62.0, 11.0, 84.0, 5.0      # basin radius, half width of the mouth, y of the open coast, how far in the rim lies


@functools.lru_cache(4)
def harbour(cliff=45.0, seed=3, green=False, res=.5, north=None):
    """The bowl of cliffs as a land.Land: basin of radius 62 round (0, 0), mouth of 22 m at +Y, open sea beyond y = 84, rim line at r = 67.
    cliff: 45 for the Laestrygonians, 12-18 with green=True for Ithaca, which adds terraces, a south shore rising to the court (0, -118, 30), Mount
    Neriton (-260, 120, 150 m) and a lower hill (240, 90). north: height of the headlands beside the mouth as a share of cliff (default .4, green 1),
    so that their shadow does not reach the ship moored outside. Build it with rock(). .rim(degrees from due south) -> (x, y, z) on the edge."""
    ex = (-430, -300, 430, 330) if green else (-250, -185, 250, 112); ex = tuple(map(float, ex)); res = max(res, .8) if green else res; north = (1.0 if green else .4) if north is None else north

    def edge(X):                                      # y of the open coast
        y = COAST + 3 * land.noise(X, 0 * X, 20, seed + 6, 4) + (5 * land.noise(X, 0 * X, 70, seed + 7, 3) * smooth(30, 90, np.abs(X)))
        return y + (150 * np.exp(-((X + 265) / 105) ** 2) + 95 * np.exp(-((X - 262) / 90) ** 2) - 24 * np.exp(-((X + 95) / 40) ** 2) if green else 0)
    def ring(X, Y):                                   # radius of the basin in the direction of (X, Y): coves and spurs, except at the mouth
        r = np.maximum(np.hypot(X, Y), 1e-3); u, v = RING * X / r, RING * Y / r; return RING + (0 if green else 1) * (3.0 * land.noise(u, v, 38, seed + 8, 3) + 1.1 * land.noise(u, v, 11, seed + 9, 3)) * smooth(55, 40, v)
    coast = lambda X, Y: np.minimum(np.minimum(np.hypot(X, Y) - ring(X, Y), np.maximum(np.abs(X) - MOUTH, -Y)), edge(X) - Y)
    N = lambda X, Y, size, k, o=5, **kw: land.noise(X, Y, size, seed + k, o, **kw)

    def top(X, Y):                                    # the ground behind the rim, before it falls to the sea
        r = np.hypot(X, Y); far = smooth(66, 150, r); karst = N(X, Y, 42, 21, 7, ridged=True, gain=.52)
        if not green: return cliff * (1 - (1 - north) * (.82 * smooth(4, 64, Y) + .18 * smooth(64, 84, Y))) * (1 + .05 * N(X, Y, 60, 20, 3) * smooth(66, 95, r)) + (2.6 * (karst - .5) + 2.2 * N(X, Y, 85, 22, 4) * far) * smooth(66, 84, r) + .35 * N(X, Y, 5, 23, 4) + 5 * far * smooth(60, 160, np.abs(X))
        z = cliff * (1 + .20 * N(X, Y, 75, 20, 3)) + 2.0 * (karst - .5) + 7 * far * (1 + .8 * N(X, Y, 90, 22, 4))
        south = 30 * smooth(-66, -112, Y) * np.exp(-(X / 95) ** 4 * .7) + 16 * smooth(-66, -120, Y) * (1 - np.exp(-(X / 95) ** 4)); z = np.where(Y < -60, z * (1 - smooth(-66, -108, Y)) + south, z)
        for x, y, h, w in ((-260, 120, 140, 118), (-330, -30, 70, 120), (240, 90, 62, 92), (330, -60, 48, 110)): q = np.hypot(X - x, Y - y) / w * (1 + .16 * N(X, Y, 60, 24, 4)); e = np.exp(-1.9 * q ** 1.7); z = z + (h - 12) * e * (.86 + .24 * N(X, Y, 130, 27, 4, ridged=True, gain=.42)) + 9 * e * (karst - .5)
        st = 2.6; u = z / st + .35 * N(X, Y, 30, 25, 3); i = np.floor(u); f = u - i; terr = (i + smooth(.80, .97, f) + .10 * f - .35 * N(X, Y, 30, 25, 3)) * st; k = smooth(68, 80, r) * (1 - smooth(48, 75, z)) * smooth(-.05, .30, N(X, Y, 70, 26, 4))
        z = z * (1 - k) + terr * k + .15 * N(X, Y, 6, 23, 3); d = np.hypot(X, Y + 118); z = z + (30 - z) * (1 - smooth(14.5, 24, d))                                                                    # level court
        return np.where(Y < -140, np.minimum(z, 50), z)

    def shape(X, Y, D, z):
        r = np.hypot(X, Y); q = np.clip((D - 1.8) / 2.4, 0, 1) ** 2; bed = np.where((r < RING + 2) | (np.abs(X) < MOUTH + 3) & (Y < edge(X)), 1.2 + 3.4 * smooth(0, 26, -D) + .9 * N(X, Y, 24, 30, 4), 1.5 + 22.5 * smooth(0, 75, -D) + 1.6 * N(X, Y, 30, 31, 4))
        return np.where(D > 0, H.top(X, Y) * q, -np.maximum(bed, .3) * smooth(0, 1.5, -D))
    H = land.Land.__new__(land.Land); H.top, H.cliff, H.green, H.edge, H.R = top, cliff, green, edge, ring; H.__init__(ex, coast, res=res, seed=seed, beach=lambda X, Y: 0 * X, cliff=0, rough=0, shape=shape)
    X, Y = np.meshgrid(H.x, H.y); H.foam = (.10 + .90 * smooth(COAST - 16, COAST + 4, Y)).astype(np.float32)                                                                                         # still water inside: hardly any surf
    H.rim = lambda deg, r=RING + LIP: (r * math.sin(math.radians(deg)), -r * math.cos(math.radians(deg)), float(H.ground(r * math.sin(math.radians(deg)), -r * math.cos(math.radians(deg)))))
    return H


def _waterline(H, step=.5):
    """Points along the foot of the cliffs from west to east, and unit normals pointing into the rock."""
    xl = np.arange(H.x[0], -MOUTH, step); xr = np.arange(MOUTH, H.x[-1], step); a = math.asin(MOUTH / RING); t = np.arange(a, 2 * math.pi - a, step / RING); yb = RING * math.cos(a); up = lambda x, y0, y1: (lambda y: np.stack([0 * y + x, y], 1))(np.arange(y0, y1, step))
    P = np.concatenate([np.stack([xl, H.edge(xl)], 1), up(-MOUTH, yb, H.edge(np.array([-MOUTH]))[0])[::-1], np.stack([-np.sin(t), np.cos(t)], 1) * H.R(-np.sin(t), np.cos(t))[:, None], up(MOUTH, yb, H.edge(np.array([MOUTH]))[0]), np.stack([xr, H.edge(xr)], 1)])
    d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))]); u = np.arange(0, d[-1], step); P = np.stack([np.interp(u, d, P[:, i]) for i in (0, 1)], 1); g = np.exp(-.5 * (np.arange(-12, 13) * step / 1.6) ** 2); g /= g.sum()
    P = np.stack([np.convolve(np.pad(P[:, i], 12, 'reflect', reflect_type='odd'), g, 'valid') for i in (0, 1)], 1); T = np.gradient(P, axis=0); G = np.exp(-.5 * (np.arange(-16, 17) * step / 2.6) ** 2); G /= G.sum(); T = np.stack([np.convolve(np.pad(T[:, i], 16, 'edge'), G, 'valid') for i in (0, 1)], 1)
    T /= np.hypot(*T.T)[:, None]; return P, np.stack([T[:, 1], -T[:, 0]], 1), u


def _strata(H, P, u, v):
    """Depth of the rock face behind its foot (metres): beds of uneven thickness that dip across the bowl, ledges that break off, buttresses, gullies and two rockfalls."""
    r = np.random.default_rng(H.seed + 60); n1 = lambda size, k, o=3, **kw: land.noise(u, 0 * u, size, H.seed + k, o, **kw); W = lambda size, k, o=5, sq=1.0, **kw: land.noise(u[None] + 900, (v * H.cliff * sq)[:, None], size, H.seed + k, o, **kw)
    q = np.clip(v, 0, 1)[:, None]; z = q * H.cliff - .085 * P[:, 0] + .05 * P[:, 1] + 1.3 * n1(24, 61) + .5 * n1(7, 62); o = .045 * q * H.cliff; b = -9.0
    while b < H.cliff + 9: w, h = r.uniform(.15, .55) + 1.1 * r.random() ** 3, r.uniform(.4, 1.3); k = int(r.integers(1, 9999)); o = o + w * np.clip(.65 + 1.1 * n1(r.uniform(10, 26), k), 0, 1.7) * smooth(b - h, b + h, z + .5 * n1(3.5, k + 1)) * (1 if b > 0 else 0); b += 1.4 + 6.5 * r.random() ** 1.6      # each bed its own thickness; its ledge comes and goes
    crown_ = np.sin(math.pi * np.clip(q, .02, .98)); spur = n1(31, 63, 4); g1, g2 = smooth(.70, .97, n1(19, 64, 2, ridged=True)), smooth(.80, .98, n1(8, 65, 2, ridged=True)); joint = np.abs(W(6.5, 66, 4, .35)) - .35
    o = o - 2.6 * np.clip(spur, -.3, 1.4) * (1 - .55 * q) + g1 * (.6 + 4.2 * q ** 1.3) + g2 * 2.2 * q ** .7 + crown_ ** .5 * (1.5 * joint + .7 * W(2.2, 67, 3)) + 1.0 * n1(5, 68) * q
    for c, w, d in ((.29, 9, 11.0), (.80, 6.5, 8.0)):        # the face has come down here: a scar above, a fan of broken rock below
        e = np.exp(-((u / u[-1] - c) * u[-1] / w) ** 2); o = o + e * (2.6 * smooth(.35, .65, q) - d * np.clip(1 - q * 2.3, 0, 1) + (1.1 * W(3, 69, 4) + .8 * W(1.3, 70, 3)) * (q < .5))
    return o


def cliffs(H, step=.5, dz=.6):
    """Wall mesh (ny, nx, 3) from below the waterline over the rim a few metres inland: ledges, chutes, blocks. Sets H.back: how far in the rim lies, for every point of the waterline."""
    P, n, u = _waterline(H, step); sd = H.seed; nv = max(24, int(H.cliff / dz)); v = np.concatenate([[-.07], np.linspace(0, 1, nv)]); W = lambda size, k, o=5, sq=1.0, **kw: land.noise(u[None] + 900, (v * H.cliff * sq)[:, None], size, sd + k, o, **kw)
    notch = smooth(.35, 1.0, land.noise(u, 0 * u, 17, sd + 47, 4)); top = LIP + .8 * land.noise(u, 0 * u, 9, sd + 40, 4) + 2.2 * notch + .35 * land.noise(u, 0 * u, 2.5, sd + 41, 3); k = min(1, H.cliff / 45) ** .5; q = np.clip(v, 0, 1)[:, None]
    led = q * 9 + .8 * land.noise(u[None] * .25, 0 * q, 30, sd + 42, 3); f = led - np.floor(led); led = (np.floor(led) + smooth(.55, 1.0, f)) / 9 - .4 / 9                                                                 # nine beds of rock, each with a narrow ledge
    chute = W(11, 43, 5, .12, ridged=True) - .55; block = np.abs(W(5.5, 44, 4, .8)) - .4; o = top * (.30 * q + .70 * np.clip(led, 0, 1)) + k * np.sin(math.pi * np.clip(q, .03, 1)) ** .6 * (2.2 * chute + 1.4 * notch + 1.0 * block + .5 * W(1.8, 45, 3))
    o = np.clip(o, -.8, 9) if H.green else np.clip(_strata(H, P, u, v), -12, 13)
    if not H.green: o[-1] = np.maximum(o[-1], 2.2); o[-6:-1] = np.minimum(o[-6:-1], o[-1])                                                                                                                              # the rim itself may not lean out over the face
    o = o * smooth(-.10, .10, q) + .35 * W(4, 46, 4) * (1 - q); edge = P[None] + n[None] * o[..., None]; e = P + n * o[-1][:, None]; zt = H.top(e[:, 0], e[:, 1])
    V = np.concatenate([edge, (v[:, None] * zt[None])[..., None]], -1); V[-1, :, 2] -= .25; H.back = P, o[-1]
    ap = []                                           # apron over the edge of the height field
    for i, d in enumerate((.35, .9, 1.7, 2.6, 3.4)): p = P + n * (o[-1] + d)[:, None]; ap.append(np.column_stack([p, H.top(p[:, 0], p[:, 1]) + (.03 if i < 4 else -.5)]))
    return np.concatenate([V, np.stack(ap)])


def _limestone(K, green=False, block=False):
    """Pale limestone: weathered beds on the walls, karst pavement with dry scrub in the hollows on top. Three photographs, each seen at two scales and
    angles that change over from place to place, so that no blotch comes twice. green: Ithaca, earth and grass with dry-stone terraces; block: loose stones, bare all round."""
    m = K.Mat(('field stone' if green else 'block') if block else 'terrace' if green else 'limestone'); p = m.world(); X, Y, Z = m.xyz(p); up = m.xyz(m.n('NewGeometry').outputs['Normal'])[2]; turn = m.n('Mapping'); m.link(p, turn.inputs[0]); turn.inputs['Rotation'].default_value = (.5, .4, .7); w = turn.outputs[0]      # large noise off the axes, or its lattice shows as straight edges
    big, mid, small = m.noise(w, .011, 4), m.noise(w, .045, 6), m.noise(p, .33, 7, .65)

    def two(tex, kind, a, b, ta, tb, box=True, sc=.05): f = m.ramp(m.add(m.noise(w, sc, 5, .6), m.mul(small, .25)), .56, .69); return m.mix(f, m.tex(tex, kind, p, a, box, ta), m.tex(tex, kind, p, b, box, tb))
    face = two('marble_cliff_05', 'Diffuse', 23, 14, .4, 2.3); warm = two('marble_cliff_04', 'Diffuse', 17, 27, 0, 0, sc=.03); steep = m.ramp(m.add(up, m.mul(small, .22)), .96 if green else .86, .80 if green else .62)
    wall = m.mix(m.add(.30, m.mul(m.ramp(mid, .40, .62), .35)), m.hsv(face, s=.75, v=1.55), m.hsv(warm, s=.62, v=1.0))
    bed = m.n('Mapping'); m.link(p, bed.inputs[0]); bed.inputs['Scale'].default_value = (.03, .03, .42); bed.inputs['Rotation'].default_value = (0, 0, 0) if green else (.05, .085, 0); beds = m.noise(bed.outputs[0], 1, 5, .6); wall = m.mix(m.mul(m.ramp(beds, .50, .66), .34), wall, m.mix(1.0, wall, (.60, .52, .42), 'MULTIPLY'))                       # beds of the rock
    run = m.n('Mapping'); m.link(p, run.inputs[0]); run.inputs['Scale'].default_value = (.55, .55, .035); runs = m.noise(run.outputs[0], 1, 6, .62); wall = m.mix(m.mul(m.ramp(runs, .54, .70), .62), wall, (.105, .098, .088))                                              # black run-off streaks
    t1, t2 = m.tex('rocky_terrain_03', 'Diffuse', p, 78, False, .7), m.tex('rocky_terrain_03', 'Diffuse', p, 51, False, 3.9); h1, h2 = m.tex('rocky_terrain_03', 'Displacement', p, 78, False, .7), m.tex('rocky_terrain_03', 'Displacement', p, 51, False, 3.9)
    f = m.ramp(m.add(m.noise(w, .022, 5, .6), m.mul(small, .12)), .50, .60); t, hh = m.mix(f, t1, t2), m.mix(f, h1, h2); q = m.n('SeparateColor'); m.link(t, q.inputs[0]); r_, g_, _ = q.outputs
    bare = m.ramp(m.math('SUBTRACT', r_, m.mul(g_, 1.05)), .012, .07); lum = m.math('POWER', m.mul(r_, 3.6), .6)                                                                                                                     # the photograph's blocks: their light, our stone
    stone = m.mix(m.ramp(m.noise(w, .028, 6), .42, .60), (.60, .53, .425), (.50, .465, .405)); stone = m.mix(1.0, stone, m.hsv(face, s=.55, v=1.9), 'MULTIPLY'); stone = m.hsv(stone, s=.95, v=m.add(m.mul(lum, .9), .42))
    pave = m.hsv(m.mix(.45, face, warm), s=.72, v=1.42); grit = m.add(m.mul(small, .22), m.mul(hh, .30)); open_ = m.ramp(m.add(big, m.mul(mid, .55), grit), 1.10 if green else .92, 1.16 if green else .98); stone = m.mix(open_, stone, pave)                                # bare pavement in places
    dry = m.mix(m.noise(p, .9, 5, .7), (.085, .082, .040), (.23, .195, .115)) if not green else m.mix(m.noise(p, .5, 6, .7), (.050, .066, .024), (.17, .155, .070))
    soil = m.mix(m.ramp(m.noise(w, .07, 5), .45, .6), dry, (.30, .235, .155) if not green else (.22, .155, .090))
    soil = m.hsv(soil, v=m.add(m.mul(m.ramp(m.noise(p, 3.2, 6, .78), .30, .70), .95), .50))                                                       # tufts, a hand's breadth across
    c = m.mix(m.mul(m.math('SUBTRACT', 1, bare), m.math('SUBTRACT', 1, m.mul(open_, .85)), .95), m.hsv(stone, v=.72) if green else stone, soil)
    if not green and not block:                       # clints and grikes: long joints in two directions, with earth and a little green in them; trodden ways
        crack = 0
        for a_, wd in ((.45, .020), (1.92, .013)): g_n = m.n('Mapping'); m.link(p, g_n.inputs[0]); g_n.inputs['Rotation'].default_value = (0, 0, a_); g_n.inputs['Scale'].default_value = (.30, .022, .05); e = m.ramp(m.math('ABSOLUTE', m.math('SUBTRACT', m.add(m.noise(g_n.outputs[0], 1, 4, .5), m.mul(m.math('SUBTRACT', mid, .5), .5)), .5)), wd, wd * .3); crack = e if a_ < 1 else m.math('MAXIMUM', crack, e)
        c = m.mix(m.mul(crack, m.ramp(m.add(m.noise(w, .06, 5, .6), m.mul(grit, .25)), .56, .70), .62), c, (.065, .062, .036)); way = m.ramp(m.add(m.at('path'), m.mul(small, .5), m.mul(grit, .5)), .70, 1.05); c = m.mix(m.mul(way, .85), c, m.hsv(m.mix(small, (.46, .37, .26), (.60, .52, .40)), v=m.add(.7, m.mul(hh, .5))))
    if green:                                         # slopes that are no cliff: grey field walls half grown over, broken rock on the hills
        slope = m.ramp(m.add(up, m.mul(small, .10)), .34, .50); over = m.ramp(m.add(m.noise(p, .12, 6, .68), m.mul(grit, .35)), .52, .66); wall = m.mix(slope, wall, m.mix(m.mul(over, .9), m.hsv(wall, s=.95, v=.52), soil))
    if block: steep = 1.0; wall = m.hsv(wall, v=.50 if green else .82)
    if green: c = m.mix(m.ramp(m.add(m.noise(w, .035, 6), m.mul(m.math('SUBTRACT', grit, .25), .6)), .56, .64), m.mix(.90, c, soil), c)
    c = m.mix(m.mul(m.ramp(m.noise(p, .17, 8, .72), .58, .44), .42), c, m.mix(1.0, c, (.40, .37, .33), 'MULTIPLY')); c = m.mix(steep, c, wall); c = m.mix(1.0, m.hsv(c, v=m.add(m.mul(big, .8), .62)), (1, .95, .865), 'MULTIPLY')                                                             # weather, slow drift of brightness
    tide = m.add(Z, m.mul(small, 1.3)); c = m.mix(m.mul(m.ramp(tide, 3.1, 2.2), .45), c, (.62, .60, .54)); c = m.mix(m.mul(m.ramp(tide, 1.9, 1.2), .86), c, (.045, .046, .032))                                                                                 # salt, then weed at the waterline
    h = m.mix(steep, m.add(m.mul(hh, 2.6), m.mul(two('marble_cliff_05', 'Displacement', 23, 14, .4, 2.3), .5)), m.add(m.mul(two('marble_cliff_05', 'Displacement', 23, 14, .4, 2.3), 1.2), m.mul(m.tex('marble_cliff_04', 'Displacement', p, 17), 1.3)))
    m.bump(m.add(h, m.mul(m.noise(p, .8, 8, .66), .35)), 1.0, .85); return m.done(c, m.math('SUBTRACT', .93, m.mul(m.ramp(tide, 1.9, 1.0), .55)))


def rock(K, c, H, stones=1500, scrub=900, path=None):
    """Puts a harbour() into the scene: cliffs, ground, fallen blocks, scrub. path(X, Y) -> 0..1: trodden ground (not on green ones). Returns the ground object."""
    _materials(K); mt = 'ps terrace' if H.green else 'ps limestone'; X, Y = np.meshgrid(H.x, H.y); Z = np.where(H.D > 2, H.top(X, Y), -3); V = np.stack([X, Y, Z], -1); ny, nx = X.shape; me = K.bpy.data.meshes.new('ground')
    wall = cliffs(H); k = H.D > 5.9
    if not H.green:                                   # deep gullies: the sheet begins behind their edge
        P, back = H.back; j, i = np.where((H.D > 2) & (H.D < 18)); near = np.concatenate([((X[j[a:a + 4000], i[a:a + 4000], None] - P[None, :, 0]) ** 2 + (Y[j[a:a + 4000], i[a:a + 4000], None] - P[None, :, 1]) ** 2).argmin(1) for a in range(0, len(j), 4000)]); k[j, i] = H.D[j, i] > back[near] + .9
    ok = (k[1:, 1:] & k[:-1, 1:] & k[1:, :-1] & k[:-1, :-1]).ravel(); i = (np.arange(ny - 1)[:, None] * nx + np.arange(nx - 1)[None]).ravel()[ok]; q = np.stack([i, i + 1, i + 1 + nx, i + nx], 1); used, q = np.unique(q, return_inverse=True); q = q.reshape(-1, 4).astype(np.int32)
    me.vertices.add(len(used)); me.loops.add(q.size); me.polygons.add(len(q)); me.vertices.foreach_set('co', V.reshape(-1, 3)[used].astype(np.float32).ravel()); me.loops.foreach_set('vertex_index', q.ravel()); me.polygons.foreach_set('loop_start', np.arange(0, q.size, 4, dtype=np.int32))
    me.polygons.foreach_set('use_smooth', np.ones(len(q), bool)); me.materials.append(K.mat(mt)); me.update(calc_edges=True); o = K.obj('ground', me, c); w = K.obj('cliffs', K.grid('cliffs', wall[:, ::-1], mt), c)
    if path: K.attr(me, path=path(X, Y).ravel()[used])
    r = np.random.default_rng(H.seed + 70); R = [K.mesh('block', K.stack(r) if j % 2 else geo.rock(r), ['ps field stone' if H.green else 'ps block']) for j in range(10)]; view = lambda x, y: (np.hypot(x, y + 118) > 17) * 1.0 if H.green else (np.hypot(x, y) < 215) * 1.0      # nothing on the court
    for n, sc, sh, sd in ((stones, (.25, 1.0), (6, 1e9), 1), (stones // 6, (.6, 1.3) if H.green else (.9, 2.4), (5.5, 1e9), 2)): K.scatter(c, H, R, n, seed=H.seed + sd, scale=sc, shore=sh, height=(4, 1e9), slope=1.4, density=lambda x, y: view(x, y) * smooth(-.4, .8, land.noise(x, y, 34, H.seed + 71, 4)), tilt=.4, sink=.15)
    P, n, u = _waterline(H)                           # fallen blocks at the foot, half in the water
    heap = smooth(-.1, .8, land.noise(u, 0 * u, 38, H.seed + 73, 3)); heap /= heap.sum()
    for _ in range(230): j = r.choice(len(P), p=heap); s = r.uniform(.25, .9) + 2.2 * r.random() ** 5; a = P[j] - n[j] * r.uniform(-.8, 2.2); K.obj('block', R[r.integers(0, 10)], c, (a[0], a[1], r.uniform(-.5, .1) * s), tuple(r.uniform(0, 6.3, 3)), s)
    if scrub: K.scatter(c, H, K.trees(5, 0, 6), scrub, seed=H.seed + 5, scale=(.16, .42), shore=(6.5, 1e9), height=(4, 1e9), slope=1.0, density=lambda x, y: view(x, y) * smooth(-.1, .7, land.noise(x, y, 26, H.seed + 72, 4)), sink=.45)
    return o


SHOAL = dict(deep=(.030, .150, .145), shallow=(.16, .36, .34), foam=(.74, .77, .78), rough=.06)                        # P6 for K.sea(c, SEA, **SHOAL)
