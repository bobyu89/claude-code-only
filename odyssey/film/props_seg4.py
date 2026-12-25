"""Pieces that only segment 4 needs: men who become pigs, oaks, the stone court, the dead, slain sheep, bones, the Sirens' outline.

    import props_seg4 as Q                          # numpy only at the top; everything that touches Blender takes K
    q = Q.swarm(K, c, 'oaks', meshes, P, yaw, size)  thousands of instances as one object; q.pose(P, rot) moves them
    V, F, at = Q.beast(u, ...)                       one body, u = 0 a man in a tunic .. 1 a pig, always the same vertices
"""
import math
import numpy as np
from cam import smooth as ss
from land import noise

_u = lambda v: np.asarray(v, float) / (np.linalg.norm(v) + 1e-9)


# ------------------------------------------------------------------ meshes from tubes
class Tubes:
    """Closed tubes through points with two half widths, folds and one value of each attribute per part (or per ring)."""

    def __init__(s): s.v, s.f, s.a, s.n = [], [], [], 0

    def tube(s, P, A, B=None, side=(0, 1, 0), n=10, fold=0.0, k=9, ph=0.0, twist=0.0, **at):
        P = np.asarray(P, float); m = len(P); A = np.broadcast_to(np.asarray(A, float), m); B = A if B is None else np.broadcast_to(np.asarray(B, float), m); t = np.gradient(P, axis=0); t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9
        d = np.broadcast_to(np.asarray(side, float), (m, 3)); d = d - t * (t * d).sum(1)[:, None]; d /= np.linalg.norm(d, axis=1)[:, None] + 1e-9; b = np.cross(t, d); a = np.arange(n) / n * 2 * math.pi
        w = 1 + np.broadcast_to(np.asarray(fold, float), m)[:, None] * (np.sin(k * a + ph + twist * np.arange(m)[:, None]) + .5 * np.sin((k * 1.7 // 1) * a + 2.3 * ph))
        s.v.append((P[:, None] + d[:, None] * (A[:, None] * w * np.cos(a))[..., None] + b[:, None] * (B[:, None] * w * np.sin(a))[..., None]).reshape(-1, 3)); o = s.n
        s.f += [(o + i * n + j, o + i * n + (j + 1) % n, o + (i + 1) * n + (j + 1) % n, o + (i + 1) * n + j) for i in range(m - 1) for j in range(n)] + [tuple(range(o + n - 1, o - 1, -1)), tuple(range(o + (m - 1) * n, o + m * n))]
        s.a.append({q: np.repeat(np.broadcast_to(np.asarray(x, float), m), n) for q, x in at.items()}); s.n += m * n; return s

    def ball(s, c, r, axes=np.eye(3), n=10, **at): u = np.linspace(-.985, .985, 7); q = np.sqrt(1 - u * u); return s.tube(np.asarray(c) + np.outer(u * r[2], axes[2]), r[0] * q, r[1] * q, axes[0], n, **at)

    def add(s, V, F, **at): V = np.asarray(V, float).reshape(-1, 3); s.f += [tuple(i + s.n for i in f) for f in F]; s.v.append(V); s.a.append({q: np.broadcast_to(np.asarray(x, float), len(V)) for q, x in at.items()}); s.n += len(V); return s
    def verts(s): return np.concatenate(s.v)
    def attrs(s): return {q: np.concatenate([a.get(q, np.zeros(len(v))) for a, v in zip(s.a, s.v)]) for q in sorted({q for a in s.a for q in a})}

    def mesh(s, K, name, mats, smooth_=True):
        me = K.mesh(name, (s.verts(), s.f), mats, smooth_); K.attr(me, **s.attrs()); return me


# ------------------------------------------------------------------ many things as one object
class swarm:
    """Instances of the given meshes on points, made by a small node group: one object, so ten thousand of them move in a few milliseconds.
    P (n, 3); rot: yaw (n,) or Euler angles (n, 3); size (n,); kind (n,) picks the mesh."""

    def __init__(s, K, c, name, meshes, P, rot, size=1.0, kind=None, seed=1):
        import bpy
        n = len(P); s.K = K; r = np.random.default_rng(seed); lib = bpy.data.collections.new(name + ' kinds')
        for i, m in enumerate(meshes): lib.objects.link(bpy.data.objects.new(f'{name} {i:03d}', m))
        me = s.me = bpy.data.meshes.new(name); me.vertices.add(n); kind = r.integers(0, len(meshes), n) if kind is None else kind
        me.attributes.new('kind', 'INT', 'POINT').data.foreach_set('value', np.asarray(kind, np.int32)); me.attributes.new('turn', 'FLOAT_VECTOR', 'POINT'); me.attributes.new('size', 'FLOAT', 'POINT').data.foreach_set('value', np.broadcast_to(np.asarray(size, np.float32), n).copy()); s.pose(P, rot)
        g = bpy.data.node_groups.new(name, 'GeometryNodeTree'); [g.interface.new_socket(q, in_out=d, socket_type='NodeSocketGeometry') for q, d in (('in', 'INPUT'), ('out', 'OUTPUT'))]; N = lambda k, **kw: (lambda q: ([setattr(q, a, b) for a, b in kw.items()], q)[1])(g.nodes.new(k)); L = g.links.new
        gi, go, ip, ci = N('NodeGroupInput'), N('NodeGroupOutput'), N('GeometryNodeInstanceOnPoints'), N('GeometryNodeCollectionInfo'); ci.inputs['Collection'].default_value = lib; ci.inputs['Separate Children'].default_value = ci.inputs['Reset Children'].default_value = ip.inputs['Pick Instance'].default_value = True
        def field(a, kind_): q = N('GeometryNodeInputNamedAttribute', data_type=kind_); q.inputs[0].default_value = a; return next(o for o in q.outputs if o.enabled)
        er = N('FunctionNodeEulerToRotation'); L(field('turn', 'FLOAT_VECTOR'), er.inputs[0]); L(gi.outputs[0], ip.inputs['Points']); L(ci.outputs[0], ip.inputs['Instance']); L(field('kind', 'INT'), ip.inputs['Instance Index']); L(er.outputs[0], ip.inputs['Rotation']); L(field('size', 'FLOAT'), ip.inputs['Scale']); L(ip.outputs[0], go.inputs[0])
        s.o = K.obj(name, me, c); s.o.modifiers.new('swarm', 'NODES').node_group = g

    def pose(s, P, rot):
        n = len(P); rot = np.asarray(rot, np.float32); rot = np.stack([0 * rot, 0 * rot, rot], 1) if rot.ndim == 1 else rot; s.me.attributes['turn'].data.foreach_set('vector', rot.astype(np.float32).ravel()); s.K.move(s.me, P)


def spaced(n, inside, gap, box, seed=1, tries=40):
    """Up to n points in the box where inside(x, y) (probability 0..1) allows it, at least gap apart (number or function of x, y)."""
    r = np.random.default_rng(seed); x0, y0, x1, y1 = box; g0 = gap if np.isscalar(gap) else gap(np.array([(x0 + x1) / 2]), np.array([(y0 + y1) / 2]))[0]; out = []; cell = {}
    X, Y = r.uniform(x0, x1, n * tries), r.uniform(y0, y1, n * tries); ok = r.random(len(X)) < inside(X, Y); X, Y = X[ok], Y[ok]; G = np.full(len(X), gap, float) if np.isscalar(gap) else gap(X, Y); c = max(float(G.max()) if len(G) else 1, 1e-3)
    for x, y, g in zip(X, Y, G):
        i, j = int(x // c), int(y // c)
        if any((x - a) ** 2 + (y - b) ** 2 < g * g for u in (-1, 0, 1) for v in (-1, 0, 1) for a, b in cell.get((i + u, j + v), ())): continue
        cell.setdefault((i, j), []).append((x, y)); out.append((x, y))
        if len(out) >= n: break
    return np.array(out).reshape(-1, 2)


# ------------------------------------------------------------------ man and pig: one body
def beast(u=0.0, cup=1.0, stride=0.0, fat=1.0, nod=0.0, robe=0.0, ears=1.0, seed=0):
    """Vertices, faces, part (0 skin, 1 cloth, 2 hair, 3 hoof and snout) of one body in life-size metres: x forward, y left, z up, feet at 0.
    u 0 man .. 1 pig; cup 0 hand lowered .. 1 bowl at the mouth; stride -1..1; robe 1: a travelling cloak to the calf."""
    T = Tubes(); m = lambda a, b: np.asarray(a, float) * (1 - u) + np.asarray(b, float) * u; Y = (0, 1, 0); arc = math.sin(math.pi * u); lift = lambda P: P + np.array([.10 * arc, 0, .02 * arc])
    side = _u(np.array([0, 1.0, 0]))
    # trunk, from the seat to the neck
    mx, mz = [-.02, -.02, -.02, -.01, 0, .01, .02, .02, .03], [.80, .88, .96, 1.06, 1.17, 1.28, 1.37, 1.44, 1.52]; px, pz = [-.74, -.68, -.50, -.22, .08, .32, .48, .58, .68], [.56, .57, .56, .54, .52, .53, .56, .59, .60]
    z3 = lambda x, z: np.stack([x, 0 * np.asarray(x), z], 1); T.tube(lift(m(z3(mx, mz), z3(px, pz))), m(np.array([.13, .165, .165, .15, .165, .195, .205, .15, .07]) * (.6 + .4 * fat), np.array([.07, .19, .265, .29, .29, .27, .245, .215, .17]) * fat), m([.10, .125, .125, .115, .125, .13, .12, .09, .065], np.array([.07, .19, .26, .285, .295, .28, .255, .22, .18]) * fat), side, 16, part=1)
    # head: chin to crown, neck to snout
    nx = .05 * nod; hm = z3([.02 + nx, .05 + nx, .06 + nx, .065 + nx, .06 + nx, .05 + nx, .035 + nx, .03 + nx], [1.50, 1.56, 1.61, 1.66, 1.71, 1.76, 1.80, 1.815]); hp = z3([.60, .68, .76, .85, .94, 1.02, 1.10, 1.115], [.62, .63, .62, .58, .54, .51, .485, .48])
    T.tube(lift(m(hm, hp)), m([.055, .062, .075, .083, .086, .078, .050, .015], [.17, .165, .150, .118, .088, .073, .072, .060]), m([.055, .080, .100, .108, .106, .090, .055, .015], [.18, .175, .155, .122, .092, .078, .080, .066]), side, 14, part=[0, 0, 0, 0, 0, 0, 3 * (u > .5), 3 * (u > .5)])
    T.ball(lift(m([[-.012 + nx, 0, 1.715]], [[.74, 0, .66]]))[0], m([.100, .112, .115], [.05, .05, .04]), np.array([(0, 1, 0), (1, 0, 0), (0, 0, 1.0)]), 10, part=2 * (u < .5)); T.ball(lift(m([[.115 + nx, 0, 1.565]], [[.95, 0, .50]]))[0], m([.050, .060, .085], [.04, .05, .04]), np.array([(0, 1, 0), (1, 0, 0), (0, 0, 1.0)]), 8, part=2 * (u < .5))       # hair, beard
    T.tube(lift(m(z3([.13 + nx, .165 + nx, .15 + nx], [1.70, 1.645, 1.63]), z3([.9, .95, 1.0], [.56, .54, .52]))), m([.012, .020, .016], [.03, .03, .03]), None, side, 6, part=0)                                                                # nose
    for s in (-1, 1):
        q = np.array([1, s, 1.0]); T.tube(lift(m(np.array([[.03, .05, 1.68]] * 4) * q, np.array([[.70, .095, .73], [.72, .15, .83], [.80, .185, .90], [.90, .19, .86]]) * q)), m([.01] * 4, np.array([.050, .085, .070, .012]) * ears), m([.01] * 4, [.018, .016, .012, .006]), (.2, 1, 0), 8, part=0)                 # ears
        a = np.array([[.01, .19, 1.415], [.05, .24, 1.29], [.07, .25, 1.155], [.18, .22, 1.08], [.27, .18, 1.02]]); b = np.array([[.02, .19, 1.42], [.10, .235, 1.32], [.16, .24, 1.20], [.23, .15, 1.33], [.27, .055, 1.485]])
        k = cup * (1.0 if s < 0 else .25); w = -s * stride; a = a + np.array([[0, 0, 0], [.05, 0, 0], [.10, 0, .01], [.17, 0, .03], [.22, 0, .05]]) * w; f = .10 * s                                                                                    # right hand with the bowl, left hanging or swinging
        T.tube(lift(m((a * (1 - k) + b * k) * q, np.array([[.44 + f * .6, .13, .52], [.43 + f, .15, .38], [.45 + f * 1.2, .15, .26], [.42 + f * 1.3, .15, .11], [.44 + f * 1.4, .15, .0]]) * q)), m([.060, .052, .043, .036, .034], [.120, .085, .058, .040, .046]), None, (1, 0, 0), 8, part=[1, 1, 0, 0, 3 * (u > .5)])
        w = s * stride; h = np.array([[-.01, .085, .90], [.02 + .10 * w, .095, .68], [.05 + .20 * w, .10, .47], [-.02 + .27 * w, .105, .24], [-.05 + .36 * w, .11, .05], [.09 + .36 * w, .125, .035]]); f = -.10 * s
        T.tube(lift(m(h * q, np.array([[-.50 + f * .5, .13, .54], [-.47 + f, .15, .40], [-.60 + f, .155, .27], [-.57 + f * 1.2, .15, .14], [-.55 + f * 1.3, .15, .03], [-.52 + f * 1.3, .15, .0]]) * q)), m([.085, .078, .058, .054, .040, .036], [.145, .115, .062, .042, .044, .046]), None, (0, 1, 0), 8, part=[1, 1, 0, 0, 0, 3 * (u > .5)])
    t = np.linspace(0, 1, 9); T.tube(lift(m(np.stack([0 * t - .02, 0 * t, .9 - .05 * t], 1), np.stack([-.72 - .13 * t - .055 * np.sin(9 * t), .05 * np.sin(8 * t) * t, .66 + .09 * np.sin(5 * t) + .07 * t], 1))), m([.02] * 9, [.030, .024, .020, .017, .015, .014, .012, .010, .006]), None, (0, 1, 0), 6, part=0)                 # tail
    long = np.array([1.06, .92, .78, .62, .50]) if not robe else np.array([1.47, 1.20, .90, .60, .34]); c = [(-.02 - .05 * robe * i, 0, z) for i, z in enumerate(long)]; g = np.array([.160, .180, .205, .235, .262]) * (1 + .30 * robe) + abs(stride) * np.array([0, 0, .01, .03, .05])           # skirt of the tunic, or the cloak
    T.tube(lift(m(c, z3([-.45, -.38, -.30, -.22, -.15], [.55] * 5))), m(g, [.15] * 5), m(g * .86, [.15] * 5), side, 22, fold=np.array([.02, .05, .08, .11, .13]) * (1 - u), k=7, ph=seed, part=1)
    return T.verts(), T.f, T.attrs()['part']


def bowl(): T = Tubes(); return T.tube([(0, 0, -.015), (0, 0, 0), (0, 0, .03), (0, 0, .055), (0, 0, .058), (0, 0, .035), (0, 0, .015)], [.02, .045, .085, .100, .094, .070, .01], None, (1, 0, 0), 14)


# ------------------------------------------------------------------ oaks
def oak(seed, leaves=5200):
    """Dense crown of radius about 1 (scale it by metres), base of the trunk at z = 0: lobes of leaf cards round a dark heart. Attribute in: 0 deep .. 1 outside."""
    r = np.random.default_rng(seed); T = Tubes(); n = 15; a = np.cumsum(r.uniform(.7, 1.3, n)) * 2 * math.pi / n * 2.0; d = np.sqrt(np.linspace(.04, 1, n)) * .66; C = np.stack([d * np.cos(a), d * np.sin(a), .98 - .42 * d ** 2 + r.normal(0, .05, n)], 1) + r.normal(0, .045, (n, 3)); R = r.uniform(.26, .42, n) * (1.12 - .25 * d)
    T.tube([(0, 0, -.05), (.02, 0, .35), (.0, .03, .75)], [.075, .055, .04], None, (1, 0, 0), 7, inn=0, bark=1)
    for c, q in zip(C, R): T.ball(c - (0, 0, .05), (q * .74, q * .74, q * .60), n=9, inn=0, bark=0)
    k = r.choice(n, leaves, p=R ** 2 / (R ** 2).sum()); e = r.normal(0, 1, (leaves, 3)); e[:, 2] = np.abs(e[:, 2]) * 1.1 - .30; e /= np.linalg.norm(e, axis=1)[:, None]; tuft = r.normal(0, 1, (260, 3)); tuft /= np.linalg.norm(tuft, axis=1)[:, None]; lump = 1 + .16 * np.max(e @ tuft.T, 1) ** 24
    h = r.uniform(.72, 1.10, leaves) ** .8 * lump; P = C[k] + e * (R[k] * h)[:, None] * (1, 1, .82); nr = e + r.normal(0, .42, (leaves, 3)) + (0, 0, .5); nr /= np.linalg.norm(nr, axis=1)[:, None]; g = np.cross(nr, r.normal(0, 1, (leaves, 3))); g /= np.linalg.norm(g, axis=1)[:, None]; b = np.cross(nr, g); q = r.uniform(.026, .050, leaves)[:, None]
    V = np.stack([P - g * q, P + b * q * .52 + nr * q * .12, P + g * q, P - b * q * .52 + nr * q * .12], 1); T.add(V, np.arange(4 * leaves).reshape(-1, 4).tolist(), inn=np.repeat(np.clip((h - .72) / .42, 0, 1), 4), bark=0); return T


def oak_mat(K):
    m = K.Mat('oak'); q = m.at('inn'); w = m.world(); c = m.mix(m.rnd(), (.030, .055, .016), (.105, .115, .028)); c = m.mix(m.mul(m.ramp(q, .35, 1.0), .6), c, (.15, .16, .045)); c = m.mix(m.mul(m.ramp(m.noise(w, .9, 5, .7), .45, .66), .7), c, (.13, .115, .030)); c = m.mix(m.mul(m.ramp(m.noise(w, 5, 2), .60, .70), .45), c, (.15, .105, .035))
    c = m.mix(m.ramp(q, .55, .05), c, (.006, .009, .004)); c = m.mix(m.at('bark'), c, (.050, .040, .030)); m.b.inputs['Specular IOR Level'].default_value = .3; return m.done(c, .55)


# ------------------------------------------------------------------ Circe's court
def court_mesh(K, c, R, well, at, mt, rim):
    """Paving disc with the round hole of the cistern, slightly uneven; worn kerbs round both; at = centre, well = radius of the hole."""
    a = np.linspace(0, 2 * math.pi, 241); d = np.concatenate([[well], np.linspace(well + .06, R, 150)]); A, D = np.meshgrid(a, d); X, Y = D * np.cos(A), D * np.sin(A)
    j = np.floor((D - well) / 1.02); lift_ = .016 * np.sin(j * 12.9 + np.floor(A * (3 + j * 2.6)) * 78.2) ; K.obj('court', K.grid('court', np.stack([X, Y, .05 + .5 * lift_ + .03 * noise(X, Y, 6, 5, 3)], -1), mt), c, (*at, 0)); r = np.random.default_rng(3); T = Tubes()
    def ring(rad, n, w, h, gap=lambda q: False):
        for i in range(n):
            q0, q1 = (i + .035) / n * 2 * math.pi, (i + .965) / n * 2 * math.pi
            if gap((q0 + q1) / 2): continue
            e = np.linspace(q0, q1, 5); z = h * r.uniform(.85, 1.12); w0, w1 = rad + r.normal(0, .02), rad + w * r.uniform(.93, 1.06); L = [(w0, 0), (w0 + .02, z - .03), (w0 + .06, z), (w1 - .06, z), (w1 - .02, z - .03), (w1, 0)]
            V = np.array([[(k * math.cos(b), k * math.sin(b), y - .02) for k, y in L] for b in e]).reshape(-1, 3); m = len(L); T.add(V, [(j * m + k, j * m + m + k, j * m + m + k + 1, j * m + k + 1) for j in range(4) for k in range(m - 1)] + [tuple(range(m)), tuple(range(5 * m - 1, 4 * m - 1, -1))], tone=r.random())
    ring(well - .02, 13, .42, .17); ring(R - .1, 74, .62, .34, lambda q: abs((q - 1.5 * math.pi)) < .10 or abs(q - math.pi / 2) < .36); K.obj('kerbs', T.mesh(K, 'kerbs', [rim], False), c, (*at, 0))
    w = np.linspace(0, 2 * math.pi, 65); K.obj('shaft', K.grid('shaft', np.array([[(well * math.cos(b), well * math.sin(b), z) for b in w] for z in (.1, -.3, -.9, -1.6)]), rim), c, (*at, 0))


def paving_mat(K, at, wave=None):
    """Rings of honey-coloured slabs round the cistern, worn and mossy. wave = (x, y): foot of the staff; returns (material, value nodes: radius, strength)."""
    m = K.Mat('paving'); p = m.world(); x, y, _ = m.xyz(p); x, y = m.math('SUBTRACT', x, at[0]), m.math('SUBTRACT', y, at[1]); big = m.math('SUBTRACT', m.noise(p, 1.1, 3), .5); d = m.add(m.math('SQRT', m.add(m.mul(x, x), m.mul(y, y))), m.mul(big, .10)); an = m.math('DIVIDE', m.math('ARCTAN2', y, x), 2 * math.pi)
    rows = m.math('DIVIDE', m.math('SUBTRACT', d, 1.17), 1.02); j = m.math('FLOOR', rows); fr = m.math('FRACT', rows); cnt = m.math('FLOOR', m.add(m.mul(j, 5.1), 9)); s = m.add(m.mul(an, cnt), m.mul(j, .37), 40); i = m.math('FLOOR', s); fs = m.math('FRACT', s)
    v = m.n('CombineXYZ'); m.link(m.math('FLOORED_MODULO', i, cnt), v.inputs[0]); m.link(j, v.inputs[1]); wn = m.n('TexWhiteNoise', noise_dimensions='2D'); m.link(v.outputs[0], wn.inputs[0]); tone = wn.outputs['Value']
    edge = lambda f, w: m.mul(m.math('MINIMUM', f, m.math('SUBTRACT', 1, f)), w); e = m.math('MINIMUM', edge(fr, 1.02), edge(fs, m.math('DIVIDE', m.mul(d, 2 * math.pi), cnt))); e = m.add(e, m.mul(m.math('SUBTRACT', m.noise(p, 5, 4), .5), .05)); joint = m.ramp(e, .045, .012)
    of = m.n('VectorMath', operation='MULTIPLY_ADD'); m.link(wn.outputs['Color'], of.inputs[0]); of.inputs[1].default_value = (9, 9, 0); m.link(p, of.inputs[2]); own = of.outputs[0]      # every slab is a piece of its own
    a, b = m.tex('marble_cliff_05', 'Diffuse', own, 7.0, False, .5), m.tex('rustic_stone_wall', 'Diffuse', own, 4.0, False, 1.9); c = m.hsv(m.mix(.22, a, b), s=.62, v=m.add(1.05, m.mul(tone, .75))); c = m.mix(1.0, c, (1.25, 1.06, .80), 'MULTIPLY')
    c = m.mix(m.mul(m.ramp(m.noise(p, .55, 6, .65), .48, .72), .45), c, (.16, .115, .065)); moss = m.mul(m.ramp(m.noise(p, .35, 5, .6), .45, .62), m.ramp(e, .16, .02)); c = m.mix(joint, c, (.045, .035, .020)); c = m.mix(m.mul(moss, .8), c, (.055, .070, .020))
    h = m.add(m.mul(m.ramp(e, .0, .07), .9), m.mul(m.tex('marble_cliff_05', 'Displacement', own, 7.0, False, .5), .5), m.mul(m.noise(p, 9, 5, .7), .22), m.mul(tone, .25)); m.bump(h, .8, .035); val = None; m.done(c, m.add(.52, m.mul(m.noise(p, 2, 4), .3)))
    if wave:
        q = m.n('VectorMath', operation='DISTANCE'); m.link(p, q.inputs[0]); q.inputs[1].default_value = (*wave, 0); rad, k = m.n('Value'), m.n('Value'); u = m.math('SUBTRACT', m.add(q.outputs['Value'], m.mul(big, 1.6)), rad.outputs[0]); front = m.math('EXPONENT', m.mul(m.math('POWER', m.math('DIVIDE', u, .42), 2.0), -1))
        tail = m.mul(m.ramp(u, .1, -.1), m.math('EXPONENT', m.mul(u, .16))); gl = m.n('TexNoise'); m.link(p, gl.inputs['Vector']); gl.inputs['Scale'].default_value = 15; gl.inputs['Detail'].default_value = 3; spark = m.ramp(gl.outputs[0], .64, .72); lines = m.add(m.mul(joint, .9), m.mul(spark, 1.5))                    # the gold runs along the joints and glitters on the slabs
        m.setv(m.b.inputs['Emission Color'], (1.0, .47, .075)); m.setv(m.b.inputs['Emission Strength'], m.mul(k.outputs[0], m.add(m.mul(front, .10), m.mul(front, lines, m.add(.25, m.mul(m.ramp(m.noise(p, .9, 4), .35, .65), 1.0))), m.mul(tail, lines, .50)))); val = rad.outputs[0], k.outputs[0]
    return m.m, val


def robed(seed=1, h=1.72, arm=(.35, -.42, 1.62), train=1.5, k=11):
    """A woman in a long white garment, x forward: unbound hair, one arm out to a staff, the other open at her side."""
    T = Tubes(); z = np.array([1.46, 1.38, 1.26, 1.10, .92, .70, .45, .20, .03]); T.tube(np.stack([-.02 - train * ((1.46 - z) / 1.46) ** 3 * .5, 0 * z, z], 1), [.07, .18, .165, .135, .175, .215, .27, .36, .46], [.06, .105, .115, .10, .135, .17, .21, .27, .34], (0, 1, 0), 36, fold=[0, .02, .03, .05, .06, .08, .09, .10, .10], k=k, ph=seed, twist=.06, part=1)
    T.tube([(0, 0, 1.42), (.02, 0, 1.50), (.03, 0, 1.55)], [.055, .045, .045], None, (0, 1, 0), 9, part=0); T.ball((.045, 0, 1.62), (.078, .095, .115), np.array([(0, 1, 0), (1, 0, 0), (0, 0, 1.0)]), 12, part=0); T.ball((.015, 0, 1.65), (.095, .10, .108), np.array([(0, 1, 0), (1, 0, 0), (0, 0, 1.0)]), 12, part=2)
    T.tube([(-.03, 0, 1.68), (-.10, .01, 1.55), (-.15, .0, 1.36), (-.17, -.02, 1.12), (-.16, -.01, .98)], [.075, .095, .105, .08, .03], [.05, .05, .045, .035, .01], (0, 1, 0), 14, fold=.12, k=5, ph=2, part=2)
    for s, e in ((-1, np.array(arm)), (1, np.array([.20, .46, 1.02]))): a = np.array([0, s * .17, 1.38]); q = (a + e) / 2 + np.array([-.06, s * .09, -.08]); T.tube([a, (a + q) / 2, q], [.06, .052, .043], None, (1, 0, 0), 8, part=1); T.tube([q, (q + e) / 2, e], [.040, .034, .026], None, (1, 0, 0), 8, part=0); T.ball(e, (.04, .035, .045), n=8, part=0)
    return T


def cloth_mat(K, name='white linen', cols=((.86, .83, .76), (.62, .30, .20), (.05, .028, .015))):
    """part 0 skin, 1 cloth, 2 hair."""
    m = K.Mat(name); q = m.at('part'); c = m.mix(m.ramp(q, .4, .6), cols[1], cols[0]); c = m.mix(m.ramp(q, 1.4, 1.6), c, cols[2]); n = m.noise(m.objco(), 6, 5); m.bump(n, .4, .03); return m.done(m.hsv(c, v=m.add(.85, m.mul(n, .3))), .85)


def beast_mat(K):
    """Object colour x: 0 man .. 1 pig, y: tone of his tunic, z: tone of the pig."""
    m = K.Mat('spellbound'); q = m.at('part'); u, a, b = m.xyz(m.n('ObjectInfo').outputs['Color']); p = m.objco(); n = m.noise(p, 5, 5, .65)
    tun = m.steps(a, [(0, (.42, .10, .055)), (.16, (.56, .47, .33)), (.34, (.30, .20, .10)), (.50, (.16, .20, .22)), (.64, (.50, .31, .12)), (.80, (.62, .55, .42)), (.92, (.24, .06, .05))]); man = m.mix(m.ramp(q, .4, .6), (.40, .21, .13), tun); man = m.mix(m.ramp(q, 1.4, 1.6), man, m.mix(b, (.020, .013, .010), (.085, .045, .022)))
    pig = m.mix(b, (.36, .205, .150), (.150, .090, .065)); pig = m.mix(m.ramp(m.noise(p, 3, 5, .7), .42, .68), pig, (.085, .055, .038)); pig = m.mix(m.mul(m.ramp(m.add(m.noise(p, 1.7, 4, .6), m.mul(b, -.08)), .44, .56), m.math('GREATER_THAN', b, .45)), pig, (.045, .033, .030)); pig = m.mix(m.ramp(q, 2.5, 2.9), pig, (.36, .15, .13)); c = m.mix(u, man, pig)
    m.bump(m.add(n, m.mul(m.noise(p, 40, 2), .3)), .5, .02); return m.done(m.mix(m.mul(m.ramp(n, .5, .75), .35), c, (.06, .045, .035)), .8)


# ------------------------------------------------------------------ the dead
def shade(seed, kind):
    """One of the dead, life size, facing +x, feet at 0: a hooded shroud with folds that runs out behind into nothing (attribute fade), thin arms stretched out.
    kind: reach, one, clutch, beg, crawl, child, spear, woman, up, bundle, old, tall; still, bowed, veil keep their hands under the cloth."""
    r = np.random.default_rng(seed * 31 + 7); T = Tubes(); lean = dict(reach=.42, one=.34, clutch=.22, beg=.30, crawl=.95, child=.20, spear=.10, woman=.36, up=.05, bundle=.18, old=.62, tall=.30, still=.10, bowed=.38, veil=.16)[kind] + r.normal(0, .05); h = dict(child=.62, old=.86, crawl=.70, tall=1.12).get(kind, 1.0) * r.uniform(.95, 1.05)
    z = np.array([1.50, 1.43, 1.34, 1.20, 1.02, .84, .62, .38, .17, .06, .03, .02]) * h; back = np.array([0, 0, 0, 0, 0, 0, 0, .04, .16, .42, .78, 1.15]) * r.uniform(.8, 1.3); x = lean * (z / 1.5) ** 1.4 * .62 - back; y = r.normal(0, .10) * back + .05 * np.sin(z * 3 + seed)
    T.tube(np.stack([x, y, z], 1), np.array([.065, .165, .215, .215, .185, .190, .215, .255, .300, .31, .26, .13]) * r.uniform(.9, 1.12), np.array([.065, .100, .125, .125, .120, .130, .165, .220, .270, .24, .14, .05]), (0, 1, 0), 34, fold=[0, .03, .05, .07, .09, .12, .15, .19, .23, .27, .32, .36], k=int(r.integers(7, 12)), ph=seed, twist=r.uniform(-.09, .09), fade=[0, 0, 0, 0, 0, 0, .05, .18, .36, .55, .78, 1.0], part=1)
    a = lean * .75 + r.normal(0, .06) - (.75 if kind == 'up' else 0); c = np.array([x[0], y[0], z[0]]); d = np.array([math.sin(a), r.normal(0, .12), math.cos(a)]); d = _u(d); f = _u(np.array([math.cos(a), 0, -math.sin(a)])); hd = c + d * .15 * h; ax = np.array([(0, 1, 0), f, d]); T.tube([c - d * .06, c + d * .05], [.060, .055], None, (0, 1, 0), 8, part=2)
    if kind not in ('woman', 'veil'): T.ball(hd - f * .022, (.110, .128, .138), ax, 14, part=1); T.tube([hd - f * .08 + d * .03, hd - f * .15 - d * .10, c - f * .12 - d * .12], [.09, .11, .13], [.05, .05, .05], (0, 1, 0), 10, fold=.08, k=5, ph=seed, part=1)
    else: T.ball(hd - f * .02 + d * .01, (.090, .112, .122), ax, 12, part=2); T.tube([hd - f * .05 + d * .07, hd - f * .13 - d * .05, hd - f * .16 - d * .30, hd - f * .13 - d * .62], [.075, .105, .115, .02], [.04, .05, .04, .01], (0, 1, 0), 14, fold=.22, k=5, ph=seed, part=2)
    fc = hd + f * .052 - d * .012; T.ball(fc, (.068, .070, .096), ax, 12, part=0); [T.ball(fc + ax[0] * s * .030 + d * .016 + f * .060, (.021, .014, .017), ax, 6, part=2) for s in (-1, 1)]; T.ball(fc - d * .050 + f * .052, (.017, .014, .026 if kind in ('up', 'beg', 'reach') else .012), ax, 6, part=2)      # pale face, holes for eyes, an open mouth
    sh = np.array([x[2], y[2], z[1] - .02 * h]); up = {'reach': ((.60, .16, .02), (.62, -.12, .10)), 'one': ((.66, .02, .12), (.12, -.20, -.42)), 'clutch': ((.20, -.04, -.12), (.22, .06, -.18)), 'beg': ((.46, .10, .30), (.44, -.12, .34)), 'crawl': ((.62, .22, -.62), (.70, -.20, -.40)), 'child': ((.50, .04, .32), (.10, -.12, -.38)), 'spear': ((.10, .10, -.38), (.34, -.16, .05)),
        'woman': ((.58, .20, -.08), (.60, -.16, .02)), 'up': ((.30, .46, .34), (.28, -.48, .30)), 'bundle': ((.30, -.04, -.20), (.28, .10, -.16)), 'old': ((.52, .10, -.18), (.40, -.18, -.52)), 'tall': ((.55, .20, .16), (.62, -.08, -.04))}.get(kind, ())
    for s, e in zip((1, -1), up):
        e = np.array(e) * (.9 if kind == 'child' else 1) * (1, 1, h) * r.uniform(.72, 1.0) + r.normal(0, .07, 3); p = sh + (0, s * .175, 0); q = p + e * .52 + np.array([-.03, s * .07, -.07]); w = p + e; g = _u(w - q); T.tube([p, (p + q) / 2, q, q + (w - q) * .45], [.066, .060, .056, .058], [.064, .066, .090, .125], (0, 1, 0), 12, fold=[.03, .08, .16, .24], k=5, ph=seed + s, fade=[0, 0, .08, .35], part=1)              # sleeve hanging open
        T.tube([q, (q + w) / 2, w], [.030, .026, .021], None, (0, 1, 0), 7, part=0); T.tube([w, w + g * .055, w + g * .085], [.024, .040, .036], [.018, .016, .013], (0, 1, 0), 8, part=0)
        for j in (-1.5, -.5, .5, 1.5): v = _u(g + np.array([0, .17 * j, .05 * r.normal()])); o = w + g * .08 + np.array([0, .021 * j, 0]); T.tube([o, o + v * .05, o + v * .095 - (0, 0, .018)], [.0095, .0085, .005], None, (0, 1, 0), 5, part=0)
    if kind == 'spear': b = sh + (.34, -.24, 0); T.tube([(b[0], b[1], .02), (b[0] + .02, b[1], 1.35), (b[0] + .10, b[1] + .03, 1.62)], [.018, .018, .008], None, (1, 0, 0), 6, part=2); T.tube([hd + d * .02 - f * .13, hd + d * .15 - f * .07, hd + d * .185, hd + d * .15 + f * .09], [.012] * 4, [.03, .05, .06, .02], (0, 1, 0), 8, part=2); T.ball(hd + d * .015 - f * .01, (.115, .135, .140), ax, 12, part=1.5)
    if kind == 'bundle': T.ball(sh + (.27, .02, -.14), (.24, .10, .10), np.array([(0, 1, 0), (1, 0, 0), (0, 0, 1.0)]), 10, part=1)
    return T


KINDS = ['reach', 'one', 'reach', 'beg', 'woman', 'clutch', 'old', 'tall', 'one', 'crawl', 'reach', 'child', 'up', 'crawl', 'woman', 'tall', 'one', 'old',            # the first 18 press forward
         'still', 'bowed', 'veil', 'still', 'bowed', 'veil', 'still', 'bowed', 'clutch', 'spear', 'bundle', 'one', 'child', 'still', 'spear', 'old', 'veil', 'bowed']         # the rest stand behind them


def shade_mat(K):
    """Grey-blue cloth, opaque; only its trailing hem breaks up into threads. The front of the crowd is lit, far away it sinks into the dark."""
    m = K.Mat('the dead'); q = m.at('part'); p = m.objco(); w = m.world(); r = m.rnd(); r2 = m.math('FRACT', m.mul(r, 17.31)); n = m.noise(p, 5, 6, .68)
    c = m.mix(r, (.12, .14, .16), (.42, .45, .46)); c = m.mix(m.math('GREATER_THAN', r2, .86), c, (.045, .055, .068)); c = m.mix(m.mul(m.math('LESS_THAN', r2, .07), .8), c, (.40, .37, .30)); c = m.mix(m.mul(m.ramp(n, .45, .72), .6), c, (.050, .058, .066)); c = m.mix(m.ramp(m.xyz(p)[2], .75, .0), c, m.mix(.55, c, (.030, .032, .034)))
    c = m.mix(m.ramp(q, .6, .4), c, (.36, .40, .40)); c = m.mix(m.ramp(q, 1.75, 1.9), c, (.010, .011, .012)); m.bump(m.add(n, m.mul(m.noise(p, 22, 3), .25)), .6, .03); m.done(c, .92)
    st = m.n('Mapping'); m.link(p, st.inputs[0]); st.inputs['Scale'].default_value = (5, 26, 14); a = m.math('LESS_THAN', m.add(m.noise(st.outputs[0], 1, 4, .6), m.mul(m.at('fade'), .75)), .92); tr = m.n('BsdfTransparent'); mx = m.n('MixShader'); m.link(a, mx.inputs[0]); m.link(tr.outputs[0], mx.inputs[1]); m.link(m.b.outputs[0], mx.inputs[2]); m.link(mx.outputs[0], m.out.inputs[0]); return m.m


def poplar(seed, h=13.0):
    """Bare black poplar of Persephone's grove: a leaning trunk with steep thin branches."""
    r = np.random.default_rng(seed); T = Tubes()
    def grow(p, d, L, w, k):
        n = 6; P = [np.array(p, float)]
        for _ in range(n): d = _u(d + r.normal(0, .085, 3) + (0, 0, .06)); P.append(P[-1] + d * L / n)
        T.tube(P, np.linspace(w, w * .45, n + 1), None, (1, .2, 0), 7 if k == 0 else 5)
        if k < 3:
            for i in range((17, 6, 4)[k]): q = r.uniform(.22 if k == 0 else .2, 1); j = min(int(q * n), n - 1); b = P[j] + (P[j + 1] - P[j]) * (q * n - j); a = r.uniform(0, 6.3); grow(b, _u(d + np.array([math.cos(a), math.sin(a), 0]) * r.uniform(.45, .85)), L * r.uniform(.24, .40) * (1.2 - .5 * q), w * (1 - .6 * q) * .42, k + 1)
    grow((0, 0, -.2), np.array([r.normal(0, .07), r.normal(0, .07), 1]), h, .20, 0); return T


def sheep_body(seed=0, n=90, m=150):
    """A sheep lying on her side, head towards +x, life size, fleece as real relief. Attribute part 1 fleece, 0 bare face and legs, 2 hoof."""
    T = Tubes(); r = np.random.default_rng(seed); x = np.linspace(-.52, .44, n); u = (x + .52) / .96; w = .285 * np.sin(np.pi * np.clip(u * .90 + .07, 0, 1)) ** .5; a = np.arange(m) / m * 2 * math.pi; A, X = np.meshgrid(a, x); W = w[:, None]
    f = .5 * noise(X * 4 + 9, np.cos(A) * 1.1 + 2 * np.sin(A), .42, seed + 3, 4) + 1.0 * (1 - np.abs(noise(X * 9, A * 2.4 + 3 * np.sin(A), .55, seed + 5, 3))) ** 2; Wd = W * (1 + .16 * f); V = np.stack([X, Wd * np.cos(A) * .95, np.maximum(.20 + Wd * np.sin(A) * .78, .01)], -1)
    T.add(V, [(i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j) for i in range(n - 1) for j in range(m)], part=1)
    T.tube([(.36, .02, .22), (.50, .05, .19), (.60, .08, .15)], [.15, .115, .09], [.13, .10, .08], (0, 1, 0), 14, fold=.08, k=6, part=1); T.tube([(.52, .07, .16), (.60, .09, .15), (.69, .11, .12), (.78, .125, .09), (.82, .13, .08)], [.095, .112, .095, .074, .045], [.09, .10, .085, .065, .04], (0, 1, 0), 12, part=0)
    for s in (-1, 1): T.tube([(.62, .09 + s * .06, .15), (.58, .09 + s * .15, .15), (.55, .09 + s * .21, .12)], [.02, .034, .008], [.012, .01, .006], (1, 0, 0), 7, part=0)
    for y, z, x0, k in ((-.20, .10, .32, .3), (-.18, .26, .27, .1), (-.20, .08, -.40, -.2), (-.18, .24, -.34, -.45)): T.tube([(x0, y + .06, z), (x0 + .16 * k, y - .10, z - .02), (x0 + .55 * k + .10, y - .20, max(z - .08, .05)), (x0 + .75 * k + .12, y - .30, max(z - .1, .04))], [.085, .052, .038, .036], None, (1, 0, 0), 8, part=[1, 0, 0, 2])
    return T


def fleece_mat(K, name, wool, bare):
    m = K.Mat(name); q = m.at('part'); p = m.objco(); n = m.noise(p, 16, 5, .7); c = m.mix(m.ramp(q, .4, .6), bare, m.mix(m.ramp(n, .35, .68), tuple(.30 * a for a in wool), wool)); c = m.mix(m.ramp(q, 1.4, 1.6), c, (.02, .018, .016)); m.bump(m.add(n, m.mul(m.noise(p, 60, 3), .4)), 1.0, .04); return m.done(c, 1)


# ------------------------------------------------------------------ the Sirens' shore
def bones():
    """Meshes: thigh bones, ribs, skulls, a rib cage with spine, a pelvis, three whole skeletons as they fell. Life size, lying on z = 0."""
    out = []
    def femur(T, a, b, w=.022): a, b = np.array(a, float), np.array(b, float); d = b - a; e = np.cross(_u(d), (0, 0, 1)) * w; T.tube([a - e * .7, a + d * .04, a + d * .2, a + d * .8, a + d * .96, b + e * .7], [w * 1.5, w * 1.7, w, w, w * 1.7, w * 1.4], None, (0, 0, 1), 7); return T
    def skull(T, p, yaw=0.0): c, n = math.cos(yaw), math.sin(yaw); M = np.array([(c, n, 0), (-n, c, 0), (0, 0, 1.0)]); p = np.array(p, float); T.ball(p + (0, 0, .085), (.098, .078, .080), M, 10, dark=0); T.ball(p + M[0] * .085 + (0, 0, .05), (.052, .052, .045), M, 8, dark=0); [T.ball(p + M[0] * .118 + M[1] * s * .030 + (0, 0, .075), (.018, .020, .018), M, 6, dark=1) for s in (-1, 1)]; return T
    def cage(T, p, yaw=0.0, L=.34, s=1.0, seed=1):
        r = np.random.default_rng(seed); c, n = math.cos(yaw), math.sin(yaw); M = np.array([(c, -n, 0), (n, c, 0), (0, 0, 1.0)]); q = lambda v: np.asarray(v, float) @ M.T * s + p
        T.tube(q([(-.10 - L, .02, .03), (-L / 2, 0, .035), (0, -.01, .04), (.18, 0, .05)]), .020, None, (0, 0, 1), 6)
        for i in range(9):
            for e in (-1, 1):
                if r.random() < .12: continue
                x = .13 - i * L / 9; w = .15 * math.sin(math.pi * (.30 + .60 * i / 9)); a = np.linspace(0, 2.4 * r.uniform(.75, 1), 7); T.tube(q(np.stack([x - .05 * a, e * w * np.sin(a) * 1.15, .035 + .13 * (1 - np.cos(a)) * .7], 1)), np.linspace(.0115, .008, 7), None, (1, 0, 0), 5)
        return T
    out += [femur(Tubes(), (-.22, 0, .03), (.23, .02, .03)), femur(Tubes(), (-.18, 0, .025), (.18, -.01, .025), .017), skull(Tubes(), (0, 0, 0)), skull(Tubes(), (0, 0, .01), 2), cage(Tubes(), (0, 0, 0)), cage(Tubes(), (0, 0, 0), .4, .30, 1, 5)]
    T = Tubes(); a = np.linspace(.4, 5.9, 12); T.tube(np.stack([.10 * np.cos(a), .13 * np.sin(a), .05 + .03 * np.cos(2 * a)], 1), .026, .018, (0, 0, 1), 6); out.append(T); T = Tubes(); [T.tube([(-.16 + .05 * i, -.10 + .07 * i, .015), (.02 + .03 * i, .02 + .07 * i, .05), (.17, .05 * i - .02, .015)], .010, None, (0, 0, 1), 5) for i in range(4)]; out.append(T)
    for j in range(3):
        r = np.random.default_rng(80 + j); T = Tubes(); cage(T, (.10, 0, .0), 0, .36, 1.05, j); skull(T, (.42, .04 * (j - 1), 0), .5 * (j - 1)); a = np.linspace(0, 6.28, 9); T.tube(np.stack([-.42 + .08 * np.cos(a), .13 * np.sin(a), .05 + 0 * a], 1), .026, .02, (0, 0, 1), 6)
        for s in (-1, 1): b = r.uniform(-.5, .6); k = np.array([-.47 - .40 * math.cos(b), s * .10 + s * .40 * abs(math.sin(b)), .03]); femur(T, (-.47, s * .10, .04), k); g = r.uniform(-.3, .3); femur(T, k, k + np.array([-.38 * math.cos(g), .38 * math.sin(g), 0]), .016); b = r.uniform(.3, 2.4); e = np.array([.22 - .27 * math.cos(b), s * (.19 + .27 * math.sin(b) * .8), .03]); femur(T, (.22, s * .17, .04), e, .015); b = r.uniform(0, 6.3); femur(T, e, e + np.array([.24 * math.cos(b), .24 * math.sin(b), 0]), .012)
        out.append(T)
    return out


def bone_mat(K): m = K.Mat('bone'); p = m.world(); c = m.mix(m.rnd(), (.82, .77, .64), (.93, .90, .82)); c = m.mix(m.mul(m.ramp(m.noise(p, 3, 5, .7), .52, .72), .6), c, (.36, .30, .20)); return m.done(m.mix(m.at('dark'), c, (.02, .018, .015)), .7)


def tuft(seed, n=26, h=.42):
    r = np.random.default_rng(seed); V, F = [], []
    for i in range(n): a = r.uniform(0, 6.3); p = r.normal(0, .10, 2); d = np.array([math.cos(a), math.sin(a)]); L = h * r.uniform(.6, 1.25); w = .016; e = np.array([-d[1], d[0]]) * w; b = r.uniform(.25, .75); o = len(V); V += [(*(p - e), 0), (*(p + e), 0), (*(p + d * L * b * .4 + e * .8), L * .6), (*(p + d * L * b * .4 - e * .8), L * .6), (*(p + d * L * b), L * .85)]; F += [(o, o + 1, o + 2, o + 3), (o + 3, o + 2, o + 4)]
    return np.array(V), F


def siren(flap=0.0, bank=0.0):
    """Outline seen from below against the sun, tip to tip 7 m: long pointed wings, a woman's head with loose hair, arms, a fan tail. Head towards +y. Always the same points."""
    c = math.cos(flap); R = [(.10, 1.05), (.30, .92), (.52, .86), (.95, 1.02), (1.55, 1.20), (2.20, 1.10), (2.80, .72), (3.25, .22), (3.50, -.35)]; notch = [(3.18, -.18), (3.22, -.62), (2.84, -.28), (2.82, -.80), (2.42, -.40), (2.34, -.92), (1.98, -.48), (1.84, -.98), (1.52, -.52), (1.30, -.98), (1.02, -.52), (.72, -.72), (.42, -.42)]
    body_ = [(.30, -.95), (.24, -1.25), (.62, -2.05), (.42, -2.02), (.36, -2.25), (.18, -2.12), (.0, -2.34)]; W = np.array(R + notch + body_, float); W[:, 0] *= 1 - (1 - c) * ss(.3, 1.2, W[:, 0]); W[:, 1] += .35 * math.sin(flap) * (W[:, 0] / 3.5) ** 2
    L = W[::-1][1:] * (-1, 1); a = np.linspace(-.35 * math.pi, 1.35 * math.pi, 15); wob = np.array([1.2, 1.35, 1.0, 1.05, 1, 1, 1, 1, 1, 1, 1, 1.05, 1.0, 1.3, 1.25]); H = np.stack([.26 * np.cos(a) * wob, 1.42 + .32 * np.sin(a) * (2 - wob)], 1)
    return np.concatenate([W, L, H[::-1]])


# ------------------------------------------------------------------ shadows that change: man into pig
def strip(P, W, k=9, cap=1.0):
    """Outline (2 k + 10 points) of a band along P with half widths W and round ends (cap 0: cut square)."""
    P, W = np.asarray(P, float), np.asarray(W, float); s = np.linspace(0, 1, len(P)); u = np.linspace(0, 1, k); P = np.stack([np.interp(u, s, P[:, i]) for i in (0, 1)], 1); W = np.interp(u, s, W); d = np.gradient(P, axis=0); d /= np.linalg.norm(d, axis=1)[:, None] + 1e-9; n = np.stack([-d[:, 1], d[:, 0]], 1)
    a = np.linspace(0, math.pi, 7)[1:-1, None]; e = lambda i, q: P[i] + W[i] * (np.cos(a) * q * n[i] + np.sin(a) * q * d[i] * cap); return np.concatenate([P + n * W[:, None], e(-1, 1), (P - n * W[:, None])[::-1], e(0, -1)])


def shadow_man(cup=1.0, arm=0.0, step=.16, sway=0.0):
    """Nine bands, life size, facing +x: a man in a tunic who drinks; daylight between his arms, his legs and his body."""
    c = np.array([(.14, 1.33), (.47, 1.16 + .05 * cup), (.35 + .08 * (1 - cup), 1.10 + .32 * cup)]); l = np.array([(-.14, 1.34), (-.42, 1.13 + .05 * arm), (-.23 - .15 * arm, .95 + .28 * arm)]); h = .0 + sway - .05 * cup
    return [strip([(-.03, .74), (-.01, .92), (0, 1.12), (0, 1.30), (.0, 1.40)], [.265, .20, .165, .21, .075]), strip([(h, 1.40), (h, 1.47), (h, 1.545), (h, 1.60), (h, 1.66)], [.055, .065, .150, .165, .085]), strip(c[:2], [.066, .050]), strip(c[1:], [.050, .040]), strip([c[2] + (-.10, -.005), c[2] + (.02, .075)], [.09, .115], cap=.2),
            strip(l[:2], [.066, .050]), strip(l[1:], [.050, .038]), strip([(-.09, .80), (-step, .30), (-step - .05, .02)], [.10, .058, .058]), strip([(.09, .80), (step, .32), (step + .05, .02)], [.10, .058, .058])]


def shadow_pig(fat=1.0, nod=0.0):
    """The same nine bands as a pig in profile, 3.0 m long and 2.2 m high as the shadow lies on the ground: snout, two ears, four legs, curled tail."""
    a = np.linspace(.3, 2 * math.pi + 1.0, 9); y = -nod
    return [strip([(-.93, 1.22), (-.62, 1.24), (-.05, 1.20), (.42, 1.26), (.74, 1.32)], np.array([.36, .58, .64, .60, .44]) * fat), strip([(.72, 1.36), (1.02, 1.22 + y), (1.30, 1.03 + 1.6 * y), (1.56, .93 + 2 * y)], [.44, .36, .195, .175], cap=.15), strip([(.60, .85), (.68, .42), (.66, .04)], [.19, .105, .10], cap=.3), strip([(.86, 1.58 + y), (.98, 1.80 + y), (1.20, 1.96 + y)], [.17, .13, .015]), strip([(.60, 1.62), (.66, 1.90), (.80, 2.12)], [.16, .12, .015]),
            strip([(-.52, .85), (-.44, .42), (-.50, .04)], [.20, .105, .10], cap=.3), strip(np.stack([-1.42 + .13 * np.cos(a) + .035 * a, 1.52 + .21 * np.sin(a)], 1)[::-1], np.linspace(.050, .030, 9)), strip([(-.86, 1.0), (-1.06, .48), (-.98, .04)], [.28, .115, .10], cap=.3), strip([(.34, .95), (.30, .45), (.36, .04)], [.20, .105, .10], cap=.3)]


def shadow_blend(man, pig, u, face=1, tall=2.56, wide=1.30):
    """The bands of both, u = 0 the man (stretched as a low sun does) .. 1 the pig; in between the limbs swing over."""
    e = lambda i: float(ss(.045 * i, .64 + .045 * i, u)); k = np.array([face, 1.0]); return [(a * (wide, tall) * (1 - e(i)) + b * e(i) + (0, .25 * math.sin(math.pi * e(i)))) * k for i, (a, b) in enumerate(zip(man, pig))]


# ------------------------------------------------------------------ more of the island and of the pit
def lying_wolf(seed):
    """Wolf asleep on her side of the rim, curled, nose to tail; about 1.5 m across."""
    r = np.random.default_rng(seed); T = Tubes(); a = np.linspace(-.3, 3.4, 12) + r.uniform(-.1, .1); R = .42; P = np.stack([R * np.cos(a), R * np.sin(a) * 1.15, .17 + .03 * np.sin(a)], 1)
    T.tube(P, [.05, .12, .17, .185, .18, .175, .18, .185, .17, .135, .10, .08], np.array([.05, .12, .16, .17, .17, .17, .17, .17, .16, .13, .10, .08]), (0, 0, 1), 16, fold=.05, k=8, twist=.5, part=1); h = P[-1]; T.tube([h, h + (.10, -.14, .05), h + (.16, -.30, .02), h + (.18, -.44, -.02), h + (.18, -.50, -.03)], [.10, .105, .065, .042, .025], None, (0, 0, 1), 10, part=1)
    for s in (-1, 1): e = h + np.array([.08 + .06 * s, -.10, .13]); T.tube([e, e + (.02 * s, .05, .08), e + (.03 * s, .06, .11)], [.035, .024, .005], [.02, .012, .004], (1, 0, 0), 6, part=0)
    t = np.linspace(0, 1, 7); T.tube(np.stack([.40 - .30 * t, -.12 - .42 * t + .1 * t * t, .13 - .05 * t], 1), [.06, .085, .10, .10, .085, .055, .02], None, (0, 0, 1), 10, fold=.10, k=5, part=1); [T.tube([(.18 * s, .20, .16), (.05 + .1 * s, -.02, .08), (.1 * s - .05, -.22, .05)], [.07, .045, .035], None, (0, 0, 1), 7, part=1) for s in (-1, 1)]; return T


def seer():
    """Odysseus at the pit, facing +y, feet apart, heavy cloak behind him; the sword arm is a mesh of its own, pivot at (.21, .10, 1.40). parts: 0 skin, 1 cloak, 2 hair, 3 tunic, 4 bronze."""
    T = Tubes(); X = (1, 0, 0); T.tube([(0, -.02, .78), (0, 0, .95), (0, .02, 1.12), (0, .06, 1.28), (0, .08, 1.40), (0, .09, 1.47)], [.22, .20, .175, .205, .215, .08], [.17, .15, .13, .14, .13, .07], X, 20, fold=[.06, .04, .02, .01, 0, 0], k=8, part=3); T.tube([(0, -.02, .80), (0, -.02, .62), (0, -.02, .48)], [.21, .25, .29], [.16, .19, .22], X, 22, fold=[.06, .12, .16], k=8, part=3)
    T.tube([(0, -.02, .97), (0, -.018, 1.0)], .205, .155, X, 18, part=4)
    for s in (-1, 1): T.tube([(s * .10, 0, .80), (s * .19, .05 + .05 * s, .46), (s * .24, -.02 + .10 * s, .08), (s * .25, .10 + .10 * s, .04)], [.10, .065, .045, .042], None, X, 9, part=0)
    T.tube([(0, .10, 1.44), (0, .13, 1.53)], .06, None, X, 9, part=0); H = np.array([(1, 0, 0), (0, .94, -.34), (0, .34, .94)]); T.ball((0, .165, 1.62), (.085, .10, .118), H, 14, part=0); T.ball((0, .135, 1.655), (.103, .112, .110), H, 14, part=2); T.ball((0, .235, 1.545), (.062, .052, .078), H, 10, part=2)
    r = np.random.default_rng(5)
    for i in range(46): a = r.uniform(0, 6.3); q = np.array([.095 * math.cos(a), .125 + .10 * math.sin(a), 1.66 + r.uniform(-.05, .07)]); d = np.array([math.cos(a), math.sin(a) - .5, -.8]); T.tube([q, q + d * .035, q + d * .07 + (0, 0, -.02)], [.022, .018, .004], None, X, 5, part=2)                                    # curls
    T.tube([(-.20, .09, 1.39), (-.33, .20, 1.22), (-.35, .30, 1.13)], [.060, .052, .046], None, X, 9, part=1); T.tube([(-.35, .30, 1.13), (-.31, .52, 1.20), (-.29, .60, 1.25)], [.044, .033, .030], None, X, 8, part=0); [T.tube([(-.29 + .022 * j, .60, 1.25), (-.29 + .035 * j, .68, 1.30), (-.29 + .04 * j, .73, 1.33)], [.012, .010, .006], None, X, 5, part=0) for j in (-1.5, -.5, .5, 1.5)]      # his left hand keeps them off
    t = np.linspace(0, 1, 9); T.tube(np.stack([.02 + .03 * np.sin(5 * t), -.02 - .16 * t - .62 * t ** 2.4, 1.47 - 1.40 * t ** 1.05], 1), np.array([.10, .24, .275, .29, .31, .35, .40, .45, .47]), np.array([.07, .115, .12, .12, .13, .15, .17, .17, .10]), X, 44, fold=[0, .04, .07, .10, .13, .16, .20, .24, .26], k=9, ph=1.3, twist=.05, part=1); return T


def sword_arm():
    T = Tubes(); X = (1, 0, 0); T.tube([(0, 0, 0), (.06, .17, -.10), (.04, .28, -.16)], [.062, .055, .046], None, X, 10, part=1); T.tube([(.04, .28, -.16), (-.02, .45, -.17), (-.06, .54, -.17)], [.044, .034, .030], None, X, 9, part=0); T.ball((-.07, .575, -.17), (.045, .05, .04), n=9, part=0)
    d = _u(np.array([-.28, .96, 0])); p = np.array([-.075, .575, -.165]); q = np.array([d[1], -d[0], 0]); T.tube([p - d * .09, p - d * .075, p + d * .05], [.030, .017, .017], None, X, 8, part=2); T.tube([p + d * .055 - q * .10, p + d * .055 + q * .10], .016, None, d, 7, part=4); T.tube([p + d * .06, p + d * .30, p + d * .55, p + d * .72, p + d * .82], [.040, .036, .044, .030, .002], [.006, .006, .006, .005, .001], q, 8, part=4); return T


def portico(w=7.4, depth=6.5, rows=.30):
    """Front of Circe's house: two columns, a stone step, a roof of round tiles rising towards +y. Origin at the middle of the eave line. Three meshes: tiles, stone, wood."""
    r = np.random.default_rng(4); A, S, W = Tubes(), Tubes(), Tubes(); n = int(2 * w / rows)
    for i in range(n):
        x = -w + (i + .5) * rows
        for j in range(int(depth / .52)): y = j * .52 + r.normal(0, .012); q = x + r.normal(0, .010); A.tube([(q, y - .03, 3.42 + .34 * y + .045), (q, y + .56, 3.42 + .34 * (y + .56))], [.105, .085], [.075, .060], (1, 0, 0), 7, tone=r.random()); A.tube([(q + rows / 2, y - .05, 3.36 + .34 * y), (q + rows / 2, y + .56, 3.36 + .34 * (y + .56))], [.12, .12], [.025, .025], (1, 0, 0), 6, tone=r.random())
    for x in (-5.6, -2.0, 2.0, 5.6): S.tube([(x, .55, 0), (x, .55, .16), (x, .55, .18), (x, .55, 3.0), (x, .55, 3.05), (x, .55, 3.2)], [.42, .42, .27, .33, .46, .46], None, (1, 0, 0), 18)
    W.tube([(-w, .5, 3.28), (w, .5, 3.28)], .16, .14, (0, 1, 0), 6); [W.tube([(-w + .1 + i * .6, -.18, 3.30), (-w + .1 + i * .6, 1.4, 3.80)], .055, None, (1, 0, 0), 6) for i in range(int(2 * w / .6))]; return A, S, W


def dead_ship(seed):
    """An old hull on the sand, bow to +y, keel at z = 0: a comb of ribs on a long keel, posts, what is left of her sides, floor and mast. Reads as a ship from 90 m."""
    r = np.random.default_rng(seed * 13 + 1); T = Tubes(); L = 13.0; hb = lambda y: 3.05 * np.maximum(1 - np.abs(y / 13.8) ** 2.3, .02) ** .8; X = (1, 0, 0); gone = r.uniform(-8, 8), (r.uniform(1.2, 2.2) if seed % 3 == 0 else -9)      # a stretch where nothing stands any more
    side = lambda s, y, u: np.stack(np.broadcast_arrays(s * hb(y) * np.sin(np.minimum(u, 1.0) * 1.45) / .993, y, .05 + .22 * u + 1.45 * u ** 2.6), -1); th = np.linspace(0, 1, 9); y = np.linspace(-L, L, 30); T.tube(np.stack([.05 * np.sin(y * .5), y, .10 + .55 * np.abs(y / 14) ** 6], 1), .23, .20, X, 7)
    T.tube([(0, -12.8, .3), (.1, -14.2, 1.1), (.2, -15.0, 2.0), (.1, -14.9, 2.9)], [.26, .24, .20, .10], None, X, 7); T.tube([(0, 12.8, .3), (0, 14.1, .9), (-.1, 14.9, 1.5)], [.26, .24, .13], None, X, 7)
    top = {s: np.clip(.86 + .30 * noise(np.linspace(-L, L, 26), 0 * np.arange(26) + 9 * s, 9, seed + 5, 3), .42, 1.04) for s in (-1, 1)}
    for i, q in enumerate(np.linspace(-11.9, 11.9, 17)):
        for s in (-1, 1):
            if abs(q - gone[0]) < gone[1] or r.random() < .07: continue
            e = top[s][int(i * 25 / 16)] * r.uniform(.88, 1.05); v = side(s, q + r.normal(0, .05), th * e); v[:, 1] += r.normal(0, .16) * th * 1.5; T.tube(v, np.linspace(.23, .13, 9), None, (0, 1, 0), 6)
    for s in (-1, 1):
        for u, keep in ((.07, .95), (.13, .95), (.19, .93), (.25, .92), (.31, .90), (.37, .85), (.43, .78), (.49, .66), (.55, .5), (.62, .3), (.94, .80), (1.0, .65)):
            for a in np.arange(-12, 11, 3.8):
                if r.random() > keep or abs(a + 2 - gone[0]) < gone[1] + 1.5: continue
                q = np.linspace(a, min(a + r.uniform(3, 5.2), 12), 8)
                if u > .5 and min(top[s][int((q[0] + 13) / 26 * 25)], top[s][int((q[-1] + 13) / 26 * 25)]) < u - .06: continue
                T.tube(side(s, q, u) + (0, 0, .03), .16, .045, (np.cos(u * 1.4) * s, 0, np.sin(u * 1.4)), 6)
    m = r.uniform(-.35, .35); a = np.array([(-1.6 * np.sign(m + .01), -7.5, .45), (0, -.5, 1.55), (2.9 * np.sign(m + .01), 6.5 + 2 * m, 1.35)]); T.tube(a, [.19, .17, .10], None, X, 8); T.tube([(-4.4, 2.6 + 3 * m, .30), (.2, 1.0, 1.75), (3.6, -.2 - m, .8)], [.06, .11, .05], None, (0, 1, 0), 7)
    for _ in range(14): p = np.array([r.uniform(-5.2, 5.2), r.uniform(-13, 13), .06]); d = r.normal(0, 1, 2) * (.9, 1.6); T.tube([p, p + (*d, .02)], .13, .035, X, 5)
    return T


def wreck_mat(K):
    m = K.Mat('dead ships'); p = m.world(); n = m.noise(p, .9, 7, .68); c = m.mix(m.ramp(n, .40, .62), (.050, .040, .028), (.030, .050, .022)); c = m.mix(m.ramp(m.noise(p, 3.1, 5, .7), .58, .72), c, (.12, .12, .085)); m.bump(m.noise(p, 5, 6, .7), .8, .06); return m.done(c, .95)
