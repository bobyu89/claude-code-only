"""Precomputes volumes and sparks of a segment in small batches and packs them (half EXR, JPEG), ready for run.py.

    blender --background --python pack.py -- SEGMENT WORK --fire DIR --volume BIN [--node MODULES] [--shrink 1] [--tag z] [--ids ...]
Depth comes from the finished pictures of --tag or from WORK/beauty. Uncompressed data exists only for the batch being worked on.
"""
import argparse, json, math, os, subprocess, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'post')]
import numpy as np
import OpenImageIO as oiio
import cam, seg
from compose import pixels, resize

SHAPES = dict(ball=0, slab=1, mist=2, ring=3, crown=4, column=5, storm=6); FIRE = (1.0, .36, .085)


def scene(M, i, heat, w, h):
    """Text for volume.cpp: everything in the air for picture i. The dicts of volumes() are explained in TOOLKIT.md."""
    n, f = cam.split(i); t = f / cam.FPS; v = M.CUT.view(i); R = cam.matrix(v); B = cam.bolts(M, n); V = M.volumes(n, t) or {}; T = lambda *a: ' '.join(f'{x:.6g}' for q in a for x in np.atleast_1d(q)); out = []
    out.append('cam ' + T(v[:3], R[:, 0], R[:, 1], R[:, 2], v[5], cam.SENSOR, w, h)); fl = cam.flash(B, t); out.append('sky ' + T(np.array(V.get('sky', (.010, .013, .019))) * (1 + 2.5 * fl)))
    s = dict(az=80, el=38, color=(.040, .052, .072), **{}) | (V.get('sun') or {}); a, e = math.radians(s['az']), math.radians(s['el']); out.append('sun ' + T((math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)), s['color']))
    if V.get('haze'): out.append('haze ' + T(*V['haze']))                                            # (density, height, colour)
    L = list(V.get('lights', ()))
    for q in V.get('fires', ()):
        k = q.get('k', 1.0); off = q.get('off', 0); g = heat[(f + off) % len(heat)]
        if k <= .004: continue
        r = math.radians(q.get('rot', 0)); out.append(f"fire {(f + off) % len(heat)} " + T((q['x'], q['y'], q['z'], q['size'], q.get('mir', 0), k, math.cos(r), math.sin(r), g, q.get('soot', 1))))
        L.append(dict(at=(q['x'], q['y'] + q['size'] * .1, q['z'] + q['size'] * .15), color=np.array(FIRE) * k * g, radius=q['size']))
    for b in B:                                                                                # lightning lights the air along its path
        if b.level(t) > .02: L += [dict(at=np.array(b.p0) * (1 - u) + np.array(b.p1) * u, color=np.array((.72, .84, 1.0)) * b.level(t) * 1.6, radius=70) for u in (.15, .5, .85)]
    for q in L: out.append('light ' + T(q['at'], q['color'], q['radius']))
    for q in V.get('puffs', ()):
        d = q['density']
        if d <= 1e-5: continue
        w_ = q.get('swirl', (0, 0)); out.append(f"puff {SHAPES[q['shape']]} " + T(q['at'], q['size'], math.radians(q.get('yaw', 0)), d, q.get('scale', 40), q.get('cover', (.05, .5)), np.array(q.get('drift', (0, 0, 0))) * t + q.get('seed', 0) * 17.3,
                                                                              q.get('color', (1, 1, 1)), q.get('glow', (0, 0, 0)), w_, q.get('soft', .3), q.get('shade', 1.0)))
    return '\n'.join(out) + '\n'


def write(p, a, names=None, **at):
    s = oiio.ImageSpec(a.shape[1], a.shape[0], a.shape[2], 'half' if names else 'uint8')
    if names: s.channelnames = names; s.alpha_channel = -1
    for k, v in at.items(): s.attribute(k.replace('_', ':'), v)
    tmp = p[:-4] + '_tmp' + p[-4:]; o = oiio.ImageOutput.create(tmp)
    if not o.open(tmp, s) or not o.write_image(np.ascontiguousarray(a)) or not o.close(): raise RuntimeError(o.geterror())
    os.replace(tmp, p)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('segment'); ap.add_argument('work'); ap.add_argument('--fire', required=True); ap.add_argument('--volume', required=True); ap.add_argument('--node')
    ap.add_argument('--shrink', default='1'); ap.add_argument('--tag', default='z'); ap.add_argument('--ids'); ap.add_argument('--batch', type=int, default=24); A = ap.parse_args(seg.argv())
    M = seg.load(A.segment); C = M.CUT; W = os.path.abspath(A.work); ids = [int(q) for q in A.ids.split(',')] if A.ids else C.ids(); heat = np.loadtxt(f'{A.fire}/heat.txt'); heat = heat / heat.mean(); here = os.path.dirname(os.path.abspath(__file__))
    want = [(d, e) for d, e, on in (('vol', '.exr', M.volumes), ('sparks', '.jpg', M.sparks and A.node)) if on]; todo = [i for i in ids if any(not os.path.exists(f'{W}/{d}/{i:04d}{e}') for d, e in want)]
    for d in ('vol', 'sparks', 'depth'): os.makedirs(f'{W}/{d}', exist_ok=True)
    for k in range(0, len(todo), A.batch):
        part, junk, pics = todo[k:k + A.batch], [], []
        for i in part:
            p = next((q for q in (f'{W}/{A.tag}/{i:04d}.exr', f'{W}/beauty/{i:04d}.exr') if os.path.exists(q)), None)
            if not p: sys.exit(f'no depth for picture {i}: run the depth pass first')
            z = next(v for n, v in pixels(p).items() if 'epth' in n); z = np.nan_to_num(z, nan=1e6, posinf=1e6).astype(np.float32); h, w = z.shape; b = f'{i:04d}'; z.tofile(f'{W}/depth/{b}.f32'); junk.append(f'{W}/depth/{b}.f32')
            if M.volumes: open(f'{W}/vol/{b}.txt', 'w').write(scene(M, i, heat, w, h)); junk += [f'{W}/vol/{b}.txt', f'{W}/vol/{b}.f32']
            y, x = (np.arange(180) * h // 180 + h // 360), (np.arange(320) * w // 320 + w // 640); z[np.ix_(y, x)].tofile(f'{W}/sparks/{b}.depth'); junk += [f'{W}/sparks/{b}.depth', f'{W}/sparks/{b}.png']
            n, f = cam.split(i); v = C.view(i); m = lambda q: np.concatenate([(cam.matrix(v) * (1 - abs(q)) + cam.matrix(C.view(i + int(np.sign(q)))) * abs(q)).T.ravel(), v[:3] * (1 - abs(q)) + C.view(i + int(np.sign(q)))[:3] * abs(q)]).tolist()
            pics.append(dict(id=b, shot=n, t=f / cam.FPS, file=1, vfov=math.degrees(2 * math.atan(cam.SENSOR * cam.H / cam.W / 2 / v[5])), m0=m(-.21), m1=m(.21)))
        if M.volumes:
            subprocess.run([A.volume, A.fire, W, A.shrink, *(p['id'] for p in pics)], check=True)
            for p in pics:
                s = int(A.shrink); v = np.fromfile(f"{W}/vol/{p['id']}.f32", np.float32).reshape(h // s, w // s, 4); write(f"{W}/vol/{p['id']}.exr", v, ('R', 'G', 'B', 'Y'), compression='dwaa:45')
        if M.sparks and A.node:
            json.dump(dict(w=1280, h=720, fps=cam.FPS, emitters=M.sparks(), pictures=pics), open(f'{W}/sparks/job.json', 'w'), default=float); junk.append(f'{W}/sparks/job.json')
            subprocess.run(['node', f'{here}/capture.mjs', W, os.path.abspath(A.node)], check=True)
            for p in pics:
                f = oiio.ImageInput.open(f"{W}/sparks/{p['id']}.png"); a = f.read_image(0, 0, 0, 3, oiio.UINT8); f.close(); write(f"{W}/sparks/{p['id']}.jpg", a, Compression='jpeg:92', jpeg_subsampling='4:4:4')
        for q in junk:
            if os.path.exists(q): os.remove(q)
        print(f'PACK {min(k + A.batch, len(todo))}/{len(todo)}', flush=True)
