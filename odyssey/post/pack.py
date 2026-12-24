"""Shrink the precomputed layers so they can travel: volumes f32 -> half EXR (DWAA), embers PNG -> JPEG 4:4:4.

blender --background --python pack.py -- WORK OUT
"""
import os, sys
import numpy as np
import OpenImageIO as oiio

work, out = sys.argv[sys.argv.index('--') + 1:]
for d in ('vol', 'embers'):
    os.makedirs(f'{out}/{d}', exist_ok=True)


def write(p, a, s):
    o = oiio.ImageOutput.create(p)
    if not o.open(p, s) or not o.write_image(np.ascontiguousarray(a)) or not o.close():
        raise RuntimeError(o.geterror())


for n in sorted(os.listdir(f'{work}/vol')):
    if not n.endswith('.f32'): continue
    v = np.fromfile(f'{work}/vol/{n}', np.float32).reshape(720, 1280, 4)
    s = oiio.ImageSpec(1280, 720, 4, 'half'); s.channelnames = ('R', 'G', 'B', 'Y'); s.alpha_channel = -1; s.attribute('compression', 'dwaa:45')
    write(f'{out}/vol/{n[:-4]}.exr', v, s)
for n in sorted(os.listdir(f'{work}/embers')):
    if not n.endswith('.png'): continue
    f = oiio.ImageInput.open(f'{work}/embers/{n}'); a = f.read_image(0, 0, 0, 3, oiio.UINT8); f.close()
    s = oiio.ImageSpec(a.shape[1], a.shape[0], 3, 'uint8'); s.attribute('Compression', 'jpeg:92'); s.attribute('jpeg:subsampling', '4:4:4')
    write(f'{out}/embers/{n[:-4]}.jpg', a, s)
print('PACKED', sum(os.path.getsize(f'{out}/{d}/{n}') for d in ('vol', 'embers') for n in os.listdir(f'{out}/{d}')) // 10 ** 6, 'MB')
