"""Picks the graphics card for Cycles: NVIDIA (OptiX, else CUDA), AMD (HIP), Intel (oneAPI), Apple (Metal). Nothing to install but the card's own driver."""
import re
import bpy

KINDS = ('OPTIX', 'CUDA', 'HIP', 'ONEAPI', 'METAL')
BUILT_IN = re.compile(r'(Radeon(\(TM\))? Graphics|UHD Graphics.*|Iris.*|HD Graphics.*)$')          # graphics inside the processor: slow, and would hold a real card back


def choose(found):
    """found: {kind: [(name, driver is new enough)]} -> (kind, names to use), or (None, [])."""
    usable = {k: [n for n, ok in found.get(k, []) if ok] for k in KINDS}
    for good in (lambda n: not BUILT_IN.search(n), lambda n: True):
        for k in KINDS:
            names = [n for n in usable[k] if good(n)]
            if names: return k, names
    return None, []


def setup(cy, want='auto'):
    """Sets the scene's Cycles settings to the card and says so. want: auto = processor if there is no card, gpu = stop if there is none, cpu = never look."""
    cy.device = 'CPU'
    if want == 'cpu': print('DEVICE processor (asked for)', flush=True); return False
    p = bpy.context.preferences.addons['cycles'].preferences; found = {}
    for k in KINDS:
        try: p.compute_device_type = k; found[k] = [(d.name, d.meets_driver_requirement) for d in p.get_devices_for_type(k) if d.type == k]
        except TypeError: pass                                                                       # this Blender has no such kind
    kind, names = choose(found); old = sorted({n for v in found.values() for n, ok in v if not ok})
    if old: print(f'DEVICE the driver is too old for Blender: {", ".join(old)}. Install the newest one from the maker of the card.', flush=True)
    if not kind:
        if want == 'gpu': raise SystemExit('DEVICE no usable graphics card found')
        p.compute_device_type = 'NONE'; print('DEVICE NO GRAPHICS CARD FOUND, the processor does the work (slower)', flush=True); return False
    p.compute_device_type = kind
    for d in p.get_devices_for_type(kind): d.use = d.type == kind and d.name in names
    if not p.has_active_device(): raise SystemExit(f'DEVICE {names} was found but cannot be switched on')
    cy.device = 'GPU'; cy.denoising_use_gpu = True; print(f'DEVICE graphics card: {", ".join(names)} ({kind}). The first picture takes longer.', flush=True); return True


def check(path):
    """A card that runs out of memory can leave an empty picture: refuse it."""
    import numpy as np, OpenImageIO as oiio
    f = oiio.ImageInput.open(path); s = f.spec(); c = [k for k, n in enumerate(s.channelnames) if re.search(r'Combined\.[RGB]$', n)]
    a = f.read_image(0, 0, 0, s.nchannels, oiio.FLOAT); f.close()
    if len(c) != 3: raise RuntimeError(f'{path}: unexpected channels {s.channelnames}')
    a = np.asarray(a).reshape(s.height, s.width, -1)[..., c]
    if not np.isfinite(a).all() or a.max() <= 0: raise RuntimeError(f'{path}: the picture is empty or damaged')
