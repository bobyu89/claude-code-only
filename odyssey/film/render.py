"""Builds a segment and renders its pictures (Cycles, on the graphics card if there is one).

    blender --background --factory-startup --python render.py -- SEGMENT WORK ASSETS [--ids 12,1130] [--spp 12] [--scale 100] [--tag beauty] [--device auto|gpu|cpu]
--spp 1 --tag z is the depth pass for the volumes. Finished pictures are skipped; files appear only when complete.
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
from mathutils import Matrix
import cam, device, kit as K, seg

ap = argparse.ArgumentParser()
ap.add_argument('segment'); ap.add_argument('work'); ap.add_argument('assets'); ap.add_argument('--ids'); ap.add_argument('--spp', type=int, default=12); ap.add_argument('--scale', type=int, default=100)
ap.add_argument('--tag', default='beauty'); ap.add_argument('--thr', type=float, default=.07); ap.add_argument('--save'); ap.add_argument('--device', default='auto', choices=('auto', 'gpu', 'cpu')); ap.add_argument('--skip', default='-', help='also skip pictures that exist under this tag')
A = ap.parse_args(seg.argv()); M = seg.load(A.segment); C = M.CUT
OUT = lambda i: f'{A.work}/{A.tag}/{i:04d}.exr'
ids = [int(q) for q in A.ids.split(',')] if A.ids else sorted(C.ids(), key=lambda i: (next(k for k, s in enumerate((8, 4, 2, 1)) if i % s == 0), i))      # coarse to fine
ids = [i for i in ids if not os.path.exists(OUT(i)) and not os.path.exists(f'{A.work}/{A.skip}/{i:04d}.exr')]
if not ids and not A.save: sys.exit(0)

os.makedirs(f'{A.work}/{A.tag}', exist_ok=True)
t0 = time.time(); K.start(A.work, A.assets, A.tag, A.scale <= 50); pose = M.build(K); S = K.S
cd = bpy.data.cameras.new('cam'); cd.sensor_width, cd.clip_start, cd.clip_end = cam.SENSOR, .5, 30000; co = K.obj('cam', cd, S.collection); S.camera = co
S.render.engine = 'CYCLES'; cy = S.cycles; GPU = device.setup(cy, 'cpu' if A.spp == 1 else A.device)
cy.samples, cy.use_adaptive_sampling, cy.adaptive_threshold, cy.adaptive_min_samples = A.spp, True, A.thr, min(7, A.spp)
cy.use_denoising, cy.denoiser, cy.denoising_input_passes, cy.denoising_prefilter = True, 'OPENIMAGEDENOISE', 'RGB_ALBEDO_NORMAL', 'FAST'
cy.max_bounces, cy.diffuse_bounces, cy.glossy_bounces, cy.transmission_bounces, cy.transparent_max_bounces = 3, 1, 2, 1, 4
cy.caustics_reflective = cy.caustics_refractive = False; cy.sample_clamp_indirect, cy.sample_clamp_direct, cy.use_light_tree = 3.0, 12.0, True
if A.spp == 1:                                        # depth only: no textures, no light
    cy.use_denoising = cy.use_adaptive_sampling = False; cy.max_bounces = 0; S.view_layers[0].material_override = K.plain('grey', (.5, .5, .5), 1)
R = S.render; R.use_persistent_data = True; R.resolution_x, R.resolution_y, R.resolution_percentage = cam.W, cam.H, A.scale
S.view_settings.view_transform = 'Raw' if 'Raw' in [i.name for i in bpy.types.ColorManagedViewSettings.bl_rna.properties['view_transform'].enum_items] else 'Standard'
S.view_layers[0].use_pass_z = True; im = R.image_settings
if hasattr(im, 'media_type'): im.media_type = 'MULTI_LAYER_IMAGE'
im.file_format, im.color_depth, im.exr_codec = 'OPEN_EXR_MULTILAYER', '16', 'ZIP'


def show(i):
    n, f = cam.split(i); t = f / cam.FPS; v = C.view(i); m = cam.matrix(v)
    for c in K.SHOT: c.hide_render = not K.on(c, n)
    S.world = K.WORLDS.get(n) or K.WORLDS.get(None)
    co.matrix_world = Matrix([[*m[k], v[k]] for k in range(3)] + [[0, 0, 0, 1]]); cd.lens = v[5]
    for u in K.UPDATE:
        if K.on(u.c, n): u.update(t, v)
    if pose: pose(n, t)


print(f'scene: {len(bpy.data.objects)} objects in {time.time() - t0:.0f}s, {len(ids)} pictures to go', flush=True)
try:
    for i in ids or C.ids()[:1]:
        t0 = time.time(); show(i); t1 = time.time()
        if A.save: bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(A.save), compress=True); break
        tmp = f'{A.work}/{A.tag}/{i:04d}_tmp{os.getpid()}.exr'; R.filepath = tmp; bpy.ops.render.render(write_still=True); GPU and device.check(tmp); os.replace(tmp, OUT(i))
        print(f'FRAME {i} pose {t1 - t0:.1f}s render {time.time() - t1:.1f}s', flush=True)
finally:
    for u in K.UPDATE: getattr(u, 'close', lambda: 0)()
