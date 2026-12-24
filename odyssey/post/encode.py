"""PNG frames + WAV -> H.264 MP4 with Blender's own encoder.    blender --background --python encode.py -- FRAMES_DIR WAV OUT.mp4 FPS"""
import os, sys
import bpy
import OpenImageIO as oiio

src, wav, out, fps = sys.argv[sys.argv.index('--') + 1:]
src, wav, out = map(os.path.abspath, (src, wav, out))
names = sorted(n for n in os.listdir(src) if n.endswith('.png') and '_tmp' not in n)
bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene
sp = oiio.ImageInput.open(os.path.join(src, names[0])).spec()
S.render.resolution_x, S.render.resolution_y, S.render.resolution_percentage, S.render.fps = sp.width, sp.height, 100, int(fps)
S.frame_start, S.frame_end = 1, len(names)
S.display_settings.display_device = 'sRGB'; S.view_settings.view_transform = 'Standard'; S.view_settings.look = 'None'
S.sequencer_colorspace_settings.name = 'sRGB'
ed = S.sequence_editor_create(); strips = ed.strips
im = strips.new_image('film', os.path.join(src, names[0]), 1, 1)
for n in names[1:]:
    im.elements.append(n)
im.colorspace_settings.name = 'sRGB'
im.frame_final_duration = len(names)
strips.new_sound('score', wav, 2, 1)
R = S.render; R.use_sequencer = True
if hasattr(R.image_settings, 'media_type'): R.image_settings.media_type = 'VIDEO'
R.image_settings.file_format = 'FFMPEG'
f = R.ffmpeg
f.format, f.codec, f.constant_rate_factor, f.ffmpeg_preset, f.gopsize = 'MPEG4', 'H264', 'PERC_LOSSLESS', 'GOOD', int(fps)
f.audio_codec, f.audio_bitrate, f.audio_mixrate, f.audio_channels = 'AAC', 256, 48000, 'STEREO'
R.filepath, R.use_file_extension = out, False
bpy.ops.render.render(animation=True)
print(f'ENCODED {out} {os.path.getsize(out) / 1e6:.1f} MB', flush=True)
