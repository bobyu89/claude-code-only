"""Strings frame folders and one soundtrack together into an MP4 with Blender's own encoder. Every folder holds 0000.png, 0001.png ...

    blender --background --factory-startup --python join.py -- odyssey_60s.mp4 --wav score.wav SEG1/final SEG2/final ... SEG6/final
    --frames a:b takes only these frames of each folder;  --count 240 insists on that many per folder
"""
import argparse, os, sys
import bpy
import OpenImageIO as oiio

ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('dirs', nargs='+'); ap.add_argument('--wav'); ap.add_argument('--fps', type=int, default=24); ap.add_argument('--frames'); ap.add_argument('--count', type=int)
A = ap.parse_args(sys.argv[sys.argv.index('--') + 1:]); out = os.path.abspath(A.out); part = f'{out[:-4]}_part.mp4'
a, b = map(int, A.frames.split(':')) if A.frames else (0, 10 ** 6); parts, size = [], None
for d in map(os.path.abspath, A.dirs):
    n = sorted(q for q in os.listdir(d) if q.endswith('.png') and q[:-4].isdigit() and a <= int(q[:-4]) < b); f = [int(q[:-4]) for q in n]
    if not n: sys.exit(f'no frames in {d}')
    if f != list(range(f[0], f[0] + len(f))) or (A.count and len(f) != A.count) or (not A.frames and f[0]): sys.exit(f'{d}: frames are missing ({len(f)} found, {f[0]} to {f[-1]})')
    s = oiio.ImageInput.open(os.path.join(d, n[0])).spec(); size = size or (s.width, s.height)
    if size != (s.width, s.height): sys.exit(f'{d}: {s.width}x{s.height}, but the first folder is {size[0]}x{size[1]}')
    parts.append((d, n))
bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene; R = S.render
R.resolution_x, R.resolution_y, R.resolution_percentage, R.fps = *size, 100, A.fps; S.frame_start, S.frame_end = 1, sum(len(n) for _, n in parts)
S.display_settings.display_device = 'sRGB'; S.view_settings.view_transform = 'Standard'; S.view_settings.look = 'None'; S.sequencer_colorspace_settings.name = 'sRGB'
strips = S.sequence_editor_create().strips; at = 1
for k, (d, n) in enumerate(parts):
    im = strips.new_image(f'part {k + 1}', os.path.join(d, n[0]), 1, at); [im.elements.append(q) for q in n[1:]]; im.colorspace_settings.name = 'sRGB'; im.frame_final_duration = len(n); at += len(n)
if A.wav: strips.new_sound('score', os.path.abspath(A.wav), 2, 1)
R.use_sequencer = True
if hasattr(R.image_settings, 'media_type'): R.image_settings.media_type = 'VIDEO'
R.image_settings.file_format = 'FFMPEG'; f = R.ffmpeg
f.format, f.codec, f.constant_rate_factor, f.ffmpeg_preset, f.gopsize = 'MPEG4', 'H264', 'PERC_LOSSLESS', 'GOOD', A.fps
if A.wav: f.audio_codec, f.audio_bitrate, f.audio_mixrate, f.audio_channels = 'AAC', 256, 48000, 'STEREO'
R.filepath, R.use_file_extension = part, False; bpy.ops.render.render(animation=True); os.replace(part, out)
print(f'JOINED {len(parts)} parts, {S.frame_end} frames, {out} {os.path.getsize(out) / 1e6:.1f} MB', flush=True)
