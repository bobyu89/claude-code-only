# Toolkit for segments 2 to 6

A segment is one module, `film/segN.py`. `demo.py` is a complete example in under 60 lines: copy it. World: metres, Z up, sea at 0, picture-up is +Y at yaw 0,
pitch 0 looks straight down. Times are seconds from the start of the segment. A picture's id is `1000 * shot + frame`; film frames are plain numbers.

## The module

It is imported by every stage (also outside Blender), so at the top import only `math`, `numpy`, `cam`, `land`, `water`. Use `bpy` only inside `build`.

| Name | Needed | Meaning |
|---|---|---|
| `SHOTS` | yes | list of `cam.Shot(t0, t1, keys, ease=9, shake, sway)`. Shots that overlap in time dissolve, otherwise hard cut. Film frames before or between shots are black at composite time, for `overlay` to fill |
| `build(K)` | yes | makes the scene with `kit` (= `K`), returns `pose(shot, t)` or `None`; `pose` moves whatever the kit does not move itself |
| `volumes(shot, t)` | | dict of everything in the air, see below |
| `sparks()` | | list of particle emitters |
| `BOLTS` | | `cam.Bolt(t, top, bottom, shot=None)`: drawn, lights clouds, volumes and picture. A lamp on the scene is yours to add in `pose` with `cam.flash(BOLTS, t)` |
| `GRADE`, `GRADES = {shot: {...}}` | | changes to `post.GRADE`; each value a number or a function of t |
| `FADES` | | `(t0, t1, from, to[, colour])`: 1 = picture, 0 = colour |
| `overlay(img, t)` | | last word on the finished float picture, 0..1 display values: title, or a picture from elsewhere. 1920x1080, but 960x540 in a preview, so take sizes from `img.shape`. The module's `WORK` holds the work folder by then; keep files for it there |
| `TEXTURES`, `SKIES` | | extra Poly Haven names to fetch |

Everything must be a function of time only: frames are rendered in any order, in several runs. No random numbers in `pose` without a fixed seed.

## Commands

    ./make.sh N BLENDER            # compiler and Node.js: depth pass, volumes, sparks -> film/work/segN    (DRAFT=1 half size)
    blender --background --factory-startup --python run.py -- N [--preview] [--work DIR] [--assets DIR]      # Blender only -> MP4
    blender --background --factory-startup --python join.py -- odyssey_60s.mp4 --wav score.wav --count 240 SEG1/final work/seg2/final ...

Single pictures while designing (seconds each), then the composite of film frame 60:

    blender -b --factory-startup --python render.py -- N WORK ASSETS --ids 60 --spp 4 --scale 50 --tag look
    blender -b --factory-startup --python post.py -- N WORK look WORK/look_png 60

Use a **new `--tag` after every change of the scene**: finished pictures are never redone. The same holds for `vol/`, `sparks/` and `z/`: after a change of camera
or geometry delete them. Composites are redone by themselves when a picture, volume or the module is newer. `heat.txt` and `dolphin.png` must be in WORK (make.sh puts them there).
Preview and full quality share `vol/`; half-size volumes look soft, so use another `--work` for drafts.

## Building blocks

**cam** `aim(t, point, distance, pitch, yaw, lens=26)` makes a key centred on a point. `Shot(shake=[(t, metres)])` for hits.
`Track([(t, x, y), ...])` or `Track(run=(x, y, yaw, speed), s_=scale, gone=t_lost, phase=.., dyaw=f)` is a ship's course: give the same object to `Sea(tracks=)` and `K.ship`.
The bow points where the ship moves; `yaw=degrees or f(t)` overrides that for a ship thrown back, adrift or turning on the spot.

**land** `island(x, y, radius, seed, beach=0..1, cliff=m, hills=[(x, y, height, radius)], coast=f(X, Y))`, or `Land((x0, y0, x1, y1), coast, res=1, ...)` with
`coast(X, Y) > 0` on land and `shape(X, Y, D, z)` for the last word on height. `.scatter_rocks(n)`, `.add_rock(x, y, r)`, `.ground(x, y)`. Surf and shallow colour follow by themselves from `Sea(lands=[...])`.

**water** `Sea(rms, wdir, caps, tracks, lands, vortex, splashes, calm, extra)`. rms .05 mirror, .2 fair, .46 breeze, .9 storm; `calm(X, Y, t)` 0..1 scales the waves locally;
`extra(X, Y, t) -> (height, foam)` adds anything. `Splash(x, y, t, size)`; `Vortex(x, y, R, depth, spin, arms, gain=f(t))`. `sea.height(x, y, t)` floats things.

**kit**
- `K.coll(name, shot=None)`: every object lives in a collection; give shot numbers and it is hidden, and not updated, in the others.
- `K.sky(hdr, strength, tint, turn, shot)`, `K.sun(c, col, energy, az, el)`, `K.point(c, at, watts, spot=degrees, to=point)`, `K.fires(c, fires)`.
- `K.sea(c, SEA, deep, shallow, foam, rough, beyond)` (colours may be functions of t), `K.terrain(c, LAND, K.ground_mat(...))`, `K.scatter(c, LAND, meshes, n, shore, height, slope, density, gap)` with `K.trees()`, `K.houses()`, `K.people()` (figures are 1.5 x life size).
- `s = K.ship(c, TRACK, SEA, flag=True)`; `lamp=None` puts the stern fire out, `row=False` rests the oars; `s.heel`, `s.trim`, `s.sink` take functions of t; it vanishes at `track.gone`, `K.flotsam(c, SEA, x, y, t0)` takes over.
- `K.mesh(name, geo_mesh, ['rock', ...])`, `K.obj(name, mesh, c, at, rot, scale)`, `K.move(mesh, vertices)`; `K.MATS` lists the ready materials; `m = K.Mat(name)` builds a new one (`m.tex`, `m.noise`, `m.mix`, `m.ramp`, `m.bump`, `m.done`), `K.textured(name, texture, metres, tint)`, `K.plain`, `K.ember`; `K.soot(m, colour)` dirties.

**volumes** returns any of: `sun=dict(az, el, color)` (same direction as `K.sun`), `sky=(r, g, b)`, `haze=(density per m, height, colour)`, `lights=[dict(at, color, radius)]`,
`fires=[dict(x, y, z, size, off, k, mir, rot, soot)]` (size = width in metres, off = start in the 336-frame loop, k = strength), and `puffs` (fires and puffs together: at most 40 along one line of sight):

    dict(shape=, at=(x, y, z), size=(rx, ry, rz), density=per metre, scale=billow size in m, cover=(lo, hi), drift=(m/s), color=, glow=, swirl=(turn, twist), soft=, shade=, yaw=, seed=)

shapes: `slab` cloud sheet, `ball` smoke or cumulus, `mist` thin out upwards from `at`, `ring` shock or eye wall, `crown` splash column with fingers, `column` spout.
`cover`: lower numbers = more filled; (-.1, .4) is dense, (.1, .45) torn. density x thickness of 1 to 2 hides what is behind.

**sparks** `dict(kind='ember'|'spark'|'spray'|'mote'|'rain', at=, n=, spread=, t0=, t1=, speed=, wind=, shot=)`; `t0` starts a burst. Always give `shot` when the shots of a segment have
their own origins: without it an emitter is drawn in every shot.

**grade** `exposure tint saturation contrast shadows bloom vignette grain sharpen shutter`, `haze=(start, scale, most, colour)`, `sky=dict(az, width, cover, glow, ...)` paints a cloud bank
above the horizon (`post.bank`), `None` keeps the HDRI. Night here needs exposure 2 to 3, daylight with sun energy 4.5 about .55.

## Performance and traps

- Measured with the demo on 4 cores while segment 1 rendered as well: 1280x720 at 12 samples 41 to 55 s a picture, of which 2.4 s sea and movement; the preview (640x360 at 4 samples, composited to 960x540) 4 to 5 s.
  Depth pass 4 to 5 s, volumes and sparks about 3 s, composite 2 to 3 s a picture. Plan on three to four hours for 240 pictures, plus 25 minutes of make.sh.
- Share meshes (`scatter` does), change them with `K.move`, never rebuild them per frame.
- Big translucent volumes cost most in C++: `--shrink 2` in pack.py is four times faster and hardly visible in soft cloud.
- A new sea frame needs a new picture name; `K.sea` does that. If you animate your own image texture do the same: Cycles keeps pictures by name.
- Motion blur in `post` follows the camera only. Fast objects stay sharp; hide that with spray, or draw them stretched.
- Volumes are composited over the picture, so mist does not appear in reflections, and clouds cast no shadow. Put a dark, soft card in the scene if you need the shadow.
- Detailed water reaches about 5 camera heights + 150 m (`Sea(far=)`); beyond it lies a smooth strip up to the horizon. In a calm sea (rms .15) no step was visible under a low sun;
  `K.sea(beyond=(0, 3))` adds sparkle there. In wind it still shows: cover it with the grade's `haze`, mist or a cloud bank.
- Twelve ships with long wakes cost 4 to 5 s a frame in the sea; `Sea(trail=20)` (seconds of wake) is shorter work.
- Do not use `sys.exit` or files outside WORK in a module, and keep names ASCII.
