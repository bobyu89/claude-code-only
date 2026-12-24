# Film bible: The Odyssey from above, 60 seconds

Binding for whoever builds segments 2 to 6. It merges two independent designs; where they disagreed, the choice is made here.
**Status:** a plan. The camera keys were run through `film/cam.py` and the key subjects projected to pixels (section 4), and the title was test-rendered. Nothing else here has been rendered. "est." marks a guess.
`film/` was still being written when this was written. If a call named here differs from `TOOLKIT.md` or the code, the code wins on syntax and this file wins on picture.

## 1. The film in five rules

1. **Count the ships from the sky.** 12, 12, 12, then 11 lost in under three seconds, 1, 0, home. The rowing drum is the counter. No on-screen numbers.
2. **Every peril is a circle.** Flower of ships, eye, storm, ring of cliffs, stone court, pit, ring of bones, whirlpool, star of lightning, island, and last the home harbour: the same ring that killed the fleet, now open to the sunrise.
3. **From above, a shadow is the profile.** Troy taught this with the horse. Giants, pigs, Scylla's first warning and the last embrace arrive as shadows. A shadow needs a pale floor (shoal, paving, sand, foam); it is invisible on deep dark water.
4. **The flagship is the anchor.** While he has a ship, it is on screen at the 30 s and 40 s joins and in the frames named below.
5. **One image per beat.** Shrink the frame to 160 x 90 and look for one second. If a fresh viewer cannot name the peril, simplify; never add.

### Chosen, and cut

| Beat | Kept | Cut, and why |
|---|---|---|
| Lotus | Fleet moored as a flower | Beach full of sleeping men, petals turning into sheep: slow to read |
| Cyclops | Wooded "hill" opens an eye; then a giant's shadow on a lagoon | A 60 m sculpted giant in full view: would look like a toy |
| Aeolus | Bag on deck, burst, home's fires, satellite storm | Hands and faces at 3 m: crew meshes are too crude |
| Laestrygonians | Shadow giants, 11 accelerating hits | Giants wading with spears: too small to read |
| Circe | Shadows turn to pigs before the men do | Wide establishing shot: no time |
| Underworld | Pit, then rise over thousands | Ghost fleet under water: the wrecks at the Sirens do that job for real |
| Sirens | Glass water, bone ring, 11 wrecks, winged shadows | Wing covering the lens: feather cards look false |
| Strait | Pull-back reveals the hole; strike; eruption into the lens | Opening drop from black cloud: weaker than the reveal |
| Zeus | View down the bolt, white star on black water | |
| Calypso | Island as sundial, 3 turns | 7 turns: flickers at 24 fps. Seven notes say "seven years" |
| Ithaca | Home harbour, two shadows become one, sunrise horizon, title | Rise to 950 m with five light beams (two terrain scales); a stranger's ship (spoils the count) |

## 2. Global rules

**Frame.** 24 fps, 240 frames per segment, local frames 0-239. Render 1280x720, Cycles CPU, 12 samples, denoised; output 1920x1080. Lens 26 mm, focal length 924 px. At height h straight above a surface the picture is 1.385 h wide and 0.78 h high; 1 m = 924 / h px. All pixel positions are at 1280x720, origin top left, centre (640, 360).
**World.** Metres, Z up, sea level 0, picture-up is +Y at yaw 0. Every shot has its own origin.
**Time.** Frame f is t = f / 24. In code: `Shot(f0/24, f1/24, [(f/24, x, y, z, pitch, yaw), ...], ease=E)`; f1 is exclusive.
**Camera language.** Straight down is the grammar. Pitch leaves 0 only in 3A (to see home), 4B (to see a crowd, not hoods) and 6C (the final horizon). A horizon is seen twice: at the end of segment 1 (storm) and at the end of the film (sunrise). No hand-held sway. Shake only on impacts, at most 0.5 m.
**Joins.** Segments join with **hard cuts**; no segment needs another's files (one exception: 2A uses the finished last frame of segment 1). Dissolves exist only inside a segment, as overlapping shots.

### Scale

| Thing | Size | Note |
|---|---|---|
| Ship | 28 m hull, 32.5 m over all, beam 4.1 m, mast 11.4 m, yard 11.8 m | `geo.ship` |
| Flagship | same, scale 1.16 (hull 32.5 m) | |
| Man | 1.75 m, drawn at x1.25 (2.2 m) in 4A, 6B, 6C and on decks | declared cheat; `K.people()` is x1.5, so scale it by .83 |
| Polyphemus | 55 m; face crop 14 x 10 m, eye sphere radius 1.6 m | |
| Laestrygonians | 22 m | |
| Scylla | necks 45 m long, 1.1 m radius | |
| Bag 2.5 m, pit 1.94 m, lotus blooms 0.5-0.9 m | enlarged | declared cheat |

### Ship identity

- Black hull, ochre trim, 44 oars. Fleet sails: red and cream stripes or plain cream. **Flagship:** cream sail, red side borders, red dolphin in a disc.
- A square sail seen from straight above is only a thin bar. In fleet shots under 12 degrees of pitch, rotate the sail 25 degrees about the yard so its foot blows forward and up.
- **Sail furled (4C, 5A):** the flagship carries a stern canopy, 3.4 x 3.4 m at 2.6 m above deck, cream with a 0.5 m red border and the dolphin. Same canopy in both segments: the viewer recognises the ship by it.
- Oar stroke 1.55 s, continuous over the whole film. For the flagship set `Track(phase=...)`: segment 2 = .452, 3 = .903, 4 = .355, 5 = .806.
- Stern fire basket lit in every dark shot (3A, 4C from f215, 5A, 5B); unlit in daylight (lotus, 2C, 3B).

### Exact count

| Shot | Alive | Visible in frame |
|---|---|---|
| 1 / 2A | 12 | 12 |
| 2A lotus | 12 | 12, all complete until f45 |
| 2B eye | 12 | 0 |
| 2C rock | 12 | 1 (flagship) + 3 sterns at the top right edge |
| 3A winds | 12 | 1 until f40, then 12 (f64-107) |
| 3B harbour | **12 to 1** | 12 until f139; one lost at each of f140, 149, 157, 164, 170, 175, 180, 184, 188, 192, 202; **1** from f202 |
| 4A, 4B | 1 | 0 (beached, out of frame) |
| 4C Sirens | 1 | 1 + eleven old wrecks on the sea bed (not counted) |
| 5A strait | 1 | 1 until f150 |
| 5B bolt | **1 to 0** | 1 until f198; 0 from f224 |
| 6 | 0 | 0, for good. No other ship anywhere |

### Colour script

Light direction is where the shadows **fall** in the picture.

| Shot | Key | Ground | Accent | Light |
|---|---|---|---|---|
| 1 end | dark | ink blue | sail red, lantern | moon, lightning |
| 2A lotus | high | emerald glass on pale sand | red, cream, rose, gold | sun el 40, shadows to upper right, warm (1, .90, .74) |
| 2B eye | very low | black, umber | ember orange | hearth and stake only |
| 2C rock | high, hard | milky turquoise | blue-grey shadow, sail red | sun el 33, shadows straight up, (1, .96, .90) |
| 3A winds | mid to low, grey | slate, silver | tan hide, three orange fires | overcast, el 25, shadows to the right |
| 3B harbour | high, chalky | bone limestone, pale jade | splintered timber | sun el 38, shadows straight up, white |
| 4A Circe | mid, rich | dark oak green | honey stone | sun el 26, shadows straight up, (1, .72, .42) |
| 4B dead | very low, saturation .4 | black earth | grey-blue dead, one red | cold top glow .02, one red pool lamp |
| 4C Sirens | highest of the film | white-green glass | bleached bone, meadow green | sun el 70, shadows up; dies f215-239 |
| 5A strait | low, one blade of sun | black-green water, white foam | sulphur light, wet black skin | sun el 45, shadows straight up |
| 5B bolt | black | black | white | the bolt; then a dying fire |
| 6A adrift | black | black, stars | none | star points |
| 6B Calypso | high | saturated blue, green island | one white dot | sun that circles, el 28 |
| 6C Ithaca | low rising to warm | mist grey, olive, stone | rose, gold | dawn, shadows straight **down** the picture |

**Grade.** `post.GRADE` defaults everywhere: grain .013, vignette .30, shutter .34, contrast .10, bloom 1. Per shot change only `exposure`, `tint`, `saturation` and `shadows`. Saturation: 1.10 as segment 1, 4B .40, 5B .60, 4C .95. Whites may not clip except in the flashes listed here.
**Match by measurement.** The last frame of the segment 1 draft has a graded mean of RGB (47, 50, 58) out of 255. Targets for the other joins are in section 3.

### Flash safety

Full-frame white only at 10.21-10.33 s (rises, never falls back to dark), 16.50-16.67 s (steam) and 48.25 s (Zeus, 1 frame). Never more than three flashes in any second and no saturated red flicker. Segment 1's lightning at 9.25 and 9.62 s counts towards the first. Measure frame means on the finished film.

## 3. The five joins, in the same terms on both sides

| Join | Last frame (local 239) | First frame (local 0) |
|---|---|---|
| **10 s** | Segment 1: camera (1.94, 439.1, 50.4), pitch 76.8, yaw 2.5; 12 ships from behind; storm wall; bolt fading at left. Mean (47, 50, 58) | The **same finished image**, pushed in 0.65 % per frame about pixel (640, 150). Mean equal within 2 |
| **20 s** | One round dark mass, centre **(640, 360), 548 px across**, brown-black rock, colour (.030, .022, .016), sharp edge, slowly turning anticlockwise. Around it milky turquoise. Nothing else | One round dark mass, centre **(640, 360), 548 px across**, brown ox-hide, same colour in its shaded half. Around it deck planks. Nothing else near it |
| **30 s** | One upright dark shape, **272 px long, centre (640, 360), top at y = 222**: the flagship, bow up. Below it a straight pale band 45 px wide to the bottom edge: the wake. Around it dark blue-green, no land. Mean 40 +/- 8 | One upright dark shape, **273 px long, centre (640, 360), top at y = 220**: 22 men two abreast. Behind and below them a straight pale band 45 px wide to the bottom edge: the path. Around it dark green oaks. Mean 40 +/- 8 |
| **40 s** | Flagship, bow up, midships at **(948, 283)**, 500 px long, sail furled, canopy, basket lit, camera 60 m up, yaw 0. Water ink black (.0022, .0105, .0165), a few foam threads **parallel to the ship**. No islet, no wrecks, no sea bed. Mean 28 +/- 6 | Same ship, same pixels (within 6), same height, heading, canopy and basket. Same ink water, same threads, now **bending away to the upper left**. Mean 28 +/- 6 |
| **50 s** | Black water. Keel and mast lashed together, centre **(640, 360), 326 px long, 14 degrees clockwise from upright**, one man on it, camera 38 m, yaw 7. No fire, no smoke, faint cold rim light. Mean 14 +/- 4 | The identical set at 38.0 m; the only change is the first star points in the water. Mean 14 +/- 4 |

The 50 s join must use one shared model and material for timber and man (`adrift()` in the shared props file, section 5).
Frame 239 of segment 6 is the last picture of the film: title at full strength, no fade to black.

## 4. Camera keys

Key = (local frame, x, y, z, pitch, yaw). First numbers: segment, first frame, last frame + 1, `ease` in frames. Copy exactly. All angles in degrees.

```python
KEYS = {
 '2A lotus':   (2,   8,  88, 4, [(8,0,0,150,0,-20), (34,0,0,124,0,-9), (52,0,0,86,0,-2), (70,0,0,44,0,3), (87,0,0,24,0,6)]),
 '2B eye': (2,  88, 160, 4, [(88,-15,-4,7.6,0,14), (108,-9,-2.5,16,0,8), (122,-2,-.5,19,0,3), (138,0,0,10.5,0,0), (150,0,0,6.2,0,-3), (159,0,0,4.8,0,-5)]),
 '2C rock':    (2, 160, 240, 4, [(160,0,78,205,0,0), (184,0,78,202,0,0), (200,2,80,196,0,1), (218,2,78,172,0,2), (239,1,70,140,0,3)]),
 '3A winds': (3,   0, 108, 3, [(0,0,-6,5.4,0,3), (10,0,-3.5,5.4,0,2), (20,0,-1,5.6,0,2), (28,0,.8,8.8,1,3), (37,0,-1,21,8,5), (47,0,-14,56,19,10), (58,0,-30,112,27,18), (70,0,-26,168,21,30), (84,0,0,236,6,48), (95,0,10,274,0,64), (107,0,10,296,0,78)]),
 '3B harbour': (3,  98, 240, 4, [(98,0,2,285,0,-16), (122,0,20,278,0,-7), (146,0,27,275,0,-3), (192,2,34,246,0,0), (214,10,80,182,0,0), (228,16,117,132,0,0), (239,18,134,112,0,0)]),
 '4A circe':   (4,   0,  88, 4, [(0,0,-15,40,0,0), (22,0,-9,38,0,0), (36,0,1,33,0,1), (50,0,5,28,0,2), (64,0,5,27,0,3), (76,0,6,22,0,6), (87,0,6,17,0,9)]),
 '4B dead':    (4,  82, 164, 4, [(82,0,0,14,0,8), (100,0,0,13,0,11), (114,.4,-1.6,18.5,5,14), (130,2.7,-8.8,37.4,14,17), (146,3.8,-9.3,57.1,10,22), (163,1.2,-2.4,76,2,26)]),
 '4C sirens':  (4, 154, 240, 4, [(154,0,0,95,0,-10), (180,3,6,84,0,-6), (208,7,24,70,0,-2), (226,8,33.5,62,0,0), (239,8,38,60,0,0)]),
 '5A strait': (5,   0, 170, 4, [(0,52,-35,59.3,0,0), (10,49.5,-30,72,0,1), (26,34,-17,140,0,3), (44,24,-8,208,0,6), (72,27,-2,212,0,10), (94,58,-4,122,0,10), (114,68,2,96,0,8), (130,64,6,104,0,6), (150,20,6,118,0,10), (169,2,1,122,0,16)]),
 '5B bolt': (5, 162, 240, 4, [(162,0,0,150,0,-2), (192,0,0,118,0,2), (208,0,0,111,0,4), (224,0,0,58,0,6), (232,0,0,41,0,7), (239,0,0,38,0,7)]),
 '6A adrift':  (6,   0,  34, 4, [(0,0,0,38,0,7), (33,0,0,35,0,7)]),
 '6B calypso': (6,  24,  96, 4, [(24,0,0,35.8,0,7), (42,0,1,36,0,6), (58,0,32,96,0,4), (74,0,80,232,0,1), (88,0,98,345,0,0), (95,0,100,375,0,0)]),
 '6C ithaca': (6,  86, 240, 4, [(86,0,2,262,0,-14), (100,0,-6,238,0,-5), (114,0,-52,166,0,-1), (127,0,-104,86,0,0), (136,0,-117,63,0,0), (152,0,-118,60,0,0), (168,0,-132,78,12,0), (186,0,-215,125,38,0), (204,0,-325,166,60,0), (220,0,-400,184,73,0), (239,0,-430,190,78,0)]),
}
```

Checked with `cam.Shot`: zooms peak at 1.7 per second (speed / height) except the wind burst in 3A (2.7, on purpose); sideways motion at most 0.9 picture widths per second; pitch rate at most 37 degrees per second (6C). Overlapping frames (3A/3B, 4A/4B, 4B/4C, 5A/5B, 6A/6B, 6B/6C) are dissolves; each side is rendered.

Where things land (checked):

| Shot, frame | Subject | Pixel |
|---|---|---|
| 2A f36 | stern ring, r = 42 m | bottom of ring at y = 682 |
| 2A f87 / 2B f88 | gold heart / hearth | centre, 323 px / 322 px across |
| 2C f160 | edge of cliff shadow / head of giant's shadow | y = 540 / y = 157 |
| 3A f70 | home fires | (721, 90), (803, 156), (937, 183) |
| 3B f101 / 6C f94 | harbour ring, W to E edge | 480 px across, centred |
| 3B f146 | moored flagship / rim shadow edge | (699, 70) / y = 480 |
| 5A f60 | throat / ship / foot of cliff | (547, 332) / (845, 420) / x = 915 |
| 6C f239 | horizon / sun / harbour mouth / harbour W to E / court | y = 165 / (640, 96) / y = 507 / x 515 to 765 / (640, 609) |

## 5. Shared pieces

Already in `film/`: `Shot`, `Cut`, `Track`, `Bolt`, `Sea`, `Splash`, `Vortex`, `Land`, ships, people, flotsam, trees, fires, volumes (ball, slab, mist, ring, crown, column), spray and embers, graded dissolves, `overlay`.

**To build once, before the segments** (suggested file `film/props.py`; geometry copied, `blender/geo.py` untouched):

| Id | Piece | Specification |
|---|---|---|
| P1 | `ship2(kind)` | From a copy of `geo.ship`: `awning` (sail grid laid flat 2.6 m above deck, 0.3 m sag, no mast stays), `nostay` (no fore- or backstay), `furled` (mast, yard, rolled sail, canopy, 44 oars), `broken` (hull cut at l = 1 +/- 0.8 m on a jagged plane, capped, two objects), `ribs` (keel, 14 rib pairs, no deck), sail tilt parameter |
| P2 | `adrift()` | Keel section 13.5 m x 0.4 m, mast 11 m lashed beside it with 5 rope rings, 6 rib stubs, one man lying along it, arms round the mast. Centre at the origin, long axis from (-.83, -6.7) to (.83, 6.7) |
| P3 | `giant(pose, h)` | 9 thick tubes (torso, head, limbs), hide kilt, 40 hair clumps. Poses: stand, arms up, stoop, throw. Only its **outline as a shadow** has to be good |
| P4 | `cutout(outline)` | Flat upright card facing the sun; `visible_camera`, `visible_glossy`, `visible_diffuse` off, shadow on. Used by 3A, 4A, 4C |
| P5 | `clearwater` | Second sea material: Fresnel mix of glossy (roughness .04) and tinted transparent, tint exp(-depth x (.22, .06, .05)); below it a real sand bed with `aerial_beach_01`. No refraction shader. Bed darkened by 15 % moving caustic web (`lace` tile). Used by 2A, 4C, 6B shallows |
| P6 | `shoal` | Ordinary opaque sea with `shallow=(.16, .36, .34)`, 1.5-5 m deep. Opaque diffuse colour takes shadows directly. Used by 2C, 3B |
| P7 | `harbour(cliff, seed, green)` | One function for 3B **and** 6C, so that both rings match, see below |
| P8 | Object motion blur | `post.motion_blur` knows only the camera. Try first: key-frame just the fast objects at f-1, f, f+1 and switch on Cycles motion blur (shutter .34); the camera and sea are not key-framed, so they stay sharp. Not tested. Otherwise give those objects a velocity pass and add it in `post`. Needed for the rock 2C, boulders 3B, necks 5A, broken pieces 5B |
| P9 | `score_film.py` | One 60 s score, section 11 |

**Harbour (P7).** Land where `min(hypot(X, Y) - 62, max(|X| - 11, -Y), 84 - Y + 3 n(X, Y)) > 0`, n = smooth noise of 20 m. That is a round basin of radius 62, a 22 m mouth at the top, open sea beyond y = 84. Cliff height through `shape(X, Y, D, z)`: full height within 5 m of the basin edge (rim line at r = 67), ledges as noise of 2 m, no smooth slope (the default `Land` cliffs are too gentle and would move the shadow). 3B: cliff 45 m, bare limestone. 6C: cliff 12-18 m, terraces, trees, south shore rising to z = 30 at y = -118.

---

## 6. SEGMENT 2 (10-20 s): the flower and the eye

### 2A bridge, f0-7 (no new render)
Finished last frame of segment 1, pushed in as in section 3. f3: a nearer bolt flares at the vanishing point; the picture rises to pale blue-white (display 225, 230, 235) by f7. It never falls back to black. Because the push and the flash hide it, the frozen waves are not seen (5 visible frames).
**Sound.** Crack at f3; everything cut dead at f7.

### 2A Lotus-eaters, f8-87. Ships 12. *Od. 9.82-104*
**Picture.** f8-24: white is sunlit mist, thinning from the centre outwards, turning cream. **Freeze f36:** twelve ships lie bow-in around a small round sand bank covered with lotus; red and cream awnings make them petals. f45-87: we sink towards the bank's gold heart. No one moves except one upright figure dragging another towards a hull (f40-75).
**Build.** Sand bank radius 13 m, 0.4 m high, centre (0, 0). Ships (P1 `awning`) at angles 0, 30 ... 330 degrees, bows at r = 14, sterns at r = 42, each turned by up to +/- 3 degrees. Awnings: 11 striped, the flagship at 270 degrees (bottom of the picture) with dolphin. Oars trailing, half of them, pulled in to 2.5 m. Blooms: one mesh of 3 petal rings, 700 instances, rose and cream; inside r = 4.2 m they are packed and gold. 60 men lying: 35 on the bank, 25 on decks. Water P5, sand 3-4 m deep, `rms` .03, hull shadows visible on the sand.
**Light.** Sun el 40, energy as needed for a graded mean of 135.
**Sound.** A held high string, one bee, slow water, harp on a major sixth. The drum loses its beat at f8-30 and stops.
**Out.** **Cut** at f88: gold heart 323 px across becomes a hearth 322 px across; petals become radiating logs.

### 2B The eye, f88-159. Ships 0. *Od. 9.187-394*
**Picture.** f88-104: a hearth in the dark; we slide off it over a wooded slope. f104-134: five men, each 40-50 px, run up a bare ridge carrying an 8 m stake with a glowing tip. f128: the "hill" rises and sinks 0.35 m: it breathes. f134-146: we stop over a smooth dome. **f146-151: the dome splits and an eye opens**, 2.2 m wide (328 px at f150), iris narrowing, the glowing tip mirrored in it. f153-157: the stake drives in from the left and stops 1 m short. f156-159: steam to white. The wound is never shown.
**Build.** A man lying on his back is a height field: grid 1400 x 1000 over 14 x 10 m, eye centre at (0, 0, 0), brow ridge and forehead above it, nose bridge below; floor at z = -5. Surface: `aerial_rocks_02` displacement at pore scale, umber tint, low saturation. Beard, brow and hair: 9,000 instances of 6 curved strand clumps on a flow field; from 15 m they must read as forest. Eye: sphere r = 1.6, clear-coat cornea bulge, procedural iris (amber, dark rim), wet lower edge. Lids: two strips turning over the sphere in 5 frames. Hearth at (-15, -4), 2.65 m, one `fires` entry of size 5 plus glowing logs.
**Light.** Hearth lamp (1, .42, .12) with `flicker`, small lamp on the stake tip. 12 : 1. The dark side stays black. Graded mean 25.
**Sound.** Slow breath, one per 2.2 s; men's effort in whispers; wet click and 6 frames of silence as it opens; hiss of iron in water; the roar starts and carries over the cut.
**Out.** Cut inside white, f159/160.
**Gate and fallback.** Judge a still of f150 first. Weak eye: open only f146-155 and let the stake's reflection cover the iris. Weak face: hold the camera above 11 m, end on the first crack of the lid. Still weak: drop 2B, start 2C at f100 and let the shadow hold a glowing eye-spot of ember light on the water.

### 2C The rock, f160-239. Ships 1 (flagship), 3 sterns at the top right edge. *Od. 9.480-542*
**Picture.** f160-166: white clears to a bright shoal. **Freeze f178:** the shadow of a giant, 85 m long, arms up with a crag, lies on turquoise water; one ship rows across his chest. f196: the first rock lands 14 m ahead of the bow: white crown, ring wave; the ship is thrown back 9 m by f225. f200-212: the shadow stoops and lifts again. f212-239: the second rock leaves the shadow's hands and comes at the lens.
**Build.** Sun el 33. Cliff 25 m high with its edge at y = 0, giant 55 m (P3) standing at (0, -3): his shadow runs from y = 38 to 123, the lifted crag to about 148. Only fists or hair may show at the bottom edge. Ship: `Track` from (6, 88) at f160, heading +Y, 5 m/s; after f196 pushed back along -Y. Rock 1: 14 m, hits (6, 125) at f196, `Splash(6, 125, 196/24, 5)` with a crown puff; its own shadow must meet it on the water. Rock 2: 16 m, straight line from (0, 0, 88) at f212 to **(1, 70, 113) at f239**, turning 60 degrees per second, casting soil. Water P6, `rms` .12.
**Light.** Graded mean 125.
**Sound.** Roar becomes a rhythm without words; whistle; hit as sub drum and two seconds of falling water; second rock a rising rush, cut dead at f239.
**Out.** Join 20 s.

**Budget 2.** 232 rendered frames (80 + 72 + 80). Est. 25-45 s each: 2-3 h. Heaviest: clear water with 700 blooms, face hair. Precompute est. 5 min.

---

## 7. SEGMENT 3 (20-30 s): the bag and the bowl

### 3A The bag of winds, f0-107. Ships 12. *Od. 10.19-55*
**Picture.** f0-20: a stitched ox-hide bag, tied with a silver cord, strains on the planks; shadows of men's hands creep over it. **f20: the cord snaps.** White jets pass the lens and we are thrown upward. A white ring races out over the sea at 90 m/s. **f58-78: at the top of the picture lies a dark coast with three hearth fires: home** (Homer: near enough to see men tending fires). The storm wipes it away. **Freeze f98:** twelve ships strewn around the clear eye of a turning storm.
**Build.** Flagship P1 `nostay`, scale 1.16, `Track(run=(0, 0, 0, 6))`: midships at (0, 6 t). The camera keys already follow it. Bag: pear shape 2.5 m across, centre 6 m aft of midships, top at z 1.9, breathing noise 5 %, hide from `clay_plaster` displacement tinted (.10, .065, .04), 9 seams, cord metallic roughness .25. Hands: P4 cut-outs in front of a warm lamp, no visible crew within 5 m until f26. Fleet: 11 ships within 15-60 m, on course +Y; after the ring passes each one (t = distance / 90) it heels up to 25 degrees, yaws 30-70 degrees and drifts to a radius of 30-110 m by f90. Ring: `extra` foam front, 6 m wide, radial streaks behind it. Coast: rough `Land` at y > 76, black, fires at (-46, 88), (-24, 82), (2, 90); hidden after f86 when cloud covers it.
Storm: `ring` puffs with `swirl`, three decks at 50, 90 and 130 m, two log-spiral arms, clear centre on (0, 10). **From f98 the clear centre is a circle of 250 px radius at the picture centre.** Spin 25 degrees per second at f60, almost none at f100. The cloud is the spiral, not the sea: keep foam arms for Charybdis.
**Light.** Warm lamp el 45 on the bag; from f28 overcast daylight, graded mean 85, cloud tops 150.
**Sound.** Leather creak, whispers. Bright *ting* of the cord at f20, 4 frames of silence, then all winds at once: four pitched noise bands circling. Drums scatter out of time. A lyre phrase (the home theme) is torn off at f78.
**Out.** Dissolve f98-107: cloud rim becomes cliff rim, both 250 px radius, both turning slowly clockwise in the picture.

### 3B Laestrygonians, f98-239. Ships 12 to 1. *Od. 10.80-132*
**Picture.** f98-126: a near perfect bowl of white cliffs, still jade water, eleven ships side by side; the twelfth outside, tied to the rock. f126-138: along the straight edge of the south wall's shadow **eleven men-shaped shadows stand up**, one, three, eleven, arms lifting rocks, falling over the ships. **Freeze f138.** Then the hits: slow, faster, hail, a pause, one last. f158: outside, the cable is cut. f202-239: we leave over the mouth; planks slide out at the bottom; one ship rows on alone.
**Build.** `harbour(45)`. Sun el 38 along +Y: rim shadow edge at y = -9, giants' heads at y = +19 to +35. Giants 22 m (P3), on the south rim at r = 67, every 10 degrees from -50 to +50 off due south; they rise from a crouch in 6 frames. Ships in the basin, bows +Y, oars shipped:
A1-A6 at x = -20, -12, -4, 4, 12, 20, y = 4; B1-B5 at x = -16, -8, 0, 8, 16, y = 38.
**Hits (frame: ship):** 140 A5, 149 B4, 157 A1, 164 B1, 170 A3, 175 A6, 180 B5, 184 A2, 188 B3, 192 A4, **202 B2**. Each: boulder of 6 m from the rim, 22-28 frames in the air, its shadow running to meet it; `Splash(size=4)`, crown puff; whole ship swaps for P1 `broken` under the crown; halves roll and settle 1.5 m in 45 frames; `flotsam(n=40)`. Two misses at f146 and f177. No blood, the water only darkens.
Flagship: at rest at (22, 112), yaw 30, until f158; cable cut; turns to yaw 0 and rows to **(18, 134) at f239**, 8 m/s by f205.
Water P6, `rms` .02 inside, .25 outside; from f205 the colour deepens to (.004, .016, .022).
**Light.** Graded mean 140, falling to 40 by f239: a cloud shadow comes with the open sea.
**Sound.** Water in a bowl, one gull. **Twelve drums, one per ship: every hit silences one, on the frame.** From f202 one dry drum beats the flagship's stroke.
**Out.** Join 30 s.
**Fallback.** Shadows too weak on the water: raise `shallow` first, then darken inside a rendered shadow mask in the composite.

**Budget 3.** 250 frames (108 + 142). Est. 25-40 s: 2-3 h. Precompute est. 20-30 min (cloud and 13 crowns). Heaviest: cloud pass at full frame; march it at `--shrink 2`.

---

## 8. SEGMENT 4 (30-40 s): three enchantments

### 4A Circe, f0-87. Ships 0 in frame. *Od. 10.210-243*
**Picture.** f0-22: 22 men, two abreast, walk up a pale path through dark oaks to a round stone court. f22-30: an 8-frame time-lapse dissolve on the same camera: now they stand in the court, drinking. f46: a white figure lifts her staff; a gold shimmer runs out over the paving, and as it passes, **each man's shadow turns into a pig while the man still stands. Freeze f62.** f66-76: the bodies drop to match. f76-87: we sink to the black cistern.
**Build.** Court centre (0, 6), radius 13, `medieval_blocks_05`, polished and pale; path 2 m wide (46 px) along x = 0 from the south, visible to the bottom edge; house on the north edge with one smoke thread. Column at f0: 11 pairs, y = -20.9 to -9.1, 1.6 m/s. After the dissolve: 21 men in three rows of 7 at y = -3, 3, 9, x = -9.9 to 9.9 step 3.3, middle column shifted 1.6 m off the cistern; one man stays on the path at y = -12. Circe at (1.8, 7.5). Six lying wolves on the rim, optional.
Shadow trick: men have `visible_shadow` off; a P4 cut-out behind each casts the shadow, a 64-point outline blending man to pig over 8 frames, delayed by distance from the staff. Man's shadow 4.5 m (154 px at f62); draw the pig card so that its shadow is 3.0 m long and 2.2 m high. Pig bodies: tube and ellipsoid, 1.6 m, 24 frames on screen. Cistern radius 1.17, black water. Forest: 1,300 instances of 5 dense crowns, outside r = 15 and off the path. Pitch stays 0.
**Light.** Sun el 26. Forest three stops under the court. Graded mean: f0 40, f62 95.
**Sound.** Cicadas, a loom, one humming woman; at f46 the hum bends down a fifth, steps become hooves. The drum rests.
**Out.** Dissolve f82-87: the cistern, 128 px across at the centre, becomes the pit, 128 px across; gold light dies.

### 4B The dead, f82-163. Ships 0 in frame. *Od. 11.20-50*
**Picture.** f82-106: a dark red pool in black earth, two slain sheep, one man with a sword held flat over it. Pale shapes at the edges. f106-150: we rise and tilt a little, and there is no end to them: thousands, grey, pressing towards the red, held off in a clean ring by one sword. **Freeze f140.** f150-160: he lifts the sword; the ring widens from 6 to 10.5 m.
**Build.** Pit radius .97 at (0, 0), glossy. 5,000 instances of 8 draped shades (hood, reaching arms, cloth fading to nothing), 1.1 per m2 near the ring, thinning outward to r = 75; facing the pit, leaning and surging by a noise field. Material: opaque grey-blue with a dithered transparent hem only; transparency over the whole body would be slow. Ground mist .8 m thick; two thin poplars.
**Light.** Lamp (1, .16, .06) at the pool reaching two rows; cold top light. Graded mean 22.
**Sound.** Dry at first, then an enormous room. Whispering crowd; a heartbeat in place of the drum.
**Out.** Dissolve f154-163: black ring round a dot becomes blue ring round an islet, both about 135 px radius, centred.

### 4C The Sirens, f154-239. Ships 1. *Od. 12.39-54, 158-200*
**Picture.** Blinding noon, water like air over white sand. A round green islet ringed with a pale band: bones. On the sea bed around it, **eleven dead ships**. Ours, sail furled, rows up the right side; a bound man strains at the mast. **Freeze f192.** Perfect ripples spread from the islet: the song made visible. When they reach the hull the bow swings 6 degrees, then is pulled straight (f190-206). f196-226: two winged shadows, 7 m across, glide over the sand and across the ship. f212-239: the light goes; the bed sinks out of sight; ink.
**Build.** Islet centre (0, 0), grass to r = 12, bones r = 12-14: 1,500 instances of 6 pieces; grass 12,000 tufts, 1,500 flowers. No Siren is modelled; only P4 winged shadows. Bed 6-9 m deep, white sand. Wrecks: P1 `ribs`, 11, none striped, at (-34, -8), (-28, 18), (-10, 30), (12, 28), (17, 5), (-18, -26), (10, -24), (38, -6), (44, 20), (16, 48), (40, 40), random headings, weed-green, half in sand; at least 3 m under the flagship's keel. Flagship P1 `furled`: `Track` along x = 28, 8 m/s, **y = 43.0 at f239** (y = 14.7 at f154). Water P5, `rms` .02; ripples: three cosines of distance, 3-4 cm, 25 m/s, bump only, also shifting the caustics. From f212 fade to the ordinary sea material: by **f232 opaque ink**, `rms` .15, foam threads parallel to the ship. Basket lit from f215.
**Light.** Sun el 70, sky white, graded mean 165; from f212 down to 28.
**Sound.** All stops. Two women's voices, close and dry. When a ripple crosses the ship the oars go muffled (wax). Low drum from f215.
**Out.** Join 40 s.

**Budget 4.** 256 frames (88 + 82 + 86). Est. 30-45 s: 2.5-3.5 h, the slowest. Heaviest: shades, oak canopy. If over 45 s halve instances beyond the picture edge, then grass.

---

## 9. SEGMENT 5 (40-50 s): the climax

World of 5A: Charybdis at (0, 0), turning anticlockwise. Cliff foot at x = 88, wall 130 m high and beyond, top in black cloud; cave at (88, 6, 40). The ship's lane is x = 72-76, course +Y.

### 5A Scylla and Charybdis, f0-169. Ships 1. *Od. 12.73-110, 201-259*
**Picture.**
- f0-10: the same ship; the foam threads bend.
- f10-44: we pull back and **the left of the picture falls away: the sea is a hole.**
- **f44-78, freeze f60, the poster of the film:** a funnel, foam winding down to a black throat; a wet black wall on the right; between them one ship.
- f72-84: six thin shadows slide over the foam 30 m ahead of the bow. Nobody looks.
- **f84-94: six necks strike** from the cave, starting f84, 85, 86, 88, 89, 91, each 8 frames.
- f94-112: six wet black backs across the ship, heads down among the benches.
- f112-136: they lift, each with a man, arms and legs spread against white foam.
- f130-150: the ship pulls clear with six gaps in its oars; we slide over the throat; bare black sand at the bottom. f146: the roar stops.
- **f150-169:** she throws it all back up. White water climbs to the lens.

**Build, whirlpool.** `Vortex(0, 0, R=110, depth=45, core=17, spin=.10, arms=5, sense=1)`. The ship rides at r = 74, so use `sea.height` and heel it 10 degrees to the left. Throat: black sand disc at z = -46, mist. If the turn does not read in a preview, raise `spin` to .15, never the depth. `gain` goes 1 to 0 from f146 to f156.
**Ship.** (72, -30) at f0, 8 m/s to f84, 5 m/s to f112, 7 m/s after, x drifting to 74. P1 `furled`; six benches empty after f94.
**Scylla.** Six tapered tubes along 5-point curves from the cave to benches at l = -8, -5, -2, 2, 5, 8 on the right side; radius 1.9 m at the root, 1.1 m at the neck; near-black, roughness .18, stretched folds in the bump. Heads: 5.5 m moray wedges seen from above and behind, mouth a dark slit. Never a face, never still, never fully lit. Tips ease out, bodies lag 3 frames. Before the strike the heads hang out of the cave 8-14 m, which casts the warning shadows.
**Cliff.** Box-mapped `aerial_rocks_02`, wet; spray along the foot; `slab` cloud over the top from z = 125.
**Eruption.** Two `crown` puffs, 60 and 90 m high, 24 rising balls, 20,000 `spray` streaks; full white-grey (.42, .46, .47) at the lens by f166. Fallback: black cloud crosses instead.
**Light.** One sun el 45 along +Y, sulphur (1, .92, .70), through cloud: it grazes the wall. Everything else 1.5 stops down. Graded mean 28 at f0, 60 at f60.
**Sound.** The deepest roar of the film turning round the stereo field, one turn per 4 s. At f84 it ducks 12 dB for 10 frames: a puppy's yelp (12.86), six wet cracks, six names cried once. Drum returns with six strokes missing. f146-150 silence, then the eruption.
**Build order.** Still of f60, then f98 with plain black tubes, then skin. Fallback for heads: necks end inside spray; shadows and lifted men carry it.

### 5B Zeus, f162-239. Ships 1 to 0. *Od. 12.403-425*
**Picture.** Dissolve f162-169, spray to storm cloud. f172-196: a ragged round gap; far below one ship on black water, no wind, dolphin sail slack. **f198: the bolt goes from beside the lens down to the mast, and a white star of discharge branches out over the water. Freeze f199.** f200-212: ring wave; mast falls towards the stern; burning splinters. f212-239: we fall through smoke; planks, dark heads that go under one by one; one man on keel and mast. All fire out by f234.
**Build.** Flagship with sail (tilted), midships at (0, 0), yaw 0. `Bolt(198/24, (3, 2, 112), (0, 1, 13), k=1, again=((.33, .45),))`: only one re-strike, f206. Star: 2-D branching walk on the water plane, 5 levels, about 900 segments, radius 55 m, drawn in the composite like `bolt`, grown in 2 frames, gone by f210. Lamp 25 m above deck, violet-white, 6 frames. One full-frame white at f198 only. Then swap to P1 `broken` plus 80 `flotsam`; `Splash(0, 0, 198/24, 5)`; two `fires`, size 9 and 6, to zero by f234. From f216 P2 `adrift()` lies at the centre and stays; wreck halves sink or drift out of frame by f232.
Water `rms` .10, deep (.0015, .004, .007), falling to .04 by f239.
**Light.** Graded mean 16 before the bolt, 14 at f239.
**Sound.** Drum alone, calm. f198: the loudest sound of the film, dry, one sample attack. **The drum has stopped.** From f206 water and one man breathing.
**Out.** Join 50 s.

**Budget 5.** 248 frames (170 + 78). Est. 30-45 s: 2.5-3 h. Precompute est. 30 min (spray, crowns, cloud). Most new code of the film; start here once P1-P8 stand.

---

## 10. SEGMENT 6 (50-60 s): the sundial and the light

### 6A Adrift, f0-33. Ships 0. *Od. 12.447*
**Picture.** The same black water calms. Stars come out in it and wheel around the man, 40 degrees in 33 frames: nine nights.
**Build.** P2 at the origin, `rms` .02. Stars: 1,500 points and a faint band as an emission map in the sea, turning about (0, 0), drawn as 1.2-degree arcs, broken by the ripples. First blue in the water from f22.
**Sound.** One high string, wood creaking.
**Out.** Dissolve f24-33 on the timber: same place, size and angle, now on sand.

### 6B Calypso, f24-95. Ships 0. *Od. 1.50, 5.55-84, 5.151-158*
**Picture.** The timber lies washed up; the man sits beside it on white sand, looking out to sea. f33-60: **his shadow turns round him like a clock hand.** f42-90: we rise without a cut: a round green island with one peak, alone in an empty sea, its great shadow sweeping at the same rate. **Freeze f78.** He is a white dot on the south beach.
**Build.** Man at (0, 0), cream cloak, with P2 1.5 m from him at the 6A position (its 6A place wins). Island `Land`, centre (0, 100), radius 110, peak 70 m at (0, 112), beach on the south, 2,500 trees, four thin streams, dark cave mouth. Sun: three full turns f33-90 (19 frames each), el 28, as four lamps 6 degrees apart with a quarter of the energy, so that the shadow is a smear and not a strobe; sky constant; picture mean may vary 10 % at most. Tree colour green, ochre, green. Shallows P5 or a wide `shallow` ring, then deep blue (.004, .03, .06), slow swell `rms` .25.
**Light.** Graded mean 110.
**Sound.** Stretched surf, one kind voice; **seven** plucked notes at f36, 44, 52, 60, 68, 76, 84, a scale that stops before its last note.
**Out.** Dissolve f86-95 through white morning mist (full at f90) that turns rose.

### 6C Ithaca, f86-239. Ships 0. *Od. 13.93-125, 13.344-352*
**Picture.** f92-104: mist opens on **the ring we fear: same size, same place, same angle as the Laestrygonian harbour.** Nobody stands on the rim. Olive terraces, roofs, one thread of smoke. f104-132: we glide to a round stone court above the south shore. f112-140: two people, one in a dark beggar's cloak from the left, one in white from the right; long dawn shadows; **at f140 two shadows become one.** Hold to f152: the longest calm of the film. f152-226: we rise backwards and lift our eyes: house, harbour, open mouth, empty sea, and the sun standing on the horizon. **Title f200-239.**
**Build.** `harbour(12-18, green)`, 6 houses and one megaron unburnt, 3,000 olives and cypresses; Neriton: hill of 150 m around (-260, 120), a lower one at (240, 90); land south to y = -140 is enough for the final view, but keep all ground south of y = -140 below z = 55, because the camera passes there. Court centre (0, -118), z = 30, radius 13, pale paving. The two start at x = -/+ 3.5 at f112 and meet at x = 0 at f140, 2 m north of the court centre. At f150 they stand still. Sea fair, `rms` .15.
Final frame: court (640, 609), harbour behind it 250 px wide with its mouth open to the sea, a path of sunlight from the horizon through the mouth, horizon at y = 165, sun at (640, 96).
**Light.** Lamp from +Y (azimuth 88), el 14 at the court (a shadow of 8.8 m, 270 px, down the picture), sinking to 8 by f200, colour (1, .62, .42); the visible sun disc is painted at el 4. Sky: `belfast_sunset_puresky` or `qwantani_dusk_2_puresky`, chosen by still, turned so that the glow sits at +Y; cool violet fill. Mist .5 of the harbour until f150. Graded mean 90 at f140, 115 at f239.
**Title.** 奧德賽, cap height 76 px, ΟΔΥΣΣΕΙΑ 20 px beneath, centred on (640, 320): over the calm sea between horizon and mouth. Ivory (1, .96, .88), 90 %. Fade in f200-212, full to f239. Drawn once by Blender to a mask, composited after the grade through `overlay`. The bundled default font renders both lines (tested in 5.3.1); no font file is needed. It is a sans-serif.
**Sound.** Goat bell, a door, two sets of steps. f140: the lyre plays the phrase torn off at 23.3 s, complete, and lands on the note Calypso's scale withheld. The rowing drum once more as a heartbeat, twice, and stops. Waves; the last chord rings out inside the 60 s.
**Fallback.** Court figures look like dolls: hold the camera at 75 m and let the shadows act.

**Budget 6.** 260 frames (34 + 72 + 154). Est. 25-40 s: 2-3 h. Heaviest: island trees.

---

## 11. Sound: one 60 s score

One new script, one master, no per-segment fades. For single-segment deliveries cut the master at 10 s marks with 20 ms ramps. Segment 1's existing WAV fades out at 9.7 s, so its sound must be re-synthesised without the fade; its picture is unaffected. The score may use SciPy, because only the finished WAV is shipped. The drum grid of segment 1 continues: hits at 2.0 + 0.775 n s.

| Global s | Event |
|---|---|
| 10.12 / 10.29 | crack / cut to silence |
| 13.67 | cut to the hearth |
| 16.08 | the lid opens: 6 frames of silence |
| 18.17 / 19.96 | first rock hits / second rock cut dead |
| 20.83 | cord snaps |
| 22.4-23.3 | home theme on a lyre, torn off |
| 25.83, 26.21, 26.54, 26.83, 27.08, 27.29, 27.50, 27.67, 27.83, 28.00, 28.42 | eleven drums die, one per hit |
| 31.92 | the hum bends; hooves |
| 38.0-39.0 | winged shadows; voices closest |
| 43.50 | yelp, six cracks |
| 46.08 / 46.25 | roar stops / eruption |
| 48.25 | the bolt; the drum ends |
| 51.5-53.5 | seven notes |
| 55.83 | two shadows meet; the theme resolves |
| 58.33 | title begins |

## 12. Budget, order, gates

**Measured here:** full-quality frames of segment 1 take 40-52 s in the city and 30-46 s at sea (4 cores, other light work running); 960x540 drafts at low samples about 6 s. A finished EXR is 10-11 MB.
**Est. whole job:** 1,246 rendered frames, 11-15 hours alone on this machine, after segment 1. Do not run two renders at once. Per segment about 2.7 GB of EXR plus 0.3-0.6 GB of volumes; with 25 GB free, segments 2-6 fit only if finished segments' EXR are cleared after approval, which is the lead's decision.
**Limit:** 45 s per frame. Over it: fewer instances outside the picture, then `--shrink 2` for volumes, then scale 85 %. Never fewer samples on shadow shots.

1. P1-P8, each with one still.
2. **Fourteen freeze stills** at half size, 4 samples: 2A f36, 2B f150, 2C f178, 3A f98, 3B f138, 4A f62, 4B f140, 4C f192, 5A f60 and f98, 5B f199, 6B f78, 6C f140 and f239. Judge as one contact sheet at 160 px wide, by someone not told the plot. Do not animate a failed still; use its fallback.
3. Per segment: 240-frame draft, contact sheet, sound sync, then the full render.
4. Joins: put f236-239 beside f0-3. Centre within 6 px, size within 3 %, graded mean within the stated band, exposure without a jump.
5. Final test on official Blender only: render, composite and encode must run from the packed kit without SciPy, cv2, PIL or a compiler. Volumes, sparks and score are shipped precomputed.

## 13. Liberties to tell the user

Left out: Cicones, the cattle of the Sun (so the reason for the bolt is unsaid), Poseidon's storm, the Phaeacians, the suitors. Invented: ships moored as a flower, pig shadows before pig bodies, visible song, the eleven wrecks at the Sirens, the lightning star. The embrace takes place outdoors at dawn; in Homer it is indoors at night. Giants, bag, pit and blooms are enlarged. Line numbers are from memory and should be checked before anyone quotes them.
