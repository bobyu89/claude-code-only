"""Example segment: three seconds, one cut. Two ships pass a rocky island with a signal fire; then the flagship from straight above
in the mist, while a boulder drops beside it. See TOOLKIT.md for the contract."""
import math
import cam, land, water
from cam import Bolt, Shot, Track, aim, smooth

CUT = 1.5                                                    # seconds
SHOTS = [Shot(0, CUT, [aim(0, (18, 22), 300, 8, 14), aim(CUT, (6, 10), 215, 16, 4)], sway=.3),
         Shot(CUT, 3, [aim(CUT, (-28, 14), 92, 4, -20), aim(3, (-26, 24), 66, 10, -8)], shake=[(2.05, .5)])]

FLAG = Track([(0, -34, -14), (1.5, -30, 0), (3, -26, 14), (6, -14, 40)], s_=1.16, seed=1)
SECOND = Track(run=(-72, -38, -6, 6.5), seed=2)
ISLE = land.island(62, 48, 62, seed=3, beach=.4, cliff=17, hills=[(70, 58, 34, 46), (40, 30, 14, 26)]).scatter_rocks(46)
SPLASH = water.Splash(-44, 14, 2.0, 3.6)
SEA = water.Sea(rms=.40, tracks=[FLAG, SECOND], lands=[ISLE], splashes=[SPLASH])
BOLTS = [Bolt(.62, (-150, 330, 420), (-120, 210, 0), k=.8, seed=9)]


def fires(t):                                                # same list for the lamps and for the volumes
    p = (70, 60); g = lambda x, y: float(ISLE.ground(x, y))
    return [dict(x=p[0], y=p[1], z=g(*p) + .5, size=26, off=11), dict(x=22, y=8, z=g(22, 8) + .5, size=9, off=70, k=.8, mir=1)]


def build(K):                                                # inside Blender
    C, isle = K.coll('ships'), K.coll('isle'); r = K.rng(5)
    K.sky(); K.sun(isle, az=150, el=34, energy=1.9, col=(.68, .82, 1.0))
    K.sea(K.coll('sea'), SEA); K.terrain(isle, ISLE); K.fires(isle, fires)
    K.ship(C, FLAG, SEA, flag=True); K.ship(C, SECOND, SEA)
    wood = lambda x, y: smooth(-.25, .45, land.noise(x, y, 45, 8, 3)); T = K.trees()
    K.scatter(isle, ISLE, T, 260, height=(5, 60), density=wood); K.scatter(isle, ISLE, T, 900, seed=2, scale=(.25, .6), height=(4, 60), density=wood, sink=.4)      # olives, then scrub
    K.scatter(isle, ISLE, K.people(), 14, seed=9, shore=(4, 16), height=(.5, 5))
    ball = K.obj('boulder', K.mesh('boulder', K.stack(r), ['rock']), C, s=2.6)

    def pose(shot, t):
        u = SPLASH.t - t; ball.hide_render = not 0 < u < 1.2
        ball.location = (SPLASH.x + 26 * u, SPLASH.y + 12 * u, 34 * u - 4.9 * u * u * 1.5); ball.rotation_euler = (t * 3, t * 2, 0)
    return pose


def volumes(shot, t):                                        # every frame, for the C++ ray marcher
    a = t - SPLASH.t; P = []
    P.append(dict(shape='mist', at=(0, 0, 0), size=(420, 420, 7), density=.030, scale=60, cover=(-.02, .45), color=(.75, .95, 1.1), drift=(2.5, 1, 0)))
    P.append(dict(shape='slab', at=(-70, 120, 165), size=(170, 120, 22), density=.045, scale=120, cover=(.02, .42), drift=(7, 2, 0)))
    if 0 <= a < 4:
        q = SPLASH.size; h = 11 * math.sin(min(a / 1.9, 1) * math.pi) ** .7 + 1.5
        P.append(dict(shape='crown', at=(SPLASH.x, SPLASH.y, 0), size=(q * (1.1 + 1.0 * a), q * (1.1 + 1.0 * a), h), density=1.5 * math.exp(-a * 1.3), scale=5, cover=(-.35, .35), drift=(0, 0, 9), color=(.9, .95, 1)))
    return dict(fires=fires(t), puffs=P, sun=dict(az=150, el=34, color=(.055, .072, .098)))


def sparks():                                                # emitters of the Three.js layer
    return [dict(kind='ember', at=(f['x'], f['y'], f['z']), n=500 if f['size'] > 20 else 160, spread=f['size'] * .18) for f in fires(0)] + \
           [dict(kind='spray', at=(SPLASH.x, SPLASH.y, 0), n=900, spread=3, t0=SPLASH.t, speed=17)]


GRADE = dict(exposure=2.7)                                    # all shots
GRADES = {1: dict(exposure=2.9)}                              # shot 1
FADES = [(0, .25, 0, 1)]                                      # from black
