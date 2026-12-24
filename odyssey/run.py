"""One command from data to finished film, using nothing but the official Blender (tested with 5.3.1).

    blender --background --factory-startup --python run.py                 full quality, 1920x1080
    blender --background --factory-startup --python run.py -- --preview    quick 960x540 draft of the whole film

Stages: textures -> ocean -> render -> composite -> MP4.  Stop it at any time; the same command carries on where it stopped.
work/ must hold the parts simulated beforehand: vol/, embers/, fire/heat.txt, dolphin.png, score.wav.
"""
import argparse, os, re, signal, subprocess, sys, time
import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import layout as L

# Blender takes over Ctrl+C in background mode and carries on; give it back its usual meaning here and in every stage.
# Files are renamed into place only when complete, so stopping at any moment is safe.
CTRL_C = 'import signal; signal.signal(signal.SIGINT, signal.SIG_DFL)'
signal.signal(signal.SIGINT, signal.SIG_DFL)

ap = argparse.ArgumentParser(prog='run.py')
ap.add_argument('--preview', action='store_true', help='small and noisy, to check the motion')
ap.add_argument('--work', default=os.path.join(HERE, 'work'))
ap.add_argument('--assets', default=os.path.join(HERE, 'assets'), help='folder with the Poly Haven textures')
A = ap.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
W, ASSETS = os.path.abspath(A.work), os.path.abspath(A.assets)
TAG, FINAL, MP4 = ('preview', 'final_preview', 'odyssey_preview.mp4') if A.preview else ('beauty', 'final', 'odyssey_troy_10s.mp4')
QUALITY = ['--spp', '4', '--scale', '50'] if A.preview else ['--spp', '12']
SEA0 = 78
LOG = os.path.join(W, 'log.txt')
path = lambda *p: os.path.join(W, *p)


def say(*a):
    print(*a, flush=True)
    with open(LOG, 'a', encoding='utf-8') as h:
        h.write(' '.join(map(str, a)) + '\n')


def start(script, *args):
    cmd = [bpy.app.binary_path, '--background', '--factory-startup', '--python-exit-code', '1', '--python-expr', CTRL_C, '--python', os.path.join(HERE, script), '--', *map(str, args)]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
                            env=dict(os.environ, PYTHONUTF8='1'), creationflags=getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0))


def follow(p, seen):
    """Log everything a stage prints, pass its lines to seen(), return the exit code and the last lines."""
    tail = []
    with open(LOG, 'a', encoding='utf-8') as h:
        for line in p.stdout:
            h.write(line); tail = tail[-30:] + [line]
            seen(line)
    return p.wait(), ''.join(tail)


def stage(name, script, *args, show=()):
    say(name)
    code, tail = follow(start(script, *args), lambda s: s.startswith(show) and print('   ', s.rstrip(), flush=True) if show else None)
    if code:
        sys.exit(f'{name} FAILED\n{tail}\nFull log: {LOG}')


def missing(folder, ext, frames=range(L.NF)):
    return [f for f in frames if not os.path.exists(path(folder, f'{f:04d}{ext}'))]


def hms(s):
    return f'{int(s // 3600)}h{int(s % 3600 // 60):02d}m' if s >= 3600 else f'{int(s // 60)}m{int(s % 60):02d}s'


def render():
    for attempt in range(4):
        todo = missing(TAG, '.exr')
        if not todo: return
        say(f'3/5 render: {len(todo)} of {L.NF} frames to go'); t0 = time.time(); done = [0]

        def seen(s):
            m = re.match(r'FRAME (\d+) .*render ([\d.]+)s', s)
            if m:
                done[0] += 1; left = (time.time() - t0) / done[0] * (len(todo) - done[0])
                print(f'    frame {m[1]}: {m[2]}s   {L.NF - len(todo) + done[0]}/{L.NF}   about {hms(left)} left', flush=True)
        code, tail = follow(start('blender/scene.py', W, ASSETS, 0, L.NF, 1, *QUALITY, '--tag', TAG), seen)
        if code == 0 and not missing(TAG, '.exr'): return
        if not done[0]: break
        say(f'    render stopped early (exit code {code}), starting it again')
    sys.exit(f'3/5 render FAILED\n{tail}\nFull log: {LOG}')


def composite():
    # every frame blends with its neighbours, so a frame is redone when one of them is newer
    age = lambda p: os.path.getmtime(p) if os.path.exists(p) else 0
    near = lambda f: max(age(path(TAG, f'{g:04d}.exr')) for g in (f - 1, f, f + 1))
    todo = [f for f in range(L.NF) if age(path(FINAL, f'{f:04d}.png')) < near(f)]
    if not todo: return
    n = min(6, max(1, (os.cpu_count() or 2) // 2), len(todo))
    say(f'4/5 composite: {len(todo)} frames in {n} processes'); t0 = time.time()
    ps = [start('post/compose.py', W, 'final', TAG, path(FINAL), *todo[i::n]) for i in range(n)]
    from concurrent.futures import ThreadPoolExecutor
    done = []

    def seen(s):
        if s.startswith('COMP'):
            done.append(1)
            if len(done) % 20 == 0: print(f'    {len(done)}/{len(todo)}   about {hms((time.time() - t0) / len(done) * (len(todo) - len(done)))} left', flush=True)
    for code, tail in ThreadPoolExecutor(n).map(lambda p: follow(p, seen), ps):
        if code: sys.exit(f'4/5 composite FAILED\n{tail}\nFull log: {LOG}')


def main():
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(errors='replace')
    need = [path(*q) for q in (('fire', 'heat.txt'), ('dolphin.png',), ('score.wav',))] + [path('vol', f'{f:04d}.exr') for f in missing('vol', '.exr')] + [path('embers', f'{f:04d}.jpg') for f in missing('embers', '.jpg')]
    need = [p for p in need if not os.path.exists(p)]
    if need:
        sys.exit(f'{len(need)} data files are missing, the first is {need[0]}\nUnpack the whole package into one folder.')
    if sys.platform == 'win32':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)       # keep Windows awake while this process lives
    t0 = time.time()
    say(f'=== {time.strftime("%Y-%m-%d %H:%M:%S")}  Blender {bpy.app.version_string}  {sys.platform}  {os.cpu_count()} threads  {"preview" if A.preview else "full quality"}')
    stage('1/5 textures', 'fetch_assets.py', ASSETS)
    if not os.path.exists(path('ocean', 'ships.txt')) or missing('ocean', '_foam.tif', range(SEA0, L.NF)):
        stage('2/5 ocean', 'ocean.py', W, show=('OCEAN',))
    render()
    composite()
    stage('5/5 video', 'post/encode.py', path(FINAL), path('score.wav'), path(MP4), L.FPS)
    say(f'DONE in {hms(time.time() - t0)}: {path(MP4)}')


main()
