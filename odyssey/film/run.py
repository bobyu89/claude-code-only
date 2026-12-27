"""Finishes one segment with nothing but the official Blender (5.3.1).

    blender --background --factory-startup --python run.py -- SEGMENT               1920x1080      (SEGMENT: 2 .. 6, or demo)
    blender --background --factory-startup --python run.py -- SEGMENT --preview     quick 960x540 draft
    options: --work DIR   --assets DIR   --frames 0:48   --spp 12   --device auto|gpu|cpu (auto: the graphics card, or the processor if there is none)

Stages: textures -> render -> composite -> MP4. Ctrl+C stops at once; the same command carries on where it stopped.
WORK (default film/work/<segment>) must hold what make.sh prepared: vol/, sparks/, heat.txt, dolphin.png; score.wav if there is one.
A segment may need a picture from the one before it (NEEDS, segment 2: bridge.png): rendering starts without it, the composite does not.
"""
import argparse, glob, os, re, signal, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import bpy
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cam, seg

# Blender takes over Ctrl+C in background mode and carries on; give it back its usual meaning here and in every stage.
CTRL_C = 'import signal; signal.signal(signal.SIGINT, signal.SIG_DFL)'
signal.signal(signal.SIGINT, signal.SIG_DFL)

ap = argparse.ArgumentParser(prog='run.py'); ap.add_argument('segment'); ap.add_argument('--preview', action='store_true'); ap.add_argument('--work'); ap.add_argument('--assets', default=os.path.join(HERE, '..', 'assets'))
ap.add_argument('--frames', help='first:last+1 film frames of the segment'); ap.add_argument('--spp', type=int); ap.add_argument('--device', default='auto', choices=('auto', 'gpu', 'cpu')); ap.add_argument('--no-data', action='store_true', help='go on without volumes and sparks')
A = ap.parse_args(seg.argv()); NAME = seg.name(A.segment); M = seg.load(A.segment); C = M.CUT
W, ASSETS = os.path.abspath(A.work or os.path.join(HERE, 'work', NAME)), os.path.abspath(A.assets); LOG = os.path.join(W, 'log.txt'); path = lambda *p: os.path.join(W, *p)
TAG, FINAL = ('preview', 'final_preview') if A.preview else ('beauty', 'final'); MP4 = path(f'{NAME}{"_preview" if A.preview else ""}.mp4')
QUALITY = ['--spp', A.spp or 4, '--scale', 50] if A.preview else ['--spp', A.spp or 12]
F0, F1 = map(int, A.frames.split(':')) if A.frames else (0, C.end()); IDS = [i for i in C.ids() if F0 <= i % 1000 < F1]


def say(*a):
    print(*a, flush=True)
    with open(LOG, 'a', encoding='utf-8') as h: h.write(' '.join(map(str, a)) + '\n')


def start(script, *args):
    cmd = [bpy.app.binary_path, '--background', '--factory-startup', '--python-exit-code', '1', '--python-expr', CTRL_C, '--python', os.path.join(HERE, script), '--', *map(str, args)]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', env=dict(os.environ, PYTHONUTF8='1'), creationflags=getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0))


def follow(p, seen=lambda s: None):
    """Log everything a stage prints, pass its lines to seen(), return the exit code and the last lines."""
    tail = []
    with open(LOG, 'a', encoding='utf-8') as h:
        for line in p.stdout: h.write(line); tail = tail[-30:] + [line]; seen(line)
    return p.wait(), ''.join(tail)


def fail(name, tail): sys.exit(f'{name} FAILED\n{tail}\nFull log: {LOG}')
def hms(s): return f'{int(s // 3600)}h{int(s % 3600 // 60):02d}m' if s >= 3600 else f'{int(s // 60)}m{int(s % 60):02d}s'
def missing(folder, ext, ids): return [i for i in ids if not os.path.exists(path(folder, f'{i:04d}{ext}'))]


def stage(name, script, *args):
    say(name); code, tail = follow(start(script, *args))
    if code: fail(name, tail)


def render():
    for attempt in range(4):
        todo = missing(TAG, '.exr', IDS)
        if not todo: return
        for q in glob.glob(path(f'sea_{TAG}_*')) + glob.glob(path(TAG, '*_tmp*.exr')):       # left behind by an interrupted run
            try: os.remove(q)
            except OSError: pass
        say(f'2/4 render: {len(todo)} of {len(IDS)} pictures to go'); t0 = time.time(); done, card = [0], [False]; todo.sort(key=lambda i: (next(k for k, s in enumerate((8, 4, 2, 1)) if i % s == 0), i))

        def seen(s):
            if s.startswith('DEVICE'): print('    ' + s[7:].strip(), flush=True); card[0] |= s.startswith('DEVICE graphics')
            m = re.match(r'FRAME (\d+) .*render ([\d.]+)s', s)
            if m: done[0] += 1; print(f'    picture {m[1]}: {m[2]}s   {len(IDS) - len(todo) + done[0]}/{len(IDS)}   about {hms((time.time() - t0) / done[0] * (len(todo) - done[0]))} left', flush=True)
        code, tail = follow(start('render.py', A.segment, W, ASSETS, *QUALITY, '--device', A.device, '--tag', TAG, '--ids', ','.join(map(str, todo))), seen)
        if code == 0 and not missing(TAG, '.exr', IDS): return
        if not done[0]: break
        say(f'    render stopped early (exit code {code}), starting it again')
    if card[0]: tail += '\nThe graphics card failed. Close other programs that use it and start the same command again, or add  --device cpu  to go on with the processor (finished pictures are kept).'
    fail('2/4 render', tail)


def lacking(): return [f'{path(q)} is missing: frames {a} to {b - 1} are made from it (see the head of {os.path.basename(M.__file__)})' for q, (a, b) in M.NEEDS.items() if a < F1 and b > F0 and not os.path.exists(path(q))]


def composite():
    if lacking() and not A.no_data: fail('3/4 composite', '\n'.join(lacking()) + '\nPut it there and start the same command again: the render is kept.')
    age = lambda *p: os.path.getmtime(path(*p)) if os.path.exists(path(*p)) else 0            # redo a frame when anything it is made of is newer
    code = max(os.path.getmtime(f) for f in (os.path.join(HERE, 'post.py'), M.__file__))
    need = lambda f: max([max(age(TAG, f'{j:04d}.exr') for j in (i - 1, i, i + 1)) for i, _ in C.mix(f)] + [max(age('vol', f'{i:04d}.exr'), age('sparks', f'{i:04d}.jpg')) for i, _ in C.mix(f)] + [age(q) for q, (a, b) in M.NEEDS.items() if a <= f < b] + [code])
    todo = [f for f in range(F0, F1) if age(FINAL, f'{f:04d}.png') < need(f)]
    if not todo: return
    n = min(6, max(1, (os.cpu_count() or 2) // 2), len(todo)); say(f'3/4 composite: {len(todo)} frames in {n} processes')
    ps = [start('post.py', A.segment, W, TAG, path(FINAL), *todo[i::n]) for i in range(n)]
    for code, tail in ThreadPoolExecutor(n).map(follow, ps):
        if code: fail('3/4 composite', tail)


def main():
    for s in (sys.stdout, sys.stderr): s.reconfigure(errors='replace')
    os.makedirs(W, exist_ok=True); need = [p for p in ('heat.txt', 'dolphin.png') if not os.path.exists(path(p))]
    if not A.no_data: need += [f'vol/{i:04d}.exr' for i in missing('vol', '.exr', IDS if M.volumes else [])] + [f'sparks/{i:04d}.jpg' for i in missing('sparks', '.jpg', IDS if M.sparks else [])]
    if need: sys.exit(f'{len(need)} prepared files are missing in {W}, the first is {need[0]}.  Run make.sh {A.segment} first (or add --no-data).')
    if sys.platform == 'win32':
        import ctypes; ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)             # keep Windows awake while this process lives
    t0 = time.time(); say(f'=== {time.strftime("%Y-%m-%d %H:%M:%S")}  {NAME}  Blender {bpy.app.version_string}  {sys.platform}  {os.cpu_count()} threads  {"preview" if A.preview else "full quality"}')
    for q in lacking(): say('NOTE', q)
    sys.path.insert(0, os.path.join(HERE, '..')); stage('1/4 textures', '../fetch_assets.py', ASSETS, *seg.assets(M))
    render(); composite(); wav = ['--wav', path('score.wav')] if os.path.exists(path('score.wav')) and not A.frames else []
    stage('4/4 video', 'join.py', MP4, path(FINAL), '--frames', f'{F0}:{F1}', *wav); say(f'DONE in {hms(time.time() - t0)}: {MP4}')


main()
