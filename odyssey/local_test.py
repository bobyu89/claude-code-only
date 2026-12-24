"""Render three representative frames on this computer's CPU and compare with the cloud machine.

    uv run --no-project --python 3.13 --with-requirements requirements.txt local_test.py

Needs testdata/ (one simulated ocean frame) next to this file. Writes everything to local_test_out/.
"""
import os, platform, re, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, 'local_test_out')
ASSETS, DATA = os.path.join(WORK, 'assets'), os.path.join(HERE, 'testdata')
CLOUD = {40: 48.1, 66: 45.3, 210: 30.3}     # seconds per frame on the 4-core Xeon 2.1 GHz cloud machine
CLOUD_SHOT_H = 2.7                          # hours the full 240 frames took there


def cpu_name():
    try:
        if sys.platform == 'darwin':
            return subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip()
        if sys.platform == 'win32':
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as k:
                return winreg.QueryValueEx(k, 'ProcessorNameString')[0].strip()
        return re.search(r'model name\s*:\s*(.+)', open('/proc/cpuinfo').read()).group(1)
    except Exception:
        return platform.processor() or 'unknown'


def main():
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(errors='replace')
    if not os.path.isdir(DATA):
        sys.exit('找不到 testdata 資料夾，請把整包檔案解壓縮在一起。')
    shutil.copytree(DATA, WORK, dirs_exist_ok=True)
    for f in CLOUD:                          # scene.py skips finished frames, so clear our own earlier results
        p = os.path.join(WORK, 'test', f'{f:04d}.exr')
        if os.path.exists(p):
            os.remove(p)
    print('1/3 下載貼圖…', flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, 'fetch_assets.py'), ASSETS], check=True, stdout=subprocess.DEVNULL)
    print('2/3 建立場景並算圖（CPU）…', flush=True)
    secs, log = {}, []
    env = dict(os.environ, PYTHONUTF8='1')
    p = subprocess.Popen([sys.executable, os.path.join(HERE, 'blender', 'scene.py'), WORK, ASSETS, '210', '211', '1',
                          '--frames', ','.join(map(str, CLOUD)), '--spp', '12', '--tag', 'test'],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', env=env)
    for line in p.stdout:
        log.append(line)
        m = re.match(r'FRAME (\d+) .*render ([\d.]+)s', line)
        if m:
            secs[int(m[1])] = float(m[2])
            print(f'    第 {m[1]} 格：{m[2]} 秒', flush=True)
    if p.wait() or len(secs) < len(CLOUD):
        sys.exit('算圖失敗，最後的訊息：\n' + ''.join(log[-25:]))
    print('3/3 輸出 PNG…', flush=True)
    sys.path.insert(0, os.path.join(HERE, 'post'))
    import compose, cv2
    for f in CLOUD:
        a = compose.final(WORK, 'test', f)
        with open(os.path.join(WORK, f'frame_{f:04d}.png'), 'wb') as h:      # imencode copes with non-ASCII folders on Windows
            h.write(cv2.imencode('.png', (a[..., ::-1] * 255 + .5).astype('uint8'))[1].tobytes())
    speed = sum(CLOUD.values()) / sum(secs.values())
    out = [f'CPU：{cpu_name()}（{os.cpu_count()} 執行緒，{platform.system()} {platform.machine()}）', '格    這台電腦   雲端']
    out += [f'{f:<5} {secs[f]:>6.1f} 秒  {CLOUD[f]:>5.1f} 秒' for f in CLOUD]
    out += [f'速度：雲端的 {speed:.2f} 倍',
            f'推估 10 秒片（240 格）算圖：{CLOUD_SHOT_H / speed:.1f} 小時；60 秒片：{6 * CLOUD_SHOT_H / speed:.1f} 小時']
    with open(os.path.join(WORK, 'result.txt'), 'w', encoding='utf-8') as h:
        h.write('\n'.join(out) + '\n')
    print('\n' + '\n'.join(out) + f'\n\n結果和三張 PNG 在：{WORK}')


if __name__ == '__main__':
    main()
