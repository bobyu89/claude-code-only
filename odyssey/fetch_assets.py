"""Download the CC0 textures and sky used by the scene from Poly Haven.   python fetch_assets.py ASSETS_DIR [names...]"""
import json, os, sys, time, urllib.request

TEX = ['aerial_beach_01', 'aerial_grass_rock', 'aerial_rocks_02', 'brown_mud_dry', 'burned_ground_01', 'dirt_aerial_02',
       'medieval_blocks_05', 'raw_plank_wall', 'weathered_brown_planks', 'worn_plaster_wall']
SKY = 'kloppenheim_07_puresky'
UA = {'User-Agent': 'texture-fetch/1.0'}


def get(url):
    for wait in (2, 8, 20, 0):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
        except OSError as e:
            if not wait: raise
            print(f'{url}: {e}, trying again', flush=True); time.sleep(wait)


def save(url, path):
    with open(path + '.part', 'wb') as h:
        h.write(get(url))
    os.replace(path + '.part', path)
    print(os.path.basename(path), flush=True)


if __name__ == '__main__':
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    out, names = argv[0], argv[1:] or TEX + [SKY]
    os.makedirs(out, exist_ok=True)
    for n in names:
        want = {f'{out}/{n}.hdr': ('hdri', '2k', 'hdr')} if n.endswith('puresky') else {f'{out}/{n}_{k}.jpg': (k, '2k', 'jpg') for k in ('Diffuse', 'Displacement', 'Rough')}
        want = {p: q for p, q in want.items() if not os.path.exists(p)}
        if want:
            f = json.loads(get(f'https://api.polyhaven.com/files/{n}'))
            for p, (a, b, c) in want.items():
                save(f[a][b][c]['url'], p)
