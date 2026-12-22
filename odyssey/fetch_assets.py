"""Download the CC0 textures and sky used by the scene from Poly Haven.   python fetch_assets.py ASSETS_DIR [names...]"""
import json, os, sys, urllib.request

TEX = ['aerial_beach_01', 'aerial_grass_rock', 'aerial_rocks_02', 'brown_mud_dry', 'burned_ground_01', 'dirt_aerial_02',
       'medieval_blocks_05', 'raw_plank_wall', 'weathered_brown_planks', 'worn_plaster_wall']
SKY = 'kloppenheim_07_puresky'
UA = {'User-Agent': 'texture-fetch/1.0'}


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()


def save(url, path):
    if not os.path.exists(path):
        data = get(url)
        open(path, 'wb').write(data)
    print(os.path.basename(path))


if __name__ == '__main__':
    out, names = sys.argv[1], sys.argv[2:] or TEX + [SKY]
    os.makedirs(out, exist_ok=True)
    for n in names:
        f = json.loads(get(f'https://api.polyhaven.com/files/{n}'))
        if n.endswith('puresky'):
            save(f['hdri']['2k']['hdr']['url'], f'{out}/{n}.hdr')
        else:
            for k in ('Diffuse', 'Displacement', 'Rough', 'nor_gl'):
                save(f[k]['2k']['jpg']['url'], f'{out}/{n}_{k}.jpg')
