"""Loads a segment module and fills in what it leaves out (numpy only).   seg.load('demo'), '2' = seg2.py, or a path to a .py file"""
import importlib, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cam

DEFAULT = dict(BOLTS=[], GRADE={}, GRADES={}, FADES=[], TEXTURES=[], SKIES=['kloppenheim_07_puresky'], volumes=None, sparks=None, overlay=None, WORK='', NEEDS={})                                                        # NEEDS: {file in WORK: (first, last + 1) frames of the segment that are made from it}


def name(a): return f'seg{a}' if str(a).isdigit() else os.path.splitext(os.path.basename(str(a)))[0]


def load(a):
    if str(a).endswith('.py'): sys.path.insert(1, os.path.dirname(os.path.abspath(a)))
    m = importlib.import_module(name(a)); m.CUT = cam.Cut(m.SHOTS)
    for k, v in DEFAULT.items():
        if not hasattr(m, k): setattr(m, k, v)
    return m


def assets(m):
    """Every Poly Haven name the segment needs."""
    import fetch_assets as F
    return list(dict.fromkeys([*F.TEX, F.SKY, *m.TEXTURES, *m.SKIES]))


def argv(): return sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]


if __name__ == '__main__': print(*assets(load(argv()[0])))              # for make.sh
