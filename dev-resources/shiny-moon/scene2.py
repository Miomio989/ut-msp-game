import numpy as np, os
from PIL import Image
from worldlib import *
import scene_a as A
D = A.D
def leaded_glass():
    rng = np.random.default_rng(4); H, Wd = 512, 256; yy, xx = np.mgrid[0:H, 0:Wd]
    cs = 32; u = (xx + yy) / cs; v = (xx - yy) / cs; cell = (np.floor(u).astype(int) * 131 + np.floor(v).astype(int) * 71)
    pal = np.array([[1.0, 0.66, 0.25], [0.95, 0.45, 0.18], [0.85, 0.12, 0.2], [0.98, 0.78, 0.4], [0.5, 0.2, 0.6], [0.2, 0.3, 0.7]])
    pick = (np.abs(cell) % 6); w = np.array([0.34, 0.2, 0.14, 0.2, 0.06, 0.06]); cdf = np.cumsum(w); r = (np.abs(cell * 7919) % 1000) / 1000.0; pick = np.searchsorted(cdf, r).clip(0, 5)
    col = pal[pick]; fu = np.abs(u - np.floor(u) - 0.5); fv = np.abs(v - np.floor(v) - 0.5); lead = (np.minimum(0.5 - fu, 0.5 - fv) < 0.045)
    bright = 0.8 + 0.2 * rng.random((H, Wd))[::1, ::1] * 0 + 0.15 * np.sin(xx * 0.05 + yy * 0.02)
    emis = np.where(lead[..., None], 0.03, col * bright[..., None]); diff = np.where(lead[..., None], 0.04, col * 0.55)
    return (diff * 255).astype(np.uint8), (np.clip(emis, 0, 1) * 255).astype(np.uint8)
def make_mats(W):
    T = lambda n, mx=1024: W.tex_file(D + n, mx, name=n)
    S = dict(trees=[], flames=[], lights=[], dyn=[], cand=[])
    S['stone'] = W.mat(flags=F_DOUBLE, t0=T('gothic_stone_wall_diff.png'), t2=T('gothic_stone_wall_norm.png'), nms=0.7, spec=0.2, gloss=40, wrap=0.25, base=(0.5, 0.48, 0.58), rim=0.08)
    S['stone2'] = W.mat(flags=F_DOUBLE, t0=T('gothic_stone_wall_diff.png'), spec=0.15, gloss=30, wrap=0.25, base=(0.55, 0.5, 0.56))
    S['facade_g'] = W.mat(t0=T('palace_facade_diff.png'), t1=T('palace_facade_emis.png'), emtex=2, emis=(0.85, 0.5, 0.24), t2=T('palace_facade_norm.png'), nms=0.5, spec=0.3, gloss=50, wrap=0.2, base=(0.38, 0.37, 0.46))
    S['marble'] = W.mat(t0=T('courtyard_marble_diff.png'), t2=T('courtyard_marble_norm.png'), nms=0.4, spec=0.6, gloss=100, refl=0.14, wrap=0.15, base=(0.85, 0.88, 1.0))
    S['marble_dim'] = W.mat(t0=T('courtyard_marble_diff.png'), spec=0.4, gloss=80, refl=0.08, wrap=0.15, base=(0.5, 0.5, 0.62))
    S['cobble'] = W.mat(flags=F_DOUBLE, t0=T('bridge_cobble_diff.png'), t2=T('bridge_cobble_norm.png'), nms=0.8, spec=0.2, gloss=40, wrap=0.2, base=(0.9, 0.9, 1.0))
    S['gold'] = W.mat(t0=T('gold_filigree_diff.png'), t2=T('gold_filigree_norm.png'), nms=0.5, spec=1.6, gloss=70, refl=0.3, wrap=0.2, base=(1.0, 0.85, 0.55))
    S['gold_flat'] = W.mat(base=(1.0, 0.78, 0.3), spec=1.7, gloss=80, refl=0.3, wrap=0.2)
    S['iron'] = W.mat(base=(0.07, 0.07, 0.09), spec=1.0, gloss=50, refl=0.2, wrap=0.2)
    S['slate'] = W.mat(flags=F_DOUBLE, t0=T('slate_diff.png'), spec=0.6, gloss=60, refl=0.12, rim=0.2, wrap=0.25, base=(0.8, 0.85, 1.1))
    S['grass'] = W.mat(t0=T('grass_diff.png'), spec=0.04, gloss=12, wrap=0.4, base=(0.55, 0.6, 0.45))
    S['rock'] = W.mat(t0=T('rock_diff.png'), t2=T('rock_norm.png'), nms=0.7, spec=0.05, gloss=20, wrap=0.3)
    S['bark'] = W.mat(t0=T('oak_bark_diff.png'), t2=T('oak_bark_norm.png'), nms=0.8, spec=0.05, gloss=16, wrap=0.3, base=(0.8, 0.75, 0.7))
    S['leaf'] = W.mat(t0=T('oak_foliage_rgba.png'), flags=F_ATEST | F_DOUBLE, aref=0.42, wrap=0.6, sss=0.7, spec=0.08, gloss=20, rim=-0.4, base=(0.8, 0.85, 0.7))
    S['rosebush'] = W.mat(t0=T('rose_bush_rgba.png'), flags=F_ATEST | F_DOUBLE, aref=0.42, wrap=0.6, sss=0.5, spec=0.08, gloss=20, rim=-0.4, base=(0.9, 0.9, 0.9))
    S['hedge'] = W.mat(base=(0.05, 0.11, 0.06), wrap=0.4, spec=0.0)
    S['water'] = W.mat(t0=T('water_diff.png'), t2=T('water_norm.png'), nms=0.7, spec=1.6, gloss=140, refl=0.6, wrap=0.1, su=0.012, sv=0.005, base=(0.9, 1.0, 1.0), fog=1.0)
    S['water_fx'] = W.mat(t0=T('water_diff.png'), t2=T('water_norm.png'), nms=0.5, spec=1.4, gloss=120, refl=0.45, wrap=0.1, su=0.05, sv=0.03, ba=0.8, flags=F_BLEND | F_NOCAST, base=(0.7, 1.1, 1.2))
    d, e = leaded_glass(); g0 = W.tex_arr('lead_d', d); g1 = W.tex_arr('lead_e', e)
    S['glass_win'] = W.mat(t0=g0, t1=g1, emtex=2, emis=(1.5, 0.85, 0.4), spec=0.5, gloss=60, base=(0.8, 0.8, 0.8), flags=F_NOCAST | F_DOUBLE)
    S['rose_glass'] = W.mat(t0=T('stained_glass_rose_diff.png'), t1=T('stained_glass_rose_emis.png'), emtex=2, emis=(2.0, 1.5, 1.1), spec=0.3, gloss=40, flags=F_NOCAST)
    S['sky'] = [W.tex_file(D + n, 4096, name=n) for n in ('sky_dusk.png', 'sky_gold.png', 'sky_crimson.png')]; W.sky_tex = S['sky'][0]
    S['T'] = T; return S
def build_scene(W):
    S = make_mats(W); A.build_exterior(W, S)
    try:
        import scene_b; scene_b.build_interior(W, S)
    except ImportError as e: print('no interior', e)
    S['nslots'] = 214 + len(S['dyn']); return S
