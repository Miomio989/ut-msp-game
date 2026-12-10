"""Lilium Abyss - scenery: cliff garden, gothic bridge over the abyss, ivory palace,
candle-lit nave, roof terrace.  World axes: +x = east (toward palace), +z = south, y up.
Sun sets in the west (-x, azimuth 200 deg)."""
import numpy as np, os
from worldlib import *
from geo import *

D = '/tmp/work/textures/'
SUN_AZ = np.radians(200.0)
SUN_DIR = np.array([np.cos(SUN_AZ), 0.0, np.sin(SUN_AZ)])
Y_PAL = 8.0
Y_ROOF = 48.0

def sun_dir_el(el):
    return np.array([SUN_DIR[0] * np.cos(el), np.sin(el), SUN_DIR[2] * np.cos(el)])
def sky_yaw():
    return 0.0   # sky texture generated with sun azimuth 200 deg at u=SUN_AZ/2pi

def terrain_h(x, z):
    x = np.asarray(x, float); z = np.asarray(z, float)
    # garden plateau west, gorge, palace plateau east
    west = np.clip(-x / 6.0, 0, 1)
    east = np.clip((x - 92) / 8.0, 0, 1)
    base = -56.0 + 56.0 * np.maximum(west, east)
    # river banks / rocky walls
    bank = 6.0 * np.sin(z * 0.09 + x * 0.02) + 4.0 * np.sin(z * 0.21 - x * 0.05)
    base = base + bank * (1 - np.maximum(west, east))
    base += 2.5 * np.sin(x * 0.15 + 1.0) * (1 - west) * (1 - east)
    return base

def ground(x, z):
    x = np.asarray(x, float); z = np.asarray(z, float)
    g = terrain_h(x, z)
    # garden is flat
    g = np.where(x < -1.0, 0.0, g)
    # palace plateau flat
    g = np.where(x > 92.0, 0.0, g)
    # bridge deck
    g = np.where((x >= -1.0) & (x <= 93.0) & (np.abs(z) <= 10.5), 0.0, g)
    # palace floor
    g = np.where((x >= 140.0) & (x <= 215.0) & (np.abs(z) <= 18.0), Y_PAL, g)
    return g

def mat_setup(W):
    T = lambda n, mx=2048: W.tex_file(D + n, mx, name=n)
    S = dict(lights=[], flames=[], dyn=[], cand=[], trees=[], props={})
    S['stone'] = W.mat(flags=F_DOUBLE, t0=T('ivory_diff.png'), t2=T('ivory_norm.png'), nms=0.55, spec=0.18, gloss=34, wrap=0.22, base=(0.50, 0.46, 0.41), rim=0.05, fog=1.0, det=0.30, deta=0.55)
    S['stone_dark'] = W.mat(flags=F_DOUBLE, t0=T('ivory_dark_diff.png'), t2=T('ivory_dark_norm.png'), nms=0.6, spec=0.16, gloss=30, wrap=0.25, base=(0.40, 0.37, 0.35))
    S['marble'] = W.mat(t0=T('marble_white_diff.png'), t2=T('marble_white_norm.png'), nms=0.35, spec=0.65, gloss=110, refl=0.18, wrap=0.12, base=(0.72, 0.70, 0.66), det=0.4, deta=0.35)
    S['marble_b'] = W.mat(t0=T('marble_black_diff.png'), t2=T('marble_black_norm.png'), nms=0.35, spec=0.9, gloss=140, refl=0.30, wrap=0.08, base=(0.65, 0.65, 0.70))
    S['gold'] = W.mat(t0=T('gold_diff.png'), t2=T('gold_norm.png'), nms=0.7, spec=1.8, gloss=90, refl=0.35, wrap=0.15, base=(1.0, 0.86, 0.55))
    S['gold_flat'] = W.mat(base=(1.0, 0.80, 0.36), spec=2.0, gloss=100, refl=0.35, wrap=0.15)
    S['iron'] = W.mat(base=(0.05, 0.05, 0.07), spec=1.1, gloss=60, refl=0.25, wrap=0.2)
    S['wood'] = W.mat(flags=F_DOUBLE, t0=T('wood_diff.png'), t2=T('wood_norm.png'), nms=0.5, spec=0.35, gloss=40, wrap=0.2, base=(0.55, 0.46, 0.38))
    S['velvet'] = W.mat(flags=F_DOUBLE, t0=T('velvet_crimson_diff.png'), t2=T('velvet_crimson_norm.png'), nms=0.6, spec=0.22, gloss=24, wrap=0.3, base=(0.9, 0.85, 0.9))
    S['velvet_b'] = W.mat(flags=F_DOUBLE, t0=T('velvet_royal_diff.png'), t2=T('velvet_royal_norm.png'), nms=0.6, spec=0.25, gloss=26, wrap=0.3)
    S['carpet'] = W.mat(flags=F_DOUBLE, t0=T('velvet_crimson_diff.png'), t2=T('velvet_crimson_norm.png'), nms=0.5, spec=0.1, gloss=16, wrap=0.4, base=(1.0, 0.72, 0.62))
    S['glass'] = W.mat(t0=T('glass_lancet_diff.png'), t1=T('glass_lancet_emis.png'), emtex=2, emis=(1.5, 1.15, 0.85), spec=0.4, gloss=70, base=(0.85, 0.85, 0.85), flags=F_NOCAST | F_DOUBLE)
    S['glass_r'] = W.mat(t0=T('glass_rose_diff.png'), t1=T('glass_rose_emis.png'), emtex=2, emis=(1.7, 1.25, 0.95), spec=0.35, gloss=60, flags=F_NOCAST | F_DOUBLE)
    S['slate'] = W.mat(flags=F_DOUBLE, t0=T('slate_diff.png'), t2=T('slate_norm.png'), nms=0.5, spec=0.55, gloss=70, refl=0.12, rim=0.2, wrap=0.25, base=(0.9, 0.95, 1.15))
    S['grass'] = W.mat(t0=T('grass_diff.png'), t2=T('grass_norm.png'), nms=0.4, spec=0.06, gloss=14, wrap=0.4, base=(1.05, 1.10, 0.98), det=0.35, deta=0.22)
    S['rock'] = W.mat(t0=T('ivory_dark_diff.png'), t2=T('ivory_dark_norm.png'), nms=0.8, spec=0.08, gloss=20, wrap=0.35, base=(0.55, 0.53, 0.52))
    S['bark'] = W.mat(flags=F_DOUBLE, t0=T('wood_diff.png'), t2=T('wood_norm.png'), nms=0.8, spec=0.06, gloss=16, wrap=0.4, base=(1.6, 1.35, 1.15))
    S['leaf'] = W.mat(t0=T('foliage_dark_rgba.png'), flags=F_ATEST | F_DOUBLE, aref=0.42, wrap=0.7, sss=0.9, spec=0.08, gloss=20, rim=-0.2, base=(0.9, 1.0, 0.9))
    S['lily'] = W.mat(t0=T('lily_rgba.png'), flags=F_ATEST | F_DOUBLE, aref=0.4, wrap=0.6, sss=1.2, spec=0.1, gloss=24, rim=0.3, base=(1.1, 1.05, 1.0), emis=(0.10, 0.10, 0.12))
    S['hedge'] = W.mat(base=(0.05, 0.10, 0.06), wrap=0.4, spec=0.0)
    S['water'] = W.mat(t0=T('water_diff.png'), t2=T('water_norm.png'), nms=0.6, spec=1.7, gloss=150, refl=0.65, wrap=0.1, su=0.012, sv=0.005, base=(0.9, 1.0, 1.0), fog=1.0)
    S['paper'] = W.mat(t0=T('paper_fan_rgba.png'), flags=F_ATEST | F_DOUBLE, aref=0.35, spec=0.05, gloss=20, base=(1, 1, 1))
    S['bottle'] = W.mat(base=(0.06, 0.16, 0.09), spec=1.4, gloss=100, refl=0.3)
    S['glassware'] = W.mat(base=(0.85, 0.92, 0.95), spec=1.6, gloss=120, refl=0.35, ba=0.55, flags=F_BLEND | F_NOCAST)
    S['flame'] = W.mat(base=(1.0, 0.55, 0.2), emis=(3.2, 1.5, 0.45), flags=F_UNLIT | F_NOCAST | F_BLEND, ba=0.85)
    S['magic'] = W.mat(base=(0.8, 0.6, 1.0), emis=(2.0, 1.2, 3.0), flags=F_UNLIT | F_NOCAST | F_BLEND, ba=0.7)
    S['rune'] = W.mat(t0=T('rune_circle_rgba.png'), flags=F_ATEST | F_ADD | F_DOUBLE, aref=0.25, base=(1.4, 1.2, 1.6), emis=(0.5, 0.35, 0.9), wrap=0.5)
    S['gravel'] = W.mat(flags=F_DOUBLE, t0=T('gravel_diff.png'), spec=0.10, gloss=24, wrap=0.4, base=(0.85, 0.82, 0.78))
    S['plaster'] = W.mat(t0=T('plaster_diff.png'), t2=T('plaster_norm.png'), nms=0.4, spec=0.12, gloss=30, wrap=0.3, base=(0.52, 0.48, 0.43))
    S['sky'] = [W.tex_file(D + n, 4096, name=n) for n in ('sky_dusk.png', 'sky_gold.png', 'sky_crimson.png')]
    S['detail'] = W.tex_file(D + 'detail_noise.png', 512, name='detail_noise')
    W.sky_tex = S['sky'][0]
    S['T'] = T
    return S

# ---------------------------------------------------------------- helpers
def column(W, S, x, z, y0, h, r=1.5, mat='stone', cap=True, flutes=20):
    P = [(r * 1.45, 0.0), (r * 1.45, 0.18), (r * 1.15, 0.30), (r * 1.0, 0.55), (r * 0.94, h * 0.5), (r * 0.9, h - 1.1), (r * 1.08, h - 0.9), (r * 1.2, h - 0.55), (r * 1.3, h - 0.2), (r * 1.35, h)]
    V, N, UV, T = lathe(P, 24, c=(x, y0, z), uvs=2.0)
    W.add(V, N, UV, T, S[mat], name='column')
    if cap:
        g = MB(1.0)
        g.mesh(*lathe([(r * 1.36, h - 0.22), (r * 1.55, h - 0.16), (r * 1.55, h - 0.06), (r * 1.36, h)], 24, c=(x, y0, z), uvs=1.0))
        emit(W, g, S['gold'], 'colcap')

def gothic_opening(cx, y0, w, h, rise=0.55):
    return dict(cx=cx, hw=w / 2, ys=y0, yp=y0 + h - rise * w / 2, rise=rise * w / 2, pw=2.0, pointed=True)

def window_bay(W, S, x, y, z, w, h, facing=1, glass='glass', tracery=True):
    """recessed lancet window in a wall plane at x (facing -x if facing=-1)."""
    mb = MB(1.5)
    # reveal
    mb.mesh(*box((x + 0.35 * facing, y + h / 2, z), (0.7, h, w), uvs=1.2))
    emit(W, mb, S['stone_dark'], 'win_reveal')
    # glass plane
    V, N, UV, T = grid((x + 0.02 * facing, 0, z), w * 0.92, h * 0.92, 2, 3, uvs=1.0)
    V[:, 1] = y + h / 2 + V[:, 1] * 0  # keep plane vertical: rebuild
    # build vertical quad manually
    V = np.array([[x, y, z - w / 2], [x, y, z + w / 2], [x, y + h, z + w / 2], [x, y + h, z - w / 2]])
    N = np.tile([-facing, 0, 0], (4, 1)).astype(float)
    UV = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    T = np.array([[0, 1, 2], [0, 2, 3]])
    W.add(V, N, UV, T, S[glass], name='window_glass')
    if tracery:
        tm = MB(1.0)
        for k in (-0.33, 0.0, 0.33):
            tm.mesh(*box((x, y + h / 2, z + k * w), (0.14, h, 0.10), uvs=1.0))
        tm.mesh(*box((x, y + h * 0.62, z), (0.14, 0.10, w), uvs=1.0))
        emit(W, tm, S['stone'], 'tracery')

def balustrade(W, S, p0, p1, y, step=0.85, h=1.05, mat='stone'):
    p0 = np.array(p0, float); p1 = np.array(p1, float); L = np.linalg.norm(p1 - p0); d = (p1 - p0) / L; n = max(2, int(L / step)); mb = MB(1.6)
    bal = lathe([(0.10, 0), (0.14, 0.07), (0.085, 0.16), (0.10, 0.38), (0.15, 0.62), (0.09, 0.74), (0.12, h)], 8, uvs=0.9)
    for i in range(n + 1):
        c = p0 + d * (L * i / n); V, Nn, UV, T = bal; mb.mesh(V + np.array([c[0], y, c[2]]), Nn, UV, T)
    yaw = np.arctan2(d[0], d[2]); mid = (p0 + p1) / 2
    mb.mesh(*xform(box((0, 0, 0), (0.40, 0.16, L + 0.5), uvs=1.6), rot_y(yaw), (mid[0], y + h + 0.08, mid[2])))
    mb.mesh(*xform(box((0, 0, 0), (0.55, 0.18, L), uvs=1.6), rot_y(yaw), (mid[0], y + 0.09, mid[2])))
    emit(W, mb, S[mat], 'balustrade')

def lamp(W, S, x, y, z, h=3.6, k=1.0):
    P = [(0.20, 0), (0.20, 0.18), (0.11, 0.3), (0.065, 0.5), (0.065, h * 0.82), (0.10, h * 0.86), (0.06, h * 0.9), (0.045, h)]
    mb = MB(); mb.mesh(*lathe(P, 10, c=(x, y, z), uvs=1.0))
    mb.mesh(*lathe([(0.0, h * 0.9), (0.26, h * 0.97), (0.32, h * 1.03), (0.24, h * 1.12), (0.0, h * 1.12)], 12, c=(x, y, z), uvs=1.0))
    emit(W, mb, S['iron'], 'lamp')
    S['flames'].append((x, y + h * 1.02, z, 1.0))
    S['lights'].append(dict(p=(x, y + h * 1.04, z), c=(1.0, 0.52, 0.20), r=13.0, k=1.4 * k, ph=len(S['lights']) * 1.7))

def cypress(W, S, x, z, h=11.0, seed=0):
    rng = np.random.default_rng(seed)
    mb = MB(2.0)
    mb.mesh(*lathe([(0.0, 0), (0.16, 0.2), (0.10, 1.0), (0.06, h * 0.75), (0.0, h * 0.78)], 6, c=(x, 0, z), uvs=2.0))
    emit(W, mb, S['bark'], 'cyp_trunk')
    lv = MB(0.8)
    # stacked dark foliage cards, narrow flame shape
    for k in range(26):
        t = k / 25.0; yy = 1.2 + t * (h - 2.0); rr = (1.0 - t) ** 0.7 * (1.15 + 0.25 * np.sin(k * 2.1)) + 0.18
        for j in range(3):
            a = rng.uniform(0, 6.28) + j * 2.1; c = np.array([x + np.cos(a) * rr * 0.5, yy, z + np.sin(a) * rr * 0.5])
            V, N, UV, T, C = leaf_cards(c, rr * 0.55, 3, rng, size=(1.1, 2.4), bend=0.25, flat=0.15, tint=(0.55, 0.72, 0.58))
            lv.mesh(V, N, UV, T, C)
    emit(W, lv, S['leaf'], 'cypress')
    S['trees'].append((x, z, h))

def lily(W, S, x, y, z, h=0.9, sc=1.0, seed=0):
    rng = np.random.default_rng(seed)
    st = MB(0.6)
    st.mesh(*tube(np.array([[x, y, z], [x + 0.03, y + h * 0.6, z + 0.02], [x + 0.02, y + h, z]]), np.array([0.018, 0.014, 0.010]), 4, 0.5))
    emit(W, st, S['hedge'], 'lily_stem')
    mb = MB(0.5)
    c = np.array([x + 0.02, y + h, z])
    for k in range(6):
        a = k * 6.283 / 6 + rng.uniform(-0.2, 0.2)
        d = np.array([np.cos(a), 0.55, np.sin(a)]); d /= np.linalg.norm(d)
        side = np.cross(d, [0, 1, 0]); side /= np.linalg.norm(side)
        p0 = c; p1 = c + d * 0.14 * sc + side * 0.065 * sc + [0, 0.06, 0]; p2 = c + d * 0.22 * sc + [0, 0.10, 0]; p3 = c + d * 0.15 * sc - side * 0.065 * sc + [0, 0.06, 0]
        mb.quad(p0, p1, p2, p3, col=(1.0, 0.98, 0.94, 1.0), uv=np.array([[0, 0], [0, 1], [1, 1], [1, 0]]))
    emit(W, mb, S['lily'], 'lily')

def statue(W, S, x, y, z, yaw=0.0, sc=1.0, wings=True):
    """stylised robed angel: lathe gown with folds, torso, head, arms, swept wings."""
    R = rot_y(yaw)
    def put(P, N, UV, T, mat, col=None):
        V2 = P @ R.T + np.array([x, y, z]); N2 = N @ R.T
        W.add(V2, N2, UV, T, S[mat], col=col, name='statue')
    prof = [(0.0, 0.0), (0.85, 0.0), (0.78, 0.10), (0.55, 0.35), (0.42, 0.9), (0.34, 1.5), (0.30, 2.0), (0.26, 2.35), (0.30, 2.55), (0.20, 2.7), (0.0, 2.72)]
    V, N, UV, T = lathe([(r * sc, yy * sc) for r, yy in prof], 16, uvs=1.2)
    # fold modulation
    ang = np.arctan2(V[:, 2], V[:, 0]); rr = np.hypot(V[:, 0], V[:, 2])
    k = 1 + 0.06 * np.sin(ang * 9 + V[:, 1] * 1.7)
    V[:, 0] *= k; V[:, 2] *= k
    put(V, N, UV, T, 'stone')
    # head + hood
    hv, hn, hu, ht = lathe([(0.0, 0), (0.17, 0.05), (0.22, 0.16), (0.20, 0.30), (0.12, 0.38), (0.0, 0.40)], 12, c=(0, 2.75 * sc, 0), uvs=0.6)
    put(hv, hn, hu, ht, 'stone')
    # arms (tubes)
    for sg in (-1, 1):
        p = np.array([[sg * 0.22, 2.45, 0.05], [sg * 0.55, 2.25, 0.15], [sg * 0.72, 1.95, 0.30], [sg * 0.78, 1.75, 0.42]]) * sc
        av, an, au, at = tube(p, np.array([0.10, 0.085, 0.07, 0.055]) * sc, 6, 0.8)
        put(av, an, au, at, 'stone')
    if wings:
        for sg in (-1, 1):
            for k in range(7):
                t = k / 6.0
                root = np.array([sg * 0.10, 2.55 - t * 0.55, -0.10]) * sc
                tip = np.array([sg * (0.9 + 0.5 * t), 2.9 - t * 1.5, -0.55 - 0.25 * t]) * sc
                mid = (root + tip) / 2 + np.array([0, 0.25, -0.1]) * sc
                pth = bez(root, root + (mid - root) * 0.7, mid, tip, 6)
                wv, wn, wu, wt = tube(pth, np.linspace(0.16, 0.02, 6) * sc, 4, 0.5)
                put(wv, wn, wu, wt, 'stone')

def banner(W, S, x, y, z, w=1.6, h=5.0, yaw=0.0, mat='velvet'):
    R = rot_y(yaw); V = []; N = []; UV = []; T = []
    nx, ny = 6, 10
    for j in range(ny + 1):
        for i in range(nx + 1):
            u = i / nx; v = j / ny
            px = (u - 0.5) * w + 0.06 * np.sin(v * 7 + u * 3)
            py = -v * h + 0.10 * np.sin(u * 9)
            pz = 0.05 * np.sin(v * 5 + u * 4)
            V.append([px, py, pz]); N.append([0, 0, -1]); UV.append([u, 1 - v])
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            T += [[a, a + 1, a + nx + 2], [a, a + nx + 2, a + nx + 1]]
    V = np.array(V) @ R.T + np.array([x, y, z]); N = np.array(N) @ R.T
    W.add(V, N, np.array(UV), np.array(T), S[mat], name='banner')
    # gold rod
    gm = MB(0.5); gm.mesh(*lathe([(0.05, 0), (0.05, w + 0.2)], 6, c=(x, y + 0.02, z), uvs=0.5))
    emit(W, gm, S['gold_flat'], 'banner_rod')

def chandelier(W, S, x, y, z, r=1.6, drop=3.0):
    mb = MB(0.8)
    mb.mesh(*lathe([(r, 0), (r * 0.92, 0.12), (r * 0.7, 0.30), (r * 0.55, 0.55), (r * 0.35, 0.7), (0.0, 0.72)], 16, c=(x, y, z), uvs=0.8))
    # ring
    ring = lathe([(r * 0.98, 0.0), (r * 1.02, 0.05), (r * 1.02, 0.12), (r * 0.98, 0.16)], 24, c=(x, y, z), uvs=0.6)
    mb.mesh(*ring)
    for k in range(8):
        a = k * 6.283 / 8; cx = x + np.cos(a) * r; cz = z + np.sin(a) * r
        mb.mesh(*lathe([(0.0, 0.0), (0.05, 0.02), (0.05, 0.30), (0.0, 0.32)], 6, c=(cx, y + 0.1, cz), uvs=0.3))
    emit(W, mb, S['gold'], 'chandelier')
    for k in range(8):
        a = k * 6.283 / 8; cx = x + np.cos(a) * r; cz = z + np.sin(a) * r
        S['flames'].append((cx, y + 0.55, cz, 0.7))
        S['lights'].append(dict(p=(cx, y + 0.5, cz), c=(1.0, 0.60, 0.26), r=22.0, k=5.0, ph=k * 1.3, grp='chand'))
    # chain
    cm = MB(0.3); cm.mesh(*tube(np.array([[x, y + 0.7, z], [x, y + 0.7 + drop, z]]), np.array([0.035, 0.035]), 4, 0.3))
    emit(W, cm, S['iron'], 'chain')

# ================================================================ GARDEN
def oak(W, S, x, z, sc=1.0, seed=0):
    rng = np.random.default_rng(seed)
    base = np.array([x, 0.0, z]); h1 = 9.0 * sc
    tp = bez(base, base + [0.6 * sc, h1 * 0.35, 0.3], base + [-0.8 * sc, h1 * 0.75, 0.2], base + [0.3 * sc, h1, 0], 28)
    s_ = np.linspace(0, 1, 28); r = sc * (0.62 + 0.55 * (1 - s_) ** 1.7 + 0.85 * np.exp(-s_ * 12))
    bark = MB(2.5); bark.mesh(*tube(tp, r, 12, 2.5))
    for k in range(6):
        a = rng.uniform(0, 6.28) + k * 1.05; d = np.array([np.cos(a), 0, np.sin(a)])
        pr = bez(base + d * 3.0 * sc + [0, -0.4, 0], base + d * 2.0 * sc + [0, 0.1, 0], base + d * 1.2 * sc + [0, 1.0 * sc, 0], base + [0, 2.4 * sc, 0] + d * 0.3, 6)
        bark.mesh(*tube(pr, np.linspace(0.26, 0.7, 6) * sc, 6, 2.5))
    top = tp[-1]; crowns = []
    for k in range(7):
        a = k * 0.9 + rng.uniform(0, 0.5); d = np.array([np.cos(a), 0, np.sin(a)]); up = rng.uniform(1.0, 2.0) * sc; ln = rng.uniform(6.0, 9.0) * sc
        st = top + [0, -rng.uniform(0, 2.4) * sc, 0]; en = st + d * ln + [0, up * 1.6, 0]
        pr = bez(st, st + d * ln * 0.3 + [0, up * 1.0, 0], st + d * ln * 0.7 + [0, up * 0.9 + 0.4, 0], en, 8)
        bark.mesh(*tube(pr, np.linspace(0.42, 0.10, 8) * sc, 6, 2.5)); crowns.append((en, 5.0 * sc)); crowns.append((pr[4] + [0, 1.2 * sc, 0], 4.0 * sc))
    crowns.append((top + [0, 3.4 * sc, 0], 5.8 * sc))
    leaves = MB(1.0)
    for c, rr in crowns:
        V, N, UV, T, C = leaf_cards(c, rr * 1.15, 52, rng, size=(2.6 * sc, 3.8 * sc), flat=0.85, tint=(1.0, rng.uniform(0.92, 1.05), rng.uniform(0.72, 0.9)))
        leaves.mesh(V, N, UV, T, C)
    emit(W, bark, S['bark'], 'oakbark'); emit(W, leaves, S['leaf'], 'oakleaf')
    S['trees'].append((x, z, sc))

def build_garden(W, S):
    rng = np.random.default_rng(11)
    # paths (flat gravel ribbons)
    pm = MB(3.0)
    for (x0, x1, z0, z1) in [(-62, 2, -2.6, 2.6), (-34, -26, -22, 26), (-62, -30, 6.5, 9.5)]:
        V, N, UV, T = box(((x0 + x1) / 2, 0.03, (z0 + z1) / 2), (x1 - x0, 0.06, z1 - z0), uvs=2.5)
        pm.mesh(V, N, UV, T)
    emit(W, pm, S['gravel'], 'paths')
    # pond
    px, pz = -48.0, 14.0
    rim = MB(2.0)
    ring = lathe([(10.5, 0.0), (10.5, 0.35), (9.9, 0.42), (9.9, 0.12)], 40, c=(px, 0, pz), uvs=1.5)
    V, N, UV, T = ring; V[:, 2] = (V[:, 2] - pz) * 0.66 + pz
    rim.mesh(V, N, UV, T)
    emit(W, rim, S['stone'], 'pond_rim')
    V, N, UV, T = lathe([(0.0, 0.0), (9.9, 0.0)], 40, c=(px, 0.02, pz), uvs=4.0)
    V[:, 2] = (V[:, 2] - pz) * 0.66 + pz
    W.add(V, np.tile([0, 1, 0], (len(V), 1)), np.stack([V[:, 0], V[:, 2]], 1) / 4.0, T, S['water'], name='pond')
    # lily pads + blooms
    for k in range(26):
        a = rng.uniform(0, 6.28); rr = rng.uniform(1.5, 8.5); lx = px + np.cos(a) * rr; lz = pz + np.sin(a) * rr * 0.66
        lily(W, S, lx, 0.02, lz, rng.uniform(0.35, 0.7), rng.uniform(0.35, 0.6), seed=k)
    # stone bench
    bx, bz = -30.0, 6.0
    bm = MB(1.2)
    bm.mesh(*box((bx, 0.45, bz), (3.2, 0.12, 0.72), uvs=1.2))
    for sx in (-1.35, 1.35):
        bm.mesh(*box((bx + sx, 0.22, bz), (0.26, 0.44, 0.62), uvs=1.0))
        bm.mesh(*box((bx + sx, 0.05, bz), (0.36, 0.10, 0.72), uvs=1.0))
    emit(W, bm, S['stone'], 'bench')
    # oaks + cypress
    for (x, z, sc, sd) in [(-66, -30, 1.15, 1), (-70, 26, 1.0, 2), (-52, -38, 0.9, 3), (-40, 34, 1.05, 4), (-72, -2, 0.95, 5), (-24, -34, 0.85, 6)]:
        oak(W, S, x, z, sc, sd)
    for (x, z, h, sd) in [(-12, 30, 12, 1), (-12, -30, 11, 2), (-36, 22, 10, 3), (-36, -22, 10, 4), (-58, 16, 9, 5), (-58, -16, 9, 6)]:
        cypress(W, S, x, z, h, sd)
    # rose bushes / flower beds
    rb = MB(0.8)
    for k in range(120):
        x = rng.uniform(-64, -4); z = rng.uniform(-38, 38)
        if np.hypot(x - px, (z - pz) / 0.66) < 11 or abs(z) < 3.5 or abs(z - 8) < 1.5: continue
        V, N, UV, T, C = leaf_cards((x, 0.35, z), 0.55, 5, rng, size=(0.7, 1.1), flat=0.5, tint=(0.85, 0.95, 0.8))
        rb.mesh(V, N, UV, T, C)
    emit(W, rb, S['leaf'], 'groundcover')
    # statues
    statue(W, S, -18, 0, -18, yaw=0.4, sc=1.5)
    statue(W, S, -6.5, 0, -13.5, yaw=0.9, sc=1.3)
    statue(W, S, -6.5, 0, 13.5, yaw=-0.9, sc=1.3)
    # lamps
    for (x, z) in [(-20, 10), (-20, -10), (-52, -6), (-52, 30)]:
        lamp(W, S, x, 0, z, 3.8)
    # balustrade at cliff edge
    balustrade(W, S, (-0.2, 0, -44), (-0.2, 0, -11), 0.0)
    balustrade(W, S, (-0.2, 0, 11), (-0.2, 0, 44), 0.0)
    # roses on arbors
    am = MB(1.0)
    for z in (-12, 12):
        for k in range(7):
            t = k / 6; a = np.pi * t
            am.mesh(*tube(np.array([[-6.0 + 0.2 * np.cos(a), 2.6 * np.sin(a) + 0.2, z], [-6.0 + 0.2 * np.cos(a), 2.6 * np.sin(a) + 0.2, z + 0.1]]), np.array([0.06, 0.06]), 4, 0.5))
    emit(W, am, S['wood'], 'arbor')
    # lily bed near bench
    for k in range(20):
        lily(W, S, bx + rng.uniform(-3, 3), 0, bz + rng.uniform(-1.5, 2.0), rng.uniform(0.4, 0.8), 0.6, seed=100 + k)

# ================================================================ BRIDGE
def build_bridge(W, S):
    x0, x1 = 0.0, 92.0; Wd = 20.0
    # deck
    dm = MB(2.0)
    dm.mesh(*box(((x0 + x1) / 2, -0.45, 0), (x1 - x0, 0.9, Wd), uvs=3.0))
    emit(W, dm, S['stone_dark'], 'bridge_deck')
    # spandrel walls with 4 arches
    ops = []
    for k in range(4):
        cx = 11.5 + k * 23.0
        ops.append(dict(cx=cx, hw=9.2, ys=-24.0, yp=-20.5, rise=19.5, pw=1.5, pointed=True))
    for zside in (-1, 1):
        wl = wall(x0, x1, -24.0, -0.4, 1.4, ops, uvs=3.0, step=1.2, col=(0.95, 0.92, 0.86, 1))
        emit(W, mb_place(wl, (0, 0, zside * (Wd / 2 - 0.7)), 0), S['stone'], 'bridge_spandrel')
    # arch soffits
    am = MB(1.5)
    for o in ops:
        for sg in (-1, 1):
            zc = sg * (Wd / 2 - 0.7)
            pts = []
            for k in range(17):
                u = k / 16.0; xx = o['cx'] - o['hw'] + 2 * o['hw'] * u
                yy = o['yp'] + o['rise'] * (max(0.0, 1 - (abs(xx - o['cx']) / o['hw']) ** 2)) ** 0.5
                pts.append([xx, yy, zc])
            am.mesh(*tube(np.array(pts), np.full(len(pts), 0.35), 5, 1.0))
    emit(W, am, S['stone'], 'arch_rings')
    # piers
    for k in range(3):
        x = 23.0 + k * 23.0
        pm = MB(2.0)
        pm.mesh(*box((x, -36, 0), (7.0, 30.0, 15.0), uvs=3.0))
        pm.mesh(*box((x, -49, 0), (9.0, 4.0, 18.0), uvs=3.0))
        emit(W, pm, S['stone_dark'], 'pier')
        # cutwater
        cm = MB(1.0)
        for sg in (-1, 1):
            V, N, UV, T = lathe([(0, 0), (3.0, 0), (3.0, 1.0), (0, 1.0)], 4, c=(x, -20, sg * 9.0), uvs=1.0)
            cm.mesh(V, N, UV, T)
        emit(W, cm, S['stone'], 'cutwater')
    # parapets
    balustrade(W, S, (x0 + 1.0, 0, -Wd / 2 + 0.7), (x1 - 1.0, 0, -Wd / 2 + 0.7), 0.0, h=1.15)
    balustrade(W, S, (x0 + 1.0, 0, Wd / 2 - 0.7), (x1 - 1.0, 0, Wd / 2 - 0.7), 0.0, h=1.15)
    # statues on pedestals
    for x in (14.0, 37.0, 60.0, 83.0):
        for sg in (-1, 1):
            pm = MB(1.5); pm.mesh(*box((x, 0.75, sg * (Wd / 2 - 0.75)), (1.6, 1.5, 1.6), uvs=1.2)); emit(W, pm, S['stone'], 'pedestal')
            statue(W, S, x, 1.5, sg * (Wd / 2 - 0.75), yaw=np.pi / 2 * (1 if sg > 0 else -1), sc=1.15)
    for x in (26.0, 49.0, 72.0):
        for sg in (-1, 1):
            lamp(W, S, x, 0, sg * (Wd / 2 - 0.9), 3.2, 1.1)
    # river
    V, N, UV, T = grid((0, 0, 0), 400, 90, 40, 9, uvs=8.0)
    W.add(V + np.array([40, -50.0, 0]), N, UV, T, S['water'], name='river')

# ================================================================ PALACE EXTERIOR
def tower(W, S, x, z, w=20.0, h=100.0, spire=42.0, mat='stone'):
    mb = MB(3.0)
    mb.mesh(*box((x, h / 2, z), (w, h, w), uvs=3.0))
    # corner buttresses
    for sx in (-1, 1):
        for sz in (-1, 1):
            mb.mesh(*box((x + sx * w / 2, h / 2, z + sz * w / 2), (3.2, h, 3.2), uvs=2.0))
    # corbelled gallery
    mb.mesh(*box((x, h - 1.0, z), (w + 3.0, 2.0, w + 3.0), uvs=2.0))
    mb.mesh(*box((x, h + 0.2, z), (w + 1.0, 1.2, w + 1.0), uvs=2.0))
    emit(W, mb, S[mat], 'tower')
    # spire
    sp = MB(2.0)
    P = [(w * 0.62, 0), (w * 0.60, 2.0), (w * 0.40, spire * 0.35), (w * 0.22, spire * 0.7), (0.0, spire)]
    sp.mesh(*lathe(P, 8, c=(x, h + 1.2, z), uvs=3.0))
    emit(W, sp, S['slate'], 'spire')
    gm = MB(0.6); gm.mesh(*lathe([(0.0, 0), (0.5, 0.4), (0.2, 0.8), (0.0, 1.2)], 6, c=(x, h + 1.2 + spire, z), uvs=0.4)); emit(W, gm, S['gold_flat'], 'finial')
    # lancet windows
    for yy in (h * 0.35, h * 0.58, h * 0.78):
        for sg in (-1, 1):
            window_bay(W, S, x + sg * (w / 2 + 0.02), yy, z, 2.6, 7.0, facing=sg, glass='glass')

def build_palace(W, S):
    X = 140.0; H = 85.0; ZW = 65.0
    ops = [gothic_opening(0, 8.0, 20.0, 30.0, 0.5), gothic_opening(-30, 8.0, 11.0, 19.0, 0.5), gothic_opening(30, 8.0, 11.0, 19.0, 0.5)]
    wl = wall(-ZW, ZW, 0.0, H, 3.0, ops, uvs=4.0, step=1.5, col=(1.0, 0.97, 0.92, 1))
    emit(W, mb_place(wl, (X, 0, 0), np.pi / 2), S['stone'], 'facade')
    # portal frames + gold
    for o in ops:
        fm = MB(1.0)
        for sg in (-1, 1):
            fm.mesh(*box((X - 1.6, (o['ys'] + o['yp']) / 2, o['cx'] + sg * (o['hw'] + 0.5)), (1.4, o['yp'] - o['ys'], 1.0), uvs=1.2))
        fm.mesh(*box((X - 1.6, o['yp'] + o['rise'] * 0.6, o['cx']), (1.4, 1.2, o['hw'] * 2 + 1.0), uvs=1.2))
        emit(W, fm, S['gold'], 'portal_frame')
    # rose window
    ry = 55.0; rr = 13.0
    V, N, UV, T = lathe([(0.0, 0), (rr, 0)], 48, c=(X - 0.1, ry, 0), uvs=1.0)
    V[:, 0] = X - 0.1; V[:, 1] = ry + V[:, 1] * 0 + 0
    # build disc in yz plane
    ang = np.linspace(0, 6.283, 49); Vd = np.stack([np.full_like(ang, X - 1.75), ry + np.sin(ang) * rr, np.cos(ang) * rr], 1)
    Nd = np.tile([-1, 0, 0], (len(Vd), 1)).astype(float); UVd = np.stack([Vd[:, 2] / (2 * rr) + 0.5, Vd[:, 1] / (2 * rr) + 0.5], 1)
    Td = np.array([[0, i, i + 1] for i in range(1, len(Vd) - 1)])
    W.add(Vd, Nd, UVd, Td, S['glass_r'], name='rose_glass')
    tm = MB(0.8)
    for k in range(12):
        a = k * 6.283 / 12
        p0 = np.array([X - 2.05, ry, 0]); p1 = np.array([X - 2.05, ry + np.sin(a) * rr, np.cos(a) * rr])
        tm.mesh(*tube(np.array([p0, p1]), np.array([0.22, 0.16]), 5, 0.6))
    for r_ in (rr * 0.35, rr * 0.68, rr * 0.98):
        ring = lathe([(r_, 0), (r_, 0.5)], 40, c=(0, 0, 0), uvs=0.6)
        Vr, Nr, UVr, Tr = ring; Vr = np.stack([np.full(len(Vr), X - 2.05), ry + Vr[:, 1], Vr[:, 0]], 1)
        tm.mesh(Vr, Nr, UVr, Tr)
    emit(W, tm, S['stone'], 'rose_tracery')
    # buttresses
    for z in (-48, -18, 18, 48):
        bm = MB(2.0)
        bm.mesh(*box((X + 1.0, 26, z), (4.5, 52, 4.0), uvs=3.0))
        bm.mesh(*lathe([(0.0, 52), (2.6, 52), (2.0, 56), (0.0, 58)], 4, c=(X + 1.0, 0, z), uvs=1.5))
        emit(W, bm, S['stone'], 'buttress')
    # gold band
    gm = MB(0.8)
    gm.mesh(*box((X - 1.7, 44.0, 0), (0.5, 1.0, ZW * 2), uvs=1.5))
    gm.mesh(*box((X - 1.7, 78.0, 0), (0.5, 1.2, ZW * 2), uvs=1.5))
    emit(W, gm, S['gold_flat'], 'facade_band')
    # towers
    tower(W, S, X + 10, -52, 20, 104, 44)
    tower(W, S, X + 10, 52, 20, 104, 44)
    tower(W, S, X + 12, -30, 13, 78, 30, 'stone_dark')
    tower(W, S, X + 12, 30, 13, 78, 30, 'stone_dark')
    # nave walls + clerestory + roof
    for sg in (-1, 1):
        ww = wall(142, 215, 0, 46.0, 2.5, [], uvs=4.0, step=2.0, col=(0.98, 0.95, 0.9, 1))
        emit(W, mb_place(ww, (0, 0, sg * 18.0), 0 if sg > 0 else np.pi), S['stone'], 'nave_wall')
    # flying buttresses
    for x in range(150, 211, 12):
        for sg in (-1, 1):
            bm = MB(1.2)
            bm.mesh(*box((x, 24, sg * 26), (3.0, 48, 3.0), uvs=2.0))
            pth = bez(np.array([x, 40, sg * 18]), np.array([x, 46, sg * 22]), np.array([x, 46, sg * 25]), np.array([x, 40, sg * 26]), 8)
            bm.mesh(*tube(pth, np.full(8, 0.55), 5, 1.0))
            emit(W, bm, S['stone'], 'flying_buttress')
    # slate roof
    rm = MB(3.0)
    for sg in (-1, 1):
        rm.quad((142, 46, 0), (215, 46, 0), (215, 62, sg * 20), (142, 62, sg * 20), col=(0.9, 0.95, 1.1, 1))
        rm.quad((142, 62, sg * 20), (215, 62, sg * 20), (215, 46, 0), (142, 46, 0), col=(0.9, 0.95, 1.1, 1))
    emit(W, rm, S['slate'], 'nave_roof')
    # facade statues in niches
    for z in (-40, -12, 12, 40):
        statue(W, S, X - 1.8, 33.0, z, yaw=np.pi / 2, sc=1.4, wings=False)

# ================================================================ INTERIOR
def ribbed_vault(W, S, x0, x1, z0, z1, y_apex, y_spring):
    nx, nz = 12, 24
    xs = np.linspace(x0, x1, nx + 1); zs = np.linspace(z0, z1, nz + 1)
    V = []; N = []; UV = []; T = []
    for j, z in enumerate(zs):
        for i, x in enumerate(xs):
            u = abs(z) / max(abs(z1), 1e-6)
            y = y_apex - (y_apex - y_spring) * u ** 1.7
            V.append([x, y, z]); UV.append([x / 6.0, z / 6.0])
    for j in range(nz):
        for i in range(nx):
            a = j * (nx + 1) + i
            T += [[a, a + 1, a + nx + 2], [a, a + nx + 2, a + nx + 1]]
    V = np.array(V); T = np.array(T)
    # normals from surface
    e1 = V[T[:, 1]] - V[T[:, 0]]; e2 = V[T[:, 2]] - V[T[:, 0]]
    Nn = np.cross(e1, e2); Nn /= np.linalg.norm(Nn, axis=1, keepdims=True) + 1e-9
    # face down (interior)
    if Nn[0, 1] > 0: Nn = -Nn
    # vertex normals: average
    VN = np.zeros_like(V)
    for k in range(3): np.add.at(VN, T[:, k], Nn)
    VN /= np.linalg.norm(VN, axis=1, keepdims=True) + 1e-9
    W.add(V, VN, np.array(UV), T, S['plaster'], name='vault')
    # ribs
    rm = MB(0.8)
    for x in np.linspace(x0, x1, 7):
        pts = []
        for z in np.linspace(z0, z1, 15):
            u = abs(z) / abs(z1); y = y_apex - (y_apex - y_spring) * u ** 1.7
            pts.append([x, y - 0.25, z])
        rm.mesh(*tube(np.array(pts), np.full(len(pts), 0.28), 5, 0.8))
    emit(W, rm, S['stone'], 'vault_ribs')

def build_interior(W, S):
    X0, X1 = 140.0, 215.0; Z = 18.0; Y = Y_PAL
    # floor
    V, N, UV, T = grid((0, 0, 0), X1 - X0, 2 * Z, 40, 12, uvs=4.0)
    W.add(V + np.array([(X0 + X1) / 2, Y, 0]), N, UV, T, S['marble'], name='nave_floor')
    # carpet
    V, N, UV, T = grid((0, 0, 0), 70, 7.0, 30, 3, uvs=3.0)
    W.add(V + np.array([172, Y + 0.02, 0]), N, UV, T, S['carpet'], name='carpet')
    # columns
    for x in np.linspace(150, 210, 6):
        for sg in (-1, 1):
            column(W, S, x, sg * 10.0, Y, 36.0, 1.45)
    # arcade arches between columns
    am = MB(1.0)
    for sg in (-1, 1):
        for x in np.linspace(156, 204, 5):
            pth = bez(np.array([x - 6, Y + 30, sg * 10]), np.array([x - 6, Y + 36, sg * 10]), np.array([x + 6, Y + 36, sg * 10]), np.array([x + 6, Y + 30, sg * 10]), 10)
            am.mesh(*tube(pth, np.full(10, 0.35), 5, 1.0))
    emit(W, am, S['stone'], 'arcade')
    # vault
    ribbed_vault(W, S, X0 + 2, X1 - 2, -Z, Z, Y + 40, Y + 30)
    # side walls with clerestory windows
    for sg in (-1, 1):
        ww = wall(X0, X1, Y, Y + 38.0, 1.6, [], uvs=4.0, step=2.0, col=(0.95, 0.92, 0.88, 1))
        emit(W, mb_place(ww, (0, 0, sg * Z), 0 if sg > 0 else np.pi), S['stone'], 'interior_wall')
        for x in np.linspace(148, 208, 6):
            window_bay(W, S, 0, Y + 26, 0, 3.0, 9.0, facing=sg, glass='glass')
    # great east window
    window_bay(W, S, X1 - 0.5, Y + 8, 0, 18.0, 26.0, facing=-1, glass='glass_r')
    # chandeliers
    for x in (160, 180, 200):
        chandelier(W, S, x, Y + 24, 0, 1.8, 6.0)
    # long table
    tm = MB(2.0)
    tx0, tx1 = 164.0, 206.0; ty = Y + 1.05
    tm.mesh(*box(((tx0 + tx1) / 2, ty, 0), (tx1 - tx0, 0.14, 4.4), uvs=2.0))
    tm.mesh(*box(((tx0 + tx1) / 2, ty - 0.55, 0), (tx1 - tx0 - 2.0, 0.9, 3.4), uvs=2.0))
    for x in np.linspace(tx0 + 2, tx1 - 2, 6):
        for sg in (-1, 1):
            tm.mesh(*box((x, ty - 0.55, sg * 1.9), (0.28, 1.1, 0.28), uvs=1.0))
    emit(W, tm, S['wood'], 'table')
    # tablecloth runner
    V, N, UV, T = grid((0, 0, 0), tx1 - tx0 - 1.0, 2.0, 24, 2, uvs=2.0)
    W.add(V + np.array([(tx0 + tx1) / 2, ty + 0.08, 0]), N, UV, T, S['velvet'], name='runner')
    # chairs
    cm = MB(1.0)
    for x in np.linspace(tx0 + 2, tx1 - 2, 7):
        for sg in (-1, 1):
            cm.mesh(*box((x, Y + 0.45, sg * 3.0), (0.55, 0.08, 0.55), uvs=0.8))
            cm.mesh(*box((x, Y + 0.85, sg * 3.25), (0.55, 0.75, 0.08), uvs=0.8))
            for sx in (-0.22, 0.22):
                for sz in (-0.22, 0.22): cm.mesh(*box((x + sx, Y + 0.22, sg * 3.0 + sz), (0.07, 0.44, 0.07), uvs=0.5))
    emit(W, cm, S['wood'], 'chairs')
    # tableware: plates, goblets, candelabra, bottles
    pm = MB(0.6)
    for x in np.linspace(tx0 + 3, tx1 - 3, 7):
        for sg in (-1, 1):
            pm.mesh(*lathe([(0.0, 0), (0.24, 0), (0.26, 0.03), (0.22, 0.05), (0.0, 0.05)], 12, c=(x, ty + 0.10, sg * 1.2), uvs=0.3))
            pm.mesh(*lathe([(0.0, 0), (0.05, 0.02), (0.06, 0.12), (0.04, 0.16), (0.07, 0.18), (0.0, 0.18)], 8, c=(x + 0.5, ty + 0.10, sg * 0.9), uvs=0.2))
    emit(W, pm, S['gold_flat'], 'tableware')
    # candelabra on table
    for x in (172, 184, 196):
        cm2 = MB(0.4)
        cm2.mesh(*lathe([(0.0, 0), (0.35, 0.02), (0.12, 0.1), (0.08, 0.8), (0.22, 0.9), (0.0, 0.95)], 8, c=(x, ty + 0.1, 0), uvs=0.4))
        emit(W, cm2, S['gold'], 'candelabrum')
        for k in range(3):
            S['flames'].append((x + (k - 1) * 0.22, ty + 1.1, 0, 0.5))
            S['lights'].append(dict(p=(x + (k - 1) * 0.22, ty + 1.05, 0), c=(1.0, 0.60, 0.26), r=12.0, k=3.0, ph=k * 2.1, grp='table'))
    # banners on walls
    for x in (156, 176, 196):
        for sg in (-1, 1):
            banner(W, S, x, Y + 30, sg * 17.0, 2.2, 7.0, 0 if sg > 0 else np.pi)
    # doors (two leaves) skinned to slots 214/215
    for sg, slot in ((-1, 214), (1, 215)):
        dm = MB(1.5)
        dm.mesh(*box((0, 13.0, 0), (0.4, 26.0, 9.8), uvs=2.0))
        for yy in (6, 13, 20):
            dm.mesh(*box((-0.25, yy, 0), (0.2, 5.0, 7.6), uvs=1.5))
        g = dm.get(); V, N, UV, T, C = g
        V = V @ rot_y(np.pi / 2).T + np.array([X0 - 1.2, 0, sg * 5.1]); N = N @ rot_y(np.pi / 2).T
        W.add(V, N, UV, T, S['wood'], col=C, skin=(np.full((len(V), 4), slot, np.uint16), np.ones((len(V), 4), np.float32)), name='door_leaf')
    # curtains at the great east window (slots 216/217)
    for sg, slot in ((-1, 216), (1, 217)):
        cm = MB(1.0); nx, ny = 8, 12; V = []; N = []; UV = []; T = []
        for j in range(ny + 1):
            for k in range(nx + 1):
                u = k / nx; v = j / ny
                zz = sg * (9.0 - u * 8.0); yy = Y + v * 26.0
                xx = X1 - 0.6 + 0.10 * np.sin(u * 9 + v * 2) + 0.05 * np.sin(v * 11)
                V.append([xx, yy, zz]); N.append([-1, 0, 0]); UV.append([u * 2, 1 - v])
        for j in range(ny):
            for k in range(nx):
                a = j * (nx + 1) + k; T += [[a, a + 1, a + nx + 2], [a, a + nx + 2, a + nx + 1]]
        V = np.array(V); T = np.array(T); N = np.array(N, float)
        fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
        for q in range(len(T)):
            if fn[q] @ N[T[q, 0]] < 0: T[q] = T[q][[0, 2, 1]]
        W.add(V, N, np.array(UV), T, S['velvet'], skin=(np.full((len(V), 4), slot, np.uint16), np.ones((len(V), 4), np.float32)), name='curtain')
    S['dyn'].append(dict(name='door_mainL', slot=214, hinge=(X0 - 1.2, 0, -9.9)))
    S['dyn'].append(dict(name='door_mainR', slot=215, hinge=(X0 - 1.2, 0, 9.9)))

# ================================================================ ROOF TERRACE
def build_roof(W, S):
    y = Y_ROOF; x0, x1 = 124.0, 140.0; z0, z1 = -26.0, 26.0
    V, N, UV, T = grid((0, 0, 0), x1 - x0, z1 - z0, 8, 16, uvs=3.0)
    W.add(V + np.array([(x0 + x1) / 2, y, 0]), N, UV, T, S['marble_b'], name='roof_floor')
    balustrade(W, S, (x0, y, z0), (x0, y, z1), y, h=1.2)
    balustrade(W, S, (x0, y, z0), (x1, y, z0), y, h=1.2)
    balustrade(W, S, (x0, y, z1), (x1, y, z1), y, h=1.2)
    # pinnacles
    for (x, z) in [(x0, z0), (x0, z1), (x1, z0), (x1, z1)]:
        pm = MB(1.0); pm.mesh(*lathe([(1.0, 0), (0.9, 0.5), (0.5, 2.5), (0.2, 4.0), (0.0, 5.2)], 6, c=(x, y, z), uvs=1.2)); emit(W, pm, S['stone'], 'pinnacle')
    # rune circle
    V, N, UV, T = lathe([(0.0, 0), (4.2, 0)], 48, c=(132, y + 0.03, 0), uvs=1.0)
    W.add(V, np.tile([0, 1, 0], (len(V), 1)), np.stack([V[:, 0] / 8.4 + 0.5, V[:, 2] / 8.4 + 0.5], 1), T, S['rune'], name='rune')
    for (x, z) in [(x0 + 2, z0 + 2), (x0 + 2, z1 - 2)]:
        banner(W, S, x, y + 8, z, 2.0, 6.0, np.pi / 2)
    for (x, z) in [(x0 + 3, -8), (x0 + 3, 8)]:
        lamp(W, S, x, y, z, 3.0, 0.8)

# ================================================================ DISTANT
def distant(W, S):
    rng = np.random.default_rng(21)
    dm = MB(2.0)
    # citadel towers west
    for k in range(14):
        x = -260 - rng.uniform(0, 420); z = rng.uniform(-380, 380); h = rng.uniform(60, 180); r = rng.uniform(8, 22)
        dm.mesh(*lathe([(r, 0), (r * 0.85, h * 0.45), (r * 0.55, h * 0.8), (r * 0.18, h), (0.0, h * 1.35)], 6, c=(x, -40, z), uvs=6.0))
    emit(W, dm, S['stone_dark'], 'distant')
    # distant citadel silhouettes only; mountains left to fog




# ================================================================ HERO PROPS
def build_props(W, S):
    # rose (slot 218): stem + bloom, origin at grip
    mb = MB(0.4)
    mb.mesh(*tube(np.array([[0, 0, 0], [0, 0.16, 0], [0.01, 0.30, 0]]), np.array([0.008, 0.006, 0.004]), 5, 0.4))
    for k in range(2):
        a = 1.2 + k * 2.6; d = np.array([np.cos(a), 0.25, np.sin(a)]) * 0.09
        mb.quad(np.array([0.01, 0.18, 0]), np.array([0.01, 0.18, 0]) + d + [0, 0.05, 0], np.array([0.01, 0.18, 0]) + d * 1.6 + [0, 0.10, 0], np.array([0.01, 0.18, 0]) + d * 0.7 + [0, 0.12, 0], col=(0.15, 0.35, 0.18, 1))
    g = mb.get(); W.add(g[0], g[1], g[2], g[3], S['hedge'], col=g[4], skin=(np.full((len(g[0]), 4), 218, np.uint16), np.ones((len(g[0]), 4), np.float32)), name='rose_stem')
    pm = MB(0.3)
    for k in range(7):
        a = k * 6.283 / 7; d = np.array([np.cos(a) * 0.035, 0.02, np.sin(a) * 0.035]); up = np.array([0, 0.035, 0])
        pm.quad(np.array([0.01, 0.30, 0]), np.array([0.01, 0.30, 0]) + d * 0.6 + up * 0.3, np.array([0.01, 0.30, 0]) + d + up, np.array([0.01, 0.30, 0]) + d * 0.4 + up * 0.9, col=(0.62, 0.04, 0.08, 1))
    g = pm.get(); W.add(g[0], g[1], g[2], g[3], S['velvet'], col=g[4], skin=(np.full((len(g[0]), 4), 218, np.uint16), np.ones((len(g[0]), 4), np.float32)), name='rose_bloom')
    # wand (slot 219): dark rod + gold spiral + crystal
    wm = MB(0.3)
    wm.mesh(*tube(np.array([[0, 0, 0], [0, 0.42, 0]]), np.array([0.012, 0.008]), 6, 0.3))
    g = wm.get(); W.add(g[0], g[1], g[2], g[3], S['iron'], col=g[4], skin=(np.full((len(g[0]), 4), 219, np.uint16), np.ones((len(g[0]), 4), np.float32)), name='wand_rod')
    gm = MB(0.2)
    for k in range(9):
        a = k * 1.2; zz = 0.06 + k * 0.036
        gm.quad(np.array([np.cos(a) * 0.014, zz, np.sin(a) * 0.014]), np.array([np.cos(a + 1.2) * 0.014, zz + 0.036, np.sin(a + 1.2) * 0.014]),
                np.array([np.cos(a + 1.2) * 0.010, zz + 0.040, np.sin(a + 1.2) * 0.010]), np.array([np.cos(a) * 0.010, zz + 0.004, np.sin(a) * 0.010]), col=(1.0, 0.8, 0.35, 1))
    g = gm.get(); W.add(g[0], g[1], g[2], g[3], S['gold_flat'], col=g[4], skin=(np.full((len(g[0]), 4), 219, np.uint16), np.ones((len(g[0]), 4), np.float32)), name='wand_gold')
    cm = MB(0.2); cm.mesh(*lathe([(0, 0), (0.035, 0.03), (0.02, 0.09), (0, 0.12)], 6, c=(0, 0.42, 0), uvs=0.2))
    g = cm.get(); W.add(g[0], g[1], g[2], g[3], S['gold_flat'], col=g[4], skin=(np.full((len(g[0]), 4), 219, np.uint16), np.ones((len(g[0]), 4), np.float32)), name='wand_crystal')
    rm = MB(0.2)
    for k in range(24):
        a = k * 6.283 / 24; b = (k + 1) * 6.283 / 24
        rm.quad(np.array([np.cos(a) * 0.05, 0.44, np.sin(a) * 0.05]), np.array([np.cos(b) * 0.05, 0.44, np.sin(b) * 0.05]), np.array([np.cos(b) * 0.065, 0.44, np.sin(b) * 0.065]), np.array([np.cos(a) * 0.065, 0.44, np.sin(a) * 0.065]), col=(0.8, 0.65, 1.0, 1))
    g = rm.get(); W.add(g[0], g[1], g[2], g[3], S['magic'], col=g[4], skin=(np.full((len(g[0]), 4), 219, np.uint16), np.ones((len(g[0]), 4), np.float32)), name='wand_ring')
    # paper fan (slot 220)
    fm = MB(0.4)
    for k in range(12):
        a0 = -0.9 + k * 0.16; a1 = a0 + 0.15
        p0 = np.array([0, 0, 0]); p1 = np.array([np.sin(a0) * 0.24, np.cos(a0) * 0.24, 0]); p2 = np.array([np.sin(a1) * 0.24, np.cos(a1) * 0.24, 0])
        fm.quad(p0, p1, p2, p0, col=(0.95, 0.9, 0.82, 1))
    g = fm.get(); W.add(g[0], g[1], g[2], g[3], S['paper'], col=g[4], skin=(np.full((len(g[0]), 4), 220, np.uint16), np.ones((len(g[0]), 4), np.float32)), name='fan')
    # wine bottle (slot 221)
    bm = MB(0.3)
    bm.mesh(*lathe([(0, 0), (0.055, 0.01), (0.062, 0.06), (0.058, 0.20), (0.030, 0.24), (0.018, 0.27), (0.018, 0.31), (0.024, 0.315), (0, 0.32)], 14, uvs=0.3))
    g = bm.get(); W.add(g[0], g[1], g[2], g[3], S['bottle'], col=g[4], skin=(np.full((len(g[0]), 4), 221, np.uint16), np.ones((len(g[0]), 4), np.float32)), name='bottle')
    # glass (slot 222)
    gm = MB(0.2)
    gm.mesh(*lathe([(0, 0), (0.045, 0.005), (0.02, 0.02), (0.012, 0.10), (0.045, 0.13), (0.052, 0.17), (0.048, 0.175), (0, 0.175)], 12, uvs=0.15))
    g = gm.get(); W.add(g[0], g[1], g[2], g[3], S['glassware'], col=g[4], skin=(np.full((len(g[0]), 4), 222, np.uint16), np.ones((len(g[0]), 4), np.float32)), name='glass')

# ================================================================ BUILD
def build_scene(W):
    S = mat_setup(W)
    # terrain
    xs = np.arange(-260, 320.01, 4.0); zs = np.arange(-220, 220.01, 4.0)
    X, Z = np.meshgrid(xs, zs); H = terrain_h(X, Z)
    V = np.stack([X, H, Z], -1).reshape(-1, 3)
    gy, gx = np.gradient(H, zs, xs)
    N = np.stack([-gx, np.ones_like(gx), -gy], -1); N /= np.linalg.norm(N, axis=-1, keepdims=True); N = N.reshape(-1, 3)
    T = []
    for j in range(len(zs) - 1):
        for i in range(len(xs) - 1):
            a = j * len(xs) + i; T += [(a, a + len(xs), a + 1), (a + 1, a + len(xs), a + len(xs) + 1)]
    T = np.array(T); ny = N[:, 1][T].mean(1)
    mat = np.where((ny < 0.72) | (H.reshape(-1)[T].mean(1) < -30), S['rock'], S['grass'])
    W.add(V, N, np.stack([V[:, 0], V[:, 2]], 1) / 6.0, T, mat, name='terrain')
    build_garden(W, S)
    build_bridge(W, S)
    build_palace(W, S)
    build_interior(W, S)
    build_roof(W, S)
    distant(W, S)
    build_props(W, S)
    # emissive flame geometry (sprites disabled: buffer corruption workaround)
    fm = MB(0.3)
    for (x, y, z, sc) in S['flames']:
        fm.mesh(*lathe([(0.0, 0), (0.035 * sc, 0.02), (0.045 * sc, 0.10 * sc), (0.0, 0.24 * sc)], 6, c=(x, y, z), uvs=0.2))
    emit(W, fm, S['flame'], 'flames')
    S['nslots'] = 214 + len(S['dyn'])
    return S
