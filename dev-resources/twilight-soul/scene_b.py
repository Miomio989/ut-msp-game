"""Shiny Moon - interior: nave (foyer + dining hall), vault, columns, tables with settings, chandeliers, curtains, doors, held props."""
import numpy as np
from worldlib import *
from geo import *
from scene_a import Y_FLOOR, V3
D = '/tmp/work/textures/'
def dyn_obj(W, S, slot, V, N, UV, T, mat, name):
    n = len(V); bi = np.full((n, 4), slot, np.uint16); bw = np.zeros((n, 4), np.float32); bw[:, 0] = 1
    W.add(V, N, UV, T, mat, skin=(bi, bw), name=name)
def build_interior(W, S):
    Tx = S['T']; rng = np.random.default_rng(5)
    mt = {}
    mt['carpet'] = W.mat(t0=Tx('velvet_carpet_diff.png'), t2=Tx('velvet_carpet_norm.png'), nms=0.4, spec=0.1, gloss=20, wrap=0.3, base=(0.8, 0.7, 0.7), flags=F_DOUBLE)
    mt['curtain'] = W.mat(t0=Tx('velvet_curtain_diff.png'), t2=Tx('velvet_curtain_norm.png'), nms=0.6, spec=0.25, gloss=25, wrap=0.4, sss=0.2, flags=F_DOUBLE, base=(0.85, 0.7, 0.75))
    mt['door'] = W.mat(t0=Tx('carved_wood_door_diff.png'), t2=Tx('carved_wood_door_norm.png'), nms=0.6, spec=0.4, gloss=40, wrap=0.2, flags=F_DOUBLE, base=(0.9, 0.85, 0.8))
    mt['wood'] = W.mat(t0=Tx('wood_diff.png'), t2=Tx('wood_norm.png'), nms=0.6, spec=0.4, gloss=50, wrap=0.2, flags=F_DOUBLE, base=(0.9, 0.85, 0.8))
    mt['linen'] = W.mat(t0=Tx('linen_diff.png'), spec=0.1, gloss=20, wrap=0.35, flags=F_DOUBLE)
    mt['glassg'] = W.mat(base=(0.02, 0.10, 0.05), spec=1.8, gloss=100, refl=0.35, wrap=0.2, rim=0.5)
    mt['wine'] = W.mat(base=(0.30, 0.01, 0.04), spec=1.6, gloss=90, refl=0.2, wrap=0.3, sss=0.5)
    mt['crystal'] = W.mat(base=(1, 1, 1), ba=0.28, spec=2.0, gloss=120, refl=0.5, flags=F_BLEND | F_NOCAST | F_DOUBLE)
    mt['paper'] = W.mat(base=(0.9, 0.85, 0.75), wrap=0.5, spec=0.05, flags=F_DOUBLE)
    mt['petal'] = W.mat(base=(0.75, 0.03, 0.07), spec=0.5, gloss=30, wrap=0.55, sss=0.6, rim=0.4, flags=F_DOUBLE)
    mt['stem'] = W.mat(base=(0.07, 0.25, 0.08), spec=0.2, wrap=0.4, flags=F_DOUBLE)
    mt['ebony'] = W.mat(base=(0.05, 0.035, 0.04), spec=1.4, gloss=80, refl=0.2, wrap=0.2)
    mt['wand_gem'] = W.mat(base=(1, 0.8, 1), emis=(2.4, 1.7, 3.2), flags=F_UNLIT | F_NOCAST, fog=0.0)
    mt['fan'] = W.mat(t0=Tx('paper_fan_rgba.png'), flags=F_ATEST | F_DOUBLE, aref=0.4, wrap=0.5, spec=0.1, sss=0.3)
    mt['cream'] = W.mat(base=(0.85, 0.8, 0.65), spec=0.3, gloss=40, wrap=0.4, flags=F_DOUBLE)
    mt['wax'] = W.mat(base=(0.9, 0.85, 0.7), emis=(0.08, 0.05, 0.02), wrap=0.5, sss=0.4)
    mt['rune'] = W.mat(t0=Tx('rune_circle_rgba.png'), flags=F_BLEND | F_ADD | F_UNLIT | F_NOCAST | F_DOUBLE, base=(1.6, 1.2, 2.0), fog=0.0)
    S['mt'] = mt
    X0, X1, Z0, Z1 = -23.0, 23.0, 214.0, 351.0
    # floor + carpet
    V, N, UV, T = grid((0, 0, 0), 46, 137, 23, 27, uvs=4.0); W.add(V + np.array([0, Y_FLOOR + 0.02, 282.5]), N, UV, T, S['marble'], name='floor')
    cp = MB(1.0); cp.quad((-3.2, Y_FLOOR + 0.05, 214.5), (3.2, Y_FLOOR + 0.05, 214.5), (3.2, Y_FLOOR + 0.05, 350.5), (-3.2, Y_FLOOR + 0.05, 350.5), uv=np.array([[0, 0], [1, 0], [1, 14], [0, 14]], float), n=(0, 1, 0)); emit(W, cp, mt['carpet'], 'carpet')
    V, N, UV, T = grid((0, 0, 0), 34, 15, 17, 8, uvs=4.0); W.add(V + np.array([0, Y_FLOOR + 0.02, 358.5]), N, UV, T, S['marble_dim'], name='balcony_floor')
    from scene_a import balustrade
    balustrade(W, S, (-16, Y_FLOOR, 366), (16, Y_FLOOR, 366), Y_FLOOR, 0.8, 1.05); balustrade(W, S, (-16, Y_FLOOR, 352), (-16, Y_FLOOR, 366), Y_FLOOR, 0.8, 1.05); balustrade(W, S, (16, Y_FLOOR, 352), (16, Y_FLOOR, 366), Y_FLOOR, 0.8, 1.05)
    # vault: pointed barrel with ribs
    vm = MB(6.0); pts = [(22.6 * t, 38.0 + 14.0 * (1 - abs(t) ** 1.7) ** 0.62) for t in np.linspace(-1, 1, 25)]
    for (xa, ya), (xb, yb2) in zip(pts[:-1], pts[1:]): vm.quad((xa, ya, 213.5), (xb, yb2, 213.5), (xb, yb2, 351.0), (xa, ya, 351.0), uvs=6.0)
    emit(W, vm, S['stone2'], 'vault'); rb = MB(2.0)
    for zz in np.arange(222.0, 351.0, 9.0):
        path = np.array([(x, y - 0.1, zz) for x, y in pts]); rb.mesh(*tube(path, np.full(len(path), 0.55), 6, 2.0))
    emit(W, rb, S['gold'], 'ribs')
    # partition wall with arch
    pw = wall(X0, X1, Y_FLOOR, 38.0, 2.0, [dict(cx=0, hw=7.5, ys=Y_FLOOR, yp=24.0, rise=10.0)], uvs=5.0, step=1.0, col=(0.8, 0.8, 0.85, 1)); emit(W, mb_place(pw, (0, 0, 262.0), 0.0), S['stone'], 'partition')
    # columns
    cm = MB(2.0); gm = MB(1.0)
    prof = [(1.25, 0), (1.05, 0.3), (0.82, 0.6), (0.78, 1.0), (0.78, 22.5), (0.95, 22.9), (1.3, 23.4), (1.5, 24.0), (1.0, 24.3)]
    for sx in (-1, 1):
        for zz in [222, 238, 252, 272, 284, 296, 308, 320, 332, 344]:
            cm.mesh(*lathe([(r, Y_FLOOR + y) for r, y in prof], 16, c=(sx * 15.0, 0, zz), uvs=3.0))
            gm.mesh(*lathe([(0.84, Y_FLOOR + 22.45), (0.86, Y_FLOOR + 22.65), (0.8, Y_FLOOR + 22.8)], 14, c=(sx * 15.0, 0, zz), uvs=1.0))
    emit(W, cm, S['stone2'], 'columns'); emit(W, gm, S['gold'], 'column_gold')
    # chandeliers
    chm = MB(1.0); fl = []
    for zz in (232.0, 250.0, 280.0, 306.0, 332.0):
        cy = 36.0; chm.mesh(*tube(np.array([[0, 49.0, zz], [0, 42.0, zz], [0, cy + 1.2, zz]]), np.full(3, 0.07), 6, 1.0))
        chm.mesh(*lathe([(0.0, cy + 1.3), (0.5, cy + 1.1), (0.9, cy + 0.2), (3.0, cy - 0.3), (3.2, cy - 0.5), (2.9, cy - 0.6), (0.7, cy - 0.9), (0.0, cy - 1.6)], 20, c=(0, 0, zz), uvs=1.0))
        for k in range(10):
            a = k * 2 * np.pi / 10; cx, cz = 3.0 * np.cos(a), zz + 3.0 * np.sin(a)
            chm.mesh(*lathe([(0.12, cy - 0.5), (0.1, cy - 0.2), (0.07, cy + 0.9)], 8, c=(cx, 0, cz), uvs=1.0)); S['flames'].append((cx, cy + 1.05, cz, 0.9)); S['cand'].append((cx, cy + 0.95, cz, 'chand'))
        S['lights'].append(dict(p=(0, cy - 1.0, zz), c=(1.0, 0.62, 0.30), r=26.0, k=1.7, ph=zz, grp='hall'))
    emit(W, chm, S['gold'], 'chandeliers')
    # long dining tables + chairs + settings
    tb = MB(1.0); wd = MB(1.5); pl = MB(1.0); gl = MB(1.0); bt = MB(1.0); cn = MB(1.0); wx = MB(1.0); fr = MB(1.0)
    TZ0, TZ1 = 272.0, 336.0; TY = Y_FLOOR + 0.92
    plate = lathe([(0.0, 0.0), (0.12, 0.0), (0.16, 0.02), (0.15, 0.025), (0.0, 0.03)], 14, uvs=1.0); gob = lathe([(0.0, 0), (0.035, 0.0), (0.004, 0.01), (0.004, 0.07), (0.03, 0.095), (0.04, 0.13), (0.034, 0.17), (0.0, 0.17)], 10, uvs=1.0)
    for tx in (-7.0, 7.0):
        tb.quad((tx - 0.85, TY, TZ0), (tx + 0.85, TY, TZ0), (tx + 0.85, TY, TZ1), (tx - 0.85, TY, TZ1), uv=np.array([[0, 0], [1, 0], [1, (TZ1 - TZ0) / 2.0], [0, (TZ1 - TZ0) / 2.0]], float), n=(0, 1, 0))
        for sgn in (-1, 1): tb.quad((tx + sgn * 0.85, TY, TZ0), (tx + sgn * 0.85, TY, TZ1), (tx + sgn * 0.85, TY - 0.45, TZ1), (tx + sgn * 0.85, TY - 0.45, TZ0), uv=np.array([[0.3, 0], [0.3, 30], [0.4, 30], [0.4, 0]], float))
        wd.mesh(*box((tx, TY - 0.06, (TZ0 + TZ1) / 2), (1.9, 0.1, TZ1 - TZ0 + 0.1), uvs=1.5))
        for zz in np.arange(TZ0 + 3, TZ1, 10.0):
            for sgn in (-1, 1): wd.mesh(*box((tx + sgn * 0.75, (TY - 0.06) / 2 + Y_FLOOR / 2 - 0.0, zz), (0.22, TY - Y_FLOOR - 0.06, 0.22), uvs=1.0))
        for zz in np.arange(TZ0 + 2, TZ1 - 1, 3.2):
            for sgn in (-1, 1):
                cx = tx + sgn * 1.75
                wd.mesh(*box((cx, Y_FLOOR + 0.48, zz), (0.55, 0.08, 0.55), uvs=1.0)); wd.mesh(*box((cx + sgn * 0.25, Y_FLOOR + 0.98, zz), (0.06, 1.0, 0.55), uvs=1.0))
                for dx, dz in ((-0.24, -0.24), (0.24, -0.24), (-0.24, 0.24), (0.24, 0.24)): wd.mesh(*box((cx + dx, Y_FLOOR + 0.22, zz + dz), (0.06, 0.44, 0.06), uvs=1.0))
                px = tx + sgn * 0.45; V, N, UV, T = plate; pl.mesh(V + np.array([px, TY + 0.005, zz]), N, UV, T)
                V, N, UV, T = gob; gl.mesh(V + np.array([tx + sgn * 0.62, TY, zz + 0.3]), N, UV, T)
        for zz in np.arange(TZ0 + 4, TZ1, 8.0):
            cn.mesh(*lathe([(0.2, TY), (0.2, TY + 0.06), (0.05, TY + 0.14), (0.05, TY + 0.55), (0.12, TY + 0.6), (0.06, TY + 0.66)], 10, c=(tx, 0, zz), uvs=1.0))
            for a in (-0.22, 0.0, 0.22):
                cn.mesh(*lathe([(0.03, TY + 0.62), (0.03, TY + 0.95)], 6, c=(tx + a, 0, zz + (0.08 if a == 0 else -0.04)), uvs=1.0)) if False else None
            for k, a in enumerate((-0.3, 0.0, 0.3)):
                cx = tx + a * 1.0; cz = zz + (0.0 if k == 1 else 0.0); h0 = TY + 0.68 + (0.2 if k == 1 else 0.0)
                wx.mesh(*lathe([(0.035, h0), (0.035, h0 + 0.32)], 8, c=(cx, 0, zz + (a * 0.0)), uvs=1.0)); S['flames'].append((cx, h0 + 0.36, zz, 0.45)); S['cand'].append((cx, h0 + 0.34, zz, 'table'))
            S['lights'].append(dict(p=(tx, TY + 1.1, zz), c=(1.0, 0.6, 0.28), r=7.5, k=1.2, ph=zz * 0.7 + tx, grp='table'))
        for zz in (276.0, 300.0, 324.0):   # rose vases + fruit bowl
            V, N, UV, T = lathe([(0.0, 0), (0.12, 0.0), (0.16, 0.15), (0.1, 0.3), (0.13, 0.4), (0.0, 0.4)], 12, c=(tx + 0.3, TY, zz + 2.0), uvs=1.0); cn.mesh(V, N, UV, T)
            rr = np.random.default_rng(int(zz)); V, N, UV, T, C = leaf_cards((tx + 0.3, TY + 0.55, zz + 2.0), 0.3, 12, rr, size=(0.25, 0.4), tint=(1, 0.95, 0.95), flat=0.8); fr.mesh(V, N, UV, T, C)
    emit(W, tb, mt['linen'], 'tabletops'); emit(W, wd, mt['wood'], 'furniture'); emit(W, pl, S['gold_flat'], 'plates'); emit(W, gl, mt['crystal'], 'goblets'); emit(W, cn, S['gold'], 'vases'); emit(W, wx, mt['wax'], 'candles'); emit(W, fr, S['rosebush'], 'table_roses')
    # curtains (static pair at side windows) pleated
    def curtain(x0, x1, y0, y1, z, nx=16, depth=0.35, mirror=1):
        xs = np.linspace(x0, x1, nx + 1); ys = np.array([y1, (y0 + y1) / 2, y0]); V = []; UV = []; Nn = []
        for j, y in enumerate(ys):
            for i, x in enumerate(xs):
                w = np.sin(i / nx * np.pi * 7.0) * depth * (1.0 + 0.35 * (1 - j / 2.0)); V.append((x, y, z - w * mirror)); UV.append((i / nx * 2.0, 1 - j / 2.0 * 0.95)); Nn.append((0, 0, -mirror))
        Tt = []
        for j in range(2):
            for i in range(nx): a = j * (nx + 1) + i; Tt += [(a, a + 1, a + nx + 1), (a + 1, a + nx + 2, a + nx + 1)]
        return np.array(V), np.array(Nn, float), np.array(UV), np.array(Tt)
    cs = MB(1.0)
    for cx in (-13.0, 13.0):
        for sg in (-1, 1):
            V, N, UV, T = curtain(cx + sg * 2.6 - 1.0, cx + sg * 2.6 + 1.0, Y_FLOOR + 0.1, Y_FLOOR + 27.0, 349.6); N = np.tile([0, 0, -1.0], (len(V), 1)); cs.mesh(V, N, UV, T)
    emit(W, cs, mt['curtain'], 'curtains_static')
    # ---------------- dynamic objects
    slot = 214; S['dyn'] = []
    def reg(name, hinge=None): 
        global_slot = 214 + len(S['dyn']); S['dyn'].append(dict(name=name, slot=global_slot, hinge=hinge)); return global_slot
    # grand doors (hinged at x=+-4.2, z=214)
    for sg in (-1, 1):
        sl = reg('door_main_' + ('L' if sg < 0 else 'R'), (sg * 4.2, 0, 214.0)); b = box((sg * 2.1, Y_FLOOR + 4.75, 214.0), (4.2, 9.5, 0.45), uvs=2.5)
        dyn_obj(W, S, sl, b[0], b[1], np.stack([b[0][:, 0] / 4.2 * (-sg), 1 - (b[0][:, 1] - Y_FLOOR) / 9.5], 1) if False else b[2] * 0.18, b[3], mt['door'], 'door' + str(sg))
    gp = MB(1.0); gp.quad((-4.2, 19.5, 214.5), (4.2, 19.5, 214.5), (4.2, 26.0, 214.5), (-4.2, 26.0, 214.5), uv=np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float), n=(0, 0, -1)); emit(W, gp, S['glass_win'], 'door_top')
    # balcony glass doors (hinged at x=+-3.2, z=351)
    for sg in (-1, 1):
        sl = reg('door_bal_' + ('L' if sg < 0 else 'R'), (sg * 3.2, 0, 351.0)); b = box((sg * 1.6, Y_FLOOR + 4.9, 351.0), (3.2, 9.8, 0.2), uvs=2.0)
        uv = np.stack([(b[0][:, 0] - sg * 3.2 + 3.2) / 3.2 * 0.5, 1 - (b[0][:, 1] - Y_FLOOR) / 9.8 * 1.0], 1)
        dyn_obj(W, S, sl, b[0], b[1], uv * np.array([1.0, 1.0]) * 0.99, b[3], S['glass_win'], 'balcony_door')
    gp = MB(1.0); gp.quad((-3.2, 19.8, 350.6), (3.2, 19.8, 350.6), (3.2, 31.0, 350.6), (-3.2, 31.0, 350.6), uv=np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float), n=(0, 0, -1)); emit(W, gp, S['glass_win'], 'balcony_top')
    # balcony curtains (dynamic, closed at rest; hinge at +-6.4)
    for sg in (-1, 1):
        sl = reg('curtain_' + ('L' if sg < 0 else 'R'), (sg * 6.4, 0, 349.0))
        V, N, UV, T = curtain(sg * 0.0 if sg > 0 else -6.4, 6.4 if sg > 0 else 0.0, Y_FLOOR + 0.1, Y_FLOOR + 27.0, 349.4, 18, 0.32); N = np.tile([0, 0, -1.0], (len(V), 1)); dyn_obj(W, S, sl, V, N, UV, T, mt['curtain'], 'curtain_dyn')
    # held props, local space: origin at grip, +Y along long axis
    def lat(prof, segs=10, off=(0, 0, 0)): return lathe(prof, segs, c=off, uvs=1.0)
    sl = reg('rose')
    st = tube(np.array([[0, -0.14, 0], [0.004, 0.1, 0.0], [0.0, 0.3, 0.004], [0, 0.40, 0]]), np.full(4, 0.0075), 6, 1.0); dyn_obj(W, S, sl, *st, mt['stem'], 'rose_stem')
    for (rr, hh, ro) in ((1.0, 0.0, 0.0), (0.78, 0.012, 0.6), (0.52, 0.02, 1.2)):
        V, N, UV, T = lathe([(0.0, 0.40 + hh), (0.026 * rr, 0.402 + hh), (0.042 * rr, 0.425 + hh), (0.046 * rr, 0.455 + hh), (0.036 * rr, 0.48 + hh), (0.018 * rr, 0.485 + hh), (0.0, 0.47 + hh)], 9); V = V @ rot_y(ro).T; dyn_obj(W, S, sl, V, N @ rot_y(ro).T, UV, T, mt['petal'], 'rose_bloom')
    lf = leaf_cards((0.0, 0.2, 0.0), 0.06, 3, np.random.default_rng(1), size=(0.07, 0.09), flat=0.2); dyn_obj(W, S, sl, lf[0], lf[1], lf[2], lf[3], mt['stem'], 'rose_leaf') if False else None
    sl = reg('wand')
    dyn_obj(W, S, sl, *tube(np.array([[0, -0.07, 0], [0, 0.15, 0], [0, 0.34, 0]]), np.array([0.011, 0.008, 0.0045]), 8, 1.0), mt['ebony'], 'wand')
    dyn_obj(W, S, sl, *lathe([(0.0, 0.34), (0.012, 0.355), (0.016, 0.385), (0.0, 0.43)], 6, uvs=1.0), mt['wand_gem'], 'wand_gem')
    dyn_obj(W, S, sl, *lathe([(0.013, -0.075), (0.013, -0.06), (0.0105, -0.05), (0.0105, 0.0)], 8, uvs=1.0), S['gold_flat'], 'wand_gold')
    sl = reg('bottle')
    dyn_obj(W, S, sl, *lat([(0.0, -0.3), (0.036, -0.3), (0.042, -0.28), (0.042, -0.1), (0.037, -0.05), (0.022, -0.01), (0.017, 0.03), (0.016, 0.0), (0.019, 0.05), (0.0185, 0.06), (0.0, 0.06)], 14), mt['glassg'], 'bottle')
    dyn_obj(W, S, sl, *lat([(0.0432, -0.26), (0.0432, -0.14)], 14), mt['cream'], 'bottle_label')
    sl = reg('glass')
    dyn_obj(W, S, sl, *lat([(0.0, -0.04), (0.034, -0.04), (0.03, -0.035), (0.004, -0.03), (0.004, 0.035), (0.028, 0.05), (0.04, 0.08), (0.038, 0.12), (0.03, 0.15)], 12), mt['crystal'], 'glass')
    dyn_obj(W, S, sl, *lat([(0.0, 0.07), (0.035, 0.08), (0.0, 0.085)], 12), mt['wine'], 'glass_wine')
    sl = reg('fan')
    fv = np.array([[-0.2, 0.0, 0], [0.2, 0.0, 0], [0.2, 0.4, 0], [-0.2, 0.4, 0]]); dyn_obj(W, S, sl, fv, np.tile([0, 0, 1.0], (4, 1)), np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float), np.array([[0, 1, 2], [0, 2, 3]]), mt['fan'], 'fan')
    # ground rune circle (finale), additive
    V, N, UV, T = grid((0, 0, 0), 14, 14, 1, 1, uvs=14.0); S['rune_mat'] = mt['rune']; W.add(V + np.array([-64.0, 38.06, 261.0]), N, UV, T, mt['rune'], name='rune_terrace')
    V, N, UV, T = grid((0, 0, 0), 12, 12, 1, 1, uvs=12.0); W.add(V + np.array([0.0, 7.1, 150.0]), N, UV, T, mt['rune'], name='rune_plaza')
    S['dyn_by'] = {d['name']: d for d in S['dyn']}
    return S
