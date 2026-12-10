"""Shiny Moon - exterior: terrain, river, viaduct bridge, plaza + fountain, gardens, oaks, palace facade/wings/towers, distant citadels."""
import numpy as np
from worldlib import *
from geo import *
D = '/tmp/work/textures/'
Y_DECK = 7.0; Y_FLOOR = 10.0; Y_TERR = 38.0; WATER_Y = -8.0
SUN_AZH = np.array([-0.2, -0.98]) / np.linalg.norm([-0.2, -0.98]); SUN_AZ_ATAN = float(np.arctan2(SUN_AZH[1], SUN_AZH[0]))
def sun_dir_el(el): return np.array([SUN_AZH[0] * np.cos(el), np.sin(el), SUN_AZH[1] * np.cos(el)])
def sky_yaw(): return SUN_AZ_ATAN + np.pi / 2
def moon_dir():
    el = np.radians(46); az = SUN_AZ_ATAN + np.pi - 0.45; return np.array([np.cos(el) * np.cos(az), np.sin(el), np.cos(el) * np.sin(az)])
def BH(z): return Y_DECK * float(ssm(30, 58, z))
def terrain_h(x, z):
    x = np.asarray(x, float); z = np.asarray(z, float); ax = np.abs(x)
    base = np.interp(z, [-700, 28, 36, 44, 52, 60, 78, 86, 94, 102, 112, 900], [0, 0, -1.0, -4.5, -9.5, -11, -11, -9.5, -4.5, 1.5, 7.0, 7.0])
    nz = np.sin(x * 0.045 + 1.3) * np.cos(z * 0.037) + 0.6 * np.sin(x * 0.11 + z * 0.07) + 0.35 * np.sin(x * 0.23 - z * 0.19 + 2.0)
    h = base + ssm(70, 230, ax) * (14 + 18 * nz * 0.5)
    north = ssm(100, 112, z); cliff = ssm(78, 112, ax)
    h = h - north * cliff * 16 * (1 - ssm(150, 260, ax))
    h += 0.8 * nz * ssm(14, 60, ax) * (1 - north)
    h += 110 * ssm(380, 1000, np.maximum(np.abs(z - 150) - 300, 0) + 0.25 * ax) * (0.55 + 0.45 * nz)
    return h
def stairs_y(z):
    s = float(np.clip(z - 197.0, 0, 17.0)); k = np.floor(s); f = s - k
    return 7.0 + 0.1765 * (k + (float(ssm(0.75, 1.0, f)) if s < 17 else 0.0))
def ground(x, z):
    ax = abs(x)
    if -90 <= x <= -36 and 222 <= z <= 300: return Y_TERR
    if ax <= 24.5 and 214 <= z <= 366: return Y_FLOOR
    if ax <= 30 and 197 <= z < 214: return stairs_y(z)
    if ax <= 6.4 and 28 <= z <= 108: return BH(z)
    if z >= 106 and ax <= 74: return Y_DECK
    return float(terrain_h(x, z))
V3 = lambda m: (m[0], m[1], m[2], m[3], np.ones((len(m[0]), 4)))

def oak(W, S, x, z, sc, seed):
    rng = np.random.default_rng(seed); y0 = float(terrain_h(x, z)) - 0.3
    base = np.array([x, y0, z]); h1 = 7.5 * sc
    tp = bez(base, base + [0.6 * sc, h1 * 0.35, 0.3], base + [-0.8 * sc, h1 * 0.75, 0.2], base + [0.3 * sc, h1, 0], 10)
    r = np.linspace(1.55, 0.62, 10) * sc * np.array([1.5, 1.2, 1.0, .95, .9, .86, .82, .78, .74, .7])
    bark = MB(2.5); bark.mesh(*tube(tp, r, 10, 2.5)); leaves = MB(1.0); crowns = []
    for k in range(5):
        a = rng.uniform(0, 6.28) + k * 1.25; d = np.array([np.cos(a), 0, np.sin(a)])
        pr = bez(base + d * 2.6 * sc + [0, -0.3, 0], base + d * 1.6 * sc + [0, 0.1, 0], base + d * 0.9 * sc + [0, 0.8 * sc, 0], base + [0, 1.9 * sc, 0] + d * 0.35, 6)
        bark.mesh(*tube(pr, np.linspace(0.18, 0.55, 6) * sc, 7, 2.5))
    top = tp[-1]
    for k in range(6):
        a = k * 1.05 + rng.uniform(0, 0.5); d = np.array([np.cos(a), 0, np.sin(a)]); up = rng.uniform(0.7, 1.6) * sc; ln = rng.uniform(5.5, 8.5) * sc
        st = top + [0, -rng.uniform(0, 2.0) * sc, 0]; en = st + d * ln + [0, up * 1.5, 0]
        pr = bez(st, st + d * ln * 0.3 + [0, up * 0.9, 0], st + d * ln * 0.7 + [0, up * 0.8 + 0.4, 0], en, 9)
        bark.mesh(*tube(pr, np.linspace(0.52, 0.12, 9) * sc, 7, 2.5)); crowns.append((en, 4.6 * sc)); crowns.append((pr[5] + [0, 1.0 * sc, 0], 3.6 * sc))
    crowns.append((top + [0, 3.0 * sc, 0], 5.2 * sc))
    for c, rr in crowns:
        V, N, UV, T, C = leaf_cards(c, rr, 20, rng, size=(1.9 * sc, 3.0 * sc), tint=(1.0, rng.uniform(0.9, 1.05), rng.uniform(0.75, 0.95))); leaves.mesh(V, N, UV, T, C)
    emit(W, bark, S['bark'], 'oakbark'); emit(W, leaves, S['leaf'], 'oakleaf'); S['trees'].append((x, z, sc))

def lamp_post(W, S, x, y, z, h=3.4, light=True, name='lamp'):
    P = [(0.22, 0), (0.22, 0.2), (0.12, 0.35), (0.07, 0.6), (0.07, h * 0.8), (0.11, h * 0.82), (0.07, h * 0.85), (0.05, h * 0.9)]
    mb = MB(); mb.mesh(*lathe(P, 10, c=(x, y, z), uvs=1.0)); mb.mesh(*lathe([(0.0, h * 0.9), (0.30, h * 0.97), (0.36, h * 1.03), (0.28, h * 1.1), (0.0, h * 1.1)], 12, c=(x, y, z), uvs=1.0))
    emit(W, mb, S['iron'], name); S['flames'].append((x, y + h * 1.0, z, 1.0))
    if light: S['lights'].append(dict(p=(x, y + h * 1.04, z), c=(1.0, 0.55, 0.22), r=10.0, k=1.5, ph=len(S['lights']) * 1.7))

def balustrade(W, S, p0, p1, y, step=0.9, h=1.0, mat='stone2'):
    p0 = np.array(p0, float); p1 = np.array(p1, float); L = np.linalg.norm(p1 - p0); d = (p1 - p0) / L; n = max(2, int(L / step)); mb = MB(2.0)
    bal = lathe([(0.12, 0), (0.15, 0.08), (0.09, 0.2), (0.1, 0.45), (0.15, 0.7), (0.09, 0.8), (0.12, h)], 8, uvs=1.0)
    for i in range(n + 1):
        c = p0 + d * (L * i / n); V, Nn, UV, T = bal; mb.mesh(V + np.array([c[0], y, c[2]]), Nn, UV, T)
    yaw = np.arctan2(d[0], d[2]); mid = (p0 + p1) / 2
    mb.mesh(*xform(box((0, 0, 0), (0.42, 0.18, L + 0.4), uvs=2.0), rot_y(yaw), (mid[0], y + h + 0.09, mid[2])))
    mb.mesh(*xform(box((0, 0, 0), (0.55, 0.2, L), uvs=2.0), rot_y(yaw), (mid[0], y + 0.1, mid[2])))
    emit(W, mb, S[mat], 'balustrade')

def tower(W, S, x, z, y0, r, h, roof_h, segs=18, name='tower'):
    prof = [(1.28, 0), (1.14, 0.035), (1.0, 0.08), (0.98, 0.5), (0.93, 0.85), (1.13, 0.865), (1.13, 0.92), (0.96, 0.93), (0.96, 1.0)]
    emit(W, V3(lathe([(r * a, y0 + h * b) for a, b in prof], segs, c=(x, 0, z), uvs=14.0)), S['facade_g'], name)
    rp = [(1.12, 0), (1.04, 0.04), (0.8, 0.22), (0.55, 0.45), (0.33, 0.68), (0.14, 0.86), (0.05, 0.96), (0.0, 1.0)]
    emit(W, V3(lathe([(r * a, y0 + h + roof_h * b) for a, b in rp], segs, c=(x, 0, z), uvs=6.0)), S['slate'], name + '_roof')
    emit(W, V3(lathe([(0.0, y0 + h + roof_h * 0.98), (r * 0.05, y0 + h + roof_h * 0.99), (r * 0.03, y0 + h + roof_h + r * 0.35), (0, y0 + h + roof_h + r * 0.55)], 6, c=(x, 0, z), uvs=1.0)), S['gold'], name + '_fin')

def build_exterior(W, S):
    rng = np.random.default_rng(7)
    def grid_mesh(xs, zs, skip=None, uvk=1 / 7.0):
        X, Z = np.meshgrid(xs, zs); H = terrain_h(X, Z); nz_, nx_ = X.shape
        V = np.stack([X, H, Z], -1).reshape(-1, 3); gy, gx = np.gradient(H, zs, xs); Nn = np.stack([-gx, np.ones_like(gx), -gy], -1); Nn /= np.linalg.norm(Nn, axis=-1, keepdims=True); Nn = Nn.reshape(-1, 3)
        T = []
        for j in range(nz_ - 1):
            for i in range(nx_ - 1):
                if skip and skip(xs[i], xs[i + 1], zs[j], zs[j + 1]): continue
                a = j * nx_ + i; T += [(a, a + nx_, a + 1), (a + 1, a + nx_, a + nx_ + 1)]
        T = np.array(T); ny = Nn[:, 1][T].mean(1); hh = V[:, 1][T].mean(1)
        mat = np.where((ny < 0.74) | (hh < -6.5), S['rock'], S['grass']); occ = 1 - 0.55 * ssm(-2, -10, V[:, 1]); occ = occ * (0.9 + 0.2 * rng.random(len(V)))
        return V, Nn, np.stack([V[:, 0], V[:, 2]], 1) * uvk, T, mat, np.stack([occ, occ, occ, np.ones_like(occ)], 1)
    V, Nn, UV, T, mat, col = grid_mesh(np.arange(-170, 170.01, 3.0), np.arange(-90, 270.01, 3.0)); W.add(V, Nn, UV, T, mat, col=col, name='terrain_near')
    V, Nn, UV, T, mat, col = grid_mesh(np.arange(-1800, 1800.01, 40.0), np.arange(-800, 1700.01, 40.0), skip=lambda xa, xb, za, zb: xa >= -200 and xb <= 200 and za >= -120 and zb <= 300, uvk=0.1)
    V[:, 1] -= 0.3; W.add(V, Nn, UV, T, mat, col=col, name='terrain_far')
    for (xa, xb) in [(-1800, -300), (-300, 300), (300, 1800)]:
        n = max(2, int((xb - xa) / 40)); V, Nn, UV, T = grid((0, 0, 0), (xb - xa), 90.0, n, 6, uvs=26.0); W.add(V + np.array([(xa + xb) / 2, WATER_Y, 71.0]), Nn, UV + np.array([(xa + xb) / 2 / 26.0, 0]), T, S['water'], name='river')
    # bridge viaduct
    z0 = 30.0; L = 80.0
    ops = [dict(cx=(60 + 12 * k) - z0, hw=5.0, ys=-14.0, yp=-1.2, rise=5.0, pw=2.0, pointed=False) for k in range(4)]
    wl = wall(0, L, -14.0, lambda x: BH(x + z0) - 0.6, 13.0, ops, uvs=5.0, step=1.5, col=(0.9, 0.9, 1, 1)); emit(W, mb_place(wl, (0, 0, z0), -np.pi / 2), S['stone'], 'viaduct')
    deck = MB(3.0); zs = np.arange(28.0, 110.01, 1.5)
    for za, zb in zip(zs[:-1], zs[1:]):
        ya, yb = BH(za), BH(zb); deck.quad((-6.5, ya, za), (6.5, ya, za), (6.5, yb, zb), (-6.5, yb, zb), uvs=3.0)
    emit(W, deck, S['cobble'], 'deck')
    for sx in (-1, 1):
        pm = MB(1.5)
        for za, zb in zip(zs[:-1], zs[1:]):
            ya, yb = BH(za), BH(zb)
            pm.quad((sx * 6.1, ya + 1.15, za), (sx * 6.1, yb + 1.15, zb), (sx * 6.6, yb + 1.15, zb), (sx * 6.6, ya + 1.15, za), uvs=1.5)
            pm.quad((sx * 6.1, ya, za), (sx * 6.1, ya + 1.15, za), (sx * 6.1, yb + 1.15, zb), (sx * 6.1, yb, zb), uvs=1.5)
            pm.quad((sx * 6.6, ya, za), (sx * 6.6, ya + 1.15, za), (sx * 6.6, yb + 1.15, zb), (sx * 6.6, yb, zb), uvs=1.5)
        for zz in np.arange(30.0, 108.1, 6.0):
            yb = BH(zz); pm.mesh(*box((sx * 6.35, yb + 0.95, zz), (1.0, 1.9, 1.0), uvs=1.5)); pm.mesh(*lathe([(0.0, yb + 1.9), (0.62, yb + 1.9), (0.5, yb + 2.1), (0.0, yb + 2.2)], 4, c=(sx * 6.35, 0, zz), uvs=1.0))
        emit(W, pm, S['stone2'], 'parapet')
        for zz in np.arange(36.0, 108.1, 12.0): lamp_post(W, S, sx * 6.35, BH(zz) + 2.2, zz, 2.6, True, 'bridge_lamp')
        pm = MB(2.0); pm.mesh(*box((sx * 8.0, 4.5, 27.0), (2.4, 9.0, 2.4), uvs=2.0)); pm.mesh(*lathe([(1.5, 9.0), (1.3, 9.6), (0.9, 10.6), (0.0, 11.4)], 4, c=(sx * 8.0, 0, 27.0), uvs=1.5)); emit(W, pm, S['stone2'], 'pylon')
    # plaza
    V, Nn, UV, T = grid((0, 0, 0), 148, 108, 37, 27, uvs=5.0); W.add(V + np.array([0, Y_DECK + 0.03, 160.0]), Nn, UV, T, S['marble'], name='plaza')
    V, Nn, UV, T = grid((0, 0, 0), 148, 22, 20, 6, uvs=5.0); W.add(V + np.array([0, Y_DECK + 0.03, 207.0]), Nn, UV, T, S['marble'], name='plaza2')
    for (r0, r1, mt, dy) in [(5.5, 21.0, 'marble_dim', 0.07), (21.0, 21.7, 'gold_flat', 0.09)]:
        V, Nn, UV, T = lathe([(r0, 0.0), (r1, 0.0)], 56, uvs=10.0); W.add(V + np.array([0, Y_DECK + dy, 150.0]), np.tile([0, 1, 0.0], (len(V), 1)), np.stack([V[:, 0], V[:, 2]], 1) / 8.0, T, S[mt], name='ring')
    st = MB(3.0)
    for k in range(17):
        y = 7.0 + 0.1765 * (k + 1); st.mesh(*box((0, (7.0 + y) / 2, 197.0 + k + 0.5), (60, y - 7.0, 1.0), uvs=3.0))
    emit(W, st, S['stone2'], 'steps')
    for sx in (-1, 1): balustrade(W, S, (sx * 74, Y_DECK, 110), (sx * 74, Y_DECK, 196), Y_DECK)
    balustrade(W, S, (-74, Y_DECK, 110), (-9, Y_DECK, 110), Y_DECK); balustrade(W, S, (9, Y_DECK, 110), (74, Y_DECK, 110), Y_DECK)
    # fountain
    fx, fz, fy = 0.0, 150.0, Y_DECK
    fm = MB(3.0)
    for P, sg in [([(5.6, 0.0), (6.0, 0.15), (6.1, 0.9), (5.8, 1.0), (5.5, 0.97), (5.5, 0.6), (0.0, 0.62)], 40), ([(0.5, 0.6), (0.85, 1.2), (0.8, 2.2), (1.4, 2.5), (2.9, 3.0), (3.4, 3.35), (3.35, 3.55), (3.0, 3.5), (2.8, 3.25), (0.0, 3.3)], 36), ([(0.0, 3.3), (0.45, 3.4), (0.5, 4.2), (0.4, 4.7), (1.4, 5.0), (1.9, 5.4), (1.85, 5.55), (1.6, 5.5), (1.4, 5.25), (0.0, 5.3)], 30)]:
        fm.mesh(*lathe([(r, fy + y) for r, y in P], sg, c=(fx, 0, fz), uvs=3.0))
    emit(W, fm, S['stone'], 'fountain')
    gm = MB(1.0); gm.mesh(*lathe([(r, fy + y) for r, y in [(0.0, 5.3), (0.3, 5.4), (0.22, 6.6), (0.5, 7.0), (0.7, 7.5), (0.0, 8.2)]], 18, c=(fx, 0, fz), uvs=1.0)); emit(W, gm, S['gold'], 'fountain_top')
    for (rr, yy) in [(5.45, 0.9), (2.8, 3.4), (1.4, 5.4)]:
        V, Nn, UV, T = lathe([(0.0, 0), (rr, 0)], 36, c=(fx, fy + yy, fz), uvs=6.0); W.add(V, np.tile([0, 1, 0.0], (len(V), 1)), np.stack([V[:, 0], V[:, 2]], 1) / 8.0, T, S['water_fx'], name='fountain_water')
    for k in range(8):
        a = k * np.pi / 4; lamp_post(W, S, fx + 6.6 * np.cos(a), fy, fz + 6.6 * np.sin(a), 1.6, k % 2 == 0, 'fountain_lamp')
    S['fountain'] = (fx, fy, fz)
    # gardens
    hedge = MB(2.0); rb = MB(1.0)
    for sx, seed in ((-1, 1), (1, 2)):
        rr = np.random.default_rng(seed)
        for k in range(7):
            zc = 124 + k * 10.5; xc = sx * 46; hedge.mesh(*box((xc, Y_DECK + 0.6, zc), (30, 1.2, 1.6), uvs=2.0))
            for q in range(9):
                V, Nn, UV, T, C = leaf_cards((xc + (q - 4) * 3.4, Y_DECK + 1.5, zc), 1.0, 6, rr, size=(1.1, 1.7), tint=(0.5, 0.65, 0.5), flat=0.5); rb.mesh(V, Nn, UV, T, C)
        for k in range(26):
            V, Nn, UV, T, C = leaf_cards((sx * rr.uniform(32, 62), Y_DECK + 0.7, rr.uniform(120, 192)), 1.3, 12, rr, size=(1.0, 1.7), tint=(1.0, 0.95, 0.95), flat=0.6); rb.mesh(V, Nn, UV, T, C)
    emit(W, hedge, S['hedge'], 'hedges'); emit(W, rb, S['rosebush'], 'rosebushes')
    for sx in (-1, 1):
        for zz in (122, 150, 178): lamp_post(W, S, sx * 22.0, Y_DECK, zz, 3.4, True, 'plaza_lamp')
        for zz in (130, 170):
            um = MB(1.0); um.mesh(*lathe([(0.5, 0), (0.7, 0.15), (0.5, 0.9), (0.45, 1.2), (0.8, 1.75), (0.95, 2.2), (0.75, 2.4), (0.0, 2.45)], 14, c=(sx * 66, Y_DECK, zz), uvs=1.0)); emit(W, um, S['stone2'], 'urn')
    # benches
    S['benches'] = []
    for (bx_, bz_, yaw) in ((2.0, 11.0, 0.0), (-40.0, 160.0, -np.pi / 2)):
        by = ground(bx_, bz_); bm = MB(1.5); R = rot_y(yaw)
        for p in [box((0, 0.46, 0), (2.4, 0.12, 0.62), uvs=1.5), box((-1.1, 0.22, 0), (0.18, 0.44, 0.6), uvs=1.5), box((1.1, 0.22, 0), (0.18, 0.44, 0.6), uvs=1.5), box((0, 0.88, -0.28), (2.4, 0.62, 0.1), uvs=1.5), box((-1.2, 0.58, -0.28), (0.14, 1.25, 0.16), uvs=1.5), box((1.2, 0.58, -0.28), (0.14, 1.25, 0.16), uvs=1.5)]:
            bm.mesh(*xform(p, R, (bx_, by, bz_)))
        emit(W, bm, S['stone2'], 'bench'); S['benches'].append((bx_, by, bz_, yaw))
    # oaks and grove path
    for (ox, oz, sc, sd) in [(-9, 7, 1.35, 1), (11, 4, 1.25, 2), (-15, 18, 1.15, 3), (17, 19, 1.3, 4), (-4, 26, 1.0, 5), (8, -9, 1.2, 6), (-13, -8, 1.3, 7), (22, -2, 1.1, 8), (-24, 4, 1.4, 9), (26, 12, 1.2, 10), (-30, 22, 1.0, 11), (31, 26, 1.1, 12), (0, -22, 1.3, 13), (-20, -22, 1.2, 14), (21, -20, 1.2, 15), (-42, -6, 1.3, 16), (40, 6, 1.3, 17)]:
        oak(W, S, ox, oz, sc, sd)
    pth = MB(2.5); zs_ = np.arange(-6.0, 30.1, 2.0)
    for za, zb in zip(zs_[:-1], zs_[1:]):
        ha, hb = float(terrain_h(0, za)) + 0.05, float(terrain_h(0, zb)) + 0.05; pth.quad((-2.4, ha, za), (2.4, ha, za), (2.4, hb, zb), (-2.4, hb, zb), uvs=2.5)
    emit(W, pth, S['cobble'], 'grove_path')
    for zz in (4.0, 16.0, 26.0):
        for sx in (-1, 1): lamp_post(W, S, sx * 2.9, float(terrain_h(sx * 2.9, zz)), zz, 2.4, True, 'path_lamp')
    # palace facade
    ops = [dict(cx=0, hw=4.2, ys=Y_FLOOR, yp=19.0, rise=6.5, pw=2.0)]
    for cx in (-26, -20, -14, -8, 8, 14, 20, 26): ops.append(dict(cx=cx, hw=1.6, ys=24.0, yp=34.0, rise=7.5, pw=2.0))
    for cx in (-25, -19, -13, -7, 7, 13, 19, 25): ops.append(dict(cx=cx, hw=1.4, ys=47.0, yp=55.0, rise=6.5, pw=2.0))
    peak = lambda x: 68.0 + 20.0 * max(0.0, 1 - abs(x) / 9.0) ** 1.5
    fw = wall(-30, 30, Y_DECK, peak, 3.0, ops, uvs=6.0, step=1.0, col=(0.95, 0.95, 1.0, 1.0)); emit(W, mb_place(fw, (0, 0, 214.0), 0.0), S['stone'], 'facade')
    gp = MB(1.0)
    for o in ops[1:]:
        x0_, x1_ = o['cx'] - o['hw'], o['cx'] + o['hw']; y1_ = o['yp'] + o['rise']
        gp.quad((x0_, o['ys'], 214.5), (x1_, o['ys'], 214.5), (x1_, y1_, 214.5), (x0_, y1_, 214.5), uv=np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float), n=(0, 0, -1))
    emit(W, gp, S['glass_win'], 'windows')
    R_ = rot_x(-np.pi / 2)
    V, Nn, UV, T = lathe([(0.0, 0.0), (6.2, 0.0)], 40, uvs=12.4); W.add(V @ R_.T + np.array([0, 43.0, 212.3]), np.tile([0, 0, -1.0], (len(V), 1)), np.stack([V[:, 0] / 12.4 + 0.5, 0.5 - V[:, 2] / 12.4], 1), T, S['rose_glass'], name='rose_window')
    V, Nn, UV, T = lathe([(6.2, 0.0), (6.9, 0.0)], 40, uvs=3.0); W.add(V @ R_.T + np.array([0, 43.0, 212.2]), np.tile([0, 0, -1.0], (len(V), 1)), UV, T, S['gold'], name='rose_frame')
    ex = MB(3.0)
    for yy in (22.5, 45.0, 66.5): ex.mesh(*box((0, yy, 212.2), (63.0, 0.9, 1.4), uvs=3.0))
    for bx_ in (-31, -15.5, 15.5, 31):
        ex.mesh(*box((bx_, 36.0, 212.4), (2.2, 58.0, 2.4), uvs=3.0)); ex.mesh(*lathe([(1.4, 0), (1.1, 0.4), (0.9, 3.0), (0.0, 7.5)], 8, c=(bx_, 66.0, 212.4), uvs=1.5))
    emit(W, ex, S['stone2'], 'facade_detail')
    # nave side walls (left runs z 352->214, right 214->352)
    for sx in (-1, 1):
        zc_ = (228, 244, 272, 287, 302, 317, 332)
        if sx > 0: ops = [dict(cx=c - 214.0, hw=1.5, ys=17.0, yp=29.0, rise=6.5) for c in zc_]; org = (24.0, 0, 214.0); yaw = -np.pi / 2
        else: ops = [dict(cx=352.0 - c, hw=1.5, ys=17.0, yp=29.0, rise=6.5) for c in zc_]; org = (-24.0, 0, 352.0); yaw = np.pi / 2
        wl = wall(0, 138.0, Y_DECK, 40.0, 2.0, ops, uvs=6.0, step=1.5, col=(0.95, 0.95, 1.0, 1.0)); emit(W, mb_place(wl, org, yaw), S['stone'], 'nave_wall')
        gp = MB(1.0)
        for c in zc_:
            gp.quad((sx * 24.0, 17.0, c - 1.5), (sx * 24.0, 17.0, c + 1.5), (sx * 24.0, 35.5, c + 1.5), (sx * 24.0, 35.5, c - 1.5), uv=np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float), n=(sx, 0, 0))
        emit(W, gp, S['glass_win'], 'nave_windows')
    bo = [dict(cx=-13, hw=2.2, ys=12.0, yp=26.0, rise=9.0), dict(cx=13, hw=2.2, ys=12.0, yp=26.0, rise=9.0), dict(cx=0, hw=3.2, ys=Y_FLOOR, yp=20.0, rise=10.0)]
    wl = wall(-24, 24, Y_DECK, 40.0, 2.0, bo, uvs=5.0, step=1.0, col=(0.95, 0.95, 1.0, 1.0)); emit(W, mb_place(wl, (0, 0, 351.0), np.pi), S['stone'], 'nave_back')
    rm = MB(6.0); pts = [(25.5 * t, 40.0 + 15.0 * (1 - abs(t) ** 1.7) ** 0.62) for t in np.linspace(-1, 1, 25)]
    for (xa, ya), (xb, yb2) in zip(pts[:-1], pts[1:]): rm.quad((xa, ya, 212.0), (xb, yb2, 212.0), (xb, yb2, 353.0), (xa, ya, 353.0), uvs=5.0)
    emit(W, rm, S['slate'], 'nave_roof')
    # wings
    for sx in (-1, 1):
        ops = [dict(cx=cx, hw=1.5, ys=16.0, yp=24.0, rise=5.5) for cx in np.arange(-26, 27, 8.0)]
        wl = wall(-30, 30, Y_DECK, 38.0, 3.0, ops, uvs=6.0, step=1.0, col=(0.95, 0.95, 1.0, 1.0)); emit(W, mb_place(wl, (sx * 60.0, 0, 214.0), 0.0), S['stone'], 'wing_front')
        gp = MB(1.0)
        for o in ops:
            gp.quad((sx * 60 + o['cx'] - o['hw'], o['ys'], 214.5), (sx * 60 + o['cx'] + o['hw'], o['ys'], 214.5), (sx * 60 + o['cx'] + o['hw'], o['yp'] + o['rise'], 214.5), (sx * 60 + o['cx'] - o['hw'], o['yp'] + o['rise'], 214.5), uv=np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float), n=(0, 0, -1))
        emit(W, gp, S['glass_win'], 'wing_windows')
        wo = MB(5.0); wo.mesh(*box((sx * 60, 22.5, 258.0), (60, 31.0, 88.0), uvs=6.0)); emit(W, wo, S['stone'], 'wing_mass')
        V, Nn, UV, T = grid((0, 0, 0), 52, 80, 13, 20, uvs=4.0); W.add(V + np.array([sx * 62.0, Y_TERR + 0.02, 262.0]), Nn, UV, T, S['marble' if sx < 0 else 'marble_dim'], name='terrace_floor')
        balustrade(W, S, (sx * 36, Y_TERR, 221), (sx * 88, Y_TERR, 221), Y_TERR, 0.8, 1.05); balustrade(W, S, (sx * 88, Y_TERR, 221), (sx * 88, Y_TERR, 302), Y_TERR, 0.8, 1.05); balustrade(W, S, (sx * 88, Y_TERR, 302), (sx * 36, Y_TERR, 302), Y_TERR, 0.8, 1.05)
    for zz in (228, 244, 260, 276, 292): lamp_post(W, S, -37.0, Y_TERR, zz, 3.0, zz in (228, 260, 292), 'terrace_lamp')
    for (px, pz_) in ((-48, 232), (-48, 290), (-80, 232), (-80, 290)):
        pm = MB(1.0); pm.mesh(*box((px, Y_TERR + 0.45, pz_), (4.0, 0.9, 4.0), uvs=1.5)); emit(W, pm, S['stone2'], 'planter')
        rr = np.random.default_rng(abs(int(px * 7 + pz_))); V, Nn, UV, T, C = leaf_cards((px, Y_TERR + 1.5, pz_), 1.5, 22, rr, size=(1.1, 1.8), tint=(1, 0.95, 0.95), flat=0.6); m2 = MB(1.0); m2.mesh(V, Nn, UV, T, C); emit(W, m2, S['rosebush'], 'planter_roses')
    # towers
    tower(W, S, 0, 332, Y_DECK, 17.0, 150.0, 70.0, 28, 'keep')
    for (tx, tz, r_, h_, rh) in [(-40, 330, 9.5, 90, 40), (40, 330, 9.5, 90, 40), (-88, 214, 8, 62, 34), (88, 214, 8, 62, 34), (-88, 300, 7.5, 70, 32), (88, 300, 7.5, 70, 32), (-30, 214, 5.5, 74, 30), (30, 214, 5.5, 74, 30), (-60, 330, 6, 60, 26), (60, 330, 6, 60, 26), (-24, 352, 5, 55, 24), (24, 352, 5, 55, 24)]:
        tower(W, S, tx, tz, Y_DECK, r_, h_, rh, 20, 'tower')
    for sx in (-1, 1):
        fb = MB(2.5)
        for zz in (228, 258, 288, 318):
            fb.mesh(*tube(bez(np.array([sx * 24.0, 36.0, zz]), np.array([sx * 29.0, 44.0, zz]), np.array([sx * 35.0, 40.0, zz]), np.array([sx * 41.0, 22.0, zz]), 9), np.linspace(0.7, 0.9, 9), 6, 2.0)); fb.mesh(*box((sx * 42.0, 14.0, zz), (2.4, 14.0, 2.4), uvs=2.5))
        emit(W, fb, S['stone2'], 'buttress')
    # distant citadels
    for i in range(70):
        a = rng.uniform(0, 2 * np.pi); d = rng.uniform(300, 1300); px, pz_ = d * np.cos(a) * 1.2, 200 + d * np.sin(a)
        if abs(px) < 120 and pz_ < 220: continue
        tower(W, S, px, pz_, float(terrain_h(px, pz_)) - 4, rng.uniform(7, 20), rng.uniform(80, 340), rng.uniform(80, 180), 10, 'far_tower')
    for k in range(4):
        cx_ = [-420, 380, -150, 520][k]; cz_ = [520, 560, 760, 300][k]
        for j in range(9): tower(W, S, cx_ + rng.normal() * 40, cz_ + rng.normal() * 40, float(terrain_h(cx_, cz_)) - 4, rng.uniform(9, 22), rng.uniform(120, 420), rng.uniform(70, 180), 12, 'citadel')
    aq = wall(0, 600, -40, 60.0, 14.0, [dict(cx=15 + 30 * k, hw=11.0, ys=-60.0, yp=8.0, rise=14.0, pw=2.0, pointed=False) for k in range(20)], uvs=12.0, step=3.0)
    emit(W, mb_place(aq, (700, 0, 500.0), np.pi / 2), S['stone'], 'aqueduct')
    return S
