"""Ethereal Day — scenery: serene futuristic city (Mirror's Edge clarity, Dragon Ball capsule forms, PSO conduits/rings),
distant pink palace (Disney-pink with FFXIII/XIV ornament).  Builds into a worldlib.World."""
import numpy as np
from worldlib import *
from worldlib import lathe as _lathe

TEX = '/tmp/work/tex_src/'
Y_CITY = -85.0
SUN_AZ = -0.39
SUN_EL = np.radians(34)

def sun_dir():
    return np.array([np.cos(SUN_EL) * np.cos(SUN_AZ), np.sin(SUN_EL), np.cos(SUN_EL) * np.sin(SUN_AZ)])

def sky_yaw(pano_phi=-2.06):
    return SUN_AZ - pano_phi

def torus_arc(R, rho, a0, a1, segs=48, tsegs=10):
    prof = [(R + rho * np.cos(t), rho * np.sin(t)) for t in np.linspace(-np.pi / 2, 3 * np.pi / 2, tsegs + 1)]
    return lathe(prof, segs, ang0=a0, ang1=a1)

def ao_col(V, y0, y1, dark=0.45, tint=(1, 1, 1)):
    k = 1 - dark * np.clip((y1 - V[:, 1]) / max(y1 - y0, 1e-3), 0, 1)
    return np.stack([k * tint[0], k * tint[1], k * tint[2], np.ones_like(k)], 1)

def cone_roof(r0, h, y0, segs=28, bulge=0.0, tip=0.0):
    """pointed spire profile with slight concave flare"""
    ts = np.linspace(0, 1, 9); prof = []
    for t in ts:
        r = r0 * (1 - t) ** (1.6 - bulge) * (1 - tip) + r0 * (1 - t) * tip
        prof.append((max(r, 0.0), y0 + h * t))
    prof = prof[::-1]
    return lathe(prof[::-1], segs)

def planar(p, cx, cz, R):
    V, N, UV, T = p; UV = np.stack([(V[:, 0] - cx) / (2 * R) + 0.5, (V[:, 2] - cz) / (2 * R) + 0.5], 1); return V, N, UV, T

def build_scene(W, rng_seed=11):
    rng = np.random.default_rng(rng_seed); info = dict(dyn=[], trees=[], stages=[])
    L = lambda n, **k: W.tex_file(TEX + n, 1024, name='S_' + n) if True else -1
    t = {n: W.tex_file(TEX + n + '.png', 1024, name='S_' + n) for n in
         ['plaza_marble_diffuse', 'plaza_marble_spec', 'plaza_marble_normal', 'stage_medallion_diffuse', 'stage_medallion_emissive', 'white_ceramic_diffuse',
          'white_ceramic_spec', 'white_ceramic_normal', 'mirrors_glass_diffuse', 'mirrors_glass_spec', 'palace_marble_diffuse', 'palace_marble_spec',
          'palace_roof_diffuse', 'tree_bark_diffuse', 'foliage_cluster_rgba', 'sakura_cluster_rgba']}
    W.sky_tex = W.tex_file(TEX + 'sky_panorama.png', 2048, name='S_sky')
    m = {}
    m['plaza'] = W.mat(t0=t['plaza_marble_diffuse'], t3=t['plaza_marble_spec'], t2=t['plaza_marble_normal'], nms=0.3, spec=0.12, gloss=110, refl=0.10, wrap=0.15, base=(0.60, 0.65, 0.76))
    m['plaza_dim'] = W.mat(t0=t['plaza_marble_diffuse'], t3=t['plaza_marble_spec'], base=(0.50, 0.56, 0.72), spec=0.1, gloss=90, refl=0.06, wrap=0.15)
    m['medal'] = W.mat(t0=t['stage_medallion_diffuse'], spec=0.12, gloss=110, refl=0.08, wrap=0.15, base=(0.72, 0.75, 0.84))
    m['medal_glow'] = W.mat(t0=t['stage_medallion_emissive'], flags=F_BLEND | F_ADD | F_UNLIT | F_NOCAST, base=(1.8, 1.8, 1.8), fog=0.0)
    m['ceramic'] = W.mat(t0=t['white_ceramic_diffuse'], t3=t['white_ceramic_spec'], spec=0.2, gloss=60, wrap=0.25, refl=0.05, base=(0.72, 0.76, 0.84))
    m['glass'] = W.mat(t0=t['mirrors_glass_diffuse'], t3=t['mirrors_glass_spec'], spec=0.9, gloss=90, refl=0.55, wrap=0.2)
    m['palace_wall'] = W.mat(t0=t['palace_marble_diffuse'], t3=t['palace_marble_spec'], spec=0.5, gloss=60, wrap=0.3, refl=0.08, base=(1.05, 1.0, 1.02))
    m['palace_roof'] = W.mat(t0=t['palace_roof_diffuse'], spec=0.9, gloss=80, wrap=0.3, refl=0.18, rim=0.2)
    m['gold'] = W.mat(base=(1.0, 0.72, 0.28), spec=1.6, gloss=70, refl=0.35, wrap=0.2)
    m['white'] = W.mat(base=(0.74, 0.76, 0.82), spec=0.35, gloss=40, wrap=0.3)
    m['red'] = W.mat(base=(0.95, 0.12, 0.08), spec=0.6, gloss=60, wrap=0.25)
    m['orange'] = W.mat(base=(1.0, 0.45, 0.08), spec=0.5, gloss=50, wrap=0.25)
    m['pinkwall'] = W.mat(base=(1.0, 0.62, 0.78), spec=0.5, gloss=60, wrap=0.3)
    m['cyan_e'] = W.mat(base=(0.2, 0.9, 1.0), emis=(0.4, 2.2, 3.0), flags=F_UNLIT | F_NOCAST, fog=1.0)
    m['pink_e'] = W.mat(base=(1.0, 0.4, 0.75), emis=(2.4, 0.8, 1.6), flags=F_UNLIT | F_NOCAST)
    m['white_e'] = W.mat(base=(1, 1, 1), emis=(2.0, 2.0, 2.2), flags=F_UNLIT | F_NOCAST)
    m['crystal'] = W.mat(base=(1.0, 0.55, 0.85), emis=(1.2, 0.35, 0.8), spec=1.5, gloss=90, refl=0.5, wrap=0.4)
    m['rail'] = W.mat(base=(0.75, 0.92, 1.0), ba=0.16, flags=F_BLEND | F_NOCAST | F_DOUBLE | F_NORECV, spec=1.0, gloss=80, refl=0.8, wrap=0.4)
    m['lawn'] = W.mat(base=(0.30, 0.62, 0.30), spec=0.05, wrap=0.5)
    m['bark'] = W.mat(t0=t['tree_bark_diffuse'], spec=0.05, wrap=0.4, base=(0.9, 0.8, 0.8))
    m['leaf'] = W.mat(t0=t['foliage_cluster_rgba'], flags=F_ATEST | F_DOUBLE, aref=0.45, wrap=0.6, spec=0.15, gloss=30, sss=0.0)
    m['sakura'] = W.mat(t0=t['sakura_cluster_rgba'], flags=F_ATEST | F_DOUBLE, aref=0.45, wrap=0.7, spec=0.1, gloss=20, base=(1.08, 1.0, 1.05))
    m['street'] = W.mat(t0=t['white_ceramic_diffuse'], base=(0.55, 0.62, 0.78), spec=0.0, wrap=0.4)
    m['shadowbase'] = W.mat(base=(0.35, 0.42, 0.6), spec=0.0, wrap=0.4)
    info['m'] = m
    A = lambda p, mat, col=None: W.add(p[0], p[1], p[2], p[3], mat, col=col)

    # ------------------------------------------------------------ ground far-field
    A(grid((0, Y_CITY, 0), 6000, 6000, 1, 1, uvs=60.0), m['street'])
    # ------------------------------------------------------------ main plaza (roof terrace) + stage
    A(box((0, -2.0, -5), (88, 4.0, 90), uvs=6.0), m['plaza'])           # slab, top at y=0
    A(box((0, -32.5, -5), (84, 60, 86), uvs=20.0), m['ceramic'])
    # plaza podium sides darker with glass bands
    A(planar(lathe([(0, 0.0), (9.4, 0.0), (9.4, 0.34), (9.0, 0.38), (0, 0.38)], 64), 0, 0, 9.0), m['medal'])
    p = planar(lathe([(0, 0.395), (9.0, 0.395), (9.0, 0.40), (0, 0.40)], 64), 0, 0, 9.0); A(p, m['medal_glow'])
    A(lathe([(9.0, 0.30), (9.6, 0.30), (9.6, 0.10), (9.0, 0.10)], 64, uvs=1), m['cyan_e'])
    A(lathe([(9.65, 0.0), (9.65, 0.2), (10.4, 0.0)], 64), m['white'])
    # radial light strips on plaza leading out
    for ang in np.arange(0, 2 * np.pi, np.pi / 4):
        c, s = np.cos(ang), np.sin(ang)
        A(box((c * 22, 0.012, s * 22), (24, 0.02, 0.14), rot_y=-ang), m['pink_e'])
    # plaza border: ring + red accent track (Mirror's Edge runner stripe)
    for (cx, cz, sx, sz) in [(0, 39.8, 88, 0.5), (-43.8, -5, 0.5, 90), (43.8, -5, 0.5, 90)]:
        A(box((cx, 0.04, cz), (sx, 0.08, sz)), m['red'])
    # glass railings with white rails
    rail = lambda cx, cz, sx, sz: (A(box((cx, 0.65, cz), (sx, 1.1, sz), bottom=False), m['rail']), A(box((cx, 1.22, cz), (sx + (0.12 if sz < 1 else 0), 0.07, sz + (0.12 if sx < 1 else 0))), m['white_e']))
    rail(0, 40.6, 88, 0.1); rail(-44.4, -5, 0.1, 90); rail(44.4, -5, 0.1, 90); rail(-22, -50.2, 44, 0.1); rail(22, -50.2, 44, 0.1)
    # capsule domes flanking (Dragon Ball)
    def dome(cx, cz, r, hb, cm=m['ceramic'], stripe=m['pink_e'], y=0.0):
        lathe_ = _lathe
        lathe = lambda prof, segs, **k: lathe_(prof, segs, c=(cx, 0, cz), **k)
        A(lathe([(r, y), (r, y + hb)], 40, uvs=6.0), m['glass'], col=None)
        A(lathe([(r + 0.15, y + hb - 0.4), (r + 0.4, y + hb), (r + 0.15, y + hb + 0.3)], 40), stripe)
        prof = [(r * np.cos(a), y + hb + r * 0.85 * np.sin(a)) for a in np.linspace(0, np.pi / 2, 14)]
        A(lathe(prof, 44, uvs=5.0), cm)
        A(lathe([(r + 0.3, y), (r + 0.3, y + 0.5), (r, y + 0.9)], 40), m['white'])
        A(lathe([(0.35, y + hb + r * 0.85), (0.35, y + hb + r * 0.85 + 2.2), (0.0, y + hb + r * 0.85 + 2.8)], 12), m['gold'])
    dome(-40, 20, 11.0, 5.0); dome(41, 14, 9.5, 4.0, stripe=m['cyan_e']); dome(-37, -33, 8.0, 3.5, stripe=m['cyan_e']); dome(36, -36, 10.0, 4.5)
    for (cx, cz, sx, sz, hh, mat) in [(-33, -45.5, 16, 10, 3.2, 'ceramic'), (33, -45.5, 16, 10, 3.0, 'ceramic')]:
        pass
    # red Mirror's-Edge accent pillars/rails on plaza edge + orange crates (runner props)
    for x in (-30, -14, 14, 30):
        A(box((x, 1.5, 37.5), (0.5, 3.0, 0.5)), m['red']); A(box((x, 3.1, 37.5), (1.6, 0.2, 0.6)), m['white'])
    # ------------------------------------------------------------ sakura trees + planters
    def planter(cx, cz, r, edge=m['cyan_e']):
        lathe_ = _lathe
        lathe = lambda prof, segs, **k: lathe_(prof, segs, c=(cx, 0, cz), **k)
        A(lathe([(r, 0.0), (r, 0.7), (r - 0.25, 0.8), (r - 0.4, 0.55), (0, 0.55)], 40, uvs=3.0), m['plaza_dim'])
        A(lathe([(r - 0.02, 0.62), (r + 0.02, 0.62), (r + 0.02, 0.69), (r - 0.02, 0.69)], 40), edge)
        return lathe_([(0, 0.58), (r - 0.4, 0.58), (r - 0.4, 0.62), (0, 0.66)], 36)
    def tree(cx, cz, y0, h, spread, mat, seed, n=34):
        r_ = np.random.default_rng(seed)
        tr = lathe([(0.55, y0), (0.40, y0 + 0.6), (0.22, y0 + h * 0.55), (0.13, y0 + h * 0.85)], 14, uvs=1.6); A(xform(tr, None, (cx, 0, cz)), m['bark'])
        parts = []; centers = []
        for k in range(5):
            a = r_.uniform(0, 2 * np.pi); ln = spread * r_.uniform(0.75, 1.1); ty = y0 + h * r_.uniform(0.58, 0.8)
            ax = np.array([np.cos(a), 0.55, np.sin(a)]); ax /= np.linalg.norm(ax)
            br = lathe([(0.0, 0), (0.15, 0), (0.08, ln * 0.8), (0.0, ln)], 8, uvs=1.4)
            # align Y axis to ax
            up = np.array([0, 1, 0.0]); v = np.cross(up, ax); c_ = up @ ax; vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); R = np.eye(3) + vx + vx @ vx / (1 + c_)
            A(xform(br, R, (cx, ty, cz)), m['bark']); centers.append(np.array([cx, ty, cz]) + ax * ln * 0.9)
        cc = np.array([cx, y0 + h * 0.86, cz]); centers.append(cc)
        V = []; N = []; UV = []; T = []
        for i in range(n):
            base = centers[r_.integers(0, len(centers))] + r_.normal(0, spread * 0.32, 3) * np.array([1, 0.55, 1]) + np.array([0, spread * 0.25, 0])
            sz = r_.uniform(2.3, 3.4) * (spread / 3.6) ** 0.5 * 1.35; yaw = r_.uniform(0, 2 * np.pi); tilt = r_.uniform(-0.5, 0.5)
            R = rot_y(yaw) @ rot_x(tilt)
            g = np.linspace(-0.5, 0.5, 4); k0 = len(V)
            for gy in g:
                for gx in g:
                    p_ = np.array([gx * sz, gy * sz, 0.18 * sz * (gx * gx + gy * gy) * 2 - 0.1 * sz]); w = R @ p_ + base
                    V.append(w); n_ = w - cc; N.append(n_ / (np.linalg.norm(n_) + 1e-6) * 0.8 + np.array([0, 0.45, 0])); UV.append((gx + 0.5, 1 - (gy + 0.5)))
            for j in range(3):
                for i2 in range(3):
                    a_ = k0 + j * 4 + i2; T += [(a_, a_ + 4, a_ + 1), (a_ + 1, a_ + 4, a_ + 5)]
        V = np.array(V); N = np.array(N); N /= np.linalg.norm(N, axis=1, keepdims=True)
        col = np.ones((len(V), 4)); col[:, :3] = 0.82 + 0.25 * (np.clip((V[:, 1] - y0) / (h * 1.3), 0, 1))[:, None]
        W.add(V, N, np.array(UV), np.array(T), mat, col=col)
        info['trees'].append(dict(pos=(cx, y0 + h, cz), spread=spread))
    planters = [(-21, 14, 3.4, 'sakura'), (22, 11, 3.2, 'sakura'), (-28, -24, 3.8, 'sakura'), (28, -22, 3.4, 'leaf'), (-12, 30, 2.6, 'sakura'), (14, 29, 2.6, 'sakura'), (-18, -8, 2.2, 'leaf'), (20, -10, 2.2, 'sakura')]
    for i, (cx, cz, r, kind) in enumerate(planters):
        lawn = planter(cx, cz, r, m['pink_e'] if kind == 'sakura' else m['cyan_e']); A(xform(lawn, None, (cx, 0, cz)), m['lawn'])
        tree(cx, cz, 0.6, 6.5 + r * 0.9, 3.4 + r * 0.55, m['sakura'] if kind == 'sakura' else m['leaf'], 100 + i)
    # ------------------------------------------------------------ promenade bridge toward the palace (-Z)
    z0, z1 = -50.0, -120.0; zc = (z0 + z1) / 2; Lb = abs(z1 - z0)
    A(box((0, -1.2, zc), (18, 2.4, Lb), uvs=6.0), m['plaza'])
    A(box((0, -3.2, zc), (15, 1.6, Lb)), m['white'])
    for sx in (-8.6, 8.6): A(box((sx, 0.05, zc), (0.5, 0.1, Lb)), m['red'])
    A(box((0, 0.012, zc), (0.35, 0.02, Lb)), m['cyan_e'])
    for sx in (-9.2, 9.2): A(box((sx, 0.65, zc), (0.1, 1.1, Lb), bottom=False), m['rail']); A(box((sx, 1.22, zc), (0.2, 0.08, Lb)), m['white_e'])
    for zz in np.arange(z0 - 8, z1 + 4, -16.0):
        R_ = 9.3
        A(xform(torus_arc(R_, 0.28, 0, np.pi, 48, 8), rot_x(np.pi / 2) @ rot_y(0) if False else None, (0, 0, 0)), m['white']) if False else None
        arc = torus_arc(R_, 0.3, 0, np.pi, 52, 8)     # lies in XZ plane half-ring; rotate to stand in XY plane
        A(xform(arc, rot_x(np.pi / 2), (0, 0.0, zz)), m['white'])
        arc2 = torus_arc(R_ - 0.55, 0.09, 0, np.pi, 52, 6); A(xform(arc2, rot_x(np.pi / 2), (0, 0.0, zz)), m['cyan_e'])
        arc3 = torus_arc(R_ + 0.5, 0.06, 0, np.pi, 52, 6); A(xform(arc3, rot_x(np.pi / 2), (0, 0.0, zz)), m['pink_e'])
    for zz in np.arange(z0 - 14, z1, -30.0):
        A(lathe([(2.0, Y_CITY), (1.8, -4), (4.5, -3.3)], 20, uvs=8.0), m['ceramic']) if False else A(xform(lathe([(2.2, Y_CITY), (1.5, -30), (1.6, -3.4)], 18, uvs=8.0), None, (0, 0, zz)), m['ceramic'])
    # monorail beside bridge
    A(box((17.5, 5.0, zc - 20), (1.4, 0.7, Lb + 200)), m['white']); A(box((17.5, 5.38, zc - 20), (0.5, 0.06, Lb + 200)), m['cyan_e'])
    for zz in np.arange(60, -330, -26.0): A(xform(lathe([(0.9, Y_CITY), (0.6, 0), (0.9, 4.65)], 12, uvs=8.0), None, (17.5, 0, zz)), m['ceramic'])
    # ------------------------------------------------------------ dome terrace S2 (circle at z=-196)
    c2 = (0.0, -146.0); info['stages'] = [(0, 0, 0), (c2[0], 0, c2[1])]
    A(lathe([(0, -2.0), (26, -2.0), (26, 0.0), (0, 0.0)], 64, uvs=6.0, c=(c2[0], 0, c2[1])), m['plaza'])
    A(lathe([(26, -0.02), (26.4, -0.02), (26.4, -9.0), (14, -30), (12, Y_CITY)], 64, uvs=12.0, c=(c2[0], 0, c2[1])), m['ceramic'])
    A(lathe([(25.6, 0.0), (26.5, 0.0), (26.5, 0.5), (25.6, 0.5)], 64, c=(c2[0], 0, c2[1])), m['cyan_e'])
    A(planar(lathe([(0, 0.01), (17, 0.01), (17, 0.02), (0, 0.02)], 64, c=(c2[0], 0, c2[1])), c2[0], c2[1], 17), m['medal']); A(planar(lathe([(0, 0.03), (17, 0.03), (17, 0.035), (0, 0.035)], 64, c=(c2[0], 0, c2[1])), c2[0], c2[1], 17), m['medal_glow'])
    for a in np.arange(0, 2 * np.pi, np.pi / 3):
        cx, cz = c2[0] + 22.2 * np.cos(a + 0.3), c2[1] + 22.2 * np.sin(a + 0.3)
        lawn = planter(cx, cz, 2.5, m['pink_e']); A(xform(lawn, None, (cx, 0, cz)), m['lawn']); tree(cx, cz, 0.6, 7.8, 4.4, m['sakura'] if int(a * 3) % 2 == 0 else m['leaf'], 300 + int(a * 10))
    # crystal obelisk + halo anchors
    A(lathe([(0, 0.0), (2.2, 0.0), (2.0, 0.8), (0, 0.8)], 8), m['white'], ) if False else None
    cr = lathe([(0, 0.4), (1.8, 0.9), (1.6, 7.0), (0.9, 12.0), (0, 15.5)], 6, uvs=3.0); A(xform(cr, None, (c2[0], 0, c2[1])), m['crystal'])
    A(xform(lathe([(0, 0.0), (3.4, 0.0), (3.2, 0.5), (2.6, 0.75), (0, 0.75)], 24), None, (c2[0], 0, c2[1])), m['white'])
    # ------------------------------------------------------------ dynamic halo rings (bones 214+)
    def halo(R, rho, segs_arcs, mat):
        parts = []
        for k in range(segs_arcs):
            a0 = k * 2 * np.pi / segs_arcs + 0.07; a1 = (k + 1) * 2 * np.pi / segs_arcs - 0.07
            parts.append(torus_arc(R, rho, a0, a1, 40, 8))
        return merge(parts)
    def dyn(p, mat, slot):
        n = len(p[0]); bi = np.zeros((n, 4), np.uint16); bi[:, 0] = slot; bw = np.zeros((n, 4), np.float32); bw[:, 0] = 1
        W.add(p[0], p[1], p[2], p[3], mat, skin=(bi, bw))
    slot = 214
    halos = [dict(c=(0, 24, 0), R=34, rho=0.35, n=3, mat='cyan_e', tilt=(0.12, 0.0), w=0.10),
             dict(c=(0, 24, 0), R=30.5, rho=0.14, n=5, mat='pink_e', tilt=(-0.18, 0.1), w=-0.16),
             dict(c=(0, 24, 0), R=38, rho=0.12, n=7, mat='white_e', tilt=(0.3, -0.2), w=0.07),
             dict(c=(c2[0], 20, c2[1]), R=16, rho=0.22, n=3, mat='pink_e', tilt=(0.25, 0), w=0.22),
             dict(c=(c2[0], 20, c2[1]), R=20, rho=0.12, n=4, mat='cyan_e', tilt=(-0.35, 0.2), w=-0.14)]
    for h in halos:
        dyn(halo(h['R'], h['rho'], h['n'], None), m[h['mat']], slot); h['slot'] = slot; info['dyn'].append(dict(kind='spin', **h)); slot += 1
    # monorail train
    cars = []
    for k in range(6): cars.append(xform(box((k * 9.0, 0, 0), (8.2, 2.6, 2.6), uvs=3.0), None, (0, 0, 0)))
    train = merge(cars); dyn(train, m['white'], slot); info['dyn'].append(dict(kind='train', slot=slot, x=17.5, y=6.45, z0=60, v=-34.0, wrap=520)); slot += 1
    tw = merge([xform(box((k * 9.0, 0.35, 1.31), (7.4, 0.7, 0.05)), None) for k in range(6)] + [xform(box((k * 9.0, 0.35, -1.31), (7.4, 0.7, 0.05)), None) for k in range(6)])
    dyn(tw, m['cyan_e'], slot - 0) if False else None
    # airships
    for k, (x0, y0_, z0_, v) in enumerate([(-700, 150, -500, 5.0), (500, 190, -900, -4.0), (-300, 95, -150, 3.2)]):
        prof = [(0, -28), (5, -22), (8.5, -10), (9.5, 0), (8.5, 12), (5, 22), (2, 28), (0, 30)]
        body = lathe([(r_, y_) for r_, y_ in prof], 24, uvs=8.0); body = xform(body, rot_z(np.pi / 2), (0, 0, 0))
        fin = merge([xform(box((-26, 0, 0), (7, 0.5, 11)), None), xform(box((-26, 0, 0), (7, 11, 0.5)), None)])
        gon = xform(lathe([(0, -3.3), (2.5, -3), (3.0, -1), (0, 0)], 12), None, (0, -10.5, 0))
        dyn(body, m['white'], slot); dyn(fin, m['pinkwall'], slot); dyn(gon, m['gold'], slot)
        sc = 1.6 if k != 2 else 1.0
        info['dyn'].append(dict(kind='ship', slot=slot, x0=x0, y=y0_, z0=z0_, v=v, scale=sc)); slot += 1
    info['nslots'] = slot
    # ------------------------------------------------------------ city skyline
    def tower(x, z, ytop, r, kind, segs):
        h = ytop - Y_CITY; yb = Y_CITY
        if kind == 0:    # glass banded cylinder tower with ceramic crown
            prof = [(r * 1.15, yb), (r * 1.15, yb + 6), (r, yb + 7), (r, ytop - 8), (r * 1.06, ytop - 6), (r * 1.06, ytop - 2.5), (r * 0.9, ytop - 2.5)]
            V, N, UV, T = lathe(prof[:5], segs, uvs=24.0); col = ao_col(V, yb, yb + min(60, h), 0.4, (0.9, 0.95, 1.0))
            W.add(V, N, UV, T, m['glass'], col=col, name='tower')
            A(xform(lathe([(r * 1.06, ytop - 8), (r * 1.1, ytop - 6), (r * 1.1, ytop - 2.5), (r * 0.9, ytop - 2.2), (r * 0.9, ytop - 2.0), (r * 0.62, ytop - 2.0), (r * 0.62, ytop)], segs, uvs=6.0), None, (x, 0, z)), m['ceramic']) if False else None
            A(lathe([(r * 1.0, ytop - 8.2), (r * 1.12, ytop - 7), (r * 1.12, ytop - 2.5), (r * 0.95, ytop - 2.2), (0, ytop - 2.2)], segs, uvs=6.0), m['ceramic']) if False else None
            return prof, True
        return None, False
    def add_tower(x, z, ytop, r, kind, segs, tint):
        yb = Y_CITY; c = (x, 0, z)
        if kind == 0:   # banded glass cylinder
            sh = lathe([(r * 1.12, yb), (r * 1.12, yb + 5), (r, yb + 6), (r, ytop - 7)], segs, uvs=24.0)
            V = sh[0]; col = ao_col(V, yb, yb + 70, 0.45, tint); W.add(sh[0] + np.array(c), sh[1], sh[2], sh[3], m['glass'], col=col)
            cr = lathe([(r, ytop - 7), (r * 1.08, ytop - 6.3), (r * 1.08, ytop - 2.6), (r * 0.8, ytop - 2.4), (r * 0.8, ytop - 1.5), (r * 0.5, ytop - 1.4), (r * 0.5, ytop + 3.0), (r * 0.2, ytop + 3.5), (0.0, ytop + 3.6)], segs, uvs=5.0)
            W.add(cr[0] + np.array(c), cr[1], cr[2], cr[3], m['ceramic'], col=np.tile([*tint, 1.0], (len(cr[0]), 1)))
            band = lathe([(r * 1.09, ytop - 4.6), (r * 1.09, ytop - 4.1)], segs); W.add(band[0] + np.array(c), band[1], band[2], band[3], m[('cyan_e', 'pink_e', 'white_e')[int(x * 7 + z) % 3]])
            if r > 9:
                sp = lathe([(0.4, ytop + 3), (0.15, ytop + 22)], 6); W.add(sp[0] + np.array(c), sp[1], sp[2], sp[3], m['white'])
        elif kind == 1:   # capsule dome tower (Dragon Ball): cylinder + dome + stripe
            hb = ytop - yb - r * 0.8; sh = lathe([(r * 1.08, yb), (r, yb + 4), (r, yb + hb)], segs, uvs=24.0); col = ao_col(sh[0], yb, yb + 60, 0.4, tint)
            W.add(sh[0] + np.array(c), sh[1], sh[2], sh[3], m['glass'], col=col)
            prof = [(r * np.cos(a), yb + hb + r * 0.8 * np.sin(a)) for a in np.linspace(0, np.pi / 2, 10)]
            d = lathe(prof, segs, uvs=10.0); W.add(d[0] + np.array(c), d[1], d[2], d[3], m['ceramic'], col=np.tile([*tint, 1.0], (len(d[0]), 1)))
            st = lathe([(r + 0.2, yb + hb - 0.8), (r + 0.5, yb + hb), (r + 0.2, yb + hb + 0.6)], segs); W.add(st[0] + np.array(c), st[1], st[2], st[3], m[('pink_e', 'cyan_e', 'red')[int(x + z) % 3]])
        else:   # slab: glass box with setback crown
            w_ = r * 1.5; d_ = r * 1.1; hh = ytop - yb
            b = box((x, yb + hh / 2, z), (w_, hh, d_), uvs=24.0); W.add(b[0], b[1], b[2], b[3], m['glass'], col=ao_col(b[0], yb, yb + 70, 0.45, tint))
            b2 = box((x, ytop + 1.2, z), (w_ * 1.04, 2.4, d_ * 1.04), uvs=8.0); W.add(b2[0], b2[1], b2[2], b2[3], m['ceramic'])
            b3 = box((x, ytop + 4.2, z), (w_ * 0.55, 3.6, d_ * 0.55), uvs=8.0); W.add(b3[0], b3[1], b3[2], b3[3], m['white'])
            b4 = box((x, ytop + 2.45, z), (w_ * 1.06, 0.25, d_ * 1.06), uvs=8.0); W.add(b4[0], b4[1], b4[2], b4[3], m[('cyan_e', 'pink_e', 'white_e')[int(x - z) % 3]])
    placed = []
    def ok(x, z, r):
        if abs(x) < 56 + r and -58 - r < z < 46 + r: return False
        if abs(x) < 24 + r and -190 < z < -40: return False
        if (x * x + (z + 146) ** 2) ** 0.5 < 34 + r: return False
        if abs(x - 17.5) < 8 + r and z < 70 and z > -340: return False
        for (px, pz, pr) in placed:
            if (x - px) ** 2 + (z - pz) ** 2 < (r + pr + 7) ** 2: return False
        return True
    tints = [(1.0, 1.0, 1.05), (1.05, 0.97, 1.05), (0.97, 1.05, 1.05), (1.06, 1.0, 0.95), (1.0, 1.04, 0.98)]
    n_try = 0; count = 0
    while count < 150 and n_try < 6000:
        n_try += 1
        ang = rng.uniform(0, 2 * np.pi); dist = 62 + 780 * rng.random() ** 1.5
        x, z = dist * np.cos(ang), dist * np.sin(ang) * 1.0 - 20
        r = rng.uniform(7, 15) if dist < 300 else rng.uniform(10, 24)
        if not ok(x, z, r): continue
        az = np.degrees(np.arctan2(x - (-200), -(z + 1000) * -1)) if False else None
        ytop = -30 + 140 * rng.random() ** 1.7 + (dist / 800) * 90 * rng.random() if dist > 120 else -40 + 62 * rng.random()
        # keep the palace sight-line open: wedge toward -Z limited height
        ax_ = np.degrees(np.arctan2(x + 120, -z + 0.001)) if z < 0 else 90
        if z < -30 and abs(np.degrees(np.arctan2(x - (-120) * (-z) / 1000, -z))) < 14 and dist < 900: ytop = min(ytop, -14 - 8 * rng.random())
        kind = int(rng.choice([0, 0, 1, 2, 1])); segs = 28 if dist < 260 else 16
        add_tower(x, z, ytop, r, kind, segs, tints[count % 5]); placed.append((x, z, r)); count += 1
    info['n_towers'] = count
    # ------------------------------------------------------------ distant pink palace (center ~ (-120,Y,-1000))
    pc = np.array([-120.0, 0, -1020.0]); yb = -70.0
    def place(p, y=0.0): return xform(p, None, (pc[0], y, pc[2]))
    tiers = [(300, 0, 16), (250, 16, 34), (205, 34, 54)]
    for R_, a_, b_ in tiers:
        A(place(lathe([(0, yb + a_), (R_, yb + a_), (R_, yb + b_), (R_ - 6, yb + b_ + 2), (0, yb + b_ + 2)], 56, uvs=60.0)), m['plaza_dim'])
        A(place(lathe([(R_ + 0.5, yb + b_ - 3), (R_ + 2.5, yb + b_ - 2), (R_ + 0.5, yb + b_)], 56)), m['gold'])
    ybk = yb + 56
    # lawns on tiers
    for R_, a_, b_ in tiers[:2]:
        A(place(lathe([(R_ - 8, yb + b_ + 0.2), (R_ - 38, yb + b_ + 0.5), (R_ - 40, yb + b_ + 0.3)], 56)), m['lawn'])
    def spire_tower(x, z, r, h, rh, y0, segs=28, gold_band=True):
        sh = lathe([(r * 1.25, y0), (r * 1.08, y0 + 3), (r, y0 + 6), (r * 0.96, y0 + h * 0.6), (r * 0.9, y0 + h)], segs, uvs=r * 3.2)
        A(place(xform(sh, None, (x, 0, z))), m['palace_wall'])
        A(place(xform(lathe([(r * 1.35, y0 + h - 4), (r * 1.55, y0 + h - 2.5), (r * 1.3, y0 + h - 0.3), (r * 0.95, y0 + h)], segs), None, (x, 0, z))), m['white'])
        A(place(xform(lathe([(r * 1.52, y0 + h - 2.3), (r * 1.52, y0 + h - 1.8)], segs), None, (x, 0, z))), m['gold'])
        A(place(xform(lathe([(r * 0.92, y0 + h * 0.6 - 1), (r * 1.2, y0 + h * 0.6), (r * 1.1, y0 + h * 0.6 + 0.8)], segs), None, (x, 0, z))), m['gold'])
        ts = np.linspace(0, 1, 10); rp = [(r * 1.28 * (1 - u) ** 1.7 + r * 0.05 * (1 - u), y0 + h + rh * u) for u in ts]
        A(place(xform(lathe(rp, segs, uvs=r * 2.2), None, (x, 0, z))), m['palace_roof'])
        A(place(xform(lathe([(r * 1.3, y0 + h - 0.2), (r * 1.34, y0 + h + 0.8), (r * 1.2, y0 + h + 1.4)], segs), None, (x, 0, z))), m['gold'])
        A(place(xform(lathe([(0.0, y0 + h + rh - 1), (r * 0.12, y0 + h + rh + 1.5), (0.0, y0 + h + rh + 5.0 + r * 0.3)], 10), None, (x, 0, z))), m['crystal'])
    spire_tower(0, 0, 30, 150, 110, ybk)                   # central keep
    for k in range(4):
        a = np.pi / 4 + k * np.pi / 2; spire_tower(88 * np.cos(a), 88 * np.sin(a), 15, 100 - 8 * (k % 2), 56, ybk)
    for k in range(8):
        a = k * np.pi / 4 + 0.2; spire_tower(150 * np.cos(a), 150 * np.sin(a), 9.5, 62 + 10 * (k % 3), 38, ybk - 10)
    for k in range(10):
        a = k * np.pi / 5 + 0.1; spire_tower(222 * np.cos(a), 222 * np.sin(a), 7, 38 + 6 * (k % 2), 28, yb + 34 - 10 + 6 * 0)
    # connecting curtain halls / buttress bridges (flat, pink-white)
    for k in range(4):
        a = np.pi / 4 + k * np.pi / 2; ln = 88 - 40; mid = 88 * 0.5 + 15 * 0.5
        hall = box((mid * np.cos(a), ybk + 60, mid * np.sin(a)), (ln, 9, 7.0), uvs=10.0, rot_y=-a); A(place(hall), m['palace_wall'])
        hr = box((mid * np.cos(a), ybk + 65, mid * np.sin(a)), (ln + 1, 1.2, 8.0), rot_y=-a); A(place(hr), m['gold'])
    # grand front gate arch (facing +Z) and crystal halo behind the keep
    A(place(xform(torus_arc(24, 2.2, 0, np.pi, 40, 8), rot_x(np.pi / 2), (0, ybk, 175))), m['gold'])
    A(place(xform(torus_arc(20, 0.9, 0, np.pi, 40, 8), rot_x(np.pi / 2), (0, ybk, 175))), m['pink_e'])
    for sx in (-24, 24): A(place(box((sx, ybk + 14, 175), (4.5, 28, 4.5), uvs=8.0)), m['palace_wall'])
    A(place(box((0, ybk + 1.5, 120), (14, 3, 120), uvs=10.0)), m['plaza'])    # grand approach
    halo_p = merge([torus_arc(88, 1.6, a0, a0 + 1.9, 60, 8) for a0 in (0.1, 2.2, 4.3)])
    n_ = len(halo_p[0]); bi = np.zeros((n_, 4), np.uint16); bi[:, 0] = slot; bw = np.zeros((n_, 4), np.float32); bw[:, 0] = 1
    W.add(halo_p[0], halo_p[1], halo_p[2], halo_p[3], m['pink_e'], skin=(bi, bw))
    info['dyn'].append(dict(kind='spin', slot=slot, c=(pc[0], ybk + 170, pc[2] - 25), R=1, tilt=(np.pi / 2 - 0.12, 0.0), w=0.05)); slot += 1
    halo2 = merge([torus_arc(106, 0.7, a0, a0 + 2.6, 60, 6) for a0 in (0.5, 3.4)])
    n_ = len(halo2[0]); bi = np.zeros((n_, 4), np.uint16); bi[:, 0] = slot; bw = np.zeros((n_, 4), np.float32); bw[:, 0] = 1
    W.add(halo2[0], halo2[1], halo2[2], halo2[3], m['cyan_e'], skin=(bi, bw))
    info['dyn'].append(dict(kind='spin', slot=slot, c=(pc[0], ybk + 170, pc[2] - 25), R=1, tilt=(np.pi / 2 - 0.12, 0.0), w=-0.035)); slot += 1
    info['nslots'] = slot; info['palace'] = pc.tolist()
    return info

def dyn_matrices(info, t, nbones):
    """extra bone matrices for slots [214, nslots) -> (nslots-214,12)"""
    K = info['nslots']; out = np.tile(np.array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], np.float32), (K - 214, 1))
    for d in info['dyn']:
        s = d['slot'] - 214
        if d['kind'] == 'spin':
            tx, tz = d['tilt']; R = rot_x(tx) @ rot_z(tz) @ rot_y(d['w'] * t)
            M = np.concatenate([R, np.array([d['c'][0], d['c'][1], -d['c'][2]])[:, None]], 1)
        elif d['kind'] == 'train':
            x = (d['z0'] + d['v'] * t) % d['wrap'] - 260; R = rot_y(np.pi / 2)
            M = np.concatenate([R, np.array([d['x'], d['y'], -x])[:, None]], 1)
        else:
            x = d['x0'] + d['v'] * t; R = rot_y(0.0 if d['v'] > 0 else np.pi) * 1.0
            M = np.concatenate([R * d['scale'], np.array([x, d['y'] + 3 * np.sin(t * 0.2 + d['slot']), -d['z0']])[:, None]], 1)
        out[s] = M.reshape(12)
    return out
