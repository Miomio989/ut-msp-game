"""Vibrant Mood - procedural dark-fantasy palace estate (static world). Y up, metres. Palace axis along +Z, river along X, sunset in the west (-X)."""
import numpy as np
from scipy.ndimage import map_coordinates
from core import *
import tex as T

Y0, Y1 = 7.0, 11.0            # courtyard level, palace terrace/floor level
WATER_Y = -0.5
# ---- layout constants shared with choreography ----
FOUNT = (0.0, 92.0)
BENCH = dict(pos=(-99.0, Y0, 112.0), yaw=np.pi / 2)      # seat faces +z (towards garden path), sitter looks north
ROSE_BUSH = (-89.0, Y0, 104.5)
GARDEN_GATE = (-65.0, Y0, 98.0)
PORTAL_Z = 144.0
HALL = dict(x0=-20.0, x1=20.0, z0=150.0, z1=196.0, y0=Y1, h=22.0)
DINING = dict(x0=-61.0, x1=-23.0, z0=150.0, z1=186.0, y0=Y1, h=13.0)
DINE_STAND = (-24.2, 164.2)
TABLE_Z = (160.0, 176.0); TABLE_X = (-57.0, -28.0)
BALCONY = dict(x0=-78.0, x1=-63.0, z0=158.0, z1=180.0, y=Y1)
ROOF = dict(x0=-61.0, x1=-23.0, z0=150.0, z1=186.0, y=26.0)
GAZEBO = (-42.0, 26.0, 168.0)
LIGHTS, FLAMES, LAMPS = [], [], []     # lights: x,y,z,r,g,b,radius,kind ; flames: candle positions ; lamps: glow sprite positions

def nzf():
    return {s: T.fnoise(256, 2.2, s) for s in (1, 2, 3)}
_NZ = nzf()
def nz(x, z, scale, seed=1):
    x = np.asarray(x, float); z = np.asarray(z, float); shp = np.broadcast(x, z).shape
    xx = np.broadcast_to(x, shp).reshape(-1); zz = np.broadcast_to(z, shp).reshape(-1)
    out = map_coordinates(_NZ[seed], [(zz / scale % 1.0) * 256, (xx / scale % 1.0) * 256], order=1, mode='grid-wrap')
    return out.reshape(shp)
def ss(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def river_c(x): return 14 * np.sin(np.asarray(x, float) / 110.0) * ss(40, 160, np.abs(x))
def terrain_h(x, z):
    x = np.asarray(x, float); z = np.asarray(z, float); zr = z - river_c(x); ax = np.abs(x)
    hills = (nz(x, z, 420, 1) - 0.5) * 16 + (nz(x, z, 90, 2) - 0.5) * 5
    pmn = 1 - ss(160, 240, ax); pms = 1 - ss(150, 330, ax)
    lvl_n = (1.5 + hills * 0.6) * (1 - pmn) + 7.0 * pmn
    lvl_s = (2.0 + hills * 0.6) * (1 - pms) + (7.0 - 0.010 * np.clip(-48 - zr, 0, None)) * pms
    yN = -3 + (lvl_n + 3) * ss(12, 48, zr); yS = -3 + (lvl_s + 3) * (1 - ss(-48, -12, zr))
    H = np.where(zr >= 0, yN, yS) - 0.6 * nz(x, z, 30, 2) * (np.abs(zr) < 16)
    r = np.hypot(x, z - 120); west = np.clip(-x / np.maximum(r, 1), 0, 1) ** 2
    M = 200 * ss(650, 1500, r) * (0.25 + 0.75 * nz(x, z, 1100, 3)) * (1 - 0.82 * west)
    return H + M

def make_mats(sc):
    M = {}
    def mk(name, gen=None, **kw):
        if gen is not None:
            d, n = gen; M[name] = sc.material(name, d, n, **kw)
        else: M[name] = sc.material(name, **kw)
    mk('stone', T.stone_blocks(1024, rows=10, seed=1, base=(0.33, 0.34, 0.41)), spec=0.15, gloss=16, nstr=1.0)
    mk('stone_d', T.stone_blocks(1024, rows=7, base=(0.27, 0.27, 0.32), seed=2), spec=0.12, gloss=14)
    mk('marble', T.marble(1024, seed=3, base=(0.62, 0.62, 0.67)), spec=0.9, gloss=140, refl=0.22, nstr=0.5, tint=(0.62, 0.58, 0.64))
    mk('check', T.marble(1024, seed=4, checker=4, base=(0.66, 0.66, 0.70)), spec=0.9, gloss=150, refl=0.32, nstr=0.4)
    mk('roof', T.slate_roof(1024), spec=0.4, gloss=45, nstr=1.0, rim=0.15)
    mk('gold', T.gold(256), spec=1.5, gloss=70, refl=0.85, tint=(1.0, 0.85, 0.5))
    mk('wood', T.wood(512), spec=0.35, gloss=40, nstr=0.8)
    mk('wood_l', None, diffuse='wood_d', normal='wood_n', tint=(1.7, 1.45, 1.2), spec=0.4, gloss=45, nstr=0.8)
    mk('plaster', T.plaster(512), spec=0.06, gloss=10, nstr=0.6)
    mk('cobble', T.cobble(1024), spec=0.08, gloss=12, nstr=1.0)
    mk('grass', T.grass(1024, a=(0.20, 0.30, 0.11), b=(0.33, 0.42, 0.15)), spec=0.03, gloss=8, nstr=0.6)
    mk('gravel', T.gravel(512), spec=0.05, gloss=8)
    mk('bark', T.bark(512), spec=0.04, gloss=8, nstr=1.0)
    mk('leaf', None, diffuse=T.leaf_sprite(256, 19), flags=F_ATEST | F_FOLIAGE, aref=0.45, trans=0.85, spec=0.06, gloss=14, tint=(1.15, 1.2, 1.0))
    mk('leaf2', None, diffuse=T.leaf_sprite(256, 29, hue=(0.30, 0.34, 0.08)), flags=F_ATEST | F_FOLIAGE, aref=0.45, trans=0.85, spec=0.06, gloss=14, tint=(1.2, 1.15, 0.9))
    mk('hedge', T.petals_hedge(512), spec=0.04, gloss=8, tint=(1.0, 1.1, 0.9), flags=F_FOLIAGE, trans=0.4)
    mk('rosebush', None, diffuse=T.rosebush(256), flags=F_ATEST | F_FOLIAGE, aref=0.45, trans=0.6, spec=0.1, gloss=20, tint=(1.2, 1.2, 1.2))
    mk('water', None, tint=(0.05, 0.10, 0.12), spec=3.0, gloss=380, refl=1.0, flags=F_WATER | F_NOSHADOW)
    mk('glass', None, diffuse=T.stained_glass(512, 1024), emis=(1.5, 1.5, 1.5), flags=F_EMISDIF, spec=0.9, gloss=90, refl=0.1)
    mk('carpet', T.carpet(512, 1024), spec=0.12, gloss=10, nstr=0.6, rim=0.1)
    mk('tapestry', None, diffuse=T.tapestry(256, 512), spec=0.1, gloss=10)
    mk('banner', None, diffuse=T.banner_art(256, 512), spec=0.1, gloss=10, emis=(0.04, 0.03, 0.02), flags=F_EMISDIF)
    mk('velvet', T.velvet(512), spec=0.35, gloss=18, rim=0.25, nstr=1.0, sss=0)
    mk('cloth', T.cloth_white(512), spec=0.08, gloss=10, nstr=0.5)
    mk('iron', T.iron(256), spec=0.8, gloss=50, refl=0.4)
    mk('ceramic', None, tint=(0.9, 0.9, 0.86), spec=1.0, gloss=120, refl=0.15)
    mk('candle', None, tint=(0.9, 0.85, 0.7), emis=(0.35, 0.22, 0.08), spec=0.2, gloss=20)
    mk('lamp', None, tint=(1.0, 0.7, 0.35), emis=(5.0, 2.7, 1.0), flags=F_UNLIT)
    mk('wine', None, tint=(0.25, 0.01, 0.04), spec=1.5, gloss=200, refl=0.45)
    mk('glasscl', None, tint=(0.55, 0.62, 0.65), spec=2.0, gloss=240, refl=0.55)
    mk('petal', None, tint=(0.62, 0.03, 0.08), spec=0.3, gloss=30, sss=0.8, flags=F_SKIN, rim=0.2)
    mk('stem', None, tint=(0.08, 0.2, 0.05), spec=0.1)
    mk('wand', None, tint=(0.07, 0.04, 0.05), spec=1.0, gloss=80, refl=0.3, rim=0.2)
    mk('crystal', None, tint=(0.4, 0.8, 1.0), emis=(1.2, 3.0, 5.0), flags=F_UNLIT)
    mk('fan', None, diffuse=T.tapestry(256, 256, 31, (0.62, 0.05, 0.09)), spec=0.2, gloss=20, trans=0.0)
    mk('rock', None, tint=(0.20, 0.19, 0.22), spec=0.05, gloss=8)
    mk('beam', None, tint=(1.0, 0.62, 0.30), flags=F_ADD, alpha=0.5)
    mk('beam2', None, tint=(1.0, 0.8, 0.5), flags=F_ADD, alpha=0.35)
    return M

# ------------------------------------------------------------------ helpers
class Loc:
    def __init__(s, m, p, yaw=0.0): s.m, s.p, s.yaw = m, p, yaw
    def __enter__(s): s.m.push(trans(*s.p) @ roty(s.yaw)); return s.m
    def __exit__(s, *a): s.m.pop()

def arch_y(dx, w, h):
    rise = w * 0.9; hw = w / 2; r = (hw * hw + rise * rise) / (2 * hw); cy = h - rise
    return cy + np.sqrt(np.maximum(r * r - (np.abs(dx) - (hw - r)) ** 2, 0))

def wall_arches(m, x0, x1, y0, y1, thick, arches, mat, tile=3.0, ao_in=1.0, ao_out=1.0):
    """wall along X at z=0 (local), with pointed-arch openings (xc, w, h)."""
    cur = x0; tz = thick / 2
    for (xc, w, h) in sorted(arches):
        a, b = xc - w / 2, xc + w / 2
        if a > cur: box(m, ((cur + a) / 2, (y0 + y1) / 2, 0), (a - cur, y1 - y0, thick), mat, tile, ao=(ao_out, ao_in, 1, 1, 1, 1))
        xs = np.linspace(a, b, 21); ys = y0 + arch_y(xs - xc, w, h)
        for i in range(20):
            quad(m, (xs[i], ys[i], tz), (xs[i + 1], ys[i + 1], tz), (xs[i + 1], y1, tz), (xs[i], y1, tz), mat, tile, ao=ao_out)
            quad(m, (xs[i + 1], ys[i + 1], -tz), (xs[i], ys[i], -tz), (xs[i], y1, -tz), (xs[i + 1], y1, -tz), mat, tile, ao=ao_in)
            quad(m, (xs[i], ys[i], tz), (xs[i], ys[i], -tz), (xs[i + 1], ys[i + 1], -tz), (xs[i + 1], ys[i + 1], tz), mat, tile, ao=ao_in)
        cyb = ys[0]
        quad(m, (a, y0, tz), (a, y0, -tz), (a, cyb, -tz), (a, cyb, tz), mat, tile, ao=ao_in); quad(m, (b, y0, -tz), (b, y0, tz), (b, cyb, tz), (b, cyb, -tz), mat, tile, ao=ao_in)
        cur = b
    if x1 > cur: box(m, ((cur + x1) / 2, (y0 + y1) / 2, 0), (x1 - cur, y1 - y0, thick), mat, tile, ao=(ao_out, ao_in, 1, 1, 1, 1))

def gothic_window(m, M, w, h, glass=True, frame_mat='stone', depth=0.5):
    """decorative lancet window on a wall face (local +z outward, base at origin)."""
    extrude_convex(m, arch_poly(w + 1.3, h + 1.0) + [0, -0.5], 0, depth * 0.7, M[frame_mat], 3.0, caps=True)
    if glass:
        extrude_convex(m, arch_poly(w, h), depth * 0.69, depth * 0.72, M['glass'], w * 0.8, caps=True)
        box(m, (0, h * 0.42, depth * 0.75), (0.12, h * 0.8, 0.12), M['gold'], 1.0); box(m, (0, h * 0.6, depth * 0.75), (w, 0.1, 0.12), M['gold'], 1.0)
    box(m, (0, -0.5, depth * 0.45), (w + 1.8, 0.45, depth * 1.1), M[frame_mat], 3.0)

def facade_windows(m, M, p0, p1, normal, rows, spacing, w, h, glass=True, offset=0.0):
    """windows along segment p0->p1 (xz), facing `normal` (xz unit)."""
    p0, p1 = np.array(p0, float), np.array(p1, float); L = np.linalg.norm(p1 - p0); n = max(int(L // spacing), 1); yaw = np.arctan2(normal[0], normal[1])
    for i in range(n):
        c = p0 + (p1 - p0) * (i + 0.5) / n
        for y in rows:
            with Loc(m, (c[0] + normal[0] * offset, y, c[1] + normal[1] * offset), yaw): gothic_window(m, M, w, h, glass)

def hip_roof(m, M, x0, x1, z0, z1, y, h, over=1.5, mat='roof'):
    x0 -= over; x1 += over; z0 -= over; z1 += over; a, b = x1 - x0, z1 - z0; inx = min(a, b) / 2 * 0.985 if a >= b else a / 2 * 0.985
    inz = inx if b >= a else min(a, b) / 2 * 0.985; inx = inz = min(a, b) / 2 * 0.985
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    t = [(x0 + inx, y + h, z0 + inz), (x1 - inx, y + h, z0 + inz), (x1 - inx, y + h, z1 - inz), (x0 + inx, y + h, z1 - inz)]
    quad(m, (x0, y, z1), (x1, y, z1), t[2], t[3], M[mat], 3.0); quad(m, (x1, y, z0), (x0, y, z0), t[0], t[1], M[mat], 3.0)
    quad(m, (x1, y, z1), (x1, y, z0), t[1], t[2], M[mat], 3.0); quad(m, (x0, y, z0), (x0, y, z1), t[3], t[0], M[mat], 3.0)

def gable_roof(m, M, x0, x1, z0, z1, y, h, over=1.2, mat='roof'):
    """ridge along Z."""
    x0 -= over; x1 += over; xm = (x0 + x1) / 2
    quad(m, (x0, y, z0), (x0, y, z1), (xm, y + h, z1), (xm, y + h, z0), M[mat], 3.0); quad(m, (x1, y, z1), (x1, y, z0), (xm, y + h, z0), (xm, y + h, z1), M[mat], 3.0)
    for z, sgn in ((z0, -1), (z1, 1)):
        P = np.array([(x0 + over, y - 0.01, z), (x1 - over, y - 0.01, z), (xm, y + h - 0.3, z)]); m.add(P, P[:, [0, 1]] / 3.0, [[0, 1, 2]], M['stone'], N=np.tile([0, 0, sgn], (3, 1)))

def spire(m, M, c, r, y0, h, seg=16, mat='roof', bulge=0.0, finial=True):
    t = np.linspace(0, 1, 14); rad = r * (1 - t) ** 1.7 * (1 + bulge * np.sin(t * np.pi)); rad[-1] = 0.02
    lathe(m, np.stack([rad, y0 + t * h], 1), M[mat], c, seg, 3.0)
    if finial:
        lathe(m, [(0.0, y0 + h - 0.2), (0.28, y0 + h + 0.1), (0.2, y0 + h + 0.6), (0.34, y0 + h + 1.0), (0.0, y0 + h + 1.5)], M['gold'], c, 10, 1.0)
        lathe(m, [(0.05, y0 + h + 1.4), (0.03, y0 + h + 4.0), (0.0, y0 + h + 4.2)], M['gold'], c, 6, 1.0)

def tower(m, M, cx, cz, r, y0, y1, spire_h, win_rows=3, seg=24, lights=False):
    prof = [(r * 1.25, y0 - 2.0), (r * 1.25, y0 + 2.2), (r * 1.06, y0 + 3.4), (r, y0 + 4.0), (r, y1 - 2.4), (r * 1.08, y1 - 1.8), (r * 1.08, y1 - 0.8), (r * 1.22, y1 - 0.5), (r * 1.22, y1 + 0.5), (r * 1.0, y1 + 0.9)]
    lathe(m, prof, M['stone'], (cx, 0, cz), seg, 3.0)
    lathe(m, [(r * 1.23, y1 - 0.25), (r * 1.23, y1 + 0.2)], M['gold'], (cx, 0, cz), seg, 1.0)
    for ry in np.linspace(y0 + 9, y1 - 7, win_rows):
        for k in range(5):
            a = k * 2 * np.pi / 5 + ry * 0.37
            with Loc(m, (cx + np.cos(a) * r * 0.99, ry, cz - np.sin(a) * r * 0.99), np.pi / 2 + a): gothic_window(m, M, 1.3, 4.0, True, depth=0.3)
    spire(m, M, (cx, 0, cz), r * 1.12, y1 + 0.5, spire_h, seg, bulge=0.1)

def tube_arc(m, M, p0, p1, rise, r0, r1, mat='stone', n=12):
    t = np.linspace(0, 1, n)[:, None]; p0, p1 = np.array(p0, float), np.array(p1, float); path = p0 + (p1 - p0) * t + np.array([0, 1.0, 0]) * rise * np.sin(t * np.pi / 2)
    tube(m, path, np.linspace(r0, r1, n), M[mat], 8, 3.0)

def cards(m, centers, size, mat, crown_c, crown_r, rng, bend=0.25, hue=(1, 1, 1), aomin=0.35, up_bias=0.0):
    K = len(centers); ax = rng.normal(size=(K, 3)); ax[:, 1] += up_bias; ax = nrm(ax); h = rng.normal(size=(K, 3)); e1 = nrm(np.cross(ax, h)); e2 = np.cross(ax, e1)
    sz = rng.uniform(0.8, 1.25, K)[:, None] * size; uu, vv = np.meshgrid([0, 0.5, 1], [0, 0.5, 1], indexing='ij'); uu = uu.ravel(); vv = vv.ravel()
    P = (centers[:, None, :] + e1[:, None, :] * ((uu - 0.5)[None, :, None] * sz[:, None, :]) + e2[:, None, :] * ((vv - 0.5)[None, :, None] * sz[:, None, :]) + ax[:, None, :] * (bend * sz[:, None, :] * (1 - (2 * uu - 1) ** 2)[None, :, None]))
    UV = np.tile(np.stack([uu, vv], 1), (K, 1)); base = np.array([[0, 3, 4], [0, 4, 1], [1, 4, 5], [1, 5, 2], [3, 6, 7], [3, 7, 4], [4, 7, 8], [4, 8, 5]])
    # note grid index = ui*3+vi -> (0,3,4) etc already consistent with (ui,vi) layout
    F = (base[None] + 9 * np.arange(K)[:, None, None]).reshape(-1, 3)
    out = nrm(centers - crown_c); Nn = nrm(out * 0.75 + ax * 0.25)[:, None, :].repeat(9, 1).reshape(-1, 3)
    d = np.linalg.norm(centers - crown_c, axis=1) / crown_r; f = np.clip(0.45 + 0.65 * d, 0.45, 1.15); b = rng.uniform(0.75, 1.15, K) * f
    col = np.stack([b * hue[0] * rng.uniform(0.9, 1.1, K), b * hue[1], b * hue[2] * rng.uniform(0.8, 1.0, K)], 1); col = np.clip(col, 0, 1)
    ao = np.clip(aomin + (1 - aomin) * np.clip(d, 0, 1), 0, 1)
    m.add(P.reshape(-1, 3), UV, F, mat, N=Nn, col=np.repeat(col, 9, 0), ao=np.repeat(ao, 9))

def oak(m, M, base, H, seed, detail=1.0):
    r = np.random.default_rng(seed); x, y, z = base; th = H * 0.42; n = 10; t = np.linspace(0, 1, n); lean = r.normal(0, 1.0, 2)
    path = np.stack([x + lean[0] * t ** 2 * 2.5, y + th * t - 0.8, z + lean[1] * t ** 2 * 2.5], 1); R0 = H * 0.072
    tube(m, path, R0 * (1 - 0.5 * t) * (1 + 1.3 * np.exp(-t * th / 1.8)), M['bark'], 10, 3.0)
    tips = []; nb = int(r.integers(5, 8) * (0.7 + 0.3 * detail))
    for i in range(nb):
        tt = r.uniform(0.5, 1.0); a = i / nb * 2 * np.pi + r.uniform(-0.4, 0.4); up = r.uniform(0.45, 1.0); st = path[min(int(tt * (n - 1)), n - 1)]; L = H * r.uniform(0.30, 0.46)
        s = np.linspace(0, 1, 7); dh = np.array([np.cos(a), 0, np.sin(a)])
        pts = st + np.outer(s * L, dh) + np.outer(L * (up * s - 0.32 * s ** 2), [0, 1, 0]); rr = R0 * (1 - 0.5 * tt) * 0.5
        tube(m, pts, np.linspace(rr, rr * 0.2, 7), M['bark'], 6, 3.0); tips.append(pts[-1]); tips.append(pts[4])
        for sgn in (-1, 1):
            a2 = a + sgn * r.uniform(0.5, 0.9); dh2 = np.array([np.cos(a2), 0, np.sin(a2)]); s0 = pts[3]; L2 = L * 0.5; s2 = np.linspace(0, 1, 5)
            p2 = s0 + np.outer(s2 * L2, dh2) + np.outer(L2 * (0.6 * s2 - 0.25 * s2 ** 2), [0, 1, 0]); tube(m, p2, np.linspace(rr * 0.4, 0.05, 5), M['bark'], 5, 3.0); tips.append(p2[-1])
    crown = path[-1] + np.array([0, H * 0.2, 0]); cr_ = H * 0.5; tips.append(crown); tips.append(crown + [0, H * 0.12, 0])
    for k, tp in enumerate(tips):
        K = int(34 * detail) + 6; Rc = H * (0.13 if k < len(tips) - 2 else 0.2); c = np.array(tp) + r.normal(size=(K, 3)) * np.array([Rc * 0.5, Rc * 0.38, Rc * 0.5])
        cards(m, c, H * 0.075, M['leaf'] if k % 3 else M['leaf2'], crown, cr_, r, bend=0.3, hue=(1.0, 1.0, 0.95), up_bias=0.5)

def shrub(m, M, c, rad, mat, seed, n=60, size=0.5):
    r = np.random.default_rng(abs(int(seed))); c = np.array(c, float); pts = c + r.normal(size=(n, 3)) * np.array([rad * 0.45, rad * 0.3, rad * 0.45]) + [0, rad * 0.45, 0]
    cards(m, pts, size, M[mat], c + [0, rad * 0.3, 0], rad, r, bend=0.2, up_bias=0.6, aomin=0.5)

def lamp_post(m, M, x, y, z, h=4.6, light=True):
    lathe(m, [(0.35, y), (0.35, y + 0.5), (0.16, y + 0.9), (0.09, y + 1.4), (0.09, y + h - 0.7), (0.15, y + h - 0.5), (0.1, y + h - 0.3)], M['iron'], (x, 0, z), 10, 1.0)
    lathe(m, [(0.0, y + h - 0.3), (0.34, y + h - 0.3), (0.34, y + h + 0.6), (0.0, y + h + 0.6)], M['lamp'], (x, 0, z), 8, 1.0)
    lathe(m, [(0.42, y + h + 0.55), (0.42, y + h + 0.7), (0.12, y + h + 1.0), (0.0, y + h + 1.2)], M['iron'], (x, 0, z), 8, 1.0)
    LIGHTS.append((x, y + h + 0.15, z, 3.4, 1.9, 0.8, 15.0, 0)); LAMPS.append((x, y + h + 0.15, z))

def candelabra(m, M, x, y, z, arms=3, h=0.55, lit=True):
    lathe(m, [(0.1, y), (0.1, y + 0.03), (0.03, y + 0.1), (0.025, y + h * 0.75), (0.05, y + h * 0.8)], M['gold'], (x, 0, z), 10, 1.0)
    for k in range(arms):
        off = (k - (arms - 1) / 2) * 0.12; ay = y + h * 0.7 + abs(off) * 0.4
        box(m, (x + off * 0.5, y + h * 0.78, z), (abs(off) + 0.02, 0.015, 0.015), M['gold'], 1.0) if off else None
        lathe(m, [(0.012, ay), (0.012, ay + 0.2)], M['candle'], (x + off, 0, z), 6, 1.0); FLAMES.append((x + off, ay + 0.22, z))
    LIGHTS.append((x, y + h + 0.3, z, 3.0, 1.6, 0.6, 8.0, 1))

def chair(m, M, x, y, z, yaw):
    with Loc(m, (x, y, z), yaw):
        box(m, (0, 0.46, 0), (0.5, 0.06, 0.5), M['velvet'], 0.5, ao=0.2); box(m, (0, 0.85, -0.23), (0.5, 0.74, 0.05), M['wood'], 1.0, ao=0.2); box(m, (0, 0.55, -0.23), (0.4, 0.4, 0.03), M['velvet'], 0.5, ao=0.2)
        for sx in (-1, 1):
            for sz in (-1, 1): box(m, (sx * 0.22, 0.22, sz * 0.22), (0.05, 0.44, 0.05), M['wood'], 1.0, ao=0.2)

# ------------------------------------------------------------------ build
def build(sc):
    M = make_mats(sc); m = sc.static; r = np.random.default_rng(5)
    # ---------- terrain + river
    xs = np.unique(np.concatenate([np.linspace(-2200, -330, 36), np.arange(-330, 330, 6.0), np.linspace(330, 2200, 36)])); zs = np.unique(np.concatenate([np.linspace(-1500, -330, 26), np.arange(-330, 360, 6.0), np.linspace(360, 2200, 30)]))
    X, Z = np.meshgrid(xs, zs, indexing='ij'); Hh = terrain_h(X, Z); G = np.stack([X, Hh, Z], -1)
    tint = np.clip(0.72 + 0.5 * nz(X, Z, 60, 1) - 0.25 * ss(-6, 3, -Hh) + 0.2 * ss(30, 160, Hh), 0.3, 1.0)[..., None] * np.array([1.0, 1.0, 0.95]) * (1 - 0.55 * ss(300, 1100, Hh + 100 * ss(500, 1500, np.hypot(X, Z)))[..., None])
    rockm = ss(40, 120, Hh)[..., None]; col = tint * (1 - rockm) + np.array([0.42, 0.40, 0.44]) * rockm * tint
    grid(m, G, M['grass'], tile=7.0, col=col, smooth=True)
    # river water
    wx = np.linspace(-2200, 2200, 90); wz = np.array([-50.0, 0, 50.0]) + 0; GW = np.stack(np.meshgrid(wx, wz, indexing='ij'), -1); GW = np.stack([GW[..., 0], np.full(GW.shape[:2], WATER_Y), GW[..., 1] + river_c(GW[..., 0])], -1)
    grid(m, GW, M['water'], tile=20.0, ao=1.0)
    # ---------- bridge (x in [-8,8], z -62..52)
    zz = np.arange(-62, 52.01, 0.5); R, spring = 6.3, -0.45; centers = [-32, -16, 0, 16, 32]; b = np.full(len(zz), 5.0)
    for c in centers:
        dz = zz - c; inside = np.abs(dz) < 6.9; b = np.where(inside, spring + np.sqrt(np.maximum(R * R - np.minimum(dz * dz, R * R), 0)) * 0.92 + 0.0, b)
    b = np.where(np.abs(zz) > 42, 4.0, b); b = np.minimum(b, 5.9); deck = Y0
    for sx in (-1, 1):
        for i in range(len(zz) - 1):
            quad(m, (sx * 8, b[i], zz[i]), (sx * 8, b[i], zz[i + 1]), (sx * 8, deck, zz[i + 1]), (sx * 8, deck, zz[i]), M['stone_d'], 3.0)
    for i in range(len(zz) - 1): quad(m, (-8, b[i], zz[i]), (8, b[i], zz[i]), (8, b[i + 1], zz[i + 1]), (8, b[i + 1], zz[i + 1] + 0.0), M['stone_d'], 3.0, ao=0.5) if False else quad(m, (-8, b[i], zz[i + 1]), (8, b[i], zz[i + 1]), (8, b[i], zz[i]), (-8, b[i], zz[i]), M['stone_d'], 3.0, ao=0.5)
    quad(m, (-8, deck, 52), (8, deck, 52), (8, deck, -62), (-8, deck, -62), M['cobble'], 4.0)
    for sx in (-1, 1):
        box(m, (sx * 7.6, deck + 0.8, -5), (0.9, 1.6, 114), M['stone'], 2.5); box(m, (sx * 7.6, deck + 1.7, -5), (1.3, 0.25, 114), M['stone'], 2.0)
    for c in [-40, -24, -8, 8, 24, 40]:
        for sx in (-1, 1):
            box(m, (sx * 9.0, 3.0, c), (3.2, 11.0, 3.2), M['stone_d'], 3.0); tube_arc(m, M, (sx * 10.6, 4.0, c), (sx * 15.0, 1.0, c), 0.0, 0.2, 0.2) if False else None
            box(m, (sx * 7.6, deck + 2.6, c), (1.8, 2.0, 1.8), M['stone'], 2.0); spire(m, M, (sx * 7.6, 0, c), 1.1, deck + 3.6, 2.8, 8, 'roof', finial=True)
            lamp_post(m, M, sx * 7.6, deck + 1.7, c + 4.0, 3.6) if c in (-40, -8, 24) else None
            prof = [(0.0, -3), (1.5, -1.4), (1.6, 6)]; wedge = np.array([[sx * 10.6, -3, c - 1.6], [sx * 10.6, 6.4, c - 1.6], [sx * 10.6, 6.4, c + 1.6], [sx * 10.6, -3, c + 1.6], [sx * 14.5, -3, c]])
            m.add(wedge, wedge[:, [2, 1]] / 3, [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], M['stone_d'])
    for (c, off) in ((-48, 0), (-20, 0), (12, 0), (44, 0)): lamp_post(m, M, 7.4, deck + 1.7, c, 3.4) if c in (-48, 12) else None
    # gatehouse at north end of the bridge
    for sx in (-1, 1): tower(m, M, sx * 13, 56, 5.2, Y0, 30, 14, 2)
    with Loc(m, (0, Y0, 56)):
        wall_arches(m, -9, 9, 0, 26, 7.0, [(0, 11, 12.5)], M['stone'], 3.0)
        for sx in (-1, 1): box(m, (sx * 5.6, 11, 3.9), (0.8, 3.0, 0.8), M['stone'], 1)
    for k in range(3):
        for sx in (-1, 1): LIGHTS.append((sx * 4.5, Y0 + 8.5 - k, 54.0, 2.4, 1.3, 0.55, 10.0, 0))
    # ---------- courtyard paving + fountain
    quad(m, (-60, Y0 + 0.04, 126), (60, Y0 + 0.04, 126), (60, Y0 + 0.04, 53), (-60, Y0 + 0.04, 53), M['cobble'], 4.0)
    for rr, mat, tl in ((17, 'check', 3.0), (12.5, 'marble', 3.0)): disc(m, (FOUNT[0], Y0 + 0.06 + (rr < 15) * 0.01, FOUNT[1]), rr, M[mat], 48, tl, True)
    quad(m, (-3.5, Y0 + 0.07, 126), (3.5, Y0 + 0.07, 126), (3.5, Y0 + 0.07, 53), (-3.5, Y0 + 0.07, 53), M['carpet'], 8.0, uv=[(0, 0), (1, 0), (1, 1.6), (0, 1.6)] if False else None)
    fx, fz = FOUNT; c3 = (fx, 0, fz)
    lathe(m, [(7.6, Y0), (7.6, Y0 + 0.2), (7.3, Y0 + 1.1), (7.0, Y0 + 1.25), (6.6, Y0 + 1.1)], M['marble'], c3, 40, 3.0); disc(m, (fx, Y0 + 0.95, fz), 6.7, M['water'], 40, 10.0)
    lathe(m, [(1.2, Y0 + 0.9), (0.9, Y0 + 2.0), (0.7, Y0 + 3.4), (1.0, Y0 + 3.6), (3.6, Y0 + 3.9), (3.9, Y0 + 4.3), (3.5, Y0 + 4.5)], M['marble'], c3, 32, 3.0)
    disc(m, (fx, Y0 + 4.2, fz), 3.45, M['water'], 32, 10.0)
    lathe(m, [(0.5, Y0 + 4.2), (0.4, Y0 + 5.6), (0.6, Y0 + 5.9), (2.0, Y0 + 6.1), (2.2, Y0 + 6.4), (1.9, Y0 + 6.5)], M['marble'], c3, 28, 3.0); disc(m, (fx, Y0 + 6.3, fz), 1.85, M['water'], 28, 10.0)
    lathe(m, [(0.2, Y0 + 6.3), (0.25, Y0 + 7.4), (0.5, Y0 + 7.6), (0.28, Y0 + 8.2), (0.0, Y0 + 8.8)], M['gold'], c3, 12, 1.0)
    for k in range(4):
        a = k * np.pi / 2 + np.pi / 4; lathe(m, [(0.0, Y0 + 1.2), (0.5, Y0 + 1.4), (0.3, Y0 + 2.4), (0.0, Y0 + 2.8)], M['marble'], (fx + np.cos(a) * 7.0, 0, fz + np.sin(a) * 7.0), 10, 2.0)
    for k in range(8): a = k * np.pi / 4; lamp_post(m, M, fx + np.cos(a) * 21, Y0, fz + np.sin(a) * 21, 4.4) if k % 2 == 1 else None
    for sx in (-1, 1):
        for zl in (60, 76, 112): lamp_post(m, M, sx * 28, Y0, zl, 4.2)
    # benches (courtyard)
    for sx in (-1, 1):
        with Loc(m, (sx * 24, Y0, 108), -sx * np.pi / 2): box(m, (0, 0.5, 0), (2.2, 0.12, 0.7), M['marble'], 1.0); box(m, (-0.9, 0.25, 0), (0.25, 0.5, 0.6), M['marble'], 1.0); box(m, (0.9, 0.25, 0), (0.25, 0.5, 0.6), M['marble'], 1.0)
    # courtyard flanking arcade buildings + hedges
    for sx in (-1, 1):
        x0, x1 = (sx * 58, sx * 76) if sx > 0 else (sx * 76, sx * 58)
        if sx > 0: box(m, ((x0 + x1) / 2, Y0 + 9, 91), (18, 18, 76), M['stone'], 3.0)
        else:
            with Loc(m, ((x0 + x1) / 2, Y0, 91), np.pi / 2): wall_arches(m, -38, 38, 0, 18, 18, [(-7.0, 5.4, 7.6)], M['stone'], 3.0, ao_in=0.55)
        hip_roof(m, M, x0, x1, 53, 129, Y0 + 18, 9, 1.5)
        face = -sx; facade_windows(m, M, (sx * 58, 56), (sx * 58, 126), (face, 0), [Y0 + 4, Y0 + 11.5], 8.0, 2.6, 5.6, True, 0.0)
        for zc in np.arange(58, 128, 8.0):
            box(m, (sx * 57.6, Y0 + 7.5, zc), (1.4, 15, 1.6), M['stone'], 2.0); spire(m, M, (sx * 57.4, 0, zc), 0.7, Y0 + 15, 2.4, 8, 'roof', finial=False)
        box(m, (sx * 40, Y0 + 0.6, 128), (36, 1.2, 1.2), M['hedge'], 1.5) if False else None
        for zc in (62, 80, 100, 118):
            for dx in (-1, 1): box(m, (sx * 44 + dx * 5, Y0 + 0.6, zc), (6, 1.2, 1.4), M['hedge'], 1.2, ao=0.7)
    # ---------- palace podium + stairs
    box(m, (0, (Y0 + Y1) / 2 - 0.03, 219), (252, Y1 - Y0 - 0.06, 162), M['stone_d'], 4.0)
    box(m, (0, (Y0 + Y1) / 2 - 0.5, 131), (252, Y1 - Y0, 12), M['stone'], 3.0, top=False)
    for k in range(16): box(m, (0, Y0 + 0.25 * (k + 0.5), 129.5 + k * 0.5 * 1.0), (30, 0.25 * (k + 1), 1.0), M['marble'], 2.0) if False else None
    for k in range(16): box(m, (0, Y0 + 0.25 * k + 0.125, 122 + 0.9 * k + 0.45), (30, 0.25, 0.9), M['marble'], 2.0, bottom=False)
    for sx in (-1, 1):
        box(m, (sx * 15.8, Y0 + 2.2, 130), (1.4, 4.4, 17), M['stone'], 2.5)
    # terrace balustrade (z=138) with gap for stairs
    for (a, b_) in ((-125, -16), (16, 125)):
        box(m, ((a + b_) / 2, Y1 + 0.5, 137.4), (b_ - a, 1.0, 0.7), M['marble'], 2.0); box(m, ((a + b_) / 2, Y1 + 1.1, 137.4), (b_ - a, 0.2, 1.0), M['marble'], 2.0)
        for xb in np.arange(a + 1, b_, 1.6): lathe(m, [(0.12, Y1), (0.22, Y1 + 0.3), (0.12, Y1 + 0.7), (0.2, Y1 + 1.0)], M['marble'], (xb, 0, 137.4), 6, 1.0)
        for xp in np.arange(a + 4, b_, 16): lamp_post(m, M, xp, Y1, 137.4, 3.2) if abs(xp) < 100 else None
    # ---------- palace masses
    P = dict(x0=-125, x1=125)
    # front hall block (hollow, built below)
    # wings: west = dining room (hollow), east = library mass
    box(m, (43, (Y1 + 24) / 2, 168), (40, 13 + 0.0, 40), M['stone'], 3.0)       # east wing mass
    box(m, (43, 24.8, 168), (42, 1.6, 42), M['stone'], 3.0); box(m, (43, 26.0, 148.3), (42, 1.6, 0.8), M['stone'], 2.0)
    for (xa, xb, d0) in ((63, 100, 1), (-100, -63, -1)):
        if d0 == -1: continue
        box(m, ((xa + xb) / 2, (Y1 + 22) / 2, 162), (xb - xa, 11, 28), M['stone'], 3.0); hip_roof(m, M, xa, xb, 148, 176, 22, 10, 1.5)
    for sx in (-1, 1):
        facade_windows(m, M, (sx * 25, 147.8), (sx * 61, 147.8), (0, -1), [Y1 + 3.5, Y1 + 10.5], 6.5, 2.2, 5.0, True, 0.0)
        facade_windows(m, M, (sx * 64, 147.8), (sx * 99, 147.8), (0, -1), [Y1 + 3.0], 6.5, 2.0, 4.6, True, 0.0)
    for sx in (-1, 1):
        for xp in np.arange(26, 100, 6.5): box(m, (sx * xp, Y1 + 8.5, 147.5), (1.2, 17, 1.4), M['stone'], 2.0)
    # hall exterior shell: front block with deep portal, gable roof, flanking towers, buttresses
    with Loc(m, (0, Y1, 147)):
        wall_arches(m, -24, 24, 0, 40, 6.0, [(0, 10.0, 16.0)], M['stone'], 3.0, ao_in=0.1)
        extrude_convex(m, arch_poly(12.4, 18.5), 3.01, 3.2, M['gold'], 3.0, caps=False)
    for sx in (-1, 1):
        box(m, (sx * 22, Y1 + 20, 173), (4, 40, 52), M['stone'], 3.0, ao=(1, 1, 1, 1, 1, 1)); 
        tower(m, M, sx * 28, 142.0, 6.0, Y1, 58, 30, 4); tower(m, M, sx * 25, 198, 5.0, Y1, 50, 24, 3)
        for zb in (193.0,): box(m, (sx * 30.5, Y1 + 12, zb), (3.6, 24, 3.0), M['stone'], 2.0); tube_arc(m, M, (sx * 29.5, Y1 + 24.5, zb), (sx * 21.6, Y1 + 29.5, zb), 3.0, 0.6, 0.5); spire(m, M, (sx * 31.2, 0, zb), 1.7, Y1 + 24, 7, 8, 'roof')
    gable_roof(m, M, -24, 24, 144, 200, Y1 + 40, 20, 1.5); box(m, (0, Y1 + 40.4, 172), (49.5, 0.8, 58), M['stone_d'], 3.0, top=False)
    with Loc(m, (0, Y1 + 41, 143.9)): extrude_convex(m, arch_poly(8, 17), 0, 0.2, M['glass'], 6.0) if False else None
    with Loc(m, (0, Y1 + 24, 143.8), 0): gothic_window(m, M, 6, 13, True, depth=0.6)
    for zc in (None,):
        disc(m, (0, 0, 0), 0.001, M['gold'], 3) if False else None
    # banners on the front
    for sx in (-1, 1):
        with Loc(m, (sx * 17.5, Y1 + 5, 143.8)): quad(m, (-1.3, 0, 0), (1.3, 0, 0), (1.3, 11, 0), (-1.3, 11, 0), M['banner'], 11.0, uv=[(0, 1), (1, 1), (1, 0), (0, 0)])
    # keep (impossibly enormous central spire complex)
    kx, kz = 0.0, 250.0; ys = Y1
    for (rr, hh, sp) in ((34, 62, 0), (27, 46, 0), (20, 40, 0), (14, 34, 0)):
        lathe(m, [(rr * 1.1, ys - 1), (rr * 1.1, ys + 3), (rr, ys + 4), (rr, ys + hh - 2), (rr * 1.12, ys + hh - 1.4), (rr * 1.12, ys + hh)], M['stone'], (kx, 0, kz), 40, 4.0)
        for yy in np.arange(ys + 10, ys + hh - 8, 13):
            for k in range(14):
                a = k * 2 * np.pi / 14 + yy * 0.2
                with Loc(m, (kx + np.cos(a) * rr * 0.995, yy, kz - np.sin(a) * rr * 0.995), np.pi / 2 + a): gothic_window(m, M, 1.8, 6.5, True, depth=0.3)
        ys += hh
    spire(m, M, (kx, 0, kz), 15.5, ys, 62, 20, bulge=0.12)
    for k in range(6):
        a = k * np.pi / 3 + 0.2; tx, tz = kx + np.cos(a) * 38, kz + np.sin(a) * 38; tower(m, M, tx, tz, 7.0, Y1, 78 + 14 * (k % 3), 36, 6)
        tube_arc(m, M, (tx - np.cos(a) * 6, Y1 + 62, tz - np.sin(a) * 6), (kx + np.cos(a) * 33, Y1 + 40, kz + np.sin(a) * 33), -6.0, 1.0, 0.8)
    # wings' secondary towers + turrets to enlarge the skyline
    for (tx, tz, rr, hh, sh) in ((-98, 150, 6, 36, 20), (98, 150, 6, 36, 20), (-120, 182, 8, 50, 28), (120, 182, 8, 50, 28), (-70, 230, 9, 66, 30), (70, 230, 9, 66, 30), (-100, 270, 10, 90, 40), (100, 270, 10, 90, 40), (0, 330, 14, 110, 50)):
        tower(m, M, tx, tz, rr, Y1, Y1 + hh, sh, 4)
    box(m, (-83, Y1 + 13, 230), (20, 26, 40), M['stone'], 3.0); gable_roof(m, M, -93, -73, 210, 250, Y1 + 26, 10, 1.0); box(m, (83, Y1 + 13, 230), (20, 26, 40), M['stone'], 3.0); gable_roof(m, M, 73, 93, 210, 250, Y1 + 26, 10, 1.0)
    # ---------- GREAT HALL interior
    h = HALL; hx0, hx1, hz0, hz1, hy0, hh = h['x0'], h['x1'], h['z0'], h['z1'], h['y0'], h['h']
    box(m, (0, hy0 - 0.5, (hz0 + hz1) / 2), (40, 1, hz1 - hz0), M['check'], 4.0, ao=0.1, bottom=False)
    quad(m, (-3, hy0 + 0.03, hz1), (3, hy0 + 0.03, hz1), (3, hy0 + 0.03, hz0), (-3, hy0 + 0.03, hz0), M['carpet'], 6.0, ao=0.1, uv=[(0, 0), (1, 0), (1, 7.7), (0, 7.7)])
    box(m, (0, hy0 + hh + 1.5, (hz0 + hz1) / 2), (46, 3, hz1 - hz0 + 6), M['stone_d'], 4.0, ao=(0.1,) * 6)
    # ribbed vault
    for zc in np.arange(hz0 + 4, hz1, 6.0):
        path = np.stack([np.linspace(-19.5, 19.5, 17), hy0 + hh - 1.2 - 5.0 * np.cos(np.linspace(-1, 1, 17) * np.pi / 2) ** 1.0 * 0 + 0 * np.linspace(0, 1, 17), np.full(17, zc)], 1)
        path[:, 1] = hy0 + hh - 4.0 + 3.5 * (1 - (path[:, 0] / 19.5) ** 2) ** 0.5 * 0 + 3.0 * np.cos(path[:, 0] / 19.5 * np.pi / 2) ; tube(m, path, 0.35, M['stone'], 6, 3.0, ao=0.1)
    for sx in (-1, 1):
        box(m, (sx * 21.5, hy0 + hh / 2, (hz0 + hz1) / 2 + 1), (3, hh, hz1 - hz0 + 4) if sx > 0 else (3, hh, hz1 - hz0 + 4), M['stone'], 3.0, ao=(1, 1, 0.1, 0.1, 1, 1)) if sx > 0 else None
    with Loc(m, (-21.5, hy0, 168)): pass
    # west hall wall (with arch to dining room) and east wall
    with Loc(m, (-21.5, hy0, 173), np.pi / 2): wall_arches(m, -23, 23, 0, hh + 3, 3.0, [(5.0, 7.0, 10.5)], M['stone'], 3.0, ao_in=0.1, ao_out=0.1)
    for zc in np.arange(hz0 + 3, hz1 - 2, 6.0):
        for sx in (-1, 1):
            lathe(m, [(1.0, hy0), (1.0, hy0 + 0.6), (0.78, hy0 + 1.2), (0.74, hy0 + 14.5), (1.0, hy0 + 15.2), (1.3, hy0 + 15.7), (1.5, hy0 + 16.0)], M['marble'], (sx * 9.5, 0, zc), 16, 3.0, ao=0.15)
            lathe(m, [(1.02, hy0 + 0.0), (1.02, hy0 + 0.5), (1.32, hy0 + 15.7), (1.52, hy0 + 16.0)], M['gold'], (sx * 9.5, 0, zc), 16, 1.0, ao=0.15) if False else None
            tube_arc(m, M, (sx * 9.5, hy0 + 16.0, zc), (sx * 19.5, hy0 + 19.0, zc), 1.0, 0.45, 0.35) if False else None
    for zc in (162.0, 178.0, 191.0):
        for sx in (-1, 1):
            with Loc(m, (sx * 19.75, hy0 + 3.0, zc), -sx * np.pi / 2): quad(m, (-1.6, 0, 0), (1.6, 0, 0), (1.6, 9.5, 0), (-1.6, 9.5, 0), M['tapestry'], 9.5, ao=0.2, uv=[(0, 1), (1, 1), (1, 0), (0, 0)])
    with Loc(m, (0, hy0 + 3, hz1 - 0.2), np.pi): gothic_window(m, M, 9, 17, True, depth=0.5)
    # inner faces of window decor on side walls
    for zc in (156.0, 170.0, 184.0):
        with Loc(m, (19.9, hy0 + 8.5, zc), -np.pi / 2): gothic_window(m, M, 2.6, 8.0, True, depth=0.3)
    for zc in (162.0, 178.0, 191.0):
        with Loc(m, (-19.9, hy0 + 14.0, zc), np.pi / 2): gothic_window(m, M, 2.2, 5.0, True, depth=0.3)
    # hall far wall + interior face of front wall
    box(m, (0, hy0 + hh / 2 + 1, hz1 + 1.5), (46, hh + 4, 3), M['stone'], 3.0, ao=(0.1, 1, 1, 1, 1, 1))
    for cz, cx in ((162, 0), (174, 0), (186, 0)):
        for rr_ in (3.0,):
            tube(m, np.stack([cx + rr_ * np.cos(np.linspace(0, 2 * np.pi, 25)), np.full(25, hy0 + hh - 6.0), cz + rr_ * np.sin(np.linspace(0, 2 * np.pi, 25))], 1), 0.12, M['gold'], 6, 1.0, ao=0.6)
            tube(m, np.array([[cx, hy0 + hh, cz], [cx, hy0 + hh - 6.0, cz]]), 0.06, M['iron'], 5, 1.0)
            lathe(m, [(0.0, hy0 + hh - 6.6), (0.6, hy0 + hh - 6.2), (0.2, hy0 + hh - 5.8)], M['gold'], (cx, 0, cz), 10, 1.0)
            for k in range(10):
                a = k * 2 * np.pi / 10; px, pz = cx + rr_ * np.cos(a), cz + rr_ * np.sin(a); lathe(m, [(0.025, hy0 + hh - 6.0), (0.025, hy0 + hh - 5.6)], M['candle'], (px, 0, pz), 5, 1.0); FLAMES.append((px, hy0 + hh - 5.55, pz))
            LIGHTS.append((cx, hy0 + hh - 5.2, cz, 4.2, 2.3, 0.95, 20.0, 1))
    # doors area light + god-ray beams
    for k, zc in enumerate((158.0, 172.0, 186.0)):
        with Loc(m, (19.6, hy0 + 8.5, zc), 0): pass
    bm = []
    for zc in (156.0, 170.0, 184.0):
        p0 = np.array([19.5, hy0 + 8.5, zc]); d = np.array([-0.9, -0.43, 0.0]); d /= np.linalg.norm(d); p1 = p0 + d * 30; w_ = 2.4
        quad(m, (p0[0], p0[1] - w_, zc - 0.0), (p1[0], p1[1] - w_, zc), (p1[0], p1[1] + w_, zc), (p0[0], p0[1] + w_, zc), M['beam'], 10.0, uv=[(0, 0), (0, 1), (1, 1), (1, 0)]) if False else None
    # ---------- DINING ROOM
    d = DINING; dx0, dx1, dz0, dz1, dy0, dh = d['x0'], d['x1'], d['z0'], d['z1'], d['y0'], d['h']
    box(m, ((dx0 + dx1) / 2, dy0 - 0.5, (dz0 + dz1) / 2), (dx1 - dx0 + 4, 1, dz1 - dz0 + 4), M['wood'], 3.0, ao=0.1, bottom=False)
    quad(m, (dx0 + 2, dy0 + 0.02, dz1 - 2), (dx1 - 2, dy0 + 0.02, dz1 - 2), (dx1 - 2, dy0 + 0.02, dz0 + 2), (dx0 + 2, dy0 + 0.02, dz0 + 2), M['carpet'], 8.0, ao=0.1, uv=[(0, 0), (1, 0), (1, 6), (0, 6)]) if False else None
    for tz in TABLE_Z:
        L_ = TABLE_X[1] - TABLE_X[0]; cx = (TABLE_X[0] + TABLE_X[1]) / 2
        box(m, (cx, dy0 + 0.78, tz), (L_, 0.1, 2.2), M['wood'], 1.5, ao=0.3); box(m, (cx, dy0 + 0.76, tz), (L_ + 0.6, 0.02, 2.8), M['cloth'], 1.5, ao=0.3)
        quad(m, (TABLE_X[0] - 0.3, dy0 + 0.78, tz + 1.4), (TABLE_X[0] - 0.3, dy0 + 0.0, tz + 1.4), (TABLE_X[0] - 0.3, dy0 + 0.0, tz - 1.4), (TABLE_X[0] - 0.3, dy0 + 0.78, tz - 1.4), M['cloth'], 1.5) if False else None
        for xl in (TABLE_X[0] + 1.5, TABLE_X[1] - 1.5):
            box(m, (xl, dy0 + 0.38, tz), (0.5, 0.76, 2.0), M['wood'], 1.0, ao=0.2)
        for xc in np.arange(TABLE_X[0] + 1.6, TABLE_X[1] - 1, 2.3):
            for sz in (-1, 1):
                chair(m, M, xc, dy0, tz + sz * 1.55, np.pi if sz > 0 else 0.0)
                lathe(m, [(0.0, dy0 + 0.79), (0.17, dy0 + 0.79), (0.2, dy0 + 0.81), (0.0, dy0 + 0.82)], M['ceramic'], (xc, 0, tz + sz * 0.75), 12, 1.0, ao=0.3)
                lathe(m, [(0.03, dy0 + 0.79), (0.035, dy0 + 0.86), (0.015, dy0 + 0.9), (0.012, dy0 + 0.95), (0.05, dy0 + 1.01), (0.045, dy0 + 1.06)], M['glasscl'], (xc + 0.28, 0, tz + sz * 0.75), 8, 1.0, ao=0.3)
        for xc in (TABLE_X[0] + 5, (TABLE_X[0] + TABLE_X[1]) / 2, TABLE_X[1] - 5): candelabra(m, M, xc, dy0 + 0.8, tz, 5, 0.7)
        for xc in np.arange(TABLE_X[0] + 3.7, TABLE_X[1] - 2, 4.6):
            lathe(m, [(0.0, dy0 + 0.8), (0.18, dy0 + 0.81), (0.3, dy0 + 0.95), (0.0, dy0 + 1.0)], M['ceramic'], (xc, 0, tz), 12, 1.0, ao=0.3); shrub(m, M, (xc, dy0 + 0.9, tz), 0.22, 'rosebush', int(xc * 10 + tz), 10, 0.18)
    # serving stand (wine) in the dining room
    lathe(m, [(0.38, dy0), (0.12, dy0 + 0.15), (0.08, dy0 + 0.8), (0.5, dy0 + 0.9), (0.5, dy0 + 0.94), (0.0, dy0 + 0.94)], M['wood'], (DINE_STAND[0], 0, DINE_STAND[1]), 16, 1.0, ao=0.3)
    lathe(m, [(0.5, dy0 + 0.9), (0.52, dy0 + 0.92), (0.5, dy0 + 0.945)], M['gold'], (DINE_STAND[0], 0, DINE_STAND[1]), 16, 1.0, ao=0.3)
    candelabra(m, M, DINE_STAND[0] + 0.0, dy0 + 0.94, DINE_STAND[1] - 0.25, 3, 0.45)
    # dining walls (interior AO low). south wall + windows
    box(m, ((dx0 + dx1) / 2, dy0 + dh / 2, dz0 - 1), (dx1 - dx0 + 4, dh + 0.0, 2), M['stone'], 3.0, ao=(1, 0.1, 1, 1, 1, 1))
    box(m, ((dx0 + dx1) / 2, dy0 + dh / 2, dz1 + 1), (dx1 - dx0 + 4, dh, 2), M['stone'], 3.0, ao=(0.1, 1, 1, 1, 1, 1))
    with Loc(m, (dx0 - 1, dy0, 168), np.pi / 2): wall_arches(m, -19, 19, 0, dh, 2.0, [(0, 4.4, 10.5)], M['stone'], 3.0, ao_in=0.1, ao_out=1.0)
    for zc in (158.0, 178.0):
        with Loc(m, (dx0 + 0.02, dy0 + 1.0, zc), np.pi / 2 * 1.0 * -1 + np.pi): gothic_window(m, M, 3.0, 9.0, True, depth=0.3)
    with Loc(m, (dx0 - 2.02, dy0 + 1.0, 158.0), -np.pi / 2): gothic_window(m, M, 3.0, 9.0, True, depth=0.3)
    with Loc(m, (dx0 - 2.02, dy0 + 1.0, 178.0), -np.pi / 2): gothic_window(m, M, 3.0, 9.0, True, depth=0.3)
    for xc in (-52.0, -42.0, -32.0):
        with Loc(m, (xc, dy0 + 1.5, dz0 + 0.02), 0): gothic_window(m, M, 2.6, 8.5, True, depth=0.3)
    # fireplace (north wall)
    with Loc(m, (-42, dy0, dz1 - 0.05), np.pi):
        box(m, (0, 2.0, 0.8), (7, 4.0, 1.6), M['stone_d'], 2.0, ao=0.3); box(m, (0, 1.4, 1.65), (3.6, 2.4, 0.3), M['iron'], 1.0, ao=0.1); box(m, (0, 4.2, 0.8), (8, 0.4, 1.9), M['marble'], 2.0, ao=0.3)
        LIGHTS.append((0, 1.2, 1.2, 3.6, 1.3, 0.35, 14.0, 1)); FLAMES.extend([(-42 + k * 0.5, dy0 + 1.0, dz1 - 1.3) for k in (-2, -1, 0, 1, 2)])
        quad(m, (-4, 5.5, 0.1), (4, 5.5, 0.1), (4, 11, 0.1), (-4, 11, 0.1), M['tapestry'], 8.0, ao=0.2, uv=[(0, 1), (1, 1), (1, 0), (0, 0)])
    box(m, ((dx0 + dx1) / 2, dy0 + dh + 1.0, (dz0 + dz1) / 2), (dx1 - dx0 + 4, 2.0, dz1 - dz0 + 4), M['stone_d'], 4.0, ao=(0.1,) * 6)
    for xc in (-50.0, -42.0, -34.0):
        tube(m, np.stack([xc + 1.6 * np.cos(np.linspace(0, 2 * np.pi, 21)), np.full(21, dy0 + dh - 3.4), 168 + 1.6 * np.sin(np.linspace(0, 2 * np.pi, 21))], 1), 0.1, M['gold'], 6, 1.0, ao=0.6)
        tube(m, np.array([[xc, dy0 + dh, 168], [xc, dy0 + dh - 3.4, 168]]), 0.05, M['iron'], 4, 1.0)
        for k in range(8):
            a = k * np.pi / 4; px, pz = xc + 1.6 * np.cos(a), 168 + 1.6 * np.sin(a); lathe(m, [(0.02, dy0 + dh - 3.4), (0.02, dy0 + dh - 3.05)], M['candle'], (px, 0, pz), 5, 1.0); FLAMES.append((px, dy0 + dh - 3.0, pz))
        LIGHTS.append((xc, dy0 + dh - 3.0, 168, 3.6, 2.0, 0.8, 18.0, 1))
    # ---------- BALCONY
    b_ = BALCONY; bx0, bx1, bz0, bz1, by = b_['x0'], b_['x1'], b_['z0'], b_['z1'], b_['y']
    box(m, ((bx0 + bx1) / 2, by - 0.6, (bz0 + bz1) / 2), (bx1 - bx0, 1.2, bz1 - bz0), M['marble'], 3.0)
    for z_ in np.arange(bz0 + 2, bz1, 3.5): box(m, (bx1 - 1.5, by - 3, z_), (2.0, 5.0, 1.0), M['stone'], 2.0) if False else tube_arc(m, M, (bx1 + 0.2, by - 5.5, z_), (bx0 + 3.0, by - 1.2, z_), 0.0, 0.3, 0.3) if False else None
    for (ax_, a_, b2) in (('x', bz0, bz1), ):
        for xx, (za, zb_) in ((bx0 + 0.3, (bz0, bz1)),):
            box(m, (xx, by + 1.05, (za + zb_) / 2), (0.5, 0.25, zb_ - za), M['marble'], 2.0)
            for zb2 in np.arange(za + 0.4, zb_, 0.55): lathe(m, [(0.1, by), (0.17, by + 0.25), (0.1, by + 0.55), (0.13, by + 0.9)], M['marble'], (xx, 0, zb2), 7, 1.0)
    for zz_ in (bz0 + 0.3, bz1 - 0.3):
        box(m, ((bx0 + bx1) / 2, by + 1.05, zz_), (bx1 - bx0, 0.25, 0.5), M['marble'], 2.0)
        for xb in np.arange(bx0 + 0.4, bx1, 0.55): lathe(m, [(0.1, by), (0.17, by + 0.25), (0.1, by + 0.55), (0.13, by + 0.9)], M['marble'], (xb, 0, zz_), 7, 1.0)
    for (px, pz) in ((bx0 + 0.3, bz0 + 0.3), (bx0 + 0.3, bz1 - 0.3), (bx0 + 0.3, (bz0 + bz1) / 2)):
        box(m, (px, by + 0.8, pz), (0.6, 1.6, 0.6), M['marble'], 1.0); lamp_post(m, M, px, by + 1.6, pz, 0.0) if False else None
        lathe(m, [(0.0, by + 1.6), (0.25, by + 1.7), (0.23, by + 2.3), (0.0, by + 2.4)], M['lamp'], (px, 0, pz), 8, 1.0); LIGHTS.append((px, by + 2.0, pz, 3.0, 1.7, 0.7, 11.0, 0)); LAMPS.append((px, by + 2.0, pz))
    # ---------- ROOF TERRACE (dining roof)
    rf = ROOF; ry = rf['y']
    box(m, (-42, ry - 0.48, 168), (42, 1.0, 36), M['marble'], 3.0, ao=1.0)
    for (cx, cz, sx_, sz_) in ((-42, 150.5, 42, 1.0), (-42, 185.5, 42, 1.0), (-62.5, 168, 1.0, 36), (-21.5, 168, 1.0, 36)):
        box(m, (cx, ry + 0.7, cz), (sx_, 1.4, sz_), M['stone'], 2.0); box(m, (cx, ry + 1.5, cz), (sx_ + 0.3, 0.2, sz_ + 0.3), M['stone'], 2.0)
    for (cx, cz) in ((-62.5, 150.5), (-62.5, 185.5), (-21.5, 150.5), (-21.5, 185.5), (-62.5, 168), (-42, 150.5), (-42, 185.5)):
        box(m, (cx, ry + 1.2, cz), (1.5, 2.4, 1.5), M['stone'], 2.0); spire(m, M, (cx, 0, cz), 1.0, ry + 2.4, 2.8, 8, 'roof'); lamp_post(m, M, cx, ry + 1.0, cz, 0.0) if False else None
    gx, gy, gz = GAZEBO
    for k in range(6):
        a = k * np.pi / 3; lathe(m, [(0.28, gy), (0.28, gy + 0.4), (0.18, gy + 0.6), (0.16, gy + 4.6), (0.3, gy + 5.0)], M['marble'], (gx + np.cos(a) * 3.6, 0, gz + np.sin(a) * 3.6), 12, 2.0)
    lathe(m, [(4.6, gy + 4.9), (4.6, gy + 5.3), (3.8, gy + 5.7), (2.4, gy + 7.6), (1.0, gy + 9.1), (0.2, gy + 10.0), (0.0, gy + 10.4)], M['roof'], (gx, 0, gz), 6, 3.0)
    lathe(m, [(0.0, gy + 10.2), (0.3, gy + 10.4), (0.05, gy + 12.4)], M['gold'], (gx, 0, gz), 8, 1.0)
    disc(m, (gx, gy + 0.03, gz), 4.0, M['check'], 6, 3.0)
    for k in range(6):
        a = k * np.pi / 3 + np.pi / 6; tube(m, np.array([[gx + np.cos(a) * 3.6, gy + 4.8, gz + np.sin(a) * 3.6], [gx + np.cos(a) * 1.9, gy + 5.6, gz + np.sin(a) * 1.9]]), 0.09, M['gold'], 5, 1.0)
    LIGHTS.append((gx, gy + 4.0, gz, 3.8, 2.0, 0.9, 16.0, 0)); LAMPS.append((gx, gy + 4.2, gz))
    # ---------- GARDEN
    gx0, gx1, gz0, gz1 = -140.0, -60.0, 58.0, 138.0
    quad(m, (gx0, Y0 + 0.03, gz1), (gx1, Y0 + 0.03, gz1), (gx1, Y0 + 0.03, gz0), (gx0, Y0 + 0.03, gz0), M['grass'], 6.0, col=(0.9, 1.0, 0.8))
    for (a, b2, c_, d_) in ((-136, -64, 97, 99), (-102, -100, 62, 134), (-136, -64, 128, 130), (-126, -124, 62, 134), (-80, -78, 62, 134)):
        quad(m, (a, Y0 + 0.07, d_), (b2, Y0 + 0.07, d_), (b2, Y0 + 0.07, c_), (a, Y0 + 0.07, c_), M['gravel'], 3.0) if True else None
    for (x_, z_, s_) in ((-100.0, 98.0, 10),):
        disc(m, (x_, Y0 + 0.09, z_), 9.0, M['gravel'], 28, 3.0)
    for xw, zw, sx_, sz_ in ((-100, 58, 80, 1.2), (-100, 138, 80, 1.2), (-140, 98, 1.2, 80)):
        box(m, (xw, Y0 + 1.6, zw), (sx_, 3.2, sz_), M['stone'], 2.0); box(m, (xw, Y0 + 3.3, zw), (sx_ + 0.4, 0.3, sz_ + 0.4), M['stone'], 2.0)
    for k in range(3):
        for sz in (-1, 1): LIGHTS.append((-64.5, Y0 + 5.0 - k * 0, 98 + sz * 3.2, 2.0, 1.0, 0.4, 8.0, 0)) if k == 0 else None
    # hedges & rose beds
    for (hx, hz, sx_, sz_) in ((-118, 78, 22, 1.4), (-118, 118, 22, 1.4), (-84, 78, 14, 1.4), (-84, 118, 14, 1.4), (-100, 78 + 20, 1.4, 12), (-130, 110, 1.4, 22), (-130, 80, 1.4, 14)):
        box(m, (hx, Y0 + 0.9, hz), (sx_, 1.8, sz_), M['hedge'], 1.5, ao=0.8)
    rosepos = [(-112, 90), (-112, 106), (-90, 90), (-89, 104.5), (-96, 121), (-120, 100), (-108, 122), (-92, 72), (-110, 70), (-122, 84), (-128, 120), (-82, 126)]
    for i, (x_, z_) in enumerate(rosepos): shrub(m, M, (x_, Y0, z_), 1.3, 'rosebush', 100 + i, 70, 0.55)
    # bench (garden)
    with Loc(m, (BENCH['pos'][0], Y0, BENCH['pos'][2]), BENCH['yaw']):
        box(m, (0, 0.5, 0), (2.6, 0.14, 0.75), M['marble'], 1.0); box(m, (0, 1.0, -0.33), (2.6, 0.9, 0.12), M['marble'], 1.0)
        for sx in (-1, 1): box(m, (sx * 1.1, 0.25, 0), (0.3, 0.5, 0.65), M['marble'], 1.0); lathe(m, [(0.14, 0.5), (0.18, 0.8), (0.14, 1.15), (0.2, 1.3)], M['marble'], (sx * 1.25, 0, -0.33), 8, 1.0)
    # arbor arches (gold wire)
    for zc in (84.0, 112.0):
        for sgn in (-1, 1):
            pts = np.stack([np.full(14, -100.0 + sgn * 1.4), 7 + 3.6 * np.sin(np.linspace(0, np.pi / 2, 14)) * 0 + np.linspace(0, 3.3, 14), np.full(14, zc)], 1)
        t_ = np.linspace(0, np.pi, 21); path = np.stack([-100.0 + 1.5 * np.cos(t_), Y0 + 0.0 + 3.1 * np.sin(t_) + 0.0, np.full(21, zc)], 1); tube(m, path, 0.05, M['gold'], 5, 1.0)
        shrub(m, M, (-98.5, Y0, zc), 1.2, 'rosebush', int(zc), 40, 0.5); shrub(m, M, (-101.5, Y0, zc), 1.2, 'rosebush', int(zc) + 1, 40, 0.5)
    for k in range(4):
        a = 0.6 + k * 1.2; LIGHTS.append((-100 + np.cos(a) * 5, Y0 + 3, 98 + np.sin(a) * 5, 1.6, 1.0, 0.5, 9.0, 0)) if k % 2 == 0 else None
    lamp_post(m, M, -100.0, Y0, 94.0, 3.8); lamp_post(m, M, -86.0, Y0, 120.0, 3.8); lamp_post(m, M, -118.0, Y0, 106.0, 3.8)
    # statue plinth/urn
    for (ux, uz) in ((-100.0, 98.0),): lathe(m, [(0.8, Y0), (0.8, Y0 + 0.6), (0.5, Y0 + 1.1), (0.6, Y0 + 1.8), (0.9, Y0 + 2.2), (0.8, Y0 + 2.4), (0.4, Y0 + 2.5)], M['marble'], (ux, 0, uz), 16, 2.0)
    # ---------- TREES
    oaks = [(-30, 3.0, -86, 34), (-52, 4.0, -102, 30), (34, 3.5, -78, 33), (52, 4.0, -108, 36), (-74, 2.5, -66, 28), (78, 2.5, -62, 30), (-12, 3.5, -130, 31), (14, 3.5, -122, 28), (-96, 2.0, -110, 32), (100, 2.0, -100, 35),
            (-150, 1.5, -80, 30), (140, 1.5, -70, 29), (-175, 7, 60, 34), (170, 7, 80, 32), (-148, Y0, 40, 28), (-142, Y0, 150, 30), (-120, Y0, 56, 26), (-142, Y0, 66, 26)]
    for i, (x_, y_, z_, H_) in enumerate(oaks):
        yy = float(terrain_h(x_, z_)); oak(m, M, (x_, yy, z_), H_, 300 + i, 1.0)
    for i in range(110):
        x_ = r.uniform(-900, 900); z_ = r.uniform(-700, 700)
        if abs(x_) < 230 and -150 < z_ < 330: continue
        yy = float(terrain_h(x_, z_))
        if yy < 0.5 or yy > 60 or abs(z_ - river_c(x_)) < 30: continue
        oak(m, M, (x_, yy, z_), r.uniform(18, 30), 900 + i, 0.35)
    # ---------- distant landmarks (fog-lost silhouettes)
    far = [(-420, 300, 18, 90, 40), (-640, 560, 24, 150, 60), (450, 420, 16, 80, 36), (700, 640, 26, 170, 70), (-250, 800, 30, 190, 80), (150, 900, 34, 230, 90), (520, -100, 12, 60, 30), (-560, -140, 14, 70, 30),
           (-900, 300, 20, 110, 50), (900, 220, 20, 120, 50), (-120, 1200, 40, 280, 100), (330, 1100, 30, 220, 80), (-700, 1000, 36, 240, 90)]
    for (x_, z_, rr, hh, sp) in far:
        yy = float(terrain_h(x_, z_)); lathe(m, [(rr * 3.0, yy - 6), (rr * 2.2, yy + 6), (rr * 1.5, yy + 16), (rr * 1.25, yy + 22)], M['rock'], (x_, 0, z_), 14, 20.0)
        tower(m, M, x_, z_, rr, yy + 20, yy + 20 + hh, sp, 4, 16)
        for k in range(4):
            a = k * np.pi / 2 + 0.4; tower(m, M, x_ + np.cos(a) * rr * 2.2, z_ + np.sin(a) * rr * 2.2, rr * 0.45, yy + 20, yy + 20 + hh * 0.55, sp * 0.5, 3, 12)
    return M
