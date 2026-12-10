"""Lilium Abyss - painterly PBR texture suite + sunset sky panoramas.
Palette: ivory limestone, black marble with gold veins, aged gilt, crimson velvet,
walnut, stained glass (ruby/cobalt/amber), dark teal foliage, lilies.
"""
import numpy as np, os, math
from scipy.ndimage import zoom, gaussian_filter, map_coordinates
from PIL import Image, ImageDraw, ImageFilter
D = '/tmp/work/textures/'
os.makedirs(D, exist_ok=True)

def fbm(h, w, cy, cx, octs=6, seed=0, pers=0.52, ax=1.0):
    rng = np.random.default_rng(seed); out = np.zeros((h, w), np.float32); amp = 1.0; tot = 0
    if isinstance(cy, (tuple, list)):
        weights = list(cy); octs = len(weights); cy = cx = 4
    else:
        weights = None
    for o in range(octs):
        a = weights[o] if weights else amp
        gy = max(2, int(cy * 2 ** o)); gx = max(2, int(cx * 2 ** o * ax)); g = rng.random((gy, gx)).astype(np.float32)
        z = zoom(g, (h / gy, w / gx), order=3, mode='grid-wrap', grid_mode=True)[:h, :w]
        out += z * a; tot += a; amp *= pers
    out /= tot
    return (out - out.min()) / (out.max() - out.min() + 1e-9)

def sm(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def mix(a, b, t): return (a * (1 - t[..., None]) + b * t[..., None]).astype(np.float32)
def save(name, arr):
    a = np.clip(arr, 0, 255).astype(np.uint8)
    Image.fromarray(a).save(D + name)
def save_rgba(name, arr):
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), 'RGBA').save(D + name)
def nrm(hgt, k=3.0):
    gx = np.roll(hgt, -1, 1) - np.roll(hgt, 1, 1); gy = np.roll(hgt, -1, 0) - np.roll(hgt, 1, 0)
    n = np.stack([-gx * k * 8, -gy * k * 8, np.ones_like(hgt)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n * 0.5 + 0.5

# ============================================================ SKY 4096x2048
H, W = 2048, 4096
v = (np.arange(H) + .5) / H; u = (np.arange(W) + .5) / W
U, V = np.meshgrid(u.astype(np.float32), v.astype(np.float32))
E = (0.5 - V) * np.pi          # +pi/2 zenith, 0 horizon, -pi/2 nadir
PH = (U - 0.5) * 2 * np.pi
SUN_AZ = math.radians(200.0)
SUN_U = (SUN_AZ / (2 * np.pi)) % 1.0
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)

def warped(seed, cy, cx, octs, ax=1.0, warp_amt=70):
    base = fbm(H, W, cy, cx, octs, seed, ax=ax)
    wx = fbm(H, W, 4, 6, 4, seed + 11, ax=1.3) - 0.5
    wy = fbm(H, W, 4, 6, 4, seed + 23, ax=1.3) - 0.5
    return map_coordinates(base, [YY + wy * warp_amt, XX + wx * warp_amt], order=1, mode='wrap')

CU = warped(5, 3, 6, 7, 1.0, 90)          # billowy cumulus
CI = warped(9, 2, 10, 6, 1.8, 40)         # streaky cirrus
SLOPE = CU - np.roll(CU, 8, axis=0)
GAP = warped(77, 2, 4, 4, 1.0, 120)
def sky(name, el_sun, zen, mid, hor, cloud_dark, cloud_lit, cover, glow, stars, sun_r, sun_i, haze):
    es = np.float32(np.radians(el_sun))
    out = np.zeros((H, W, 3), np.float32); CH = 128
    zen, mid, hor, cloud_dark, cloud_lit, haze = [np.asarray(c, np.float32) for c in (zen, mid, hor, cloud_dark, cloud_lit, haze)]
    for r0 in range(0, H, CH):
        sl = slice(r0, r0 + CH); h = min(CH, H - r0); E_ = E[sl]
        du = np.abs(((U[sl] - SUN_U + 0.5) % 1.0) - 0.5); dphi = du * 2 * np.pi
        cosd = np.sin(E_) * np.sin(es) + np.cos(E_) * np.cos(es) * np.cos(dphi)
        d = np.arccos(np.clip(cosd, -1, 1))
        # ---- base gradient (above horizon) ----
        t = np.clip(E_ / (np.pi / 2), 0, 1) ** 0.60
        base = mix(np.broadcast_to(hor, (h, W, 3)), np.broadcast_to(mid, (h, W, 3)), sm(0.0, 0.32, t))
        base = mix(base, np.broadcast_to(zen, (h, W, 3)), sm(0.25, 0.95, t))
        # ---- below horizon: deep haze, soft transition ----
        below = np.clip(-E_ / (np.pi / 2), 0, 1)
        gnd = mix(np.broadcast_to(hor * 0.72, (h, W, 3)), np.broadcast_to(haze * 0.10, (h, W, 3)), sm(0.02, 0.45, below))
        k = sm(0.035, -0.10, E_)[..., None]      # 0 above, 1 below
        base = base * (1 - k) + gnd * k
        # ---- sun glow (above horizon only) ----
        above = sm(-0.10, 0.015, E_)
        g1 = np.exp(-(d / 0.09) ** 2) * glow; g2 = np.exp(-(d / 0.38) ** 2) * glow * 0.40; g3 = np.exp(-(d / 1.2) ** 2) * glow * 0.14
        base = base + (g1 * above)[..., None] * np.array([1.0, .80, .52], np.float32) + (g2 * above)[..., None] * np.array([1.0, .60, .32], np.float32) + (g3 * above)[..., None] * np.array([.50, .26, .22], np.float32)
        # ---- clouds ----
        band = sm(0.0, 0.05, E_) * (1 - sm(1.0, 1.5, E_) * 0.8)
        gap = sm(0.30, 0.52, GAP[sl])
        dn = sm(cover, cover + 0.20, CU[sl]) * band * (0.35 + 0.65 * gap)
        dn = np.clip(dn + 0.16 * sm(0.66, 0.90, CI[sl]) * sm(0.35, 0.8, E_) * band, 0, 1)
        sun_side = np.exp(-(d / 0.7) ** 2)
        lightamt = np.clip(0.10 + SLOPE[sl] * 3.4 + sun_side * 1.35, 0, 1.35)
        lightamt *= (0.35 + 0.65 * np.clip(E_ / 0.40, 0, 1))
        edge = np.clip(dn * (1 - dn) * 4, 0, 1)
        ccol = mix(np.broadcast_to(cloud_dark, (h, W, 3)), np.broadcast_to(cloud_lit, (h, W, 3)), np.clip(lightamt, 0, 1))
        ccol = ccol + (edge * (0.20 + 0.80 * sun_side))[..., None] * cloud_lit * 0.9
        core = np.clip((dn - 0.5) / 0.5, 0, 1)[..., None]
        ccol = ccol * (1 - core * 0.45) + cloud_dark * core * 0.45
        img = base * (1 - dn[..., None] * 0.96) + ccol * dn[..., None] * 0.96
        # ---- sun disc ----
        R = np.float32(np.radians(sun_r))
        disc = 1 - sm(R * 0.90, R * 1.08, d)
        img = img + (disc * above)[..., None] * np.array([1.0, .86, .62], np.float32) * sun_i
        if stars > 0:
            img = img + (STAR[sl] * stars * (1 - dn) * sm(0.22, 0.65, E_))[..., None] * np.array([.85, .90, 1.0], np.float32)
        out[sl] = img
    save(name, out * 255)

rng = np.random.default_rng(3); STAR = np.zeros((H, W), np.float32); n = 3200
yy_ = (np.arccos(rng.uniform(-0.05, 1, n)) / np.pi * H).astype(int).clip(0, H - 1)
xx_ = rng.integers(0, W, n); STAR[yy_, xx_] = rng.uniform(0.4, 1, n); STAR = gaussian_filter(STAR, 1.0) * 16

sky('sky_dusk.png', 16, [.030, .040, .13], [.18, .15, .32], [.92, .50, .30], [.055, .055, .13], [1.0, .70, .46], 0.40, 1.15, 0.05, 2.6, 0.55, [.60, .48, .48])
sky('sky_gold.png', 7, [.040, .050, .16], [.26, .15, .30], [1.0, .52, .20], [.13, .07, .15], [1.0, .66, .28], 0.44, 1.55, 0.10, 3.4, 1.0, [.88, .52, .34])
sky('sky_crimson.png', 1.4, [.020, .015, .08], [.20, .05, .16], [1.0, .24, .09], [.08, .02, .07], [1.0, .36, .14], 0.46, 1.9, 0.55, 4.4, 1.6, [.95, .38, .24])
print('skies done')

# ============================================================ IVORY ASHLAR
def ashlar(name, base=(226, 216, 196), mortar_c=(120, 108, 96), seed=7, rows=10, warm=0.0, rough=0.7):
    S = 1024
    n1 = fbm(S, S, (6, 12, 24, 48), (0.4, 0.28, 0.2, 0.12), seed=seed)
    n2 = fbm(S, S, (8, 16, 32), (0.45, 0.35, 0.2), seed=seed + 5)
    hgt = np.full((S, S), 0.72, np.float32); tint = np.zeros((S, S), np.float32)
    dr = Image.new('L', (S, S), 190); dd = ImageDraw.Draw(dr)
    rng = np.random.default_rng(seed); rh = S // rows
    for r in range(rows):
        y0 = r * rh; y1 = (r + 1) * rh if r < rows - 1 else S
        cols = 4 if r % 2 == 0 else 5; cw = S // cols; off = (cw // 2) if r % 2 else 0
        for c in range(-1, cols + 1):
            x0 = c * cw + off; x1 = x0 + cw
            sh = rng.uniform(-0.06, 0.07)
            dd.rectangle([x0, y0, x1, y1], fill=40)
            dd.rectangle([x0 + 4, y0 + 4, x1 - 4, y1 - 4], fill=int(150 + sh * 200))
            dd.rectangle([x0 + 9, y0 + 9, x1 - 9, y1 - 9], fill=int(205 + sh * 200))
            bx0 = max(0, x0); bx1 = min(S, x1)
            if bx1 > bx0: tint[y0:y1, bx0:bx1] = sh
    h_arr = np.array(dr.filter(ImageFilter.GaussianBlur(1.6)), np.float32) / 255.0
    h_arr = np.clip(h_arr * 0.9 + n1 * 0.1, 0, 1)
    br, bg, bb = base
    r = br * (0.80 + h_arr * 0.30 + tint * 0.35 + (n1 - .5) * 0.08)
    g = bg * (0.80 + h_arr * 0.30 + tint * 0.35 + (n2 - .5) * 0.08)
    b = bb * (0.82 + h_arr * 0.28 + tint * 0.35 + (n1 - .5) * 0.06)
    mortar = np.clip((0.56 - h_arr) * 2.2, 0, 1)
    r = r * (1 - 0.65 * mortar) + mortar_c[0] * mortar
    g = g * (1 - 0.65 * mortar) + mortar_c[1] * mortar
    b = b * (1 - 0.65 * mortar) + mortar_c[2] * mortar
    # weather streaks + lichen
    streak = np.clip(fbm(S, S, (40, 80), (0.6, 0.4), seed=seed + 9, ax=6) - 0.55, 0, 1) * 0.5
    r *= (1 - streak * 0.18); g *= (1 - streak * 0.16); b *= (1 - streak * 0.14)
    save(name + '_diff.png', np.stack([r, g, b], -1))
    save(name + '_norm.png', nrm(h_arr, 2.2) * 255)
    save(name + '_rough.png', np.clip(rough + mortar * 0.25 + (1 - n1) * 0.12, 0, 1)[..., None].repeat(3, -1) * 255)

ashlar('ivory', (224, 212, 190), (128, 116, 102), seed=7, rows=9)
ashlar('ivory_dark', (150, 140, 130), (78, 70, 66), seed=17, rows=8)
print('stone done')

# ============================================================ MARBLE
def marble(name, base, vein_c, vein_k=8.0, seed=3, gold=0.0):
    S = 1024
    n1 = fbm(S, S, (4, 8, 16, 32), (0.4, 0.3, 0.2, 0.1), seed=seed)
    n2 = fbm(S, S, (6, 14, 28), (0.4, 0.3, 0.2), seed=seed + 1)
    y, x = np.mgrid[0:S, 0:S].astype(np.float32) / S
    v1 = np.power(1 - np.abs(np.sin((x * 5.0 + y * 3.0 + n1 * 5.0) * math.pi)), vein_k)
    v2 = np.power(1 - np.abs(np.sin((x * 11.0 - y * 7.0 + n2 * 4.0) * math.pi)), vein_k * 1.6) * 0.5
    vv = np.clip(v1 + v2, 0, 1)
    r = base[0] * (0.92 + n2 * 0.12) + vein_c[0] * vv
    g = base[1] * (0.92 + n2 * 0.12) + vein_c[1] * vv
    b = base[2] * (0.92 + n2 * 0.12) + vein_c[2] * vv
    if gold > 0:
        gl = np.clip(fbm(S, S, (10, 20, 40), (0.5, 0.3, 0.2), seed=seed + 3) - 0.62, 0, 1) * 3
        r += gl * 70 * gold; g += gl * 48 * gold; b += gl * 12 * gold
    save(name + '_diff.png', np.stack([r, g, b], -1))
    save(name + '_norm.png', nrm(n2 * 0.6 + vv * 0.4, 1.6) * 255)
    save(name + '_rough.png', np.clip(0.18 + n2 * 0.18 + vv * 0.12, 0, 1)[..., None].repeat(3, -1) * 255)

marble('marble_white', (232, 226, 214), (150, 138, 120), 9.0, 3)
marble('marble_black', (20, 18, 24), (176, 138, 62), 12.0, 8, 0.8)
print('marble done')

# ============================================================ GOLD FILIGREE
def gold(name='gold'):
    S = 512
    n = fbm(S, S, (8, 16, 32, 64), (0.4, 0.3, 0.2, 0.1), seed=33)
    y, x = np.mgrid[0:S, 0:S].astype(np.float32) / S
    # ornamental scroll lattice
    a = np.sin((x * 9 + np.sin(y * 6.28 * 2) * 0.8) * math.pi * 2)
    b = np.sin((y * 9 + np.sin(x * 6.28 * 2) * 0.8) * math.pi * 2)
    scroll = np.clip(1 - np.abs(a * b) * 2.2, 0, 1)
    scroll = np.maximum(scroll, np.clip(1 - np.abs(np.sin((x + y) * 14) * math.pi) * 6, 0, 1) * 0.5)
    r = 150 + scroll * 90 + n * 20; g = 108 + scroll * 80 + n * 16; b = 40 + scroll * 44 + n * 10
    save(name + '_diff.png', np.stack([r, g, b], -1))
    save(name + '_norm.png', nrm(scroll * 0.8 + n * 0.2, 3.0) * 255)
gold()
print('gold done')

# ============================================================ VELVET
def velvet(name, base, sheen):
    S = 512
    n = fbm(S, S, (16, 32, 64), (0.5, 0.3, 0.2), seed=44)
    y, x = np.mgrid[0:S, 0:S].astype(np.float32) / S
    fold = 0.5 + 0.5 * np.sin(x * 6.28 * 5 + n * 3)
    r = base[0] * (0.75 + 0.25 * fold) + sheen[0] * fold ** 3 * 0.35
    g = base[1] * (0.75 + 0.25 * fold) + sheen[1] * fold ** 3 * 0.35
    b = base[2] * (0.75 + 0.25 * fold) + sheen[2] * fold ** 3 * 0.35
    save(name + '_diff.png', np.stack([r, g, b], -1))
    save(name + '_norm.png', nrm(n * 0.5 + fold * 0.5, 2.0) * 255)
velvet('velvet_crimson', (78, 12, 24), (210, 90, 80))
velvet('velvet_royal', (18, 26, 74), (80, 110, 220))
print('velvet done')

# ============================================================ WOOD
def wood(name='wood'):
    S = 1024
    n = fbm(S, S, (6, 12, 24), (0.5, 0.3, 0.2), seed=55, ax=0.15)
    y, x = np.mgrid[0:S, 0:S].astype(np.float32) / S
    grain = np.sin((x * 40 + n * 8) * math.pi * 2) * 0.5 + 0.5
    r = 62 + grain * 26 + n * 18; g = 40 + grain * 16 + n * 12; b = 26 + grain * 10 + n * 8
    save(name + '_diff.png', np.stack([r, g, b], -1))
    save(name + '_norm.png', nrm(n * 0.6 + grain * 0.4, 1.4) * 255)
wood()
print('wood done')

# ============================================================ STAINED GLASS
def glass(name, kind='lancet'):
    S = 512
    y, x = np.mgrid[0:S, 0:S].astype(np.float32) / S
    rng = np.random.default_rng(4)
    if kind == 'lancet':
        # quarry diamonds + medallions
        cs = 42.0; uu = (x * S + y * S) / cs; vv = (x * S - y * S) / cs
        cell = np.floor(uu).astype(int) * 131 + np.floor(vv).astype(int) * 71
        pal = np.array([[0.72, 0.06, 0.14], [0.10, 0.22, 0.66], [0.95, 0.62, 0.18], [0.55, 0.04, 0.20], [0.06, 0.35, 0.30], [0.90, 0.85, 0.70]])
        pick = np.abs(cell * 7919) % 6
        col = pal[pick]
        lead = (np.minimum(0.5 - np.abs(uu - np.floor(uu) - .5), 0.5 - np.abs(vv - np.floor(vv) - .5)) < 0.05)
        # medallion
        r = np.hypot(x - .5, (y - .35) * 1.2); med = np.clip(1 - (r / .22) ** 4, 0, 1)
        col = col * (1 - med[..., None]) + np.array([0.85, 0.10, 0.12]) * med[..., None]
        lead |= (np.abs(r - .22) < .012) | (np.abs(r - .30) < .008)
        var = 0.85 + 0.3 * fbm(S, S, 8, 8, 4, seed=9)
        diff = col * var[..., None] * 0.55
        emis = col * var[..., None] * (0.55 + 0.6 * med[..., None])
        diff[lead] = 0.03; emis[lead] = 0.02
    else:
        # rose window: 12 petals + rings
        cx, cy = .5, .5; dx = x - cx; dy = (y - cy) * 1.0; r = np.hypot(dx, dy); th = np.arctan2(dy, dx)
        petal = 0.5 + 0.5 * np.cos(th * 12)
        col = np.zeros((S, S, 3), np.float32)
        col += np.array([0.72, 0.05, 0.12]) * np.clip(1 - np.abs(r - .18) / .10, 0, 1)[..., None]
        col += np.array([0.10, 0.25, 0.70]) * np.clip(1 - np.abs(r - .36) / .10, 0, 1)[..., None] * (0.4 + 0.6 * petal)[..., None]
        col += np.array([0.95, 0.60, 0.15]) * np.clip(1 - r / .12, 0, 1)[..., None]
        col += np.array([0.55, 0.05, 0.30]) * np.clip(1 - np.abs(r - .28) / .06, 0, 1)[..., None]
        lead = (np.abs(np.sin(r * 40)) < .12) | (np.abs(np.sin(th * 12)) < .06)
        var = 0.85 + 0.3 * fbm(S, S, 8, 8, 4, seed=12)
        diff = col * var[..., None] * 0.5; emis = col * var[..., None] * 0.85
        diff[lead] = 0.03; emis[lead] = 0.02
    save(name + '_diff.png', diff * 255); save(name + '_emis.png', np.clip(emis, 0, 1) * 255)
glass('glass_lancet', 'lancet'); glass('glass_rose', 'rose')
print('glass done')

# ============================================================ SLATE / GRASS / WATER / PLASTER
S = 512
n = fbm(S, S, (16, 32, 64), (0.5, 0.3, 0.2), seed=66)
y, x = np.mgrid[0:S, 0:S].astype(np.float32) / S
tile = (np.floor(x * 16) + np.floor(y * 10)) % 2
r = 34 + n * 16 + tile * 8; g = 38 + n * 16 + tile * 7; b = 52 + n * 18 + tile * 6
save('slate_diff.png', np.stack([r, g, b], -1)); save('slate_norm.png', nrm(n * .5 + tile * .5, 2.0) * 255)

n = fbm(1024, 1024, (10, 20, 40), (0.5, 0.3, 0.2), seed=77)
y, x = np.mgrid[0:1024, 0:1024].astype(np.float32) / 1024
blades = np.clip(np.sin((x * 220 + n * 30) * math.pi) * 0.5 + 0.5, 0, 1) ** 3
r = 40 + blades * 30 + n * 14; g = 58 + blades * 46 + n * 18; b = 42 + blades * 28 + n * 12
save('grass_diff.png', np.stack([r, g, b], -1)); save('grass_norm.png', nrm(n * .4 + blades * .6, 1.6) * 255)

n = fbm(512, 512, (8, 16, 32), (0.5, 0.3, 0.2), seed=88)
save('water_norm.png', nrm(n, 4.0) * 255)
save('water_diff.png', np.stack([np.full((512, 512), 30, np.float32), np.full((512, 512), 55, np.float32), np.full((512, 512), 70, np.float32)], -1))

n = fbm(512, 512, (8, 16, 32), (0.5, 0.3, 0.2), seed=99)
r = 150 + n * 40; g = 142 + n * 38; b = 128 + n * 34
save('plaster_diff.png', np.stack([r, g, b], -1)); save('plaster_norm.png', nrm(n, 1.2) * 255)
print('misc done')
