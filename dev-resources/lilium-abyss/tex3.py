"""Twilight Soul - texture suite v3 (procedural 'digital painting' passes in numpy, tileable).
Replaces the flat brick-grid stone, grid-window tower skin, harlequin stained glass and blurry grass of earlier sessions.
Outputs overwrite names in /tmp/work/textures so every existing material picks them up."""
import numpy as np, os, sys
from PIL import Image, ImageDraw
from scipy.ndimage import zoom, binary_dilation
D = '/tmp/work/textures/'
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))

def fbm(S, cy, cx, octs=5, seed=0, pers=0.55, shape=None):
    """tileable fractal value noise 0..1; (cy,cx) = base cell counts (anisotropic allowed)"""
    rng = np.random.default_rng(seed); h, w = shape or (S, S); out = np.zeros((h, w), np.float32); amp = 1.0; tot = 0
    for o in range(octs):
        a = rng.random((cy * 2 ** o, cx * 2 ** o)).astype(np.float32)
        out += amp * zoom(a, (h / a.shape[0], w / a.shape[1]), order=3, mode='grid-wrap', grid_mode=True)[:h, :w]; tot += amp; amp *= pers
    out /= tot; return (out - out.min()) / (out.max() - out.min() + 1e-9)

def height_to_normal(hm, strength=3.0):
    dx = (np.roll(hm, -1, 1) - np.roll(hm, 1, 1)) * strength; dy = (np.roll(hm, -1, 0) - np.roll(hm, 1, 0)) * strength
    nx, ny, nz = -dx, -dy, np.ones_like(hm); l = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    return np.clip(np.stack([nx / l, ny / l, nz / l], -1) * 127.5 + 127.5, 0, 255).astype(np.uint8)

def save(name, arr):
    a = np.asarray(arr)
    if a.dtype != np.uint8: a = np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(a).save(D + name)

def ashlar(S, nrows, bw_range, seed, base, warm=0.0, mortar=0.045, bevel=0.022, wear=1.0):
    """dressed-stone masonry: albedo (S,S,3), height (S,S), block id, edge distance (px)"""
    rng = np.random.default_rng(seed); hs = rng.uniform(0.75, 1.3, nrows); hs = np.cumsum(hs / hs.sum()) * S; ys = np.concatenate([[0], np.round(hs).astype(int)]); ys[-1] = S
    bid = np.zeros((S, S), np.int32); ed = np.zeros((S, S), np.float32); tone = np.zeros((S, S, 3), np.float32); tilt = np.zeros((S, S), np.float32); k = 0
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32); hgt_off = np.zeros((S, S), np.float32)
    for r in range(nrows):
        y0, y1 = ys[r], ys[r + 1]
        if y1 <= y0: continue
        nb = int(rng.integers(bw_range[0], bw_range[1] + 1)); ws = rng.uniform(0.7, 1.35, nb); xs = np.round(np.cumsum(ws / ws.sum()) * S).astype(int); xs = np.concatenate([[0], xs]); xs[-1] = S
        for b in range(nb):
            x0, x1 = xs[b], xs[b + 1]
            if x1 <= x0: continue
            sl = (slice(y0, y1), slice(x0, x1)); bid[sl] = k
            ly, lx = yy[sl] - y0, xx[sl] - x0; ed[sl] = np.minimum(np.minimum(ly, y1 - 1 - yy[sl]), np.minimum(lx, x1 - 1 - xx[sl]))
            v = rng.normal(0, 0.11); hue = rng.normal(0, 1) * 0.045 + warm; c = np.array(base) * (1 + v) * (1 + np.array([hue, hue * 0.25, -hue * 0.8]))
            tone[sl] = c; tilt[sl] = (lx / max(x1 - x0, 1) - 0.5) * rng.normal(0, 0.07) + (ly / max(y1 - y0, 1) - 0.5) * rng.normal(0, 0.08)
            hgt_off[sl] = rng.uniform(-0.35, 0.35); k += 1
    n1 = fbm(S, 6, 6, 5, seed + 1); n2 = fbm(S, 24, 24, 4, seed + 2); n3 = fbm(S, 96, 96, 3, seed + 3)
    edj = ed + (n2 - 0.5) * 16 * wear + (n3 - 0.5) * 6
    bv = max(2.0, bevel * S); mw = max(1.5, mortar * S * 0.5)
    hb = ss(0, bv, edj); hmap = hb * 0.7 + hgt_off * 0.2 + (n2 - 0.5) * 0.18 + (n3 - 0.5) * 0.10
    hmap = np.where(edj < mw, -0.6, hmap)
    col = tone * (1 + tilt[..., None]) * (0.85 + 0.3 * n1[..., None])
    st = ss(0.52, 0.85, fbm(S, 3, 70, 4, seed + 4, 0.6)); col *= (1 - 0.42 * st)[..., None] * np.array([1.0, 1.0, 1.02])      # rain streaks
    soot = ss(0.55, 0.9, fbm(S, 8, 8, 5, seed + 5)); col *= (1 - 0.30 * soot)[..., None]
    lich = ss(0.64, 0.8, fbm(S, 14, 14, 5, seed + 6)) * ss(0.2, 0.9, 1 - hb); col = col * (1 - 0.4 * lich[..., None]) + 0.4 * lich[..., None] * np.array([0.19, 0.23, 0.10])
    col *= (1 + 0.10 * (hb - 0.5))[..., None] + 0.12 * (n3[..., None] - 0.5)
    col *= (1 + 0.28 * np.clip(hmap - 0.6, 0, 1))[..., None]
    col = np.where((edj < mw)[..., None], np.array([0.045, 0.042, 0.055]) * (0.8 + 0.4 * n3[..., None]), col)
    return np.clip(col, 0, 1), hmap, bid, ed

def stone_wall():
    S = 2048; col, h, _, _ = ashlar(S, 9, (3, 5), 11, (0.42, 0.41, 0.49), mortar=0.007, bevel=0.012, wear=0.3)
    save('gothic_stone_wall_diff.png', col); save('gothic_stone_wall_norm.png', height_to_normal(h, 5.5))

def lancet_mask(wx, wy, hw, hs, rise):
    """metres relative to window centre-line / sill; straight jambs + pointed (ogive) head"""
    t = np.clip(np.abs(wx) / hw, 0, 1); top = hs + rise * np.sqrt(np.clip(1 - t ** 1.6, 0, 1))
    return (np.abs(wx) < hw) & (wy > 0) & (wy < top)

def facade_tower():
    """tower skin: 14 m x 14 m tile with courses, string bands, recessed lancets (lit/unlit), moulded frames"""
    S = 2048; m = S / 14.0; col, h, bid, ed = ashlar(S, 24, (11, 15), 21, (0.40, 0.39, 0.47), warm=0.01, bevel=0.007, mortar=0.0035, wear=0.25)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32); X = xx / m; Y = (S - 1 - yy) / m
    emis = np.zeros((S, S, 3), np.float32); rng = np.random.default_rng(5)
    hw, hsr, rise = 0.75, 2.6, 1.3; frame = 0.22
    for cx in (3.5, 10.5):
        for k, y0 in enumerate((1.0, 5.0, 9.0)):
            lit = rng.random() < 0.88; wx = X - cx; wy = Y - y0
            win = lancet_mask(wx, wy, hw, hsr, rise); fr = lancet_mask(wx, wy + frame, hw + frame, hsr + frame * 0.3, rise + 0.1) & ~win
            h = np.where(fr, 0.95, h); col = np.where(fr[..., None], col * 1.25 + 0.03, col); h = np.where(win, -0.9, h)
            sill = (np.abs(wx) < hw + 0.35) & (wy > -0.28) & (wy <= -0.02); h = np.where(sill, 0.9, h); col = np.where(sill[..., None], col * 1.2, col)
            ty = np.clip(wy / (hsr + rise), 0, 1)
            if lit:
                warm = np.array([1.0, 0.56, 0.20]); core = np.array([1.0, 0.82, 0.52]); g = (0.55 + 0.55 * np.exp(-((wx / hw) ** 2) * 1.5) * (1 - 0.55 * ty))[..., None]
                glass = (warm * (1 - 0.5 * (1 - ty))[..., None] + core * 0.45 * (np.exp(-((wy - 0.8) / 1.3) ** 2))[..., None]) * g * (0.85 + 0.3 * fbm(S, 40, 40, 2, 9 + k)[..., None])
                bars = (np.abs(wx) < 0.045) | (np.abs(wy - hsr * 0.55) < 0.04) | (np.abs(wy - hsr * 0.2) < 0.03); glass = np.where(bars[..., None], 0.05, glass)
                emis = np.where(win[..., None], glass, emis); col = np.where(win[..., None], np.array([0.10, 0.07, 0.05]), col)
            else:
                col = np.where(win[..., None], np.array([0.025, 0.035, 0.07]) * (0.6 + 0.8 * ty[..., None]), col)
    for yb in (0.15, 7.15):
        band = np.abs(Y - yb) < 0.2; h = np.where(band, 0.85 + 0.2 * np.cos((Y - yb) / 0.2 * 1.57), h); col = np.where(band[..., None], col * 1.15, col)
    save('palace_facade_diff.png', col); save('palace_facade_norm.png', height_to_normal(h, 5.0)); save('palace_facade_emis.png', np.clip(emis, 0, 1.0))

def rose_window():
    S = 1536; yy, xx = np.mgrid[0:S, 0:S].astype(np.float32); c0 = (S - 1) / 2; dx = (xx - c0) / (S / 2); dy = (yy - c0) / (S / 2); r = np.hypot(dx, dy); th = (np.arctan2(dy, dx) + np.pi / 2) % (2 * np.pi)
    def sect(n): q = th / (2 * np.pi / n); return np.floor(q).astype(np.int64), (q % 1.0) - 0.5
    s12, f12 = sect(12); s24, f24 = sect(24)
    pet = (r > 0.17) & (r < 0.52); fw = 0.46 * np.sin(np.pi * np.clip((r - 0.17) / 0.35, 0, 1)) ** 0.8; inpet = pet & (np.abs(f12) < fw)
    cell = np.full((S, S), -1, np.int64)
    cell = np.where(r < 0.10, 1, cell); cell = np.where((r >= 0.10) & (r < 0.17), 50 + s12 % 2, cell)
    cell = np.where(inpet, 100 + s12 * 3 + (r > 0.35), cell); cell = np.where(pet & ~inpet, 200 + s12, cell)
    cell = np.where((r >= 0.52) & (r < 0.72), 300 + s24 * 2 + (np.abs(f24) < 0.14), cell)
    cell = np.where((r >= 0.74) & (r < 0.93), 500 + s12 * 4 + (r > 0.84) + 2 * (np.abs(f12) < 0.18), cell)
    edge = (cell != np.roll(cell, 1, 0)) | (cell != np.roll(cell, 1, 1)) | (cell != np.roll(cell, -1, 0)) | (cell != np.roll(cell, -1, 1)); lead = binary_dilation(edge, iterations=3)
    stone = (np.abs(r - 0.52) < 0.018) | (np.abs(r - 0.73) < 0.02) | (np.abs(r - 0.165) < 0.014) | (r > 0.935) | ((np.abs(f12) * r * 0.5236 < 0.0065) & (r > 0.1) & (r < 0.52)) | (r < 0.012)
    pal = np.array([[0.75, 0.05, 0.10], [0.08, 0.20, 0.70], [1.0, 0.68, 0.16], [0.45, 0.10, 0.62], [0.05, 0.50, 0.40], [0.95, 0.35, 0.10], [0.18, 0.42, 0.85], [0.92, 0.80, 0.45]])
    hsh = (np.abs(cell * 2654435761) % 1000003) / 1000003.0; idx = (np.floor(hsh * 8).astype(int)) % 8; par = (s12 % 2)
    idx = np.where((cell >= 100) & (cell < 200), np.where(r > 0.35, 3 + par * 2, par), idx); idx = np.where((cell >= 200) & (cell < 300), np.where(par == 0, 2, 7), idx)
    idx = np.where((cell >= 300) & (cell < 500), np.where((s24 % 2) == 0, 6, 0), idx); idx = np.where((cell >= 300) & (cell < 500) & (np.abs(f24) < 0.14), 2, idx)
    idx = np.where(cell == 1, 2, idx); idx = np.where((cell >= 50) & (cell < 60), par, idx)
    n = fbm(S, 12, 12, 5, 8); n2 = fbm(S, 60, 60, 3, 9)
    glass = pal[idx] * (0.55 + 0.9 * n[..., None]) * (0.85 + 0.3 * n2[..., None]) * (1.15 - 0.5 * r)[..., None]
    stone_col = np.array([0.30, 0.29, 0.34]) * (0.8 + 0.5 * fbm(S, 40, 40, 3, 10)[..., None])
    diff = np.where(lead[..., None], 0.03, np.where(stone[..., None], stone_col, glass * 0.55)); emis = np.where((lead | stone)[..., None], 0.0, glass * 1.05)
    save('stained_glass_rose_diff.png', diff); save('stained_glass_rose_emis.png', np.clip(emis, 0, 1.3) / 1.3)

def lancet_glass():
    """tall leaded lancet panel (u across, v down): quarry diamonds, ruby/cobalt medallions, cobalt border, tracery oculus"""
    H, Wd = 1536, 768; yy, xx = np.mgrid[0:H, 0:Wd].astype(np.float32); u = xx / Wd; v = yy / H
    cs = 38.0; a = (xx + yy * 0.5) / cs; b = (xx - yy * 0.5) / cs; cid = np.floor(a).astype(np.int64) * 977 + np.floor(b).astype(np.int64) * 211
    fu = np.abs(a - np.floor(a) - 0.5); fv = np.abs(b - np.floor(b) - 0.5); lead = np.minimum(0.5 - fu, 0.5 - fv) < 0.045
    hsh = (np.abs(cid * 7919) % 1000) / 1000.0
    amber = np.array([1.0, 0.66, 0.24]); pale = np.array([1.0, 0.86, 0.55]); t = ss(0.1, 0.9, v)[..., None]
    glass = (pale * (1 - t) + amber * t) * (0.62 + 0.55 * hsh[..., None])
    bd = np.minimum(u, 1 - u) < 0.085; glass = np.where(bd[..., None], np.array([0.10, 0.22, 0.80]) * (0.7 + 0.5 * hsh[..., None]), glass)
    for vy, rad, c1, c2 in ((0.56, 0.15, (0.85, 0.06, 0.10), (0.12, 0.25, 0.85)), (0.855, 0.15, (0.12, 0.25, 0.85), (0.85, 0.06, 0.10))):
        d = np.hypot((u - 0.5) * Wd, (v - vy) * H) / (Wd * rad * 2); quat = d < 1.0; inner = d < 0.55
        glass = np.where(quat[..., None], np.array(c1) * (0.65 + 0.5 * hsh[..., None]), glass); glass = np.where(inner[..., None], np.array(c2) * (0.7 + 0.5 * hsh[..., None]), glass)
        lead = lead | (np.abs(d - 1.0) < 0.03) | (np.abs(d - 0.55) < 0.03)
    d = np.hypot((u - 0.5) * Wd, (v - 0.28) * H) / (Wd * 0.17); oc = d < 1.0
    glass = np.where(oc[..., None], np.array([0.60, 0.10, 0.75]) * (0.6 + 0.6 * hsh[..., None]) + 0.25 * np.array([1, 0.5, 0.1]) * (d < 0.4)[..., None], glass); lead = lead | (np.abs(d - 1.0) < 0.04) | (np.abs(d - 0.4) < 0.04)
    stone = (np.abs(v - 0.415) < 0.006) | (np.abs(v - 0.705) < 0.006)
    glass = glass * (0.9 + 0.25 * fbm(1, 8, 4, 4, 21, shape=(H, Wd))[..., None])
    diff = np.where(lead[..., None], 0.03, glass * 0.5); diff = np.where(stone[..., None], np.array([0.3, 0.29, 0.34]), diff)
    emis = np.where((lead | stone)[..., None], 0.02, np.clip(glass, 0, 1.2) / 1.2)
    save('lancet_glass_diff.png', diff); save('lancet_glass_emis.png', emis)

def grass():
    S = 2048; rng = np.random.default_rng(31); n1 = fbm(S, 5, 5, 6, 2); n2 = fbm(S, 22, 22, 4, 3)
    cA = np.array([0.045, 0.10, 0.045]); cB = np.array([0.18, 0.28, 0.07]); cC = np.array([0.27, 0.27, 0.09])
    base = cA * (1 - n1[..., None]) + cB * n1[..., None]; base = base * (1 - 0.4 * ss(0.6, 0.9, n2)[..., None]) + cC * 0.25 * ss(0.7, 1.0, n1)[..., None]
    im = Image.fromarray(np.clip(base * 255, 0, 255).astype(np.uint8)); dr = ImageDraw.Draw(im)
    for k in range(190000):
        x = int(rng.integers(0, S)); y = int(rng.integers(0, S)); L = int(rng.integers(7, 26)); a = rng.normal(-1.57, 0.35); bendv = rng.normal(0, 0.25)
        t = n1[y, x]; g = np.array([0.08 + 0.18 * t, 0.17 + 0.30 * t, 0.05 + 0.07 * t]) * rng.uniform(0.55, 1.35)
        if rng.random() < 0.1: g = g * np.array([1.3, 1.1, 0.5])
        x2 = x + L * np.cos(a + bendv); y2 = y + L * np.sin(a + bendv); c = tuple(int(255 * min(1, q)) for q in g); wdt = int(rng.integers(1, 3))
        for ox in (-S, 0, S):
            for oy in (-S, 0, S):
                if -40 < x + ox < S + 40 and -40 < y + oy < S + 40: dr.line([(x + ox, y + oy), (x2 + ox, y2 + oy)], fill=c, width=wdt)
    for k in range(1400):
        x = int(rng.integers(0, S)); y = int(rng.integers(0, S)); c = [(215, 205, 245), (240, 235, 215), (190, 150, 235)][k % 3]; dr.ellipse([x, y, x + 3, y + 3], fill=c)
    save('grass_diff.png', np.asarray(im))

if __name__ == '__main__':
    os.makedirs(D, exist_ok=True)
    todo = sys.argv[1:] or ['stone', 'facade', 'rose', 'lancet', 'grass']
    for k in todo:
        {'stone': stone_wall, 'facade': facade_tower, 'rose': rose_window, 'lancet': lancet_glass, 'grass': grass}[k](); print('done', k, flush=True)
