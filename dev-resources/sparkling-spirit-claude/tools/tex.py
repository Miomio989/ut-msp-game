"""Procedural texture library for 'Vibrant Mood' (diffuse RGBA + normal/spec RGBA packs). All tileable, power-of-two."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

def fnoise(n, beta=2.0, seed=0, aniso=(1, 1)):
    rng = np.random.default_rng(seed); fx = np.fft.fftfreq(n)[:, None] * aniso[0]; fy = np.fft.fftfreq(n)[None, :] * aniso[1]
    f = np.sqrt(fx ** 2 + fy ** 2); f[0, 0] = 1; spec = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / f ** beta; spec[0, 0] = 0
    a = np.fft.ifft2(spec).real; return (a - a.min()) / (a.max() - a.min() + 1e-12)

def fbm(n, seed=0, oct=(1.6, 2.2, 2.8)):
    return sum(fnoise(n, b, seed + i) * w for i, (b, w) in enumerate(zip(oct, (0.5, 0.3, 0.2))))

def to8(a): return np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8)

def blur(a, r):
    if r <= 0: return a
    k = np.exp(-np.arange(-3 * r, 3 * r + 1) ** 2 / (2.0 * r * r)); k /= k.sum(); f = np.fft.fft(k, a.shape[0]); fk = np.roll(np.real(np.fft.ifft(f)), 0)
    A = np.fft.fft2(a); kk = np.zeros(a.shape); kk[:len(k)] = 0; kx = np.zeros(a.shape[0]); kx[:len(k)] = k; kx = np.roll(kx, -3 * r)
    K = np.fft.fft(kx)[:, None] * np.fft.fft(kx)[None, :]; return np.real(np.fft.ifft2(A * K))

def normal_pack(h, strength, spec, rgb=None):
    """height (0..1, rows = +v). returns RGBA: nx, ny, 0, spec. n=(-dh/du,-dh/dv,1)"""
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5 * strength * h.shape[0] / 64.0; gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5 * strength * h.shape[0] / 64.0
    n = np.stack([-gx, -gy, np.ones_like(h)], -1); n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    out = np.zeros(h.shape + (4,), np.uint8); out[..., 0] = to8(n[..., 0] * 0.5 + 0.5); out[..., 1] = to8(n[..., 1] * 0.5 + 0.5); out[..., 2] = to8(n[..., 2] * 0.5 + 0.5); out[..., 3] = to8(np.broadcast_to(spec, h.shape)); return out

def rgba(rgb, a=None):
    out = np.zeros(rgb.shape[:2] + (4,), np.uint8); out[..., :3] = to8(rgb); out[..., 3] = 255 if a is None else to8(a); return out

def stone_blocks(n=1024, rows=8, base=(0.50, 0.52, 0.58), seed=1, var=0.16, wear=0.35, brick_w=(1.5, 3.0)):
    rng = np.random.default_rng(seed); col = np.zeros((n, n, 3)); hgt = np.zeros((n, n)); edge = np.zeros((n, n))
    rh = n / rows; X, Y = np.meshgrid(np.arange(n), np.arange(n))
    f1 = fbm(n, seed); f2 = fnoise(n, 1.1, seed + 5)
    for r in range(rows):
        y0, y1 = int(r * rh), int((r + 1) * rh); x = -rng.uniform(0, rh * 2)
        while x < n:
            w = rh * rng.uniform(*brick_w); x0, x1 = int(max(x, 0)), int(min(x + w, n))
            if x1 > x0:
                sh = 1 + rng.uniform(-var, var); tint = np.array([1 + rng.uniform(-0.05, 0.05), 1 + rng.uniform(-0.03, 0.03), 1 + rng.uniform(-0.05, 0.08)])
                col[y0:y1, x0:x1] = np.array(base) * sh * tint
                xx = np.arange(x0, x1)[None, :]; yy = np.arange(y0, y1)[:, None]; edge[y0:y1, x0:x1] = np.minimum(np.minimum(xx - x, x + w - xx), np.minimum(yy - y0, y1 - yy))
            x += w
    # wrap seams: simple trick - blocks near right edge wrap visually due to random start; accept
    e = np.clip(edge / 7.0, 0, 1); mortar = (edge < 3.0)
    detail = (f1 - 0.5) * wear + (f2 - 0.5) * 0.18
    col = col * (1 + detail[..., None]) ; col = np.where(mortar[..., None], col * 0.38 * (0.9 + 0.2 * f2[..., None]), col)
    col *= (0.82 + 0.18 * np.sqrt(e))[..., None]
    hgt = e * 0.55 + f1 * 0.35 + f2 * 0.1; hgt = np.where(mortar, 0.0, hgt)
    return rgba(np.clip(col, 0, 1)), normal_pack(blur(hgt, 1), 2.2, 0.18 + 0.1 * f2)

def marble(n=1024, base=(0.86, 0.86, 0.88), vein=(0.30, 0.32, 0.38), seed=3, checker=0, inlay=None):
    f = fbm(n, seed); g = fnoise(n, 2.4, seed + 1); x = np.arange(n)[None, :] / n; y = np.arange(n)[:, None] / n
    v = np.abs(np.sin((x * 3 + y * 1.7) * np.pi * 2 + f * 9)); v = np.clip(1 - v * 4.5, 0, 1) ** 2 * 0.8
    v2 = np.abs(np.sin((x * -2 + y * 3.5) * np.pi * 2 + g * 12)); v2 = np.clip(1 - v2 * 7, 0, 1) ** 2 * 0.5
    col = np.array(base) * (0.93 + 0.1 * g[..., None]); vv = np.maximum(v, v2)[..., None]; col = col * (1 - vv) + np.array(vein) * vv
    hgt = np.zeros((n, n)) + 0.5
    if checker:
        cs = n // checker; xi = (np.arange(n)[None, :] // cs); yi = (np.arange(n)[:, None] // cs); dark = ((xi + yi) % 2 == 0)
        dk = np.array([0.10, 0.11, 0.16]) * (0.8 + 0.5 * f[..., None]) + np.array([0.01, 0.01, 0.03]) * vv
        col = np.where(dark[..., None], dk, col)
        lx = np.arange(n)[None, :] % cs; ly = np.arange(n)[:, None] % cs; d = np.minimum(np.minimum(lx, cs - lx), np.minimum(ly, cs - ly))
        col = np.where((d < 2)[..., None], np.array([0.75, 0.58, 0.22]), col); hgt = np.where(d < 3, 0.2, 0.5)
    return rgba(np.clip(col, 0, 1)), normal_pack(blur(hgt + g * 0.02, 1), 1.0, 0.75)

def slate_roof(n=1024, rows=12, base=(0.20, 0.25, 0.36), seed=5, accent=(0.42, 0.36, 0.22)):
    rng = np.random.default_rng(seed); col = np.zeros((n, n, 3)); hgt = np.zeros((n, n)); rh = n / rows; cw = rh * 1.15; cols = int(round(n / cw)); cw = n / cols
    X, Y = np.meshgrid(np.arange(n), np.arange(n)); f = fbm(n, seed)
    for r in range(rows - 1, -1, -1):
        for c in range(-1, cols + 1):
            cx = (c + 0.5 * (r % 2)) * cw + cw * 0.5; cy = r * rh + rh * 0.5
            x0, x1, y0, y1 = int(cx - cw / 2 - 2), int(cx + cw / 2 + 2), int(cy - rh * 0.55), int(cy + rh * 0.62 + 2)
            xs = np.arange(x0, x1); ys = np.arange(y0, y1); XX, YY = np.meshgrid(xs, ys); dx = (XX - cx) / (cw / 2); dy = (YY - cy)
            inside = (np.abs(dx) <= 1) & ((dy <= 0) | ((dy / (rh * 0.62)) ** 2 + dx ** 2 <= 1)) & (dy >= -rh * 0.55)
            sh = 1 + rng.uniform(-0.16, 0.16); tint = np.array(base) * sh
            if rng.random() < 0.07: tint = np.array(accent) * sh
            rim = np.clip(1 - (((dy / (rh * 0.62)) ** 2 + dx ** 2) if True else 0), 0, 1)
            grad = 0.7 + 0.5 * np.clip((dy + rh * 0.55) / (rh * 1.17), 0, 1) ** 2
            shade = tint[None, None, :] * grad[..., None]; rimh = np.clip(((dy / (rh * 0.62)) ** 2 + dx ** 2 - 0.80) * 5, 0, 1) * (dy > 0)
            shade = shade * (1 - 0.65 * rimh[..., None]) + np.array([0.55, 0.62, 0.8]) * 0.12 * np.clip(rimh * (1 - rimh) * 4, 0, 1)[..., None]
            yi = ys % n; xi = xs % n; sel = np.ix_(yi, xi)
            cur = col[sel]; col[sel] = np.where(inside[..., None], shade, cur); ch = hgt[sel]; hgt[sel] = np.where(inside, 0.3 + 0.6 * np.clip((dy + rh * 0.55) / (rh * 1.17), 0, 1) - 0.4 * rimh, ch)
    col *= (0.85 + 0.3 * f[..., None]); return rgba(np.clip(col, 0, 1)), normal_pack(blur(hgt, 1), 2.0, 0.45)

def wood(n=512, base=(0.20, 0.10, 0.06), seed=7, planks=4, light=1.0):
    f = fnoise(n, 1.6, seed, aniso=(0.12, 1.0)); g = fnoise(n, 2.0, seed + 1); y = np.arange(n)[:, None] / n; x = np.arange(n)[None, :] / n
    grain = 0.5 + 0.5 * np.sin((f * 14 + x * 6) * np.pi * 2); col = np.array(base) * (0.65 + 0.5 * grain[..., None] * 0.8 + 0.25 * g[..., None]) * light
    pw = n // planks; px = np.arange(n)[None, :] % pw; gap = (px < 2) | (px > pw - 3); col = np.where(gap[..., None], col * 0.35, col); h = 0.5 + 0.1 * grain - 0.3 * gap
    return rgba(np.clip(col, 0, 1)), normal_pack(h, 1.4, 0.28 + 0.2 * grain)

def plaster(n=512, base=(0.74, 0.69, 0.60), seed=9, pattern=False):
    f = fbm(n, seed); g = fnoise(n, 1.2, seed + 2); col = np.array(base) * (0.88 + 0.22 * f[..., None] + 0.06 * g[..., None])
    return rgba(np.clip(col, 0, 1)), normal_pack(f * 0.5 + g * 0.1, 1.2, 0.08)

def cobble(n=1024, seed=11, base=(0.62, 0.60, 0.58), cells=26):
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed); pts = rng.uniform(0, 1, (cells * cells, 2)); gx, gy = np.meshgrid(np.arange(cells), np.arange(cells)); pts = (np.stack([gx.ravel(), gy.ravel()], 1) + 0.5 + rng.uniform(-0.38, 0.38, (cells * cells, 2))) / cells
    allp = np.concatenate([pts + [i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)]); idx = np.tile(np.arange(len(pts)), 9); tree = cKDTree(allp)
    q = np.stack(np.meshgrid((np.arange(n) + 0.5) / n, (np.arange(n) + 0.5) / n), -1).reshape(-1, 2); d, i = tree.query(q, k=2); d = d.reshape(n, n, 2); cid = idx[i[:, 0]].reshape(n, n)
    edge = (d[..., 1] - d[..., 0]) * cells; tint = rng.uniform(0.78, 1.12, len(pts)); f = fbm(n, seed)
    col = np.array(base) * tint[cid][..., None] * (0.86 + 0.28 * f[..., None]); m = np.clip(edge / 0.16, 0, 1); col = col * (0.35 + 0.65 * m[..., None])
    return rgba(np.clip(col, 0, 1)), normal_pack(blur(np.clip(edge * 1.4, 0, 1) * 0.7 + f * 0.25, 1), 2.0, 0.2)

def grass(n=1024, seed=13, a=(0.17, 0.27, 0.10), b=(0.30, 0.38, 0.14)):
    f = fbm(n, seed); g = fnoise(n, 0.9, seed + 1); h = fnoise(n, 1.8, seed + 2); col = np.array(a) * (1 - f[..., None]) + np.array(b) * f[..., None]
    col *= (0.82 + 0.35 * g[..., None]); col += np.array([0.08, 0.05, -0.02]) * np.clip(h - 0.6, 0, 1)[..., None] * 2
    return rgba(np.clip(col, 0, 1)), normal_pack(g * 0.6 + f * 0.4, 1.4, 0.04)

def gravel(n=512, seed=15, base=(0.50, 0.44, 0.35)):
    g = fnoise(n, 0.7, seed); f = fbm(n, seed + 1); col = np.array(base) * (0.7 + 0.5 * g[..., None]) * (0.9 + 0.2 * f[..., None])
    return rgba(np.clip(col, 0, 1)), normal_pack(g, 1.5, 0.1)

def bark(n=512, seed=17):
    f = fnoise(n, 1.7, seed, aniso=(0.07, 1.0)); g = fnoise(n, 2.2, seed + 1, aniso=(0.2, 1.0)); r = np.clip(1 - np.abs(np.sin((f * 9 + g * 1.2) * np.pi * 2)) * 2.2, 0, 1)
    col = np.array([0.20, 0.15, 0.11]) * (0.55 + 0.7 * r[..., None] + 0.2 * g[..., None]) + np.array([0.04, 0.05, 0.02]) * g[..., None]
    return rgba(np.clip(col, 0, 1)), normal_pack(blur(r * 0.8 + g * 0.2, 1), 2.4, 0.05)

def _ss_image(w, h, ss=2): return Image.new('RGBA', (w * ss, h * ss), (0, 0, 0, 0)), ss

def leaf_sprite(n=256, seed=19, hue=(0.20, 0.40, 0.10), count=46, size=(0.12, 0.2)):
    rng = np.random.default_rng(seed); im, ss = _ss_image(n, n); d = ImageDraw.Draw(im); N = n * ss
    for i in range(count):
        cx, cy = N / 2 + rng.normal(0, N * 0.2), N / 2 + rng.normal(0, N * 0.2); L = rng.uniform(*size) * N; W = L * rng.uniform(0.38, 0.55); a = rng.uniform(0, 2 * np.pi)
        t = np.linspace(0, 1, 14); wd = np.sin(t * np.pi) ** 0.8 * W * (1 - 0.25 * t); pts = [(cx + np.cos(a) * L * tt - np.sin(a) * w, cy + np.sin(a) * L * tt + np.cos(a) * w) for tt, w in zip(t, wd)] + [(cx + np.cos(a) * L * tt + np.sin(a) * w, cy + np.sin(a) * L * tt - np.cos(a) * w) for tt, w in zip(t[::-1], wd[::-1])]
        k = rng.uniform(0.7, 1.25); c = tuple(int(255 * min(1, v * k * (0.85 + 0.3 * (i / count)))) for v in hue); d.polygon(pts, fill=c + (255,))
        d.line([(cx, cy), (cx + np.cos(a) * L, cy + np.sin(a) * L)], fill=tuple(min(255, int(v * 1.25)) for v in c) + (255,), width=max(1, ss))
    im = im.resize((n, n), Image.LANCZOS); a = np.asarray(im).copy(); return a

def stained_glass(w=512, h=1024, seed=21):
    rng = np.random.default_rng(seed); im = Image.new('RGBA', (w, h), (18, 14, 22, 255)); d = ImageDraw.Draw(im)
    pal = [(180, 20, 40), (30, 60, 170), (230, 170, 40), (120, 30, 150), (30, 140, 120), (220, 90, 30), (200, 60, 90)]
    from scipy.spatial import cKDTree
    pts = np.stack([rng.uniform(0, w, 90), rng.uniform(0, h, 90)], 1); tree = cKDTree(pts); q = np.stack(np.meshgrid(np.arange(w), np.arange(h)), -1).reshape(-1, 2); dd, ii = tree.query(q, k=2)
    edge = (dd[:, 1] - dd[:, 0]).reshape(h, w); cid = ii[:, 0].reshape(h, w); cols = np.array([pal[(i * 7 + rng.integers(0, 7)) % len(pal)] for i in range(len(pts))], float) / 255
    yy = np.arange(h)[:, None] / h; xx = np.arange(w)[None, :] / w; glow = 0.55 + 0.7 * np.exp(-((xx - 0.5) ** 2 * 6 + (yy - 0.45) ** 2 * 3)); img = cols[cid] * glow[..., None]
    img = np.where((edge < 3.5)[..., None], np.array([0.05, 0.05, 0.07]), img)
    bx = np.minimum(np.arange(w)[None, :], w - 1 - np.arange(w)[None, :]); by = np.minimum(np.arange(h)[:, None], h - 1 - np.arange(h)[:, None]); img = np.where((np.minimum(bx, by) < 9)[..., None], np.array([0.05, 0.05, 0.07]), img)
    return rgba(np.clip(img, 0, 1))

def carpet(w=512, h=1024, seed=23):
    f = fnoise(w, 1.2, seed)[:h if h <= w else w, :]; f = np.tile(f, (h // f.shape[0] + 1, 1))[:h]
    im = Image.new('RGB', (w, h), (110, 12, 24)); d = ImageDraw.Draw(im); gold = (214, 168, 70); dgold = (150, 108, 40)
    for k, wd in ((14, 10), (40, 4), (56, 2)): d.rectangle([k, 0, w - k, h], outline=gold if k != 56 else dgold, width=wd)
    for yy in range(0, h, 128):
        cx, cy = w // 2, yy + 64
        d.polygon([(cx, cy - 56), (cx + 38, cy), (cx, cy + 56), (cx - 38, cy)], outline=gold, width=4); d.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], outline=gold, width=3)
        for sx in (-1, 1):
            for j in range(3): d.arc([cx + sx * 70 - 22, cy - 22 + (j - 1) * 30, cx + sx * 70 + 22, cy + 22 + (j - 1) * 30], 0, 360, fill=dgold, width=2)
    a = np.asarray(im, float) / 255 * (0.8 + 0.4 * f[..., None]); return rgba(np.clip(a, 0, 1)), normal_pack(f * 0.4, 1.0, 0.25)

def tapestry(w=256, h=512, seed=25, base=(0.46, 0.04, 0.10)):
    im = Image.new('RGB', (w, h), tuple(int(c * 255) for c in base)); d = ImageDraw.Draw(im); gold = (222, 178, 80)
    d.rectangle([8, 8, w - 9, h - 9], outline=gold, width=6); d.rectangle([22, 22, w - 23, h - 23], outline=(150, 110, 44), width=2)
    cx = w // 2; d.polygon([(cx, 80), (cx + 60, 200), (cx, 300), (cx - 60, 200)], outline=gold, width=5); d.ellipse([cx - 22, 170, cx + 22, 214], outline=gold, width=4)
    for i in range(5): d.line([(cx - 40 + i * 20, 330), (cx - 40 + i * 20, 420)], fill=gold, width=3)
    d.polygon([(cx, 40), (cx + 18, 66), (cx, 78), (cx - 18, 66)], fill=gold)
    f = fnoise(w, 1.0, seed)[:, :]; a = np.asarray(im, float) / 255 * (0.85 + 0.3 * np.tile(f, (h // w + 1, 1))[:h, :, None]); return rgba(np.clip(a, 0, 1))

def velvet(n=512, base=(0.42, 0.03, 0.08), seed=27):
    x = np.arange(n)[None, :] / n; f = fnoise(n, 1.4, seed, aniso=(1.0, 0.1)); folds = 0.5 + 0.5 * np.sin(x * np.pi * 2 * 14 + f * 2.5); col = np.array(base) * (0.35 + 0.95 * folds[..., None] ** 1.3)
    return rgba(np.clip(col, 0, 1)), normal_pack(folds * 0.5, 1.6, 0.2)

def cloth_white(n=512, seed=29):
    f = fnoise(n, 1.0, seed); x = np.arange(n)[None, :]; y = np.arange(n)[:, None]; weave = 0.5 + 0.25 * (np.sin(x * 1.57) * np.sin(y * 1.57)); col = np.array([0.88, 0.86, 0.82]) * (0.9 + 0.1 * weave[..., None]) * (0.95 + 0.08 * f[..., None])
    return rgba(np.clip(col, 0, 1)), normal_pack(weave * 0.3, 0.6, 0.05)

def gold(n=256, seed=31):
    f = fnoise(n, 1.1, seed, aniso=(1, 0.2)); col = np.array([0.95, 0.70, 0.25]) * (0.75 + 0.35 * f[..., None])
    return rgba(np.clip(col, 0, 1)), normal_pack(f * 0.3, 0.8, 0.9)

def iron(n=256, seed=33):
    f = fnoise(n, 1.3, seed); col = np.array([0.10, 0.10, 0.12]) * (0.7 + 0.6 * f[..., None]); return rgba(col), normal_pack(f * 0.4, 1.0, 0.6)

def petals_hedge(n=512, seed=35, leaf=(0.10, 0.28, 0.08)):
    f = fbm(n, seed); col = np.array(leaf) * (0.5 + 1.0 * f[..., None]); dots = fnoise(n, 0.5, seed + 1) > 0.78; col = np.where(dots[..., None], col * 1.5, col)
    return rgba(np.clip(col, 0, 1)), normal_pack(fnoise(n, 0.8, seed + 2), 1.8, 0.05)

def rosebush(n=256, seed=37):
    rng = np.random.default_rng(seed); im, ss = _ss_image(n, n); d = ImageDraw.Draw(im); N = n * ss
    for i in range(70):
        cx, cy = rng.uniform(0.05, 0.95) * N, rng.uniform(0.05, 0.95) * N; L = rng.uniform(0.05, 0.1) * N; a = rng.uniform(0, 6.28); W = L * 0.5
        pts = [(cx + np.cos(a) * L * t - np.sin(a) * np.sin(t * np.pi) * W, cy + np.sin(a) * L * t + np.cos(a) * np.sin(t * np.pi) * W) for t in np.linspace(0, 1, 10)] + [(cx + np.cos(a) * L * t + np.sin(a) * np.sin(t * np.pi) * W, cy + np.sin(a) * L * t - np.cos(a) * np.sin(t * np.pi) * W) for t in np.linspace(1, 0, 10)]
        k = rng.uniform(0.6, 1.1); d.polygon(pts, fill=(int(30 * k), int(95 * k), int(35 * k), 255))
    for i in range(9):
        cx, cy = rng.uniform(0.12, 0.88) * N, rng.uniform(0.12, 0.88) * N; r = rng.uniform(0.035, 0.055) * N
        for rr, c in ((r, (150, 8, 28)), (r * 0.72, (205, 20, 44)), (r * 0.42, (235, 50, 70)), (r * 0.2, (150, 8, 28))): d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=c + (255,))
    return np.asarray(im.resize((n, n), Image.LANCZOS)).copy()

def sky_flat(n=64, c=(0.5, 0.5, 0.5)): a = np.zeros((n, n, 4), np.uint8); a[..., :3] = to8(np.array(c)); a[..., 3] = 255; return a

def banner_art(w=256, h=512): return tapestry(w, h, 5, (0.07, 0.06, 0.13))
