"""
MBSE Painterly PBR Texture Studio for "Sparkling Spirit".
Generates high-resolution (1024x1024 & 2048x1024) painterly albedo, tangent-space normal,
roughness, and emissive maps combining vector/Bezier artwork (2x supersampled) with
domain-warped digital brush-stroke fields.
Inspired by Demon's Souls, Castlevania, DMC4, Bayonetta, FFXIII/XIV & MBSE studio portfolio.
"""
import os, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

TEX_DIR = "/tmp/sparkling_cache/textures"
os.makedirs(TEX_DIR, exist_ok=True)


# ---------- Fast Seamless Noise & Painterly Brush Fields ----------
def _tile_noise(w, h, freq_x, freq_y, seed=0):
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((freq_y, freq_x)).astype(np.float32)
    # Periodic bilinear/cubic smooth upsampling via FFT-free cosine interpolation
    y = np.linspace(0, freq_y, h, endpoint=False, dtype=np.float32)
    x = np.linspace(0, freq_x, w, endpoint=False, dtype=np.float32)
    yi = np.floor(y).astype(np.int32)
    xi = np.floor(x).astype(np.int32)
    yf = y - yi
    xf = x - xi
    # Quintic fade
    sy = yf * yf * yf * (yf * (yf * 6 - 15) + 10)
    sx = xf * xf * xf * (xf * (xf * 6 - 15) + 10)
    y0 = yi % freq_y; y1 = (yi + 1) % freq_y
    x0 = xi % freq_x; x1 = (xi + 1) % freq_x
    c00 = g[np.ix_(y0, x0)]
    c10 = g[np.ix_(y0, x1)]
    c01 = g[np.ix_(y1, x0)]
    c11 = g[np.ix_(y1, x1)]
    top = c00 * (1 - sx[None, :]) + c10 * sx[None, :]
    bot = c01 * (1 - sx[None, :]) + c11 * sx[None, :]
    return (top * (1 - sy[:, None]) + bot * sy[:, None]).astype(np.float32)


def fbm_tile(w, h, base_fx=4, base_fy=4, octaves=5, persistence=0.52, seed=1):
    out = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    tot = 0.0
    for o in range(octaves):
        fx = min(w // 2, max(2, base_fx * (1 << o)))
        fy = min(h // 2, max(2, base_fy * (1 << o)))
        out += amp * _tile_noise(w, h, fx, fy, seed + o * 97)
        tot += amp
        amp *= persistence
    out /= (tot + 1e-6)
    mn, mx = out.min(), out.max()
    return (out - mn) / (mx - mn + 1e-6)


def painterly_warp(w, h, base=6, seed=10):
    """Domain-warped painterly brush-stroke texture field (digital oil/watercolor pigment)."""
    wx = fbm_tile(w, h, base, base, 4, 0.55, seed + 11)
    wy = fbm_tile(w, h, base, base, 4, 0.55, seed + 29)
    src = fbm_tile(w, h, base * 2, base * 2, 5, 0.54, seed + 53)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sx = (xx + (wx - 0.5) * w * 0.065) % w
    sy = (yy + (wy - 0.5) * h * 0.065) % h
    return src[sy.astype(np.int32) % h, sx.astype(np.int32) % w]


def height_to_normal(height, strength=3.0):
    """Sobel heightmap -> tangent-space normal map RGB uint8."""
    h = height.astype(np.float32)
    gx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5
    gy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5
    # Add diagonal Sobel richness
    gx = 0.65 * gx + 0.175 * (np.roll(np.roll(h, -1, 0), -1, 1) - np.roll(np.roll(h, -1, 0), 1, 1)
                             + np.roll(np.roll(h, 1, 0), -1, 1) - np.roll(np.roll(h, 1, 0), 1, 1))
    gy = 0.65 * gy + 0.175 * (np.roll(np.roll(h, -1, 0), -1, 1) - np.roll(np.roll(h, 1, 0), -1, 1)
                             + np.roll(np.roll(h, -1, 0), 1, 1) - np.roll(np.roll(h, 1, 0), 1, 1))
    nx = -gx * strength
    ny = -gy * strength
    nz = np.ones_like(h)
    ln = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    rgb = np.stack([(nx / ln) * 0.5 + 0.5, (ny / ln) * 0.5 + 0.5, (nz / ln) * 0.5 + 0.5], axis=-1)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def save_rgb(name, arr):
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").save(os.path.join(TEX_DIR, name))


def save_rgba(name, arr):
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA").save(os.path.join(TEX_DIR, name))


def save_gray(name, arr):
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "L").save(os.path.join(TEX_DIR, name))


# ---------- 1. Weathered Dark Gothic Basalt Ashlar Stone ----------
def gen_obsidian_ashlar(sz=512):
    paint = painterly_warp(sz, sz, 5, seed=101)
    grain = fbm_tile(sz, sz, 16, 16, 4, 0.58, seed=102)
    moss = fbm_tile(sz, sz, 4, 4, 4, 0.55, seed=103)
    h = np.ones((sz, sz), dtype=np.float32) * 0.72
    block_tint = np.zeros((sz, sz), dtype=np.float32)
    rng = np.random.default_rng(7)
    rows = 8
    rh = sz // rows
    for r in range(rows):
        y0, y1 = r * rh, (r + 1) * rh
        cols = 4 if r % 2 == 0 else 5
        off = (r * 73) % sz
        cw = sz // cols
        for c in range(cols + 1):
            x0 = (off + c * cw) % sz
            t = rng.uniform(-0.14, 0.14)
            # Fill block
            for dx in range(cw):
                xx = (x0 + dx) % sz
                bevel_x = min(dx, cw - 1 - dx)
                bx = np.clip(bevel_x / 5.5, 0.0, 1.0)
                block_tint[y0:y1, xx] = t
                if bevel_x < 2:
                    h[y0:y1, xx] = 0.15
                else:
                    h[y0:y1, xx] *= (0.45 + 0.55 * bx)
        # Horizontal bevel + deep mortar groove
        for dy in range(rh):
            bevel_y = min(dy, rh - 1 - dy)
            if bevel_y < 2:
                h[y0 + dy, :] = 0.12
            elif bevel_y < 6:
                h[y0 + dy, :] *= (0.55 + 0.45 * (bevel_y / 6.0))

    h = np.clip(h + (grain - 0.5) * 0.22 + (paint - 0.5) * 0.14, 0.0, 1.0)
    # Rich Demon's Souls weathered dark slate-basalt with subtle warm ochre & cool indigo patina
    mortar = (h < 0.25).astype(np.float32)
    base_r = 46 + 34 * paint + 18 * grain + 26 * block_tint - 22 * mortar
    base_g = 44 + 30 * paint + 17 * grain + 22 * block_tint - 20 * mortar + 10 * np.clip(moss - 0.62, 0, 1) * 3.0
    base_b = 54 + 34 * paint + 20 * grain + 24 * block_tint - 18 * mortar
    # Subtle damp crevice darkening
    alb = np.stack([base_r, base_g, base_b], axis=-1)
    rough = np.clip((0.78 - 0.22 * paint + 0.18 * mortar - 0.14 * np.clip(moss - 0.55, 0, 1)) * 255, 50, 245)
    save_rgb("obsidian_ashlar_albedo.png", alb)
    save_rgb("obsidian_ashlar_normal.png", height_to_normal(h, 4.2))
    save_gray("obsidian_ashlar_rough.png", rough)


# ---------- 2. Ornate Gothic-FFXIV Palace Facade (Deep Carved Tracery & Leaded Windows) ----------
def gen_palace_facade(sz=1024):
    paint = painterly_warp(sz, sz, 6, seed=201)
    grain = fbm_tile(sz, sz, 18, 18, 4, 0.56, seed=202)
    h = np.full((sz, sz), 0.55, dtype=np.float32) + (grain - 0.5) * 0.12
    alb = np.zeros((sz, sz, 3), dtype=np.float32)
    alb[..., 0] = 44 + 28 * paint + 14 * grain
    alb[..., 1] = 41 + 25 * paint + 13 * grain
    alb[..., 2] = 52 + 30 * paint + 16 * grain
    rough = np.full((sz, sz), 190.0, dtype=np.float32)
    emis = np.zeros((sz, sz, 3), dtype=np.float32)

    # Vector architectural carving layer (2x detail via PIL)
    im_h = Image.fromarray((h * 255).astype(np.uint8), "L")
    im_a = Image.fromarray(np.clip(alb, 0, 255).astype(np.uint8), "RGB")
    im_r = Image.fromarray(rough.astype(np.uint8), "L")
    im_e = Image.new("RGB", (sz, sz), (0, 0, 0))
    dh, da, dr, de = ImageDraw.Draw(im_h), ImageDraw.Draw(im_a), ImageDraw.Draw(im_r), ImageDraw.Draw(im_e)

    # Horizontal carved stone cornices & gilded stringcourses
    for cy in (0, 48, 496, 540, 984):
        da.rectangle([0, cy, sz, cy + 28], fill=(62, 57, 68))
        dh.rectangle([0, cy, sz, cy + 28], fill=225)
        da.rectangle([0, cy + 10, sz, cy + 16], fill=(138, 108, 62))
        dr.rectangle([0, cy + 10, sz, cy + 16], fill=82)
        dh.rectangle([0, cy + 10, sz, cy + 16], fill=248)

    # 4 vertical bays x 2 stories with recessed tall pointed Gothic lancet windows & fluted pilasters
    bays = 4
    bw = sz // bays
    for b in range(bays):
        px = b * bw
        # Fluted pilaster column between bays
        da.rectangle([px, 0, px + 34, sz], fill=(58, 54, 66))
        dh.rectangle([px, 0, px + 34, sz], fill=235)
        for fl in range(3):
            fx = px + 6 + fl * 9
            da.rectangle([fx, 0, fx + 4, sz], fill=(38, 35, 45))
            dh.rectangle([fx, 0, fx + 4, sz], fill=170)
        # Bronze filigree strip on pilaster edge
        da.line([(px + 34, 0), (px + 34, sz)], fill=(125, 98, 58), width=3)
        dr.line([(px + 34, 0), (px + 34, sz)], fill=90, width=3)

        # Two stories of tall pointed Gothic lancet windows (refined, deeply recessed, jewel-toned!)
        for story_y in (92, 576):
            wx0, wx1 = px + 66, px + bw - 34
            wy0, wy1 = story_y, story_y + 340
            wcx = (wx0 + wx1) // 2
            arch_h = 74
            # Stone outer arch moulding (recessed shadow + bronze trim)
            pts_out = [(wx0 - 12, wy1 + 10), (wx0 - 12, wy0 + arch_h)]
            for k in range(17):
                ang = math.pi * (1.0 - k / 16.0)
                ax = wcx + int(((wx1 - wx0) * 0.5 + 12) * math.cos(ang))
                ay = wy0 + arch_h - int((arch_h + 12) * (math.sin(ang) ** 0.78))
                pts_out.append((ax, ay))
            pts_out.append((wx1 + 12, wy1 + 10))
            da.polygon(pts_out, fill=(74, 68, 82), outline=(136, 108, 66))
            dh.polygon(pts_out, fill=230)

            # Inner pointed stained glass pane
            pts_in = [(wx0, wy1), (wx0, wy0 + arch_h)]
            for k in range(17):
                ang = math.pi * (1.0 - k / 16.0)
                ax = wcx + int(((wx1 - wx0) * 0.5) * math.cos(ang))
                ay = wy0 + arch_h - int(arch_h * (math.sin(ang) ** 0.78))
                pts_in.append((ax, ay))
            pts_in.append((wx1, wy1))
            # Rich dark amber-crimson-sapphire leaded stained glass (NOT garish neon yellow!)
            da.polygon(pts_in, fill=(48, 32, 42))
            dh.polygon(pts_in, fill=40)
            dr.polygon(pts_in, fill=48)

            # Warm interior candlelit glow gradient inside glass (subtle, classy, varied per bay!)
            glow_str = 0.55 + 0.35 * ((b * 7 + story_y) % 3) / 2.0
            ge_col = (int(195 * glow_str), int(122 * glow_str), int(58 * glow_str))
            ge_top = (int(140 * glow_str), int(62 * glow_str), int(115 * glow_str))
            de.polygon(pts_in, fill=ge_col)
            # Crown jewel rose inside arch apex
            de.ellipse([wcx - 24, wy0 + 26, wcx + 24, wy0 + 74], fill=ge_top)

            # Dark iron Gothic mullions & diamond lead lattice over glass
            for mx in (wcx, (wx0 + wcx) // 2, (wcx + wx1) // 2):
                w_m = 5 if mx == wcx else 2
                da.line([(mx, wy0 + 18), (mx, wy1)], fill=(24, 22, 28), width=w_m)
                de.line([(mx, wy0 + 18), (mx, wy1)], fill=(0, 0, 0), width=w_m + 1)
                dh.line([(mx, wy0 + 18), (mx, wy1)], fill=185, width=w_m)
            for my in range(wy0 + arch_h, wy1, 38):
                da.line([(wx0, my), (wx1, my)], fill=(24, 22, 28), width=3)
                de.line([(wx0, my), (wx1, my)], fill=(0, 0, 0), width=4)
                dh.line([(wx0, my), (wx1, my)], fill=180, width=3)
            # Quatrefoil stone ring in top tracery
            da.ellipse([wcx - 26, wy0 + 24, wcx + 26, wy0 + 76], outline=(52, 48, 60), width=5)
            de.ellipse([wcx - 26, wy0 + 24, wcx + 26, wy0 + 76], outline=(0, 0, 0), width=6)

    # Blend subtle vertical rain/weather streaks so stone looks centuries old
    weath = fbm_tile(sz, sz, 24, 4, 4, 0.55, seed=209)
    a_arr = np.array(im_a, dtype=np.float32) * (0.82 + 0.28 * weath[..., None])
    h_arr = np.array(im_h, dtype=np.float32) / 255.0
    e_arr = np.array(im_e.filter(ImageFilter.GaussianBlur(1.2)), dtype=np.float32)
    save_rgb("palace_facade_albedo.png", a_arr)
    save_rgb("palace_facade_normal.png", height_to_normal(h_arr, 3.8))
    save_gray("palace_facade_rough.png", np.array(im_r, dtype=np.float32))
    save_rgb("palace_facade_emissive.png", e_arr)


# ---------- 3. Stained Glass Rose Window (Cathedral Focal Masterpiece) ----------
def gen_stained_glass_rose(sz=1024):
    im_a = Image.new("RGB", (sz, sz), (24, 20, 30))
    im_e = Image.new("RGB", (sz, sz), (0, 0, 0))
    im_h = Image.new("L", (sz, sz), 210)
    da, de, dh = ImageDraw.Draw(im_a), ImageDraw.Draw(im_e), ImageDraw.Draw(im_h)
    cx, cy = sz // 2, sz // 2
    R = sz // 2 - 22

    # Outer carved stone rim
    da.ellipse([cx - R, cy - R, cx + R, cy + R], fill=(38, 30, 44), outline=(120, 96, 60), width=12)
    dh.ellipse([cx - R, cy - R, cx + R, cy + R], fill=245)

    # Concentric jewel rings (sapphire, royal amethyst, ruby crimson, warm gold)
    rings = [
        (R - 18, (60, 28, 86), (110, 45, 165)),
        (int(R * 0.78), (96, 22, 48), (195, 48, 85)),
        (int(R * 0.56), (34, 62, 118), (65, 130, 225)),
        (int(R * 0.34), (155, 92, 32), (245, 168, 62)),
        (int(R * 0.16), (175, 40, 68), (255, 110, 130)),
    ]
    for rad, col_a, col_e in rings:
        da.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=col_a)
        de.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=col_e)
        dh.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=65)

    # 16 Gothic radial petals & stone wheel tracery
    n_pet = 16
    for i in range(n_pet):
        ang = 2 * math.pi * i / n_pet
        ang2 = 2 * math.pi * (i + 0.5) / n_pet
        # Outer trefoil petal medallion
        px = cx + int(R * 0.85 * math.cos(ang2))
        py = cy + int(R * 0.85 * math.sin(ang2))
        pr = int(R * 0.105)
        col_pet = (235, 155, 60) if i % 2 == 0 else (185, 58, 140)
        da.ellipse([px - pr, py - pr, px + pr, py + pr], fill=(70, 35, 55), outline=(28, 24, 34), width=6)
        de.ellipse([px - pr + 5, py - pr + 5, px + pr - 5, py + pr - 5], fill=col_pet)

        # Mid lancet petal
        mx = cx + int(R * 0.56 * math.cos(ang))
        my = cy + int(R * 0.56 * math.sin(ang))
        mr = int(R * 0.085)
        de.ellipse([mx - mr, my - mr, mx + mr, my + mr], fill=(110, 175, 255) if i % 2 else (245, 195, 95))

        # Radial dark stone spokes
        x1 = cx + int(R * math.cos(ang))
        y1 = cy + int(R * math.sin(ang))
        da.line([(cx, cy), (x1, y1)], fill=(30, 27, 36), width=9)
        de.line([(cx, cy), (x1, y1)], fill=(0, 0, 0), width=10)
        dh.line([(cx, cy), (x1, y1)], fill=235, width=9)

    for rad, _, _ in rings:
        da.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=(30, 27, 36), width=10)
        de.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=(0, 0, 0), width=11)
        dh.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=240, width=10)

    # Glass painterly texture mottling
    mottle = fbm_tile(sz, sz, 10, 10, 4, 0.55, seed=301)
    a_arr = np.array(im_a, dtype=np.float32) * (0.78 + 0.35 * mottle[..., None])
    e_arr = np.array(im_e.filter(ImageFilter.GaussianBlur(1.5)), dtype=np.float32) * (0.75 + 0.40 * mottle[..., None])
    h_arr = np.array(im_h, dtype=np.float32) / 255.0
    save_rgb("stained_glass_rose_albedo.png", a_arr)
    save_rgb("stained_glass_rose_normal.png", height_to_normal(h_arr, 3.5))
    save_rgb("stained_glass_rose_emissive.png", e_arr)


# ---------- 4. Courtyard Wet Obsidian Marble with Gold Baroque Inlay ----------
def gen_courtyard_marble(sz=512):
    vein = painterly_warp(sz, sz, 4, seed=401)
    vein2 = np.abs(np.sin((vein * 6.0 + fbm_tile(sz, sz, 8, 8, 4, 0.5, seed=402) * 3.0) * math.pi))
    vein_line = np.clip(1.0 - vein2 * 5.0, 0.0, 1.0) ** 2.2
    puddle = fbm_tile(sz, sz, 3, 3, 4, 0.52, seed=403)

    alb = np.zeros((sz, sz, 3), dtype=np.float32)
    alb[..., 0] = 28 + 20 * vein + 38 * vein_line
    alb[..., 1] = 28 + 19 * vein + 36 * vein_line
    alb[..., 2] = 38 + 26 * vein + 48 * vein_line
    h = np.full((sz, sz), 0.72, dtype=np.float32) + (vein - 0.5) * 0.06
    rough = np.clip((0.38 - 0.24 * np.clip((puddle - 0.42) * 2.5, 0, 1)) * 255, 22, 130)

    im_a = Image.fromarray(np.clip(alb, 0, 255).astype(np.uint8), "RGB")
    im_h = Image.fromarray((h * 255).astype(np.uint8), "L")
    im_r = Image.fromarray(rough.astype(np.uint8), "L")
    da, dh, dr = ImageDraw.Draw(im_a), ImageDraw.Draw(im_h), ImageDraw.Draw(im_r)

    # Ornate flagstone grid (2x2 grand tiles with recessed beveled seams + gilded inlay borders)
    for g in (0, sz // 2):
        da.rectangle([g, 0, g + 5, sz], fill=(14, 14, 20))
        da.rectangle([0, g, sz, g + 5], fill=(14, 14, 20))
        dh.rectangle([g, 0, g + 5, sz], fill=40)
        dh.rectangle([0, g, sz, g + 5], fill=40)
        dr.rectangle([g, 0, g + 5, sz], fill=210)
        dr.rectangle([0, g, sz, g + 5], fill=210)

    half = sz // 2
    for ty in range(2):
        for tx in range(2):
            ox, oy = tx * half, ty * half
            pad = 18
            # Fine antique gold geometric filigree frame
            da.rectangle([ox + pad, oy + pad, ox + half - pad, oy + half - pad], outline=(146, 114, 64), width=3)
            dr.rectangle([ox + pad, oy + pad, ox + half - pad, oy + half - pad], outline=55, width=3)
            dh.rectangle([ox + pad, oy + pad, ox + half - pad, oy + half - pad], outline=215, width=3)
            # Corner diamonds & central compass star
            cx, cy = ox + half // 2, oy + half // 2
            r_d = half // 2 - 44
            pts = [(cx, cy - r_d), (cx + r_d, cy), (cx, cy + r_d), (cx - r_d, cy)]
            da.polygon(pts, outline=(126, 98, 56))
            dr.polygon(pts, outline=65)
            for k in range(8):
                ang = k * math.pi / 4.0
                r0 = 14 if k % 2 else 36
                da.line([(cx, cy), (cx + int(r0 * math.cos(ang)), cy + int(r0 * math.sin(ang)))], fill=(158, 124, 68), width=2)

    save_rgb("courtyard_marble_albedo.png", np.array(im_a, dtype=np.float32))
    save_rgb("courtyard_marble_normal.png", height_to_normal(np.array(im_h, dtype=np.float32) / 255.0, 2.8))
    save_gray("courtyard_marble_rough.png", np.array(im_r, dtype=np.float32))


# ---------- 5. MBSE Signature Crimson-Gold Baroque Brocade Carpet ----------
def gen_crimson_carpet(sz=512):
    weave = fbm_tile(sz, sz, 36, 36, 3, 0.55, seed=501)
    pile = painterly_warp(sz, sz, 6, seed=502)
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
    u, v = xx / sz, yy / sz
    # Subtle woven damask background arabesque pattern in deep ruby tones
    damask = (np.sin(u * math.pi * 10) * np.sin(v * math.pi * 10) +
              0.5 * np.cos((u + v) * math.pi * 14) * np.cos((u - v) * math.pi * 14))
    damask = np.clip(damask * 0.5 + 0.5, 0.0, 1.0) ** 2.0

    alb = np.zeros((sz, sz, 3), dtype=np.float32)
    alb[..., 0] = 92 + 38 * pile + 26 * damask + 12 * weave
    alb[..., 1] = 10 + 10 * pile + 8 * damask + 5 * weave
    alb[..., 2] = 18 + 12 * pile + 10 * damask + 6 * weave

    im_a = Image.fromarray(np.clip(alb, 0, 255).astype(np.uint8), "RGB")
    im_h = Image.fromarray((105 + 35 * damask + 20 * weave).astype(np.uint8), "L")
    im_r = Image.new("L", (sz, sz), 210)
    da, dh, dr = ImageDraw.Draw(im_a), ImageDraw.Draw(im_h), ImageDraw.Draw(im_r)

    # Multi-layered ornate antique-gold brocade side runners
    for bx in (12, sz - 66):
        da.rectangle([bx, 0, bx + 54, sz], fill=(168, 124, 46))
        da.rectangle([bx + 5, 0, bx + 49, sz], fill=(58, 8, 16))
        da.rectangle([bx + 10, 0, bx + 44, sz], outline=(212, 168, 72), width=2)
        dh.rectangle([bx, 0, bx + 54, sz], fill=195)
        dr.rectangle([bx, 0, bx + 54, sz], fill=110)
        for y in range(0, sz, 32):
            pts = [(bx + 27, y + 3), (bx + 40, y + 16), (bx + 27, y + 29), (bx + 14, y + 16)]
            da.polygon(pts, fill=(210, 164, 68), outline=(120, 76, 24))
            da.ellipse([bx + 23, y + 12, bx + 31, y + 20], fill=(96, 14, 24))
            dh.polygon(pts, fill=240)

    # Rich MBSE Baroque Gothic floral medallions + interconnecting gold filigree
    da.line([(sz // 2, 0), (sz // 2, sz)], fill=(156, 114, 48), width=3)
    for cy in (sz // 4, 3 * sz // 4):
        cx = sz // 2
        # Outer quatrefoil scrollwork petals
        for k in range(16):
            ang = 2 * math.pi * k / 16
            r1 = 84 if k % 2 == 0 else 68
            px, py = cx + int(r1 * math.cos(ang)), cy + int(r1 * math.sin(ang))
            pr = 16 if k % 2 == 0 else 11
            da.ellipse([px - pr, py - pr, px + pr, py + pr], fill=(78, 10, 18), outline=(212, 166, 70), width=3)
            dh.ellipse([px - pr, py - pr, px + pr, py + pr], outline=228, width=3)
            dr.ellipse([px - pr, py - pr, px + pr, py + pr], outline=115, width=3)
        # Inner velvet star medallion
        da.ellipse([cx - 56, cy - 56, cx + 56, cy + 56], fill=(64, 8, 16), outline=(224, 178, 78), width=5)
        star = []
        for k in range(16):
            a = k * math.pi / 8.0
            rr = 48 if k % 2 == 0 else 22
            star.append((cx + int(rr * math.cos(a)), cy + int(rr * math.sin(a))))
        da.polygon(star, fill=(142, 92, 32), outline=(238, 198, 98))
        da.ellipse([cx - 16, cy - 16, cx + 16, cy + 16], fill=(108, 14, 24), outline=(242, 204, 106), width=3)
        dh.polygon(star, fill=245)

    h_arr = np.array(im_h, dtype=np.float32) / 255.0
    save_rgb("crimson_carpet_albedo.png", np.array(im_a, dtype=np.float32))
    save_rgb("crimson_carpet_normal.png", height_to_normal(h_arr, 3.0))
    save_gray("crimson_carpet_rough.png", np.array(im_r, dtype=np.float32))


# ---------- 6. Heavy Pleated Velvet Curtain with Gold Tassel Trim ----------
def gen_velvet_curtain(sz=512):
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
    u, v = xx / sz, yy / sz
    pleat = 0.5 + 0.5 * np.sin(u * 2 * math.pi * 7.0 + 0.35 * np.sin(v * 2 * math.pi * 1.5))
    sheen = (pleat ** 1.6) * (0.75 + 0.25 * painterly_warp(sz, sz, 6, seed=601))
    alb = np.zeros((sz, sz, 3), dtype=np.float32)
    alb[..., 0] = 54 + 98 * sheen
    alb[..., 1] = 8 + 20 * sheen
    alb[..., 2] = 16 + 26 * sheen
    # Ornate gold embroidery hem at bottom 12%
    hem = (v > 0.87).astype(np.float32)
    gold_pat = (0.5 + 0.5 * np.sin(u * 2 * math.pi * 18.0)) * (v > 0.89) * (v < 0.96)
    alb[..., 0] = alb[..., 0] * (1 - 0.8 * gold_pat) + 195 * 0.8 * gold_pat
    alb[..., 1] = alb[..., 1] * (1 - 0.8 * gold_pat) + 150 * 0.8 * gold_pat
    alb[..., 2] = alb[..., 2] * (1 - 0.8 * gold_pat) + 56 * 0.8 * gold_pat
    h = 0.25 + 0.65 * pleat + 0.10 * gold_pat
    rough = np.clip((0.76 - 0.26 * sheen - 0.35 * gold_pat) * 255, 65, 225)
    save_rgb("velvet_curtain_albedo.png", alb)
    save_rgb("velvet_curtain_normal.png", height_to_normal(h, 5.0))
    save_gray("velvet_curtain_rough.png", rough)


# ---------- 7. Monumental Carved Ebony & Gilded Iron Palace Doors ----------
def gen_carved_door(sz=512):
    grain = fbm_tile(sz, sz, 6, 36, 4, 0.55, seed=701)
    weath = painterly_warp(sz, sz, 6, seed=702)
    alb = np.zeros((sz, sz, 3), dtype=np.float32)
    alb[..., 0] = 32 + 24 * grain + 10 * weath
    alb[..., 1] = 22 + 16 * grain + 8 * weath
    alb[..., 2] = 22 + 14 * grain + 8 * weath
    im_a = Image.fromarray(np.clip(alb, 0, 255).astype(np.uint8), "RGB")
    im_h = Image.fromarray((96 + grain * 34).astype(np.uint8), "L")
    im_r = Image.new("L", (sz, sz), 158)
    da, dh, dr = ImageDraw.Draw(im_a), ImageDraw.Draw(im_h), ImageDraw.Draw(im_r)

    # Vertical plank grooves
    for px in range(64, sz, 64):
        da.line([(px, 0), (px, sz)], fill=(16, 11, 11), width=3)
        dh.line([(px, 0), (px, sz)], fill=40, width=3)

    # Heavy bronze outer framing & ornamental Gothic pointed-arch relief panels
    da.rectangle([0, 0, sz - 1, sz - 1], outline=(154, 118, 58), width=22)
    da.rectangle([22, 22, sz - 23, sz - 23], outline=(88, 64, 34), width=5)
    dh.rectangle([0, 0, sz - 1, sz - 1], outline=240, width=22)
    dr.rectangle([0, 0, sz - 1, sz - 1], outline=70, width=22)

    # Two grand recessed Gothic pointed-arch cathedral door panels with ornate tracery
    for py0, py1 in ((36, 286), (306, 476)):
        cx = sz // 2
        da.rectangle([40, py0, sz - 40, py1], fill=(24, 16, 18), outline=(176, 136, 68), width=7)
        dh.rectangle([40, py0, sz - 40, py1], fill=72, outline=242, width=7)
        dr.rectangle([40, py0, sz - 40, py1], outline=65, width=7)
        # Inner Gothic pointed arch carving
        arch_pts = [(56, py1 - 12), (56, py0 + 58)]
        for k in range(17):
            ang = math.pi * (1.0 - k / 16.0)
            ax = cx + int((sz // 2 - 56) * math.cos(ang))
            ay = py0 + 58 - int(46 * (math.sin(ang) ** 0.78))
            arch_pts.append((ax, ay))
        arch_pts.append((sz - 56, py1 - 12))
        da.polygon(arch_pts, fill=(34, 22, 24), outline=(198, 156, 78))
        dh.polygon(arch_pts, fill=125, outline=248)
        # Twin inner lancet ribs
        for ox in (cx - 72, cx + 72):
            da.line([(ox, py0 + 48), (ox, py1 - 14)], fill=(142, 108, 54), width=4)
            dh.line([(ox, py0 + 48), (ox, py1 - 14)], fill=215, width=4)
        # Central ornate rose-and-fleur-de-lis crest
        cy = (py0 + py1) // 2 + 8
        rad = min(58, (py1 - py0) // 2 - 22)
        da.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=(44, 24, 22), outline=(212, 168, 78), width=5)
        dh.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=160, outline=250, width=5)
        for k in range(12):
            a = k * math.pi / 6.0
            r_in = 14
            da.line([(cx + int(r_in * math.cos(a)), cy + int(r_in * math.sin(a))),
                     (cx + int((rad - 4) * math.cos(a)), cy + int((rad - 4) * math.sin(a)))], fill=(192, 150, 72), width=3)
            px_d = cx + int((rad - 14) * math.cos(a + math.pi / 12.0))
            py_d = cy + int((rad - 14) * math.sin(a + math.pi / 12.0))
            da.ellipse([px_d - 5, py_d - 5, px_d + 5, py_d + 5], fill=(218, 176, 86))
        da.ellipse([cx - 16, cy - 16, cx + 16, cy + 16], fill=(176, 134, 62), outline=(240, 202, 108), width=2)

    # Heavy forged iron hinge straps & ornate door pull ring
    for hy in (95, 250, 415):
        da.rectangle([20, hy - 7, 138, hy + 7], fill=(146, 112, 56), outline=(210, 170, 86), width=2)
        dh.rectangle([20, hy - 7, 138, hy + 7], fill=248)
        dr.rectangle([20, hy - 7, 138, hy + 7], fill=60)
    # Ornate bronze pull ring on inner edge
    rx, ry = sz - 76, 296
    da.ellipse([rx - 22, ry - 22, rx + 22, ry + 22], outline=(232, 190, 96), width=6)
    dh.ellipse([rx - 22, ry - 22, rx + 22, ry + 22], outline=255, width=6)

    for y in range(28, sz - 20, 44):
        for x in (14, sz - 14):
            da.ellipse([x - 6, y - 6, x + 6, y + 6], fill=(212, 172, 84))
            dh.ellipse([x - 6, y - 6, x + 6, y + 6], fill=255)
            dr.ellipse([x - 6, y - 6, x + 6, y + 6], fill=50)
    save_rgb("carved_door_albedo.png", np.array(im_a, dtype=np.float32))
    save_rgb("carved_door_normal.png", height_to_normal(np.array(im_h, dtype=np.float32) / 255.0, 4.5))
    save_gray("carved_door_rough.png", np.array(im_r, dtype=np.float32))


# ---------- 8. Weathered Gothic Slate Roof & Gold Metal Trim ----------
def gen_slate_roof(sz=512):
    paint = painterly_warp(sz, sz, 6, seed=801)
    h = np.zeros((sz, sz), dtype=np.float32)
    tint = np.zeros((sz, sz), dtype=np.float32)
    rows, cols = 12, 8
    rh, cw = sz // rows, sz // cols
    rng = np.random.default_rng(88)
    for r in range(rows):
        y0 = r * rh
        off = (cw // 2) if (r % 2) else 0
        for c in range(cols + 1):
            x0 = (off + c * cw) % sz
            t = rng.uniform(-0.12, 0.12)
            for dy in range(rh):
                grad_y = 0.35 + 0.65 * (dy / max(rh - 1, 1))
                for dx in range(cw):
                    xx = (x0 + dx) % sz
                    edge = min(dx, cw - 1 - dx)
                    h[y0 + dy, xx] = grad_y * (0.2 if edge < 2 else 1.0)
                    tint[y0 + dy, xx] = t
    shade = 0.55 + 0.55 * h
    alb = np.zeros((sz, sz, 3), dtype=np.float32)
    alb[..., 0] = (24 + 18 * paint + 22 * tint) * shade
    alb[..., 1] = (32 + 22 * paint + 24 * tint) * shade
    alb[..., 2] = (52 + 30 * paint + 30 * tint) * shade
    rough = np.clip((0.52 - 0.15 * paint) * 255, 65, 185)
    save_rgb("slate_roof_albedo.png", alb)
    save_rgb("slate_roof_normal.png", height_to_normal(h, 3.8))
    save_gray("slate_roof_rough.png", rough)


# ---------- 9. Ancient Oak Bark, 3D-Volume Oak Leaf Cluster & Rose Bush Foliage ----------
def gen_nature_textures(sz=512):
    # Gnarled Ancient Oak Bark
    furrow = painterly_warp(sz, sz, 10, seed=901)
    fine = fbm_tile(sz, sz, 24, 6, 4, 0.58, seed=902)
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
    ridges = 0.5 + 0.5 * np.sin((xx / sz * 22.0 + furrow * 3.5) * math.pi)
    h = np.clip(0.55 * ridges + 0.45 * fine, 0, 1)
    alb = np.zeros((sz, sz, 3), dtype=np.float32)
    alb[..., 0] = 34 + 36 * h + 14 * furrow
    alb[..., 1] = 26 + 26 * h + 14 * np.clip(furrow - 0.55, 0, 1) * 2.0
    alb[..., 2] = 22 + 18 * h
    save_rgb("ancient_bark_albedo.png", alb)
    save_rgb("ancient_bark_normal.png", height_to_normal(h, 5.2))
    save_gray("ancient_bark_rough.png", np.full((sz, sz), 225, dtype=np.uint8))

    # Hand-crafted Painterly Oak Leaf Cluster (RGBA for 3D bent foliage cards!)
    im = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    rng = np.random.default_rng(912)
    # Dark branching twigs
    cx, cy = sz // 2, sz - 24
    branches = [
        [(cx, cy), (cx - 18, sz * 0.65), (cx - 85, sz * 0.34), (cx - 150, sz * 0.22)],
        [(cx, cy), (cx + 12, sz * 0.62), (cx + 95, sz * 0.36), (cx + 155, sz * 0.26)],
        [(cx - 10, sz * 0.68), (cx - 5, sz * 0.40), (cx - 35, sz * 0.14)],
        [(cx + 8, sz * 0.55), (cx + 52, sz * 0.24), (cx + 25, sz * 0.10)],
    ]
    for br in branches:
        for i in range(len(br) - 1):
            d.line([br[i], br[i + 1]], fill=(38, 28, 22, 255), width=max(3, 9 - i * 2))

    # Draw 95 layered painterly oak leaves with lobed silhouettes & warm twilight rim shading
    for _ in range(95):
        ang_c = rng.uniform(0, 2 * math.pi)
        rad_c = (rng.uniform(0.05, 1.0) ** 0.65) * (sz * 0.40)
        lx = sz * 0.5 + rad_c * math.cos(ang_c)
        ly = sz * 0.46 + rad_c * math.sin(ang_c) * 0.88
        lang = math.atan2(ly - sz * 0.65, lx - sz * 0.5) + rng.uniform(-0.7, 0.7)
        llen = rng.uniform(34, 62)
        lwid = llen * rng.uniform(0.42, 0.58)
        # Lobed oak leaf polygon
        pts = []
        for k in range(14):
            t = k / 13.0
            s = math.sin(t * math.pi)
            lobe = 1.0 + 0.24 * math.sin(t * math.pi * 5.0)
            u_l = (t - 0.1) * llen
            v_l = s * lwid * 0.5 * lobe
            ca, sa = math.cos(lang), math.sin(lang)
            pts.append((lx + u_l * ca - v_l * sa, ly + u_l * sa + v_l * ca))
        for k in range(13, -1, -1):
            t = k / 13.0
            s = math.sin(t * math.pi)
            lobe = 1.0 + 0.24 * math.sin(t * math.pi * 5.0)
            u_l = (t - 0.1) * llen
            v_l = -s * lwid * 0.5 * lobe
            ca, sa = math.cos(lang), math.sin(lang)
            pts.append((lx + u_l * ca - v_l * sa, ly + u_l * sa + v_l * ca))
        # Rich dark-fantasy autumnal olive/emerald/russet palette
        tone = rng.uniform(0, 1)
        if tone < 0.55:
            col = (int(34 + rng.uniform(0, 22)), int(54 + rng.uniform(0, 28)), int(30 + rng.uniform(0, 18)), 255)
        elif tone < 0.82:
            col = (int(66 + rng.uniform(0, 28)), int(56 + rng.uniform(0, 24)), int(28 + rng.uniform(0, 14)), 255)
        else:
            col = (int(94 + rng.uniform(0, 32)), int(44 + rng.uniform(0, 20)), int(34 + rng.uniform(0, 16)), 255)
        outl = (max(0, col[0] - 18), max(0, col[1] - 18), max(0, col[2] - 14), 255)
        d.polygon(pts, fill=col, outline=outl)
        # Central leaf vein
        ca, sa = math.cos(lang), math.sin(lang)
        d.line([(lx, ly), (lx + llen * 0.82 * ca, ly + llen * 0.82 * sa)],
               fill=(min(255, col[0] + 22), min(255, col[1] + 22), min(255, col[2] + 12), 255), width=2)
    im.save(os.path.join(TEX_DIR, "oak_leaf_cluster_rgba.png"))

    # Lush Rose Bush Foliage Cluster (RGBA) — dense dark emerald overlapping foliage + rich roses
    im_r = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im_r)
    rng2 = np.random.default_rng(923)
    # Dark dense under-canopy leaf shadows first
    for _ in range(120):
        ang_c = rng2.uniform(0, 2 * math.pi)
        rad_c = (rng2.uniform(0.02, 1.0) ** 0.65) * (sz * 0.40)
        lx, ly = sz * 0.5 + rad_c * math.cos(ang_c), sz * 0.52 + rad_c * math.sin(ang_c) * 0.82
        rr = rng2.uniform(22, 38)
        dr.ellipse([lx - rr, ly - rr * 0.8, lx + rr, ly + rr * 0.8],
                   fill=(int(12 + rng2.uniform(0, 12)), int(30 + rng2.uniform(0, 16)), int(18 + rng2.uniform(0, 10)), 255))
    # Crisp serrated rose leaves on top
    for _ in range(190):
        ang_c = rng2.uniform(0, 2 * math.pi)
        rad_c = (rng2.uniform(0.03, 1.0) ** 0.62) * (sz * 0.44)
        lx = sz * 0.5 + rad_c * math.cos(ang_c)
        ly = sz * 0.5 + rad_c * math.sin(ang_c) * 0.85
        lang = rng2.uniform(0, 2 * math.pi)
        llen, lwid = rng2.uniform(34, 58), rng2.uniform(18, 30)
        ca, sa = math.cos(lang), math.sin(lang)
        pts = [(lx + llen * 0.5 * ca, ly + llen * 0.5 * sa),
               (lx + llen * 0.15 * ca - lwid * 0.48 * sa, ly + llen * 0.15 * sa + lwid * 0.48 * ca),
               (lx - llen * 0.5 * ca, ly - llen * 0.5 * sa),
               (lx + llen * 0.15 * ca + lwid * 0.48 * sa, ly + llen * 0.15 * sa - lwid * 0.48 * ca)]
        gcol = (int(18 + rng2.uniform(0, 22)), int(52 + rng2.uniform(0, 34)), int(26 + rng2.uniform(0, 18)), 255)
        dr.polygon(pts, fill=gcol, outline=(10, 24, 14, 255))
    # Painterly multi-petal crimson roses nestled inside
    for _ in range(20):
        rx = sz * 0.5 + rng2.uniform(-sz * 0.30, sz * 0.30)
        ry = sz * 0.5 + rng2.uniform(-sz * 0.28, sz * 0.28)
        rr = rng2.uniform(16, 26)
        dr.ellipse([rx - rr, ry - rr, rx + rr, ry + rr], fill=(118, 12, 26, 255))
        for k in range(5):
            a = k * 2 * math.pi / 5 + rng2.uniform(0, 0.6)
            px, py = rx + rr * 0.42 * math.cos(a), ry + rr * 0.42 * math.sin(a)
            pr = rr * 0.55
            dr.ellipse([px - pr, py - pr, px + pr, py + pr], fill=(165, 22, 42, 255), outline=(82, 6, 16, 255))
        dr.ellipse([rx - rr * 0.36, ry - rr * 0.36, rx + rr * 0.36, ry + rr * 0.36], fill=(215, 42, 66, 255))
        dr.ellipse([rx - rr * 0.16, ry - rr * 0.16, rx + rr * 0.16, ry + rr * 0.16], fill=(92, 8, 18, 255))
    im_r.save(os.path.join(TEX_DIR, "rose_bush_cluster_rgba.png"))


# ---------- 10. Bespoke Luxury Painted Folding Paper Fan Texture ----------
def gen_paper_fan_art(sz=1024):
    # UV: u across angular ribs [0..1], v radially [0=inner sticks .. 1=outer silk edge]
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
    u, v = xx / sz, yy / sz
    paint = painterly_warp(sz, sz, 6, seed=1001)
    # Deep crimson-burgundy to obsidian night silk gradient with golden top sheen
    alb = np.zeros((sz, sz, 3), dtype=np.float32)
    alb[..., 0] = 28 + 130 * (1.0 - v) ** 0.8 + 45 * np.exp(-((v - 0.18) * 5.0) ** 2) + 18 * paint
    alb[..., 1] = 10 + 22 * (1.0 - v) + 28 * np.exp(-((v - 0.18) * 5.0) ** 2) + 10 * paint
    alb[..., 2] = 26 + 34 * v + 14 * paint
    im = Image.fromarray(np.clip(alb, 0, 255).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(im)

    # Gold leaf border bands along outer & inner silk edges
    d.rectangle([0, 0, sz, 36], fill=(212, 170, 74))
    d.rectangle([0, 42, sz, 50], fill=(235, 198, 96))
    d.rectangle([0, sz - 24, sz, sz], fill=(186, 144, 62))

    # True geometric Bezier Gold Crescent Moon (zero cutout disk artifact!)
    mx, my, mr = int(sz * 0.28), int(sz * 0.36), 94
    c_pts = []
    for k in range(41):
        a = -math.pi * 0.58 + (math.pi * 1.16) * k / 40.0
        c_pts.append((mx - mr * math.cos(a), my + mr * math.sin(a)))
    for k in range(40, -1, -1):
        a = -math.pi * 0.58 + (math.pi * 1.16) * k / 40.0
        c_pts.append((mx + 32 - mr * 0.86 * math.cos(a), my - 6 + mr * 0.86 * math.sin(a)))
    d.polygon(c_pts, fill=(248, 216, 126), outline=(255, 238, 178))

    # Sweeping Japanese-style layered gilded silk clouds (Kasumi bands)
    for cy, sx, ex, amp in [(int(sz * 0.64), 50, 440, 14), (int(sz * 0.24), 520, 940, 12), (int(sz * 0.76), 560, 960, 13)]:
        band = []
        for k in range(32):
            t = k / 31.0
            x = sx + (ex - sx) * t
            y = cy - amp * math.sin(t * math.pi) - 6 * math.sin(t * math.pi * 4.0)
            band.append((x, y))
        for k in range(31, -1, -1):
            t = k / 31.0
            x = sx + (ex - sx) * t
            y = cy + amp * 0.8 * math.sin(t * math.pi) + 4 * math.sin(t * math.pi * 3.0)
            band.append((x, y))
        d.polygon(band, fill=(196, 152, 68), outline=(244, 210, 120))

    # Dark ink plum branch sweeping right-to-center with crimson & blush blossoms
    branch_pts = [(sz - 20, int(sz * 0.78)), (int(sz * 0.76), int(sz * 0.58)),
                  (int(sz * 0.56), int(sz * 0.44)), (int(sz * 0.38), int(sz * 0.50))]
    for i in range(len(branch_pts) - 1):
        d.line([branch_pts[i], branch_pts[i + 1]], fill=(28, 16, 18), width=14 - i * 3)
    d.line([(int(sz * 0.68), int(sz * 0.52)), (int(sz * 0.60), int(sz * 0.25))], fill=(28, 16, 18), width=7)

    blossoms = [(0.74, 0.56, 36), (0.64, 0.48, 32), (0.58, 0.30, 30), (0.48, 0.46, 34),
                (0.40, 0.52, 26), (0.82, 0.66, 28), (0.62, 0.23, 24)]
    for bx_f, by_f, br in blossoms:
        bx, by = int(sz * bx_f), int(sz * by_f)
        for k in range(5):
            a = k * 2 * math.pi / 5
            px, py = bx + int(br * 0.65 * math.cos(a)), by + int(br * 0.65 * math.sin(a))
            d.ellipse([px - br * 0.55, py - br * 0.55, px + br * 0.55, py + br * 0.55],
                      fill=(242, 188, 204), outline=(196, 62, 92), width=2)
        d.ellipse([bx - 8, by - 8, bx + 8, by + 8], fill=(246, 206, 92))

    # Fine gold foil dust speckles
    rng = np.random.default_rng(1005)
    for _ in range(180):
        gx, gy = int(rng.uniform(10, sz - 10)), int(rng.uniform(48, sz - 30))
        gr = int(rng.uniform(2, 5))
        d.ellipse([gx - gr, gy - gr, gx + gr, gy + gr], fill=(240, 205, 112))

    # Pleated fold shading (18 crisp vertical fan folds)
    folds = 0.5 + 0.5 * np.abs(np.sin(u * math.pi * 18.0))
    arr = np.array(im, dtype=np.float32) * (0.82 + 0.22 * folds[..., None])
    save_rgb("paper_fan_art_albedo.png", arr)
    save_rgb("paper_fan_art_normal.png", height_to_normal(folds * 0.6, 3.0))


# ---------- 11. Bayonetta x FFXIV Sacred Arcane Summoning Circle (1024 RGBA) ----------
def gen_arcane_rune_circle(sz=1024):
    im = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    cx, cy = sz // 2, sz // 2
    R = sz // 2 - 28

    def ring(r, w, col):
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col, width=w)

    # Outer luminous sapphire-gold concentric rings
    ring(R, 8, (140, 215, 255, 255))
    ring(R - 22, 4, (255, 215, 130, 240))
    ring(int(R * 0.84), 6, (215, 155, 255, 255))
    ring(int(R * 0.81), 3, (140, 225, 255, 220))
    ring(int(R * 0.54), 5, (255, 220, 135, 245))
    ring(int(R * 0.28), 4, (165, 230, 255, 255))

    # Two overlapping hexagrams -> 12-pointed star astrolabe
    for off_ang, col in [(0.0, (135, 218, 255, 245)), (math.pi / 6.0, (255, 195, 125, 235))]:
        for tri in (0, 1):
            pts = []
            for k in range(3):
                a = off_ang + tri * math.pi / 3.0 + k * 2 * math.pi / 3.0
                pts.append((cx + int(R * 0.82 * math.cos(a)), cy + int(R * 0.82 * math.sin(a))))
            d.polygon(pts, outline=col, width=4)

    # 24 ornate radial ticks, lunar medallions & crystalline glyphs in outer band
    for i in range(24):
        a = 2 * math.pi * i / 24.0
        r_mid = R * 0.91
        px, py = cx + int(r_mid * math.cos(a)), cy + int(r_mid * math.sin(a))
        if i % 2 == 0:
            # Small glowing rune circle + cross star
            d.ellipse([px - 16, py - 16, px + 16, py + 16], outline=(255, 226, 145, 250), width=3)
            d.line([(px - 10, py), (px + 10, py)], fill=(195, 238, 255, 255), width=2)
            d.line([(px, py - 10), (px, py + 10)], fill=(195, 238, 255, 255), width=2)
        else:
            # Diamond star glyph
            d.polygon([(px, py - 14), (px + 9, py), (px, py + 14), (px - 9, py)],
                      outline=(225, 165, 255, 245), width=3)

    # Inner 8-pointed crystal compass burst
    for k in range(8):
        a = k * math.pi / 4.0
        r_tip = int(R * (0.52 if k % 2 == 0 else 0.38))
        pts = [
            (cx + int(r_tip * math.cos(a)), cy + int(r_tip * math.sin(a))),
            (cx + int(38 * math.cos(a + 0.35)), cy + int(38 * math.sin(a + 0.35))),
            (cx, cy),
            (cx + int(38 * math.cos(a - 0.35)), cy + int(38 * math.sin(a - 0.35))),
        ]
        d.polygon(pts, outline=(255, 235, 175, 255), width=3)

    # Soft radiant glow halo around crisp lines
    glow = im.filter(ImageFilter.GaussianBlur(7.5))
    arr_base = np.array(im, dtype=np.float32)
    arr_glow = np.array(glow, dtype=np.float32) * 1.45
    comb = np.clip(arr_base + arr_glow * (1.0 - arr_base[..., 3:4] / 255.0 * 0.4), 0, 255)
    save_rgba("arcane_rune_circle_rgba.png", comb)


# ---------- 12. Dramatic Towering Cloud Sky Domes (3 Sunset Phases, 2048x1024) ----------
def gen_sky_panoramas(w=2048, h=1024):
    # Seamless panoramic spherical cloud fields (x wraps 360 deg, y is elevation +90 to -90)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / w              # azimuth 0..1 (sun sits around u=0.50 -> +Z north-west behind palace!)
    v = yy / h              # 0=zenith, 0.5=horizon, 1.0=nadir
    elev = np.clip(1.0 - v * 2.0, -1.0, 1.0)  # +1 zenith, 0 horizon
    above = np.clip(elev, 0.0, 1.0)

    # Dramatic massive towering cumulus & high cirrus layers with perspective foreshortening near horizon
    c_big = painterly_warp(w, h, 6, seed=1201)
    c_mid = fbm_tile(w, h, 14, 7, 5, 0.55, seed=1202)
    c_fin = fbm_tile(w, h, 32, 16, 4, 0.52, seed=1203)
    # Cloud density concentrates in dramatic soaring banks between elev 0.04 and 0.65
    bank_mask = np.exp(-((above - 0.24) / 0.34) ** 2) * np.clip(above * 10.0, 0.0, 1.0)
    cloud_raw = np.clip((0.55 * c_big + 0.32 * c_mid + 0.13 * c_fin - 0.34) * 2.4 * (0.45 + 0.75 * bank_mask), 0.0, 1.0)
    cloud_thick = cloud_raw ** 1.15
    # Directional lighting on clouds: upper/sun-facing rims brighter, bellies deep dramatic indigo!
    sun_az = 0.50  # +Z horizon direction
    du = np.minimum(np.abs(u - sun_az), 1.0 - np.abs(u - sun_az))
    sun_prox = np.exp(-((du * 3.8) ** 2 + ((above - 0.10) * 3.5) ** 2))
    rim_light = np.clip((cloud_raw - np.roll(cloud_raw, -10, axis=0)) * 3.2 + 0.45 * (1.0 - cloud_thick), 0.0, 1.0)

    # Subtle starfield near upper zenith
    rng = np.random.default_rng(1299)
    stars = np.zeros((h, w), dtype=np.float32)
    sx = rng.integers(0, w, 900)
    sy = rng.integers(0, int(h * 0.38), 900)
    sb = rng.uniform(0.35, 1.0, 900)
    stars[sy, sx] = sb
    stars *= (1.0 - cloud_thick * 0.92) * np.clip((above - 0.25) * 2.5, 0, 1)

    configs = [
        # Phase 0: Pre-sunset dark fantasy brooding twilight (Demon's Souls / Castlevania mood)
        ("sky_dusk_clouds.png",
         np.array([16, 20, 44], np.float32),     # zenith
         np.array([62, 54, 92], np.float32),     # mid sky
         np.array([168, 108, 92], np.float32),   # horizon glow
         np.array([26, 26, 48], np.float32),     # cloud shadow belly
         np.array([218, 152, 128], np.float32),  # cloud sunlit rim
         np.array([255, 198, 138], np.float32),  # sun scatter glow
         0.55),
        # Phase 1: Burning Golden-Amber Sunset breaking across massive clouds (DMC4 / FFXIV)
        ("sky_golden_clouds.png",
         np.array([22, 26, 62], np.float32),
         np.array([96, 62, 102], np.float32),
         np.array([248, 156, 78], np.float32),
         np.array([42, 28, 56], np.float32),
         np.array([255, 196, 106], np.float32),
         np.array([255, 224, 148], np.float32),
         0.35),
        # Phase 2: Fiery Crimson-Magenta Sunset Climax & Deep Violet Twilight
        ("sky_crimson_sunset.png",
         np.array([12, 10, 34], np.float32),
         np.array([78, 28, 72], np.float32),
         np.array([245, 86, 54], np.float32),
         np.array([28, 14, 38], np.float32),
         np.array([255, 122, 76], np.float32),
         np.array([255, 168, 86], np.float32),
         0.90),
    ]

    for fname, c_zen, c_mid_sky, c_hor, c_cld_dark, c_cld_lit, c_sun, star_w in configs:
        t1 = np.clip(above / 0.35, 0.0, 1.0)[..., None]
        t2 = np.clip((above - 0.35) / 0.65, 0.0, 1.0)[..., None]
        sky = (c_hor * (1 - t1) + c_mid_sky * t1) * (1 - t2) + c_zen * t2
        # Add warm sun horizon bloom
        sky = sky + c_sun * (sun_prox[..., None] ** 1.3) * 0.72
        # Blend dramatic volumetric clouds
        lit_factor = np.clip(rim_light * 0.75 + sun_prox * 0.85, 0.0, 1.0)[..., None]
        cld_col = c_cld_dark * (1.0 - lit_factor) + c_cld_lit * lit_factor
        # Below horizon: dark twilight mist color matching ground fog
        below_mask = np.clip((-elev) * 8.0, 0.0, 1.0)[..., None]
        out = sky * (1.0 - cloud_thick[..., None] * 0.90) + cld_col * (cloud_thick[..., None] * 0.90)
        out = out + stars[..., None] * star_w * np.array([220, 232, 255], np.float32)
        out = out * (1.0 - below_mask) + (c_hor * 0.38) * below_mask
        save_rgb(fname, out)


# ---------- 13. Water Normal Map & VFX Sprites ----------
def gen_vfx_and_water():
    # Seamless water ripple normal map (512x512)
    sz = 512
    w1 = fbm_tile(sz, sz, 8, 12, 4, 0.55, seed=1301)
    w2 = fbm_tile(sz, sz, 18, 28, 3, 0.55, seed=1302)
    wh = 0.62 * w1 + 0.38 * w2
    save_rgb("water_ripple_normal.png", height_to_normal(wh, 3.2))

    # Crisp 3D-shaded Rose Petal RGBA sprite (256x256)
    s = 256
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    nx, ny = (xx - s * 0.5) / (s * 0.42), (yy - s * 0.5) / (s * 0.44)
    # Heart-like velvet rose petal SDF
    r = np.sqrt(nx * nx + (ny + 0.12 * np.abs(nx)) ** 2)
    a = np.clip((1.0 - r) * 8.0, 0.0, 1.0)
    vein = 0.5 + 0.5 * np.sin(nx * 14.0) * (1.0 - r)
    col = np.zeros((s, s, 4), dtype=np.float32)
    col[..., 0] = 175 + 65 * (1.0 - r) + 15 * vein
    col[..., 1] = 18 + 26 * np.clip(ny + 0.5, 0, 1)
    col[..., 2] = 36 + 34 * np.clip(ny + 0.5, 0, 1)
    col[..., 3] = a * 255.0
    save_rgba("petal_sprite_rgba.png", col)

    # Crystal Starlight Sparkle Flare RGBA sprite (256x256)
    nx, ny = (xx - s * 0.5) / (s * 0.48), (yy - s * 0.5) / (s * 0.48)
    dist = np.sqrt(nx * nx + ny * ny)
    core = np.exp(-dist * dist * 16.0)
    rays = np.exp(-np.abs(nx) * 26.0 - np.abs(ny) * 3.0) + np.exp(-np.abs(ny) * 26.0 - np.abs(nx) * 3.0)
    diag = 0.45 * (np.exp(-np.abs(nx + ny) * 24.0 - dist * 4.0) + np.exp(-np.abs(nx - ny) * 24.0 - dist * 4.0))
    val = np.clip(core * 1.4 + rays * 0.9 + diag, 0.0, 1.0)
    sp = np.zeros((s, s, 4), dtype=np.float32)
    sp[..., 0] = np.clip(val * 255 * 1.05, 0, 255)
    sp[..., 1] = np.clip(val * 255 * 0.96, 0, 255)
    sp[..., 2] = np.clip((val ** 0.75) * 255, 0, 255)
    sp[..., 3] = np.clip(val * 255, 0, 255)
    save_rgba("sparkle_sprite_rgba.png", sp)

    # Teardrop Candle / Brazier Flame RGBA sprite (256x256)
    nx = (xx - s * 0.5) / (s * 0.26)
    ny = (yy - s * 0.62) / (s * 0.42)
    taper = np.clip(1.0 + ny * 0.95, 0.15, 1.4)
    d_fl = np.sqrt((nx / taper) ** 2 + (ny * 1.15) ** 2)
    fl = np.clip(1.0 - d_fl, 0.0, 1.0) ** 1.35
    fl *= np.clip((0.55 - ny) * 4.0, 0.0, 1.0)
    fc = np.zeros((s, s, 4), dtype=np.float32)
    fc[..., 0] = np.clip(255 * (fl ** 0.35), 0, 255)
    fc[..., 1] = np.clip(245 * (fl ** 0.78), 0, 255)
    fc[..., 2] = np.clip(220 * (fl ** 2.1), 0, 255)
    fc[..., 3] = np.clip(fl * 255, 0, 255)
    save_rgba("flame_sprite_rgba.png", fc)

    # Soft Volumetric Mist Puff RGBA sprite (256x256)
    m_n = fbm_tile(s, s, 4, 4, 4, 0.55, seed=1399)
    rad = np.sqrt(((xx - s * 0.5) / (s * 0.46)) ** 2 + ((yy - s * 0.5) / (s * 0.46)) ** 2)
    ma = np.clip(1.0 - rad, 0.0, 1.0) ** 1.8 * (0.45 + 0.55 * m_n)
    ms = np.zeros((s, s, 4), dtype=np.float32)
    ms[..., 0] = 220; ms[..., 1] = 215; ms[..., 2] = 238; ms[..., 3] = ma * 255
    save_rgba("mist_sprite_rgba.png", ms)


def build_all():
    print("Generating MBSE Painterly PBR Texture Suite...")
    gen_obsidian_ashlar(512)
    gen_palace_facade(1024)
    gen_stained_glass_rose(1024)
    gen_courtyard_marble(512)
    gen_crimson_carpet(512)
    gen_velvet_curtain(512)
    gen_carved_door(512)
    gen_slate_roof(512)
    gen_nature_textures(512)
    gen_paper_fan_art(1024)
    gen_arcane_rune_circle(1024)
    gen_sky_panoramas(2048, 1024)
    gen_vfx_and_water()
    print(f"Done! {len(os.listdir(TEX_DIR))} textures saved in {TEX_DIR}")


if __name__ == "__main__":
    build_all()
