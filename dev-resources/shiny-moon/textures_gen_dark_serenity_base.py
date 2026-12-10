"""
High-resolution procedural painterly PBR texture suite for "Dark Serenity".
Upgraded to MBSE AAA Dark-Fantasy standards: pointed Gothic lancet architecture,
backlit stained glass with leaded translucency, spiraling multi-petal roses,
baroque damask gold embroidery, wrought-iron riveted palace doors, and intricate
East-Asian lacquered paper fan brushwork.
"""
import math, os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

TEX_DIR = "/tmp/work/textures"

def fbm(h, w, octaves=(4, 8, 16, 32, 64), weights=(0.45, 0.25, 0.15, 0.10, 0.05), seed=42):
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), dtype=np.float32)
    wsum = sum(weights)
    for freq, wt in zip(octaves, weights):
        gh = max(2, freq)
        gw = max(2, int(round(freq * w / h)))
        grid = rng.random((gh, gw), dtype=np.float32)
        ys = np.linspace(0, gh, h, endpoint=False)
        xs = np.linspace(0, gw, w, endpoint=False)
        y0 = np.floor(ys).astype(int) % gh
        x0 = np.floor(xs).astype(int) % gw
        y1 = (y0 + 1) % gh
        x1 = (x0 + 1) % gw
        fy = ys - np.floor(ys); fx = xs - np.floor(xs)
        fy = fy * fy * (3.0 - 2.0 * fy); fx = fx * fx * (3.0 - 2.0 * fx)
        v00 = grid[y0[:, None], x0[None, :]]
        v10 = grid[y0[:, None], x1[None, :]]
        v01 = grid[y1[:, None], x0[None, :]]
        v11 = grid[y1[:, None], x1[None, :]]
        interp = (v00 * (1 - fx) + v10 * fx) * (1 - fy[:, None]) + (v01 * (1 - fx) + v11 * fx) * fy[:, None]
        acc += interp * (wt / wsum)
    return acc

def height_to_normal(height, strength=3.0):
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * strength
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * strength
    nz = np.ones_like(height)
    nx = -dx; ny = -dy
    l = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    rgb = np.stack([(nx / l) * 0.5 + 0.5, (ny / l) * 0.5 + 0.5, (nz / l) * 0.5 + 0.5], axis=-1)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)

def save_rgb(name, arr):
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB").save(os.path.join(TEX_DIR, name))

def save_rgba(name, arr):
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGBA").save(os.path.join(TEX_DIR, name))

def save_gray(name, arr):
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L").save(os.path.join(TEX_DIR, name))

def gothic_arch_poly(cx, y_top, y_bot, half_w, arch_h, steps=18):
    """True pointed Gothic ogive arch polygon."""
    pts = [(cx - half_w, y_bot), (cx - half_w, y_top + arch_h)]
    # Left curve rising to sharp apex
    for i in range(1, steps + 1):
        t = i / steps
        x = cx - half_w * math.cos(t * math.pi * 0.5) ** 1.15
        y = y_top + arch_h * (1.0 - math.sin(t * math.pi * 0.5) ** 0.85)
        pts.append((x, y))
    # Right curve descending
    for i in range(1, steps + 1):
        t = i / steps
        x = cx + half_w * math.sin(t * math.pi * 0.5) ** 1.15
        y = y_top + arch_h * (1.0 - math.cos(t * math.pi * 0.5) ** 0.85)
        pts.append((x, y))
    pts.append((cx + half_w, y_bot))
    return pts

def draw_painted_rose(dr, cx, cy, radius, seed=1):
    """Multi-layered spiral-petal crimson rose blossom with dark shadows and velvet rims."""
    rng = np.random.default_rng(seed)
    # Dark velvety calyx shadow base
    dr.ellipse([cx - radius * 1.05, cy - radius * 1.05, cx + radius * 1.05, cy + radius * 1.05],
               fill=(48, 6, 14, 255))
    # 3 concentric staggered rings of curved overlapping rose petals
    rings = [
        (7, 0.72, 0.50, (124, 14, 30, 255), (162, 22, 42, 255)),
        (6, 0.46, 0.40, (168, 18, 42, 255), (212, 38, 64, 255)),
        (5, 0.22, 0.28, (205, 32, 58, 255), (245, 96, 118, 255)),
    ]
    base_ang = rng.uniform(0, 2 * math.pi)
    for count, dist_f, rad_f, fill_c, rim_c in rings:
        for i in range(count):
            a = base_ang + 2 * math.pi * i / count + rng.uniform(-0.18, 0.18)
            px = cx + math.cos(a) * radius * dist_f
            py = cy + math.sin(a) * radius * dist_f
            pr = radius * rad_f
            # Outer rim highlight slightly displaced outward
            dr.ellipse([px - pr, py - pr, px + pr, py + pr], fill=rim_c, outline=(52, 6, 14, 255), width=2)
            # Inner darker velvet cup
            ix = px - math.cos(a) * pr * 0.22
            iy = py - math.sin(a) * pr * 0.22
            dr.ellipse([ix - pr * 0.78, iy - pr * 0.78, ix + pr * 0.78, iy + pr * 0.78], fill=fill_c)
        base_ang += 0.65
    # Tight crimson bud swirl center
    dr.ellipse([cx - radius * 0.18, cy - radius * 0.18, cx + radius * 0.18, cy + radius * 0.18],
               fill=(92, 8, 22, 255), outline=(238, 86, 110, 255), width=2)

def gen_gothic_stone_wall():
    S = 1024
    n1 = fbm(S, S, (6, 12, 24, 48, 96), (0.38, 0.25, 0.18, 0.12, 0.07), seed=101)
    n2 = fbm(S, S, (8, 16, 32, 64), (0.4, 0.3, 0.2, 0.1), seed=202)
    h_img = Image.new("L", (S, S), 190)
    dr = ImageDraw.Draw(h_img)
    rng = np.random.default_rng(7)
    rows = 12
    rh = S // rows
    block_tint = np.zeros((S, S), dtype=np.float32)
    for r in range(rows):
        y0 = r * rh; y1 = (r + 1) * rh if r < rows - 1 else S
        cols = 5 if (r % 2 == 0) else 6
        cw = S // cols
        off = (cw // 2) if (r % 2 == 1) else 0
        for c in range(-1, cols + 1):
            x0 = c * cw + off; x1 = x0 + cw
            shade = int(rng.integers(170, 232))
            dr.rectangle([x0, y0, x1, y1], fill=42)
            dr.rectangle([x0 + 5, y0 + 5, x1 - 5, y1 - 5], fill=shade)
            dr.rectangle([x0 + 9, y0 + 9, x1 - 9, y1 - 9], fill=min(255, shade + 14))
            bx0 = max(0, x0); bx1 = min(S, x1)
            if bx1 > bx0:
                block_tint[y0:y1, bx0:bx1] = rng.uniform(-0.08, 0.09)

    h_arr = np.array(h_img.filter(ImageFilter.GaussianBlur(1.4)), dtype=np.float32) / 255.0
    height = np.clip(h_arr * 0.78 + n1 * 0.22 - (1.0 - n2) * 0.06, 0.0, 1.0)
    base_r = 46 + height * 46 + block_tint * 85 + (n2 - 0.5) * 24
    base_g = 48 + height * 47 + block_tint * 80 + (n1 - 0.5) * 20
    base_b = 58 + height * 54 + block_tint * 92 + (n2 - 0.5) * 28
    mortar = np.clip((0.55 - h_arr) * 2.5, 0.0, 1.0)
    base_r = base_r * (1 - 0.55 * mortar) + 18 * mortar
    base_g = base_g * (1 - 0.45 * mortar) + 22 * mortar
    base_b = base_b * (1 - 0.40 * mortar) + 28 * mortar
    patina = np.clip((n2 - 0.62) * 3.0, 0.0, 1.0) * (1 - mortar)
    base_r += patina * 20; base_g += patina * 12

    save_rgb("gothic_stone_wall_diff.png", np.stack([base_r, base_g, base_b], axis=-1))
    save_rgb("gothic_stone_wall_norm.png", height_to_normal(height, 4.8))
    rough = np.clip(0.54 + mortar * 0.35 + (1.0 - n1) * 0.25, 0.25, 0.96) * 255
    save_gray("gothic_stone_wall_rough.png", rough)

def gen_palace_facade():
    """Upgraded FFXIV/Castlevania Gothic-Baroque facade with true pointed lancet arches & backlit stained glass."""
    S = 1024
    n1 = fbm(S, S, (6, 12, 24, 48), (0.38, 0.30, 0.20, 0.12), seed=303)
    n2 = fbm(S, S, (10, 20, 40), (0.5, 0.3, 0.2), seed=304)
    diff = Image.new("RGB", (S, S), (40, 42, 54))
    emis = Image.new("RGB", (S, S), (0, 0, 0))
    h_img = Image.new("L", (S, S), 140)
    dd = ImageDraw.Draw(diff); de = ImageDraw.Draw(emis); dh = ImageDraw.Draw(h_img)

    # Ashlar stonework lines
    for y in range(0, S, 32):
        dd.line([(0, y), (S, y)], fill=(24, 26, 36), width=2)
        dh.line([(0, y), (S, y)], fill=65, width=2)

    for bay in range(2):
        bx = bay * 512
        # Ornate gothic clustered pilasters with bronze/gold filigree flutes
        for px in (bx + 14, bx + 458):
            dd.rectangle([px, 0, px + 40, S], fill=(56, 58, 74), outline=(26, 26, 34), width=2)
            dh.rectangle([px, 0, px + 40, S], fill=225)
            dd.rectangle([px + 10, 0, px + 14, S], fill=(168, 134, 72))
            dd.rectangle([px + 26, 0, px + 30, S], fill=(168, 134, 72))
            dh.rectangle([px + 10, 0, px + 14, S], fill=248)
            dh.rectangle([px + 26, 0, px + 30, S], fill=248)

        # Carved gothic cornice & dentil molding
        for cy in (36, 514, 962):
            dd.rectangle([bx, cy, bx + 512, cy + 32], fill=(64, 66, 82), outline=(24, 24, 34), width=2)
            dh.rectangle([bx, cy, bx + 512, cy + 32], fill=240)
            dd.rectangle([bx, cy + 10, bx + 512, cy + 18], fill=(176, 140, 74))
            for dx in range(bx + 8, bx + 504, 24):
                dd.rectangle([dx, cy + 22, dx + 10, cy + 30], fill=(38, 38, 52))
                dh.rectangle([dx, cy + 22, dx + 10, cy + 30], fill=120)

        # Two stories of tall pointed Gothic lancet windows
        for wy0, wy1 in ((92, 488), (572, 938)):
            cx = bx + 256
            # Outer carved stone pointed surround
            outer_pts = gothic_arch_poly(cx, wy0 - 16, wy1 + 10, 152, 138)
            dd.polygon(outer_pts, fill=(52, 54, 70), outline=(24, 24, 34))
            dh.polygon(outer_pts, fill=232)
            # Decorative gold arch dripstone
            gold_pts = gothic_arch_poly(cx, wy0 - 6, wy1 + 4, 142, 128)
            dd.line(gold_pts, fill=(168, 132, 68), width=4)
            dh.line(gold_pts, fill=248, width=4)

            # Recessed glowing stained glass interior
            in_pts = gothic_arch_poly(cx, wy0 + 8, wy1 - 6, 124, 112)
            dd.polygon(in_pts, fill=(185, 92, 44))
            de.polygon(in_pts, fill=(210, 108, 42))
            dh.polygon(in_pts, fill=35)

            # Warm glowing gradient core inside lancet glass (bright golden hearth lower, rich ruby-violet upper)
            mid_pts = gothic_arch_poly(cx, wy0 + 48, wy1 - 16, 102, 86)
            dd.polygon(mid_pts, fill=(232, 148, 58))
            de.polygon(mid_pts, fill=(255, 168, 62))
            upper_pts = gothic_arch_poly(cx, wy0 + 14, wy0 + 140, 96, 98)
            dd.polygon(upper_pts, fill=(148, 32, 62))
            de.polygon(upper_pts, fill=(185, 38, 72))

            # Gothic stone Y-tracery, slender mullions, and pointed sub-arches
            for mx in (cx - 62, cx, cx + 62):
                dd.rectangle([mx - 5, wy0 + 36, mx + 5, wy1], fill=(30, 30, 42))
                de.rectangle([mx - 5, wy0 + 36, mx + 5, wy1], fill=(0, 0, 0))
                dh.rectangle([mx - 5, wy0 + 36, mx + 5, wy1], fill=195)
            # Sub-lancet arches
            for sx in (cx - 62, cx + 62):
                sub_pts = gothic_arch_poly(sx, wy0 + 115, wy0 + 195, 58, 56)
                dd.line(sub_pts, fill=(30, 30, 42), width=8)
                de.line(sub_pts, fill=(0, 0, 0), width=8)
            # Horizontal stained-glass leaded transoms
            for my in range(wy0 + 170, wy1 - 15, 52):
                dd.rectangle([cx - 126, my - 3, cx + 126, my + 3], fill=(28, 28, 38))
                de.rectangle([cx - 126, my - 3, cx + 126, my + 3], fill=(0, 0, 0))
            # Quatrefoil rose medallion in apex
            dd.ellipse([cx - 38, wy0 + 48, cx + 38, wy0 + 124], outline=(30, 30, 42), width=9)
            de.ellipse([cx - 38, wy0 + 48, cx + 38, wy0 + 124], outline=(0, 0, 0), width=9)
            dd.ellipse([cx - 20, wy0 + 66, cx + 20, wy0 + 106], fill=(248, 196, 86), outline=(30, 30, 42), width=5)
            de.ellipse([cx - 16, wy0 + 70, cx + 16, wy0 + 102], fill=(255, 212, 102))

    d_arr = np.array(diff, dtype=np.float32)
    e_arr = np.array(emis.filter(ImageFilter.GaussianBlur(2.2)), dtype=np.float32)
    glass_mask = (e_arr.max(axis=-1, keepdims=True) > 25.0).astype(np.float32)
    # Painterly mottled cathedral glass + aged weathered dark stone
    d_arr = np.where(glass_mask > 0.5, d_arr * (0.72 + 0.52 * n2[:, :, None]), d_arr + (n1[:, :, None] - 0.5) * 44.0)
    e_arr = e_arr * (0.68 + 0.62 * n2[:, :, None])
    h_arr = np.array(h_img.filter(ImageFilter.GaussianBlur(1.5)), dtype=np.float32) / 255.0
    h_arr = np.clip(h_arr * 0.85 + n1 * 0.15, 0.0, 1.0)

    save_rgb("palace_facade_diff.png", d_arr)
    save_rgb("palace_facade_emis.png", e_arr)
    save_rgb("palace_facade_norm.png", height_to_normal(h_arr, 4.2))
    save_gray("palace_facade_rough.png", np.where(glass_mask[:, :, 0] > 0.5, 0.15, 0.62 + (1 - n1) * 0.25) * 255)

def gen_stained_glass_rose():
    """Backlit medieval Gothic rose window with realistic leaded translucency & radial luminance falloff."""
    S = 1024
    cx, cy = S // 2, S // 2
    img = Image.new("RGB", (S, S), (16, 14, 22))
    dr = ImageDraw.Draw(img)
    rings = [
        (488, (34, 30, 46)),
        (462, (132, 22, 46)),
        (392, (36, 52, 148)),
        (306, (192, 46, 44)),
        (222, (238, 146, 44)),
        (136, (154, 28, 72)),
        (70,  (255, 212, 112)),
    ]
    for r, col in rings:
        dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col, outline=(18, 16, 24), width=10)

    n_petals = 16
    for i in range(n_petals):
        a = 2 * math.pi * i / n_petals
        a2 = 2 * math.pi * (i + 0.5) / n_petals
        for rad, pr, col in [
            (425, 34, (232, 134, 42) if i % 2 == 0 else (178, 28, 68)),
            (348, 30, (78, 122, 232) if i % 2 == 0 else (152, 52, 196)),
            (262, 26, (252, 188, 72)),
            (176, 22, (224, 44, 58)),
        ]:
            px = cx + math.cos(a) * rad; py = cy + math.sin(a) * rad
            dr.ellipse([px - pr, py - pr, px + pr, py + pr], fill=col, outline=(18, 16, 24), width=6)
            # Inner translucent hotspot
            dr.ellipse([px - pr * 0.52, py - pr * 0.52, px + pr * 0.52, py + pr * 0.52],
                       fill=(min(255, col[0] + 45), min(255, col[1] + 45), min(255, col[2] + 35)))
        dr.line([(cx + math.cos(a2) * 68, cy + math.sin(a2) * 68),
                 (cx + math.cos(a2) * 476, cy + math.sin(a2) * 476)], fill=(18, 16, 22), width=8)

    # Radial backlit sunset glow + stained glass mottled texture
    arr = np.array(img.filter(ImageFilter.GaussianBlur(0.8)), dtype=np.float32)
    y, x = np.mgrid[0:S, 0:S].astype(np.float32)
    dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) / 480.0
    rad_glow = np.clip(1.35 - 0.55 * dist, 0.55, 1.35)[:, :, None]
    n = fbm(S, S, (12, 24, 48, 96), (0.4, 0.3, 0.2, 0.1), seed=404)
    arr = np.clip(arr * rad_glow * (0.76 + 0.44 * n[:, :, None]), 0, 255)
    save_rgb("stained_glass_rose_diff.png", arr)
    lum = arr.mean(axis=-1, keepdims=True)
    emis = np.where(lum > 38, arr * 1.25, arr * 0.04)
    save_rgb("stained_glass_rose_emis.png", emis)

def gen_courtyard_marble():
    S = 1024
    n1 = fbm(S, S, (4, 8, 16, 32, 64), (0.35, 0.28, 0.18, 0.12, 0.07), seed=505)
    n2 = fbm(S, S, (6, 14, 28, 56), (0.4, 0.3, 0.2, 0.1), seed=506)
    y, x = np.mgrid[0:S, 0:S].astype(np.float32) / S
    vein = np.power(1.0 - np.abs(np.sin((x * 6.0 + y * 4.0 + n1 * 4.2) * math.pi)), 7.0)
    r = 34 + n2 * 22 + vein * 95
    g = 36 + n2 * 24 + vein * 98
    b = 46 + n2 * 28 + vein * 115
    img = Image.fromarray(np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8))
    h_img = Image.new("L", (S, S), 210)
    dr = ImageDraw.Draw(img); dh = ImageDraw.Draw(h_img)
    step = S // 4
    for i in range(4):
        for j in range(4):
            x0, y0 = i * step, j * step; x1, y1 = x0 + step, y0 + step
            dr.rectangle([x0, y0, x1, y1], outline=(16, 16, 22), width=5)
            dh.rectangle([x0, y0, x1, y1], outline=60, width=6)
            dr.rectangle([x0 + 14, y0 + 14, x1 - 14, y1 - 14], outline=(176, 140, 74), width=4)
            dh.rectangle([x0 + 14, y0 + 14, x1 - 14, y1 - 14], outline=245, width=4)
            dr.rectangle([x0 + 24, y0 + 24, x1 - 24, y1 - 24], outline=(112, 90, 52), width=2)
            mx, my = (x0 + x1) // 2, (y0 + y1) // 2
            pts = [(mx, y0 + 44), (x1 - 44, my), (mx, y1 - 44), (x0 + 44, my)]
            dr.polygon(pts, outline=(158, 126, 68), width=3)
            dh.polygon(pts, outline=235, width=3)
    d_arr = np.array(img, dtype=np.float32)
    h_arr = np.array(h_img.filter(ImageFilter.GaussianBlur(1.2)), dtype=np.float32) / 255.0
    h_arr = np.clip(h_arr * 0.92 + n1 * 0.08, 0, 1)
    save_rgb("courtyard_marble_diff.png", d_arr)
    save_rgb("courtyard_marble_norm.png", height_to_normal(h_arr, 3.0))
    save_gray("courtyard_marble_rough.png", np.where(h_arr < 0.55, 0.85, 0.20 + n2 * 0.18) * 255)

def gen_bridge_cobble():
    S = 512
    n1 = fbm(S, S, (8, 16, 32, 64), (0.4, 0.3, 0.2, 0.1), seed=606)
    h_img = Image.new("L", (S, S), 35)
    c_img = Image.new("RGB", (S, S), (20, 22, 28))
    dh = ImageDraw.Draw(h_img); dc = ImageDraw.Draw(c_img)
    rng = np.random.default_rng(19)
    rows, cols = 10, 6
    rh, cw = S // rows, S // cols
    for r in range(rows):
        off = (cw // 2) if (r % 2 == 1) else 0
        for c in range(-1, cols + 1):
            x0 = c * cw + off + 4; y0 = r * rh + 4
            x1 = x0 + cw - 8; y1 = y0 + rh - 8
            v = int(rng.integers(46, 84)); tint = int(rng.integers(-6, 8))
            dc.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=(v + tint, v + 2, v + 12))
            dh.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=int(rng.integers(180, 245)))
    d_arr = np.array(c_img, dtype=np.float32) * (0.8 + 0.4 * n1[:, :, None])
    h_arr = np.array(h_img.filter(ImageFilter.GaussianBlur(1.8)), dtype=np.float32) / 255.0
    save_rgb("bridge_cobble_diff.png", d_arr)
    save_rgb("bridge_cobble_norm.png", height_to_normal(h_arr, 5.0))
    save_gray("bridge_cobble_rough.png", np.where(h_arr < 0.35, 0.20, 0.42 + (1 - n1) * 0.32) * 255)

def gen_velvet_carpet():
    """Opulent MBSE crimson velvet runner with intricate baroque gold damask & scrollwork borders."""
    W, H = 512, 1024
    n = fbm(H, W, (12, 24, 48, 96), (0.35, 0.3, 0.2, 0.15), seed=707)
    img = Image.new("RGB", (W, H), (104, 12, 26))
    h_img = Image.new("L", (W, H), 118)
    dr = ImageDraw.Draw(img); dh = ImageDraw.Draw(h_img)

    # Shaded velvet edge gradient + gold brocade bands
    for x0, x1, col, hv in [
        (0, 18, (48, 6, 14), 140), (W - 18, W, (48, 6, 14), 140),
        (18, 38, (206, 162, 70), 232), (W - 38, W - 18, (206, 162, 70), 232),
        (44, 52, (168, 128, 54), 205), (W - 52, W - 44, (168, 128, 54), 205),
        (78, 90, (214, 172, 78), 235), (W - 90, W - 78, (214, 172, 78), 235),
    ]:
        dr.rectangle([x0, 0, x1, H], fill=col)
        dh.rectangle([x0, 0, x1, H], fill=hv)

    # Repeating baroque scroll vines in border channels & ornate Gothic quatrefoil damask in center
    cx = W // 2
    for y in range(64, H, 128):
        for sx in (65, W - 65):
            for dy in (-32, 32):
                dr.arc([sx - 12, y + dy - 18, sx + 12, y + dy + 18], 0, 270, fill=(224, 184, 88), width=3)
                dh.arc([sx - 12, y + dy - 18, sx + 12, y + dy + 18], 0, 270, fill=240, width=3)
        # Rich embossed Gothic floral medallion (8-petal baroque rosette)
        for k in range(8):
            a = k * math.pi / 4.0
            rx = cx + math.cos(a) * 58
            ry = y + math.sin(a) * 44
            dr.ellipse([rx - 22, ry - 18, rx + 22, ry + 18], fill=(126, 16, 34), outline=(196, 152, 68), width=3)
            dh.ellipse([rx - 22, ry - 18, rx + 22, ry + 18], fill=160, outline=235, width=3)
        dr.ellipse([cx - 32, y - 28, cx + 32, y + 28], fill=(142, 20, 38), outline=(228, 186, 90), width=4)
        dr.ellipse([cx - 12, y - 12, cx + 12, y + 12], fill=(214, 172, 82))
        dh.ellipse([cx - 32, y - 28, cx + 32, y + 28], fill=190, outline=248, width=4)

    d_arr = np.array(img, dtype=np.float32) * (0.80 + 0.36 * n[:, :, None])
    h_arr = np.array(h_img.filter(ImageFilter.GaussianBlur(1.2)), dtype=np.float32) / 255.0
    h_arr = np.clip(h_arr * 0.78 + n * 0.22, 0, 1)
    save_rgb("velvet_carpet_diff.png", d_arr)
    save_rgb("velvet_carpet_norm.png", height_to_normal(h_arr, 2.8))
    save_gray("velvet_carpet_rough.png", np.clip(0.76 - (h_arr - 0.5) * 0.52, 0.32, 0.92) * 255)

def gen_velvet_curtain():
    S = 512
    n = fbm(S, S, (8, 16, 32, 64), (0.35, 0.3, 0.2, 0.15), seed=808)
    y, x = np.mgrid[0:S, 0:S].astype(np.float32) / S
    pleat = 0.5 + 0.5 * np.sin(x * math.pi * 16.0)
    r = (64 + pleat * 68) * (0.84 + 0.30 * n)
    g = (12 + pleat * 16) * (0.84 + 0.30 * n)
    b = (30 + pleat * 28) * (0.84 + 0.30 * n)
    trim = (y > 0.89) & (y < 0.96)
    r = np.where(trim, 214 * (0.85 + 0.25 * n), r)
    g = np.where(trim, 170 * (0.85 + 0.25 * n), g)
    b = np.where(trim, 76 * (0.85 + 0.25 * n), b)
    save_rgb("velvet_curtain_diff.png", np.stack([r, g, b], axis=-1))
    save_rgb("velvet_curtain_norm.png", height_to_normal(np.clip(pleat * 0.72 + n * 0.28, 0, 1), 3.4))
    save_gray("velvet_curtain_rough.png", np.where(trim, 0.30, 0.78 - pleat * 0.20) * 255)

def gen_carved_wood_door():
    """Upgraded monumental Gothic-Baroque carved ebony oak palace door with wrought-iron straps, trefoil arches & filigree."""
    W, H = 512, 1024
    n = fbm(H, W, (6, 24, 64, 128), (0.3, 0.3, 0.25, 0.15), seed=909)
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    grain = 0.5 + 0.5 * np.sin(x * 0.24 + n * 9.0)
    r = 42 + grain * 20 + n * 16
    g = 28 + grain * 14 + n * 12
    b = 26 + grain * 10 + n * 10
    img = Image.fromarray(np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8))
    h_img = Image.new("L", (W, H), 155)
    dr = ImageDraw.Draw(img); dh = ImageDraw.Draw(h_img)

    # Outer heavy gilded bronze molding & gothic stud rivets
    dr.rectangle([0, 0, W - 1, H - 1], outline=(168, 134, 68), width=20)
    dh.rectangle([0, 0, W - 1, H - 1], outline=245, width=20)
    for ry in range(36, H, 64):
        for rx in (14, W - 14):
            dr.ellipse([rx - 5, ry - 5, rx + 5, ry + 5], fill=(225, 186, 98), outline=(50, 34, 18), width=1)
            dh.ellipse([rx - 5, ry - 5, rx + 5, ry + 5], fill=255)

    # 3 richly carved Gothic pointed lancet recessed panels with central embossed rose medallions
    cx = W // 2
    for py0, py1 in [(56, 348), (376, 668), (696, 968)]:
        dr.rectangle([50, py0, W - 50, py1], fill=(28, 19, 18), outline=(176, 140, 74), width=8)
        dh.rectangle([50, py0, W - 50, py1], fill=82, outline=242, width=8)
        # Beveled pointed gothic tracery inside panel
        apts = gothic_arch_poly(cx, py0 + 20, py1 - 18, 162, 108)
        dr.polygon(apts, fill=(38, 26, 24), outline=(188, 150, 78))
        dr.line(apts, fill=(188, 150, 78), width=5)
        dh.polygon(apts, fill=125, outline=245)
        # Twin inner lancet ribs + top trefoil circle
        dr.line([(cx, py0 + 88), (cx, py1 - 18)], fill=(154, 120, 62), width=5)
        dh.line([(cx, py0 + 88), (cx, py1 - 18)], fill=228, width=5)
        dr.ellipse([cx - 34, py0 + 46, cx + 34, py0 + 114], outline=(206, 166, 82), width=5)
        dh.ellipse([cx - 34, py0 + 46, cx + 34, py0 + 114], outline=248, width=5)
        # Embossed gilded fleur filigree cross in panel center
        my = (py0 + py1) // 2 + 24
        for a_deg in range(0, 360, 45):
            a = math.radians(a_deg)
            dr.line([(cx, my), (cx + math.cos(a) * 48, my + math.sin(a) * 48)], fill=(166, 130, 68), width=3)
            dh.line([(cx, my), (cx + math.cos(a) * 48, my + math.sin(a) * 48)], fill=232, width=3)
        dr.ellipse([cx - 18, my - 18, cx + 18, my + 18], fill=(188, 148, 72), outline=(64, 44, 22), width=3)
        dh.ellipse([cx - 18, my - 18, cx + 18, my + 18], fill=250)

    # Heavy horizontal wrought-iron & gold hinge straps across door
    for sy in (200, 520, 830):
        dr.rectangle([16, sy - 12, W - 16, sy + 12], fill=(42, 38, 46), outline=(172, 138, 72), width=2)
        dh.rectangle([16, sy - 12, W - 16, sy + 12], fill=236)
        for rx in range(56, W - 40, 68):
            dr.ellipse([rx - 5, sy - 5, rx + 5, sy + 5], fill=(214, 176, 88))
            dh.ellipse([rx - 5, sy - 5, rx + 5, sy + 5], fill=255)

    # Ornate gilded pull ring & crest escutcheon plate
    rx, ry = W - 96, H // 2 + 32
    dr.ellipse([rx - 34, ry - 48, rx + 34, ry + 48], fill=(186, 148, 74), outline=(68, 48, 22), width=5)
    dr.ellipse([rx - 26, ry - 6, rx + 26, ry + 46], outline=(242, 206, 114), width=8)
    dh.ellipse([rx - 34, ry - 48, rx + 34, ry + 48], fill=255)

    save_rgb("carved_wood_door_diff.png", np.array(img, dtype=np.float32))
    h_arr = np.array(h_img.filter(ImageFilter.GaussianBlur(1.3)), dtype=np.float32) / 255.0
    h_arr = np.clip(h_arr * 0.86 + grain * 0.14, 0, 1)
    save_rgb("carved_wood_door_norm.png", height_to_normal(h_arr, 4.6))
    save_gray("carved_wood_door_rough.png", np.where(h_arr > 0.85, 0.25, 0.56) * 255)

def gen_gold_filigree():
    S = 512
    n = fbm(S, S, (8, 16, 32, 64), (0.4, 0.3, 0.2, 0.1), seed=1010)
    img = Image.new("RGB", (S, S), (192, 152, 74))
    h_img = Image.new("L", (S, S), 140)
    dr = ImageDraw.Draw(img); dh = ImageDraw.Draw(h_img)
    for y in range(32, S, 64):
        for x in range(32, S, 64):
            dr.ellipse([x - 24, y - 24, x + 24, y + 24], outline=(236, 198, 108), width=4)
            dh.ellipse([x - 24, y - 24, x + 24, y + 24], outline=240, width=4)
            dr.ellipse([x - 10, y - 10, x + 10, y + 10], fill=(142, 106, 48))
            dh.ellipse([x - 10, y - 10, x + 10, y + 10], fill=90)
    save_rgb("gold_filigree_diff.png", np.array(img, dtype=np.float32) * (0.85 + 0.30 * n[:, :, None]))
    h_arr = np.array(h_img.filter(ImageFilter.GaussianBlur(1.2)), dtype=np.float32) / 255.0
    save_rgb("gold_filigree_norm.png", height_to_normal(h_arr, 3.0))
    save_gray("gold_filigree_rough.png", np.clip(0.22 + (1 - n) * 0.22, 0.12, 0.5) * 255)

def gen_oak_bark():
    S = 512
    n1 = fbm(S, S, (8, 24, 64, 128), (0.35, 0.3, 0.2, 0.15), seed=1111)
    y, x = np.mgrid[0:S, 0:S].astype(np.float32) / S
    furrow = 0.5 + 0.5 * np.sin((x * 22.0 + n1 * 4.5) * math.pi)
    height = np.clip(furrow * 0.65 + n1 * 0.35, 0, 1)
    r = 38 + height * 42; g = 32 + height * 35; b = 30 + height * 32
    moss = np.clip((0.38 - height) * 3.0, 0, 1)
    g += moss * 16
    save_rgb("oak_bark_diff.png", np.stack([r, g, b], axis=-1))
    save_rgb("oak_bark_norm.png", height_to_normal(height, 5.5))

def gen_foliage_sprites():
    S = 512
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)
    rng = np.random.default_rng(1212)
    dr.line([(256, 490), (256, 120)], fill=(42, 32, 28, 255), width=8)
    for ang, ln in [(-0.7, 175), (0.7, 175), (-0.45, 195), (0.45, 195), (-0.9, 130), (0.9, 130)]:
        dr.line([(256, 360), (256 + math.sin(ang) * ln, 360 - math.cos(ang) * ln * 1.1)], fill=(42, 32, 28, 255), width=5)

    for i in range(195):
        t = i / 195.0
        ang = rng.uniform(0, 2 * math.pi)
        rad = math.sqrt(rng.uniform(0.0, 1.0)) * 208
        cx = 256 + math.cos(ang) * rad; cy = 248 + math.sin(ang) * rad * 0.92
        la = rng.uniform(0, 2 * math.pi)
        lw = rng.uniform(18, 34); ll = rng.uniform(36, 62)
        if t < 0.35:
            col = (int(rng.integers(24, 44)), int(rng.integers(38, 58)), int(rng.integers(36, 54)), 255)
        elif t < 0.75:
            col = (int(rng.integers(42, 74)), int(rng.integers(58, 86)), int(rng.integers(42, 62)), 255)
        else:
            col = (int(rng.integers(104, 160)), int(rng.integers(64, 98)), int(rng.integers(42, 62)), 255)
        pts = []
        for k in range(12):
            u = k / 12.0 * 2 * math.pi
            lobe = 1.0 + 0.22 * math.sin(u * 5.0)
            px = math.cos(u) * ll * 0.5 * lobe; py = math.sin(u) * lw * 0.5 * lobe
            pts.append((cx + px * math.cos(la) - py * math.sin(la), cy + px * math.sin(la) + py * math.cos(la)))
        dr.polygon(pts, fill=col, outline=(16, 22, 20, 255))
        dr.line([(cx - math.cos(la) * ll * 0.38, cy - math.sin(la) * ll * 0.38),
                 (cx + math.cos(la) * ll * 0.38, cy + math.sin(la) * ll * 0.38)],
                fill=(min(255, col[0] + 24), min(255, col[1] + 24), min(255, col[2] + 18), 255), width=2)
    img.save(os.path.join(TEX_DIR, "oak_foliage_rgba.png"))

    # Upgraded Rose Bush with dense serrated leaves + spiraling multi-petal roses!
    rimg = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    rd = ImageDraw.Draw(rimg)
    for i in range(210):
        ang = rng.uniform(0, 2 * math.pi)
        rad = math.sqrt(rng.uniform(0.0, 1.0)) * 212
        cx = 256 + math.cos(ang) * rad; cy = 256 + math.sin(ang) * rad
        la = rng.uniform(0, 2 * math.pi)
        ll, lw = rng.uniform(34, 56), rng.uniform(18, 30)
        col = (int(rng.integers(16, 36)), int(rng.integers(44, 80)), int(rng.integers(32, 54)), 255)
        pts = []
        for k in range(10):
            u = k / 10.0 * 2 * math.pi
            ser = 1.0 + 0.12 * (k % 2)
            px = math.cos(u) * ll * 0.5 * ser; py = math.sin(u) * lw * 0.5 * ser
            pts.append((cx + px * math.cos(la) - py * math.sin(la), cy + px * math.sin(la) + py * math.cos(la)))
        rd.polygon(pts, fill=col, outline=(10, 20, 15, 255))
    for i in range(14):
        ang = i * 2.39996 + 0.4
        rad = 38 + 135 * math.sqrt((i + 0.5) / 14.0)
        draw_painted_rose(rd, 256 + math.cos(ang) * rad, 256 + math.sin(ang) * rad, rng.uniform(22, 32), seed=200 + i)
    rimg.save(os.path.join(TEX_DIR, "rose_bush_rgba.png"))

def gen_paper_fan():
    """Upgraded East-Asian Gothic-Crimson & Gold folding paper fan with painted gold mist clouds, crescent moon & spiral roses."""
    S = 512
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)
    cx, cy = S // 2, S - 40
    # Silky pleated gradient leaf
    for r in range(440, 120, -2):
        t = (r - 120) / 320.0
        if r > 428 or r < 132:
            col = (224, 182, 86, 255)
        else:
            col = (int(34 + 142 * t), int(10 + 18 * t), int(34 + 20 * t), 255)
        dr.arc([cx - r, cy - r, cx + r, cy + r], 195, 345, fill=col, width=4)

    # Delicate gold filigree inner arc & painted golden mist ribbons (East-Asian Kasumi style)
    dr.arc([cx - 416, cy - 416, cx + 416, cy + 416], 198, 342, fill=(214, 170, 78, 220), width=2)
    for y_off, x0, x1 in [(290, -180, -35), (260, 25, 195), (210, -140, 80)]:
        pts = []
        for k in range(16):
            u = k / 15.0
            px = cx + x0 + (x1 - x0) * u
            py = cy - y_off + math.sin(u * math.pi * 2.0) * 14
            pts.append((px, py))
        dr.line(pts, fill=(238, 198, 102, 185), width=6)

    # Crescent moon & golden starry sparkles
    dr.ellipse([cx - 56, cy - 348, cx + 10, cy - 282], fill=(248, 214, 122, 255))
    dr.ellipse([cx - 38, cy - 354, cx + 22, cy - 290], fill=(134, 22, 46, 255))
    # Painted spiral roses & golden branches on fan leaf
    dr.line([(cx + 185, cy - 205), (cx + 65, cy - 275), (cx - 10, cy - 235)], fill=(212, 168, 76, 225), width=3)
    draw_painted_rose(dr, cx + 95, cy - 275, 28, seed=301)
    draw_painted_rose(dr, cx + 152, cy - 232, 22, seed=302)
    draw_painted_rose(dr, cx - 122, cy - 252, 24, seed=303)

    # Pleated dark ebony folding ribs with gilded spine tips
    for i in range(15):
        ang = math.radians(195 + i * (150.0 / 14.0))
        dr.line([(cx + math.cos(ang) * 18, cy + math.sin(ang) * 18),
                 (cx + math.cos(ang) * 438, cy + math.sin(ang) * 438)],
                fill=(26, 20, 26, 255), width=4 if i in (0, 14) else 2)
    dr.ellipse([cx - 16, cy - 16, cx + 16, cy + 16], fill=(224, 180, 86, 255), outline=(40, 28, 20, 255), width=3)
    img.save(os.path.join(TEX_DIR, "paper_fan_rgba.png"))

def gen_arcane_rune_and_vfx():
    S = 1024
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)
    cx, cy = S // 2, S // 2
    for r, w, col in [
        (480, 10, (255, 204, 96, 255)), (460, 4, (255, 128, 82, 230)),
        (410, 8,  (255, 214, 112, 255)), (395, 3, (135, 186, 255, 220)),
        (295, 6,  (255, 192, 88, 255)), (170, 5, (255, 130, 96, 240)),
        (95,  4,  (255, 232, 165, 255)),
    ]:
        dr.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col, width=w)
    for rot_off, col in [(0.0, (255, 212, 108, 255)), (math.pi / 6, (255, 118, 92, 235)),
                         (math.pi / 12, (125, 185, 255, 210))]:
        for start in range(2):
            pts = [(cx + math.cos(rot_off + (k * 2 + start) * math.pi / 3.0) * 408,
                    cy + math.sin(rot_off + (k * 2 + start) * math.pi / 3.0) * 408) for k in range(3)]
            dr.polygon(pts, outline=col, width=5)
    for i in range(24):
        a = 2 * math.pi * i / 24.0
        mx, my = cx + math.cos(a) * 435, cy + math.sin(a) * 435
        if i % 2 == 0:
            dr.ellipse([mx - 12, my - 12, mx + 12, my + 12], outline=(255, 224, 135, 255), width=3)
            dr.ellipse([mx - 4, my - 4, mx + 4, my + 4], fill=(255, 245, 200, 255))
        else:
            dr.line([(cx + math.cos(a - 0.04) * 418, cy + math.sin(a - 0.04) * 418),
                     (cx + math.cos(a + 0.04) * 452, cy + math.sin(a + 0.04) * 452)], fill=(255, 175, 95, 240), width=4)
            dr.line([(cx + math.cos(a + 0.04) * 418, cy + math.sin(a + 0.04) * 418),
                     (cx + math.cos(a - 0.04) * 452, cy + math.sin(a - 0.04) * 452)], fill=(255, 175, 95, 240), width=4)
    for i in range(8):
        a = 2 * math.pi * i / 8.0
        dr.line([(cx + math.cos(a) * 95, cy + math.sin(a) * 95),
                 (cx + math.cos(a) * 295, cy + math.sin(a) * 295)], fill=(255, 224, 140, 230), width=4)
    glow = img.filter(ImageFilter.GaussianBlur(10))
    arr = np.clip(np.array(img, dtype=np.float32) + np.array(glow, dtype=np.float32) * 0.85, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="RGBA").save(os.path.join(TEX_DIR, "rune_circle_rgba.png"))

    P = 128
    y, x = np.mgrid[0:P, 0:P].astype(np.float32) / (P - 1) * 2.0 - 1.0
    r = np.sqrt(x * x + y * y)
    v = np.clip(np.exp(-r * r * 12.0) + 0.55 * (np.exp(-np.abs(x) * 14.0) * np.exp(-np.abs(y) * 2.5) +
                np.exp(-np.abs(y) * 14.0) * np.exp(-np.abs(x) * 2.5)), 0, 1)
    save_rgba("particle_spark_rgba.png", np.stack([v * 255, v * 238, v * 195, v * 255], axis=-1))

    pimg = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    pdr = ImageDraw.Draw(pimg)
    pdr.ellipse([26, 20, 102, 110], fill=(178, 18, 42, 255))
    pdr.ellipse([34, 24, 94, 96], fill=(215, 34, 62, 255))
    pdr.ellipse([48, 30, 82, 68], fill=(242, 82, 102, 255))
    pimg.filter(ImageFilter.GaussianBlur(0.8)).save(os.path.join(TEX_DIR, "particle_petal_rgba.png"))

    fy = y + 0.15; fx = x * (1.55 + 0.55 * np.clip(-fy, -1, 1))
    fr = np.sqrt(fx * fx + (fy * 1.15) ** 2)
    outer = np.clip(1.0 - fr * 1.25, 0, 1) ** 1.6
    inner = np.clip(1.0 - np.sqrt((fx * 1.9) ** 2 + ((fy - 0.12) * 1.8) ** 2), 0, 1) ** 1.4
    save_rgba("particle_flame_rgba.png", np.stack([
        np.clip(outer * 255 + inner * 255, 0, 255),
        np.clip(outer * 135 + inner * 245, 0, 255),
        np.clip(outer * 28 + inner * 185, 0, 255),
        np.clip(outer * 255, 0, 255)], axis=-1))

    mn = fbm(128, 128, (4, 8, 16), (0.5, 0.3, 0.2), seed=1313)
    ma = np.clip((np.clip(1.0 - r * r, 0, 1) ** 2.0) * (0.55 + 0.45 * mn), 0, 1) * 185
    save_rgba("particle_mist_rgba.png", np.stack([np.full_like(ma, 200), np.full_like(ma, 205), np.full_like(ma, 232), ma], axis=-1))

def gen_title_card():
    W, H = 1280, 320
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img); dg = ImageDraw.Draw(glow)
    font_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf",
    ]
    fpath = next((p for p in font_candidates if os.path.exists(p)), None)
    font_big = ImageFont.truetype(fpath, 86) if fpath else ImageFont.load_default()
    font_sub = ImageFont.truetype(fpath, 22) if fpath else ImageFont.load_default()
    title = "Dark Serenity"; sub = "ULTIMATE IDOL : MEGA STAR PRO"
    tb = dr.textbbox((0, 0), title, font=font_big)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    tx, ty = (W - tw) // 2, 78
    dg.text((tx, ty + 4), title, font=font_big, fill=(140, 24, 52, 235))
    dg.text((tx, ty), title, font=font_big, fill=(255, 196, 98, 210))
    glow = glow.filter(ImageFilter.GaussianBlur(14))
    dy = ty + th + 30
    dr.line([(W // 2 - 330, dy), (W // 2 - 36, dy)], fill=(230, 188, 102, 235), width=2)
    dr.line([(W // 2 + 36, dy), (W // 2 + 330, dy)], fill=(230, 188, 102, 235), width=2)
    dr.polygon([(W // 2, dy - 10), (W // 2 + 16, dy), (W // 2, dy + 10), (W // 2 - 16, dy)],
               fill=(248, 214, 132, 255), outline=(165, 42, 68, 255))
    for ox, oy in [(-2, 2), (2, 2), (0, 3), (-1, -1), (1, -1)]:
        dr.text((tx + ox, ty + oy), title, font=font_big, fill=(26, 14, 24, 235))
    dr.text((tx, ty), title, font=font_big, fill=(246, 216, 142, 255))
    sb = dr.textbbox((0, 0), sub, font=font_sub)
    sw = sb[2] - sb[0]
    dr.text(((W - sw) // 2 + 1, dy + 22), sub, font=font_sub, fill=(18, 12, 22, 220))
    dr.text(((W - sw) // 2, dy + 20), sub, font=font_sub, fill=(224, 198, 152, 225))
    Image.alpha_composite(glow, img).save(os.path.join(TEX_DIR, "title_card_rgba.png"))

def generate_all():
    os.makedirs(TEX_DIR, exist_ok=True)
    gen_gothic_stone_wall()
    gen_palace_facade()
    gen_stained_glass_rose()
    gen_courtyard_marble()
    gen_bridge_cobble()
    gen_velvet_carpet()
    gen_velvet_curtain()
    gen_carved_wood_door()
    gen_gold_filigree()
    gen_oak_bark()
    gen_foliage_sprites()
    gen_paper_fan()
    gen_arcane_rune_and_vfx()
    gen_title_card()
    print(f"Regenerated {len(os.listdir(TEX_DIR))} AAA PBR & VFX textures in {TEX_DIR}")

if __name__ == "__main__":
    generate_all()
